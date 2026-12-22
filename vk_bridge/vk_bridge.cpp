#include "vk_bridge.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <sys/stat.h>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
static inline void cpu_pause() { _mm_pause(); }
#else
static inline void cpu_pause() { std::this_thread::yield(); }
#endif

namespace basalt::vk_bridge {

namespace {

struct PushConstants {
    uint32_t M;
    uint32_t num_blocks;
    uint32_t num_active;
    uint32_t layer_stride_u8;
};

struct HostBuf {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* ptr = nullptr;
    size_t size = 0;
    bool owns_ptr = false;
    bool mapped_vk = false;
};

uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties& props,
                       uint32_t type_bits,
                       VkMemoryPropertyFlags required) {
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) &&
            (props.memoryTypes[i].propertyFlags & required) == required) {
            return i;
        }
    }
    return UINT32_MAX;
}

std::vector<char> read_binary(const std::string& path) {
    std::ifstream f(path, std::ios::ate | std::ios::binary);
    if (!f) return {};
    size_t sz = static_cast<size_t>(f.tellg());
    std::vector<char> out(sz);
    f.seekg(0);
    f.read(out.data(), static_cast<std::streamsize>(sz));
    return out;
}

bool is_aligned_4096(const void* p, size_t sz) {
    return (reinterpret_cast<uintptr_t>(p) % 4096u == 0u) && (sz > 0u) && (sz % 4096u == 0u);
}

int64_t now_mono_ns() {
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000000000LL + static_cast<int64_t>(ts.tv_nsec);
}

} // namespace

struct VkBridge::Impl {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qf_idx = UINT32_MAX;
    VkPhysicalDeviceMemoryProperties mem_props{};
    VkDeviceSize max_ssbo_range = 0;
    PFN_vkGetMemoryHostPointerPropertiesEXT fn_get_host_props = nullptr;

    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkShaderModule sm = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkDescriptorSet ds = VK_NULL_HANDLE;

    VkCommandPool cpool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;

    // Small persistent host-mapped I/O buffers (reused every layer dispatch)
    HostBuf buf_off;
    HostBuf buf_xq;
    HostBuf buf_xd;
    HostBuf buf_out;

    // 2-pass full-expert pipeline (gate/up+SwiGLU -> barrier -> down)
    bool ready_2pass = false;
    VkDescriptorSetLayout dsl_gu = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_dn = VK_NULL_HANDLE;
    VkPipelineLayout pl_gu = VK_NULL_HANDLE;
    VkPipelineLayout pl_dn = VK_NULL_HANDLE;
    VkShaderModule sm_gu = VK_NULL_HANDLE;
    VkShaderModule sm_dn = VK_NULL_HANDLE;
    VkPipeline pipe_gu = VK_NULL_HANDLE;
    VkPipeline pipe_dn = VK_NULL_HANDLE;
    VkDescriptorPool dpool_2p = VK_NULL_HANDLE;
    VkDescriptorSet ds_gu = VK_NULL_HANDLE;
    VkDescriptorSet ds_dn = VK_NULL_HANDLE;
    HostBuf buf_w_2p;
    HostBuf buf_mid_2p;
    std::unordered_map<uintptr_t, HostBuf> zc_cache;
    VkBuffer last_w_buf = VK_NULL_HANDLE;

    struct Slot2P {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        VkDescriptorSet ds_gu = VK_NULL_HANDLE;
        VkDescriptorSet ds_dn = VK_NULL_HANDLE;
        HostBuf buf_off;
        HostBuf buf_xq;
        HostBuf buf_xd;
        HostBuf buf_mid;
        HostBuf buf_out;
        VkBuffer last_w_buf = VK_NULL_HANDLE;
    };
    VkDescriptorPool dpool_ring = VK_NULL_HANDLE;
    Slot2P ring[VkBridge::kRingSlots];

    // One command buffer + fence for a whole layer's batched 2-pass dispatch (K jobs, ONE vkQueueSubmit).
    VkCommandBuffer batch_cmd = VK_NULL_HANDLE;
    VkFence batch_fence = VK_NULL_HANDLE;

    // Native Vulkan GTT HOST_COHERENT done flag (4 bytes) for fence_spin=2.
    VkBuffer batch_done_buf = VK_NULL_HANDLE;
    VkDeviceMemory batch_done_mem = VK_NULL_HANDLE;
    volatile uint32_t* batch_done_ptr = nullptr;
    uint32_t batch_done_seq = 0;
    bool batch_done_active = false;
    uint32_t batch_done_expected = 0;

    // Calibrated GPU timestamps for the batched 2-pass path (optional; never fails init).
    bool ts_ok = false;
    double ts_period_ns = 0.0;
    double ts_raw_period_ns = 0.0;
    bool has_prev_cal = false;
    uint32_t ts_bits = 0;
    uint64_t ts_mask = 0;
    PFN_vkGetCalibratedTimestampsKHR fn_get_cal_ts = nullptr;
    uint64_t cal_dev_ticks = 0;
    int64_t cal_host_ns = 0;
    int64_t last_calib_ns = 0;
    VkQueryPool ts_pool = VK_NULL_HANDLE;
    int64_t t_submit_ret_ns = 0;
    bool batch_ts_active = false;
    uint64_t batch_bytes = 0;

    int64_t dev_to_host_ns(uint64_t dev_ticks) const {
        const uint64_t raw_diff = (dev_ticks - cal_dev_ticks) & ts_mask;
        int64_t sdiff = 0;
        if (ts_bits >= 64u) {
            sdiff = static_cast<int64_t>(raw_diff);
        } else {
            const uint32_t shift = 64u - ts_bits;
            sdiff = static_cast<int64_t>(raw_diff << shift) >> shift;
        }
        return cal_host_ns + static_cast<int64_t>(static_cast<double>(sdiff) * ts_period_ns);
    }

    void recalibrate() {
        if (!ts_ok || !fn_get_cal_ts || device == VK_NULL_HANDLE) return;
        VkCalibratedTimestampInfoKHR infos[2]{};
        infos[0].sType = VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR;
        infos[0].timeDomain = VK_TIME_DOMAIN_DEVICE_KHR;
        infos[1].sType = VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR;
        infos[1].timeDomain = VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR;
        uint64_t ts[2] = {0, 0};
        uint64_t max_dev = 0;
        if (fn_get_cal_ts(device, 2, infos, ts, &max_dev) == VK_SUCCESS) {
            const uint64_t new_dev = ts[0] & ts_mask;
            const int64_t new_host = static_cast<int64_t>(ts[1]);
            if (has_prev_cal) {
                const int64_t dt_host = new_host - cal_host_ns;
                const uint64_t dt_dev = (new_dev - cal_dev_ticks) & ts_mask;
                if (dt_host >= 50000000LL && dt_dev > 0 && ts_raw_period_ns > 0.0) {
                    const double measured = static_cast<double>(dt_host) / static_cast<double>(dt_dev);
                    if (measured >= 0.95 * ts_raw_period_ns && measured <= 1.05 * ts_raw_period_ns) {
                        ts_period_ns = measured;
                    }
                }
            }
            cal_dev_ticks = new_dev;
            cal_host_ns = new_host;
            last_calib_ns = new_host;
            has_prev_cal = true;
        }
    }

    // Native GTT backing for the expert complement: ONE VkDeviceMemory, mapped once; the per-chunk layer
    // buffers bind over it (no HOST_POINTER imports, no per-submit amdgpu userptr page validation).
    struct GttArena {
        VkDeviceMemory mem = VK_NULL_HANDLE;
        void* ptr = nullptr;
        size_t size = 0;
    };
    GttArena gtt;

    std::vector<HostBuf> layers;

    bool import_host(void* ptr, size_t sz, HostBuf& out, bool owns_ptr, std::string& err) {
        if (!is_aligned_4096(ptr, sz)) {
            err = "Host pointer or size is not 4096-byte aligned";
            return false;
        }
        if (sz > static_cast<size_t>(max_ssbo_range)) {
            err = "Host buffer exceeds maxStorageBufferRange";
            return false;
        }
        VkExternalMemoryBufferCreateInfo ext_buf{};
        ext_buf.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
        ext_buf.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;

        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.pNext = &ext_buf;
        bci.size = sz;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkResult r_buf = vkCreateBuffer(device, &bci, nullptr, &out.buffer);
        if (r_buf != VK_SUCCESS) {
            err = "vkCreateBuffer(host) failed VkResult=" + std::to_string(static_cast<int>(r_buf));
            return false;
        }

        VkMemoryHostPointerPropertiesEXT hp{};
        hp.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
        VkResult r_hp = fn_get_host_props(device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                                          ptr, &hp);
        if (r_hp != VK_SUCCESS) {
            vkDestroyBuffer(device, out.buffer, nullptr);
            out.buffer = VK_NULL_HANDLE;
            err = "vkGetMemoryHostPointerPropertiesEXT failed VkResult=" + std::to_string(static_cast<int>(r_hp));
            return false;
        }

        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, out.buffer, &req);
        uint32_t bits = req.memoryTypeBits & hp.memoryTypeBits;
        uint32_t mt = find_mem_type(mem_props, bits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (mt == UINT32_MAX) {
            mt = find_mem_type(mem_props, bits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        }
        if (mt == UINT32_MAX) {
            vkDestroyBuffer(device, out.buffer, nullptr);
            out.buffer = VK_NULL_HANDLE;
            err = "No compatible memory type for host import";
            return false;
        }

        VkImportMemoryHostPointerInfoEXT imp{};
        imp.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
        imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        imp.pHostPointer = ptr;

        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.pNext = &imp;
        mai.allocationSize = sz;
        mai.memoryTypeIndex = mt;
        VkResult r_alloc = vkAllocateMemory(device, &mai, nullptr, &out.memory);
        VkResult r_bind = (r_alloc == VK_SUCCESS) ? vkBindBufferMemory(device, out.buffer, out.memory, 0) : r_alloc;
        if (r_alloc != VK_SUCCESS || r_bind != VK_SUCCESS) {
            if (out.memory != VK_NULL_HANDLE) vkFreeMemory(device, out.memory, nullptr);
            vkDestroyBuffer(device, out.buffer, nullptr);
            out.buffer = VK_NULL_HANDLE;
            out.memory = VK_NULL_HANDLE;
            err = "vkAllocateMemory/vkBindBufferMemory(import) failed alloc_VkResult=" +
                  std::to_string(static_cast<int>(r_alloc)) +
                  " bind_VkResult=" + std::to_string(static_cast<int>(r_bind));
            return false;
        }
        out.ptr = ptr;
        out.size = sz;
        out.owns_ptr = owns_ptr;
        return true;
    }

    bool alloc_io_buf(size_t min_bytes, HostBuf& out, std::string& err) {
        size_t sz = (min_bytes + 4095u) & ~size_t(4095u);
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = sz;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(device, &bci, nullptr, &out.buffer) != VK_SUCCESS) {
            err = "vkCreateBuffer failed for native GTT I/O buffer";
            return false;
        }
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, out.buffer, &req);
        uint32_t mt = find_mem_type(mem_props, req.memoryTypeBits,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                    VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        if (mt == UINT32_MAX) {
            mt = find_mem_type(mem_props, req.memoryTypeBits,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        }
        if (mt == UINT32_MAX) {
            vkDestroyBuffer(device, out.buffer, nullptr);
            out.buffer = VK_NULL_HANDLE;
            err = "No HOST_VISIBLE|HOST_COHERENT memory type for native GTT I/O buffer";
            return false;
        }
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = mt;
        VkResult r_alloc = vkAllocateMemory(device, &mai, nullptr, &out.memory);
        VkResult r_bind = (r_alloc == VK_SUCCESS)
            ? vkBindBufferMemory(device, out.buffer, out.memory, 0) : r_alloc;
        void* mp = nullptr;
        VkResult r_map = (r_bind == VK_SUCCESS)
            ? vkMapMemory(device, out.memory, 0, sz, 0, &mp) : r_bind;
        if (r_alloc != VK_SUCCESS || r_bind != VK_SUCCESS || r_map != VK_SUCCESS || !mp) {
            if (out.memory != VK_NULL_HANDLE) vkFreeMemory(device, out.memory, nullptr);
            vkDestroyBuffer(device, out.buffer, nullptr);
            out = HostBuf{};
            err = "Native GTT I/O buffer alloc/bind/map failed alloc=" +
                  std::to_string(static_cast<int>(r_alloc)) +
                  " bind=" + std::to_string(static_cast<int>(r_bind)) +
                  " map=" + std::to_string(static_cast<int>(r_map));
            return false;
        }
        std::memset(mp, 0, sz);
        out.ptr = mp;
        out.size = sz;
        out.owns_ptr = false;
        out.mapped_vk = true;
        return true;
    }

    void destroy_buf(HostBuf& b) {
        if (b.mapped_vk && b.memory != VK_NULL_HANDLE) vkUnmapMemory(device, b.memory);
        if (b.buffer != VK_NULL_HANDLE) vkDestroyBuffer(device, b.buffer, nullptr);
        if (b.memory != VK_NULL_HANDLE) vkFreeMemory(device, b.memory, nullptr);
        if (b.owns_ptr && b.ptr) std::free(b.ptr);
        b = HostBuf{};
    }
};

VkBridge::VkBridge() = default;
VkBridge::~VkBridge() { shutdown(); }

bool VkBridge::init(const std::string& spv_path, std::string& err) {
    if (ready_) return true;
    impl_ = new Impl();

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "basalt_vk_bridge";
    app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    if (vkCreateInstance(&ici, nullptr, &impl_->instance) != VK_SUCCESS) {
        err = "vkCreateInstance failed";
        shutdown();
        return false;
    }

    uint32_t cnt = 0;
    vkEnumeratePhysicalDevices(impl_->instance, &cnt, nullptr);
    std::vector<VkPhysicalDevice> devs(cnt);
    vkEnumeratePhysicalDevices(impl_->instance, &cnt, devs.data());

    // Lock to renderD129 (minor=129) via VK_EXT_physical_device_drm
    for (auto d : devs) {
        uint32_t ec = 0;
        vkEnumerateDeviceExtensionProperties(d, nullptr, &ec, nullptr);
        std::vector<VkExtensionProperties> exts(ec);
        vkEnumerateDeviceExtensionProperties(d, nullptr, &ec, exts.data());
        bool has_drm = false;
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName, VK_EXT_PHYSICAL_DEVICE_DRM_EXTENSION_NAME) == 0) {
                has_drm = true;
                break;
            }
        }
        if (has_drm) {
            VkPhysicalDeviceDrmPropertiesEXT drm{};
            drm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT;
            VkPhysicalDeviceProperties2 p2{};
            p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            p2.pNext = &drm;
            vkGetPhysicalDeviceProperties2(d, &p2);
            if (drm.hasRender && drm.renderMinor == 129) {
                impl_->phys = d;
                impl_->max_ssbo_range = p2.properties.limits.maxStorageBufferRange;
                break;
            }
        }
    }
    if (impl_->phys == VK_NULL_HANDLE) {
        for (auto d : devs) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(d, &p);
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
                impl_->phys = d;
                impl_->max_ssbo_range = p.limits.maxStorageBufferRange;
                break;
            }
        }
    }
    if (impl_->phys == VK_NULL_HANDLE) {
        err = "No renderD129 or integrated GPU found";
        shutdown();
        return false;
    }

    uint32_t qfc = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(impl_->phys, &qfc, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qfc);
    vkGetPhysicalDeviceQueueFamilyProperties(impl_->phys, &qfc, qfs.data());
    for (uint32_t i = 0; i < qfc; ++i) {
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) &&
            (qfs[i].queueFlags & VK_QUEUE_TRANSFER_BIT) &&
            !(qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
            impl_->qf_idx = i;
            break;
        }
    }
    if (impl_->qf_idx == UINT32_MAX) {
        for (uint32_t i = 0; i < qfc; ++i) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                impl_->qf_idx = i;
                break;
            }
        }
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = impl_->qf_idx;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkPhysicalDeviceVulkan13Features f13{};
    f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    f13.shaderIntegerDotProduct = VK_TRUE;
    f13.subgroupSizeControl = VK_TRUE;

    std::vector<const char*> exts;
    exts.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    bool has_cal_khr = false;
    bool has_cal_ext = false;
    {
        uint32_t dec = 0;
        vkEnumerateDeviceExtensionProperties(impl_->phys, nullptr, &dec, nullptr);
        std::vector<VkExtensionProperties> dexts(dec);
        vkEnumerateDeviceExtensionProperties(impl_->phys, nullptr, &dec, dexts.data());
        for (const auto& e : dexts) {
            if (std::strcmp(e.extensionName, VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME) == 0)
                has_cal_khr = true;
            else if (std::strcmp(e.extensionName, VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME) == 0)
                has_cal_ext = true;
        }
    }
    const bool use_cal_khr = has_cal_khr;
    const bool use_cal_ext = !has_cal_khr && has_cal_ext;
    if (use_cal_khr) exts.push_back(VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME);
    else if (use_cal_ext) exts.push_back(VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME);

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &f13;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(exts.size());
    dci.ppEnabledExtensionNames = exts.data();
    if (vkCreateDevice(impl_->phys, &dci, nullptr, &impl_->device) != VK_SUCCESS) {
        err = "vkCreateDevice failed";
        shutdown();
        return false;
    }

    vkGetDeviceQueue(impl_->device, impl_->qf_idx, 0, &impl_->queue);
    vkGetPhysicalDeviceMemoryProperties(impl_->phys, &impl_->mem_props);
    impl_->fn_get_host_props = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
        vkGetDeviceProcAddr(impl_->device, "vkGetMemoryHostPointerPropertiesEXT"));
    if (!impl_->fn_get_host_props) {
        err = "vkGetMemoryHostPointerPropertiesEXT not found";
        shutdown();
        return false;
    }

    // Optional calibrated timestamps setup (never fail init if unsupported).
    if ((use_cal_khr || use_cal_ext) && qfs[impl_->qf_idx].timestampValidBits > 0) {
        VkPhysicalDeviceProperties pprops{};
        vkGetPhysicalDeviceProperties(impl_->phys, &pprops);
        const char* dom_fn_name = use_cal_khr ? "vkGetPhysicalDeviceCalibrateableTimeDomainsKHR"
                                              : "vkGetPhysicalDeviceCalibrateableTimeDomainsEXT";
        const char* cal_fn_name = use_cal_khr ? "vkGetCalibratedTimestampsKHR"
                                              : "vkGetCalibratedTimestampsEXT";
        auto fn_doms = reinterpret_cast<PFN_vkGetPhysicalDeviceCalibrateableTimeDomainsKHR>(
            vkGetInstanceProcAddr(impl_->instance, dom_fn_name));
        auto fn_cal = reinterpret_cast<PFN_vkGetCalibratedTimestampsKHR>(
            vkGetDeviceProcAddr(impl_->device, cal_fn_name));
        if (fn_doms && fn_cal && pprops.limits.timestampPeriod > 0.0f) {
            uint32_t dcnt = 0;
            if (fn_doms(impl_->phys, &dcnt, nullptr) == VK_SUCCESS && dcnt > 0) {
                std::vector<VkTimeDomainKHR> doms(dcnt);
                if (fn_doms(impl_->phys, &dcnt, doms.data()) == VK_SUCCESS) {
                    bool has_dev = false;
                    bool has_mono = false;
                    for (uint32_t i = 0; i < dcnt; ++i) {
                        if (doms[i] == VK_TIME_DOMAIN_DEVICE_KHR) has_dev = true;
                        else if (doms[i] == VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR) has_mono = true;
                    }
                    if (has_dev && has_mono) {
                        impl_->ts_bits = qfs[impl_->qf_idx].timestampValidBits;
                        impl_->ts_mask = (impl_->ts_bits >= 64u)
                                             ? ~uint64_t{0}
                                             : ((uint64_t{1} << impl_->ts_bits) - 1u);
                        impl_->ts_raw_period_ns = static_cast<double>(pprops.limits.timestampPeriod);
                        impl_->ts_period_ns = impl_->ts_raw_period_ns;
                        impl_->fn_get_cal_ts = fn_cal;
                        impl_->ts_ok = true;
                        impl_->recalibrate();
                    }
                }
            }
        }
    }

    // Descriptor layout (5 SSBOs)
    VkDescriptorSetLayoutBinding b[5]{};
    for (uint32_t i = 0; i < 5; ++i) {
        b[i].binding = i;
        b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[i].descriptorCount = 1;
        b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 5;
    dslci.pBindings = b;
    if (vkCreateDescriptorSetLayout(impl_->device, &dslci, nullptr, &impl_->dsl) != VK_SUCCESS) {
        err = "vkCreateDescriptorSetLayout failed";
        shutdown();
        return false;
    }

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstants)};
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &impl_->dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(impl_->device, &plci, nullptr, &impl_->pl) != VK_SUCCESS) {
        err = "vkCreatePipelineLayout failed";
        shutdown();
        return false;
    }

    auto spv = read_binary(spv_path);
    if (spv.empty()) {
        err = "Failed to read SPIR-V: " + spv_path;
        shutdown();
        return false;
    }
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spv.size();
    smci.pCode = reinterpret_cast<const uint32_t*>(spv.data());
    if (vkCreateShaderModule(impl_->device, &smci, nullptr, &impl_->sm) != VK_SUCCESS) {
        err = "vkCreateShaderModule failed";
        shutdown();
        return false;
    }

    // Lock Wave32
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg{};
    sg.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    sg.requiredSubgroupSize = 32;

    VkPipelineShaderStageCreateInfo st{};
    st.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st.pNext = &sg;
    st.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    st.module = impl_->sm;
    st.pName = "main";

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage = st;
    cpci.layout = impl_->pl;
    if (vkCreateComputePipelines(impl_->device, VK_NULL_HANDLE, 1, &cpci, nullptr, &impl_->pipeline) != VK_SUCCESS) {
        err = "vkCreateComputePipelines failed";
        shutdown();
        return false;
    }

    VkDescriptorPoolSize psz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5};
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &psz;
    vkCreateDescriptorPool(impl_->device, &dpci, nullptr, &impl_->dpool);

    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = impl_->dpool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &impl_->dsl;
    vkAllocateDescriptorSets(impl_->device, &dsai, &impl_->ds);

    VkCommandPoolCreateInfo cp{};
    cp.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cp.queueFamilyIndex = impl_->qf_idx;
    cp.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    vkCreateCommandPool(impl_->device, &cp, nullptr, &impl_->cpool);

    VkCommandBufferAllocateInfo cba{};
    cba.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cba.commandPool = impl_->cpool;
    cba.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cba.commandBufferCount = 1;
    vkAllocateCommandBuffers(impl_->device, &cba, &impl_->cmd);

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    vkCreateFence(impl_->device, &fci, nullptr, &impl_->fence);

    // Pre-allocate small persistent I/O buffers (sized for decode batches)
    if (!impl_->alloc_io_buf(1024 * sizeof(uint32_t), impl_->buf_off, err) ||
        !impl_->alloc_io_buf(65536 * sizeof(int8_t), impl_->buf_xq, err) ||
        !impl_->alloc_io_buf(4096 * sizeof(float), impl_->buf_xd, err) ||
        !impl_->alloc_io_buf(64 * 16384 * sizeof(float), impl_->buf_out, err)) {
        shutdown();
        return false;
    }

    ready_ = true;
    return true;
}

bool VkBridge::register_layer(int layer, void* host_ptr, size_t size_bytes, std::string& err) {
    if (!ready_ || layer < 0) {
        err = "VkBridge not ready or invalid layer";
        return false;
    }
    if (impl_->layers.size() <= static_cast<size_t>(layer)) {
        impl_->layers.resize(static_cast<size_t>(layer) + 1);
    }
    impl_->destroy_buf(impl_->layers[static_cast<size_t>(layer)]);
    // A pointer inside the native GTT arena binds a buffer view over the one VkDeviceMemory at its offset:
    // zero copies, zero imports, and the submit ioctl never walks userptr pages.
    const auto& g = impl_->gtt;
    const uintptr_t p = reinterpret_cast<uintptr_t>(host_ptr);
    if (g.mem != VK_NULL_HANDLE && p >= reinterpret_cast<uintptr_t>(g.ptr) &&
        p + size_bytes <= reinterpret_cast<uintptr_t>(g.ptr) + g.size) {
        const VkDeviceSize off = static_cast<VkDeviceSize>(p - reinterpret_cast<uintptr_t>(g.ptr));
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = size_bytes;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkBuffer buf = VK_NULL_HANDLE;
        if (vkCreateBuffer(impl_->device, &bci, nullptr, &buf) != VK_SUCCESS) {
            err = "vkCreateBuffer(GTT chunk) failed";
            return false;
        }
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(impl_->device, buf, &req);
        if ((off % req.alignment) != 0u || off + req.size > static_cast<VkDeviceSize>(g.size)) {
            vkDestroyBuffer(impl_->device, buf, nullptr);
            err = "GTT chunk binding does not fit the arena alignment/size";
            return false;
        }
        if (vkBindBufferMemory(impl_->device, buf, g.mem, off) != VK_SUCCESS) {
            vkDestroyBuffer(impl_->device, buf, nullptr);
            err = "vkBindBufferMemory(GTT chunk) failed";
            return false;
        }
        HostBuf& lb = impl_->layers[static_cast<size_t>(layer)];
        lb.buffer = buf;
        lb.memory = VK_NULL_HANDLE;   // shared arena memory: freed once with the arena
        lb.ptr = host_ptr;
        lb.size = size_bytes;
        lb.owns_ptr = false;
        return true;
    }
    return impl_->import_host(host_ptr, size_bytes, impl_->layers[static_cast<size_t>(layer)], false, err);
}

bool VkBridge::has_layer(int layer) const {
    return ready_ && layer >= 0 && static_cast<size_t>(layer) < impl_->layers.size() &&
           impl_->layers[static_cast<size_t>(layer)].buffer != VK_NULL_HANDLE;
}

void* VkBridge::alloc_gtt_arena(size_t bytes, std::string& err) {
    if (!ready_) { err = "VkBridge not ready"; return nullptr; }
    if (impl_->gtt.mem != VK_NULL_HANDLE) { err = "GTT arena already allocated"; return nullptr; }
    // memory type: HOST_VISIBLE | HOST_COHERENT | HOST_CACHED (RADV GTT cached), falling back to
    // coherent-only / visible-only, always heap 0 (system memory behind the GTT aperture).
    uint32_t mt = UINT32_MAX;
    const auto want = [&](uint32_t bits, VkMemoryPropertyFlags need) {
        for (uint32_t i = 0; i < impl_->mem_props.memoryTypeCount && mt == UINT32_MAX; ++i)
            if ((bits & (1u << i)) &&
                (impl_->mem_props.memoryTypes[i].propertyFlags & need) == need)
                mt = i;
    };
    VkBuffer probe = VK_NULL_HANDLE;
    VkBufferCreateInfo pbi{};
    pbi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    pbi.size = 4096;
    pbi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    vkCreateBuffer(impl_->device, &pbi, nullptr, &probe);
    VkMemoryRequirements req{};
    if (probe != VK_NULL_HANDLE) {
        vkGetBufferMemoryRequirements(impl_->device, probe, &req);
        vkDestroyBuffer(impl_->device, probe, nullptr);
    }
    const uint32_t bits = req.memoryTypeBits;
    want(bits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                   VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    want(bits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    want(bits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    if (mt == UINT32_MAX) { err = "No GTT memory type"; return nullptr; }
    // Slack past the arena's last chunk: a chunk buffer's requirements size can round up past its span,
    // and the last chunk may end exactly at the arena's end.
    const size_t slack = 64ull << 20;
    const size_t alloc_bytes = ((bytes + slack + 4095u) & ~size_t(4095u));
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = alloc_bytes;
    mai.memoryTypeIndex = mt;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (vkAllocateMemory(impl_->device, &mai, nullptr, &mem) != VK_SUCCESS) {
        err = "vkAllocateMemory(GTT arena) failed";
        return nullptr;
    }
    void* ptr = nullptr;
    if (vkMapMemory(impl_->device, mem, 0, alloc_bytes, 0, &ptr) != VK_SUCCESS) {
        vkFreeMemory(impl_->device, mem, nullptr);
        err = "vkMapMemory(GTT arena) failed";
        return nullptr;
    }
    impl_->gtt.mem = mem;
    impl_->gtt.ptr = ptr;
    impl_->gtt.size = alloc_bytes;
    std::ofstream df("/tmp/basalt_vk_gtt.log", std::ios::app);
    if (df)
        df << "GTT_ARENA bytes=" << bytes << " alloc_bytes=" << alloc_bytes << " mem_type=" << mt
           << " ptr=" << ptr << " (native GTT: no userptr imports)\n";
    // Hand the arena out one page into the mapping: decode reads a few bytes before the arena base
    // (an alignment read that other allocators tolerate) and the mapping must cover it.
    return static_cast<char*>(ptr) + 4096u;
}

void VkBridge::free_gtt_arena(void* ptr) {
    if (!impl_ || ptr == nullptr || impl_->gtt.ptr == nullptr) return;
    // The arena is handed out one page into the mapping; both the raw base and the handed-out pointer free it.
    if (impl_->gtt.ptr != ptr && static_cast<char*>(impl_->gtt.ptr) + 4096u != static_cast<char*>(ptr)) return;
    if (impl_->device != VK_NULL_HANDLE) {
        vkUnmapMemory(impl_->device, impl_->gtt.mem);
        vkFreeMemory(impl_->device, impl_->gtt.mem, nullptr);
    }
    impl_->gtt = Impl::GttArena{};
}

bool VkBridge::dispatch_matvec(int layer,
                               uint32_t M,
                               uint32_t num_blocks,
                               const uint32_t* expert_byte_offs,
                               uint32_t num_active,
                               const int8_t* x_q,
                               const float* x_d,
                               float* out_y,
                               std::string& err) {
    if (!has_layer(layer)) {
        err = "Layer not registered with VkBridge";
        return false;
    }
    if (num_active == 0) return true;

    const size_t off_bytes = num_active * sizeof(uint32_t);
    const size_t xq_bytes  = static_cast<size_t>(num_blocks) * 64u;
    const size_t xd_bytes  = static_cast<size_t>(num_blocks) * 2u * sizeof(float);
    const size_t out_bytes = static_cast<size_t>(num_active) * M * sizeof(float);

    if (off_bytes > impl_->buf_off.size || xq_bytes > impl_->buf_xq.size ||
        xd_bytes > impl_->buf_xd.size || out_bytes > impl_->buf_out.size) {
        err = "Dispatch exceeds persistent I/O buffer size";
        return false;
    }

    std::memcpy(impl_->buf_off.ptr, expert_byte_offs, off_bytes);
    std::memcpy(impl_->buf_xq.ptr, x_q, xq_bytes);
    std::memcpy(impl_->buf_xd.ptr, x_d, xd_bytes);

    auto& lb = impl_->layers[static_cast<size_t>(layer)];
    VkDescriptorBufferInfo dbis[5] = {
        {lb.buffer,            0, lb.size},
        {impl_->buf_off.buffer, 0, impl_->buf_off.size},
        {impl_->buf_xq.buffer,  0, impl_->buf_xq.size},
        {impl_->buf_xd.buffer,  0, impl_->buf_xd.size},
        {impl_->buf_out.buffer, 0, impl_->buf_out.size},
    };
    VkWriteDescriptorSet writes[5]{};
    for (uint32_t i = 0; i < 5; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = impl_->ds;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &dbis[i];
    }
    vkUpdateDescriptorSets(impl_->device, 5, writes, 0, nullptr);

    PushConstants pc{M, num_blocks, num_active, 0};
    vkResetCommandBuffer(impl_->cmd, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    vkBeginCommandBuffer(impl_->cmd, &bi);
    vkCmdBindPipeline(impl_->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeline);
    vkCmdBindDescriptorSets(impl_->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pl, 0, 1, &impl_->ds, 0, nullptr);
    vkCmdPushConstants(impl_->cmd, impl_->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(impl_->cmd, (M + 3u) / 4u, num_active, 1);
    vkEndCommandBuffer(impl_->cmd);

    vkResetFences(impl_->device, 1, &impl_->fence);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &impl_->cmd;
    if (vkQueueSubmit(impl_->queue, 1, &si, impl_->fence) != VK_SUCCESS ||
        vkWaitForFences(impl_->device, 1, &impl_->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        err = "vkQueueSubmit/vkWaitForFences failed";
        return false;
    }

    std::memcpy(out_y, impl_->buf_out.ptr, out_bytes);
    return true;
}

void VkBridge::shutdown() {
    if (!impl_) return;
    if (impl_->device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(impl_->device);
        for (auto& s : impl_->ring) {
            impl_->destroy_buf(s.buf_off);
            impl_->destroy_buf(s.buf_xq);
            impl_->destroy_buf(s.buf_xd);
            impl_->destroy_buf(s.buf_mid);
            impl_->destroy_buf(s.buf_out);
            if (s.fence != VK_NULL_HANDLE) vkDestroyFence(impl_->device, s.fence, nullptr);
        }
        if (impl_->batch_fence != VK_NULL_HANDLE) vkDestroyFence(impl_->device, impl_->batch_fence, nullptr);
        if (impl_->batch_done_mem != VK_NULL_HANDLE) {
            vkUnmapMemory(impl_->device, impl_->batch_done_mem);
            impl_->batch_done_ptr = nullptr;
        }
        if (impl_->batch_done_buf != VK_NULL_HANDLE) {
            vkDestroyBuffer(impl_->device, impl_->batch_done_buf, nullptr);
            impl_->batch_done_buf = VK_NULL_HANDLE;
        }
        if (impl_->batch_done_mem != VK_NULL_HANDLE) {
            vkFreeMemory(impl_->device, impl_->batch_done_mem, nullptr);
            impl_->batch_done_mem = VK_NULL_HANDLE;
        }
        if (impl_->ts_pool != VK_NULL_HANDLE) vkDestroyQueryPool(impl_->device, impl_->ts_pool, nullptr);
        if (impl_->dpool_ring != VK_NULL_HANDLE) vkDestroyDescriptorPool(impl_->device, impl_->dpool_ring, nullptr);
        for (auto& kv : impl_->zc_cache) impl_->destroy_buf(kv.second);
        impl_->zc_cache.clear();
        for (auto& lb : impl_->layers) impl_->destroy_buf(lb);
        if (impl_->gtt.mem != VK_NULL_HANDLE) {
            vkUnmapMemory(impl_->device, impl_->gtt.mem);
            vkFreeMemory(impl_->device, impl_->gtt.mem, nullptr);
            impl_->gtt = Impl::GttArena{};
        }
        impl_->destroy_buf(impl_->buf_w_2p);
        impl_->destroy_buf(impl_->buf_mid_2p);
        if (impl_->dpool_2p != VK_NULL_HANDLE) vkDestroyDescriptorPool(impl_->device, impl_->dpool_2p, nullptr);
        if (impl_->pipe_gu != VK_NULL_HANDLE) vkDestroyPipeline(impl_->device, impl_->pipe_gu, nullptr);
        if (impl_->pipe_dn != VK_NULL_HANDLE) vkDestroyPipeline(impl_->device, impl_->pipe_dn, nullptr);
        if (impl_->sm_gu != VK_NULL_HANDLE) vkDestroyShaderModule(impl_->device, impl_->sm_gu, nullptr);
        if (impl_->sm_dn != VK_NULL_HANDLE) vkDestroyShaderModule(impl_->device, impl_->sm_dn, nullptr);
        if (impl_->pl_gu != VK_NULL_HANDLE) vkDestroyPipelineLayout(impl_->device, impl_->pl_gu, nullptr);
        if (impl_->pl_dn != VK_NULL_HANDLE) vkDestroyPipelineLayout(impl_->device, impl_->pl_dn, nullptr);
        if (impl_->dsl_gu != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(impl_->device, impl_->dsl_gu, nullptr);
        if (impl_->dsl_dn != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(impl_->device, impl_->dsl_dn, nullptr);
        impl_->destroy_buf(impl_->buf_off);
        impl_->destroy_buf(impl_->buf_xq);
        impl_->destroy_buf(impl_->buf_xd);
        impl_->destroy_buf(impl_->buf_out);
        if (impl_->fence != VK_NULL_HANDLE) vkDestroyFence(impl_->device, impl_->fence, nullptr);
        if (impl_->cpool != VK_NULL_HANDLE) vkDestroyCommandPool(impl_->device, impl_->cpool, nullptr);
        if (impl_->dpool != VK_NULL_HANDLE) vkDestroyDescriptorPool(impl_->device, impl_->dpool, nullptr);
        if (impl_->pipeline != VK_NULL_HANDLE) vkDestroyPipeline(impl_->device, impl_->pipeline, nullptr);
        if (impl_->sm != VK_NULL_HANDLE) vkDestroyShaderModule(impl_->device, impl_->sm, nullptr);
        if (impl_->pl != VK_NULL_HANDLE) vkDestroyPipelineLayout(impl_->device, impl_->pl, nullptr);
        if (impl_->dsl != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(impl_->device, impl_->dsl, nullptr);
        vkDestroyDevice(impl_->device, nullptr);
    }
    if (impl_->instance != VK_NULL_HANDLE) vkDestroyInstance(impl_->instance, nullptr);
    delete impl_;
    impl_ = nullptr;
    ready_ = false;
}

namespace {
std::atomic<bool> g_vk_offload_enabled{false};
std::atomic<int> g_vk_no_spin{-1};
std::atomic<int> g_vk_max_nt{8};
std::atomic<bool> g_vk_ts_enabled{false};
std::atomic<int> g_vk_fence_spin{2};
std::atomic<int> g_vk_min_k{1};
std::atomic<int> g_vk_min_pairs{1};

float fp16_to_fp32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h >> 15) & 1u;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t man  = h & 0x3FFu;
    uint32_t f = 0;
    if (exp == 0) {
        if (man == 0) {
            f = sign << 31;
        } else {
            exp = 127 - 15 + 1;
            while (!(man & 0x400u)) { man <<= 1; --exp; }
            man &= 0x3FFu;
            f = (sign << 31) | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        f = (sign << 31) | 0x7F800000u | (man << 13);
    } else {
        f = (sign << 31) | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}
} // namespace

namespace {
struct RecordedSpan {
    void* ptr = nullptr;
    size_t size = 0;
};
std::vector<RecordedSpan> g_recorded_spans;
} // namespace

extern "C" void basalt_record_vk_ram_span(int layer, void* ptr, size_t size_bytes) {
    if (layer < 0 || !ptr || size_bytes == 0) return;
    if (g_recorded_spans.size() <= static_cast<size_t>(layer)) {
        g_recorded_spans.resize(static_cast<size_t>(layer) + 1);
    }
    g_recorded_spans[static_cast<size_t>(layer)] = {ptr, size_bytes};
}

VkBridge& global_vk_bridge() {
    static VkBridge inst;
    return inst;
}

static size_t compute_dynamic_gtt_budget(size_t& out_gtt_free, size_t& out_ram_avail, size_t& out_ram_reserve) {
    out_gtt_free = 0;
    out_ram_avail = 0;
    out_ram_reserve = 4ull << 30;
    if (const char* env_res = std::getenv("BASALT_RAM_RESERVE_MIB")) {
        char* endp = nullptr;
        unsigned long long mib = std::strtoull(env_res, &endp, 10);
        if (endp != env_res && mib > 0) out_ram_reserve = static_cast<size_t>(mib) << 20;
    }

    bool have_gtt = false;
    for (int i = 0; i < 8; ++i) {
        std::string base = "/sys/class/drm/card" + std::to_string(i) + "/device/";
        std::ifstream ft(base + "mem_info_gtt_total");
        std::ifstream fu(base + "mem_info_gtt_used");
        if (!ft || !fu) continue;
        unsigned long long total = 0, used = 0;
        if ((ft >> total) && (fu >> used) && total > 0) {
            size_t free_b = (total > used) ? static_cast<size_t>(total - used) : 0;
            if (!have_gtt || free_b > out_gtt_free) {
                out_gtt_free = free_b;
                have_gtt = true;
            }
        }
    }

    bool have_ram = false;
    if (std::ifstream fm("/proc/meminfo"); fm) {
        std::string key;
        unsigned long long val_kb = 0;
        std::string unit;
        while (fm >> key >> val_kb >> unit) {
            if (key == "MemAvailable:") {
                out_ram_avail = static_cast<size_t>(val_kb) * 1024ull;
                have_ram = true;
                break;
            }
        }
    }

    if (!have_gtt || !have_ram) {
        return 13ull << 30;  // safe fallback only if sysfs/procfs unreadable
    }
    const size_t gtt_margin = 1ull << 30;
    const size_t gtt_cap = (out_gtt_free > gtt_margin) ? (out_gtt_free - gtt_margin) : 0;
    const size_t ram_cap = (out_ram_avail > out_ram_reserve) ? (out_ram_avail - out_ram_reserve) : 0;
    return std::min(gtt_cap, ram_cap);
}

// The expert complement's arena lives in one native GTT allocation: the mapped pointer is handed straight
// to the loader (no userptr import) and vk_bridge binds the per-chunk buffers over the same VkDeviceMemory.
extern "C" void* basalt_alloc_vk_gtt_arena(size_t bytes) {
    if (!is_vk_offload_enabled() || bytes == 0) return nullptr;
    if (std::getenv("BASALT_VK_NO_GTT") != nullptr) return nullptr;   // A/B: the userptr import path
    size_t gtt_free = 0, ram_avail = 0, ram_reserve = 0;
    const size_t budget = compute_dynamic_gtt_budget(gtt_free, ram_avail, ram_reserve);
    if (std::ofstream diag("/tmp/basalt_vk_diag.log", std::ios::app); diag) {
        diag << "gtt_guard req=" << bytes
             << " gtt_free=" << gtt_free
             << " ram_avail=" << ram_avail
             << " ram_reserve=" << ram_reserve
             << " budget=" << budget
             << " allow=" << (bytes <= budget ? 1 : 0) << "\n";
    }
    if (bytes > budget) return nullptr;
    VkBridge& b = global_vk_bridge();
    if (!b.is_ready()) {
        std::string aerr;
        if (!b.init(BASALT_VK_SPV_PATH, aerr)) return nullptr;
    }
    std::string gerr;
    return b.alloc_gtt_arena(bytes, gerr);
}

extern "C" void basalt_free_vk_gtt_arena(void* ptr) {
    global_vk_bridge().free_gtt_arena(ptr);
}

bool VkBridge::init_2pass(const std::string& gate_up_spv, const std::string& down_spv, std::string& err) {
    if (!ready_) { err = "VkBridge::init must be called before init_2pass"; return false; }
    if (impl_->ready_2pass) return true;

    struct PC1 { uint32_t n_ff, nb_embd, num_active, up_off_u32, tail_off_u32, nt; };
    struct PC2 { uint32_t n_embd, nb_ff, num_active, down_off_u32, tail_off_u32, n_ff, nt; };

    VkDescriptorSetLayoutBinding b1[5]{}, b2[4]{};
    for (uint32_t i = 0; i < 5; ++i) b1[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    for (uint32_t i = 0; i < 4; ++i) b2[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};

    VkDescriptorSetLayoutCreateInfo lc1{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 5, b1};
    VkDescriptorSetLayoutCreateInfo lc2{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 4, b2};
    if (vkCreateDescriptorSetLayout(impl_->device, &lc1, nullptr, &impl_->dsl_gu) != VK_SUCCESS ||
        vkCreateDescriptorSetLayout(impl_->device, &lc2, nullptr, &impl_->dsl_dn) != VK_SUCCESS) {
        err = "init_2pass: descriptor set layout failed";
        return false;
    }

    VkPushConstantRange pr1{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC1)};
    VkPushConstantRange pr2{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC2)};
    VkPipelineLayoutCreateInfo plc1{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &impl_->dsl_gu, 1, &pr1};
    VkPipelineLayoutCreateInfo plc2{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &impl_->dsl_dn, 1, &pr2};
    if (vkCreatePipelineLayout(impl_->device, &plc1, nullptr, &impl_->pl_gu) != VK_SUCCESS ||
        vkCreatePipelineLayout(impl_->device, &plc2, nullptr, &impl_->pl_dn) != VK_SUCCESS) {
        err = "init_2pass: pipeline layout failed";
        return false;
    }

    auto make_p = [&](const std::string& path, VkPipelineLayout pl, VkShaderModule& sm_out, VkPipeline& p_out) -> bool {
        auto spv = read_binary(path);
        if (spv.empty()) { err = "Failed to read SPIR-V: " + path; return false; }
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spv.size(),
                                      reinterpret_cast<const uint32_t*>(spv.data())};
        if (vkCreateShaderModule(impl_->device, &smci, nullptr, &sm_out) != VK_SUCCESS) {
            err = "vkCreateShaderModule failed for " + path; return false;
        }
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, 32};
        VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &sg, 0,
                                           VK_SHADER_STAGE_COMPUTE_BIT, sm_out, "main", nullptr};
        VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0, st, pl, VK_NULL_HANDLE, 0};
        if (vkCreateComputePipelines(impl_->device, VK_NULL_HANDLE, 1, &cp, nullptr, &p_out) != VK_SUCCESS) {
            err = "vkCreateComputePipelines failed for " + path; return false;
        }
        return true;
    };
    if (!make_p(gate_up_spv, impl_->pl_gu, impl_->sm_gu, impl_->pipe_gu) ||
        !make_p(down_spv, impl_->pl_dn, impl_->sm_dn, impl_->pipe_dn)) {
        return false;
    }

    if (!impl_->alloc_io_buf(16u * 1024u * 1024u, impl_->buf_w_2p, err) ||
        !impl_->alloc_io_buf(64u * 16384u * sizeof(float), impl_->buf_mid_2p, err)) {
        return false;
    }

    VkDescriptorPoolSize psz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 9};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 2, 1, &psz};
    vkCreateDescriptorPool(impl_->device, &dpci, nullptr, &impl_->dpool_2p);
    VkDescriptorSetLayout dsls[2] = {impl_->dsl_gu, impl_->dsl_dn};
    VkDescriptorSet dss[2]{};
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, impl_->dpool_2p, 2, dsls};
    vkAllocateDescriptorSets(impl_->device, &dsai, dss);
    impl_->ds_gu = dss[0];
    impl_->ds_dn = dss[1];

    VkDescriptorBufferInfo di1[5] = {
        {impl_->buf_w_2p.buffer, 0, impl_->buf_w_2p.size},
        {impl_->buf_off.buffer,  0, impl_->buf_off.size},
        {impl_->buf_xq.buffer,   0, impl_->buf_xq.size},
        {impl_->buf_xd.buffer,   0, impl_->buf_xd.size},
        {impl_->buf_mid_2p.buffer, 0, impl_->buf_mid_2p.size},
    };
    VkDescriptorBufferInfo di2[4] = {
        {impl_->buf_w_2p.buffer,   0, impl_->buf_w_2p.size},
        {impl_->buf_off.buffer,    0, impl_->buf_off.size},
        {impl_->buf_mid_2p.buffer, 0, impl_->buf_mid_2p.size},
        {impl_->buf_out.buffer,    0, impl_->buf_out.size},
    };
    VkWriteDescriptorSet ws[9]{};
    for (int i = 0; i < 5; ++i)
        ws[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, impl_->ds_gu, (uint32_t) i, 0, 1,
                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &di1[i], nullptr};
    for (int i = 0; i < 4; ++i)
        ws[5 + i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, impl_->ds_dn, (uint32_t) i, 0, 1,
                     VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &di2[i], nullptr};
    vkUpdateDescriptorSets(impl_->device, 9, ws, 0, nullptr);

    // Import all recorded per-layer ram_[l] spans ONCE at startup (zero vkAllocateMemory during decode).
    {
        std::ofstream df("/tmp/basalt_vk_diag.log", std::ios::trunc);
        if (df) {
            uint32_t qfc2 = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(impl_->phys, &qfc2, nullptr);
            std::vector<VkQueueFamilyProperties> qfs2(qfc2);
            vkGetPhysicalDeviceQueueFamilyProperties(impl_->phys, &qfc2, qfs2.data());
            df << "INIT_2PASS recorded_spans=" << g_recorded_spans.size() << "\n";
            df << "QUEUE family=" << impl_->qf_idx << " of " << qfc2
               << " (RADV PHOENIX: family 1 = async compute COMPUTE|TRANSFER|SPARSE no-GRAPHICS, family 0 = general)\n";
            for (uint32_t i = 0; i < qfc2; ++i) {
                df << "QUEUE fam=" << i << " flags=";
                if (qfs2[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) df << "GRAPHICS ";
                if (qfs2[i].queueFlags & VK_QUEUE_COMPUTE_BIT) df << "COMPUTE ";
                if (qfs2[i].queueFlags & VK_QUEUE_TRANSFER_BIT) df << "TRANSFER ";
                if (qfs2[i].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT) df << "SPARSE ";
                df << " count=" << qfs2[i].queueCount << "\n";
            }
            df << "LIMITS maxStorageBufferRange=" << impl_->max_ssbo_range << "\n";
        }
    }
    for (size_t l = 0; l < g_recorded_spans.size(); ++l) {
        if (g_recorded_spans[l].ptr && g_recorded_spans[l].size > 0) {
            std::string lerr;
            bool ok = register_layer(static_cast<int>(l), g_recorded_spans[l].ptr, g_recorded_spans[l].size, lerr);
            std::ofstream df("/tmp/basalt_vk_diag.log", std::ios::app);
            if (df) df << "REGISTER layer=" << l << " ptr=" << g_recorded_spans[l].ptr
                       << " sz=" << g_recorded_spans[l].size << " ok=" << ok << " err=" << lerr << "\n";
        }
    }

    {
        unsigned long long total = 0;
        for (const auto& lb : impl_->layers) total += lb.size;
        std::ofstream df("/tmp/basalt_vk_diag.log", std::ios::app);
        if (df)
            df << "USERPTR imported_layers=" << impl_->layers.size() << " bytes=" << total
               << " pages=" << (total / 4096u)
               << " note: amdgpu validates/refreshes every HOST_POINTER page of the bound buffers around each "
                  "vkQueueSubmit ioctl; nvfp4_vk_bench holds ~128 MiB (32,768 pages) so its submit_us stays in the "
                  "tens of us, while the server binds ~8 GiB (~2,097,152 pages) and pays ~2.7 ms per submit - the "
                  "cost scales with the userptr page count, not with the RADV queue family (batching all eligible "
                  "experts of a layer into ONE submit divides it by K)\n";
    }

    // Allocate N=8 ring slots (each with own cmd, fence, descriptor sets, and I/O buffers)
    VkDescriptorPoolSize rpsz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 9u * VkBridge::kRingSlots};
    VkDescriptorPoolCreateInfo rdpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0,
                                     2u * VkBridge::kRingSlots, 1, &rpsz};
    vkCreateDescriptorPool(impl_->device, &rdpci, nullptr, &impl_->dpool_ring);
    for (int k = 0; k < VkBridge::kRingSlots; ++k) {
        auto& s = impl_->ring[k];
        if (!impl_->alloc_io_buf(64 * sizeof(uint32_t), s.buf_off, err) ||
            !impl_->alloc_io_buf(static_cast<size_t>(kMaxBatchNt) * 16384u * sizeof(int8_t), s.buf_xq, err) ||
            !impl_->alloc_io_buf(static_cast<size_t>(kMaxBatchNt) * 1024u * sizeof(float), s.buf_xd, err) ||
            !impl_->alloc_io_buf(static_cast<size_t>(kMaxBatchNt) * 8192u * sizeof(float), s.buf_mid, err) ||
            !impl_->alloc_io_buf(static_cast<size_t>(kMaxBatchNt) * 8192u * sizeof(float), s.buf_out, err)) {
            return false;
        }
        VkCommandBufferAllocateInfo rcba{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                         impl_->cpool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        vkAllocateCommandBuffers(impl_->device, &rcba, &s.cmd);
        VkFenceCreateInfo rfci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        vkCreateFence(impl_->device, &rfci, nullptr, &s.fence);
        VkDescriptorSetLayout rdsls[2] = {impl_->dsl_gu, impl_->dsl_dn};
        VkDescriptorSet rdss[2]{};
        VkDescriptorSetAllocateInfo rdsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr,
                                          impl_->dpool_ring, 2, rdsls};
        vkAllocateDescriptorSets(impl_->device, &rdsai, rdss);
        s.ds_gu = rdss[0];
        s.ds_dn = rdss[1];
        VkDescriptorBufferInfo rdi1[5] = {
            {impl_->buf_w_2p.buffer, 0, impl_->buf_w_2p.size},
            {s.buf_off.buffer, 0, s.buf_off.size},
            {s.buf_xq.buffer, 0, s.buf_xq.size},
            {s.buf_xd.buffer, 0, s.buf_xd.size},
            {s.buf_mid.buffer, 0, s.buf_mid.size},
        };
        VkDescriptorBufferInfo rdi2[4] = {
            {impl_->buf_w_2p.buffer, 0, impl_->buf_w_2p.size},
            {s.buf_off.buffer, 0, s.buf_off.size},
            {s.buf_mid.buffer, 0, s.buf_mid.size},
            {s.buf_out.buffer, 0, s.buf_out.size},
        };
        VkWriteDescriptorSet rws[9]{};
        for (int i = 0; i < 5; ++i)
            rws[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s.ds_gu, (uint32_t) i, 0, 1,
                      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &rdi1[i], nullptr};
        for (int i = 0; i < 4; ++i)
            rws[5 + i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s.ds_dn, (uint32_t) i, 0, 1,
                          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &rdi2[i], nullptr};
        vkUpdateDescriptorSets(impl_->device, 9, rws, 0, nullptr);
    }

    // The layer-batch command buffer + fence (one vkQueueSubmit per layer call).
    {
        VkCommandBufferAllocateInfo bcba{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                         impl_->cpool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        vkAllocateCommandBuffers(impl_->device, &bcba, &impl_->batch_cmd);
        VkFenceCreateInfo bfci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        vkCreateFence(impl_->device, &bfci, nullptr, &impl_->batch_fence);

        // Optional native GTT HOST_COHERENT done flag (never fails init).
        VkBufferCreateInfo dbci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, 4096,
                                VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        if (vkCreateBuffer(impl_->device, &dbci, nullptr, &impl_->batch_done_buf) == VK_SUCCESS) {
            VkMemoryRequirements dreq{};
            vkGetBufferMemoryRequirements(impl_->device, impl_->batch_done_buf, &dreq);
            uint32_t dmt = find_mem_type(impl_->mem_props, dreq.memoryTypeBits,
                                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                         VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
            if (dmt == UINT32_MAX) {
                dmt = find_mem_type(impl_->mem_props, dreq.memoryTypeBits,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            }
            if (dmt != UINT32_MAX) {
                VkMemoryAllocateInfo dmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, dreq.size, dmt};
                if (vkAllocateMemory(impl_->device, &dmai, nullptr, &impl_->batch_done_mem) == VK_SUCCESS &&
                    vkBindBufferMemory(impl_->device, impl_->batch_done_buf, impl_->batch_done_mem, 0) == VK_SUCCESS) {
                    void* mp = nullptr;
                    if (vkMapMemory(impl_->device, impl_->batch_done_mem, 0, 4096, 0, &mp) == VK_SUCCESS) {
                        std::memset(mp, 0, 4096);
                        impl_->batch_done_ptr = reinterpret_cast<volatile uint32_t*>(mp);
                    }
                }
            }
            if (!impl_->batch_done_ptr) {
                if (impl_->batch_done_buf != VK_NULL_HANDLE) vkDestroyBuffer(impl_->device, impl_->batch_done_buf, nullptr);
                if (impl_->batch_done_mem != VK_NULL_HANDLE) vkFreeMemory(impl_->device, impl_->batch_done_mem, nullptr);
                impl_->batch_done_buf = VK_NULL_HANDLE;
                impl_->batch_done_mem = VK_NULL_HANDLE;
            }
        }
        if (impl_->ts_ok) {
            VkQueryPoolCreateInfo qpci{};
            qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qpci.queryCount = 3;
            if (vkCreateQueryPool(impl_->device, &qpci, nullptr, &impl_->ts_pool) != VK_SUCCESS) {
                impl_->ts_pool = VK_NULL_HANDLE;
                impl_->ts_ok = false;
            }
        }
    }

    impl_->ready_2pass = true;
    return true;
}

bool VkBridge::dispatch_expert_2pass(const void* expert_blob,
                                     size_t expert_bytes,
                                     uint32_t n_embd,
                                     uint32_t n_ff,
                                     uint32_t up_off_bytes,
                                     uint32_t down_off_bytes,
                                     uint32_t tail_off_bytes,
                                     const void* q8_0_act,
                                     float* out_y,
                                     std::string& err) {
    if (!impl_ || !impl_->ready_2pass) { err = "2-pass pipeline not ready"; return false; }
    if (expert_bytes > impl_->buf_w_2p.size || n_embd % 64u != 0u || n_ff % 64u != 0u) {
        err = "Invalid expert geometry for 2-pass dispatch";
        return false;
    }
    const uint32_t nb_embd = n_embd / 64u;
    const uint32_t nb_ff   = n_ff / 64u;

    // Lookup pre-imported per-layer ram_[l] buffer (zero vkAllocateMemory and zero memcpy during decode).
    VkBuffer w_buf = impl_->buf_w_2p.buffer;
    VkDeviceSize w_sz = impl_->buf_w_2p.size;
    uint32_t off_in_buf = 0u;
    bool found_layer = false;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(expert_blob);
    for (const auto& lb : impl_->layers) {
        if (lb.buffer == VK_NULL_HANDLE || !lb.ptr) continue;
        const uintptr_t base = reinterpret_cast<uintptr_t>(lb.ptr);
        if (addr >= base && (addr - base + expert_bytes) <= lb.size) {
            const uint32_t off = static_cast<uint32_t>(addr - base);
            if ((off & 3u) == 0u) {
                w_buf = lb.buffer;
                w_sz = lb.size;
                off_in_buf = off;
                found_layer = true;
                break;
            }
        }
    }
    if (!found_layer) {
        static std::atomic<int> diag_cnt{0};
        if (diag_cnt.fetch_add(1, std::memory_order_relaxed) < 3) {
            std::ofstream df("/tmp/basalt_vk_diag.log", std::ios::app);
            if (df) {
                df << "REJECTED blob=" << expert_blob << " bytes=" << expert_bytes
                   << " n_embd=" << n_embd << " n_ff=" << n_ff
                   << " recorded_spans=" << g_recorded_spans.size()
                   << " imported_layers=" << impl_->layers.size();
                if (!impl_->layers.empty() && impl_->layers[0].ptr) {
                    df << " layer0=[" << impl_->layers[0].ptr << ", sz=" << impl_->layers[0].size << ")";
                }
                df << "\n";
            }
        }
        err = "Layer not registered for zero-copy ring submit";
        return false;
    }

    if (w_buf != impl_->last_w_buf) {
        VkDescriptorBufferInfo dbi_w{w_buf, 0, w_sz};
        VkWriteDescriptorSet uw[2]{
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, impl_->ds_gu, 0, 0, 1,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbi_w, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, impl_->ds_dn, 0, 0, 1,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbi_w, nullptr},
        };
        vkUpdateDescriptorSets(impl_->device, 2, uw, 0, nullptr);
        impl_->last_w_buf = w_buf;
    }

    static_cast<uint32_t*>(impl_->buf_off.ptr)[0] = off_in_buf;
    unpack_q8_0_to_soa(q8_0_act, nb_embd * 2u,
                       static_cast<int8_t*>(impl_->buf_xq.ptr),
                       static_cast<float*>(impl_->buf_xd.ptr));

    struct PC1 { uint32_t n_ff, nb_embd, num_active, up_off_u32, tail_off_u32, nt; };
    struct PC2 { uint32_t n_embd, nb_ff, num_active, down_off_u32, tail_off_u32, n_ff, nt; };
    PC1 pc1{n_ff, nb_embd, 1u, up_off_bytes / 4u, tail_off_bytes / 4u, 1u};
    PC2 pc2{n_embd, nb_ff, 1u, down_off_bytes / 4u, tail_off_bytes / 4u, n_ff, 1u};

    vkResetCommandBuffer(impl_->cmd, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr};
    vkBeginCommandBuffer(impl_->cmd, &bi);
    vkCmdBindPipeline(impl_->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipe_gu);
    vkCmdBindDescriptorSets(impl_->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pl_gu, 0, 1, &impl_->ds_gu, 0, nullptr);
    vkCmdPushConstants(impl_->cmd, impl_->pl_gu, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc1), &pc1);
    vkCmdDispatch(impl_->cmd, (n_ff + 3u) / 4u, 1u, 1u);

    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
    vkCmdPipelineBarrier(impl_->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);

    vkCmdBindPipeline(impl_->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipe_dn);
    vkCmdBindDescriptorSets(impl_->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pl_dn, 0, 1, &impl_->ds_dn, 0, nullptr);
    vkCmdPushConstants(impl_->cmd, impl_->pl_dn, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2), &pc2);
    const uint32_t dn_rows_per_wg = (nb_ff <= 10u) ? 12u : 4u;
    vkCmdDispatch(impl_->cmd, (n_embd + dn_rows_per_wg - 1u) / dn_rows_per_wg, 1u, 1u);
    vkEndCommandBuffer(impl_->cmd);

    vkResetFences(impl_->device, 1, &impl_->fence);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &impl_->cmd, 0, nullptr};
    if (vkQueueSubmit(impl_->queue, 1, &si, impl_->fence) != VK_SUCCESS ||
        vkWaitForFences(impl_->device, 1, &impl_->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        err = "2-pass submit/wait failed";
        return false;
    }
    std::memcpy(out_y, impl_->buf_out.ptr, static_cast<size_t>(n_embd) * sizeof(float));
    return true;
}

bool VkBridge::submit_expert_2pass_async(const void* expert_blob,
                                         size_t expert_bytes,
                                         uint32_t n_embd,
                                         uint32_t n_ff,
                                         uint32_t up_off_bytes,
                                         uint32_t down_off_bytes,
                                         uint32_t tail_off_bytes,
                                         const void* q8_0_act,
                                         std::string& err) {
    if (!impl_ || !impl_->ready_2pass) { err = "2-pass pipeline not ready"; return false; }
    if (expert_bytes > impl_->buf_w_2p.size || n_embd % 64u != 0u || n_ff % 64u != 0u) {
        err = "Invalid expert geometry for 2-pass async submit";
        return false;
    }
    const uint32_t nb_embd = n_embd / 64u;
    const uint32_t nb_ff   = n_ff / 64u;

    VkBuffer w_buf = impl_->buf_w_2p.buffer;
    VkDeviceSize w_sz = impl_->buf_w_2p.size;
    uint32_t off_in_buf = 0u;
    bool found_layer = false;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(expert_blob);
    for (const auto& lb : impl_->layers) {
        if (lb.buffer == VK_NULL_HANDLE || !lb.ptr) continue;
        const uintptr_t base = reinterpret_cast<uintptr_t>(lb.ptr);
        if (addr >= base && (addr - base + expert_bytes) <= lb.size) {
            const uint32_t off = static_cast<uint32_t>(addr - base);
            if ((off & 3u) == 0u) {
                w_buf = lb.buffer;
                w_sz = lb.size;
                off_in_buf = off;
                found_layer = true;
                break;
            }
        }
    }
    if (!found_layer) {
        static std::atomic<int> diag_cnt{0};
        if (diag_cnt.fetch_add(1, std::memory_order_relaxed) < 3) {
            std::ofstream df("/tmp/basalt_vk_diag.log", std::ios::app);
            if (df) {
                df << "REJECTED blob=" << expert_blob << " bytes=" << expert_bytes
                   << " n_embd=" << n_embd << " n_ff=" << n_ff
                   << " recorded_spans=" << g_recorded_spans.size()
                   << " imported_layers=" << impl_->layers.size();
                if (!impl_->layers.empty() && impl_->layers[0].ptr) {
                    df << " layer0=[" << impl_->layers[0].ptr << ", sz=" << impl_->layers[0].size << ")";
                }
                df << "\n";
            }
        }
        err = "Layer not registered for zero-copy ring submit";
        return false;
    }

    if (w_buf != impl_->last_w_buf) {
        VkDescriptorBufferInfo dbi_w{w_buf, 0, w_sz};
        VkWriteDescriptorSet uw[2]{
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, impl_->ds_gu, 0, 0, 1,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbi_w, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, impl_->ds_dn, 0, 0, 1,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbi_w, nullptr},
        };
        vkUpdateDescriptorSets(impl_->device, 2, uw, 0, nullptr);
        impl_->last_w_buf = w_buf;
    }

    static_cast<uint32_t*>(impl_->buf_off.ptr)[0] = off_in_buf;
    unpack_q8_0_to_soa(q8_0_act, nb_embd * 2u,
                       static_cast<int8_t*>(impl_->buf_xq.ptr),
                       static_cast<float*>(impl_->buf_xd.ptr));

    struct PC1 { uint32_t n_ff, nb_embd, num_active, up_off_u32, tail_off_u32, nt; };
    struct PC2 { uint32_t n_embd, nb_ff, num_active, down_off_u32, tail_off_u32, n_ff, nt; };
    PC1 pc1{n_ff, nb_embd, 1u, up_off_bytes / 4u, tail_off_bytes / 4u, 1u};
    PC2 pc2{n_embd, nb_ff, 1u, down_off_bytes / 4u, tail_off_bytes / 4u, n_ff, 1u};

    vkResetCommandBuffer(impl_->cmd, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr};
    vkBeginCommandBuffer(impl_->cmd, &bi);
    vkCmdBindPipeline(impl_->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipe_gu);
    vkCmdBindDescriptorSets(impl_->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pl_gu, 0, 1, &impl_->ds_gu, 0, nullptr);
    vkCmdPushConstants(impl_->cmd, impl_->pl_gu, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc1), &pc1);
    vkCmdDispatch(impl_->cmd, (n_ff + 3u) / 4u, 1u, 1u);

    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
    vkCmdPipelineBarrier(impl_->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);

    vkCmdBindPipeline(impl_->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipe_dn);
    vkCmdBindDescriptorSets(impl_->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pl_dn, 0, 1, &impl_->ds_dn, 0, nullptr);
    vkCmdPushConstants(impl_->cmd, impl_->pl_dn, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2), &pc2);
    const uint32_t dn_rows_per_wg = (nb_ff <= 10u) ? 12u : 4u;
    vkCmdDispatch(impl_->cmd, (n_embd + dn_rows_per_wg - 1u) / dn_rows_per_wg, 1u, 1u);
    vkEndCommandBuffer(impl_->cmd);

    vkResetFences(impl_->device, 1, &impl_->fence);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &impl_->cmd, 0, nullptr};
    if (vkQueueSubmit(impl_->queue, 1, &si, impl_->fence) != VK_SUCCESS) {
        err = "2-pass async submit failed";
        return false;
    }
    return true;
}

bool VkBridge::wait_expert_2pass(uint32_t n_embd, float* out_y, std::string& err) {
    if (!impl_ || !impl_->ready_2pass) { err = "2-pass pipeline not ready"; return false; }
    if (vkWaitForFences(impl_->device, 1, &impl_->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        err = "2-pass async wait failed";
        return false;
    }
    std::memcpy(out_y, impl_->buf_out.ptr, static_cast<size_t>(n_embd) * sizeof(float));
    return true;
}

namespace {
struct SlotTiming {
    std::atomic<unsigned long long> submits{0};
    std::atomic<unsigned long long> waits{0};
    std::atomic<unsigned long long> prep_us{0};
    std::atomic<unsigned long long> submit_us{0};
    std::atomic<unsigned long long> wait_us{0};
    std::atomic<unsigned long long> copy_us{0};
    std::atomic<unsigned long long> max_wait_us{0};
    std::atomic<unsigned long long> nt_hist[9]{};
    std::atomic<unsigned long long> vk_jobs{0};
    std::atomic<unsigned long long> dup_pairs{0};
    std::atomic<unsigned long long> batch_k_sum{0};
    std::atomic<unsigned long long> batch_cnt{0};
    std::atomic<unsigned long long> ts_samples{0};
    std::atomic<long long> ts_queue_delay_ns{0};
    std::atomic<long long> ts_pass1_ns{0};
    std::atomic<long long> ts_pass2_ns{0};
    std::atomic<long long> ts_fence_wakeup_ns{0};
    std::atomic<long long> ts_submit_to_wait_ns{0};
    std::atomic<long long> ts_gpu_idle_before_wait_ns{0};
    std::atomic<long long> ts_gpu_total_ns{0};
    std::atomic<unsigned long long> ts_bytes{0};
    std::atomic<unsigned long long> cb_reset_ns{0};
    std::atomic<unsigned long long> cb_begin_ns{0};
    std::atomic<unsigned long long> cb_record_ns{0};
    std::atomic<unsigned long long> cb_end_ns{0};
    std::atomic<unsigned long long> fence_reset_ns{0};
    std::atomic<unsigned long long> vk_submit_ns{0};
    std::atomic<unsigned long long> spin_iters{0};
};
SlotTiming g_slot_timing;
} // namespace

bool VkBridge::submit_expert_2pass_slot(int slot,
                                        const void* expert_blob,
                                        size_t expert_bytes,
                                        uint32_t n_embd,
                                        uint32_t n_ff,
                                        uint32_t up_off_bytes,
                                        uint32_t down_off_bytes,
                                        uint32_t tail_off_bytes,
                                        const void* q8_0_act,
                                        std::string& err) {
    if (!impl_ || !impl_->ready_2pass || slot < 0 || slot >= kRingSlots) {
        err = "Invalid ring slot or 2-pass pipeline not ready";
        return false;
    }
    if (expert_bytes > impl_->buf_w_2p.size || n_embd % 64u != 0u || n_ff % 64u != 0u) {
        err = "Invalid expert geometry for ring submit";
        return false;
    }
    auto& s = impl_->ring[slot];
    const uint32_t nb_embd = n_embd / 64u;
    const uint32_t nb_ff   = n_ff / 64u;

    VkBuffer w_buf = impl_->buf_w_2p.buffer;
    VkDeviceSize w_sz = impl_->buf_w_2p.size;
    uint32_t off_in_buf = 0u;
    bool found_layer = false;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(expert_blob);
    for (const auto& lb : impl_->layers) {
        if (lb.buffer == VK_NULL_HANDLE || !lb.ptr) continue;
        const uintptr_t base = reinterpret_cast<uintptr_t>(lb.ptr);
        if (addr >= base && (addr - base + expert_bytes) <= lb.size) {
            const uint32_t off = static_cast<uint32_t>(addr - base);
            if ((off & 3u) == 0u) {
                w_buf = lb.buffer;
                w_sz = lb.size;
                off_in_buf = off;
                found_layer = true;
                break;
            }
        }
    }
    if (!found_layer) {
        static std::atomic<int> diag_cnt{0};
        if (diag_cnt.fetch_add(1, std::memory_order_relaxed) < 3) {
            std::ofstream df("/tmp/basalt_vk_diag.log", std::ios::app);
            if (df) {
                df << "REJECTED blob=" << expert_blob << " bytes=" << expert_bytes
                   << " n_embd=" << n_embd << " n_ff=" << n_ff
                   << " recorded_spans=" << g_recorded_spans.size()
                   << " imported_layers=" << impl_->layers.size();
                if (!impl_->layers.empty() && impl_->layers[0].ptr) {
                    df << " layer0=[" << impl_->layers[0].ptr << ", sz=" << impl_->layers[0].size << ")";
                }
                df << "\n";
            }
        }
        err = "Layer not registered for zero-copy ring submit";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (w_buf != s.last_w_buf) {
        VkDescriptorBufferInfo dbi_w{w_buf, 0, w_sz};
        VkWriteDescriptorSet uw[2]{
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s.ds_gu, 0, 0, 1,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbi_w, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s.ds_dn, 0, 0, 1,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbi_w, nullptr},
        };
        vkUpdateDescriptorSets(impl_->device, 2, uw, 0, nullptr);
        s.last_w_buf = w_buf;
    }

    const auto t_copy0 = std::chrono::steady_clock::now();
    static_cast<uint32_t*>(s.buf_off.ptr)[0] = off_in_buf;
    unpack_q8_0_to_soa(q8_0_act, nb_embd * 2u,
                       static_cast<int8_t*>(s.buf_xq.ptr),
                       static_cast<float*>(s.buf_xd.ptr));
    const auto t_copy1 = std::chrono::steady_clock::now();

    struct PC1 { uint32_t n_ff, nb_embd, num_active, up_off_u32, tail_off_u32, nt; };
    struct PC2 { uint32_t n_embd, nb_ff, num_active, down_off_u32, tail_off_u32, n_ff, nt; };
    PC1 pc1{n_ff, nb_embd, 1u, up_off_bytes / 4u, tail_off_bytes / 4u, 1u};
    PC2 pc2{n_embd, nb_ff, 1u, down_off_bytes / 4u, tail_off_bytes / 4u, n_ff, 1u};

    vkResetCommandBuffer(s.cmd, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr};
    vkBeginCommandBuffer(s.cmd, &bi);
    vkCmdBindPipeline(s.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipe_gu);
    vkCmdBindDescriptorSets(s.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pl_gu, 0, 1, &s.ds_gu, 0, nullptr);
    vkCmdPushConstants(s.cmd, impl_->pl_gu, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc1), &pc1);
    vkCmdDispatch(s.cmd, (n_ff + 3u) / 4u, 1u, 1u);

    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
    vkCmdPipelineBarrier(s.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);

    vkCmdBindPipeline(s.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipe_dn);
    vkCmdBindDescriptorSets(s.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pl_dn, 0, 1, &s.ds_dn, 0, nullptr);
    vkCmdPushConstants(s.cmd, impl_->pl_dn, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2), &pc2);
    const uint32_t dn_rows_per_wg = (nb_ff <= 10u) ? 12u : 4u;
    vkCmdDispatch(s.cmd, (n_embd + dn_rows_per_wg - 1u) / dn_rows_per_wg, 1u, 1u);
    vkEndCommandBuffer(s.cmd);
    const auto t_prep_end = std::chrono::steady_clock::now();

    vkResetFences(impl_->device, 1, &s.fence);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &s.cmd, 0, nullptr};
    const auto t_sub0 = std::chrono::steady_clock::now();
    VkResult r_sub = vkQueueSubmit(impl_->queue, 1, &si, s.fence);
    const auto t_sub1 = std::chrono::steady_clock::now();
    if (r_sub != VK_SUCCESS) {
        err = "Ring slot submit failed";
        return false;
    }
    const auto copy_us = std::chrono::duration_cast<std::chrono::microseconds>(t_copy1 - t_copy0).count();
    const auto total_prep_us = std::chrono::duration_cast<std::chrono::microseconds>(t_prep_end - t0).count() - copy_us;
    const auto sub_us = std::chrono::duration_cast<std::chrono::microseconds>(t_sub1 - t_sub0).count();
    g_slot_timing.submits.fetch_add(1, std::memory_order_relaxed);
    g_slot_timing.prep_us.fetch_add(static_cast<unsigned long long>(total_prep_us > 0 ? total_prep_us : 0), std::memory_order_relaxed);
    g_slot_timing.copy_us.fetch_add(static_cast<unsigned long long>(copy_us > 0 ? copy_us : 0), std::memory_order_relaxed);
    g_slot_timing.submit_us.fetch_add(static_cast<unsigned long long>(sub_us > 0 ? sub_us : 0), std::memory_order_relaxed);
    return true;
}

bool VkBridge::wait_expert_2pass_slot(int slot, uint32_t n_embd, float* out_y, std::string& err) {
    if (!impl_ || !impl_->ready_2pass || slot < 0 || slot >= kRingSlots) {
        err = "Invalid ring slot or 2-pass pipeline not ready";
        return false;
    }
    auto& s = impl_->ring[slot];
    const auto tw0 = std::chrono::steady_clock::now();
    if (vkWaitForFences(impl_->device, 1, &s.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        err = "Ring slot wait failed";
        return false;
    }
    const auto tw1 = std::chrono::steady_clock::now();
    std::memcpy(out_y, s.buf_out.ptr, static_cast<size_t>(n_embd) * sizeof(float));
    const auto tc1 = std::chrono::steady_clock::now();
    const unsigned long long wait_us = static_cast<unsigned long long>(
        std::chrono::duration_cast<std::chrono::microseconds>(tw1 - tw0).count());
    const unsigned long long copy_us = static_cast<unsigned long long>(
        std::chrono::duration_cast<std::chrono::microseconds>(tc1 - tw1).count());
    g_slot_timing.waits.fetch_add(1, std::memory_order_relaxed);
    g_slot_timing.wait_us.fetch_add(wait_us, std::memory_order_relaxed);
    g_slot_timing.copy_us.fetch_add(copy_us, std::memory_order_relaxed);
    unsigned long long prev_max = g_slot_timing.max_wait_us.load(std::memory_order_relaxed);
    while (wait_us > prev_max &&
           !g_slot_timing.max_wait_us.compare_exchange_weak(prev_max, wait_us, std::memory_order_relaxed)) {}
    return true;
}

bool VkBridge::submit_expert_2pass_batch(int n, const BatchJob* jobs, std::string& err) {
    if (!impl_ || !impl_->ready_2pass) { err = "2-pass pipeline not ready"; return false; }
    if (n <= 0 || n > kRingSlots || jobs == nullptr) { err = "Invalid batch size"; return false; }
    for (int k = 0; k < n; ++k) {
        if (jobs[k].slot < 0 || jobs[k].slot >= kRingSlots) { err = "Invalid batch slot"; return false; }
        for (int k2 = 0; k2 < k; ++k2)
            if (jobs[k2].slot == jobs[k].slot) { err = "Duplicate batch slot"; return false; }
        if (jobs[k].nt < 1 || jobs[k].nt > kMaxBatchNt) { err = "Invalid batch nt"; return false; }
        if (jobs[k].expert_bytes > impl_->buf_w_2p.size || jobs[k].n_embd % 64u != 0u ||
            jobs[k].n_ff % 64u != 0u || jobs[k].expert_blob == nullptr ||
            jobs[k].n_embd > 8192u || jobs[k].n_ff > 8192u) {
            err = "Invalid expert geometry for batch submit";
            return false;
        }
        for (int t = 0; t < jobs[k].nt; ++t) {
            if (jobs[k].q8_0_act[t] == nullptr || jobs[k].out[t] == nullptr) {
                err = "Null activation/output in batch submit";
                return false;
            }
        }
    }

    struct PC1 { uint32_t n_ff, nb_embd, num_active, up_off_u32, tail_off_u32, nt; };
    struct PC2 { uint32_t n_embd, nb_ff, num_active, down_off_u32, tail_off_u32, n_ff, nt; };

    const auto t0 = std::chrono::steady_clock::now();
    unsigned long long copy_acc = 0;
    const void* seen_act[kRingSlots * kMaxBatchNt];
    uint32_t seen_embd[kRingSlots * kMaxBatchNt];
    int seen_slot[kRingSlots * kMaxBatchNt];
    int seen_tok[kRingSlots * kMaxBatchNt];
    int n_seen = 0;
    for (int k = 0; k < n; ++k) {
        const BatchJob& b = jobs[k];
        auto& s = impl_->ring[b.slot];
        // Zero-copy lookup of the pre-imported per-layer ram_[l] buffer.
        VkBuffer w_buf = impl_->buf_w_2p.buffer;
        VkDeviceSize w_sz = impl_->buf_w_2p.size;
        uint32_t off_in_buf = 0u;
        bool found_layer = false;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(b.expert_blob);
        for (const auto& lb : impl_->layers) {
            if (lb.buffer == VK_NULL_HANDLE || !lb.ptr) continue;
            const uintptr_t base = reinterpret_cast<uintptr_t>(lb.ptr);
            if (addr >= base && (addr - base + b.expert_bytes) <= lb.size) {
                const uint32_t off = static_cast<uint32_t>(addr - base);
                if ((off & 3u) == 0u) {
                    w_buf = lb.buffer;
                    w_sz = lb.size;
                    off_in_buf = off;
                    found_layer = true;
                    break;
                }
            }
        }
        if (!found_layer) {
            err = "Layer not registered for zero-copy batch submit";
            return false;
        }
        if (w_buf != s.last_w_buf) {
            VkDescriptorBufferInfo dbi_w{w_buf, 0, w_sz};
            VkWriteDescriptorSet uw[2]{
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s.ds_gu, 0, 0, 1,
                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbi_w, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s.ds_dn, 0, 0, 1,
                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbi_w, nullptr},
            };
            vkUpdateDescriptorSets(impl_->device, 2, uw, 0, nullptr);
            s.last_w_buf = w_buf;
        }
        const auto tc0 = std::chrono::steady_clock::now();
        static_cast<uint32_t*>(s.buf_off.ptr)[0] = off_in_buf;
        const size_t n_q8 = (b.n_embd / 64u) * 2u;
        const size_t xq_bytes = n_q8 * 32u;
        const size_t xd_floats = n_q8;
        int8_t* dst_xq_base = static_cast<int8_t*>(s.buf_xq.ptr);
        float* dst_xd_base = static_cast<float*>(s.buf_xd.ptr);
        for (int t = 0; t < b.nt; ++t) {
            int8_t* dst_xq = dst_xq_base + static_cast<size_t>(t) * xq_bytes;
            float* dst_xd = dst_xd_base + static_cast<size_t>(t) * xd_floats;
            int prev_idx = -1;
            for (int si = 0; si < n_seen; ++si) {
                if (seen_act[si] == b.q8_0_act[t] && seen_embd[si] == b.n_embd) {
                    prev_idx = si;
                    break;
                }
            }
            if (prev_idx >= 0) {
                auto& ps = impl_->ring[seen_slot[prev_idx]];
                const size_t pt = static_cast<size_t>(seen_tok[prev_idx]);
                std::memcpy(dst_xq, static_cast<const int8_t*>(ps.buf_xq.ptr) + pt * xq_bytes, xq_bytes);
                std::memcpy(dst_xd, static_cast<const float*>(ps.buf_xd.ptr) + pt * xd_floats, xd_floats * sizeof(float));
            } else {
                unpack_q8_0_to_soa(b.q8_0_act[t], n_q8, dst_xq, dst_xd);
                if (n_seen < kRingSlots * kMaxBatchNt) {
                    seen_act[n_seen] = b.q8_0_act[t];
                    seen_embd[n_seen] = b.n_embd;
                    seen_slot[n_seen] = b.slot;
                    seen_tok[n_seen] = t;
                    ++n_seen;
                }
            }
        }
        const auto tc1 = std::chrono::steady_clock::now();
        copy_acc += static_cast<unsigned long long>(
            std::chrono::duration_cast<std::chrono::microseconds>(tc1 - tc0).count());
    }

    const bool do_ts = impl_->ts_ok && impl_->ts_pool != VK_NULL_HANDLE && is_vk_ts_enabled();
    const int spin_mode = get_vk_fence_spin();
    const bool do_done_flag = (spin_mode == 2) && (impl_->batch_done_ptr != nullptr);
    if (impl_->batch_done_active) {
        // Ensure the previous submit's fence is signaled before resetting batch_cmd / batch_fence.
        vkWaitForFences(impl_->device, 1, &impl_->batch_fence, VK_TRUE, UINT64_MAX);
        impl_->batch_done_active = false;
    }
    uint32_t done_seq = 0;
    if (do_done_flag) {
        done_seq = ++impl_->batch_done_seq;
        if (done_seq == 0) done_seq = ++impl_->batch_done_seq;
    }
    uint64_t total_bytes = 0;
    for (int k = 0; k < n; ++k) total_bytes += static_cast<uint64_t>(jobs[k].expert_bytes);

    const int64_t ts_rst0 = now_mono_ns();
    vkResetCommandBuffer(impl_->batch_cmd, 0);
    const int64_t ts_beg0 = now_mono_ns();
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr};
    vkBeginCommandBuffer(impl_->batch_cmd, &bi);
    const int64_t ts_rec0 = now_mono_ns();
    if (do_ts) {
        vkCmdResetQueryPool(impl_->batch_cmd, impl_->ts_pool, 0, 3);
        vkCmdWriteTimestamp(impl_->batch_cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, impl_->ts_pool, 0);
    }
    vkCmdBindPipeline(impl_->batch_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipe_gu);
    for (int k = 0; k < n; ++k) {
        const BatchJob& b = jobs[k];
        auto& s = impl_->ring[b.slot];
        PC1 pc1{b.n_ff, b.n_embd / 64u, 1u, b.up_off_bytes / 4u, b.tail_off_bytes / 4u, static_cast<uint32_t>(b.nt)};
        vkCmdBindDescriptorSets(impl_->batch_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pl_gu, 0, 1, &s.ds_gu, 0, nullptr);
        vkCmdPushConstants(impl_->batch_cmd, impl_->pl_gu, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc1), &pc1);
        vkCmdDispatch(impl_->batch_cmd, (b.n_ff + 3u) / 4u, 1u, 1u);
    }
    if (do_ts) {
        vkCmdWriteTimestamp(impl_->batch_cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, impl_->ts_pool, 1);
    }
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
    vkCmdPipelineBarrier(impl_->batch_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
    vkCmdBindPipeline(impl_->batch_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipe_dn);
    for (int k = 0; k < n; ++k) {
        const BatchJob& b = jobs[k];
        auto& s = impl_->ring[b.slot];
        PC2 pc2{b.n_embd, b.n_ff / 64u, 1u, b.down_off_bytes / 4u, b.tail_off_bytes / 4u, b.n_ff, static_cast<uint32_t>(b.nt)};
        vkCmdBindDescriptorSets(impl_->batch_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pl_dn, 0, 1, &s.ds_dn, 0, nullptr);
        vkCmdPushConstants(impl_->batch_cmd, impl_->pl_dn, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2), &pc2);
        const uint32_t dn_rows_per_wg = ((b.n_ff / 64u) <= 10u) ? 12u : 4u;
        vkCmdDispatch(impl_->batch_cmd, (b.n_embd + dn_rows_per_wg - 1u) / dn_rows_per_wg, 1u, 1u);
    }
    if (do_ts) {
        vkCmdWriteTimestamp(impl_->batch_cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, impl_->ts_pool, 2);
    }
    if (do_done_flag) {
        VkMemoryBarrier mb_done{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
        vkCmdPipelineBarrier(impl_->batch_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb_done, 0, nullptr, 0, nullptr);
        vkCmdFillBuffer(impl_->batch_cmd, impl_->batch_done_buf, 0, 4, done_seq);
        VkMemoryBarrier mb_host{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
        vkCmdPipelineBarrier(impl_->batch_cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb_host, 0, nullptr, 0, nullptr);
    }
    const int64_t ts_end0 = now_mono_ns();
    vkEndCommandBuffer(impl_->batch_cmd);
    const int64_t ts_end1 = now_mono_ns();
    const auto t_prep_end = std::chrono::steady_clock::now();

    const int64_t ts_frst0 = now_mono_ns();
    vkResetFences(impl_->device, 1, &impl_->batch_fence);
    const int64_t ts_frst1 = now_mono_ns();
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &impl_->batch_cmd, 0, nullptr};
    const auto t_sub0 = std::chrono::steady_clock::now();
    const int64_t ts_qsub0 = now_mono_ns();
    VkResult r_sub = vkQueueSubmit(impl_->queue, 1, &si, impl_->batch_fence);
    const int64_t t_sub_ret = now_mono_ns();
    const auto t_sub1 = std::chrono::steady_clock::now();
    if (r_sub != VK_SUCCESS) {
        impl_->batch_ts_active = false;
        impl_->batch_done_active = false;
        err = "Batch submit failed";
        return false;
    }
    impl_->t_submit_ret_ns = t_sub_ret;
    impl_->batch_ts_active = do_ts;
    impl_->batch_done_active = do_done_flag;
    impl_->batch_done_expected = done_seq;
    impl_->batch_bytes = total_bytes;
    const auto total_prep_us =
        std::chrono::duration_cast<std::chrono::microseconds>(t_prep_end - t0).count() -
        static_cast<long long>(copy_acc);
    const auto sub_us = std::chrono::duration_cast<std::chrono::microseconds>(t_sub1 - t_sub0).count();
    g_slot_timing.submits.fetch_add(1, std::memory_order_relaxed);
    g_slot_timing.prep_us.fetch_add(static_cast<unsigned long long>(total_prep_us > 0 ? total_prep_us : 0),
                                    std::memory_order_relaxed);
    g_slot_timing.copy_us.fetch_add(copy_acc, std::memory_order_relaxed);
    g_slot_timing.submit_us.fetch_add(static_cast<unsigned long long>(sub_us > 0 ? sub_us : 0),
                                      std::memory_order_relaxed);
    g_slot_timing.cb_reset_ns.fetch_add(static_cast<unsigned long long>(std::max<int64_t>(0, ts_beg0 - ts_rst0)),
                                        std::memory_order_relaxed);
    g_slot_timing.cb_begin_ns.fetch_add(static_cast<unsigned long long>(std::max<int64_t>(0, ts_rec0 - ts_beg0)),
                                        std::memory_order_relaxed);
    g_slot_timing.cb_record_ns.fetch_add(static_cast<unsigned long long>(std::max<int64_t>(0, ts_end0 - ts_rec0)),
                                         std::memory_order_relaxed);
    g_slot_timing.cb_end_ns.fetch_add(static_cast<unsigned long long>(std::max<int64_t>(0, ts_end1 - ts_end0)),
                                      std::memory_order_relaxed);
    g_slot_timing.fence_reset_ns.fetch_add(static_cast<unsigned long long>(std::max<int64_t>(0, ts_frst1 - ts_frst0)),
                                           std::memory_order_relaxed);
    g_slot_timing.vk_submit_ns.fetch_add(static_cast<unsigned long long>(std::max<int64_t>(0, t_sub_ret - ts_qsub0)),
                                         std::memory_order_relaxed);
    g_slot_timing.batch_k_sum.fetch_add(static_cast<unsigned long long>(n), std::memory_order_relaxed);
    g_slot_timing.batch_cnt.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool VkBridge::wait_expert_2pass_batch(int n, const BatchJob* jobs, uint32_t n_embd,
                                       std::string& err) {
    if (!impl_ || !impl_->ready_2pass || n <= 0 || n > kRingSlots || jobs == nullptr) {
        err = "Invalid batch wait";
        return false;
    }
    const int64_t t_wait0_ns = now_mono_ns();
    const int spin_mode = get_vk_fence_spin();
    unsigned long long spins = 0;
    VkResult wr = VK_SUCCESS;
    if (impl_->batch_done_active && impl_->batch_done_ptr != nullptr) {
        const uint32_t target = impl_->batch_done_expected;
        const int64_t deadline = t_wait0_ns + 50000000LL; // 50 ms fallback safety
        while (true) {
            if (std::atomic_load_explicit(
                    reinterpret_cast<const std::atomic<uint32_t>*>(const_cast<uint32_t*>(impl_->batch_done_ptr)),
                    std::memory_order_acquire) == target) {
                wr = VK_SUCCESS;
                break;
            }
            ++spins;
            cpu_pause();
            if ((spins & 0x3FFu) == 0u && now_mono_ns() > deadline) {
                wr = vkWaitForFences(impl_->device, 1, &impl_->batch_fence, VK_TRUE, UINT64_MAX);
                impl_->batch_done_active = false;
                break;
            }
        }
    } else if (spin_mode == 1) {
        const int64_t deadline = t_wait0_ns + 50000000LL; // 50 ms fallback safety
        while (true) {
            VkResult st = vkGetFenceStatus(impl_->device, impl_->batch_fence);
            if (st == VK_SUCCESS) {
                wr = VK_SUCCESS;
                break;
            }
            if (st != VK_NOT_READY) {
                wr = st;
                break;
            }
            ++spins;
            cpu_pause();
            if ((spins & 0x3FFu) == 0u && now_mono_ns() > deadline) {
                wr = vkWaitForFences(impl_->device, 1, &impl_->batch_fence, VK_TRUE, UINT64_MAX);
                break;
            }
        }
    } else {
        wr = vkWaitForFences(impl_->device, 1, &impl_->batch_fence, VK_TRUE, UINT64_MAX);
    }
    if (spins > 0) {
        g_slot_timing.spin_iters.fetch_add(spins, std::memory_order_relaxed);
    }
    if (wr != VK_SUCCESS) {
        impl_->batch_ts_active = false;
        impl_->batch_done_active = false;
        err = "Batch wait failed";
        return false;
    }
    const int64_t t_wait1_ns = now_mono_ns();
    if (impl_->batch_ts_active) {
        impl_->batch_ts_active = false;
        if ((t_wait1_ns - impl_->last_calib_ns) > 100000000LL) {
            impl_->recalibrate();
        }
        uint64_t q[3] = {0, 0, 0};
        if (vkGetQueryPoolResults(impl_->device, impl_->ts_pool, 0, 3, sizeof(q), q,
                                  sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            const int64_t h0 = impl_->dev_to_host_ns(q[0] & impl_->ts_mask);
            const int64_t h1 = impl_->dev_to_host_ns(q[1] & impl_->ts_mask);
            const int64_t h2 = impl_->dev_to_host_ns(q[2] & impl_->ts_mask);
            const int64_t qd = h0 - impl_->t_submit_ret_ns;
            const int64_t p1 = h1 - h0;
            const int64_t p2 = h2 - h1;
            const int64_t fw = t_wait1_ns - std::max(h2, t_wait0_ns);
            const int64_t s2w = t_wait0_ns - impl_->t_submit_ret_ns;
            const int64_t idle = std::max<int64_t>(0, t_wait0_ns - h2);
            const int64_t gtot = h2 - h0;
            g_slot_timing.ts_queue_delay_ns.fetch_add(qd, std::memory_order_relaxed);
            g_slot_timing.ts_pass1_ns.fetch_add(p1, std::memory_order_relaxed);
            g_slot_timing.ts_pass2_ns.fetch_add(p2, std::memory_order_relaxed);
            g_slot_timing.ts_fence_wakeup_ns.fetch_add(fw, std::memory_order_relaxed);
            g_slot_timing.ts_submit_to_wait_ns.fetch_add(s2w, std::memory_order_relaxed);
            g_slot_timing.ts_gpu_idle_before_wait_ns.fetch_add(idle, std::memory_order_relaxed);
            g_slot_timing.ts_gpu_total_ns.fetch_add(gtot, std::memory_order_relaxed);
            g_slot_timing.ts_bytes.fetch_add(impl_->batch_bytes, std::memory_order_relaxed);
            g_slot_timing.ts_samples.fetch_add(1, std::memory_order_relaxed);
        }
    }
    unsigned long long copy_acc = 0;
    const size_t row_bytes = static_cast<size_t>(n_embd) * sizeof(float);
    for (int k = 0; k < n; ++k) {
        const BatchJob& b = jobs[k];
        const auto tc0 = std::chrono::steady_clock::now();
        const uint8_t* src_base = static_cast<const uint8_t*>(impl_->ring[b.slot].buf_out.ptr);
        for (int t = 0; t < b.nt; ++t) {
            if (b.out[t] == nullptr) { err = "Batch wait: null output row"; return false; }
            std::memcpy(b.out[t], src_base + static_cast<size_t>(t) * row_bytes, row_bytes);
        }
        const auto tc1 = std::chrono::steady_clock::now();
        copy_acc += static_cast<unsigned long long>(
            std::chrono::duration_cast<std::chrono::microseconds>(tc1 - tc0).count());
    }
    const unsigned long long wait_us = static_cast<unsigned long long>(
        std::max<int64_t>(0, (t_wait1_ns - t_wait0_ns) / 1000LL));
    g_slot_timing.waits.fetch_add(1, std::memory_order_relaxed);
    g_slot_timing.wait_us.fetch_add(wait_us, std::memory_order_relaxed);
    g_slot_timing.copy_us.fetch_add(copy_acc, std::memory_order_relaxed);
    unsigned long long prev_max = g_slot_timing.max_wait_us.load(std::memory_order_relaxed);
    while (wait_us > prev_max &&
           !g_slot_timing.max_wait_us.compare_exchange_weak(prev_max, wait_us, std::memory_order_relaxed)) {}
    return true;
}

void set_vk_offload_enabled(bool enabled) { g_vk_offload_enabled.store(enabled, std::memory_order_relaxed); }
bool is_vk_offload_enabled() { return g_vk_offload_enabled.load(std::memory_order_relaxed); }

void set_vk_no_spin(int us) { g_vk_no_spin.store(us, std::memory_order_relaxed); }
int get_vk_no_spin() { return g_vk_no_spin.load(std::memory_order_relaxed); }

void set_vk_max_nt(int max_nt) { g_vk_max_nt.store(std::clamp(max_nt, 1, 8), std::memory_order_relaxed); }
int get_vk_max_nt() { return g_vk_max_nt.load(std::memory_order_relaxed); }

void set_vk_ts_enabled(bool enabled) { g_vk_ts_enabled.store(enabled, std::memory_order_relaxed); }
bool is_vk_ts_enabled() { return g_vk_ts_enabled.load(std::memory_order_relaxed); }

void set_vk_fence_spin(int mode) { g_vk_fence_spin.store(std::clamp(mode, 0, 2), std::memory_order_relaxed); }
int get_vk_fence_spin() { return g_vk_fence_spin.load(std::memory_order_relaxed); }

void set_vk_min_k(int min_k) { g_vk_min_k.store(std::max(1, min_k), std::memory_order_relaxed); }
int get_vk_min_k() { return g_vk_min_k.load(std::memory_order_relaxed); }

void set_vk_min_pairs(int min_pairs) { g_vk_min_pairs.store(std::max(1, min_pairs), std::memory_order_relaxed); }
int get_vk_min_pairs() { return g_vk_min_pairs.load(std::memory_order_relaxed); }

void note_vk_job_nt(int nt) {
    if (nt < 1) return;
    const int idx = std::min(nt, 8);
    g_slot_timing.vk_jobs.fetch_add(1, std::memory_order_relaxed);
    g_slot_timing.nt_hist[idx].fetch_add(1, std::memory_order_relaxed);
    if (nt > 1) {
        g_slot_timing.dup_pairs.fetch_add(static_cast<unsigned long long>(nt - 1), std::memory_order_relaxed);
    }
}

extern "C" int basalt_get_vk_no_spin() {
    return g_vk_no_spin.load(std::memory_order_relaxed);
}

extern "C" void basalt_vk_write_stats(unsigned long long vk_d, unsigned long long cpu_f) {
    static std::atomic<unsigned long long> last_total{0};
    unsigned long long tot = vk_d + cpu_f;
    unsigned long long prev = last_total.load(std::memory_order_relaxed);
    if (tot - prev < 250 && tot != 0) return;
    last_total.store(tot, std::memory_order_relaxed);
    double pct = (tot > 0) ? (100.0 * static_cast<double>(vk_d) / static_cast<double>(tot)) : 0.0;
    std::ofstream sf("/tmp/basalt_vk_stats.log", std::ios::trunc);
    if (sf) {
        const unsigned long long subs = g_slot_timing.submits.load(std::memory_order_relaxed);
        const unsigned long long wts = g_slot_timing.waits.load(std::memory_order_relaxed);
        const double avg_prep_us = (subs > 0) ? (double)g_slot_timing.prep_us.load(std::memory_order_relaxed) / subs : 0.0;
        const double avg_submit_us = (subs > 0) ? (double)g_slot_timing.submit_us.load(std::memory_order_relaxed) / subs : 0.0;
        const double avg_wait_us = (wts > 0) ? (double)g_slot_timing.wait_us.load(std::memory_order_relaxed) / wts : 0.0;
        const double avg_copy_us = (subs > 0) ? (double)g_slot_timing.copy_us.load(std::memory_order_relaxed) / subs : 0.0;
        const double sub_ns_div = (subs > 0) ? ((double)subs * 1000.0) : 1.0;
        const double avg_cb_reset_us = (subs > 0) ? (double)g_slot_timing.cb_reset_ns.load(std::memory_order_relaxed) / sub_ns_div : 0.0;
        const double avg_cb_begin_us = (subs > 0) ? (double)g_slot_timing.cb_begin_ns.load(std::memory_order_relaxed) / sub_ns_div : 0.0;
        const double avg_cb_record_us = (subs > 0) ? (double)g_slot_timing.cb_record_ns.load(std::memory_order_relaxed) / sub_ns_div : 0.0;
        const double avg_cb_end_us = (subs > 0) ? (double)g_slot_timing.cb_end_ns.load(std::memory_order_relaxed) / sub_ns_div : 0.0;
        const double avg_fence_reset_us = (subs > 0) ? (double)g_slot_timing.fence_reset_ns.load(std::memory_order_relaxed) / sub_ns_div : 0.0;
        const double avg_vk_submit_us = (subs > 0) ? (double)g_slot_timing.vk_submit_ns.load(std::memory_order_relaxed) / sub_ns_div : 0.0;
        const double avg_spin_iters = (wts > 0) ? (double)g_slot_timing.spin_iters.load(std::memory_order_relaxed) / (double)wts : 0.0;
        const unsigned long long vk_jobs = g_slot_timing.vk_jobs.load(std::memory_order_relaxed);
        const unsigned long long dup_pairs = g_slot_timing.dup_pairs.load(std::memory_order_relaxed);
        const unsigned long long pairs = vk_jobs + dup_pairs;
        const unsigned long long nt1 = g_slot_timing.nt_hist[1].load(std::memory_order_relaxed);
        const unsigned long long ntgt1 = (vk_jobs >= nt1) ? (vk_jobs - nt1) : 0;
        const double avg_nt = (vk_jobs > 0) ? (double)pairs / (double)vk_jobs : 0.0;
        const double dup_pct = (pairs > 0) ? 100.0 * (double)dup_pairs / (double)pairs : 0.0;
        const unsigned long long bcnt = g_slot_timing.batch_cnt.load(std::memory_order_relaxed);
        const double avg_batch_k = (bcnt > 0)
            ? (double)g_slot_timing.batch_k_sum.load(std::memory_order_relaxed) / (double)bcnt : 0.0;
        const double max_wait_ms = (double)g_slot_timing.max_wait_us.load(std::memory_order_relaxed) / 1000.0;
        const unsigned long long ts_n = g_slot_timing.ts_samples.load(std::memory_order_relaxed);
        const double ts_div = (ts_n > 0) ? ((double)ts_n * 1000.0) : 1.0;
        const double qd_us = (ts_n > 0) ? (double)g_slot_timing.ts_queue_delay_ns.load(std::memory_order_relaxed) / ts_div : 0.0;
        const double p1_us = (ts_n > 0) ? (double)g_slot_timing.ts_pass1_ns.load(std::memory_order_relaxed) / ts_div : 0.0;
        const double p2_us = (ts_n > 0) ? (double)g_slot_timing.ts_pass2_ns.load(std::memory_order_relaxed) / ts_div : 0.0;
        const double fw_us = (ts_n > 0) ? (double)g_slot_timing.ts_fence_wakeup_ns.load(std::memory_order_relaxed) / ts_div : 0.0;
        const double s2w_us = (ts_n > 0) ? (double)g_slot_timing.ts_submit_to_wait_ns.load(std::memory_order_relaxed) / ts_div : 0.0;
        const double idle_us = (ts_n > 0) ? (double)g_slot_timing.ts_gpu_idle_before_wait_ns.load(std::memory_order_relaxed) / ts_div : 0.0;
        const long long gtot_ns = g_slot_timing.ts_gpu_total_ns.load(std::memory_order_relaxed);
        const double gtot_us = (ts_n > 0) ? (double)gtot_ns / ts_div : 0.0;
        const double eff_gbps = (gtot_ns > 0)
            ? (double)g_slot_timing.ts_bytes.load(std::memory_order_relaxed) / (double)gtot_ns : 0.0;
        sf << "offload=" << (is_vk_offload_enabled() ? 1 : 0)
           << " max_nt=" << get_vk_max_nt()
           << " no_spin=" << get_vk_no_spin()
           << " ts=" << (is_vk_ts_enabled() ? 1 : 0)
           << " fence_spin=" << get_vk_fence_spin()
           << " min_k=" << get_vk_min_k()
           << " min_pairs=" << get_vk_min_pairs()
           << " vk_dispatches=" << vk_d
           << " cpu_fallbacks=" << cpu_f
           << " offload_pct=" << pct
           << " vk_submits=" << subs
           << " avg_batch_k=" << avg_batch_k
           << " avg_prep_us=" << avg_prep_us
           << " avg_submit_us=" << avg_submit_us
           << " avg_wait_us=" << avg_wait_us
           << " avg_copy_us=" << avg_copy_us
           << " avg_nt=" << avg_nt
           << " nt1=" << nt1
           << " ntgt1=" << ntgt1
           << " vk_jobs=" << vk_jobs
           << " dup_pairs=" << dup_pairs
           << " dup_pct=" << dup_pct
           << " nt_hist=";
        for (int i = 1; i <= 8; ++i) {
            if (i > 1) sf << ",";
            sf << i << ":" << g_slot_timing.nt_hist[i].load(std::memory_order_relaxed);
        }
        sf << " ts_samples=" << ts_n
           << " queue_delay_us=" << qd_us
           << " pass1_gpu_us=" << p1_us
           << " pass2_gpu_us=" << p2_us
           << " fence_wakeup_us=" << fw_us
           << " submit_to_wait_us=" << s2w_us
           << " gpu_idle_before_wait_us=" << idle_us
           << " gpu_total_us=" << gtot_us
           << " eff_gbps=" << eff_gbps
           << " max_wait_ms=" << max_wait_ms
           << " avg_cb_reset_us=" << avg_cb_reset_us
           << " avg_cb_begin_us=" << avg_cb_begin_us
           << " avg_cb_record_us=" << avg_cb_record_us
           << " avg_cb_end_us=" << avg_cb_end_us
           << " avg_fence_reset_us=" << avg_fence_reset_us
           << " avg_vk_submit_us=" << avg_vk_submit_us
           << " avg_spin_iters=" << avg_spin_iters
           << "\n";
    }
}

namespace {
struct ConfigWatcher {
    std::atomic<bool> stop{false};
    std::thread thr;
    time_t last_mtime = 0;

    ConfigWatcher() {
        thr = std::thread([this] {
            while (!stop.load(std::memory_order_relaxed)) {
                struct stat st{};
                if (stat("/tmp/basalt_vk_config", &st) == 0 && st.st_mtime != last_mtime) {
                    last_mtime = st.st_mtime;
                    std::ifstream f("/tmp/basalt_vk_config");
                    std::string line;
                    while (std::getline(f, line)) {
                        auto eq = line.find('=');
                        if (eq == std::string::npos) continue;
                        std::string k = line.substr(0, eq);
                        std::string v = line.substr(eq + 1);
                        int val = std::atoi(v.c_str());
                        if (k == "offload") set_vk_offload_enabled(val != 0);
                        else if (k == "no_spin") set_vk_no_spin(val);
                        else if (k == "max_nt") set_vk_max_nt(val);
                        else if (k == "ts") set_vk_ts_enabled(val != 0);
                        else if (k == "fence_spin") set_vk_fence_spin(val);
                        else if (k == "min_k") set_vk_min_k(val);
                        else if (k == "min_pairs") set_vk_min_pairs(val);
                    }
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
            }
        });
    }
    ~ConfigWatcher() {
        stop.store(true, std::memory_order_relaxed);
        if (thr.joinable()) thr.join();
    }
};
ConfigWatcher g_cfg_watcher;
} // namespace

void unpack_q8_0_to_soa(const void* q8_0_ptr, size_t num_q8_blocks, int8_t* x_q_out, float* x_d_out) {
    const auto* src = static_cast<const uint8_t*>(q8_0_ptr);
    for (size_t i = 0; i < num_q8_blocks; ++i) {
        uint16_t h = 0;
        std::memcpy(&h, src + i * 34u, 2u);
        x_d_out[i] = fp16_to_fp32(h);
        std::memcpy(x_q_out + i * 32u, src + i * 34u + 2u, 32u);
    }
}

} // namespace basalt::vk_bridge
