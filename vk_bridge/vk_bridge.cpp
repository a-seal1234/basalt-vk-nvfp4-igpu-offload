#include "vk_bridge.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sys/stat.h>
#include <thread>
#include <unordered_map>
#include <vector>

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
        if (vkCreateBuffer(device, &bci, nullptr, &out.buffer) != VK_SUCCESS) {
            err = "vkCreateBuffer(host) failed";
            return false;
        }

        VkMemoryHostPointerPropertiesEXT hp{};
        hp.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
        if (fn_get_host_props(device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                              ptr, &hp) != VK_SUCCESS) {
            vkDestroyBuffer(device, out.buffer, nullptr);
            out.buffer = VK_NULL_HANDLE;
            err = "vkGetMemoryHostPointerPropertiesEXT failed";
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
        if (vkAllocateMemory(device, &mai, nullptr, &out.memory) != VK_SUCCESS ||
            vkBindBufferMemory(device, out.buffer, out.memory, 0) != VK_SUCCESS) {
            if (out.memory != VK_NULL_HANDLE) vkFreeMemory(device, out.memory, nullptr);
            vkDestroyBuffer(device, out.buffer, nullptr);
            out.buffer = VK_NULL_HANDLE;
            out.memory = VK_NULL_HANDLE;
            err = "vkAllocateMemory/vkBindBufferMemory(import) failed";
            return false;
        }
        out.ptr = ptr;
        out.size = sz;
        out.owns_ptr = owns_ptr;
        return true;
    }

    bool alloc_io_buf(size_t min_bytes, HostBuf& out, std::string& err) {
        size_t sz = (min_bytes + 4095u) & ~size_t(4095u);
        void* p = nullptr;
        if (posix_memalign(&p, 4096, sz) != 0 || !p) {
            err = "posix_memalign failed for I/O buffer";
            return false;
        }
        std::memset(p, 0, sz);
        return import_host(p, sz, out, true, err);
    }

    void destroy_buf(HostBuf& b) {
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

    const char* exts[] = {VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME};
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &f13;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = exts;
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
    return impl_->import_host(host_ptr, size_bytes, impl_->layers[static_cast<size_t>(layer)], false, err);
}

bool VkBridge::has_layer(int layer) const {
    return ready_ && layer >= 0 && static_cast<size_t>(layer) < impl_->layers.size() &&
           impl_->layers[static_cast<size_t>(layer)].buffer != VK_NULL_HANDLE;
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
        if (impl_->dpool_ring != VK_NULL_HANDLE) vkDestroyDescriptorPool(impl_->device, impl_->dpool_ring, nullptr);
        for (auto& kv : impl_->zc_cache) impl_->destroy_buf(kv.second);
        impl_->zc_cache.clear();
        for (auto& lb : impl_->layers) impl_->destroy_buf(lb);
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

bool VkBridge::init_2pass(const std::string& gate_up_spv, const std::string& down_spv, std::string& err) {
    if (!ready_) { err = "VkBridge::init must be called before init_2pass"; return false; }
    if (impl_->ready_2pass) return true;

    struct PC1 { uint32_t n_ff, nb_embd, num_active, up_off_u32, tail_off_u32, _pad; };
    struct PC2 { uint32_t n_embd, nb_ff, num_active, down_off_u32, tail_off_u32, n_ff; };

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
        if (df) df << "INIT_2PASS recorded_spans=" << g_recorded_spans.size() << "\n";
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

    // Allocate N=8 ring slots (each with own cmd, fence, descriptor sets, and I/O buffers)
    VkDescriptorPoolSize rpsz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 9u * VkBridge::kRingSlots};
    VkDescriptorPoolCreateInfo rdpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0,
                                     2u * VkBridge::kRingSlots, 1, &rpsz};
    vkCreateDescriptorPool(impl_->device, &rdpci, nullptr, &impl_->dpool_ring);
    for (int k = 0; k < VkBridge::kRingSlots; ++k) {
        auto& s = impl_->ring[k];
        if (!impl_->alloc_io_buf(64 * sizeof(uint32_t), s.buf_off, err) ||
            !impl_->alloc_io_buf(16384 * sizeof(int8_t), s.buf_xq, err) ||
            !impl_->alloc_io_buf(1024 * sizeof(float), s.buf_xd, err) ||
            !impl_->alloc_io_buf(16384 * sizeof(float), s.buf_mid, err) ||
            !impl_->alloc_io_buf(16384 * sizeof(float), s.buf_out, err)) {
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

    struct PC1 { uint32_t n_ff, nb_embd, num_active, up_off_u32, tail_off_u32, _pad; };
    struct PC2 { uint32_t n_embd, nb_ff, num_active, down_off_u32, tail_off_u32, n_ff; };
    PC1 pc1{n_ff, nb_embd, 1u, up_off_bytes / 4u, tail_off_bytes / 4u, 0u};
    PC2 pc2{n_embd, nb_ff, 1u, down_off_bytes / 4u, tail_off_bytes / 4u, n_ff};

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
    vkCmdDispatch(impl_->cmd, (n_embd + 3u) / 4u, 1u, 1u);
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

    struct PC1 { uint32_t n_ff, nb_embd, num_active, up_off_u32, tail_off_u32, _pad; };
    struct PC2 { uint32_t n_embd, nb_ff, num_active, down_off_u32, tail_off_u32, n_ff; };
    PC1 pc1{n_ff, nb_embd, 1u, up_off_bytes / 4u, tail_off_bytes / 4u, 0u};
    PC2 pc2{n_embd, nb_ff, 1u, down_off_bytes / 4u, tail_off_bytes / 4u, n_ff};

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
    vkCmdDispatch(impl_->cmd, (n_embd + 3u) / 4u, 1u, 1u);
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

    static_cast<uint32_t*>(s.buf_off.ptr)[0] = off_in_buf;
    unpack_q8_0_to_soa(q8_0_act, nb_embd * 2u,
                       static_cast<int8_t*>(s.buf_xq.ptr),
                       static_cast<float*>(s.buf_xd.ptr));

    struct PC1 { uint32_t n_ff, nb_embd, num_active, up_off_u32, tail_off_u32, _pad; };
    struct PC2 { uint32_t n_embd, nb_ff, num_active, down_off_u32, tail_off_u32, n_ff; };
    PC1 pc1{n_ff, nb_embd, 1u, up_off_bytes / 4u, tail_off_bytes / 4u, 0u};
    PC2 pc2{n_embd, nb_ff, 1u, down_off_bytes / 4u, tail_off_bytes / 4u, n_ff};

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
    vkCmdDispatch(s.cmd, (n_embd + 3u) / 4u, 1u, 1u);
    vkEndCommandBuffer(s.cmd);

    vkResetFences(impl_->device, 1, &s.fence);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &s.cmd, 0, nullptr};
    if (vkQueueSubmit(impl_->queue, 1, &si, s.fence) != VK_SUCCESS) {
        err = "Ring slot submit failed";
        return false;
    }
    return true;
}

bool VkBridge::wait_expert_2pass_slot(int slot, uint32_t n_embd, float* out_y, std::string& err) {
    if (!impl_ || !impl_->ready_2pass || slot < 0 || slot >= kRingSlots) {
        err = "Invalid ring slot or 2-pass pipeline not ready";
        return false;
    }
    auto& s = impl_->ring[slot];
    if (vkWaitForFences(impl_->device, 1, &s.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        err = "Ring slot wait failed";
        return false;
    }
    std::memcpy(out_y, s.buf_out.ptr, static_cast<size_t>(n_embd) * sizeof(float));
    return true;
}

void set_vk_offload_enabled(bool enabled) { g_vk_offload_enabled.store(enabled, std::memory_order_relaxed); }
bool is_vk_offload_enabled() { return g_vk_offload_enabled.load(std::memory_order_relaxed); }

void set_vk_no_spin(int us) { g_vk_no_spin.store(us, std::memory_order_relaxed); }
int get_vk_no_spin() { return g_vk_no_spin.load(std::memory_order_relaxed); }

void set_vk_max_nt(int max_nt) { g_vk_max_nt.store(std::clamp(max_nt, 1, 8), std::memory_order_relaxed); }
int get_vk_max_nt() { return g_vk_max_nt.load(std::memory_order_relaxed); }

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
        sf << "offload=" << (is_vk_offload_enabled() ? 1 : 0)
           << " max_nt=" << get_vk_max_nt()
           << " no_spin=" << get_vk_no_spin()
           << " vk_dispatches=" << vk_d
           << " cpu_fallbacks=" << cpu_f
           << " offload_pct=" << pct << "\n";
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
