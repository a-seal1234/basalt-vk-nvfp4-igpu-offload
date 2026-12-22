#include <vulkan/vulkan.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

static void vk_check(VkResult r, const char* m) {
    if (r != VK_SUCCESS) {
        std::cerr << "Vulkan error (" << r << "): " << m << "\n";
        std::exit(1);
    }
}

struct block_nvfp4 {
    uint8_t d[4];
    uint8_t qs[32];
};
static_assert(sizeof(block_nvfp4) == 36);

static float decode_ue4m3_x2(uint8_t x) {
    x &= 0x7Fu;
    if (x == 0u || x == 0x7Fu) return 0.0f;
    uint32_t e = x >> 3, m = x & 7u;
    if (e == 0u) return static_cast<float>(m) * (1.0f / 1024.0f);
    return std::bit_cast<float>(static_cast<uint32_t>(((e + 119u) << 23) | (m << 20)));
}

static float decode_ue4m3_f(uint8_t x) {
    x &= 0x7Fu;
    if (x == 0u || x == 0x7Fu) return 0.0f;
    uint32_t e = x >> 3, m = x & 7u;
    if (e == 0u) return static_cast<float>(m) * (1.0f / 512.0f);
    return std::bit_cast<float>(static_cast<uint32_t>(((e + 120u) << 23) | (m << 20)));
}

static int8_t decode_e2m1_x2(uint8_t nib) {
    static const int8_t mag2[8] = {0, 1, 2, 3, 4, 6, 8, 12};
    int8_t v = mag2[nib & 7u];
    return (nib & 8u) ? static_cast<int8_t>(-v) : v;
}

static float decode_e2m1_f(uint8_t nib) {
    return static_cast<float>(decode_e2m1_x2(nib)) * 0.5f;
}

static std::vector<char> read_bin(const char* p) {
    std::ifstream f(p, std::ios::ate | std::ios::binary);
    if (!f) { std::cerr << "Cannot open " << p << "\n"; std::exit(1); }
    std::vector<char> b(static_cast<size_t>(f.tellg()));
    f.seekg(0);
    f.read(b.data(), static_cast<std::streamsize>(b.size()));
    return b;
}

static uint32_t find_mt(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
    return UINT32_MAX;
}

struct Buf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* ptr = nullptr;
    size_t sz = 0;
};

static Buf alloc_host_buf(VkDevice dev, const VkPhysicalDeviceMemoryProperties& mp,
                          PFN_vkGetMemoryHostPointerPropertiesEXT fn, size_t min_sz) {
    Buf out;
    out.sz = (min_sz + 4095u) & ~size_t(4095u);
    if (posix_memalign(&out.ptr, 4096, out.sz) != 0) std::exit(1);
    std::memset(out.ptr, 0, out.sz);

    VkExternalMemoryBufferCreateInfo eb{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    eb.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.pNext = &eb;
    bci.size = out.sz;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    vk_check(vkCreateBuffer(dev, &bci, nullptr, &out.buf), "createBuf");

    VkMemoryHostPointerPropertiesEXT hp{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    vk_check(fn(dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, out.ptr, &hp), "hostProps");
    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(dev, out.buf, &mr);
    uint32_t mt = find_mt(mp, mr.memoryTypeBits & hp.memoryTypeBits,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkImportMemoryHostPointerInfoEXT imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
    imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    imp.pHostPointer = out.ptr;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.pNext = &imp;
    mai.allocationSize = out.sz;
    mai.memoryTypeIndex = mt;
    vk_check(vkAllocateMemory(dev, &mai, nullptr, &out.mem), "allocMem");
    vk_check(vkBindBufferMemory(dev, out.buf, out.mem, 0), "bindMem");
    return out;
}

struct PC1 { uint32_t n_ff, nb_embd, num_active, up_off_u32, tail_off_u32, nt; };
struct PC2 { uint32_t n_embd, nb_ff, num_active, down_off_u32, tail_off_u32, n_ff, nt; };

static VkPipeline make_pipe(VkDevice dev, VkPipelineLayout pl, const char* spv_path, VkShaderModule& sm_out) {
    auto spv = read_bin(spv_path);
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = spv.size();
    smci.pCode = reinterpret_cast<const uint32_t*>(spv.data());
    vk_check(vkCreateShaderModule(dev, &smci, nullptr, &sm_out), "shaderMod");
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    sg.requiredSubgroupSize = 32;
    VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    st.pNext = &sg; st.stage = VK_SHADER_STAGE_COMPUTE_BIT; st.module = sm_out; st.pName = "main";
    VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cp.stage = st; cp.layout = pl;
    VkPipeline p = VK_NULL_HANDLE;
    vk_check(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cp, nullptr, &p), "computePipe");
    return p;
}

int main() {
    const uint32_t n_embd = 256, n_ff = 512, num_active = 2, max_nt = 8;
    const uint32_t nb_embd = n_embd / 64, nb_ff = n_ff / 64;
    const size_t gu_bytes = static_cast<size_t>(n_ff) * nb_embd * 36;
    const size_t d_bytes  = static_cast<size_t>(n_embd) * nb_ff * 36;
    const size_t up_off   = gu_bytes;
    const size_t down_off = gu_bytes * 2;
    const size_t tail_off = down_off + d_bytes;
    const size_t exp_bytes = (tail_off + 16 + 255u) & ~size_t(255u);

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance inst = VK_NULL_HANDLE;
    vk_check(vkCreateInstance(&ici, nullptr, &inst), "inst");

    uint32_t cnt = 0; vkEnumeratePhysicalDevices(inst, &cnt, nullptr);
    std::vector<VkPhysicalDevice> devs(cnt); vkEnumeratePhysicalDevices(inst, &cnt, devs.data());
    VkPhysicalDevice phys = devs[0];
    for (auto d : devs) {
        VkPhysicalDeviceDrmPropertiesEXT drm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2}; p2.pNext = &drm;
        vkGetPhysicalDeviceProperties2(d, &p2);
        if (drm.hasRender && drm.renderMinor == 129) { phys = d; break; }
    }

    uint32_t qfc = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys, &qfc, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qfc); vkGetPhysicalDeviceQueueFamilyProperties(phys, &qfc, qfs.data());
    uint32_t qf = 0;
    for (uint32_t i = 0; i < qfc; ++i)
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) { qf = i; break; }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qf; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    f13.shaderIntegerDotProduct = VK_TRUE; f13.subgroupSizeControl = VK_TRUE;
    const char* ext = VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f13; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1; dci.ppEnabledExtensionNames = &ext;
    VkDevice dev = VK_NULL_HANDLE;
    vk_check(vkCreateDevice(phys, &dci, nullptr, &dev), "dev");
    VkQueue q = VK_NULL_HANDLE; vkGetDeviceQueue(dev, qf, 0, &q);
    VkPhysicalDeviceMemoryProperties mp{}; vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    auto fn = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(vkGetDeviceProcAddr(dev, "vkGetMemoryHostPointerPropertiesEXT"));

    Buf bw = alloc_host_buf(dev, mp, fn, exp_bytes * num_active);
    Buf bo = alloc_host_buf(dev, mp, fn, num_active * 4);
    Buf bxq = alloc_host_buf(dev, mp, fn, max_nt * n_embd);
    Buf bxd = alloc_host_buf(dev, mp, fn, max_nt * nb_embd * 2 * 4);
    Buf bm = alloc_host_buf(dev, mp, fn, max_nt * num_active * n_ff * 4);
    Buf by = alloc_host_buf(dev, mp, fn, max_nt * num_active * n_embd * 4);

    std::mt19937 rng(7);
    std::uniform_int_distribution<int> bd(0, 255), sd(0x18, 0x48), ad(-32, 32);
    std::uniform_real_distribution<float> fsd(0.01f, 0.05f);
    for (uint32_t e = 0; e < num_active; ++e) {
        auto* base = static_cast<uint8_t*>(bw.ptr) + e * exp_bytes;
        static_cast<uint32_t*>(bo.ptr)[e] = static_cast<uint32_t>(e * exp_bytes);
        auto* blks = reinterpret_cast<block_nvfp4*>(base);
        size_t nblk = (gu_bytes * 2 + d_bytes) / 36;
        for (size_t i = 0; i < nblk; ++i) {
            for (int j = 0; j < 4; ++j) blks[i].d[j] = static_cast<uint8_t>(sd(rng));
            for (int j = 0; j < 32; ++j) blks[i].qs[j] = static_cast<uint8_t>(bd(rng));
        }
        float tail[4] = {0.8f, 1.1f, 0.6f, 0.0f};
        std::memcpy(base + tail_off, tail, 16);
    }
    std::vector<int8_t> all_xq(max_nt * n_embd);
    std::vector<float> all_xd(max_nt * nb_embd * 2);
    for (uint32_t i = 0; i < max_nt * n_embd; ++i) all_xq[i] = static_cast<int8_t>(ad(rng));
    for (uint32_t i = 0; i < max_nt * nb_embd * 2; ++i) all_xd[i] = fsd(rng);
    std::memcpy(bxq.ptr, all_xq.data(), all_xq.size());
    std::memcpy(bxd.ptr, all_xd.data(), all_xd.size() * sizeof(float));

    // Layouts & pipelines
    VkDescriptorSetLayoutBinding b1[5]{}, b2[4]{};
    for (uint32_t i = 0; i < 5; ++i) b1[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    for (uint32_t i = 0; i < 4; ++i) b2[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayout dsl1, dsl2;
    VkDescriptorSetLayoutCreateInfo lc1{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 5, b1};
    VkDescriptorSetLayoutCreateInfo lc2{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 4, b2};
    vkCreateDescriptorSetLayout(dev, &lc1, nullptr, &dsl1);
    vkCreateDescriptorSetLayout(dev, &lc2, nullptr, &dsl2);
    VkPushConstantRange pr1{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC1)};
    VkPushConstantRange pr2{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC2)};
    VkPipelineLayout pl1, pl2;
    VkPipelineLayoutCreateInfo plc1{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl1, 1, &pr1};
    VkPipelineLayoutCreateInfo plc2{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl2, 1, &pr2};
    vkCreatePipelineLayout(dev, &plc1, nullptr, &pl1);
    vkCreatePipelineLayout(dev, &plc2, nullptr, &pl2);
    VkShaderModule sm1, sm2;
    VkPipeline p1 = make_pipe(dev, pl1, "basalt/build/shaders/nvfp4_gate_up_swiglu.spv", sm1);
    VkPipeline p2 = make_pipe(dev, pl2, "basalt/build/shaders/nvfp4_down.spv", sm2);

    VkDescriptorPoolSize psz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 9};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 2, 1, &psz};
    VkDescriptorPool dpool; vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool);
    VkDescriptorSetLayout dsls[2] = {dsl1, dsl2};
    VkDescriptorSet dss[2];
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 2, dsls};
    vkAllocateDescriptorSets(dev, &dsai, dss);

    VkDescriptorBufferInfo di1[5] = {{bw.buf,0,bw.sz},{bo.buf,0,bo.sz},{bxq.buf,0,bxq.sz},{bxd.buf,0,bxd.sz},{bm.buf,0,bm.sz}};
    VkDescriptorBufferInfo di2[4] = {{bw.buf,0,bw.sz},{bo.buf,0,bo.sz},{bm.buf,0,bm.sz},{by.buf,0,by.sz}};
    VkWriteDescriptorSet ws[9]{};
    for (int i = 0; i < 5; ++i) ws[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dss[0], (uint32_t)i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &di1[i], nullptr};
    for (int i = 0; i < 4; ++i) ws[5+i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dss[1], (uint32_t)i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &di2[i], nullptr};
    vkUpdateDescriptorSets(dev, 9, ws, 0, nullptr);

    // Single command buffer: Pass 1 -> barrier -> Pass 2 -> single vkQueueSubmit + fence wait
    VkCommandPool cp; VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, qf};
    vkCreateCommandPool(dev, &cpci, nullptr, &cp);
    VkCommandBuffer cmd; VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    vkAllocateCommandBuffers(dev, &cbai, &cmd);
    VkFence fence; VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    vkCreateFence(dev, &fci, nullptr, &fence);

    auto run_gpu = [&](uint32_t nt_val, uint32_t tok_offset, std::vector<float>& out_host) {
        std::memcpy(bxq.ptr, all_xq.data() + tok_offset * n_embd, nt_val * n_embd);
        std::memcpy(bxd.ptr, all_xd.data() + tok_offset * nb_embd * 2, nt_val * nb_embd * 2 * sizeof(float));
        PC1 pc1{n_ff, nb_embd, num_active, (uint32_t)(up_off/4), (uint32_t)(tail_off/4), nt_val};
        PC2 pc2{n_embd, nb_ff, num_active, (uint32_t)(down_off/4), (uint32_t)(tail_off/4), n_ff, nt_val};
        vkResetCommandBuffer(cmd, 0);
        vkResetFences(dev, 1, &fence);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkBeginCommandBuffer(cmd, &bi);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p1);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl1, 0, 1, &dss[0], 0, nullptr);
        vkCmdPushConstants(cmd, pl1, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc1), &pc1);
        vkCmdDispatch(cmd, (n_ff + 3u)/4u, num_active, 1);

        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p2);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl2, 0, 1, &dss[1], 0, nullptr);
        vkCmdPushConstants(cmd, pl2, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2), &pc2);
        const uint32_t dn_rows_per_wg = (nb_ff <= 10u) ? 12u : 4u;
        vkCmdDispatch(cmd, (n_embd + dn_rows_per_wg - 1u) / dn_rows_per_wg, num_active, 1);
        vkEndCommandBuffer(cmd);

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        vk_check(vkQueueSubmit(q, 1, &si, fence), "submit");
        vk_check(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX), "wait");
        out_host.resize(num_active * nt_val * n_embd);
        std::memcpy(out_host.data(), by.ptr, out_host.size() * sizeof(float));
    };

    // Baseline nt=1 per token (0..max_nt-1)
    std::vector<std::vector<float>> base_nt1(max_nt);
    for (uint32_t t = 0; t < max_nt; ++t) run_gpu(1u, t, base_nt1[t]);

    bool all_ok = true;
    const uint32_t test_nts[] = {1u, 3u, 8u};
    for (uint32_t nt_val : test_nts) {
        std::vector<float> got_all;
        run_gpu(nt_val, 0u, got_all);

        // Bit-exact / 1-ULP check vs nt=1 per token
        bool exact = true;
        double max_vs1 = 0.0, max_ref_mag = 0.0;
        for (uint32_t e = 0; e < num_active; ++e) {
            for (uint32_t t = 0; t < nt_val; ++t) {
                const float* got_ptr = got_all.data() + (e * nt_val + t) * n_embd;
                const float* b1_ptr = base_nt1[t].data() + e * n_embd;
                for (uint32_t ii = 0; ii < n_embd; ++ii) {
                    max_vs1 = std::max(max_vs1, static_cast<double>(std::fabs(got_ptr[ii] - b1_ptr[ii])));
                    max_ref_mag = std::max(max_ref_mag, static_cast<double>(std::fabs(b1_ptr[ii])));
                    if (std::memcmp(&got_ptr[ii], &b1_ptr[ii], sizeof(float)) != 0) exact = false;
                }
            }
        }
        double max_rel_vs1 = max_vs1 / (max_ref_mag + 1e-30);

        // CPU reference
        double max_abs = 0.0, dot = 0.0, ng = 0.0, nr = 0.0;
        for (uint32_t e = 0; e < num_active; ++e) {
            auto* base = static_cast<uint8_t*>(bw.ptr) + e * exp_bytes;
            float tail[4]; std::memcpy(tail, base + tail_off, 16);
            auto* g_blks = reinterpret_cast<block_nvfp4*>(base);
            auto* u_blks = reinterpret_cast<block_nvfp4*>(base + up_off);
            auto* d_blks = reinterpret_cast<block_nvfp4*>(base + down_off);
            for (uint32_t t = 0; t < nt_val; ++t) {
                const int8_t* xq = all_xq.data() + t * n_embd;
                const float* xd = all_xd.data() + t * nb_embd * 2;
                std::vector<float> mid(n_ff);
                for (uint32_t r = 0; r < n_ff; ++r) {
                    double ag = 0.0, au = 0.0;
                    for (uint32_t ib = 0; ib < nb_embd; ++ib) {
                        for (int s = 0; s < 4; ++s) {
                            float sx = xd[ib*2 + (s>>1)];
                            int dg = 0, du = 0;
                            for (int k = 0; k < 8; ++k) {
                                int x0 = xq[ib*64 + s*16 + k];
                                int x1 = xq[ib*64 + s*16 + k + 8];
                                dg += decode_e2m1_x2(g_blks[r*nb_embd+ib].qs[s*8+k] & 0xFu) * x0 + decode_e2m1_x2(g_blks[r*nb_embd+ib].qs[s*8+k] >> 4) * x1;
                                du += decode_e2m1_x2(u_blks[r*nb_embd+ib].qs[s*8+k] & 0xFu) * x0 + decode_e2m1_x2(u_blks[r*nb_embd+ib].qs[s*8+k] >> 4) * x1;
                            }
                            ag += dg * (decode_ue4m3_x2(g_blks[r*nb_embd+ib].d[s]) * sx);
                            au += du * (decode_ue4m3_x2(u_blks[r*nb_embd+ib].d[s]) * sx);
                        }
                    }
                    float gs = static_cast<float>(ag) * tail[0], us = static_cast<float>(au) * tail[1];
                    mid[r] = (gs / (1.0f + std::exp(-gs))) * us;
                }
                for (uint32_t r = 0; r < n_embd; ++r) {
                    double ad_sum = 0.0;
                    for (uint32_t ib = 0; ib < nb_ff; ++ib) {
                        for (int s = 0; s < 4; ++s) {
                            double v = 0.0;
                            for (int k = 0; k < 8; ++k) {
                                v += decode_e2m1_f(d_blks[r*nb_ff+ib].qs[s*8+k] & 0xFu) * mid[ib*64 + s*16 + k];
                                v += decode_e2m1_f(d_blks[r*nb_ff+ib].qs[s*8+k] >> 4) * mid[ib*64 + s*16 + k + 8];
                            }
                            ad_sum += v * decode_ue4m3_f(d_blks[r*nb_ff+ib].d[s]);
                        }
                    }
                    double ref = ad_sum * tail[2];
                    double got = got_all[(e * nt_val + t) * n_embd + r];
                    max_abs = std::max(max_abs, std::fabs(got - ref));
                    dot += got * ref; ng += got * got; nr += ref * ref;
                }
            }
        }
        double cos_sim = dot / (std::sqrt(ng) * std::sqrt(nr) + 1e-30);
        std::cout << std::fixed << std::setprecision(6)
                  << "2-pass nt=" << nt_val << ": max_abs=" << max_abs
                  << ", cosine=" << cos_sim
                  << ", max_vs_nt1=" << max_vs1
                  << ", max_rel_vs_nt1=" << std::scientific << max_rel_vs1
                  << ", bit_exact_vs_nt1=" << (exact ? "YES" : "NO") << "\n";
        if (!(cos_sim > 0.99999) || max_rel_vs1 > 1e-4) all_ok = false;
    }
    return all_ok ? 0 : 1;
}
