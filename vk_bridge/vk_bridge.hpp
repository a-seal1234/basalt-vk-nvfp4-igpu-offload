#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::vk_bridge {

struct ImportedLayer {
    void* host_ptr = nullptr;
    size_t size_bytes = 0;
    bool valid = false;
    void* vk_buffer = nullptr;
    void* vk_memory = nullptr;
};

class VkBridge {
public:
    VkBridge();
    ~VkBridge();

    VkBridge(const VkBridge&) = delete;
    VkBridge& operator=(const VkBridge&) = delete;

    // Initialize Vulkan on renderD129 (fallback: INTEGRATED_GPU), async compute queue, Wave32 pipeline.
    bool init(const std::string& spv_path, std::string& err);
    bool is_ready() const { return ready_; }

    // Zero-copy import a single layer's host expert span.
    // Strictly checks 4096-byte pointer alignment and 4096-byte size alignment.
    bool register_layer(int layer, void* host_ptr, size_t size_bytes, std::string& err);
    bool has_layer(int layer) const;

    // Batched matvec for all missed experts of a single layer in one vkQueueSubmit + fence wait.
    // x_q: num_blocks * 64 int8 values (packed uint32)
    // x_d: num_blocks * 2 float scales
    // expert_byte_offs: num_active byte offsets into layer's host buffer
    // out_y: num_active * M floats
    bool dispatch_matvec(int layer,
                         uint32_t M,
                         uint32_t num_blocks,
                         const uint32_t* expert_byte_offs,
                         uint32_t num_active,
                         const int8_t* x_q,
                         const float* x_d,
                         float* out_y,
                         std::string& err);

    // 2-pass single-submit full-expert dispatch (Pass 1: gate/up+SwiGLU -> barrier -> Pass 2: down).
    bool init_2pass(const std::string& gate_up_spv, const std::string& down_spv, std::string& err);
    bool dispatch_expert_2pass(const void* expert_blob,
                               size_t expert_bytes,
                               uint32_t n_embd,
                               uint32_t n_ff,
                               uint32_t up_off_bytes,
                               uint32_t down_off_bytes,
                               uint32_t tail_off_bytes,
                               const void* q8_0_act,
                               float* out_y,
                               std::string& err);

    // Non-blocking async split: submit immediately, wait only before consuming out_y.
    bool submit_expert_2pass_async(const void* expert_blob,
                                   size_t expert_bytes,
                                   uint32_t n_embd,
                                   uint32_t n_ff,
                                   uint32_t up_off_bytes,
                                   uint32_t down_off_bytes,
                                   uint32_t tail_off_bytes,
                                   const void* q8_0_act,
                                   std::string& err);
    bool wait_expert_2pass(uint32_t n_embd, float* out_y, std::string& err);

    // N=8 ring-buffered async dispatch (zero overwrites between concurrent missed experts in a layer).
    static constexpr int kRingSlots = 8;
    bool submit_expert_2pass_slot(int slot,
                                  const void* expert_blob,
                                  size_t expert_bytes,
                                  uint32_t n_embd,
                                  uint32_t n_ff,
                                  uint32_t up_off_bytes,
                                  uint32_t down_off_bytes,
                                  uint32_t tail_off_bytes,
                                  const void* q8_0_act,
                                  std::string& err);
    bool wait_expert_2pass_slot(int slot, uint32_t n_embd, float* out_y, std::string& err);

    // Batched per-layer dispatch: up to kRingSlots distinct experts recorded into ONE command buffer
    // (all K Pass 1 dispatches -> one barrier -> all K Pass 2 dispatches) and leaves with ONE vkQueueSubmit.
    // Each expert loads its weights ONCE and computes nt = 1..kMaxBatchNt token activations.
    static constexpr int kMaxBatchNt = 8;
    struct BatchJob {
        int slot;
        const void* expert_blob;
        size_t expert_bytes;
        uint32_t n_embd, n_ff, up_off_bytes, down_off_bytes, tail_off_bytes;
        int nt;
        const void* q8_0_act[kMaxBatchNt];
        float* out[kMaxBatchNt];
    };
    bool submit_expert_2pass_batch(int n, const BatchJob* jobs, std::string& err);
    bool wait_expert_2pass_batch(int n, const BatchJob* jobs, uint32_t n_embd, std::string& err);

    void shutdown();

    // Native Vulkan GTT arena for the expert complement: ONE VkDeviceMemory (HOST_VISIBLE | HOST_COHERENT |
    // HOST_CACHED, RADV memory type 5), mapped once. No HOST_POINTER/userptr import: the complement's chunk
    // buffers bind directly over this allocation, so vkQueueSubmit pays no amdgpu userptr page validation.
    // Returns the mapped host pointer (base of the arena) or nullptr when not ready, over the GTT budget,
    // already allocated, or on allocation failure. bytes gets rounded up with slack for chunk bindings.
    void* alloc_gtt_arena(size_t bytes, std::string& err);
    // Frees the GTT arena only when ptr matches the allocated arena.
    void free_gtt_arena(void* ptr);

private:
    bool ready_ = false;
    struct Impl;
    Impl* impl_ = nullptr;
};

// Global toggle set by CLI --host-backend vulkan (hot-switchable at runtime via atomics)
void set_vk_offload_enabled(bool enabled);
bool is_vk_offload_enabled();

// The process-wide VkBridge instance (the engine and the complement allocator must share one device).
VkBridge& global_vk_bridge();

void set_vk_no_spin(int us);
int get_vk_no_spin();

void set_vk_max_nt(int max_nt);
int get_vk_max_nt();

void set_vk_ts_enabled(bool enabled);
bool is_vk_ts_enabled();

void set_vk_fence_spin(int mode);
int get_vk_fence_spin();

void set_vk_min_k(int min_k);
int get_vk_min_k();

void set_vk_min_pairs(int min_pairs);
int get_vk_min_pairs();

void note_vk_job_nt(int nt);

// Unpack ggml block_q8_0 (34 bytes: fp16 d + int8 qs[32]) into aligned SOA (x_q, x_d).
void unpack_q8_0_to_soa(const void* q8_0_ptr, size_t num_q8_blocks, int8_t* x_q_out, float* x_d_out);

} // namespace basalt::vk_bridge
