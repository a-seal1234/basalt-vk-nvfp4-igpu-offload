#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::hip_bridge {

class HipBridge {
public:
    HipBridge();
    ~HipBridge();

    HipBridge(const HipBridge&) = delete;
    HipBridge& operator=(const HipBridge&) = delete;

    bool init(std::string& err);
    bool is_ready() const { return ready_; }
    void shutdown();

    static constexpr int kRingSlots = 8;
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

    // Normal-launch batched 2-pass dispatch:
    //   Pass 1 (gate/up + SwiGLU, hoisted E2M1 decode for nt=1..8)
    //   Pass 2 (down, Wave32 3-row/sg packing when num_blocks_ff <= 10)
    //   Coherent done flag written with __HIP_MEMORY_SCOPE_SYSTEM release, host polls with _mm_pause().
    bool submit_expert_2pass_batch(int n, const BatchJob* jobs, std::string& err);
    bool wait_expert_2pass_batch(int n, const BatchJob* jobs, uint32_t n_embd, std::string& err);

    // Zero-copy coherent mapped GTT arena for FileExpertSource complement:
    // Allocated via hipHostMalloc(..., hipHostMallocCoherent | hipHostMallocMapped).
    // Returns host pointer or nullptr on failure/disabled.
    void* alloc_gtt_arena(size_t bytes, std::string& err);
    void free_gtt_arena(void* ptr);
    bool is_in_arena(const void* ptr, size_t bytes) const;

private:
    bool ready_ = false;
    struct Impl;
    Impl* impl_ = nullptr;
};

void set_hip_offload_enabled(bool enabled);
bool is_hip_offload_enabled();

HipBridge& global_hip_bridge();

void set_hip_no_spin(int us);
int get_hip_no_spin();

void set_hip_max_nt(int max_nt);
int get_hip_max_nt();

void set_hip_ts_enabled(bool enabled);
bool is_hip_ts_enabled();

void set_hip_min_k(int min_k);
int get_hip_min_k();

void set_hip_min_pairs(int min_pairs);
int get_hip_min_pairs();

void set_hip_fence_spin(int mode);
int get_hip_fence_spin();

void set_hip_doorbell_enabled(bool enabled);
bool is_hip_doorbell_enabled();

void note_hip_job_nt(int nt);

void unpack_q8_0_to_soa(const void* q8_0_ptr, size_t num_q8_blocks, int8_t* x_q_out, float* x_d_out);

} // namespace basalt::hip_bridge

extern "C" {
void* basalt_alloc_hip_gtt_arena(size_t bytes);
void basalt_free_hip_gtt_arena(void* ptr);
void basalt_hip_write_stats(unsigned long long hip_d, unsigned long long cpu_f);
int basalt_get_hip_no_spin();
}
