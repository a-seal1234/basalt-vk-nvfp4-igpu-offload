#include "hip_bridge.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
static inline void cpu_pause() { _mm_pause(); }
#else
static inline void cpu_pause() {}
#endif

namespace basalt::hip_bridge {

namespace {

// ---------------------------------------------------------------------------
// Global runtime knobs & stats (shared config path with run_ab4.py)
// ---------------------------------------------------------------------------
std::atomic<bool> g_hip_offload_enabled{false};
std::atomic<int> g_hip_no_spin{1};
std::atomic<int> g_hip_max_nt{8};
std::atomic<bool> g_hip_ts_enabled{false};
std::atomic<int> g_hip_fence_spin{1};
std::atomic<int> g_hip_min_k{1};
std::atomic<int> g_hip_min_pairs{1};
std::atomic<bool> g_hip_doorbell_enabled{false};

struct HipStats {
    std::atomic<unsigned long long> submits{0};
    std::atomic<unsigned long long> waits{0};
    std::atomic<unsigned long long> batch_cnt{0};
    std::atomic<unsigned long long> batch_k_sum{0};
    std::atomic<unsigned long long> hip_jobs{0};
    std::atomic<unsigned long long> dup_pairs{0};
    std::atomic<unsigned long long> nt_hist[9]{};

    std::atomic<unsigned long long> prep_ns{0};
    std::atomic<unsigned long long> launch_ns{0};
    std::atomic<unsigned long long> submit_ns{0};
    std::atomic<unsigned long long> wait_ns{0};
    std::atomic<unsigned long long> copy_ns{0};
    std::atomic<unsigned long long> spin_iters{0};
    std::atomic<unsigned long long> max_wait_us{0};
    std::atomic<unsigned long long> db_relaunches{0};

    std::atomic<unsigned long long> ts_samples{0};
    std::atomic<long long> ts_queue_delay_ns{0};
    std::atomic<long long> ts_pass1_ns{0};
    std::atomic<long long> ts_pass2_ns{0};
    std::atomic<long long> ts_gpu_total_ns{0};
    std::atomic<long long> ts_fence_wakeup_ns{0};
    std::atomic<long long> ts_submit_to_wait_ns{0};
    std::atomic<long long> ts_gpu_idle_before_wait_ns{0};
    std::atomic<unsigned long long> ts_bytes{0};
};

HipStats g_stats;

static inline void atomic_max_u64(std::atomic<unsigned long long>& dst, unsigned long long val) {
    unsigned long long cur = dst.load(std::memory_order_relaxed);
    while (val > cur && !dst.compare_exchange_weak(cur, val, std::memory_order_relaxed)) {}
}

// Fast IEEE 754 binary16 -> binary32 conversion (matches vk_bridge).
static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// ---------------------------------------------------------------------------
// Device helpers & NVFP4 2-pass kernels (gfx1103 Wave32)
// ---------------------------------------------------------------------------
struct alignas(64) ExpertMeta {
    const uint32_t* w_u32;
    uint32_t up_off_u32;
    uint32_t down_off_u32;
    uint32_t tail_off_u32;
    uint32_t nt;
    uint32_t pair_base;
    uint32_t pad0;
    uint32_t pad1;
};

struct alignas(64) DoneCtrl {
    alignas(64) uint32_t done_seq;
    alignas(64) uint32_t cmd_seq;
    alignas(64) uint32_t exit_flag;
    alignas(64) uint32_t kernel_alive;
    alignas(64) uint32_t n_embd;
    alignas(64) uint32_t n_ff;
    alignas(64) uint32_t nb_embd;
    alignas(64) uint32_t nb_ff;
    alignas(64) uint32_t num_active;
    alignas(64) uint64_t idle_timeout_spins;
};

struct alignas(64) DevSync {
    alignas(64) uint32_t work_seq;
    alignas(64) uint32_t work_exit;
    alignas(64) uint32_t p1_cnt;
    alignas(64) uint32_t p1_seq;
    alignas(64) uint32_t p2_cnt;
    alignas(64) uint32_t n_embd;
    alignas(64) uint32_t n_ff;
    alignas(64) uint32_t nb_embd;
    alignas(64) uint32_t nb_ff;
    alignas(64) uint32_t num_active;
};

__device__ __forceinline__ int decode_e2m1_x2(uint32_t nibble) {
    constexpr uint32_t E2M1_MAG2_LUT = 0xC8643210u;
    uint32_t mag = (E2M1_MAG2_LUT >> ((nibble & 7u) * 4u)) & 0xFu;
    int v = static_cast<int>(mag);
    return ((nibble & 8u) != 0u) ? -v : v;
}

__device__ __forceinline__ uint32_t unpack_4_e2m1(uint32_t n0, uint32_t n1, uint32_t n2, uint32_t n3) {
    uint32_t w0 = static_cast<uint32_t>(decode_e2m1_x2(n0)) & 0xFFu;
    uint32_t w1 = static_cast<uint32_t>(decode_e2m1_x2(n1)) & 0xFFu;
    uint32_t w2 = static_cast<uint32_t>(decode_e2m1_x2(n2)) & 0xFFu;
    uint32_t w3 = static_cast<uint32_t>(decode_e2m1_x2(n3)) & 0xFFu;
    return w0 | (w1 << 8) | (w2 << 16) | (w3 << 24);
}

__device__ __forceinline__ float decode_ue4m3_x2(uint32_t x) {
    x &= 0x7Fu;
    if (x == 0u || x == 0x7Fu) return 0.0f;
    uint32_t e = x >> 3;
    uint32_t m = x & 7u;
    if (e == 0u) return static_cast<float>(m) * (1.0f / 1024.0f);
    return __uint_as_float(((e + 119u) << 23) | (m << 20));
}

__device__ __forceinline__ float decode_ue4m3_f(uint32_t x) {
    x &= 0x7Fu;
    if (x == 0u || x == 0x7Fu) return 0.0f;
    uint32_t e = x >> 3;
    uint32_t m = x & 7u;
    if (e == 0u) return static_cast<float>(m) * (1.0f / 512.0f);
    return __uint_as_float(((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ int dot4_i8(uint32_t a, uint32_t b) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, static_cast<int>(a), true, static_cast<int>(b), 0, false);
#else
    int8_t a0 = static_cast<int8_t>(a & 0xFFu);
    int8_t a1 = static_cast<int8_t>((a >> 8) & 0xFFu);
    int8_t a2 = static_cast<int8_t>((a >> 16) & 0xFFu);
    int8_t a3 = static_cast<int8_t>((a >> 24) & 0xFFu);
    int8_t b0 = static_cast<int8_t>(b & 0xFFu);
    int8_t b1 = static_cast<int8_t>((b >> 8) & 0xFFu);
    int8_t b2 = static_cast<int8_t>((b >> 16) & 0xFFu);
    int8_t b3 = static_cast<int8_t>((b >> 24) & 0xFFu);
    return a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
#endif
}

__device__ __forceinline__ int dot_nibble_word(uint32_t qs_word, uint32_t x_word, bool high) {
    uint32_t shift = high ? 4u : 0u;
    uint32_t b0 = (qs_word >> (0u + shift)) & 0xFu;
    uint32_t b1 = (qs_word >> (8u + shift)) & 0xFu;
    uint32_t b2 = (qs_word >> (16u + shift)) & 0xFu;
    uint32_t b3 = (qs_word >> (24u + shift)) & 0xFu;
    return dot4_i8(unpack_4_e2m1(b0, b1, b2, b3), x_word);
}

__device__ __forceinline__ void unpack_pair_e2m1(uint32_t q0, uint32_t q1,
                                                 uint32_t& w0, uint32_t& w1,
                                                 uint32_t& w2, uint32_t& w3) {
    w0 = unpack_4_e2m1(q0 & 0xFu, (q0 >> 8) & 0xFu, (q0 >> 16) & 0xFu, (q0 >> 24) & 0xFu);
    w1 = unpack_4_e2m1(q1 & 0xFu, (q1 >> 8) & 0xFu, (q1 >> 16) & 0xFu, (q1 >> 24) & 0xFu);
    w2 = unpack_4_e2m1((q0 >> 4) & 0xFu, (q0 >> 12) & 0xFu, (q0 >> 20) & 0xFu, (q0 >> 28) & 0xFu);
    w3 = unpack_4_e2m1((q1 >> 4) & 0xFu, (q1 >> 12) & 0xFu, (q1 >> 20) & 0xFu, (q1 >> 28) & 0xFu);
}

__device__ __forceinline__ int dot_packed_pair(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                                               const uint32_t* __restrict__ x_q, uint32_t x_base) {
    const uint4 xv = *reinterpret_cast<const uint4*>(x_q + x_base);
    return dot4_i8(w0, xv.x)
         + dot4_i8(w1, xv.y)
         + dot4_i8(w2, xv.z)
         + dot4_i8(w3, xv.w);
}

__device__ __forceinline__ float sg_reduce_sum_32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor(v, offset, 32);
    }
    return v;
}

__device__ __forceinline__ float decode_e2m1_f(uint32_t nib) {
    uint32_t mag2 = (0xC8643210u >> ((nib & 7u) * 4u)) & 0xFu;
    float v = static_cast<float>(mag2) * 0.5f;
    return ((nib & 8u) != 0u) ? -v : v;
}

__device__ __forceinline__ float dot_qs_word(uint32_t qs_word, const float* __restrict__ mid_f,
                                             uint32_t x_base, bool high) {
    uint32_t shift = high ? 4u : 0u;
    float s = 0.0f;
    s += decode_e2m1_f((qs_word >> (0u + shift)) & 0xFu) * mid_f[x_base + 0u];
    s += decode_e2m1_f((qs_word >> (8u + shift)) & 0xFu) * mid_f[x_base + 1u];
    s += decode_e2m1_f((qs_word >> (16u + shift)) & 0xFu) * mid_f[x_base + 2u];
    s += decode_e2m1_f((qs_word >> (24u + shift)) & 0xFu) * mid_f[x_base + 3u];
    return s;
}

__device__ __forceinline__ float dot_qs_f4(uint32_t qs_word, const float4& mx, bool high) {
    uint32_t shift = high ? 4u : 0u;
    float s = 0.0f;
    s += decode_e2m1_f((qs_word >> (0u + shift)) & 0xFu) * mx.x;
    s += decode_e2m1_f((qs_word >> (8u + shift)) & 0xFu) * mx.y;
    s += decode_e2m1_f((qs_word >> (16u + shift)) & 0xFu) * mx.z;
    s += decode_e2m1_f((qs_word >> (24u + shift)) & 0xFu) * mx.w;
    return s;
}

__device__ __forceinline__ void decode_qs_word_f(uint32_t qs_word, bool high, float4& w) {
    uint32_t shift = high ? 4u : 0u;
    w.x = decode_e2m1_f((qs_word >> (0u + shift)) & 0xFu);
    w.y = decode_e2m1_f((qs_word >> (8u + shift)) & 0xFu);
    w.z = decode_e2m1_f((qs_word >> (16u + shift)) & 0xFu);
    w.w = decode_e2m1_f((qs_word >> (24u + shift)) & 0xFu);
}

__device__ __forceinline__ float dot_decoded_f4(const float4& w, const float4& mx) {
    return w.x * mx.x + w.y * mx.y + w.z * mx.z + w.w * mx.w;
}

__device__ __forceinline__ void eval_subblock_nt(uint32_t q0, uint32_t q1, float scale,
                                                 const float* __restrict__ mid_f,
                                                 uint32_t mid_base, uint32_t ib_off,
                                                 uint32_t n_ff, uint32_t nt,
                                                 float blk[8], bool overwrite) {
    float4 l0, l1, h0, h1;
    decode_qs_word_f(q0, false, l0);
    decode_qs_word_f(q1, false, l1);
    decode_qs_word_f(q0, true, h0);
    decode_qs_word_f(q1, true, h1);
    for (uint32_t t = 0u; t < nt; ++t) {
        const float4* mf4 = reinterpret_cast<const float4*>(mid_f + mid_base + t * n_ff + ib_off);
        float v = dot_decoded_f4(l0, mf4[0])
                + dot_decoded_f4(l1, mf4[1])
                + dot_decoded_f4(h0, mf4[2])
                + dot_decoded_f4(h1, mf4[3]);
        if (overwrite) blk[t] = v * scale;
        else blk[t] += v * scale;
    }
}

// Pass 1: gate/up NVFP4 matvec + SwiGLU (Wave32, 4 subgroups/WG = 128 threads, 1 row/sg)
__global__ __launch_bounds__(128)
void nvfp4_gate_up_swiglu_kernel(const ExpertMeta* __restrict__ metas,
                                 const uint32_t* __restrict__ x_q,
                                 const float* __restrict__ x_d,
                                 float* __restrict__ mid_f,
                                 uint32_t n_ff,
                                 uint32_t num_blocks_embd,
                                 uint32_t num_active) {
    const uint32_t slot = blockIdx.y;
    if (slot >= num_active) return;

    const uint32_t sg_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + sg_id;
    if (row >= n_ff) return;

    const ExpertMeta meta = metas[slot];
    const uint32_t* __restrict__ w_u32 = meta.w_u32;
    const uint32_t nt = (meta.nt == 0u) ? 1u : (meta.nt > 8u ? 8u : meta.nt);
    const uint32_t pair_base = meta.pair_base;

    const uint32_t row_stride = num_blocks_embd * 9u;
    const uint32_t g_base = row * row_stride;
    const uint32_t u_base = meta.up_off_u32 + row * row_stride;
    const uint32_t xq_tok_stride = num_blocks_embd * 16u;
    const uint32_t xd_tok_stride = num_blocks_embd * 2u;
    const uint32_t xq_slot_base = pair_base * xq_tok_stride;
    const uint32_t xd_slot_base = pair_base * xd_tok_stride;

    if (nt == 1u) {
        float acc_g = 0.0f;
        float acc_u = 0.0f;
        for (uint32_t ib = lane; ib < num_blocks_embd; ib += 32u) {
            uint32_t gb = g_base + ib * 9u;
            uint32_t ub = u_base + ib * 9u;
            uint32_t gd  = w_u32[gb];
            uint32_t gq0 = w_u32[gb + 1u]; uint32_t gq1 = w_u32[gb + 2u];
            uint32_t gq2 = w_u32[gb + 3u]; uint32_t gq3 = w_u32[gb + 4u];
            uint32_t gq4 = w_u32[gb + 5u]; uint32_t gq5 = w_u32[gb + 6u];
            uint32_t gq6 = w_u32[gb + 7u]; uint32_t gq7 = w_u32[gb + 8u];
            uint32_t ud  = w_u32[ub];
            uint32_t uq0 = w_u32[ub + 1u]; uint32_t uq1 = w_u32[ub + 2u];
            uint32_t uq2 = w_u32[ub + 3u]; uint32_t uq3 = w_u32[ub + 4u];
            uint32_t uq4 = w_u32[ub + 5u]; uint32_t uq5 = w_u32[ub + 6u];
            uint32_t uq6 = w_u32[ub + 7u]; uint32_t uq7 = w_u32[ub + 8u];

            float gs0 = decode_ue4m3_x2(gd & 0xFFu);
            float gs1 = decode_ue4m3_x2((gd >> 8) & 0xFFu);
            float gs2 = decode_ue4m3_x2((gd >> 16) & 0xFFu);
            float gs3 = decode_ue4m3_x2((gd >> 24) & 0xFFu);
            float us0 = decode_ue4m3_x2(ud & 0xFFu);
            float us1 = decode_ue4m3_x2((ud >> 8) & 0xFFu);
            float us2 = decode_ue4m3_x2((ud >> 16) & 0xFFu);
            float us3 = decode_ue4m3_x2((ud >> 24) & 0xFFu);

            uint32_t xb = xq_slot_base + ib * 16u;
            float xd0 = x_d[xd_slot_base + ib * 2u];
            float xd1 = x_d[xd_slot_base + ib * 2u + 1u];

            const uint4 xA = *reinterpret_cast<const uint4*>(x_q + xb + 0u);
            const uint4 xB = *reinterpret_cast<const uint4*>(x_q + xb + 4u);
            const uint4 xC = *reinterpret_cast<const uint4*>(x_q + xb + 8u);
            const uint4 xD = *reinterpret_cast<const uint4*>(x_q + xb + 12u);

            int g0 = dot_nibble_word(gq0, xA.x, false) + dot_nibble_word(gq1, xA.y, false)
                   + dot_nibble_word(gq0, xA.z, true)  + dot_nibble_word(gq1, xA.w, true);
            int g1 = dot_nibble_word(gq2, xB.x, false) + dot_nibble_word(gq3, xB.y, false)
                   + dot_nibble_word(gq2, xB.z, true)  + dot_nibble_word(gq3, xB.w, true);
            int g2 = dot_nibble_word(gq4, xC.x, false) + dot_nibble_word(gq5, xC.y, false)
                   + dot_nibble_word(gq4, xC.z, true)  + dot_nibble_word(gq5, xC.w, true);
            int g3 = dot_nibble_word(gq6, xD.x, false) + dot_nibble_word(gq7, xD.y, false)
                   + dot_nibble_word(gq6, xD.z, true)  + dot_nibble_word(gq7, xD.w, true);

            int u0 = dot_nibble_word(uq0, xA.x, false) + dot_nibble_word(uq1, xA.y, false)
                   + dot_nibble_word(uq0, xA.z, true)  + dot_nibble_word(uq1, xA.w, true);
            int u1 = dot_nibble_word(uq2, xB.x, false) + dot_nibble_word(uq3, xB.y, false)
                   + dot_nibble_word(uq2, xB.z, true)  + dot_nibble_word(uq3, xB.w, true);
            int u2 = dot_nibble_word(uq4, xC.x, false) + dot_nibble_word(uq5, xC.y, false)
                   + dot_nibble_word(uq4, xC.z, true)  + dot_nibble_word(uq5, xC.w, true);
            int u3 = dot_nibble_word(uq6, xD.x, false) + dot_nibble_word(uq7, xD.y, false)
                   + dot_nibble_word(uq6, xD.z, true)  + dot_nibble_word(uq7, xD.w, true);

            acc_g += static_cast<float>(g0) * (gs0 * xd0) + static_cast<float>(g1) * (gs1 * xd0)
                   + static_cast<float>(g2) * (gs2 * xd1) + static_cast<float>(g3) * (gs3 * xd1);
            acc_u += static_cast<float>(u0) * (us0 * xd0) + static_cast<float>(u1) * (us1 * xd0)
                   + static_cast<float>(u2) * (us2 * xd1) + static_cast<float>(u3) * (us3 * xd1);
        }
        float g = sg_reduce_sum_32(acc_g);
        float u = sg_reduce_sum_32(acc_u);
        if (lane == 0u) {
            float s_gate = __uint_as_float(w_u32[meta.tail_off_u32]);
            float s_up   = __uint_as_float(w_u32[meta.tail_off_u32 + 1u]);
            float gs = g * s_gate;
            float us = u * s_up;
            mid_f[pair_base * n_ff + row] = (gs / (1.0f + expf(-gs))) * us;
        }
        return;
    }

    float acc_g[8];
    float acc_u[8];
    #pragma unroll
    for (uint32_t t = 0u; t < 8u; ++t) {
        acc_g[t] = 0.0f;
        acc_u[t] = 0.0f;
    }
    for (uint32_t ib = lane; ib < num_blocks_embd; ib += 32u) {
        uint32_t gb = g_base + ib * 9u;
        uint32_t ub = u_base + ib * 9u;
        uint32_t gd  = w_u32[gb];
        uint32_t gq0 = w_u32[gb + 1u]; uint32_t gq1 = w_u32[gb + 2u];
        uint32_t gq2 = w_u32[gb + 3u]; uint32_t gq3 = w_u32[gb + 4u];
        uint32_t gq4 = w_u32[gb + 5u]; uint32_t gq5 = w_u32[gb + 6u];
        uint32_t gq6 = w_u32[gb + 7u]; uint32_t gq7 = w_u32[gb + 8u];
        uint32_t ud  = w_u32[ub];
        uint32_t uq0 = w_u32[ub + 1u]; uint32_t uq1 = w_u32[ub + 2u];
        uint32_t uq2 = w_u32[ub + 3u]; uint32_t uq3 = w_u32[ub + 4u];
        uint32_t uq4 = w_u32[ub + 5u]; uint32_t uq5 = w_u32[ub + 6u];
        uint32_t uq6 = w_u32[ub + 7u]; uint32_t uq7 = w_u32[ub + 8u];

        float gs0 = decode_ue4m3_x2(gd & 0xFFu);
        float gs1 = decode_ue4m3_x2((gd >> 8) & 0xFFu);
        float gs2 = decode_ue4m3_x2((gd >> 16) & 0xFFu);
        float gs3 = decode_ue4m3_x2((gd >> 24) & 0xFFu);
        float us0 = decode_ue4m3_x2(ud & 0xFFu);
        float us1 = decode_ue4m3_x2((ud >> 8) & 0xFFu);
        float us2 = decode_ue4m3_x2((ud >> 16) & 0xFFu);
        float us3 = decode_ue4m3_x2((ud >> 24) & 0xFFu);

        uint32_t ib_x = ib * 16u;
        uint32_t ib_xd = ib * 2u;
        float blk_g[8];
        float blk_u[8];
        uint32_t gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3;

        // Sub-block 0: unpack weights ONCE, reuse across all nt tokens
        unpack_pair_e2m1(gq0, gq1, gw0, gw1, gw2, gw3);
        unpack_pair_e2m1(uq0, uq1, uw0, uw1, uw2, uw3);
        for (uint32_t t = 0u; t < nt; ++t) {
            float xd0 = x_d[xd_slot_base + t * xd_tok_stride + ib_xd];
            uint32_t xb = xq_slot_base + t * xq_tok_stride + ib_x;
            blk_g[t] = static_cast<float>(dot_packed_pair(gw0, gw1, gw2, gw3, x_q, xb)) * (gs0 * xd0);
            blk_u[t] = static_cast<float>(dot_packed_pair(uw0, uw1, uw2, uw3, x_q, xb)) * (us0 * xd0);
        }
        // Sub-block 1
        unpack_pair_e2m1(gq2, gq3, gw0, gw1, gw2, gw3);
        unpack_pair_e2m1(uq2, uq3, uw0, uw1, uw2, uw3);
        for (uint32_t t = 0u; t < nt; ++t) {
            float xd0 = x_d[xd_slot_base + t * xd_tok_stride + ib_xd];
            uint32_t xb = xq_slot_base + t * xq_tok_stride + ib_x + 4u;
            blk_g[t] += static_cast<float>(dot_packed_pair(gw0, gw1, gw2, gw3, x_q, xb)) * (gs1 * xd0);
            blk_u[t] += static_cast<float>(dot_packed_pair(uw0, uw1, uw2, uw3, x_q, xb)) * (us1 * xd0);
        }
        // Sub-block 2
        unpack_pair_e2m1(gq4, gq5, gw0, gw1, gw2, gw3);
        unpack_pair_e2m1(uq4, uq5, uw0, uw1, uw2, uw3);
        for (uint32_t t = 0u; t < nt; ++t) {
            float xd1 = x_d[xd_slot_base + t * xd_tok_stride + ib_xd + 1u];
            uint32_t xb = xq_slot_base + t * xq_tok_stride + ib_x + 8u;
            blk_g[t] += static_cast<float>(dot_packed_pair(gw0, gw1, gw2, gw3, x_q, xb)) * (gs2 * xd1);
            blk_u[t] += static_cast<float>(dot_packed_pair(uw0, uw1, uw2, uw3, x_q, xb)) * (us2 * xd1);
        }
        // Sub-block 3
        unpack_pair_e2m1(gq6, gq7, gw0, gw1, gw2, gw3);
        unpack_pair_e2m1(uq6, uq7, uw0, uw1, uw2, uw3);
        for (uint32_t t = 0u; t < nt; ++t) {
            float xd1 = x_d[xd_slot_base + t * xd_tok_stride + ib_xd + 1u];
            uint32_t xb = xq_slot_base + t * xq_tok_stride + ib_x + 12u;
            acc_g[t] += blk_g[t] + static_cast<float>(dot_packed_pair(gw0, gw1, gw2, gw3, x_q, xb)) * (gs3 * xd1);
            acc_u[t] += blk_u[t] + static_cast<float>(dot_packed_pair(uw0, uw1, uw2, uw3, x_q, xb)) * (us3 * xd1);
        }
    }

    float s_gate = 0.0f;
    float s_up = 0.0f;
    if (lane == 0u) {
        s_gate = __uint_as_float(w_u32[meta.tail_off_u32]);
        s_up   = __uint_as_float(w_u32[meta.tail_off_u32 + 1u]);
    }
    for (uint32_t t = 0u; t < nt; ++t) {
        float g = sg_reduce_sum_32(acc_g[t]);
        float u = sg_reduce_sum_32(acc_u[t]);
        if (lane == 0u) {
            float gs = g * s_gate;
            float us = u * s_up;
            mid_f[(pair_base + t) * n_ff + row] = (gs / (1.0f + expf(-gs))) * us;
        }
    }
}

// Pass 2: down NVFP4 matvec reading float SwiGLU intermediate directly
// Wave32 3-row/sg packing when num_blocks_ff <= 10 (e.g. n_ff=640 -> 30/32 lanes active).
// Fuses coherent done_seq signaling via last-WG atomic counter (eliminates 3rd kernel launch).
__global__ __launch_bounds__(128)
void nvfp4_down_kernel(const ExpertMeta* __restrict__ metas,
                       const float* __restrict__ mid_f,
                       float* __restrict__ out_y,
                       DoneCtrl* ctrl,
                       uint32_t* d_wg_done_cnt,
                       uint32_t n_embd,
                       uint32_t num_blocks_ff,
                       uint32_t n_ff,
                       uint32_t num_active,
                       uint32_t total_wgs,
                       uint32_t seq) {
    const uint32_t slot = blockIdx.y;
    const uint32_t sg_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    if (slot < num_active) {
        const ExpertMeta meta = metas[slot];
        const uint32_t* __restrict__ w_u32 = meta.w_u32;
        const uint32_t nt = (meta.nt == 0u) ? 1u : (meta.nt > 8u ? 8u : meta.nt);
        const uint32_t pair_base = meta.pair_base;
        const uint32_t row_stride = num_blocks_ff * 9u;
        const uint32_t mid_base = pair_base * n_ff;

        if (num_blocks_ff <= 10u && num_blocks_ff > 0u) {
            const uint32_t local_row = lane / num_blocks_ff;
            const uint32_t ib = lane - local_row * num_blocks_ff;
            const uint32_t row = (blockIdx.x * 4u + sg_id) * 3u + local_row;
            const bool is_active = (local_row < 3u) && (row < n_embd);

            uint32_t dw = 0u, q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u, q4 = 0u, q5 = 0u, q6 = 0u, q7 = 0u;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            if (is_active) {
                uint32_t b_word = meta.down_off_u32 + row * row_stride + ib * 9u;
                dw = w_u32[b_word];
                q0 = w_u32[b_word + 1u]; q1 = w_u32[b_word + 2u];
                q2 = w_u32[b_word + 3u]; q3 = w_u32[b_word + 4u];
                q4 = w_u32[b_word + 5u]; q5 = w_u32[b_word + 6u];
                q6 = w_u32[b_word + 7u]; q7 = w_u32[b_word + 8u];
                s0 = decode_ue4m3_f(dw & 0xFFu);
                s1 = decode_ue4m3_f((dw >> 8) & 0xFFu);
                s2 = decode_ue4m3_f((dw >> 16) & 0xFFu);
                s3 = decode_ue4m3_f((dw >> 24) & 0xFFu);
            }

            if (nt == 1u) {
                float v = 0.0f;
                if (is_active) {
                    const float4* mf4 = reinterpret_cast<const float4*>(mid_f + mid_base + ib * 64u);
                    float v0 = dot_qs_f4(q0, mf4[0], false)  + dot_qs_f4(q1, mf4[1], false)
                             + dot_qs_f4(q0, mf4[2], true)   + dot_qs_f4(q1, mf4[3], true);
                    float v1 = dot_qs_f4(q2, mf4[4], false)  + dot_qs_f4(q3, mf4[5], false)
                             + dot_qs_f4(q2, mf4[6], true)   + dot_qs_f4(q3, mf4[7], true);
                    float v2 = dot_qs_f4(q4, mf4[8], false)  + dot_qs_f4(q5, mf4[9], false)
                             + dot_qs_f4(q4, mf4[10], true)  + dot_qs_f4(q5, mf4[11], true);
                    float v3 = dot_qs_f4(q6, mf4[12], false) + dot_qs_f4(q7, mf4[13], false)
                             + dot_qs_f4(q6, mf4[14], true)  + dot_qs_f4(q7, mf4[15], true);
                    v = v0 * s0 + v1 * s1 + v2 * s2 + v3 * s3;
                }
                float o;
                o = __shfl(v, min(lane + 8u, 31u), 32); if (is_active && ib + 8u < num_blocks_ff) v += o;
                o = __shfl(v, min(lane + 4u, 31u), 32); if (is_active && ib + 4u < num_blocks_ff) v += o;
                o = __shfl(v, min(lane + 2u, 31u), 32); if (is_active && ib + 2u < num_blocks_ff) v += o;
                o = __shfl(v, min(lane + 1u, 31u), 32); if (is_active && ib + 1u < num_blocks_ff) v += o;
                if (is_active && ib == 0u) {
                    float s_down = __uint_as_float(w_u32[meta.tail_off_u32 + 2u]);
                    out_y[pair_base * n_embd + row] = v * s_down;
                }
            } else {
                float acc[8];
                #pragma unroll
                for (uint32_t t = 0u; t < 8u; ++t) acc[t] = 0.0f;
                if (is_active) {
                    uint32_t ib_off = ib * 64u;
                    eval_subblock_nt(q0, q1, s0, mid_f, mid_base, ib_off + 0u,  n_ff, nt, acc, true);
                    eval_subblock_nt(q2, q3, s1, mid_f, mid_base, ib_off + 16u, n_ff, nt, acc, false);
                    eval_subblock_nt(q4, q5, s2, mid_f, mid_base, ib_off + 32u, n_ff, nt, acc, false);
                    eval_subblock_nt(q6, q7, s3, mid_f, mid_base, ib_off + 48u, n_ff, nt, acc, false);
                }
                float s_down = 0.0f;
                if (is_active && ib == 0u) {
                    s_down = __uint_as_float(w_u32[meta.tail_off_u32 + 2u]);
                }
                for (uint32_t t = 0u; t < nt; ++t) {
                    float v = acc[t];
                    float o;
                    o = __shfl(v, min(lane + 8u, 31u), 32); if (is_active && ib + 8u < num_blocks_ff) v += o;
                    o = __shfl(v, min(lane + 4u, 31u), 32); if (is_active && ib + 4u < num_blocks_ff) v += o;
                    o = __shfl(v, min(lane + 2u, 31u), 32); if (is_active && ib + 2u < num_blocks_ff) v += o;
                    o = __shfl(v, min(lane + 1u, 31u), 32); if (is_active && ib + 1u < num_blocks_ff) v += o;
                    if (is_active && ib == 0u) {
                        out_y[(pair_base + t) * n_embd + row] = v * s_down;
                    }
                }
            }
        } else {
            // General path (num_blocks_ff > 10): 1 row/sg
            const uint32_t row = blockIdx.x * 4u + sg_id;
            if (row < n_embd) {
                const uint32_t d_base = meta.down_off_u32 + row * row_stride;
                if (nt == 1u) {
                    float acc = 0.0f;
                    for (uint32_t ib = lane; ib < num_blocks_ff; ib += 32u) {
                        uint32_t b_word = d_base + ib * 9u;
                        uint32_t dw = w_u32[b_word];
                        uint32_t q0 = w_u32[b_word + 1u]; uint32_t q1 = w_u32[b_word + 2u];
                        uint32_t q2 = w_u32[b_word + 3u]; uint32_t q3 = w_u32[b_word + 4u];
                        uint32_t q4 = w_u32[b_word + 5u]; uint32_t q5 = w_u32[b_word + 6u];
                        uint32_t q6 = w_u32[b_word + 7u]; uint32_t q7 = w_u32[b_word + 8u];
                        float s0 = decode_ue4m3_f(dw & 0xFFu);
                        float s1 = decode_ue4m3_f((dw >> 8) & 0xFFu);
                        float s2 = decode_ue4m3_f((dw >> 16) & 0xFFu);
                        float s3 = decode_ue4m3_f((dw >> 24) & 0xFFu);
                        uint32_t xb = mid_base + ib * 64u;
                        float v0 = dot_qs_word(q0, mid_f, xb + 0u, false)  + dot_qs_word(q1, mid_f, xb + 4u, false)
                                 + dot_qs_word(q0, mid_f, xb + 8u, true)   + dot_qs_word(q1, mid_f, xb + 12u, true);
                        float v1 = dot_qs_word(q2, mid_f, xb + 16u, false) + dot_qs_word(q3, mid_f, xb + 20u, false)
                                 + dot_qs_word(q2, mid_f, xb + 24u, true)  + dot_qs_word(q3, mid_f, xb + 28u, true);
                        float v2 = dot_qs_word(q4, mid_f, xb + 32u, false) + dot_qs_word(q5, mid_f, xb + 36u, false)
                                 + dot_qs_word(q4, mid_f, xb + 40u, true)  + dot_qs_word(q5, mid_f, xb + 44u, true);
                        float v3 = dot_qs_word(q6, mid_f, xb + 48u, false) + dot_qs_word(q7, mid_f, xb + 52u, false)
                                 + dot_qs_word(q6, mid_f, xb + 56u, true)  + dot_qs_word(q7, mid_f, xb + 60u, true);
                        acc += v0 * s0 + v1 * s1 + v2 * s2 + v3 * s3;
                    }
                    float sum = sg_reduce_sum_32(acc);
                    if (lane == 0u) {
                        float s_down = __uint_as_float(w_u32[meta.tail_off_u32 + 2u]);
                        out_y[pair_base * n_embd + row] = sum * s_down;
                    }
                } else {
                    float acc[8];
                    #pragma unroll
                    for (uint32_t t = 0u; t < 8u; ++t) acc[t] = 0.0f;
                    for (uint32_t ib = lane; ib < num_blocks_ff; ib += 32u) {
                        uint32_t b_word = d_base + ib * 9u;
                        uint32_t dw = w_u32[b_word];
                        uint32_t q0 = w_u32[b_word + 1u]; uint32_t q1 = w_u32[b_word + 2u];
                        uint32_t q2 = w_u32[b_word + 3u]; uint32_t q3 = w_u32[b_word + 4u];
                        uint32_t q4 = w_u32[b_word + 5u]; uint32_t q5 = w_u32[b_word + 6u];
                        uint32_t q6 = w_u32[b_word + 7u]; uint32_t q7 = w_u32[b_word + 8u];
                        float s0 = decode_ue4m3_f(dw & 0xFFu);
                        float s1 = decode_ue4m3_f((dw >> 8) & 0xFFu);
                        float s2 = decode_ue4m3_f((dw >> 16) & 0xFFu);
                        float s3 = decode_ue4m3_f((dw >> 24) & 0xFFu);
                        uint32_t ib_off = ib * 64u;
                        float blk[8];
                        eval_subblock_nt(q0, q1, s0, mid_f, mid_base, ib_off + 0u,  n_ff, nt, blk, true);
                        eval_subblock_nt(q2, q3, s1, mid_f, mid_base, ib_off + 16u, n_ff, nt, blk, false);
                        eval_subblock_nt(q4, q5, s2, mid_f, mid_base, ib_off + 32u, n_ff, nt, blk, false);
                        eval_subblock_nt(q6, q7, s3, mid_f, mid_base, ib_off + 48u, n_ff, nt, blk, false);
                        for (uint32_t t = 0u; t < nt; ++t) acc[t] += blk[t];
                    }
                    float s_down = 0.0f;
                    if (lane == 0u) {
                        s_down = __uint_as_float(w_u32[meta.tail_off_u32 + 2u]);
                    }
                    for (uint32_t t = 0u; t < nt; ++t) {
                        float sum = sg_reduce_sum_32(acc[t]);
                        if (lane == 0u) {
                            out_y[(pair_base + t) * n_embd + row] = sum * s_down;
                        }
                    }
                }
            }
        }
    }

    // Fused completion barrier:
    //   1) Every WG increments device-memory d_wg_done_cnt (fast L2 atomic, zero host traffic).
    //   2) Only the SINGLE last finishing WG flushes to system scope and publishes coherent done_seq.
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint32_t prev = __hip_atomic_fetch_add(d_wg_done_cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev + 1u == total_wgs) {
            __threadfence_system();
            __hip_atomic_store(d_wg_done_cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&ctrl->done_seq, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

// Persistent doorbell kernel (n_wg = 16 default, 4 WG/WGP on gfx1103, blockDim = 128 = 4 Wave32 subgroups/WG).
// WG0 polls coherent host ctrl->cmd_seq with exit_flag + idle_timeout_spins safety.
// All inter-WG barriers use fast device-memory DevSync atomics; only the SINGLE last WG
// flushes to system scope and publishes ctrl->done_seq.
__device__ __noinline__
void heavy_pass1_row(const uint32_t* __restrict__ w_u32,
                    uint32_t up_off_u32, uint32_t n_ff, uint32_t nb_embd,
                    uint32_t pair_base, uint32_t row, uint32_t nt,
                    uint32_t xq_slot_base, uint32_t xd_slot_base,
                    const uint32_t* __restrict__ x_q,
                    const float* __restrict__ x_d,
                    float s_gate, float s_up, uint32_t lane, float* __restrict__ mid_f) {
    const uint32_t row_stride_e = nb_embd * 9u;
    const uint32_t xq_tok_stride = nb_embd * 16u;
    const uint32_t xd_tok_stride = nb_embd * 2u;
    const uint32_t g_base = row * row_stride_e;
    const uint32_t u_base = up_off_u32 + row * row_stride_e;
    float acc_g[8], acc_u[8];
    #pragma unroll
    for (uint32_t t = 0u; t < 8u; ++t) { acc_g[t] = 0.0f; acc_u[t] = 0.0f; }
    for (uint32_t ib = lane; ib < nb_embd; ib += 32u) {
        uint32_t gb = g_base + ib * 9u, ub = u_base + ib * 9u;
        uint32_t gd = w_u32[gb];
        uint32_t gq0 = w_u32[gb+1], gq1 = w_u32[gb+2], gq2 = w_u32[gb+3], gq3 = w_u32[gb+4];
        uint32_t gq4 = w_u32[gb+5], gq5 = w_u32[gb+6], gq6 = w_u32[gb+7], gq7 = w_u32[gb+8];
        uint32_t ud = w_u32[ub];
        uint32_t uq0 = w_u32[ub+1], uq1 = w_u32[ub+2], uq2 = w_u32[ub+3], uq3 = w_u32[ub+4];
        uint32_t uq4 = w_u32[ub+5], uq5 = w_u32[ub+6], uq6 = w_u32[ub+7], uq7 = w_u32[ub+8];
        float gs0 = decode_ue4m3_x2(gd & 0xFFu), gs1 = decode_ue4m3_x2((gd>>8)&0xFFu);
        float gs2 = decode_ue4m3_x2((gd>>16)&0xFFu), gs3 = decode_ue4m3_x2((gd>>24)&0xFFu);
        float us0 = decode_ue4m3_x2(ud & 0xFFu), us1 = decode_ue4m3_x2((ud>>8)&0xFFu);
        float us2 = decode_ue4m3_x2((ud>>16)&0xFFu), us3 = decode_ue4m3_x2((ud>>24)&0xFFu);
        uint32_t ib_x = ib * 16u, ib_xd = ib * 2u;
        uint32_t gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3;
        unpack_pair_e2m1(gq0,gq1,gw0,gw1,gw2,gw3); unpack_pair_e2m1(uq0,uq1,uw0,uw1,uw2,uw3);
        for (uint32_t t = 0u; t < nt; ++t) {
            float xd0 = x_d[xd_slot_base + t*xd_tok_stride + ib_xd];
            uint32_t xb = xq_slot_base + t*xq_tok_stride + ib_x;
            acc_g[t] += (float)dot_packed_pair(gw0,gw1,gw2,gw3,x_q,xb)*(gs0*xd0);
            acc_u[t] += (float)dot_packed_pair(uw0,uw1,uw2,uw3,x_q,xb)*(us0*xd0);
        }
        unpack_pair_e2m1(gq2,gq3,gw0,gw1,gw2,gw3); unpack_pair_e2m1(uq2,uq3,uw0,uw1,uw2,uw3);
        for (uint32_t t = 0u; t < nt; ++t) {
            float xd0 = x_d[xd_slot_base + t*xd_tok_stride + ib_xd];
            uint32_t xb = xq_slot_base + t*xq_tok_stride + ib_x + 4u;
            acc_g[t] += (float)dot_packed_pair(gw0,gw1,gw2,gw3,x_q,xb)*(gs1*xd0);
            acc_u[t] += (float)dot_packed_pair(uw0,uw1,uw2,uw3,x_q,xb)*(us1*xd0);
        }
        unpack_pair_e2m1(gq4,gq5,gw0,gw1,gw2,gw3); unpack_pair_e2m1(uq4,uq5,uw0,uw1,uw2,uw3);
        for (uint32_t t = 0u; t < nt; ++t) {
            float xd1 = x_d[xd_slot_base + t*xd_tok_stride + ib_xd + 1u];
            uint32_t xb = xq_slot_base + t*xq_tok_stride + ib_x + 8u;
            acc_g[t] += (float)dot_packed_pair(gw0,gw1,gw2,gw3,x_q,xb)*(gs2*xd1);
            acc_u[t] += (float)dot_packed_pair(uw0,uw1,uw2,uw3,x_q,xb)*(us2*xd1);
        }
        unpack_pair_e2m1(gq6,gq7,gw0,gw1,gw2,gw3); unpack_pair_e2m1(uq6,uq7,uw0,uw1,uw2,uw3);
        for (uint32_t t = 0u; t < nt; ++t) {
            float xd1 = x_d[xd_slot_base + t*xd_tok_stride + ib_xd + 1u];
            uint32_t xb = xq_slot_base + t*xq_tok_stride + ib_x + 12u;
            acc_g[t] += (float)dot_packed_pair(gw0,gw1,gw2,gw3,x_q,xb)*(gs3*xd1);
            acc_u[t] += (float)dot_packed_pair(uw0,uw1,uw2,uw3,x_q,xb)*(us3*xd1);
        }
    }
    for (uint32_t t = 0u; t < nt; ++t) {
        float g = sg_reduce_sum_32(acc_g[t]), u = sg_reduce_sum_32(acc_u[t]);
        if (lane == 0u) {
            float gs = g * s_gate, us = u * s_up;
            mid_f[(pair_base + t) * n_ff + row] = (gs / (1.0f + expf(-gs))) * us;
        }
    }
}

__device__ __noinline__
void pass1_nt1_row(const uint32_t* __restrict__ w_u32, uint32_t up_off_u32, uint32_t n_ff, uint32_t nb_embd,
                   uint32_t pair_base, uint32_t row, uint32_t xq_slot_base, uint32_t xd_slot_base,
                   const uint32_t* __restrict__ x_q, const float* __restrict__ x_d,
                   float s_gate, float s_up, uint32_t lane, float* __restrict__ mid_f) {
    const uint32_t row_stride_e = nb_embd * 9u;
    const uint32_t g_base = row * row_stride_e;
    const uint32_t u_base = up_off_u32 + row * row_stride_e;
    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint32_t ib = lane; ib < nb_embd; ib += 32u) {
        uint32_t gb = g_base + ib * 9u, ub = u_base + ib * 9u;
        uint32_t gd = w_u32[gb];
        uint32_t gq0 = w_u32[gb+1], gq1 = w_u32[gb+2], gq2 = w_u32[gb+3], gq3 = w_u32[gb+4];
        uint32_t gq4 = w_u32[gb+5], gq5 = w_u32[gb+6], gq6 = w_u32[gb+7], gq7 = w_u32[gb+8];
        uint32_t ud = w_u32[ub];
        uint32_t uq0 = w_u32[ub+1], uq1 = w_u32[ub+2], uq2 = w_u32[ub+3], uq3 = w_u32[ub+4];
        uint32_t uq4 = w_u32[ub+5], uq5 = w_u32[ub+6], uq6 = w_u32[ub+7], uq7 = w_u32[ub+8];
        float gs0 = decode_ue4m3_x2(gd & 0xFFu), gs1 = decode_ue4m3_x2((gd>>8)&0xFFu);
        float gs2 = decode_ue4m3_x2((gd>>16)&0xFFu), gs3 = decode_ue4m3_x2((gd>>24)&0xFFu);
        float us0 = decode_ue4m3_x2(ud & 0xFFu), us1 = decode_ue4m3_x2((ud>>8)&0xFFu);
        float us2 = decode_ue4m3_x2((ud>>16)&0xFFu), us3 = decode_ue4m3_x2((ud>>24)&0xFFu);
        uint32_t xb = xq_slot_base + ib * 16u;
        float xd0 = x_d[xd_slot_base + ib * 2u], xd1 = x_d[xd_slot_base + ib * 2u + 1u];
        const uint4 xA = *reinterpret_cast<const uint4*>(x_q + xb + 0u);
        const uint4 xB = *reinterpret_cast<const uint4*>(x_q + xb + 4u);
        const uint4 xC = *reinterpret_cast<const uint4*>(x_q + xb + 8u);
        const uint4 xD = *reinterpret_cast<const uint4*>(x_q + xb + 12u);
        int g0 = dot_nibble_word(gq0,xA.x,false)+dot_nibble_word(gq1,xA.y,false)+dot_nibble_word(gq0,xA.z,true)+dot_nibble_word(gq1,xA.w,true);
        int g1 = dot_nibble_word(gq2,xB.x,false)+dot_nibble_word(gq3,xB.y,false)+dot_nibble_word(gq2,xB.z,true)+dot_nibble_word(gq3,xB.w,true);
        int g2 = dot_nibble_word(gq4,xC.x,false)+dot_nibble_word(gq5,xC.y,false)+dot_nibble_word(gq4,xC.z,true)+dot_nibble_word(gq5,xC.w,true);
        int g3 = dot_nibble_word(gq6,xD.x,false)+dot_nibble_word(gq7,xD.y,false)+dot_nibble_word(gq6,xD.z,true)+dot_nibble_word(gq7,xD.w,true);
        int u0 = dot_nibble_word(uq0,xA.x,false)+dot_nibble_word(uq1,xA.y,false)+dot_nibble_word(uq0,xA.z,true)+dot_nibble_word(uq1,xA.w,true);
        int u1 = dot_nibble_word(uq2,xB.x,false)+dot_nibble_word(uq3,xB.y,false)+dot_nibble_word(uq2,xB.z,true)+dot_nibble_word(uq3,xB.w,true);
        int u2 = dot_nibble_word(uq4,xC.x,false)+dot_nibble_word(uq5,xC.y,false)+dot_nibble_word(uq4,xC.z,true)+dot_nibble_word(uq5,xC.w,true);
        int u3 = dot_nibble_word(uq6,xD.x,false)+dot_nibble_word(uq7,xD.y,false)+dot_nibble_word(uq6,xD.z,true)+dot_nibble_word(uq7,xD.w,true);
        acc_g += (float)g0*(gs0*xd0)+(float)g1*(gs1*xd0)+(float)g2*(gs2*xd1)+(float)g3*(gs3*xd1);
        acc_u += (float)u0*(us0*xd0)+(float)u1*(us1*xd0)+(float)u2*(us2*xd1)+(float)u3*(us3*xd1);
    }
    float g = sg_reduce_sum_32(acc_g), u = sg_reduce_sum_32(acc_u);
    if (lane == 0u) {
        float gs = g * s_gate, us = u * s_up;
        mid_f[pair_base * n_ff + row] = (gs / (1.0f + expf(-gs))) * us;
    }
}
__device__ __noinline__
void heavy_pass2_cell(uint32_t q0,uint32_t q1,uint32_t q2,uint32_t q3,uint32_t q4,uint32_t q5,uint32_t q6,uint32_t q7,
                      float s0,float s1,float s2,float s3,
                      const float* __restrict__ mid_f, uint32_t mid_base, uint32_t n_ff, uint32_t nt,
                      uint32_t pair_base, uint32_t row, uint32_t n_embd, bool is_active, uint32_t ib, uint32_t nb_ff,
                      uint32_t lane, float s_down, float* __restrict__ out_y) {
    float acc[8];
    #pragma unroll
    for (uint32_t t = 0u; t < 8u; ++t) acc[t] = 0.0f;
    if (is_active) {
        uint32_t ib_off = ib * 64u;
        eval_subblock_nt(q0,q1,s0,mid_f,mid_base,ib_off+0u, n_ff,nt,acc,true);
        eval_subblock_nt(q2,q3,s1,mid_f,mid_base,ib_off+16u,n_ff,nt,acc,false);
        eval_subblock_nt(q4,q5,s2,mid_f,mid_base,ib_off+32u,n_ff,nt,acc,false);
        eval_subblock_nt(q6,q7,s3,mid_f,mid_base,ib_off+48u,n_ff,nt,acc,false);
    }
    for (uint32_t t = 0u; t < nt; ++t) {
        float v = acc[t], o;
        o=__shfl(v,min(lane+8u,31u),32); if(is_active&&ib+8u<nb_ff) v+=o;
        o=__shfl(v,min(lane+4u,31u),32); if(is_active&&ib+4u<nb_ff) v+=o;
        o=__shfl(v,min(lane+2u,31u),32); if(is_active&&ib+2u<nb_ff) v+=o;
        o=__shfl(v,min(lane+1u,31u),32); if(is_active&&ib+1u<nb_ff) v+=o;
        if (is_active && ib == 0u) out_y[(pair_base + t) * n_embd + row] = v * s_down;
    }
}

__device__ __noinline__
void pass2_nt1_cell(uint32_t q0,uint32_t q1,uint32_t q2,uint32_t q3,uint32_t q4,uint32_t q5,uint32_t q6,uint32_t q7,
                    float s0,float s1,float s2,float s3,
                    const float* __restrict__ mid_f, uint32_t mid_base, uint32_t n_embd,
                    uint32_t pair_base, uint32_t row, bool is_active, uint32_t ib, uint32_t nb_ff,
                    uint32_t lane, float s_down, float* __restrict__ out_y) {
    float v = 0.0f;
    if (is_active) {
        const float4* mf4 = reinterpret_cast<const float4*>(mid_f + mid_base + ib * 64u);
        float v0 = dot_qs_f4(q0,mf4[0],false)+dot_qs_f4(q1,mf4[1],false)+dot_qs_f4(q0,mf4[2],true)+dot_qs_f4(q1,mf4[3],true);
        float v1 = dot_qs_f4(q2,mf4[4],false)+dot_qs_f4(q3,mf4[5],false)+dot_qs_f4(q2,mf4[6],true)+dot_qs_f4(q3,mf4[7],true);
        float v2 = dot_qs_f4(q4,mf4[8],false)+dot_qs_f4(q5,mf4[9],false)+dot_qs_f4(q4,mf4[10],true)+dot_qs_f4(q5,mf4[11],true);
        float v3 = dot_qs_f4(q6,mf4[12],false)+dot_qs_f4(q7,mf4[13],false)+dot_qs_f4(q6,mf4[14],true)+dot_qs_f4(q7,mf4[15],true);
        v = v0*s0 + v1*s1 + v2*s2 + v3*s3;
    }
    float o;
    o=__shfl(v,min(lane+8u,31u),32); if(is_active&&ib+8u<nb_ff) v+=o;
    o=__shfl(v,min(lane+4u,31u),32); if(is_active&&ib+4u<nb_ff) v+=o;
    o=__shfl(v,min(lane+2u,31u),32); if(is_active&&ib+2u<nb_ff) v+=o;
    o=__shfl(v,min(lane+1u,31u),32); if(is_active&&ib+1u<nb_ff) v+=o;
    if (is_active && ib == 0u) out_y[pair_base * n_embd + row] = v * s_down;
}
__global__ __launch_bounds__(128, 4)
void persistent_doorbell_kernel(DoneCtrl* ctrl,
                                DevSync* ds,
                                const ExpertMeta* __restrict__ metas,
                                const uint32_t* __restrict__ x_q,
                                const float* __restrict__ x_d,
                                float* __restrict__ mid_f,
                                float* __restrict__ out_y,
                                uint32_t n_wg) {
    const uint32_t wg = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t sg_id = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t total_sg = n_wg * 4u;
    const uint32_t global_sg = wg * 4u + sg_id;

    __shared__ uint32_t s_go;
    __shared__ uint32_t s_seq;
    __shared__ uint32_t s_n_embd, s_n_ff, s_nb_embd, s_nb_ff, s_num_active;

    uint32_t last_seq = 0u;
    if (tid == 0u) {
        last_seq = __hip_atomic_load(&ctrl->done_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    const uint64_t max_idle = ctrl->idle_timeout_spins;

    while (true) {
        if (wg == 0u && tid == 0u) {
            uint64_t spins = 0u;
            uint32_t go = 0u;
            uint32_t seq = last_seq;
            while (true) {
                uint32_t cseq = __hip_atomic_load(&ctrl->cmd_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                if (cseq != last_seq) {
                    seq = cseq;
                    ds->n_embd = __hip_atomic_load(&ctrl->n_embd, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    ds->n_ff = __hip_atomic_load(&ctrl->n_ff, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    ds->nb_embd = __hip_atomic_load(&ctrl->nb_embd, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    ds->nb_ff = __hip_atomic_load(&ctrl->nb_ff, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    ds->num_active = __hip_atomic_load(&ctrl->num_active, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    __hip_atomic_store(&ds->p1_cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    __hip_atomic_store(&ds->p2_cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    __hip_atomic_store(&ds->work_exit, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    __hip_atomic_store(&ds->work_seq, cseq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                    go = 1u;
                    break;
                }
                if (__hip_atomic_load(&ctrl->exit_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u ||
                    ++spins >= max_idle) {
                    __hip_atomic_store(&ds->work_exit, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                    __hip_atomic_store(&ctrl->kernel_alive, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                    go = 0u;
                    break;
                }
            }
            s_go = go;
            s_seq = seq;
            if (go) {
                s_n_embd = ds->n_embd; s_n_ff = ds->n_ff;
                s_nb_embd = ds->nb_embd; s_nb_ff = ds->nb_ff;
                s_num_active = ds->num_active;
            }
        } else if (tid == 0u) {
            uint32_t go = 0u;
            uint32_t seq = last_seq;
            while (true) {
                uint32_t ws = __hip_atomic_load(&ds->work_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                if (ws != last_seq) {
                    seq = ws;
                    s_n_embd = ds->n_embd; s_n_ff = ds->n_ff;
                    s_nb_embd = ds->nb_embd; s_nb_ff = ds->nb_ff;
                    s_num_active = ds->num_active;
                    go = 1u;
                    break;
                }
                if (__hip_atomic_load(&ds->work_exit, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != 0u) {
                    go = 0u;
                    break;
                }
            }
            s_go = go;
            s_seq = seq;
        }
        __syncthreads();
        if (s_go == 0u) return;

        const uint32_t n_embd = s_n_embd;
        const uint32_t n_ff = s_n_ff;
        const uint32_t nb_embd = s_nb_embd;
        const uint32_t nb_ff = s_nb_ff;
        const uint32_t num_active = s_num_active;
        const uint32_t cur_seq = s_seq;

        // ---- Pass 1: gate/up + SwiGLU ----
        for (uint32_t slot = 0u; slot < num_active; ++slot) {
            const ExpertMeta meta = metas[slot];
            const uint32_t* __restrict__ w_u32 = meta.w_u32;
            const uint32_t nt = (meta.nt == 0u) ? 1u : (meta.nt > 8u ? 8u : meta.nt);
            const uint32_t pair_base = meta.pair_base;
            const uint32_t xq_slot_base = pair_base * (nb_embd * 16u);
            const uint32_t xd_slot_base = pair_base * (nb_embd * 2u);
            const float s_gate = __uint_as_float(w_u32[meta.tail_off_u32]);
            const float s_up   = __uint_as_float(w_u32[meta.tail_off_u32 + 1u]);
            for (uint32_t row = global_sg; row < n_ff; row += total_sg) {
                if (nt == 1u) {
                    pass1_nt1_row(w_u32, meta.up_off_u32, n_ff, nb_embd, pair_base, row,
                                  xq_slot_base, xd_slot_base, x_q, x_d, s_gate, s_up, lane, mid_f);
                } else {
                    heavy_pass1_row(w_u32, meta.up_off_u32, n_ff, nb_embd, pair_base, row, nt,
                                    xq_slot_base, xd_slot_base, x_q, x_d, s_gate, s_up, lane, mid_f);
                }
            }
        }

        // ---- Inter-pass barrier in fast device memory ----
        __syncthreads();
        if (tid == 0u) {
            uint32_t prev = __hip_atomic_fetch_add(&ds->p1_cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            if (prev + 1u == n_wg) {
                __hip_atomic_store(&ds->p1_seq, cur_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            } else {
                while (__hip_atomic_load(&ds->p1_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != cur_seq) {}
            }
        }
        __syncthreads();

        // ---- Pass 2: down (Wave32 3-row/sg packing when nb_ff <= 10) ----
        for (uint32_t slot = 0u; slot < num_active; ++slot) {
            const ExpertMeta meta = metas[slot];
            const uint32_t* __restrict__ w_u32 = meta.w_u32;
            const uint32_t nt = (meta.nt == 0u) ? 1u : (meta.nt > 8u ? 8u : meta.nt);
            const uint32_t pair_base = meta.pair_base;
            const uint32_t mid_base = pair_base * n_ff;
            const float s_down = __uint_as_float(w_u32[meta.tail_off_u32 + 2u]);
            const uint32_t row_stride_f = nb_ff * 9u;
            if (nb_ff <= 10u && nb_ff > 0u) {
                const uint32_t local_row = lane / nb_ff;
                const uint32_t ib = lane - local_row * nb_ff;
                for (uint32_t row0 = global_sg * 3u; row0 < n_embd; row0 += total_sg * 3u) {
                    const uint32_t row = row0 + local_row;
                    const bool is_active = (local_row < 3u) && (row < n_embd);
                    uint32_t dw = 0u, q0=0u,q1=0u,q2=0u,q3=0u,q4=0u,q5=0u,q6=0u,q7=0u;
                    float s0=0.0f,s1=0.0f,s2=0.0f,s3=0.0f;
                    if (is_active) {
                        uint32_t bw = meta.down_off_u32 + row * row_stride_f + ib * 9u;
                        dw = w_u32[bw];
                        q0=w_u32[bw+1]; q1=w_u32[bw+2]; q2=w_u32[bw+3]; q3=w_u32[bw+4];
                        q4=w_u32[bw+5]; q5=w_u32[bw+6]; q6=w_u32[bw+7]; q7=w_u32[bw+8];
                        s0 = decode_ue4m3_f(dw&0xFFu); s1 = decode_ue4m3_f((dw>>8)&0xFFu);
                        s2 = decode_ue4m3_f((dw>>16)&0xFFu); s3 = decode_ue4m3_f((dw>>24)&0xFFu);
                    }
                    if (nt == 1u) {
                        pass2_nt1_cell(q0,q1,q2,q3,q4,q5,q6,q7,s0,s1,s2,s3,
                                       mid_f,mid_base,n_embd,pair_base,row,is_active,ib,nb_ff,lane,s_down,out_y);
                    } else {
                        heavy_pass2_cell(q0,q1,q2,q3,q4,q5,q6,q7,s0,s1,s2,s3,
                                         mid_f,mid_base,n_ff,nt,pair_base,row,n_embd,is_active,ib,nb_ff,lane,s_down,out_y);
                    }
                }
            }
        }

        // ---- Completion signal: only the SINGLE last WG flushes to system scope ----
        __syncthreads();
        if (tid == 0u) {
            uint32_t prev = __hip_atomic_fetch_add(&ds->p2_cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            if (prev + 1u == n_wg) {
                __threadfence_system();
                __hip_atomic_store(&ctrl->done_seq, cur_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
        last_seq = cur_seq;
    }
}

static bool hip_fail(hipError_t e, const char* what, std::string& err) {
    err = std::string(what) + ": " + hipGetErrorString(e);
    return false;
}

} // namespace

// ---------------------------------------------------------------------------
// HipBridge::Impl
// ---------------------------------------------------------------------------
struct HipBridge::Impl {
    int device = 0;
    hipStream_t stream = nullptr;

    // Zero-copy coherent mapped complement arena
    void* arena_host = nullptr;
    void* arena_dev = nullptr;
    size_t arena_bytes = 0;
    std::mutex arena_mu;

    // Coherent mapped ring IO buffers (sized dynamically on first batch / resized if larger)
    uint32_t max_pairs_cap = 0;
    uint32_t max_embd_cap = 0;
    uint32_t max_ff_cap = 0;

    ExpertMeta* metas_host = nullptr;
    ExpertMeta* metas_dev = nullptr;

    int8_t* xq_host = nullptr;
    uint32_t* xq_dev = nullptr;

    float* xd_host = nullptr;
    float* xd_dev = nullptr;

    float* mid_host = nullptr;
    float* mid_dev = nullptr;

    float* out_host = nullptr;
    float* out_dev = nullptr;

    DoneCtrl* done_host = nullptr;
    DoneCtrl* done_dev = nullptr;
    DevSync* ds_dev = nullptr;
    uint32_t* d_wg_done_cnt = nullptr;
    uint32_t seq = 0;
    bool last_used_doorbell = false;
    uint32_t db_wgs = 16u;
    uint32_t db_max_safe_wgs = 16u;
    static constexpr uint64_t kDoorbellIdleSpins = 1500000ULL; // ~8 ms idle timeout safety

    // GPU timestamp events (recorded when ts=1)
    hipEvent_t ev_start = nullptr;
    hipEvent_t ev_mid = nullptr;
    hipEvent_t ev_end = nullptr;
    bool ts_pending = false;
    uint64_t ts_pending_bytes = 0;
    std::chrono::steady_clock::time_point t_submit_cpu{};
    std::chrono::steady_clock::time_point t_submit_done{};

    bool ensure_io_capacity(uint32_t total_pairs, uint32_t n_embd, uint32_t n_ff, std::string& err) {
        if (total_pairs <= max_pairs_cap && n_embd <= max_embd_cap && n_ff <= max_ff_cap) return true;
        uint32_t new_pairs = std::max(total_pairs, std::max(max_pairs_cap, (uint32_t)(kRingSlots * kMaxBatchNt)));
        uint32_t new_embd = std::max(n_embd, max_embd_cap);
        uint32_t new_ff = std::max(n_ff, max_ff_cap);

        free_io();

        const unsigned int flags = hipHostMallocCoherent | hipHostMallocMapped;
        auto alloc_cm = [&](void** hptr, void** dptr, size_t sz, const char* name) -> bool {
            hipError_t e = hipHostMalloc(hptr, sz, flags);
            if (e != hipSuccess) return hip_fail(e, name, err);
            e = hipHostGetDevicePointer(dptr, *hptr, 0);
            if (e != hipSuccess) return hip_fail(e, name, err);
            return true;
        };

        void* dtmp = nullptr;
        if (!alloc_cm(reinterpret_cast<void**>(&metas_host), &dtmp,
                      kRingSlots * sizeof(ExpertMeta), "hipHostMalloc metas")) return false;
        metas_dev = static_cast<ExpertMeta*>(dtmp);

        if (!alloc_cm(reinterpret_cast<void**>(&xq_host), &dtmp,
                      static_cast<size_t>(new_pairs) * new_embd, "hipHostMalloc xq")) return false;
        xq_dev = static_cast<uint32_t*>(dtmp);

        if (!alloc_cm(reinterpret_cast<void**>(&xd_host), &dtmp,
                      static_cast<size_t>(new_pairs) * (new_embd / 32u) * sizeof(float), "hipHostMalloc xd")) return false;
        xd_dev = static_cast<float*>(dtmp);

        hipError_t me = hipMalloc(reinterpret_cast<void**>(&mid_dev),
                                  static_cast<size_t>(new_pairs) * new_ff * sizeof(float));
        if (me != hipSuccess) return hip_fail(me, "hipMalloc mid", err);
        mid_host = nullptr;

        if (!alloc_cm(reinterpret_cast<void**>(&out_host), &dtmp,
                      static_cast<size_t>(new_pairs) * new_embd * sizeof(float), "hipHostMalloc out")) return false;
        out_dev = static_cast<float*>(dtmp);

        if (!alloc_cm(reinterpret_cast<void**>(&done_host), &dtmp,
                      sizeof(DoneCtrl), "hipHostMalloc done")) return false;
        done_dev = static_cast<DoneCtrl*>(dtmp);
        std::memset(done_host, 0, sizeof(DoneCtrl));
        done_host->idle_timeout_spins = kDoorbellIdleSpins;
        hipError_t de = hipMalloc(reinterpret_cast<void**>(&d_wg_done_cnt), sizeof(uint32_t));
        if (de != hipSuccess) return hip_fail(de, "hipMalloc d_wg_done_cnt", err);
        de = hipMemset(d_wg_done_cnt, 0, sizeof(uint32_t));
        if (de != hipSuccess) return hip_fail(de, "hipMemset d_wg_done_cnt", err);
        de = hipMalloc(reinterpret_cast<void**>(&ds_dev), sizeof(DevSync));
        if (de != hipSuccess) return hip_fail(de, "hipMalloc ds_dev", err);
        de = hipMemset(ds_dev, 0, sizeof(DevSync));
        if (de != hipSuccess) return hip_fail(de, "hipMemset ds_dev", err);
        seq = 0u;

        max_pairs_cap = new_pairs;
        max_embd_cap = new_embd;
        max_ff_cap = new_ff;
        return true;
    }

    void free_io() {
        auto f = [](auto*& p) {
            if (p) { (void)hipHostFree(p); p = nullptr; }
        };
        f(metas_host); metas_dev = nullptr;
        f(xq_host); xq_dev = nullptr;
        f(xd_host); xd_dev = nullptr;
        if (mid_dev) { (void)hipFree(mid_dev); mid_dev = nullptr; }
        mid_host = nullptr;
        f(out_host); out_dev = nullptr;
        if (done_host) {
            auto* alive = reinterpret_cast<std::atomic<uint32_t>*>(&done_host->kernel_alive);
            if (alive->load(std::memory_order_acquire) != 0u) {
                std::atomic_store_explicit(reinterpret_cast<std::atomic<uint32_t>*>(&done_host->exit_flag), 1u, std::memory_order_release);
                if (stream) (void)hipStreamSynchronize(stream);
            }
        }
        f(done_host); done_dev = nullptr;
        if (ds_dev) { (void)hipFree(ds_dev); ds_dev = nullptr; }
        if (d_wg_done_cnt) { (void)hipFree(d_wg_done_cnt); d_wg_done_cnt = nullptr; }
        max_pairs_cap = max_embd_cap = max_ff_cap = 0;
    }

    const uint32_t* map_blob_to_dev(const void* host_blob, size_t expert_bytes) const {
        if (!arena_host || !arena_dev || !host_blob) return nullptr;
        const uintptr_t base = reinterpret_cast<uintptr_t>(arena_host);
        const uintptr_t ptr = reinterpret_cast<uintptr_t>(host_blob);
        if (ptr < base) return nullptr;
        const size_t off = ptr - base;
        if (off + expert_bytes > arena_bytes) return nullptr;
        return reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(arena_dev) + off);
    }
};

// ---------------------------------------------------------------------------
// HipBridge public methods
// ---------------------------------------------------------------------------
HipBridge::HipBridge() : impl_(new Impl()) {}

HipBridge::~HipBridge() {
    shutdown();
    delete impl_;
    impl_ = nullptr;
}

bool HipBridge::init(std::string& err) {
    if (ready_) return true;
    int ndev = 0;
    hipError_t e = hipGetDeviceCount(&ndev);
    if (e != hipSuccess) return hip_fail(e, "hipGetDeviceCount", err);
    if (ndev <= 0) {
        err = "No HIP devices found";
        return false;
    }
    impl_->device = 0;
    e = hipSetDevice(impl_->device);
    if (e != hipSuccess) return hip_fail(e, "hipSetDevice", err);

    e = hipStreamCreate(&impl_->stream);
    if (e != hipSuccess) return hip_fail(e, "hipStreamCreate", err);

    e = hipEventCreate(&impl_->ev_start);
    if (e != hipSuccess) return hip_fail(e, "hipEventCreate start", err);
    e = hipEventCreate(&impl_->ev_mid);
    if (e != hipSuccess) return hip_fail(e, "hipEventCreate mid", err);
    e = hipEventCreate(&impl_->ev_end);
    if (e != hipSuccess) return hip_fail(e, "hipEventCreate end", err);

    // Compute safe maximum co-resident WGs for persistent_doorbell_kernel (leave headroom for desktop/KFD).
    int max_blk_per_cu = 0;
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, impl_->device) == hipSuccess &&
        hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blk_per_cu, persistent_doorbell_kernel, 128, 0) == hipSuccess &&
        max_blk_per_cu > 0) {
        int total_max = max_blk_per_cu * prop.multiProcessorCount;
        // Leave headroom of at least 4 WGs so persistent spin barrier can never deadlock.
        int safe_max = std::max(8, total_max - 4);
        impl_->db_max_safe_wgs = static_cast<uint32_t>(std::min(safe_max, 24));
        impl_->db_wgs = std::min(16u, impl_->db_max_safe_wgs);
    }

    // Pre-allocate done_ctrl + modest IO defaults when ready
    std::string cap_err;
    if (!impl_->ensure_io_capacity(kRingSlots * kMaxBatchNt, 2048u, 1024u, cap_err)) {
        err = cap_err;
        return false;
    }

    ready_ = true;
    return true;
}

void HipBridge::shutdown() {
    if (!impl_) return;
    if (impl_->stream) {
        (void)hipStreamSynchronize(impl_->stream);
    }
    impl_->free_io();
    if (impl_->ev_start) { (void)hipEventDestroy(impl_->ev_start); impl_->ev_start = nullptr; }
    if (impl_->ev_mid) { (void)hipEventDestroy(impl_->ev_mid); impl_->ev_mid = nullptr; }
    if (impl_->ev_end) { (void)hipEventDestroy(impl_->ev_end); impl_->ev_end = nullptr; }
    if (impl_->stream) { (void)hipStreamDestroy(impl_->stream); impl_->stream = nullptr; }
    ready_ = false;
}

void* HipBridge::alloc_gtt_arena(size_t bytes, std::string& err) {
    if (!ready_) {
        if (!init(err)) return nullptr;
    }
    if (bytes == 0) {
        err = "alloc_gtt_arena: bytes == 0";
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(impl_->arena_mu);
    if (impl_->arena_host != nullptr) {
        err = "alloc_gtt_arena: arena already allocated";
        return nullptr;
    }
    // Round up to 2 MiB alignment for clean huge/GTT page mapping
    constexpr size_t kAlign = 2ull << 20;
    size_t alloc_bytes = (bytes + kAlign - 1u) & ~(kAlign - 1u);
    void* hptr = nullptr;
    void* dptr = nullptr;
    hipError_t e = hipHostMalloc(&hptr, alloc_bytes, hipHostMallocNonCoherent | hipHostMallocMapped);
    if (e != hipSuccess) {
        (void)hip_fail(e, "hipHostMalloc arena", err);
        return nullptr;
    }
    e = hipHostGetDevicePointer(&dptr, hptr, 0);
    if (e != hipSuccess) {
        (void)hipHostFree(hptr);
        (void)hip_fail(e, "hipHostGetDevicePointer arena", err);
        return nullptr;
    }
    impl_->arena_host = hptr;
    impl_->arena_dev = dptr;
    impl_->arena_bytes = alloc_bytes;
    return hptr;
}

void HipBridge::free_gtt_arena(void* ptr) {
    if (!impl_ || !ptr) return;
    std::lock_guard<std::mutex> lk(impl_->arena_mu);
    if (ptr != impl_->arena_host) return;
    if (impl_->stream) (void)hipStreamSynchronize(impl_->stream);
    (void)hipHostFree(impl_->arena_host);
    impl_->arena_host = nullptr;
    impl_->arena_dev = nullptr;
    impl_->arena_bytes = 0;
}

bool HipBridge::is_in_arena(const void* ptr, size_t bytes) const {
    if (!impl_) return false;
    return impl_->map_blob_to_dev(ptr, bytes) != nullptr;
}

bool HipBridge::submit_expert_2pass_batch(int n, const BatchJob* jobs, std::string& err) {
    if (!ready_ || !jobs || n <= 0 || n > kRingSlots) {
        err = "HipBridge::submit_expert_2pass_batch: invalid state/args";
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t n_embd = jobs[0].n_embd;
    const uint32_t n_ff = jobs[0].n_ff;
    if ((n_embd % 64u) != 0u || (n_ff % 64u) != 0u) {
        err = "HipBridge: n_embd/n_ff must be multiples of 64";
        return false;
    }
    const uint32_t nb_embd = n_embd / 64u;
    const uint32_t nb_ff = n_ff / 64u;
    const uint32_t num_q8_blocks = n_embd / 32u;

    uint32_t total_pairs = 0;
    uint64_t total_bytes = 0;
    for (int k = 0; k < n; ++k) {
        if (jobs[k].n_embd != n_embd || jobs[k].n_ff != n_ff || jobs[k].nt < 1 || jobs[k].nt > kMaxBatchNt) {
            err = "HipBridge: heterogeneous or invalid job shape in batch";
            return false;
        }
        const uint32_t* wdev = impl_->map_blob_to_dev(jobs[k].expert_blob, jobs[k].expert_bytes);
        if (!wdev) {
            err = "HipBridge: expert_blob outside HIP coherent arena";
            return false;
        }
        total_pairs += static_cast<uint32_t>(jobs[k].nt);
        total_bytes += static_cast<uint64_t>(jobs[k].expert_bytes);
    }

    if (!impl_->ensure_io_capacity(total_pairs, n_embd, n_ff, err)) return false;

    uint32_t pair_cursor = 0;
    for (int k = 0; k < n; ++k) {
        const BatchJob& jb = jobs[k];
        ExpertMeta& m = impl_->metas_host[k];
        m.w_u32 = impl_->map_blob_to_dev(jb.expert_blob, jb.expert_bytes);
        m.up_off_u32 = jb.up_off_bytes >> 2;
        m.down_off_u32 = jb.down_off_bytes >> 2;
        m.tail_off_u32 = jb.tail_off_bytes >> 2;
        m.nt = static_cast<uint32_t>(jb.nt);
        m.pair_base = pair_cursor;
        m.pad0 = 0u;
        m.pad1 = 0u;

        for (int t = 0; t < jb.nt; ++t) {
            const size_t pair_idx = static_cast<size_t>(pair_cursor + t);
            unpack_q8_0_to_soa(jb.q8_0_act[t], num_q8_blocks,
                               impl_->xq_host + pair_idx * n_embd,
                               impl_->xd_host + pair_idx * num_q8_blocks);
        }
        pair_cursor += static_cast<uint32_t>(jb.nt);
    }

    const auto t_prep = std::chrono::steady_clock::now();
    const bool use_db = g_hip_doorbell_enabled.load(std::memory_order_relaxed) && (nb_ff <= 10u && nb_ff > 0u);
    const bool do_ts = g_hip_ts_enabled.load(std::memory_order_relaxed) && !use_db;
    const uint32_t next_seq = ++impl_->seq;

    // Ensure host writes to metas/xq/xd are ordered before launching/ringing GPU
    std::atomic_thread_fence(std::memory_order_release);

    const auto t_launch0 = std::chrono::steady_clock::now();
    if (use_db) {
        auto* alive = reinterpret_cast<std::atomic<uint32_t>*>(&impl_->done_host->kernel_alive);
        if (alive->load(std::memory_order_acquire) == 0u) {
            std::atomic_store_explicit(reinterpret_cast<std::atomic<uint32_t>*>(&impl_->done_host->exit_flag), 0u, std::memory_order_relaxed);
            std::atomic_store_explicit(reinterpret_cast<std::atomic<uint32_t>*>(&impl_->done_host->done_seq), next_seq - 1u, std::memory_order_relaxed);
            std::atomic_store_explicit(reinterpret_cast<std::atomic<uint32_t>*>(&impl_->done_host->cmd_seq), next_seq - 1u, std::memory_order_relaxed);
            impl_->done_host->idle_timeout_spins = Impl::kDoorbellIdleSpins;
            (void)hipMemsetAsync(impl_->ds_dev, 0, sizeof(DevSync), impl_->stream);
            alive->store(1u, std::memory_order_release);
            hipLaunchKernelGGL(persistent_doorbell_kernel, dim3(impl_->db_wgs), dim3(128u), 0, impl_->stream,
                               impl_->done_dev, impl_->ds_dev, impl_->metas_dev,
                               impl_->xq_dev, impl_->xd_dev, impl_->mid_dev, impl_->out_dev, impl_->db_wgs);
            g_stats.db_relaunches.fetch_add(1, std::memory_order_relaxed);
        }
        std::atomic_store_explicit(reinterpret_cast<std::atomic<uint32_t>*>(&impl_->done_host->n_embd), n_embd, std::memory_order_relaxed);
        std::atomic_store_explicit(reinterpret_cast<std::atomic<uint32_t>*>(&impl_->done_host->n_ff), n_ff, std::memory_order_relaxed);
        std::atomic_store_explicit(reinterpret_cast<std::atomic<uint32_t>*>(&impl_->done_host->nb_embd), nb_embd, std::memory_order_relaxed);
        std::atomic_store_explicit(reinterpret_cast<std::atomic<uint32_t>*>(&impl_->done_host->nb_ff), nb_ff, std::memory_order_relaxed);
        std::atomic_store_explicit(reinterpret_cast<std::atomic<uint32_t>*>(&impl_->done_host->num_active), static_cast<uint32_t>(n), std::memory_order_relaxed);
        std::atomic_store_explicit(reinterpret_cast<std::atomic<uint32_t>*>(&impl_->done_host->cmd_seq), next_seq, std::memory_order_release);
    } else {
        if (do_ts) {
            (void)hipEventRecord(impl_->ev_start, impl_->stream);
        }

        const dim3 grid1((n_ff + 3u) / 4u, static_cast<unsigned int>(n), 1u);
        const dim3 block(128u, 1u, 1u);
        hipLaunchKernelGGL(nvfp4_gate_up_swiglu_kernel, grid1, block, 0, impl_->stream,
                           impl_->metas_dev, impl_->xq_dev, impl_->xd_dev, impl_->mid_dev,
                           n_ff, nb_embd, static_cast<uint32_t>(n));

        if (do_ts) {
            (void)hipEventRecord(impl_->ev_mid, impl_->stream);
        }

        const uint32_t dn_rows_per_wg = (nb_ff <= 10u) ? 12u : 4u;
        const uint32_t grid2_x = (n_embd + dn_rows_per_wg - 1u) / dn_rows_per_wg;
        const dim3 grid2(grid2_x, static_cast<unsigned int>(n), 1u);
        const uint32_t total_wgs = grid2_x * static_cast<uint32_t>(n);
        hipLaunchKernelGGL(nvfp4_down_kernel, grid2, block, 0, impl_->stream,
                           impl_->metas_dev, impl_->mid_dev, impl_->out_dev, impl_->done_dev, impl_->d_wg_done_cnt,
                           n_embd, nb_ff, n_ff, static_cast<uint32_t>(n), total_wgs, next_seq);

        if (do_ts) {
            (void)hipEventRecord(impl_->ev_end, impl_->stream);
        }
    }

    const auto t_launch1 = std::chrono::steady_clock::now();
    impl_->last_used_doorbell = use_db;

    hipError_t le = hipGetLastError();
    if (le != hipSuccess) {
        return hip_fail(le, "hipLaunchKernelGGL", err);
    }

    impl_->ts_pending = do_ts;
    impl_->ts_pending_bytes = total_bytes;
    impl_->t_submit_cpu = t_launch0;
    impl_->t_submit_done = t_launch1;

    g_stats.submits.fetch_add(1, std::memory_order_relaxed);
    g_stats.batch_cnt.fetch_add(1, std::memory_order_relaxed);
    g_stats.batch_k_sum.fetch_add(static_cast<unsigned long long>(n), std::memory_order_relaxed);
    g_stats.prep_ns.fetch_add(
        static_cast<unsigned long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(t_prep - t0).count()),
        std::memory_order_relaxed);
    g_stats.launch_ns.fetch_add(
        static_cast<unsigned long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(t_launch1 - t_launch0).count()),
        std::memory_order_relaxed);
    g_stats.submit_ns.fetch_add(
        static_cast<unsigned long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(t_launch1 - t0).count()),
        std::memory_order_relaxed);

    return true;
}

bool HipBridge::wait_expert_2pass_batch(int n, const BatchJob* jobs, uint32_t n_embd, std::string& err) {
    if (!ready_ || !jobs || n <= 0 || n > kRingSlots) {
        err = "HipBridge::wait_expert_2pass_batch: invalid state/args";
        return false;
    }

    const uint32_t target_seq = impl_->seq;
    const auto t_w0 = std::chrono::steady_clock::now();
    unsigned long long spins = 0;

    auto* done_atom = reinterpret_cast<std::atomic<uint32_t>*>(&impl_->done_host->done_seq);
    const int spin_mode = g_hip_fence_spin.load(std::memory_order_relaxed);

    if (spin_mode == 0) {
        hipError_t se = hipStreamSynchronize(impl_->stream);
        if (se != hipSuccess) return hip_fail(se, "hipStreamSynchronize", err);
    } else {
        while (done_atom->load(std::memory_order_acquire) != target_seq) {
            cpu_pause();
            ++spins;
            if (impl_->last_used_doorbell && (spins & 0x3FFu) == 0u) {
                auto* alive = reinterpret_cast<std::atomic<uint32_t>*>(&impl_->done_host->kernel_alive);
                if (alive->load(std::memory_order_acquire) == 0u &&
                    done_atom->load(std::memory_order_acquire) != target_seq) {
                    // Kernel exited on idle_timeout right as we rang cmd_seq; relaunch cleanly.
                    std::atomic_store_explicit(reinterpret_cast<std::atomic<uint32_t>*>(&impl_->done_host->exit_flag), 0u, std::memory_order_relaxed);
                    std::atomic_store_explicit(reinterpret_cast<std::atomic<uint32_t>*>(&impl_->done_host->done_seq), target_seq - 1u, std::memory_order_relaxed);
                    (void)hipMemsetAsync(impl_->ds_dev, 0, sizeof(DevSync), impl_->stream);
                    alive->store(1u, std::memory_order_release);
                    hipLaunchKernelGGL(persistent_doorbell_kernel, dim3(impl_->db_wgs), dim3(128u), 0, impl_->stream,
                                       impl_->done_dev, impl_->ds_dev, impl_->metas_dev,
                                       impl_->xq_dev, impl_->xd_dev, impl_->mid_dev, impl_->out_dev, impl_->db_wgs);
                    g_stats.db_relaunches.fetch_add(1, std::memory_order_relaxed);
                }
            }
            if ((spins & 0xFFFFFu) == 0u) {
                if (std::chrono::steady_clock::now() - t_w0 > std::chrono::milliseconds(500)) {
                    err = "HipBridge: timeout waiting for coherent done_seq";
                    return false;
                }
            }
        }
    }

    const auto t_w1 = std::chrono::steady_clock::now();

    // Record GPU timestamps if enabled
    if (impl_->ts_pending) {
        impl_->ts_pending = false;
        (void)hipEventSynchronize(impl_->ev_end);
        float p1_ms = 0.0f, p2_ms = 0.0f, tot_ms = 0.0f;
        if (hipEventElapsedTime(&p1_ms, impl_->ev_start, impl_->ev_mid) == hipSuccess &&
            hipEventElapsedTime(&p2_ms, impl_->ev_mid, impl_->ev_end) == hipSuccess &&
            hipEventElapsedTime(&tot_ms, impl_->ev_start, impl_->ev_end) == hipSuccess) {
            const long long p1_ns = static_cast<long long>(p1_ms * 1.0e6);
            const long long p2_ns = static_cast<long long>(p2_ms * 1.0e6);
            const long long tot_ns = static_cast<long long>(tot_ms * 1.0e6);
            const long long s2w_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t_w0 - impl_->t_submit_done).count();
            const long long cpu_tot_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t_w1 - impl_->t_submit_cpu).count();
            const long long qd_ns = std::max(0LL, cpu_tot_ns - tot_ns);
            const long long idle_ns = (spins == 0) ? 1LL : 0LL;

            g_stats.ts_samples.fetch_add(1, std::memory_order_relaxed);
            g_stats.ts_pass1_ns.fetch_add(p1_ns, std::memory_order_relaxed);
            g_stats.ts_pass2_ns.fetch_add(p2_ns, std::memory_order_relaxed);
            g_stats.ts_gpu_total_ns.fetch_add(tot_ns, std::memory_order_relaxed);
            g_stats.ts_queue_delay_ns.fetch_add(qd_ns, std::memory_order_relaxed);
            g_stats.ts_submit_to_wait_ns.fetch_add(s2w_ns, std::memory_order_relaxed);
            g_stats.ts_gpu_idle_before_wait_ns.fetch_add(idle_ns, std::memory_order_relaxed);
            g_stats.ts_bytes.fetch_add(impl_->ts_pending_bytes, std::memory_order_relaxed);
        }
    }

    const auto t_c0 = std::chrono::steady_clock::now();
    uint32_t pair_cursor = 0;
    const size_t row_bytes = static_cast<size_t>(n_embd) * sizeof(float);
    for (int k = 0; k < n; ++k) {
        const BatchJob& jb = jobs[k];
        for (int t = 0; t < jb.nt; ++t) {
            std::memcpy(jb.out[t], impl_->out_host + static_cast<size_t>(pair_cursor + t) * n_embd, row_bytes);
        }
        pair_cursor += static_cast<uint32_t>(jb.nt);
    }
    const auto t_c1 = std::chrono::steady_clock::now();

    const unsigned long long wait_ns =
        static_cast<unsigned long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(t_w1 - t_w0).count());
    const unsigned long long copy_ns =
        static_cast<unsigned long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(t_c1 - t_c0).count());
    g_stats.waits.fetch_add(1, std::memory_order_relaxed);
    g_stats.wait_ns.fetch_add(wait_ns, std::memory_order_relaxed);
    g_stats.copy_ns.fetch_add(copy_ns, std::memory_order_relaxed);
    g_stats.spin_iters.fetch_add(spins, std::memory_order_relaxed);
    atomic_max_u64(g_stats.max_wait_us, wait_ns / 1000ULL);
    return true;
}

// ---------------------------------------------------------------------------
// Global API & config watcher
// ---------------------------------------------------------------------------
HipBridge& global_hip_bridge() {
    static HipBridge inst;
    return inst;
}

void set_hip_offload_enabled(bool enabled) { g_hip_offload_enabled.store(enabled, std::memory_order_relaxed); }
bool is_hip_offload_enabled() { return g_hip_offload_enabled.load(std::memory_order_relaxed); }

void set_hip_no_spin(int us) { g_hip_no_spin.store(us, std::memory_order_relaxed); }
int get_hip_no_spin() { return g_hip_no_spin.load(std::memory_order_relaxed); }

void set_hip_max_nt(int max_nt) { g_hip_max_nt.store(std::clamp(max_nt, 1, 8), std::memory_order_relaxed); }
int get_hip_max_nt() { return g_hip_max_nt.load(std::memory_order_relaxed); }

void set_hip_ts_enabled(bool enabled) { g_hip_ts_enabled.store(enabled, std::memory_order_relaxed); }
bool is_hip_ts_enabled() { return g_hip_ts_enabled.load(std::memory_order_relaxed); }

void set_hip_fence_spin(int mode) { g_hip_fence_spin.store(std::clamp(mode, 0, 2), std::memory_order_relaxed); }
int get_hip_fence_spin() { return g_hip_fence_spin.load(std::memory_order_relaxed); }

void set_hip_doorbell_enabled(bool enabled) { g_hip_doorbell_enabled.store(enabled, std::memory_order_relaxed); }
bool is_hip_doorbell_enabled() { return g_hip_doorbell_enabled.load(std::memory_order_relaxed); }

void set_hip_min_k(int min_k) { g_hip_min_k.store(std::max(1, min_k), std::memory_order_relaxed); }
int get_hip_min_k() { return g_hip_min_k.load(std::memory_order_relaxed); }

void set_hip_min_pairs(int min_pairs) { g_hip_min_pairs.store(std::max(1, min_pairs), std::memory_order_relaxed); }
int get_hip_min_pairs() { return g_hip_min_pairs.load(std::memory_order_relaxed); }

void note_hip_job_nt(int nt) {
    if (nt < 1) return;
    const int idx = std::min(nt, 8);
    g_stats.hip_jobs.fetch_add(1, std::memory_order_relaxed);
    g_stats.nt_hist[idx].fetch_add(1, std::memory_order_relaxed);
    if (nt > 1) {
        g_stats.dup_pairs.fetch_add(static_cast<unsigned long long>(nt - 1), std::memory_order_relaxed);
    }
}

void unpack_q8_0_to_soa(const void* q8_0_ptr, size_t num_q8_blocks, int8_t* x_q_out, float* x_d_out) {
    const auto* src = static_cast<const uint8_t*>(q8_0_ptr);
    for (size_t i = 0; i < num_q8_blocks; ++i) {
        uint16_t h = 0;
        std::memcpy(&h, src + i * 34u, 2u);
        x_d_out[i] = fp16_to_fp32(h);
        std::memcpy(x_q_out + i * 32u, src + i * 34u + 2u, 32u);
    }
}

namespace {
struct HipConfigWatcher {
    std::atomic<bool> stop{false};
    std::thread thr;
    time_t last_mtime = 0;

    HipConfigWatcher() {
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
                        int val = std::atoi(line.substr(eq + 1).c_str());
                        if (k == "offload") set_hip_offload_enabled(val != 0);
                        else if (k == "no_spin") set_hip_no_spin(val);
                        else if (k == "max_nt") set_hip_max_nt(val);
                        else if (k == "ts") set_hip_ts_enabled(val != 0);
                        else if (k == "fence_spin") set_hip_fence_spin(val);
                        else if (k == "min_k") set_hip_min_k(val);
                        else if (k == "min_pairs") set_hip_min_pairs(val);
                        else if (k == "doorbell") set_hip_doorbell_enabled(val != 0);
                    }
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
            }
        });
    }
    ~HipConfigWatcher() {
        stop.store(true, std::memory_order_relaxed);
        if (thr.joinable()) thr.join();
    }
};
HipConfigWatcher g_hip_cfg_watcher;
} // namespace

} // namespace basalt::hip_bridge

extern "C" {

void* basalt_alloc_hip_gtt_arena(size_t bytes) {
    using namespace basalt::hip_bridge;
    if (!is_hip_offload_enabled() || bytes == 0) return nullptr;
    std::string err;
    void* p = global_hip_bridge().alloc_gtt_arena(bytes, err);
    if (!p) {
        std::fprintf(stderr, "[hip_bridge] alloc_gtt_arena(%zu) failed: %s\n", bytes, err.c_str());
    }
    return p;
}

void basalt_free_hip_gtt_arena(void* ptr) {
    basalt::hip_bridge::global_hip_bridge().free_gtt_arena(ptr);
}

int basalt_get_hip_no_spin() {
    return basalt::hip_bridge::get_hip_no_spin();
}

void basalt_hip_write_stats(unsigned long long hip_d, unsigned long long cpu_f) {
    using namespace basalt::hip_bridge;
    static std::atomic<unsigned long long> last_total{0};
    unsigned long long tot = hip_d + cpu_f;
    unsigned long long prev = last_total.load(std::memory_order_relaxed);
    if (tot - prev < 250 && tot != 0) return;
    last_total.store(tot, std::memory_order_relaxed);
    double pct = (tot > 0) ? (100.0 * static_cast<double>(hip_d) / static_cast<double>(tot)) : 0.0;
    std::ofstream sf("/tmp/basalt_vk_stats.log", std::ios::trunc);
    if (sf) {
        const unsigned long long subs = g_stats.submits.load(std::memory_order_relaxed);
        const unsigned long long wts = g_stats.waits.load(std::memory_order_relaxed);
        const double sdiv = (subs > 0) ? (double)subs * 1000.0 : 1.0;
        const double wdiv = (wts > 0) ? (double)wts * 1000.0 : 1.0;
        const double avg_prep_us = (subs > 0) ? (double)g_stats.prep_ns.load(std::memory_order_relaxed) / sdiv : 0.0;
        const double avg_launch_us = (subs > 0) ? (double)g_stats.launch_ns.load(std::memory_order_relaxed) / sdiv : 0.0;
        const double avg_submit_us = (subs > 0) ? (double)g_stats.submit_ns.load(std::memory_order_relaxed) / sdiv : 0.0;
        const double avg_wait_us = (wts > 0) ? (double)g_stats.wait_ns.load(std::memory_order_relaxed) / wdiv : 0.0;
        const double avg_copy_us = (wts > 0) ? (double)g_stats.copy_ns.load(std::memory_order_relaxed) / wdiv : 0.0;
        const double avg_spin_iters = (wts > 0) ? (double)g_stats.spin_iters.load(std::memory_order_relaxed) / (double)wts : 0.0;
        const unsigned long long jobs = g_stats.hip_jobs.load(std::memory_order_relaxed);
        const unsigned long long dup_pairs = g_stats.dup_pairs.load(std::memory_order_relaxed);
        const unsigned long long pairs = jobs + dup_pairs;
        const unsigned long long nt1 = g_stats.nt_hist[1].load(std::memory_order_relaxed);
        const unsigned long long ntgt1 = (jobs >= nt1) ? (jobs - nt1) : 0;
        const double avg_nt = (jobs > 0) ? (double)pairs / (double)jobs : 0.0;
        const double dup_pct = (pairs > 0) ? 100.0 * (double)dup_pairs / (double)pairs : 0.0;
        const unsigned long long bcnt = g_stats.batch_cnt.load(std::memory_order_relaxed);
        const double avg_batch_k = (bcnt > 0) ? (double)g_stats.batch_k_sum.load(std::memory_order_relaxed) / (double)bcnt : 0.0;
        const double max_wait_ms = (double)g_stats.max_wait_us.load(std::memory_order_relaxed) / 1000.0;
        const unsigned long long ts_n = g_stats.ts_samples.load(std::memory_order_relaxed);
        const double ts_div = (ts_n > 0) ? ((double)ts_n * 1000.0) : 1.0;
        const double qd_us = (ts_n > 0) ? (double)g_stats.ts_queue_delay_ns.load(std::memory_order_relaxed) / ts_div : 0.0;
        const double p1_us = (ts_n > 0) ? (double)g_stats.ts_pass1_ns.load(std::memory_order_relaxed) / ts_div : 0.0;
        const double p2_us = (ts_n > 0) ? (double)g_stats.ts_pass2_ns.load(std::memory_order_relaxed) / ts_div : 0.0;
        const double fw_us = (ts_n > 0) ? (double)g_stats.ts_fence_wakeup_ns.load(std::memory_order_relaxed) / ts_div : 0.0;
        const double s2w_us = (ts_n > 0) ? (double)g_stats.ts_submit_to_wait_ns.load(std::memory_order_relaxed) / ts_div : 0.0;
        const double idle_us = (ts_n > 0) ? (double)g_stats.ts_gpu_idle_before_wait_ns.load(std::memory_order_relaxed) / ts_div : 0.0;
        const long long gtot_ns = g_stats.ts_gpu_total_ns.load(std::memory_order_relaxed);
        const double gtot_us = (ts_n > 0) ? (double)gtot_ns / ts_div : 0.0;
        const double eff_gbps = (gtot_ns > 0)
            ? (double)g_stats.ts_bytes.load(std::memory_order_relaxed) / (double)gtot_ns : 0.0;
        sf << "backend=hip"
           << " doorbell=" << (is_hip_doorbell_enabled() ? 1 : 0)
           << " db_relaunches=" << g_stats.db_relaunches.load(std::memory_order_relaxed)
           << " offload=" << (is_hip_offload_enabled() ? 1 : 0)
           << " max_nt=" << get_hip_max_nt()
           << " no_spin=" << get_hip_no_spin()
           << " ts=" << (is_hip_ts_enabled() ? 1 : 0)
           << " fence_spin=" << get_hip_fence_spin()
           << " min_k=" << get_hip_min_k()
           << " min_pairs=" << get_hip_min_pairs()
           << " vk_dispatches=" << hip_d
           << " cpu_fallbacks=" << cpu_f
           << " offload_pct=" << pct
           << " vk_submits=" << subs
           << " avg_batch_k=" << avg_batch_k
           << " avg_prep_us=" << avg_prep_us
           << " avg_launch_us=" << avg_launch_us
           << " avg_submit_us=" << avg_submit_us
           << " avg_wait_us=" << avg_wait_us
           << " avg_copy_us=" << avg_copy_us
           << " avg_nt=" << avg_nt
           << " nt1=" << nt1
           << " ntgt1=" << ntgt1
           << " vk_jobs=" << jobs
           << " dup_pairs=" << dup_pairs
           << " dup_pct=" << dup_pct
           << " nt_hist=";
        for (int i = 1; i <= 8; ++i) {
            if (i > 1) sf << ",";
            sf << i << ":" << g_stats.nt_hist[i].load(std::memory_order_relaxed);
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
           << " avg_spin_iters=" << avg_spin_iters
           << "\n";
    }
}

} // extern "C"
