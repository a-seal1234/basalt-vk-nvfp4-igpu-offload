#include "vk_bridge.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

#ifndef SHADER_SPV_PATH
#define SHADER_SPV_PATH "nvfp4_ggml_matvec.spv"
#endif

// Exact block_nvfp4 layout matching basalt/include/basalt/ggml/ggml_common.h
struct block_nvfp4 {
    uint8_t d[4];
    uint8_t qs[32];
};
static_assert(sizeof(block_nvfp4) == 36, "block_nvfp4 must be 36 bytes");

// Exact UE4M3 scale matching basalt/src/kernels/cpu/nvfp4_avx512.cpp kLut
static float decode_ue4m3_basalt(uint8_t x) {
    x &= 0x7Fu;
    if (x == 0u || x == 0x7Fu) return 0.0f;
    uint32_t e = x >> 3;
    uint32_t m = x & 7u;
    if (e == 0u) return static_cast<float>(m) * (1.0f / 1024.0f);
    return std::bit_cast<float>(static_cast<uint32_t>(((e + 119u) << 23) | (m << 20)));
}

static int8_t decode_e2m1_x2(uint8_t nib) {
    static const int8_t mag2[8] = {0, 1, 2, 3, 4, 6, 8, 12};
    int8_t v = mag2[nib & 7u];
    return (nib & 8u) ? static_cast<int8_t>(-v) : v;
}

int main() {
    const uint32_t M = 512;
    const uint32_t num_blocks = 32; // K = 2048
    const uint32_t experts = 8;
    const uint32_t active = 4;

    const size_t expert_bytes = static_cast<size_t>(M) * num_blocks * sizeof(block_nvfp4);
    const size_t raw_bytes = expert_bytes * experts;
    const size_t aligned_bytes = (raw_bytes + 4095u) & ~size_t(4095u);

    void* pool_ptr = nullptr;
    if (posix_memalign(&pool_ptr, 4096, aligned_bytes) != 0 || !pool_ptr) {
        std::cerr << "posix_memalign failed\n";
        return 1;
    }
    auto* blocks = static_cast<block_nvfp4*>(pool_ptr);

    std::mt19937 rng(123);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> scale_dist(0x10, 0x50);
    std::uniform_int_distribution<int> act_dist(-64, 64);
    std::uniform_real_distribution<float> sd_dist(0.005f, 0.05f);

    for (size_t i = 0; i < static_cast<size_t>(experts) * M * num_blocks; ++i) {
        for (int j = 0; j < 4; ++j) blocks[i].d[j] = static_cast<uint8_t>(scale_dist(rng));
        for (int j = 0; j < 32; ++j) blocks[i].qs[j] = static_cast<uint8_t>(byte_dist(rng));
    }

    std::vector<int8_t> x_q(num_blocks * 64);
    std::vector<float> x_d(num_blocks * 2);
    for (auto& v : x_q) v = static_cast<int8_t>(act_dist(rng));
    for (auto& v : x_d) v = sd_dist(rng);

    std::vector<uint32_t> expert_offs(active);
    for (uint32_t s = 0; s < active; ++s) {
        expert_offs[s] = static_cast<uint32_t>(((s * 3u) % experts) * expert_bytes);
    }

    basalt::vk_bridge::VkBridge bridge;
    std::string err;
    if (!bridge.init(SHADER_SPV_PATH, err)) {
        std::cerr << "VkBridge init failed: " << err << "\n";
        std::free(pool_ptr);
        return 1;
    }
    if (!bridge.register_layer(0, pool_ptr, aligned_bytes, err)) {
        std::cerr << "register_layer failed: " << err << "\n";
        std::free(pool_ptr);
        return 1;
    }

    std::vector<float> out_gpu(active * M, 0.0f);
    if (!bridge.dispatch_matvec(0, M, num_blocks, expert_offs.data(), active,
                                x_q.data(), x_d.data(), out_gpu.data(), err)) {
        std::cerr << "dispatch_matvec failed: " << err << "\n";
        std::free(pool_ptr);
        return 1;
    }

    // CPU exact reference matching ggml interleaved nibble order & kLut
    double max_abs = 0.0, dot = 0.0, ng = 0.0, nr = 0.0;
    for (uint32_t s = 0; s < active; ++s) {
        const auto* exp_blocks = reinterpret_cast<const block_nvfp4*>(
            static_cast<const uint8_t*>(pool_ptr) + expert_offs[s]);
        for (uint32_t r = 0; r < M; ++r) {
            const auto* row_blocks = exp_blocks + static_cast<size_t>(r) * num_blocks;
            double acc = 0.0;
            for (uint32_t ib = 0; ib < num_blocks; ++ib) {
                const auto& b = row_blocks[ib];
                const int8_t* x = x_q.data() + ib * 64;
                for (int sub = 0; sub < 4; ++sub) {
                    float sw = decode_ue4m3_basalt(b.d[sub]);
                    float sx = x_d[ib * 2 + (sub >> 1)];
                    int idot = 0;
                    const uint8_t* qs = b.qs + sub * 8;
                    const int8_t* xs = x + sub * 16;
                    for (int k = 0; k < 8; ++k) {
                        idot += static_cast<int>(decode_e2m1_x2(qs[k] & 0xFu)) * static_cast<int>(xs[k]);
                        idot += static_cast<int>(decode_e2m1_x2(qs[k] >> 4)) * static_cast<int>(xs[k + 8]);
                    }
                    acc += static_cast<double>(idot) * (static_cast<double>(sw) * static_cast<double>(sx));
                }
            }
            double g = static_cast<double>(out_gpu[s * M + r]);
            max_abs = std::max(max_abs, std::fabs(g - acc));
            dot += g * acc;
            ng += g * g;
            nr += acc * acc;
        }
    }
    double cos_sim = dot / (std::sqrt(ng) * std::sqrt(nr) + 1e-30);
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "block_nvfp4 GPU vs CPU exact ref: max_abs=" << max_abs
              << ", cosine=" << cos_sim << "\n";

    std::free(pool_ptr);
    return (cos_sim > 0.999999) ? 0 : 1;
}
