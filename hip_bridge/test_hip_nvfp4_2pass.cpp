#include "hip_bridge.hpp"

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

static uint16_t fp32_to_fp16(float f) {
    uint32_t bits = std::bit_cast<uint32_t>(f);
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (bits >> 13) & 0x03FFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

int main() {
    // Test Qwen4-like n_ff=640 (num_blocks_ff=10 -> hits Wave32 3-row/sg packing fast path!)
    const uint32_t n_embd = 256, n_ff = 640, num_active = 2, max_nt = 8;
    const uint32_t nb_embd = n_embd / 64, nb_ff = n_ff / 64;
    const size_t gu_bytes = static_cast<size_t>(n_ff) * nb_embd * 36;
    const size_t d_bytes  = static_cast<size_t>(n_embd) * nb_ff * 36;
    const size_t up_off   = gu_bytes;
    const size_t down_off = gu_bytes * 2;
    const size_t tail_off = down_off + d_bytes;
    const size_t exp_bytes = (tail_off + 16 + 255u) & ~size_t(255u);

    std::string err;
    auto& br = basalt::hip_bridge::global_hip_bridge();
    if (!br.init(err)) {
        std::cerr << "HIP init failed: " << err << "\n";
        return 1;
    }
    uint8_t* arena = static_cast<uint8_t*>(br.alloc_gtt_arena(exp_bytes * num_active, err));
    if (!arena) {
        std::cerr << "HIP alloc_gtt_arena failed: " << err << "\n";
        return 1;
    }

    std::mt19937 rng(7);
    std::uniform_int_distribution<int> bd(0, 255), sd(0x18, 0x48), ad(-32, 32);
    std::uniform_real_distribution<float> fsd(0.01f, 0.05f);
    for (uint32_t e = 0; e < num_active; ++e) {
        uint8_t* base = arena + e * exp_bytes;
        auto* blks = reinterpret_cast<block_nvfp4*>(base);
        size_t nblk = (gu_bytes * 2 + d_bytes) / 36;
        for (size_t i = 0; i < nblk; ++i) {
            for (int j = 0; j < 4; ++j) blks[i].d[j] = static_cast<uint8_t>(sd(rng));
            for (int j = 0; j < 32; ++j) blks[i].qs[j] = static_cast<uint8_t>(bd(rng));
        }
        float tail[4] = {0.8f, 1.1f, 0.6f, 0.0f};
        std::memcpy(base + tail_off, tail, 16);
    }

    // Build q8_0 activations for max_nt tokens (34 bytes per 32 elems)
    const uint32_t num_q8 = n_embd / 32;
    std::vector<std::vector<uint8_t>> q8_toks(max_nt, std::vector<uint8_t>(num_q8 * 34));
    std::vector<int8_t> all_xq(max_nt * n_embd);
    std::vector<float> all_xd(max_nt * num_q8);
    for (uint32_t t = 0; t < max_nt; ++t) {
        for (uint32_t b = 0; b < num_q8; ++b) {
            uint16_t h = fp32_to_fp16(fsd(rng));
            std::memcpy(q8_toks[t].data() + b * 34, &h, 2);
            for (int k = 0; k < 32; ++k) {
                int8_t v = static_cast<int8_t>(ad(rng));
                q8_toks[t][b * 34 + 2 + k] = static_cast<uint8_t>(v);
            }
        }
        basalt::hip_bridge::unpack_q8_0_to_soa(q8_toks[t].data(), num_q8,
                                               all_xq.data() + t * n_embd,
                                               all_xd.data() + t * num_q8);
    }

    auto run_gpu = [&](uint32_t nt_val, uint32_t tok_offset, std::vector<float>& out_host) {
        out_host.assign(num_active * nt_val * n_embd, 0.0f);
        basalt::hip_bridge::HipBridge::BatchJob jobs[2]{};
        for (uint32_t e = 0; e < num_active; ++e) {
            jobs[e].slot = static_cast<int>(e);
            jobs[e].expert_blob = arena + e * exp_bytes;
            jobs[e].expert_bytes = exp_bytes;
            jobs[e].n_embd = n_embd;
            jobs[e].n_ff = n_ff;
            jobs[e].up_off_bytes = static_cast<uint32_t>(up_off);
            jobs[e].down_off_bytes = static_cast<uint32_t>(down_off);
            jobs[e].tail_off_bytes = static_cast<uint32_t>(tail_off);
            jobs[e].nt = static_cast<int>(nt_val);
            for (uint32_t t = 0; t < nt_val; ++t) {
                jobs[e].q8_0_act[t] = q8_toks[tok_offset + t].data();
                jobs[e].out[t] = out_host.data() + (e * nt_val + t) * n_embd;
            }
        }
        if (!br.submit_expert_2pass_batch(static_cast<int>(num_active), jobs, err) ||
            !br.wait_expert_2pass_batch(static_cast<int>(num_active), jobs, n_embd, err)) {
            std::cerr << "HIP batch failed: " << err << "\n";
            std::exit(1);
        }
    };

    // Baseline nt=1 per token
    std::vector<std::vector<float>> base_nt1(max_nt);
    for (uint32_t t = 0; t < max_nt; ++t) run_gpu(1u, t, base_nt1[t]);

    bool all_ok = true;
    const uint32_t test_nts[] = {1u, 3u, 8u};
    for (uint32_t nt_val : test_nts) {
        std::vector<float> got_all;
        run_gpu(nt_val, 0u, got_all);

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

        double max_abs = 0.0, dot = 0.0, ng = 0.0, nr = 0.0;
        for (uint32_t e = 0; e < num_active; ++e) {
            uint8_t* base = arena + e * exp_bytes;
            float tail[4]; std::memcpy(tail, base + tail_off, 16);
            auto* g_blks = reinterpret_cast<block_nvfp4*>(base);
            auto* u_blks = reinterpret_cast<block_nvfp4*>(base + up_off);
            auto* d_blks = reinterpret_cast<block_nvfp4*>(base + down_off);
            for (uint32_t t = 0; t < nt_val; ++t) {
                const int8_t* xq = all_xq.data() + t * n_embd;
                const float* xd = all_xd.data() + t * num_q8;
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
                  << "HIP 2-pass (n_ff=640, nb_ff=10) nt=" << nt_val
                  << ": max_abs=" << max_abs
                  << ", cosine=" << cos_sim
                  << ", max_vs_nt1=" << max_vs1
                  << ", max_rel_vs_nt1=" << std::scientific << max_rel_vs1
                  << ", bit_exact_vs_nt1=" << (exact ? "YES" : "NO") << "\n";
        if (!(cos_sim > 0.99999) || max_rel_vs1 > 1e-4) all_ok = false;
    }

    br.free_gtt_arena(arena);
    br.shutdown();
    return all_ok ? 0 : 1;
}
