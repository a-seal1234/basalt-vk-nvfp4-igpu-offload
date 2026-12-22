// src/models/qwen4exp/decode/expert_dispatch.cpp - the pool's side of a layer: which routed experts go where.
#include "basalt/core/expert_source.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/models/qwen4exp/decode/expert_dispatch.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/core/pinned.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/quantize_act.hpp"
#include "basalt/models/qwen4exp/kernels/s2_expert_grouped.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>
#include "basalt/log.hpp"
#ifdef BASALT_VULKAN_OFFLOAD
#include "vk_bridge/vk_bridge.hpp"
extern "C" void basalt_vk_write_stats(unsigned long long vk_d, unsigned long long cpu_f);
#endif
#ifdef BASALT_HIP_OFFLOAD
#include "hip_bridge/hip_bridge.hpp"
#endif

namespace basalt::core {

// ================================ THE ADAPTER ================================

// Read-ahead for what the CPU tier may read from the file: every routed id that no GPU holds.
static void advise_routed(ExpertDispatch& d, const int32_t* ids, int64_t n) {
    int32_t want[128];
    int64_t m = 0;
    for (int64_t i = 0; i < n && m < 128; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= d.n_expert) continue;
        if (d.host_res != nullptr && d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0) continue;
        if (d.peer != nullptr && d.peer->has(d.layers, e)) continue;
        bool seen = false;
        for (int64_t j = 0; j < m && !seen; ++j) seen = want[j] == e;
        if (!seen) want[m++] = e;
    }
    if (m > 0) d.src->advise_cpu(d.layers, want, m);
}

void expert_pool_dispatch(void* user, const float*, const int32_t*, const float*, int64_t n_embd, int64_t, float*) {
    ExpertDispatch& d = *(ExpertDispatch*) user;
    if (d.failed) return;   // a previous layer already failed; do not make it worse

    using namespace basalt::kernels::cpu;
    // Clause 3: the blob's internal offsets are compile-time constants, so a mismatched geometry does not
    // produce a wrong answer - it produces a walk off the end of the blob into the next expert's bytes, which
    // is finite and plausible.  Refuse, name the number, and let the driver report it.
    if (n_embd != H) {
        d.failed = true;
        d.fail = "the expert kernel is compiled for a 2560-wide activation";
        d.fail_layer = d.layers;
        return;
    }
    // a native pack runs its experts in verify windows only (the driver guarantees it)
    d.failed = true;
    d.fail = "the single-token expert path does not take a native (IQ) pack";
    d.fail_layer = d.layers;
}

namespace {
// the verify window's per-entry tables in `expert_pool_dispatch_multi` (`kind`, `distinct`, `first_of`)
// are fixed arrays of this many entries: every row of the widest window the verifier holds (kVerifyMaxT) with the model's
// 10 routed experts must fit, since a window planned for the zero-doorbell graph runs on this dispatch whenever an
// expert leaves VRAM before it runs.  A larger k is refused at run time rather than written past them.
constexpr int64_t kMaxWindowRows = basalt::kernels::kVerifyMaxT;
constexpr int64_t kMaxWindowEntries = kMaxWindowRows * 10;
// entries of one group the grouped GPU kernels take (s2_expert_grouped.cu's GMAX)
constexpr int kGroupMaxEntries = 8;
}  // namespace

void expert_pool_dispatch_multi(ExpertDispatch& d, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k,
                                float* out) {
    using namespace basalt::kernels::cpu;
    if (d.failed) return;
    if (n_tok < 1 || n_tok > kMaxWindowRows) {
        d.failed = true;
        d.fail = "a verify window has more tokens than the expert pool's window tables hold";
        d.fail_layer = d.layers;
        return;
    }
    if (k < 1 || n_tok * k > kMaxWindowEntries) {
        d.failed = true;
        d.fail = "a verify window routes more entries than the expert pool's window tables hold";
        d.fail_layer = d.layers;
        return;
    }
    const int64_t n = n_tok * k;
    // The expert -> job map is reset on every exit, not only the normal one: an early return after jobs were
    // assigned would otherwise leave stale indices for the next window's entries to reuse.
    struct JobOfReset {
        ExpertDispatch& d;
        const int32_t* ids;
        int64_t n;
        ~JobOfReset() {
            for (int64_t i = 0; i < n; ++i) {
                const int64_t e = ids[i];
                if (e >= 0 && e < d.n_expert) d.job_of[(size_t) e] = -1;
            }
        }
    } job_of_reset{d, ids, n};
    if ((int64_t) d.act_multi.size() < n_tok) d.act_multi.resize((size_t) std::max<int64_t>(n_tok, MAXT));
    const ExpertLayout& lay = expert_layout();
    const bool native = lay.native;
    const size_t act_stride = native ? native_act_stride() : 0;   // an EXL3 layer's activation is its floats
    const int64_t H = (int64_t) lay.fmt[(size_t) d.layers].n_embd;   // the model's width: x_f's and out's row stride
    if (native && d.nact_multi.size() < (size_t) std::max<int64_t>(n_tok, MAXT) * act_stride)
        d.nact_multi.resize((size_t) std::max<int64_t>(n_tok, MAXT) * act_stride);
    if (d.job_of.size() != (size_t) d.n_expert) d.job_of.assign((size_t) d.n_expert, (int16_t) -1);
    if (d.jobs_multi.size() < (size_t) (n_tok * k)) d.jobs_multi.resize((size_t) (n_tok * k));
    if ((int64_t) d.fetch_groups.size() <= d.layers) d.fetch_groups.resize((size_t) d.layers + 1, 0);
    d.fetch_groups[(size_t) d.layers] = 0;
    const auto c0 = std::chrono::steady_clock::now();
    if (!d.usage.empty())
        for (int64_t i = 0; i < n_tok * k; ++i)
            if (ids[i] >= 0 && ids[i] < d.n_expert) d.usage[(size_t) d.layers * (size_t) d.n_expert + (size_t) ids[i]] += 1.0f;
    // ---- the GPU's share, decided and published FIRST so the GPU starts while the CPU works.  Distinct experts in
    // routing order; resident ones and the last pcie_num/256 of the missed ones go to the GPU.
    if (n <= kMaxWindowEntries) advise_routed(d, ids, n);
    int32_t kind[kMaxWindowEntries];       // per entry: -1 CPU, 0 VRAM, 1 PCIe
    // the device planned the layer; only its CPU entries are the pool's
    const bool ext = d.plan != nullptr && d.plan->ext_kind != nullptr && n <= kMaxWindowEntries;
    if (ext) {
        for (int64_t i = 0; i < n; ++i) kind[i] = d.plan->ext_kind[i];
    } else if (d.plan != nullptr && n <= kMaxWindowEntries && n <= d.plan->cap) {
        int64_t distinct[kMaxWindowEntries], first_of[kMaxWindowEntries];
        int nd = 0, nmiss = 0;
        for (int64_t i = 0; i < n; ++i) {
            first_of[i] = i;
            for (int64_t j = 0; j < i; ++j)
                if (ids[j] == ids[i]) { first_of[i] = first_of[j]; break; }
            if (first_of[i] == i) {
                distinct[nd++] = i;
                const int32_t e = ids[i];
                // a missing residency table reads as "nothing is resident", the else branch's reading
                if (e >= 0 && e < d.n_expert &&
                    (d.host_res == nullptr || d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] < 0) &&
                    !(d.peer != nullptr && d.peer->has(d.layers, e))) ++nmiss;
            }
        }
        const bool pcie_ok = d.pcie_num > 0 && d.src->pcie_layer(d.layers) && !expert_layout().has_per_expert(d.layers);
        (void) nmiss;
        int groups = 0, entries = 0, fetches = 0;
        GpuPlanSink& P = *d.plan;
        struct Fetch { int64_t i0; int part; };
        Fetch pcie_q[64];
        // ---- the bus's share (core::ExpertTier::bus_by_rows): the experts with the most rows go over the bus, the pool keeps the thin ones
        uint8_t to_bus[kMaxWindowEntries] = {};
        if (pcie_ok) {
            int mq[kMaxWindowEntries], mrows[kMaxWindowEntries], nm = 0;
            uint8_t mcopy[kMaxWindowEntries];
            for (int q = 0; q < nd; ++q) {
                const int64_t i0 = distinct[q];
                const int32_t e = ids[i0];
                if (e < 0 || e >= d.n_expert || (d.host_res != nullptr && d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0) ||
                    (d.peer != nullptr && d.peer->has(d.layers, e)))
                    continue;
                int cnt = 0;
                for (int64_t i = i0; i < n; ++i) cnt += first_of[i] == i0;
                mq[nm] = q;
                mrows[nm] = cnt;
                mcopy[nm] = d.src->pinned(d.layers, e) && d.src->blob(d.layers, e) != nullptr;
                ++nm;
            }
            const double bus_us = (double) expert_layout().blob_bytes(d.layers) / ((d.bus_gbps > 0 ? d.bus_gbps : 25.0) * 1e3);
            uint8_t sel[kMaxWindowEntries];
            ExpertTier::bus_by_rows(mrows, mcopy, nm, d.cpu_us_expert, bus_us, d.pcie_num >= 256, kGroupMaxEntries,
                                    (int) std::min<int64_t>(P.staging_cap, 64), sel);
            for (int j = 0; j < nm; ++j) to_bus[mq[j]] = sel[j];
        }
        for (int q = 0; q < nd; ++q) {
            const int64_t i0 = distinct[q];
            const int32_t e = ids[i0];
            int kd = -1;
            unsigned long long ptr = 0;
            if (e >= 0 && e < d.n_expert) {
                const int32_t slot = d.host_res != nullptr ? d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] : -1;
                if (slot >= 0) {
                    kd = 0;
                    ptr = (unsigned long long) (d.cache_base + (d.cache_slot_off ? (size_t) d.cache_slot_off[slot]
                                                                                 : (size_t) slot * (size_t) d.cache_blob));
                } else if (d.peer != nullptr && d.peer->has(d.layers, e)) {
                    kd = 2;                        // multi-GPU: the second GPU computes it
                } else if (to_bus[q]) {
                    int cnt = 0;
                    for (int64_t i = i0; i < n; ++i) cnt += first_of[i] == i0;
                    kd = 1;
                    for (int part = 0; part * kGroupMaxEntries < cnt; ++part) pcie_q[fetches++] = Fetch{i0, part};
                    ++d.pcie_experts;
                }
            }
            for (int64_t i = i0; i < n; ++i)
                if (first_of[i] == i0) kind[i] = kd;
            if (kd != 0) continue;                 // the VRAM groups first; the PCIe groups below
            // a group of more entries than the grouped kernels keep (kGroupMaxEntries) is several groups of one blob
            P.ptr[groups] = ptr;
            P.start[groups] = entries;
            int in_group = 0;
            for (int64_t i = i0; i < n; ++i)
                if (first_of[i] == i0) {
                    if (in_group == kGroupMaxEntries) {
                        ++groups;
                        P.ptr[groups] = ptr;
                        P.start[groups] = entries;
                        in_group = 0;
                    }
                    P.dst[entries] = (int32_t) i;
                    P.tok[entries] = (int32_t) (i / k);
                    ++entries;
                    ++in_group;
                }
            ++groups;
        }
        P.start[groups] = entries;
        for (int q = 0; q < fetches; ++q) {       // the PCIe groups: the arena alias, entries after the VRAM ones
            const int64_t i0 = pcie_q[q].i0;
            P.ptr2[q] = (unsigned long long) d.src->device_alias(d.layers, ids[i0]);
            P.start2[q] = entries;
            int seen = 0;   // an expert of more entries than a group keeps is several groups of one blob
            for (int64_t i = i0; i < n; ++i)
                if (first_of[i] == i0) {
                    if (seen / kGroupMaxEntries == pcie_q[q].part) {
                        P.dst[entries] = (int32_t) i;
                        P.tok[entries] = (int32_t) (i / k);
                        ++entries;
                    }
                    ++seen;
                }
        }
        P.start2[fetches] = entries;
        P.counts[0] = groups;
        P.counts[1] = entries;
        P.counts[2] = fetches;
        d.fetch_groups[(size_t) d.layers] = fetches;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (P.publish) P.publish(P.ctx);
        if (P.staged) P.staged(P.ctx);
    } else {
        for (int64_t i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            kind[i] = (e >= 0 && e < d.n_expert && d.host_res != nullptr &&
                       d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0) ? 0
                    : (e >= 0 && e < d.n_expert && d.peer != nullptr && d.peer->has(d.layers, e)) ? 2 : -1;
        }
    }
    const bool peer_ok = d.peer != nullptr && n <= basalt::core::PeerExperts::capacity();
    if (d.peer != nullptr && !ext && !peer_ok)   // a wide window: the peer's entries run on the CPU, from the host's blob
        for (int64_t i = 0; i < n; ++i)
            if (kind[i] == 2) kind[i] = -1;
    if (peer_ok && !ext) {         // multi-GPU: start the second GPU's share before the CPU's own work
        std::string perr;
        if (!d.peer->launch(d.layers, x_f, ids, n_tok, k, kind, perr, out)) {
            basalt::log::error("basalt", "%s (layer %lld)", perr.c_str(), (long long) d.layers);
            d.failed = true;
            d.fail = "the peer GPU's experts could not be launched";
            d.fail_layer = d.layers;
            return;
        }
    }
    // the GPU's copy_rows_from_mapped zeroes the rows it computed itself
    const bool gpu_zeroes_hits = (d.plan != nullptr && n <= kMaxWindowEntries && n <= d.plan->cap);
    bool any_cpu = false;
    for (int64_t i = 0; i < n; ++i)
        if (kind[i] < 0) { any_cpu = true; break; }
    const auto c1 = std::chrono::steady_clock::now();
    if (any_cpu) {
        // a token whose experts all run on a GPU (CUDA0 or the peer) needs no CPU activation
        for (int64_t t = 0; t < n_tok; ++t) {
            bool cpu = false;   // an id of -1 (dropped by the route tail skip) needs no activation
            for (int64_t j = t * k; j < (t + 1) * k; ++j) cpu |= kind[j] < 0 && ids[j] >= 0;
            if (!cpu) continue;
            if (native && basalt::kernels::cpu::q2_native_kernels(lay.fmt[(size_t) d.layers].gu_type))   // a native Q2_0 pack: the Q2_0 kernels' activations
                act_quant_any(x_f + (size_t) t * H, H, d.act_multi[(size_t) t]);
            else if (native)
                native_quant_act(lay.fmt[(size_t) d.layers], x_f + (size_t) t * H, d.nact_multi.data() + (size_t) t * act_stride);
            else
                act_quant_any(x_f + (size_t) t * H, H, d.act_multi[(size_t) t]);
        }
    }
    const auto c2 = std::chrono::steady_clock::now();
    int njobs = 0;
    const bool per_exp = native && lay.has_per_expert(d.layers);
    std::vector<NativeFmt> per_fmts;
    if (per_exp) per_fmts.reserve((size_t) n);
    for (int64_t t = 0; t < n_tok; ++t)
        for (int64_t j = 0; j < k; ++j) {
            const int64_t i = t * k + j;
            const int64_t e = ids[i];
            float* row = out + (size_t) i * H;
            if (e < 0 && ext) {             // dropped by the route tail skip: no work, no contribution
                std::memset(row, 0, (size_t) H * sizeof(float));
                continue;
            }
            if (e < 0 || e >= d.n_expert) {
                d.failed = true;
                d.fail = "a routed expert id is out of range";
                d.fail_layer = d.layers;
                d.fail_expert = e;
                return;
            }
            d.map.note((int) d.layers, (int) e);
            if (kind[i] >= 0) {             // CUDA0, PCIe, or a peer result staged into this row below
                if (kind[i] == 0) ++d.cache_hits;
                else ++d.offload_entries;   // PCIe or another GPU
                if (kind[i] == 2 && d.peer != nullptr) ++d.peer_entries;
                // multi-GPU: a direct peer launch is writing this row right now - zeroing it would race it;
                // dec_batch: copy_rows_from_mapped_kernel already zeroes kind 0/1 rows on the GPU;
                // ext: the GPU reads only the CPU rows
                if (!(ext || (kind[i] == 2 && d.peer != nullptr && d.peer->launched_direct()) ||
                      (gpu_zeroes_hits && (kind[i] == 0 || kind[i] == 1))))
                    std::memset(row, 0, (size_t) H * sizeof(float));
                continue;
            }
            ++d.cache_refused;
            int16_t& jo = d.job_of[(size_t) e];
            if (jo >= 0 && d.jobs_multi[(size_t) jo].nt == MAXT) jo = -1;   // a full job: the next entries of the expert start another
            if (jo < 0) {
                const uint8_t* b = d.src->blob(d.layers, e);
                if (b == nullptr) {
                    d.failed = true;
                    d.fail = "the expert source could not produce a blob";
                    d.fail_layer = d.layers;
                    d.fail_expert = e;
                    ++d.missing;
                    return;
                }
                jo = (int16_t) njobs++;
                ExpertJobMulti& nj = d.jobs_multi[(size_t) jo];
                nj.blob = b;
                nj.nt = 0;
                if (per_exp) {
                    const auto& lf = lay.fmt[(size_t) d.layers];
                    NativeFmt ef;
                    std::string ferr;
                    if (!native_fmt(lay.gu_type(d.layers, e), lay.d_type(d.layers, e), lf.n_embd, lf.n_ff, ef, ferr,
                                    lf.swiglu_limit, lay.up_type(d.layers, e))) {
                        d.failed = true;
                        d.fail = "unsupported per-expert format for CPU decode";
                        d.fail_layer = d.layers;
                        d.fail_expert = e;
                        return;
                    }
                    per_fmts.push_back(ef);
                    nj.fmt = &per_fmts.back();
                } else {
                    nj.fmt = nullptr;
                }
            }
            ExpertJobMulti& jb = d.jobs_multi[(size_t) jo];
            jb.act[jb.nt] = &d.act_multi[(size_t) t];
            jb.nact[jb.nt] = native ? d.nact_multi.data() + (size_t) t * act_stride : nullptr;
            jb.out[jb.nt] = row;
            ++jb.nt;
            ++d.multi_entries;
        }
    const auto c3 = std::chrono::steady_clock::now();
#ifdef BASALT_HIP_OFFLOAD
    if (basalt::hip_bridge::is_hip_offload_enabled()) {
        static std::atomic<uint64_t> g_hip_dispatches{0};
        static std::atomic<uint64_t> g_hip_cpu_fallbacks{0};
        static bool hip_init_attempted = false;
        static bool hip_ok = false;
        basalt::hip_bridge::HipBridge& hip_bridge = basalt::hip_bridge::global_hip_bridge();
        if (!hip_init_attempted) {
            hip_init_attempted = true;
            std::atexit([]() {
                basalt::log::info("basalt", "hip_bridge stats: hip_dispatches=%llu cpu_fallbacks=%llu",
                                  (unsigned long long) g_hip_dispatches.load(),
                                  (unsigned long long) g_hip_cpu_fallbacks.load());
            });
            std::string herr;
            hip_ok = hip_bridge.init(herr);
            if (hip_ok) {
                basalt::log::info("basalt", "hip_bridge: 2-pass NVFP4 pipeline ready on gfx1103 (normal launch, Wave32, coherent done)");
            } else {
                basalt::log::warn("basalt", "hip_bridge: init failed (%s), falling back to CPU", herr.c_str());
            }
        }
        const NativeFmt& fmt = lay.fmt[(size_t) d.layers];
        const bool is_nvfp4 = (fmt.gu_type == GGML_TYPE_NVFP4 && fmt.up_type == GGML_TYPE_NVFP4 &&
                               fmt.d_type == GGML_TYPE_NVFP4 && fmt.tail > 0 &&
                               (fmt.n_embd % 64) == 0 && (fmt.n_ff % 64) == 0);
        if (hip_ok && is_nvfp4 && !d.prompt) {
            std::string derr;
            using HipBatchJob = basalt::hip_bridge::HipBridge::BatchJob;
            int hip_job[kMaxWindowEntries];
            int nhip = 0;
            int fb_job[kMaxWindowEntries];
            int nfb = 0;
            const int hip_max_nt = std::min(basalt::hip_bridge::get_hip_max_nt(),
                                            basalt::hip_bridge::HipBridge::kMaxBatchNt);
            const int hip_min_k = basalt::hip_bridge::get_hip_min_k();
            const int hip_min_pairs = basalt::hip_bridge::get_hip_min_pairs();
            int hip_pairs_total = 0;
            for (int j = 0; j < njobs; ++j) {
                const ExpertJobMulti& jb = d.jobs_multi[(size_t) j];
                bool ok = jb.nt >= 1 && jb.nt <= hip_max_nt && jb.blob != nullptr &&
                          hip_bridge.is_in_arena(jb.blob, (size_t) fmt.bytes);
                for (int t = 0; ok && t < jb.nt; ++t)
                    if (jb.nact[t] == nullptr || jb.out[t] == nullptr) ok = false;
                if (ok && nhip < kMaxWindowEntries) {
                    hip_job[nhip++] = j;
                    hip_pairs_total += jb.nt;
                } else if (nfb < kMaxWindowEntries) {
                    fb_job[nfb++] = j;
                }
            }
            if (nhip > 0 && (nhip < hip_min_k || hip_pairs_total < hip_min_pairs)) {
                for (int k = 0; k < nhip && nfb < kMaxWindowEntries; ++k) {
                    fb_job[nfb++] = hip_job[k];
                }
                nhip = 0;
            } else {
                for (int k = 0; k < nhip; ++k) {
                    basalt::hip_bridge::note_hip_job_nt(d.jobs_multi[(size_t) hip_job[k]].nt);
                }
            }
            const uint32_t tail_off = (uint32_t) (fmt.bytes - fmt.tail);
            bool fb_ran = false;
            int i = 0;
            while (i < nhip) {
                const int n = std::min(basalt::hip_bridge::HipBridge::kRingSlots, nhip - i);
                HipBatchJob bj[basalt::hip_bridge::HipBridge::kRingSlots];
                uint64_t batch_pairs = 0;
                for (int k = 0; k < n; ++k) {
                    const ExpertJobMulti& jb = d.jobs_multi[(size_t) hip_job[i + k]];
                    HipBatchJob job{};
                    job.slot = k;
                    job.expert_blob = jb.blob;
                    job.expert_bytes = (size_t) fmt.bytes;
                    job.n_embd = (uint32_t) fmt.n_embd;
                    job.n_ff = (uint32_t) fmt.n_ff;
                    job.up_off_bytes = (uint32_t) fmt.up_off;
                    job.down_off_bytes = (uint32_t) fmt.down_off;
                    job.tail_off_bytes = tail_off;
                    job.nt = jb.nt;
                    for (int t = 0; t < jb.nt; ++t) {
                        job.q8_0_act[t] = jb.nact[t];
                        job.out[t] = jb.out[t];
                    }
                    bj[k] = job;
                    batch_pairs += (uint64_t) jb.nt;
                }
                const bool sub_ok = hip_bridge.submit_expert_2pass_batch(n, bj, derr);
                if (sub_ok && !fb_ran && nfb > 0) {
                    fb_ran = true;
                    for (int k = 0; k < nfb; ++k) {
                        g_hip_cpu_fallbacks.fetch_add(1, std::memory_order_relaxed);
                        d.pool->run_split_multi_native(fmt, const_cast<ExpertJobMulti*>(&d.jobs_multi[(size_t) fb_job[k]]),
                                                       1, !d.prompt);
                    }
                }
                if (sub_ok &&
                    hip_bridge.wait_expert_2pass_batch(n, bj, (uint32_t) fmt.n_embd, derr)) {
                    g_hip_dispatches.fetch_add(batch_pairs, std::memory_order_relaxed);
                } else {
                    g_hip_cpu_fallbacks.fetch_add(batch_pairs, std::memory_order_relaxed);
                    for (int k = 0; k < n; ++k) {
                        ExpertJobMulti& fj = d.jobs_multi[(size_t) hip_job[i + k]];
                        d.pool->run_split_multi_native(fmt, &fj, 1, !d.prompt);
                    }
                }
                i += n;
            }
            if (!fb_ran) {
                for (int k = 0; k < nfb; ++k) {
                    g_hip_cpu_fallbacks.fetch_add(1, std::memory_order_relaxed);
                    d.pool->run_split_multi_native(fmt, const_cast<ExpertJobMulti*>(&d.jobs_multi[(size_t) fb_job[k]]),
                                                   1, !d.prompt);
                }
            }
            basalt_hip_write_stats((unsigned long long) g_hip_dispatches.load(std::memory_order_relaxed),
                                   (unsigned long long) g_hip_cpu_fallbacks.load(std::memory_order_relaxed));
            goto after_pool_run;
        }
        g_hip_cpu_fallbacks.fetch_add((uint64_t) njobs, std::memory_order_relaxed);
    }
#endif
#ifdef BASALT_VULKAN_OFFLOAD
    if (basalt::vk_bridge::is_vk_offload_enabled()) {
        static std::atomic<uint64_t> g_vk_dispatches{0};
        static std::atomic<uint64_t> g_cpu_fallbacks{0};
        static bool vk_init_attempted = false;
        static bool vk_2p_ok = false;
        basalt::vk_bridge::VkBridge& vk_bridge = basalt::vk_bridge::global_vk_bridge();
        if (!vk_init_attempted) {
            vk_init_attempted = true;
            std::atexit([]() {
                basalt::log::info("basalt", "vk_bridge stats: vk_dispatches=%llu cpu_fallbacks=%llu",
                                  (unsigned long long) g_vk_dispatches.load(),
                                  (unsigned long long) g_cpu_fallbacks.load());
            });
            std::string verr;
            if (vk_bridge.init(BASALT_VK_SPV_PATH, verr)) {
                const std::string spv_dir = std::filesystem::path(BASALT_VK_SPV_PATH).parent_path().string();
                vk_2p_ok = vk_bridge.init_2pass(spv_dir + "/nvfp4_gate_up_swiglu.spv",
                                                spv_dir + "/nvfp4_down.spv", verr);
                if (vk_2p_ok) {
                    basalt::log::info("basalt", "vk_bridge: 2-pass NVFP4 pipeline ready on renderD129 (Wave32 async compute)");
                } else {
                    basalt::log::warn("basalt", "vk_bridge: init_2pass failed (%s), falling back to CPU", verr.c_str());
                }
            } else {
                basalt::log::warn("basalt", "vk_bridge: init failed (%s), falling back to CPU", verr.c_str());
            }
        }
        const NativeFmt& fmt = lay.fmt[(size_t) d.layers];
        const bool is_nvfp4 = (fmt.gu_type == GGML_TYPE_NVFP4 && fmt.up_type == GGML_TYPE_NVFP4 &&
                               fmt.d_type == GGML_TYPE_NVFP4 && fmt.tail > 0 &&
                               (fmt.n_embd % 64) == 0 && (fmt.n_ff % 64) == 0);
        if (vk_2p_ok && is_nvfp4 && !d.prompt) {
            std::string derr;
            // Batched single submit with multi-token weight reuse: up to kRingSlots distinct experts per
            // command buffer; each expert loads its weights ONCE and computes nt = 1..kMaxBatchNt activations.
            using VkBatchJob = basalt::vk_bridge::VkBridge::BatchJob;
            int vk_job[kMaxWindowEntries];
            int nvk = 0;
            int fb_job[kMaxWindowEntries];
            int nfb = 0;
            const int vk_max_nt = std::min(basalt::vk_bridge::get_vk_max_nt(),
                                           basalt::vk_bridge::VkBridge::kMaxBatchNt);
            const int vk_min_k = basalt::vk_bridge::get_vk_min_k();
            const int vk_min_pairs = basalt::vk_bridge::get_vk_min_pairs();
            int vk_pairs_total = 0;
            for (int j = 0; j < njobs; ++j) {
                const ExpertJobMulti& jb = d.jobs_multi[(size_t) j];
                bool vk_ok = jb.nt >= 1 && jb.nt <= vk_max_nt && jb.blob != nullptr;
                for (int t = 0; vk_ok && t < jb.nt; ++t)
                    if (jb.nact[t] == nullptr || jb.out[t] == nullptr) vk_ok = false;
                if (vk_ok && nvk < kMaxWindowEntries) {
                    vk_job[nvk++] = j;
                    vk_pairs_total += jb.nt;
                } else if (nfb < kMaxWindowEntries) {
                    fb_job[nfb++] = j;
                }
            }
            if (nvk > 0 && (nvk < vk_min_k || vk_pairs_total < vk_min_pairs)) {
                // Below threshold: route small misses straight to CPU AVX-512 (avoid 48 us iGPU queue_delay).
                for (int k = 0; k < nvk && nfb < kMaxWindowEntries; ++k) {
                    fb_job[nfb++] = vk_job[k];
                }
                nvk = 0;
            } else {
                for (int k = 0; k < nvk; ++k) {
                    basalt::vk_bridge::note_vk_job_nt(d.jobs_multi[(size_t) vk_job[k]].nt);
                }
            }
            const uint32_t tail_off = (uint32_t) (fmt.bytes - fmt.tail);
            bool fb_ran = false;
            int i = 0;
            while (i < nvk) {
                const int n = std::min(basalt::vk_bridge::VkBridge::kRingSlots, nvk - i);
                VkBatchJob bj[basalt::vk_bridge::VkBridge::kRingSlots];
                uint64_t batch_pairs = 0;
                for (int k = 0; k < n; ++k) {
                    const ExpertJobMulti& jb = d.jobs_multi[(size_t) vk_job[i + k]];
                    VkBatchJob job{};
                    job.slot = k;
                    job.expert_blob = jb.blob;
                    job.expert_bytes = (size_t) fmt.bytes;
                    job.n_embd = (uint32_t) fmt.n_embd;
                    job.n_ff = (uint32_t) fmt.n_ff;
                    job.up_off_bytes = (uint32_t) fmt.up_off;
                    job.down_off_bytes = (uint32_t) fmt.down_off;
                    job.tail_off_bytes = tail_off;
                    job.nt = jb.nt;
                    for (int t = 0; t < jb.nt; ++t) {
                        job.q8_0_act[t] = jb.nact[t];
                        job.out[t] = jb.out[t];
                    }
                    bj[k] = job;
                    batch_pairs += (uint64_t) jb.nt;
                }
                const bool sub_ok = vk_bridge.submit_expert_2pass_batch(n, bj, derr);
                if (sub_ok && !fb_ran && nfb > 0) {
                    fb_ran = true;
                    for (int k = 0; k < nfb; ++k) {
                        g_cpu_fallbacks.fetch_add(1, std::memory_order_relaxed);
                        d.pool->run_split_multi_native(fmt, const_cast<ExpertJobMulti*>(&d.jobs_multi[(size_t) fb_job[k]]),
                                                       1, !d.prompt);
                    }
                }
                if (sub_ok &&
                    vk_bridge.wait_expert_2pass_batch(n, bj, (uint32_t) fmt.n_embd, derr)) {
                    g_vk_dispatches.fetch_add(batch_pairs, std::memory_order_relaxed);
                } else {
                    g_cpu_fallbacks.fetch_add(batch_pairs, std::memory_order_relaxed);
                    for (int k = 0; k < n; ++k) {
                        ExpertJobMulti& fj = d.jobs_multi[(size_t) vk_job[i + k]];
                        d.pool->run_split_multi_native(fmt, &fj, 1, !d.prompt);
                    }
                }
                i += n;
            }
            if (!fb_ran) {
                for (int k = 0; k < nfb; ++k) {
                    g_cpu_fallbacks.fetch_add(1, std::memory_order_relaxed);
                    d.pool->run_split_multi_native(fmt, const_cast<ExpertJobMulti*>(&d.jobs_multi[(size_t) fb_job[k]]),
                                                   1, !d.prompt);
                }
            }
            basalt_vk_write_stats((unsigned long long) g_vk_dispatches.load(std::memory_order_relaxed),
                                  (unsigned long long) g_cpu_fallbacks.load(std::memory_order_relaxed));
            goto after_pool_run;
        }
        g_cpu_fallbacks.fetch_add((uint64_t) njobs, std::memory_order_relaxed);
    }
#endif
    // the pool takes at most kMaxSplitMulti jobs a batch
    for (int j0 = 0; j0 < njobs; j0 += ExpertPool::kMaxSplitMulti)
        d.pool->run_split_multi_native(lay.fmt[(size_t) d.layers], d.jobs_multi.data() + j0,
                                       std::min(ExpertPool::kMaxSplitMulti, njobs - j0), !d.prompt);
#if defined(BASALT_VULKAN_OFFLOAD) || defined(BASALT_HIP_OFFLOAD)
after_pool_run:
#endif
    if (peer_ok && !ext) {         // multi-GPU: the second GPU's rows, into the same mapped rows
        std::string perr;
        if (!d.peer->finish(out, perr)) {
            basalt::log::error("basalt", "%s (layer %lld)", perr.c_str(), (long long) d.layers);
            d.failed = true;
            d.fail = "the peer GPU's experts failed";
            d.fail_layer = d.layers;
            return;
        }
    }
    const auto c4 = std::chrono::steady_clock::now();
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    d.ms_plan += ms(c0, c1);
    d.ms_actq += ms(c1, c2);
    d.ms_jobs += ms(c2, c3);
    d.ms_run += ms(c3, c4);
    if (njobs > 0 && n_tok > 12 && !d.fixed_costs) d.cpu_us_expert += 0.02 * (1e3 * ms(c3, c4) / (double) njobs - d.cpu_us_expert);   // (what the pool took a job: a wide window's)
    d.multi_misses += njobs;
    ++d.layers;
    d.experts += n_tok * k;
}

void expert_hit_run(void* user, void* stream, HitPhase phase, const int32_t* ids, int64_t k) {
    ExpertDispatch& d = *(ExpertDispatch*) user;
    if (d.failed) return;
    cudaStream_t cs = (cudaStream_t) stream;

    if (phase == HitPhase::Launch) {
        d.decided = false;
        d.hit_pending = false;
        if (!d.hits_ready() || ids == nullptr || k <= 0) return;
        if ((int64_t) d.is_hit.size() < k) d.is_hit.resize((size_t) k);

        // ================================ THE DECISION, ONCE, ON THIS LAYER'S IDS ================================
        //
        // Every routed expert is asked of the cache.  Resident -> the GPU computes it.  Not resident -> it is
        // admitted and filled if there is room (which makes it a hit on THIS call, because the fill and the
        // kernel are on one stream in that order), and otherwise it stays a miss for the CPU.
        d.n_hits = 0;
        for (int64_t i = 0; i < k; ++i) {
            const int64_t e = ids[i];
            d.is_hit[(size_t) i] = 0;
            if (e < 0 || e >= d.n_expert) continue;   // out of range: the pool refuses it, with a message
            int32_t slot = d.cache->slot_of(d.layers, e);
            if (slot == kNotResident) {
                const int32_t cand = d.cache->admit(d.layers, e);
                if (cand == kNotResident) {
                    ++d.cache_refused;
                    continue;
                }
                // `blob` is asked ONLY for an expert about to be filled, so the source's read counter stays a
                // count of distinct experts moved rather than of looks.
                const uint8_t* b = d.src->blob(d.layers, e);
                std::string ferr;
                if (b == nullptr || !d.cache->fill_slot(cand, b, cs, ferr, (int64_t) basalt::kernels::cpu::expert_layout().blob_size(d.layers, e))) {
                    d.failed = true;
                    d.fail = "the expert cache could not fill a slot";
                    d.fail_layer = d.layers;
                    d.fail_expert = e;
                    return;
                }
                ++d.cache_admitted;
                slot = cand;
            } else {
                ++d.cache_hits;
            }
            d.is_hit[(size_t) i] = 1;
            d.h_slot[(size_t) d.n_hits] = slot;
            d.h_dst[(size_t) d.n_hits] = (int32_t) i;
            ++d.n_hits;
        }
        d.decided = true;
        if (d.n_hits <= 0) return;   // nothing resident yet: no GPU work, and nothing for `Combine` to add

        const size_t list_bytes = (size_t) d.n_hits * sizeof(int32_t);
        // `hit_out` is ZEROED rather than overwritten: the kernel writes only the rows this layer's hits own,
        // so a row that was a hit last layer and a miss this one would still hold last layer's expert and
        // `add_inplace` would sum it in.  Finite, plausible, wrong.
        if (cudaMemsetAsync(d.hit_out, 0, (size_t) d.parts_elems * sizeof(float), cs) != cudaSuccess ||
            cudaMemcpyAsync(d.d_slot, d.h_slot.data(), list_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
            cudaMemcpyAsync(d.d_dst, d.h_dst.data(), list_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
            d.hit_fail = "the hit list could not be staged";
            d.failed = true;
            d.fail = d.hit_fail;
            return;
        }
        // The activation is quantized HERE rather than reused from `s.moe.x_q8_0`, which `post[l-1]` wrote from
        // the PREVIOUS layer's `mixed`.  `pre[l]` has since overwritten `mixed`, so that buffer is a layer stale
        // - and a stale activation produces a perfectly finite expert for the wrong input.
        // **THE SCALED QUANTIZER, SO A HIT REPRODUCES A MISS.**  The CPU pool quantizes this same
        // activation with `act_quant_q8_1` and multiplies by the fp32 `ActQ::scale`; `quantize_q8_0` writes
        // an fp16 `d` instead, which differs by up to 2^-11 relative per chunk.  `quantize_q8_0_scaled` adopts
        // the CPU's rule and scale, and the kernel takes the fp32 array.  Falling back to fp16 `d` would
        // reintroduce the divergence, so the scales are required here rather than optional.
        if (d.x_q8_0_hit_scale == nullptr) {
            d.failed = true;
            d.fail = "the hit path has no fp32 activation scales";
            return;
        }
        // the layer's width: its activation row, the q8_0 blocks and the scales are sized by it (token_path.cpp)
        basalt::kernels::quantize_q8_0_scaled(d.mixed, d.x_q8_0_hit, d.x_q8_0_hit_scale,
                                              (int64_t) basalt::kernels::cpu::expert_layout().fmt[(size_t) d.layers].n_embd, cs);
        basalt::kernels::moe_hit_grouped_s2(d.cache_base, d.d_slot, d.d_dst, d.n_hits, d.cache_blob,
                d.x_q8_0_hit, d.hit_scratch, d.hit_out, cs, d.x_q8_0_hit_scale);
        d.hit_pending = true;
        if (d.hit_done != nullptr) {
            cudaEventRecord((cudaEvent_t) d.hit_done, cs);
            // ONE driver entry here: if the work was waiting for the host to enter the driver, this is what lets it
            // start while the pool runs.
            (void) cudaEventQuery((cudaEvent_t) d.hit_done);
        }
        return;
    }

    // Combine: `parts += hit_out`, stream-ordered after the misses were copied into `parts`.
    if (!d.hit_pending) return;
    d.hit_pending = false;
    // Did the GPU get the hit work done while the CPU was in the pool?  This query is itself a driver entry,
    // so it is the LAST chance to observe a late start: a NOT-READY here means the work had not finished by the
    // time the pool returned, and with no poke in front of it that can only be because it began after.
    if (d.hit_done != nullptr) {
        if (cudaEventQuery((cudaEvent_t) d.hit_done) == cudaSuccess) ++d.hit_ready;
        else ++d.hit_late;
    }
    basalt::kernels::add_inplace(d.parts_out, d.hit_out, d.parts_elems, cs);
}

// ================================ THE RESIDENT ARENA ================================

}  // namespace basalt::core
