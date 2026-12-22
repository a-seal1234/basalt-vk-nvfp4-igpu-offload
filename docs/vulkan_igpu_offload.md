# Basalt `vulkan-igpu-offload` — Design, Benchmarks & Roadmap

> Public fork of `jesdga95/basalt` (MIT, C++/CMake, upstream base `0eabb87632`) adding a **zero-copy Vulkan NVFP4 Bridge Kernel** to offload overflow MoE experts from CPU RAM onto an **AMD Radeon 760M iGPU (RADV / Mesa)** alongside an **NVIDIA RTX 5060 Ti 16GB (CUDA 13.5)**. Branch HEAD: `a94077e14`.

**Primary goal:** **Hardware Isolation** (reclaim CPU cores for parallel compile/test/browser/Electron/Hyprland) — *not* chasing peak `tok/s` at any cost.

---

## 1. Current Verified State

- **Branch:** `vulkan-igpu-offload` (HEAD `a94077e14`; `main` untouched)
- **Checkpoints:**
  - `0eabb87632` — Upstream `basalt 0.10.0` baseline
  - `6c28bcdf0` — Sync 2-pass NVFP4 + startup zero-copy `ram_[l]` + `BASALT_VK_NO_SPIN` env (later superseded, see §6.9)
  - `324f20eb3` — Race-free async `submit`/`wait` split + `bench/monitor_hw.py`
  - `8d65e255e` — `N=8` ring buffer with strict `if (!found_layer) return false;` zero-copy guard
  - `fe6d5c2d7` — `1 <= nt <= 8` ring routing
  - `e720eb841` / `acb6548f6` — Live `std::atomic` runtime toggles (`/tmp/basalt_vk_config`), `pool.cpp` live `basalt_get_vk_no_spin()`, and live `/tmp/basalt_vk_stats.log`; `acb6548f6` replaces the `BASALT_VK_NO_SPIN` env with the live `no_spin` key
  - `fe7f6e956` — Added `BASALT_VULKAN_OFFLOAD=1` to `expert_source_complement.cpp` & `expert_tier_ram.cpp` (first *true* `basalt serve` Vulkan offload, `vk_dispatches > 0`)
  - `cf82bd9e4` — Batched per-layer submits (`submit_expert_2pass_batch` / `wait_expert_2pass_batch`, `35 → 95 tok/s`, **`2.7×`**)
  - `339576289` — **Native Vulkan GTT arena backing (`complement_arena_`, `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`, type 5)** eliminating `amdgpu` `userptr` ioctl tax (`2,759 → 11.9 µs` microbench / `56.0 µs` live, **`95 → 220.5 tok/s`**, **`99.72%` offload**, **`5.44 / 6` CPU cores free**)
  - **`a94077e14` (HEAD)** — **Dynamic GTT budget:** the fixed `13 GiB` guard is replaced by `min(gtt_free − 1 GiB, MemAvailable − ram_reserve)` (§3.1)
- **Runtime Hot-Switch Control File:** `/tmp/basalt_vk_config` (`offload=0|1`, `max_nt=1..8`, `no_spin=0|1|50`) switches live inside a running `basalt serve` process with zero model reload (200 ms mtime watcher; a file present at startup is read on the first tick). `BASALT_VK_NO_GTT=1` toggles back to the `userptr` path for A/B testing. **The old `BASALT_VK_NO_SPIN` env var is no longer read** — use the `no_spin` key (§6.9).
- **Live Stats & Diagnostics:** `/tmp/basalt_vk_stats.log` (`vk_submits`, `vk_dispatches`, `avg_batch_k`, `avg_prep/submit/wait/copy_us`, `offload_pct`) and `/tmp/basalt_vk_diag.log` — including one `gtt_guard req=… gtt_free=… ram_avail=… ram_reserve=… budget=… allow=…` line per arena request from the dynamic budget; never rely on `std::atexit` under `basalt serve`.

### Recommended Daily-Driver Launch
```bash
printf 'no_spin=0\n' > /tmp/basalt_vk_config   # live toggles: offload=0|1, no_spin=0|1|50, max_nt=1..8
basalt/bin/basalt serve \
  --model /media/DATA/model/qwen4/Qwen4-35B-A3B-NVFP4.basalt \
  --kv-pool on --kv nvfp4 --drafter mtp --max-running 4 \
  --ram-reserve-mib 4096 --vram-reserve-mib 384 --gpu 0 \
  --host-backend vulkan
```
- Add `--resident-budget-gib 7` for the verified matched configuration (**`261.5 tok/s`**, §4).
- `--host-backend vulkan` enables runtime offload at startup (`flags.cpp` → `set_vk_offload_enabled`); `/tmp/basalt_vk_config` can toggle it live afterwards.
- **Default `7.7 GiB` complement arena** fits the dynamic GTT budget on this machine and uses **native Vulkan GTT** automatically.
- **`14.8 GiB` arenas (`--max-context 262144`)** still exceed the GTT-side cap (`gtt_free − 1 GiB ≈ 14 GiB < 14.8 GiB`) and fall back to the `userptr` allocator (`BASALT_VK_NO_GTT=1` forces this path); the `ttm.pages_limit` plan is in §7.

---

## 2. Verified Hardware & Driver Environment

| Component | Spec / Driver |
|---|---|
| **OS / Compositor** | CachyOS (Linux, Wayland / Hyprland) |
| **CPU + iGPU** | AMD Ryzen 5 8600G (6 cores) + `AMD Radeon 760M Graphics (RADV PHOENIX)` (`/dev/dri/renderD129`, `Mesa 26.3.2-arch3.2`, Vulkan `1.4.363`) |
| **dGPU** | `NVIDIA GeForce RTX 5060 Ti 16GB` (`PCIe Gen4 x8`, Driver `620.85.02`, CUDA `13.5`) |
| **RAM** | 32 GB DDR5 (~29–30 GiB usable) |
| **Model** | `Qwen4-35B-A3B-NVFP4.basalt` (`7.7 GiB` default complement / `14.80 GiB` @ `262K`) |

### Confirmed RADV Capabilities & Limits (`vulkaninfo` / `submit_lat.cpp`)
- **Native Vulkan GTT ceiling:** `mem_info_gtt_total = 16,088,760,320 B` (**`14.99 GiB`** shared pool). Heap 0 exposes `5.33 GiB` budget window (`HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`, type 5) and oversubscribes cleanly; a single `8 GiB` allocation succeeded.
- `maxMemoryAllocationSize`: `0xfffffffc` (~4 GiB) in `Vulkan13Properties`, `0xffffffffffffffff` in `Vulkan12Properties`.
- `maxStorageBufferRange = 4,294,967,295` (~4 GiB - 1) → `1 GiB` `VkBuffer` sub-bindings over the shared `VkDeviceMemory` GTT allocation.
- `VK_EXT_external_memory_host` (rev 1), `minImportedHostPointerAlignment = 0x1000` (4,096 bytes) — kept as fallback for arenas above the dynamic GTT budget.
- `shaderIntegerDotProduct = true` (`GL_EXT_integer_dot_product`, `dotPacked4x8EXT` → `OpSDotKHR` / `v_dot4_i32_i8`).
- `subgroupSizeControl = true`, **default `subgroupSize = 64`** → pipeline MUST lock `requiredSubgroupSize = 32` via `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`.
- **Dedicated Async Compute Queue:** Queue family 1 (`COMPUTE | TRANSFER | SPARSE_BINDING`, no `GRAPHICS_BIT`, 4 queues), `timestampValidBits = 64`.

---

## 3. Architecture (`a94077e14`)

### 3.1 Dynamic GTT Budget (`a94077e14`, `compute_dynamic_gtt_budget()` in `vk_bridge/vk_bridge.cpp`)

```
budget = min(gtt_free − 1 GiB,  MemAvailable − ram_reserve)
```

- `gtt_free` = `max` over `/sys/class/drm/card{0..7}/device/` of `mem_info_gtt_total − mem_info_gtt_used`.
- `MemAvailable` from `/proc/meminfo`; `ram_reserve` defaults to `4 GiB`, override with `BASALT_RAM_RESERVE_MIB`.
- Fallback `13 GiB` **only** if sysfs/procfs is unreadable; `BASALT_VK_NO_GTT=1` skips GTT entirely (A/B `userptr` path).
- Every arena request logs `gtt_guard req=… gtt_free=… ram_avail=… ram_reserve=… budget=… allow=…` to `/tmp/basalt_vk_diag.log` — check `allow=` before blaming shaders (§6.10).
- On this 32 GB machine the **GTT side binds** (`gtt_free − 1 GiB ≈ 14 GiB`), so the default `7.7 GiB` arena goes native while `14.8 GiB` (@ `262K`) still falls back to `userptr`.

### 3.2 Native Vulkan GTT Arena (`complement_arena_`, `+0` extra DDR5)

- `global_vk_bridge()` singleton shares one Vulkan device between engine and allocator.
- `alloc_gtt_arena` allocates one `VkDeviceMemory` (type 5 `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`, within the §3.1 budget, `+64 MiB` binding slack, shifted `+1` page from base because decode reads a few bytes before base pointer) and maps it once via `vkMapMemory`.
- Each `1 GiB` chunk `VkBuffer` binds directly at its offset over the shared GTT allocation — **zero `HOST_POINTER` / `userptr` validation in `amdgpu` CS ioctl**.
- All five teardown paths (`release_complement`, `close`, `unregister`, `unpin`, plan-failure release) are GTT-aware.

### 3.3 Batched 2-Pass `block_nvfp4` Pipeline (`renderD129`, Wave32 async compute)

- `block_nvfp4` = **36 bytes** for 64 weights (`d[4]` 7-bit `UE4M3` scales + `qs[32]` `E2M1` nibbles, `ggml` 8-byte lane interleave), paired with `block_q8_0` activations via `dotPacked4x8EXT` (`v_dot4_i32_i8`).
- `submit_expert_2pass_batch` / `wait_expert_2pass_batch`: all eligible `K` jobs' Pass 1 `nvfp4_gate_up_swiglu.comp` → **one** `vkCmdPipelineBarrier` → all `K` jobs' Pass 2 `nvfp4_down.comp` → **one `vkQueueSubmit`** → one `vkWaitForFences`.

### 3.4 Live Atomic Worker Sleep (`pool.cpp`)

- Reads `basalt_get_vk_no_spin()` dynamically every park poll: default `-1` = pool's `spin_before_sleep_` (upstream busy-wait), `0` = immediate `sleep_cv_.wait(...)`, `>0` = hybrid spin for that many µs. Set live via `/tmp/basalt_vk_config` (`no_spin=…`), never one-time `std::getenv`.

---

## 4. Verified Benchmark Summary

### Root-Cause Microbenchmarks
| Test | Result |
|---|---|
| `bench/nvfp4_vk_bench` (`--fence`, `M=2048, K=2048`) | `35.43 GB/s`, `532.77 us` GPU / `745.62 us` wall, **`14.21%` CPU** (1 core), `cosine = 1.000000` vs INT8 |
| `test_nvfp4_ggml` / `test_nvfp4_2pass` | `max_abs = 0.000157` / `0.021069`, **`cosine = 1.000000`** |
| `submit_lat.cpp` (**8 GiB `HOST_POINTER` userptr**) | `avg_submit_us = 2,759.09 us`, `avg_wait_us = 76.86 us` |
| `submit_lat.cpp` (**8 GiB native Vulkan GTT**) | **`avg_submit_us = 11.92 us`** (**`232×` faster**), `avg_wait_us = 43.00 us` |

### `basalt serve` 4-Slot HTTP Progression (`4 × 512` tok, MTP ON, `--vram-reserve-mib 384`, REAL Offload)
| Stage / Mode | Agg `tok/s` | `vk_submits` | `avg_batch_k` | `avg_submit_us` | `avg_wait_us` | `Offload%` | `%CPU` (avg / peak) | Cores Free (`/6`) | `%iGPU` (avg / peak) | `MaxRSS MiB` |
|---|---|---|---|---|---|---|---|---|---|---|
| **Unbatched `userptr`** (`fe7f6e956`) | `~35` | `~18,941` | `1.0` | `2,699.95 us` | `76.46 us` | `96.2%` | — | — | — | — |
| **Batched `userptr`** (`cf82bd9e4`) | `~95` (**`2.7×`**) | `4,875` | `2.27` | `2,760.9 us` | `415.6 us` | `91.4%` | `85.5%` | `5.15` | `7.4%` | — |
| **Native GTT `vk_nt8_s50`** (`339576289`) | **`184.5`** (`45.2–46.7`/slot) | `5,431` | `3.31` | **`66.8 us`** | `533.2 us` | **`99.65%`** | **`72.0%` / `87.5%`** | **`5.28`** | **`17.1%` / `20.0%`** | `4,570` |
| **Native GTT `vk_nt8_s1`** (`339576289`) | **`220.5`** (`53.9–56.6`/slot, **`6.3×`**) | `5,400` | `3.19` | **`56.0 us`** | `485.1 us` | **`99.72%`** | **`56.3%` / `242.9%`** | **`5.44`** | **`8.0%` / `43.0%`** | `4,615` |
| **Matched `--resident-budget-gib 7`** (`339576289`) | **`261.5`** | — | — | — | **`408.0 us`** | — | — | — | — | — |
| **`cpu_spin`** (`0, 8, 0`) | `330.4` (`79.4–89.5`/slot) | — | — | — | — | `0%` | `170.4%` / `606.1%` | `4.30` | `1.0%` / `1.0%` | `12,321` |

- **Exactness Check (`1-slot` HTML/CSS/JS, `temp=0`, `max_tokens=1536`, `--reproducible`):** `diff -u /tmp/out_vk_gtt.html /tmp/out_vk_uptr.html` → **`EXIT=0` (byte-identical)**.
- *Note on earlier pre-`fe7f6e956` `basalt serve` numbers (`221.4` HTML / `260–302` 4-slot):* Those runs occurred before `BASALT_VULKAN_OFFLOAD=1` was defined on `expert_source_complement.cpp`, so they had **`vk_dispatches == 0`**. The table above supersedes them with verified live offload.
- *CLI `64K` long-context verified reference (`ExpertTier::ram_[l]`, `6c28bcdf0` / `324f20eb3` / `8d65e255e`):* `389.62` vs `431.94 tok/s` (**`90.2%`**), `vk_dispatches = 6,224–8,206`, `138.4%` CPU (`4.62 / 6` cores free).

---

## 5. Tested Negative Results (do not retry blindly)

Qualitative outcomes from experiments run during development; none of these ships.

| Attempt | Outcome | Why it lost |
|---|---|---|
| **Dual async queues** (gate-up ∥ down in flight simultaneously) | **L2 thrashing** | The two concurrent queues evict each other from the iGPU's L2; the serialized single-queue batch (one barrier, one submit — §3.3) wins |
| **LDS-cached activations with extra barriers** | **Regression** | Barrier + LDS staging overhead exceeds the savings at `nt ≤ 8`; the simple 2-pass flow stays |
| **3-pass INT8 pipeline** (`dotPacked4x8EXT` in Pass 2 via a `q8_0` requant epilogue in Pass 1) | **Pass 2 bandwidth wall** | Pass 2 becomes DDR5-read-bound; the requant complexity is not justified at the current read rate (§7 keeps coalesced-load bandwidth work as the lever) |

---

## 6. Key Gotchas Discovered (Do Not Repeat)

1. **`amdgpu` `userptr` CS ioctl scales super-linearly:** `144 MiB` (`32K` pages) → `0.19 ms`, `7.7 GiB` (`~2M` pages) → `2.70 ms`, `14.8 GiB` (`~3.6M` pages) → `13.0 ms` per `vkQueueSubmit`. **Fix:** Native Vulkan GTT (`HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`) drops submit latency **`2,759 → 11.9 µs` (`232×`)**.
2. **`BASALT_VULKAN_OFFLOAD=1` missing from tier translation units:** Before `fe7f6e956`, `expert_source_complement.cpp` and `expert_tier_ram.cpp` compiled out their span-registration hooks, silently causing `vk_dispatches = 0` (`100%` CPU fallback) under `basalt serve`. Always verify `offload_pct` via `/tmp/basalt_vk_stats.log`.
3. **Decode reads a few bytes before `complement_arena_` base pointer:** Exact-size GTT mapping segfaulted until shifted `+1` page in (`+64 MiB` binding slack).
4. **RADV defaults to Wave64:** Must explicitly set `requiredSubgroupSize = 32`.
5. **6-core `ExpertPool` busy-wait spinlock:** Always use live atomic `basalt_get_vk_no_spin()` (`pool.cpp`), never one-time `std::getenv`.
6. **GTT pages are not `mlock`ed:** Under extreme RAM pressure they can swap (`--ram-reserve-mib` protects against this).
7. **Exactness invariant:** Plain CPU-vs-VK greedy output can diverge (FP32 accumulation order + timing-dependent adaptive-tier placement without `--reproducible`). The valid memory-path invariant is **`GTT == userptr` with `--reproducible` (`EXIT=0`)**.
8. **Benchmark wrapper pipe deadlock:** Always redirect stdout/stderr to `/tmp/*.log` and use `timeout` (never unread `subprocess.PIPE`).
9. **`BASALT_VK_NO_SPIN` env is dead:** Added in `6c28bcdf0`, removed in `acb6548f6` — setting it today is a **no-op**. Spin control lives in `/tmp/basalt_vk_config` (`no_spin=0|1|50`, live).
10. **The dynamic GTT budget binds on the GTT side, not RAM:** On this 32 GB machine `MemAvailable − 4 GiB ≈ 25 GiB` never binds before `gtt_free − 1 GiB ≈ 14 GiB`, so a `14.8 GiB` arena falls back to `userptr` even with plenty of free RAM. Read the `allow=` line in `/tmp/basalt_vk_diag.log` before debugging anything else.

---

## 7. Next Ideas & Future Roadmap

### Tier 1 — Immediate High-ROI (Close `220.5 → 300+ tok/s`)
- **Double-Buffered Batches (`slots 0–3` vs `4–7`):** Submit batch `n+1` while batch `n` executes on Radeon 760M to hide the `485–533 us` real GPU fence wait (~`5,400 × 485 us ≈ 2.6 s` serialized today).
- **Merge Same-Layer Batches Across Slots:** Raise `avg_batch_k` above `3.2–3.3` to amortize submit + barrier overhead further.

### Tier 2 — Shader & Large-Context Tuning
- **Coalesced `uvec2`/`uvec4` loads:** Push DDR5 read bandwidth from `35.43 GB/s` toward the APU dual-channel ceiling (`~55–68 GB/s`). (The LDS-cached variant of this idea regressed — §5.)
- **`262K` / `14.8 GiB` Native GTT Path via `ttm.pages_limit`:** Raise the TTM pool cap (`/sys/module/ttm/parameters/pages_limit`) so the GTT pool can host the full `14.8 GiB` arena natively instead of falling off the `13 ms` `userptr` ioctl cliff; fallback plan is hybrid GTT (`~14 GiB`) + small `userptr` overflow. The dynamic budget (§3.1) already adapts automatically once `gtt_free` grows.

### Tier 3 — Capacity & Advanced MoE Ideas
- **Aggressive VRAM Expert Shedding (KV Expansion):** Sweep higher `--vram-reserve-mib` once double-buffering lands to expand `RTX 5060 Ti` KV cache for more concurrent slots at `$0` hardware cost.
- **Lookahead Prefetch (`layer l+1`)** (lossless) or **Cache-Aware Soft Router Bias**.

### Tier 4 — Future Discrete AMD Vault Mode (`DEVICE_LOCAL` VRAM)
- Add `--vk-device <renderMinor>` + startup `vkCmdCopyBuffer` mode (~150–250 LOC in `vk_bridge/`).
- Lets any **AMD RDNA 2/3/4 dGPU** (e.g. `RX 6800 16GB` at `512 GB/s` GDDR6, `v_dot4_i32_i8` compatible) store **all `14.8 GiB` overflow NVFP4 experts** in its own VRAM — only `~10 KB`/token crosses PCIe (even PCIe Gen 3 x1 works for decode!), freeing **`RTX 5060 Ti 16GB`** for massive KV caches. Note this mode *does* duplicate the experts into VRAM — the iGPU GTT path (§3.2) stays zero-duplicate.