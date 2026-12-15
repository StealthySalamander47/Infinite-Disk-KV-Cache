# STUDY-001: Frozen `moe8` Backbone Baseline, 2D-Tiled Prefill & Incremental Prefix Cache (Phase 0)

- **Study ID:** `STUDY-001`
- **Timestamp (UTC):** `2026-12-14T15:35:18Z`
- **Config Hash:** `30a942d11623c1e6`
- **Seed:** `42`
- **Raw Data:** [`study_001_backbone_baseline.json`](../results/study_001_backbone_baseline.json)
- **Gate-0 Verdict:** `ok: true` (`8 / 8` gates `PASS`)

---

## 1. Research Question & Hypothesis

**Research Question:** Can the clean-slate 3-tier Disk-KV backbone (`the frozen backbone runtime` for `MiniCPM5-15B-A2.5B` in hybrid `moe8`) load solely onto GPU 0 (RTX 3090, 24 GB) in `< 12 s`, keep GPU 1 strictly at `0.000 GiB`, sustain CUDA-Graph decode at `>= 40 tok/s` for short context (`128` tokens) and `>= 18 tok/s` for long context (`65k` tokens) with zero NaNs, and achieve a deterministically exact (Top-1 identical) speedup via incremental GPU/DDR5-LRU prefix caching at `24k` context with `0` bytes of extra GPU-0 VRAM?

**Hypothesis:** Direct safetensors streaming onto `cuda:0`, Q-scaled 2D-tiled online-softmax attention, shared-pool CUDA Graphs, and pinned DDR5 prefix LRU satisfy all Gate-0 criteria without WDDM spillover or numerical instability.

---

## 2. Methodology & Exact Reproducibility

- **CLI Command:** `gate-runner --phase 0`
- **Configuration:** `configs/runtime.yaml` + `configs/benchmarks.yaml` (Hash `30a942d11623c1e6`)
- **Hardware Snapshot:**
  - OS: `Windows-11-10.0.26200-SP0` | Python `3.14.5` | PyTorch `2.12.0+cu126` | CUDA `12.6` | Transformers `5.27.1`
  - GPU 0: `NVIDIA GeForce RTX 3090` (`23.9995 GiB` total)
  - GPU 1: `NVIDIA GeForce RTX 2080 Ti` (`21.9997 GiB` total)
  - Host RAM: `63.22 GiB` total (`41.09 GiB` available)
- **Measurement Protocol:**
  1. Direct loading of pre-quantized `moe8` shards from `models/MiniCPM5-15B-A2.5B/bnb/moe8` onto `cuda:0`; verify `all_frozen == true` and `gpu1_allocated_gb == 0.0`.
  2. Eager NaN sentinel (`Fp32NaNGuard`) across all `84` RMSNorm and MoE router modules.
  3. CUDA-Graph capture for standard buckets `[512, 2048, 8192, 32768, 65536]`, warmup, then pure decode throughput measurements at `128` tokens (`64` generated tokens) and `65,488` tokens (`32` generated tokens).
  4. Prefix-cache control experiment at `24,576` tokens (`24,512` prefix + `64` delta): Cold Baseline vs. GPU Hit vs. DDR5-LRU Swap Hit (after session switch) with exact Top-1 token comparison and GPU-0 VRAM delta check.

---

## 3. Measured Results (Verbatim from `study_001_backbone_baseline.json`)

### 3.1 Backbone Load & Hardware Isolation

| Metric | Measured Value | Gate-0 Limit | Status |
| :--- | ---: | :--- | :---: |
| Weight Load Time (`moe8` directly onto `cuda:0`) | `7.448 s` | `< 12.0 s` | PASS |
| GPU 0 VRAM After Load (`allocated / reserved`) | `15.3605 / 15.3652 GiB` | Single-GPU | PASS |
| GPU 1 VRAM After Load (`allocated`) | `0.0000 GiB` | `0.000 GiB` | PASS |
| Total Parameters / Frozen | `15,002,552,320` / `True` | `100% frozen` | PASS |
| INT8 MoE Layers / FP32 Router Gate Dtype | `27` / `torch.float32` | `27` / `float32` | PASS |
| CUDA-Graph Capture (`[512, 2048, 8192, 32768, 65536]`) | `0.689 s` | — | PASS |
| NaN / Inf Events (Sentinel + all decode logits) | `0` | `0` | PASS |

### 3.2 Decode Throughput Across Context Lengths

| Profile | Decode Throughput | Prefill Time | Decode Time | Gate-0 Limit | Status |
| :--- | ---: | ---: | ---: | :--- | :---: |
| Decode @ 128 Tok | `41.27 tok/s` | `335.8 ms` | `1526.7 ms` | `>= 40.0 tok/s` | PASS |
| Decode @ 65,488 Tok (65k Default) | `25.42 tok/s` | `246718.0 ms` | `1219.6 ms` | `>= 18.0 tok/s` | PASS |

### 3.3 Prefix-Cache Benchmark at 24,576 Tokens

| Path | Hit Type | Reused / Delta Tok | Prefill Latency | Speedup vs. Cold | Top-1 Token | Top-1 Exact |
| :--- | :---: | :---: | ---: | ---: | ---: | :---: |
| Cold Baseline (Cache Off) | `miss` | `0 / 24576` | `54033.12 ms` | `1.00×` | `242` | Baseline |
| GPU Hit (Same Session) | `gpu` | `24512 / 64` | `410.43 ms` | `131.65×` | `242` | `True` |
| DDR5-LRU Swap Hit (Post Session Switch) | `cpu` | `24512 / 64` | `517.26 ms` | `104.46×` | `242` | `True` |

- **Extra GPU-0 VRAM from Prefix Cache:** `0 Bytes` (`0` extra VRAM verified: `True`).
- **DDR5-LRU Footprint at 24k Session:** `672.00 MiB` (Pinned DDR5: `True`).

---

## 4. Ablations & Controls

1. **Cold vs. GPU Hit vs. DDR5-LRU Swap Hit (24k Context):** Direct comparison of uncached prefill (`54033.12 ms`) against GPU hit (`410.43 ms`, `131.65×`) and DDR5-LRU swap hit (`517.26 ms`, `104.46×`) demonstrates that both in-VRAM reuse and PCIe-4.0 pinned swaps eliminate nearly all prefill latency while producing the exact same greedy Top-1 token (`242`).
2. **Active-KV Context Scaling (`128` vs. `65k`):** The HBM2e bandwidth drop when scanning larger static active KV buffers quantitatively motivates why long-term memory must not reside unboundedly in the self-attention KV cache, but instead be injected selectively through 4-layer `GatedMemoryHead` cross-attention over a fixed `1,024`-token staging buffer.

---

## 5. Honest Error, Risk & Limitation Analysis

- **Windows WDDM & Background Desktop VRAM:** Regular Windows WDDM processes share GPU 0, which can tighten headroom under the `131k` active-KV option (`~19.15 GiB` model+KV); the default `65k` active-KV configuration (`1.75 GiB`) preserves `> 4 GiB` safety margin.
- **Cold-Load Dependence on OS Page Cache:** Repeated runs partially benefit from the Windows filesystem cache; a cold-boot load may be slightly slower while remaining far faster than CPU staging thanks to direct `safe_open(..., device=0)` streaming.
- **GQA SDPA Path:** PyTorch `mem_efficient_sdp` does not directly support the `32:2` GQA head ratio and falls back to `math` in eager mode; The 3-tier Disk-KV architecture's production prefill and decode paths bypass this completely with custom 2D-tiled online-softmax and zero-repeat GQA kernels.
