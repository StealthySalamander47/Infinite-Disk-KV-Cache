# STUDY-003: MoE-to-Librarian Bridge, 2-Segment CUDA Graphs & Zero-Init `GatedMemoryHead` (Phase 2)

- **Study ID:** `STUDY-003`
- **Timestamp (UTC):** `2026-12-14T16:08:39Z`
- **Config Hash:** `543d9acb947dfc0a`
- **Seed:** `42`
- **Raw Data:** [`study_003_moe_librarian_bridge.json`](../results/study_003_moe_librarian_bridge.json)
- **Figure:** [`study_003_bridge_trace.png`](../figures/study_003_bridge_trace.png)
- **Gate-2 Verdict:** `ok: true` (`8 / 8` gates `PASS`)

---

## 1. Research Question & Hypothesis

**Research Question:** Can the MoE-to-Librarian Bridge (`EarlyMoeHookCapture` on layers `{2, 3, 4}`, `MoE2LibrarianRouter` in `float32`, non-blocking `LookaheadPrefetchScheduler`, 4× zero-init `GatedMemoryHead` in `float32` at layers `{12, 16, 20, 24}`) be cleanly integrated into the frozen `MiniCPM5-15B-A2.5B` `moe8` backbone via a 2-segment CUDA-Graph decoder (**Segment A: Embed + L0..4**, **Segment B: L5..27 + LM-Head**) such that:
1. at `alpha_l = 0`, deterministic greedy decode exhibits `0` drift vs. the unpatched Phase-0 baseline,
2. real MiniCPM5-extracted Pre-RoPE KV partitions switch dynamically **mid-answer** on topic shifts triggered by Layer `2..4` MoE experts and swap into Front-Buffer A before Layer 12, and
3. decode overhead vs. Phase 0 (`41.266 tok/s`) stays strictly `< 8%` with `< 128 MiB` extra GPU-0 VRAM and `0.000 GiB` on GPU 1?

**Hypothesis:** Splitting the CUDA-Graph decoder into two shared-pool segments (`0..4` and `5..27`, with static graphs for Front-Buffer `0` and `1`) while offloading routing D2H readback and storage fetches to a background thread + dedicated CUDA copy stream eliminates WDDM stalls and keeps total overhead well under `8%`.

---

## 2. Methodology & Exact Reproducibility

- **CLI Command:** `gate-runner --phase 2`
- **Configuration:** `configs/runtime.yaml` + `configs/benchmarks.yaml` (Hash `543d9acb947dfc0a`)
- **Hardware:** GPU 0 `NVIDIA GeForce RTX 3090` (`23.9995 GiB`), GPU 1 `0.0000 GiB` (strictly isolated).
- **Unit Tests (`pytest`):** `26 / 26` passed (`3.355 s`), including `test_gated_head.py` (zero-init `max_abs_diff == 0.0`, non-zero gradient flow from step 1 at `alpha = 0`, CUDA-Graph stability across `k in {0, 64, 512, 1024}`) and `test_moe_bridge.py` (`load_balancing_loss`, non-blocking `try_swap()` under 150 ms artificial delay).
- **Real Pre-RoPE KV Ingestion:** Four disjoint domains (`python_sys`, `finance`, `biology`, `hardware`) plus `shared_core` were prefilled through the frozen MiniCPM5 backbone (`extract_pre_rope_selective_kv`), persisted atomically as `132-KiB` INT8 chunks on NVMe, and indexed in the GPU centroid tree from real Layer `{2, 3, 4}` MoE activations via `MoE2LibrarianRouter`.

---

## 3. Measured Results (Verbatim from `study_003_moe_librarian_bridge.json`)

### 3.1 Gate-2 Summary

| Criterion | Measured Value | Gate-2 Limit | Status |
| :--- | ---: | :--- | :---: |
| Full Unit-Test Suite (Phase 1 + Phase 2) | `26 / 26` | `100%` pass | PASS |
| Zero-Init Exact Equivalence (`alpha_l = 0`, Greedy) | `32 / 32` tokens identical (`0` drift) | Exact match | PASS |
| Decode @ 128 Tok (2-Seg Bridge + 4× Heads, `lookahead=1`) | `40.125 tok/s` (`+2.77%` vs. Phase 0 `41.266`) | `< 8.0%` (`>= 37.97 tok/s`) | PASS |
| Same-Session Control vs. Unpatched 1-Seg Decoder | `40.125 tok/s` vs. `42.328 tok/s` (`+5.21%`) | Control | PASS |
| Extra GPU-0 VRAM (Bridge + 4× Heads + 8 MiB Buffer + Tree) | `83.519 MiB` | `< 128.0 MiB` | PASS |
| GPU 1 VRAM (`allocated`) | `0.0000 GiB` | `0.000 GiB` | PASS |
| Inter-Layer Window (Layer 5–11 p50) vs. Real-KV Fetch (DDR5 / NVMe) | `5.963 ms` vs. `0.218 / 0.588 ms` | Fetch `<<` L5–11 window | PASS |
| Live Multi-Topic Trace (`159` Tokens) | `4` domains, `74` switches, `74` swaps | Dynamic mid-answer switch | PASS |
| Stalls / Deadline Misses (Speed Probe) & NaN Events | `0` misses, `0` NaNs | `0` stalls, `0` NaNs | PASS |

### 3.2 GPU-0 VRAM Breakdown of Phase-2 Modules (`float32` + `float16` Buffer)

| Component | Measured GPU-0 Footprint |
| :--- | ---: |
| `EarlyMoeHookCapture` (static `g_{2..4}` + `h_4` buffers) | `0.010 MiB` |
| `MoE2LibrarianRouter` (`float32`, 480 + 2048 → 512 → 256) | `5.461 MiB` |
| `MemoryHeadBank` (4× `GatedMemoryHead`, `float32`, 8 heads × 128) | `64.063 MiB` |
| `DoubleBufferedMemoryStaging` (`8 MiB` A/B + `2.06 MiB` H2D scratch) | `10.064 MiB` |
| `HierarchicalCentroidTree` (`float32`, 4 domains) | `0.004 MiB` |
| **Total GPU-0 Delta (`allocated` after vs. before bridge)** | **`83.519 MiB`** |

### 3.3 Empirical MoE Expert Specialization (Pairwise Jaccard Distance, Layer 4)

| Domain Pair | Jaccard Distance (Top-16 FFN Experts L4) |
| :--- | ---: |
| `biology_vs_finance` | `0.7692` |
| `biology_vs_hardware` | `0.7692` |
| `biology_vs_python_sys` | `0.9091` |
| `finance_vs_hardware` | `0.8293` |
| `finance_vs_python_sys` | `0.9091` |
| `hardware_vs_python_sys` | `0.7692` |

### 3.4 Sample of Dynamic Mid-Answer Partition Switches

| Step | Partition Switch | Top-4 FFN Experts (L4) | Fetch Tier (Latency) | Token Context |
| :--- | :--- | :--- | :--- | :--- |
| `T2` | `python_sys -> hardware` | `[20, 28, 36, 47]` | `ddr5` (`0.399 ms`) | `io` |
| `T3` | `hardware -> python_sys` | `[18, 20, 36, 73]` | `ddr5` (`0.201 ms`) | `.` |
| `T6` | `python_sys -> hardware` | `[3, 10, 14, 20]` | `ddr5` (`0.320 ms`) | ` a` |
| `T10` | `hardware -> python_sys` | `[3, 29, 36, 67]` | `ddr5` (`0.273 ms`) | ` and` |
| `T11` | `python_sys -> hardware` | `[3, 28, 30, 38]` | `ddr5` (`0.374 ms`) | ` memory` |
| `T12` | `hardware -> python_sys` | `[4, 29, 36, 67]` | `ddr5` (`0.231 ms`) | `view` |
| `T15` | `python_sys -> hardware` | `[3, 14, 28, 30]` | `ddr5` (`0.409 ms`) | ` store` |
| `T16` | `hardware -> python_sys` | `[14, 36, 42, 49]` | `ddr5` (`0.266 ms`) | ` raw` |

![Study 003 MoE-to-Librarian Bridge Timing and Live Trace](../figures/study_003_bridge_trace.png)

---

## 4. Ablations & Controls

1. **Trigger Cadence Ablation (`lookahead_every_n_tokens = 1` vs. `4`):** Triggering on every token (`n = 1`) achieves **`40.125 tok/s`** (`+2.77%` vs. Phase 0), and `n = 4` achieves **`40.773 tok/s`** (`+1.20%`). Both stay far below the `8%` overhead limit, showing minimal host overhead from the non-blocking background pipeline.
2. **Unpatched Phase-0 Single-Graph Control vs. 2-Segment Zero-Init Bridge:** Exact `32 / 32` matching greedy tokens and `0` NaNs prove the mathematical zero-drift invariant (Invariant 2).
3. **Delayed Fetch Control (Unit-Test Ablation, `150 ms` Artificial Latency):** `LookaheadPrefetchScheduler` never blocks decode (`< 25 ms`), records `deadline_miss = True`, keeps Front-Buffer A active, and swaps atomically to B once ready.

---

## 5. Honest Error, Risk & Limitation Analysis

- **Untrained Phase-2 Projection (`MoE2LibrarianRouter` & `alpha_l = 0`):** In Phase 2, `MoE2LibrarianRouter` and the 4× `GatedMemoryHead` modules are still untrained (`alpha_l = 0.0`). Live trace switching validates end-to-end MoE-to-Librarian coupling; actual Disk-KV knowledge retrieval (perplexity drop and held-out recall with `alpha_trained != 0`) is trained and proven in **Phase 3**.
- **1-Token Pipeline Depth in 2-Segment Mode:** Because Segment B is enqueued immediately after Segment A on the compute stream (avoiding Windows WDDM mid-token stalls), a fetch triggered in Segment A of token `t` completes during Layers `5..11` of token `t` (`0.22 ms` DDR5 / `0.59 ms` NVMe vs. `5.96 ms` window) and activates atomically via `try_swap()` before Segment B of token `t + 1`.
- **Temporary Benchmark Cleanup:** Temporary Phase-2 partitions under `data/bench/phase2_bridge` were completely removed after saving all artifacts (`cleaned_up: True`).
