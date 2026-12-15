# Infinite-Disk-KV-Cache: MoE-Coupled Hierarchical 3-Tier Selective-Layer Disk-KV Memory for Frozen Sparse Language Models

**Author:** `StealthySalamander47` | **Date:** `December 15, 2026` | **License:** [Apache-2.0](../../LICENSE) | **PDF Edition:** [Infinite_Disk_KV_Cache_Report.pdf](Infinite_Disk_KV_Cache_Report.pdf) | **LaTeX Bundle:** [infinite_disk_kv_latex_bundle.zip](infinite_disk_kv_latex_bundle.zip)  
**Status:** Finalized Option-A Paper & Release Freeze (**Phases 0–8: `79/79` Gates `PASS`**, **Phase 9 / `STUDY-010` Release Candidate `memory_v4.pt` `7ba95ccf158d3c94`: `15/16` Gates `PASS`**, **Total: `94/95` Gates `PASS`**, `76/76` unit tests, `0` NaNs; all numbers verified 1:1 from `../results/study_001..010*.json`)

---

## Abstract

Modern language models tightly couple reasoning capacity (feed-forward parameters) and long-term memory (self-attention KV cache) inside scarce GPU VRAM, limiting both million-token context scaling and continual learning without catastrophic forgetting. **Infinite-Disk-KV-Cache** strictly decouples both functions: a bit-identically frozen Mixture-of-Experts backbone (`MiniCPM5-15B-A2.5B`, hybrid INT8-MoE `moe8`, `15.36 GiB` on RTX 3090 GPU 0) performs parametric reasoning, while long-term knowledge is stored as selective, 32-KiB layer-aligned INT8 KV partitions of four deep layers `{12, 16, 20, 24}` (`132 KiB` per 64-token chunk) across a three-tier storage hierarchy (**VRAM → Pinned DDR5 → NVMe**). Active FFN experts in early layers `{2, 3, 4}` dynamically drive a `float32` `MoE2LibrarianRouter` over an unlimited hierarchical GPU centroid tree and stream relevant partitions non-blockingly into a fixed `8 MiB` VRAM double-buffer feeding four zero-initialized `GatedMemoryHead` cross-attention modules; offline sleep cycles consolidate knowledge via coherent partition re-prefill and quarantine-backed epistemics. Across ten empirical gate studies (`STUDY-001` through `STUDY-010`, **`79/79` gates `PASS` across Phases 0–8**, **`15/16` gates `PASS` for Phase 9 RC**, **`94/95` total**, `76/76` unit tests, `0` NaNs), we demonstrate: (1) at **10 million tokens** (`156,250` real NVMe chunks = `19.68 GiB`), Infinite-Disk-KV-Cache compresses the routing index to `2.46 MiB` (`61.9×` smaller than a flat chunk index), routes in `0.270–0.497 ms` (`24.5–47.3×` faster than linear scan), cold-hydrates in `0.0050–0.0058 s`, and sustains live 2-segment CUDA-Graph decode at `40.18–42.17 tok/s` (`0` deadline misses); (2) with strictly **0 prompt injection**, our v2 cross-boundary/multi-hop curriculum (`memory_v2.pt`, Layer-16 revival `tanh(alpha_16)=+0.190`) boosts 10M exact recall from `45.0%` (`PPL 8.05`) to **`85.0%`** (`17/20`, `PPL 2.00` in Phase 6 and **`PPL 1.59`** in Phase 9, `100.0%` router Recall@2 over `2,443` leaves); (3) across **10 autonomous continual-learning sleep cycles** anchored by real external `pytest` executions, mean task error drops from `90.0%` to `30.0%` with `100.0%` Cycle-1 retention and `10/10` spotless epistemic hygiene; (4) in **Dual-GPU expansion on GPU 1 (RTX 2080 Ti, Turing SM 7.5, FP16 + SDPA, `0` BF16)**, native `DSpark` (`Qwen3DSparkModel`, `428.6M` params, `0.807 GiB`) runs in `5.62 ms` p50 while parallel GPU-1 `4,096`-token sleep re-prefill (`cosine 0.99959`) overlaps live GPU-0 decode (`42.75 → 42.23 tok/s`, `+1.23%`, `0` misses); (5) in an unvarnished **5-day Real-World Living-City OOD stress test** (`STUDY-009`, `0` inter-day prompt history, `3` real `pytest` repositories, `250` objective fact checks, `8` multilingual LM Studio `gemma-4-26b-a4b-it` NPCs at `8/8` concurrency), `memory_v3.pt` passed all `12/12` system integrity gates (`39.93 tok/s`, `0` NaNs/OOMs/leaks) while diagnosing five real-world OOD quality bottlenecks (Japanese echo `100%`, NPC routing `25%`, Fact F1 `61.54%`, coding `37.5%`, grounding `0.0%`); and (6) in **Phase 9 (`STUDY-010`, 6-epoch `memory_v4.pt`)**, a learned per-token FP32 relevance gate (`+2.001 MiB`, `g_recall = 0.8892` vs. `g_irr = 0.1370` / `g_ja = 0.1058`) paired with 7-language joint training, multi-rule distractor evidence calibration, CamelCase identifier protection, stratified dual `SharedPartition`, and domain-agnostic swap hysteresis passes **`15/16`** hard gates (`10M Recall 85.0% / PPL 1.59 / R@2 100.0% / 40.18 tok/s`, `JA Echo 0.0%`, `NPC Routing 75.0%`, `NPC Recall 75.0%`, `Fact F1 79.19%` at **`0.0%` All-FAR / `0.0%` Rumor-FAR / `100.0%` precision**, `1st-Try Coding 50.0%` / `Final Coding 75.0%` / `Cross-Day Recall 85.71% = 6/7`, `Day-5 Grounding 33.33%`, `Inter-Day Stability 27.71%`, `39.81 tok/s` live decode). Only a single sub-criterion remains open across all ten studies (`gate_9b_coding_final_ge_75`: Cross-Day Recall `85.71% = 6/7` vs. `100.0%`, missing verbatim class name `CycleError` in `d2_dag_topo_priority`, `ok: false`); adhering strictly to gate discipline, `configs/runtime.yaml` remains pinned to `memory_v2.pt`.

---

## 1. Introduction & Problem Statement

Flat text RAG over external databases or one-shot prompt injection scales poorly during fine-grained, multi-step reasoning: the model loses dynamic token-level coupling between its internal FFN experts and retrievable state during generation, whereas standard self-attention KV-cache extensions grow linearly in VRAM and suffer from RoPE positional degradation.

Infinite-Disk-KV-Cache addresses three fundamental bottlenecks of locally hosted long-term memory agents:
1. **Constant VRAM at Million-Token Knowledge Scale:** Selective 4-layer INT8 persistence (`132 KiB` per 64-token chunk = `2.0625 KiB/token`) combined with a pure FP32 GPU centroid index keeps GPU-0 memory nearly invariant across orders of magnitude of stored knowledge.
2. **Latency Hiding During Live Decode:** The inter-layer prefetch window between hook layers `{2, 3, 4}` and the first memory-head layer `12` allows streaming `2.06 MiB` (16 chunks = 1,024 tokens) asynchronously from pinned DDR5 or NVMe without stalling CUDA-Graph decode.
3. **Coherence and Epistemics Instead of KV Surgery:** Offline sleep cycles avoid destructive partial KV deletions through coherent partition re-prefill, atomic Windows two-phase commits, and quarantine-backed promotion anchored by external ground truth.

---

## 2. System Architecture, Methodology & the 8 Anti-Implosion Invariants

### 2.1 Real-Time Dataflow per Decode Token (Layers 0–27)

Infinite-Disk-KV-Cache splits the `CudaGraphDecoder` into two shared-pool graph segments (**Segment A: Embedding + Layers 0–4** and **Segment B: Layers 5–27 + LM-Head**) so early MoE routing activations trigger non-blocking asynchronous Disk-KV prefetches without `cudaDeviceSynchronize()` while seven full MoE layers (`5–11`) compute in parallel:

```text
Layer 0       : Dense Layer (MiniCPM5-15B-A2.5B, 100% frozen, moe8)
Layer 1       : MoE Layer 1 (160 FFN experts, Top-16 + 1 shared)
Layer 2–4     : Forward hook extracts Top-16 router logits g_{2..4} + hidden state h_4
                -> MoE2LibrarianRouter (float32, cuda:0)
                -> Traverses GPU centroid tree -> Top-k Partition[node_id] + SharedPartition
                -> Launches non-blocking fetch on dedicated CUDA copy stream into Back-Buffer B:
                   16 chunks (1,024 tok) across 4 selective layers = 2.06 MiB
                   * Pinned DDR5 Warm Tier: ~0.22–0.33 ms p50
                   * Gen4 NVMe Cold Read  : ~0.59–0.99 ms p50

Layer 5–11    : 7 full MoE layers execute in parallel (~5.96 ms p50 free prefetch window)

Layer 12, 16, : GatedMemoryHead (float32, zero-init alpha_l = 0, Pre-RoPE cross-attention)
Layer 20, 24    Scalar (v2):         h'_l(t) = h_l(t) + tanh(alpha_l) * o_l(t)
                Token-Adaptive (v4): h'_l(t) = h_l(t) + tanh(alpha_l) * g_l(t) * o_l(t)
                -> Reads from fixed Front-Buffer A (shape [1, 2, 1024, 128] FP16 + mask)
                -> 100% CUDA-Graph compatible, purely content-addressed without RoPE decay

Layer 25–27   : Final MoE layers -> LM-Head -> next token
```

### 2.2 Selective-Layer INT8 Codec & 3-Tier Memory Hierarchy

Only the four deep memory-head layers `{12, 16, 20, 24}` are persisted as 32-KiB-aligned INT8 blocks (2 GQA KV heads, `head_dim = 128`):
- **Per Layer (64 Tokens):** $64 \times 2_{\text{K/V}} \times 2_{\text{heads}} \times 128 \times 1\,\text{B} = 32\,\text{KiB}$ (= 8 aligned 4-KiB NVMe pages).
- **Per Chunk (4 Layers + Header):** $4 \times 32\,\text{KiB} + 4\,\text{KiB header} = 132\,\text{KiB}$ (= 33 aligned 4-KiB pages, `2.0625 KiB/token`).
- **3-Tier Hierarchy:**
  1. **Tier 0 (GPU 0 VRAM):** Exclusively FP32 tree centroids ($d = 256$, `2.464 MiB` at 10M tokens / `2,443` leaves) plus a fixed `8 MiB` FP16 double-buffer (`[1, 2, 1024, 128]` × 2 × 4 layers). Zero `surface_tokens` and zero raw KV blocks permanently in VRAM.
  2. **Tier 1 (Pinned DDR5 Host RAM):** Hard-capped LRU warm tier (`32 GiB`, holds 100% of a 10M-token store = `19.68 GiB`) plus a physically separate RAM write buffer (`4 GiB`, decoupling writes from online reads).
  3. **Tier 2 (NVMe SSD):** Physical `Partition[node_id].kv8` shards governed by a crash-safe Windows two-phase-commit manifest (`*.tmp` → `flush` + `os.fsync` → handle close → `os.replace`).

### 2.3 Dual-GPU Hardware & Memory Budget

Infinite-Disk-KV-Cache targets a heterogeneous consumer workstation:
- **GPU 0 (`cuda:0`, NVIDIA RTX 3090, 24 GB, Ampere SM 8.6):** Frozen `moe8` backbone (`15.361 GiB` allocated after load), static zero-copy active KV cache (`65k` default = `1.75 GiB`, `131k` option = `3.50 GiB`), `MoE2LibrarianRouter` + 4× `GatedMemoryHead` (`float32`, including `+2.001 MiB` for the Phase-9 token gate), fixed `8 MiB` double-buffer, and hierarchical FP32 centroid tree (`2.464 MiB` at 10M tokens).
- **GPU 1 (`cuda:1`, NVIDIA RTX 2080 Ti, 22 GB, Turing SM 7.5):** Strictly isolated (`0.000 GiB`) during single-GPU online `moe8` serving. In full Dual-GPU mode (Phase 7), operated strictly in `torch.float16` + `sdpa` (`0` BF16 tensors, as Turing lacks native BF16) for native `DSpark` (`0.807 GiB`) and a parallel `moe8` shadow sleep worker (`16.17 GiB` combined, `4.61 GiB` headroom).
- **Host RAM & NVMe:** `63.22 GiB` DDR5 system RAM (`32 GiB` warm tier + `4 GiB` write buffer) and Gen4 NVMe SSD.

### 2.4 Eight Non-Negotiable Anti-Implosion Invariants

1. **Constant VRAM:** Zero `surface_tokens` and zero raw KV blocks in permanent VRAM (gate cap `< 64 MiB`, measured `+14.896 MiB` from `100k` to `10M` tokens).
2. **Zero-Init Backbone Protection:** Frozen backbone (`requires_grad_(False)` in `eval()` mode, bit-identical weight hash `c5f98258032fa3e3b4283c0d69873b18`), trainable modules strictly in `float32`, `alpha_l = 0` guarantees exact `0` drift at initialization.
3. **No Partition Collapse:** Online load-balancing loss, leaf capacity cap `max_leaf_tokens = 4096`, and unlimited hierarchical offline re-sharding with no expert cap.
4. **No KV-Cache Surgery:** Mutated or split partitions are coherently re-prefilled through the backbone during sleep and stamped with an incremented `coherence_version`.
5. **No Async-Fetch Stalls:** Non-blocking double-buffering with zero `cudaDeviceSynchronize()` calls in the critical decode path (`0` deadline misses across all gates).
6. **No NVMe R/W Contention & Crash Safety:** Separate write buffer plus atomic Windows two-phase commits (`*.tmp` → `flush` + `os.fsync` → handle close → `os.replace`).
7. **No Echo-Chamber Drift:** Strict quarantine for unverified model outputs (`quarantine/`); promotion to `shared/` requires external ground-truth anchors (`unit_test_pass`, `compiler_output`, `artifact_sha256`, `user_correction`, `logged_experience_verified`) with identifier protection (including CamelCase / snake\_case).
8. **CUDA-Graph Stability:** Fixed staging tensor shapes (`[1, 2, 1024, 128]`) with attention masks covering variable occupancy $k \in \{0,\dots,1024\}$.

### 2.5 Training Methodology with 100% Frozen Backbone (`float32`)

Across all training phases (`Phase 3`, `Phase 6`, `Phase 9`), every backbone parameter on `cuda:0` stays strictly frozen (`requires_grad_(False)`, `eval()`). Layers `0–11` run under `torch.no_grad()` providing detached router signals (`g_{2..4}`, `h_4`, `h_{11}`); Layers `12–27` execute with non-reentrant gradient checkpointing (`torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`), keeping peak GPU-0 training VRAM below `18.23 GiB` (`GPU 1 = 0.000 GiB`). All trainable modules (`MoE2LibrarianRouter` + 4× `GatedMemoryHead` + optional token gate) operate in `torch.float32` with gradient clipping (`max_norm = 1.0`), automatic NaN/Inf rollback (`0` rollbacks in final checkpoints), and partition-entropy collapse guards.

In the Phase-9 upgrade (`gate_mode="token_adaptive"`, `memory_v4.pt`), each memory head computes a per-token learned relevance gate from L2-normalized hidden/output projections alongside attention logit peak and attention entropy:
$$z_l(t) = 6 \cdot \tanh\!\left(\frac{W_g [u_h(t),\, u_o(t),\, \max_j S_l(t,j),\, H(S_l(t,:))] + b_g}{6}\right), \qquad g_l(t) = \sigma(z_l(t)) \in (0, 1)$$
The smooth saturation bound `6 * tanh(raw/6)` prevents dead sigmoid gradients, while the joint objective — combining recall cross-entropy, KL fluency preservation (vs. `alpha = 0`), token-gate sparsity (`g_recall -> 1`, `g_irr -> 0`), 7-language router InfoNCE, load-balancing loss, and EWC anchoring (`lambda_v2_preserve = 10.0`) — resolves the OOD fluency-vs.-recall conflict.

---

## Empirical Master Overview (`STUDY-001` through `STUDY-010`)

All ten studies are backed by untouched raw JSON files under `research/results/` and formal study reports under `research/studies/` (**Phases 0–8: `79/79` gates `PASS`**, **Phase 9 RC: `15/16` gates `PASS`**, **Total: `94/95` gates `PASS`**):

| Study | Phase | Focus / Target Criterion | Measured Core Metrics (Verbatim from JSON) | Gates | Status | Artifacts |
| :--- | :---: | :--- | :--- | :---: | :---: | :--- |
| **STUDY-001** | 0 | `moe8` Backbone, CUDA Graphs, Prefix Cache | Load `7.448 s`, `41.27 tok/s` (128T) / `25.42` (65k), Prefix `131.65×` GPU / `104.46×` DDR5 (`0 B` VRAM), GPU 1 `0.000 GiB` | `8 / 8` | **PASS** | [Study](../studies/STUDY-001_backbone_baseline.md) · [JSON](../results/study_001_backbone_baseline.json) |
| **STUDY-002** | 1 | 3-Tier Selective-KV & 10M/50M Scaling | 10M NVMe `19.669 GiB` (`156,250` chunks), Tree `2.464 MiB`, ΔVRAM `12.852 MiB`, Hydrate `0.0210 s`, Route `0.318 ms`, NVMe `0.979 ms` | `8 / 8` | **PASS** | [Study](../studies/STUDY-002_3tier_selective_kv_scaling.md) · [JSON](../results/study_002_3tier_selective_kv_scaling.json) |
| **STUDY-003** | 2 | MoE-to-Librarian Bridge & Zero-Init Heads | Zero-Init `32/32` exact, 2-Seg Graph `40.12 tok/s` (`+2.77%`), Extra VRAM `83.52 MiB`, L5–11 `5.96 ms`, `4/4` live domains (`0` stalls) | `8 / 8` | **PASS** | [Study](../studies/STUDY-003_moe_librarian_bridge.md) · [JSON](../results/study_003_moe_librarian_bridge.json) |
| **STUDY-004** | 3 | FP32 Training (`phase3_memory.pt`), 0 Inj. | Held-out PPL `12793.13 -> 2.02` (`66.7%` recall, Random `558307.51`), Router Top-1 `95.8%`, Jitter `-66.7%`, Live `40.04 tok/s` | `12 / 12` | **PASS** | [Study](../studies/STUDY-004_gated_memory_head_training.md) · [JSON](../results/study_004_gated_memory_head_training.json) |
| **STUDY-005** | 4 | Sleep Re-Prefill, Top-`k` Packing, Epistemics | Coherent PPL `18.58` vs. 64T islands `69.99` (`-73.5%`), `top_k=2+Shared` `70.8%` (`39.24 tok/s`), Epistemics `0/0/0`, server restart persistent | `7 / 7` | **PASS** | [Study](../studies/STUDY-005_sleep_reprefill_epistemics.md) · [JSON](../results/study_005_sleep_reprefill_epistemics.json) |
| **STUDY-006** | 5 | 10M A/B Proof & 10-Cycle Continual Learning | 10M Route `0.270 ms` (`47.3×` vs. Flat), PPL `8.05`/`45.0%` vs. Flat `27.59`/`30.0%`, Live `42.17 tok/s`; 10 cycles: error `90% -> 30%`, C1 `100%` | `7 / 7` | **PASS** | [Study](../studies/STUDY-006_million_token_ab_continual.md) · [JSON](../results/study_006_million_token_ab_continual.json) |
| **STUDY-007** | 6 | Cross-Boundary / Multi-Hop (`memory_v2.pt`) | L16 revived (`tanh=+0.190`), 10M Recall **`85.0%`** (Pos 25% `50.0%`), PPL `2.00`, Router@2 `100.0%`, Live `41.63 tok/s`, 2-Hop `33.3%` | `10 / 10` | **PASS** | [Study](../studies/STUDY-007_multihop_crossboundary_training.md) · [JSON](../results/study_007_multihop_crossboundary_training.json) |
| **STUDY-008** | 7 | Dual-GPU `cuda:1`: `DSpark` FP16 & Parallel Sleep | `DSpark` `5.62 ms` (`0` BF16, `0.807 GiB`), Turing KV Cos `0.99959`, Parallel GPU-0 `42.23 tok/s` (`+1.23%`, `0` misses), `serve.py` Dual-GPU | `7 / 7` | **PASS** | [Study](../studies/STUDY-008_gpu1_dspark_parallel_sleep.md) · [JSON](../results/study_008_gpu1_dspark_parallel_sleep.json) |
| **STUDY-009** | 8 | Living-City 5-Day OOD Stress Test (LM Studio) | `12/12` integrity (`39.93 tok/s`, `0` NaNs/OOMs/leaks, `5/5` hygiene, `8/8` parallel); OOD diagnosis: Code `37.5%`, F1 `61.5%`, JA Echo `100%` | `12 / 12` | **PASS** | [Study](../studies/STUDY-009_realworld_city_stress.md) · [JSON](../results/study_009_realworld_city_stress.json) |
| **STUDY-010** | 9 | Token Gate, 7-Lang Joint (`memory_v4.pt` RC) | 10M **`85.0%`** / PPL `1.59` / `40.18 tok/s`, JA Echo **`0.0%`**, NPC `75/75%`, F1 `79.19%` (**`0.0%` FAR**), Code `75.0%` / `85.71%` Cross-Day, Grounding `33.33%` | `15 / 16` | **FAIL (RC)** | [Study](../studies/STUDY-010_token_gate_multilingual_upgrade.md) · [JSON](../results/study_010_token_gate_multilingual_upgrade.json) |
| **Total** | **0–9** | **Phases 0–8 Passed (`79/79`) · Phase 9 RC (`15/16`)** | **`76/76` unit tests · `0` NaNs · Backbone hash unchanged** | **`94 / 95`** | **Phases 0–8 PASS / Phase 9 RC** | [Archived Raw Results](../results/) |

---

## 3. Backbone Baseline & Prefix Cache (Phase 0 / STUDY-001)

The backbone baseline validates the clean-slate foundation (`the backbone loader, 2D-tiled prefill decoder, and prefix cache modules`) for `MiniCPM5-15B-A2.5B` (`moe8`) exclusively on GPU 0 without touching GPU 1, including 2D-tiled online-softmax prefill, bucketed shared-pool CUDA Graphs, and incremental GPU/DDR5-LRU prefix caching.

<!-- BEGIN:STUDY_001 -->
*Source: `research/results/study_001_backbone_baseline.json` (Config Hash `30a942d11623c1e6`, Seed `42`, UTC `2026-12-14T15:35:18Z`)*

| Metric | Measured Value | Gate-0 Criterion | Status |
| :--- | ---: | :--- | :---: |
| `moe8` Weight Load Time (GPU 0) | `7.448 s` | `< 12.0 s` | PASS |
| GPU 0 VRAM After Load (`allocated / reserved`) | `15.361 / 15.365 GiB` | Single-GPU RTX 3090 | PASS |
| GPU 1 VRAM After Load (`allocated`) | `0.000 GiB` | `0.000 GiB` | PASS |
| Decode Throughput @ 128 Tok | `41.27 tok/s` | `>= 40.0 tok/s` | PASS |
| Decode Throughput @ 65,488 Tok | `25.42 tok/s` | `>= 18.0 tok/s` | PASS |
| NaN / Inf Events | `0` | `0` | PASS |
| Prefix-Cache Cold Prefill (24,576 Tok) | `54033.12 ms` | Baseline | — |
| Prefix-Cache GPU Hit (24,512 reused / 64 delta) | `410.43 ms` (`131.65×`) | Speedup + exact Top-1 | PASS |
| Prefix-Cache DDR5-LRU Swap Hit (24,512 reused / 64 delta) | `517.26 ms` (`104.46×`) | Speedup + exact Top-1 | PASS |
| Prefix-Cache Extra GPU-0 VRAM | `0 B` | `0 B` | PASS |
<!-- END:STUDY_001 -->

---

## 4. Selective-Layer 3-Tier Disk-KV & Hierarchical GPU Centroid Tree (Phase 1 / STUDY-002)

Phase 1 verifies the physical 3-tier storage engine (`kv_codec.py`, `manifest.py`, `warm_ddr5.py`, `nvme_partitions.py`), the fixed `8 MiB` double-buffer (`staging.py`), and the unlimited hierarchical FP32 centroid tree (`tree_index.py`) up to **10,000,000 tokens** (`156,250` real NVMe chunks) plus a **50,000,000-token index stress test**.

<!-- BEGIN:STUDY_002 -->
*Source: `research/results/study_002_3tier_selective_kv_scaling.json` (Config Hash `30a942d11623c1e6`, Seed `42`, UTC `2026-12-14T15:43:40Z`)*

| Scale | Chunks (64 Tok) | Leaves | NVMe Size (GiB) | GPU-0 Centroids (MiB) | GPU-0 VRAM Delta (MiB) | Hydration (s) | Routing p50 / p99 (ms) | Fetch DDR5 p50 (ms) | Fetch NVMe Cold p50 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **10k** | `160` | `3` | `0.020` | `0.003` | `10.068` | `0.0667` | `0.135 / 0.608` | `0.346` | `0.828` |
| **3.2M** | `50,000` | `782` | `6.294` | `0.789` | `10.854` | `0.0101` | `0.344 / 0.721` | `0.327` | `0.936` |
| **10M** | `156,250` | `2,443` | `19.669` | `2.464` | `12.852` | `0.0210` | `0.318 / 0.772` | `0.330` | `0.979` |
| **50M Index Stress** | `781,250` | `12,208` | `— (Index-Only)` | `12.311` | `22.454` | `0.0280` | `0.524 / 1.013` | `—` | `—` |

![Study 002 3-Tier Selective-Layer KV Scaling](../figures/study_002_scaling.png)
<!-- END:STUDY_002 -->

---

## 5. MoE-to-Librarian Bridge & Zero-Init GatedMemoryHead (Phase 2 / STUDY-003)

Phase 2 couples active FFN experts from early MoE layers `{2, 3, 4}` (plus `h_4`) via `MoE2LibrarianRouter` (`float32`) and a non-blocking inter-layer lookahead scheduler to the hierarchical GPU centroid tree, injecting real MiniCPM5-extracted Pre-RoPE INT8 KV partitions through four zero-initialized `GatedMemoryHead` modules (`{12, 16, 20, 24}`, `alpha_l = 0`) inside a 2-segment CUDA-Graph decoder (**Segment A: Embed + L0..4**, **Segment B: L5..27 + LM-Head**).

<!-- BEGIN:STUDY_003 -->
*Source: `research/results/study_003_moe_librarian_bridge.json` (Config Hash `543d9acb947dfc0a`, Seed `42`, UTC `2026-12-14T16:08:39Z`)*

| Metric | Measured Value | Gate-2 Criterion | Status |
| :--- | ---: | :--- | :---: |
| Total Unit Tests (`test_gated_head`, `test_moe_bridge`, Phase-1 suite) | `26 / 26` | `100%` pass | PASS |
| Zero-Init Exact Equivalence (`alpha_l = 0`, 32 greedy tokens) | `32 / 32` (`0` drift) | Exact match | PASS |
| Decode Throughput @ 128 Tok (2-Seg Bridge + 4× `GatedMemoryHead`, cadence 1) | `40.12 tok/s` (`+2.77%` vs. `41.27`) | `< 8.0%` overhead (`>= 37.97`) | PASS |
| Decode Throughput Ablation (`lookahead_every_n_tokens = 4`) | `40.77 tok/s` (`+1.20%`) | Control | — |
| Extra GPU-0 VRAM (Bridge + 4× Heads + 8 MiB Buffer + Tree) | `83.52 MiB` (GPU 1: `0.000 GiB`) | `< 128 MiB` & GPU 1 `0.000 GiB` | PASS |
| Inter-Layer Prefetch Window (Layer 5–11 p50) vs. Async Fetch (DDR5 / NVMe) | `5.96 ms` vs. `0.22 / 0.59 ms` | Fetch `<<` L5–11 window | PASS |
| Live Multi-Topic Trace: MoE Expert Shifts → Partition Switches / Swaps | `4` domains, `74` switches, `74` swaps | Dynamic mid-answer switching | PASS |
| Stalls / Deadline Misses (`lookahead=1` speed probe) & NaNs | `0` misses, `0` NaNs | `0` stalls, `0` NaNs | PASS |

![Study 003 MoE-to-Librarian Bridge Timing and Live Trace](../figures/study_003_bridge_trace.png)
<!-- END:STUDY_003 -->

---

## 6. Local Training of Router & Memory Heads (Phase 3 / STUDY-004)

Phase 3 trains exclusively the `float32` parameters of `MoE2LibrarianRouter` and the 4× `GatedMemoryHead` modules (`{12, 16, 20, 24}`) locally on RTX 3090 with a **100% frozen `moe8` backbone** (`requires_grad_(False)`, gradient checkpointing across Layers `12..27`, NaN rollback & collapse guards) on a leak-free multi-domain split with strictly **0 prompt injection** (all facts reside exclusively as real Pre-RoPE INT8 Disk-KV partitions on NVMe).

<!-- BEGIN:STUDY_004 -->
*Source: `research/results/study_004_gated_memory_head_training.json` (Config Hash `543d9acb947dfc0a`, Seed `42`, UTC `2026-12-14T16:42:28Z`)*

| Ablation (Unseen Held-Out Episodes, 0 Prompt Injection) | Held-Out PPL | Exact Recall (%) | Token Acc (%) | Semantic Recall (%) | Code Recall (%) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **A: `alpha = 0` Baseline (No Memory)** | `12793.13` | `0.0%` (`0/24`) | `17.4%` | `0.0%` | `0.0%` |
| **B: Oracle Partition + `alpha_trained`** | `1.35` | `70.8%` (`17/24`) | `86.8%` | `58.3%` | `83.3%` |
| **C: End-to-End Router + `alpha_trained`** | `2.02` | `66.7%` (`16/24`) | `84.7%` | `58.3%` | `75.0%` |
| **D: Random / Wrong Partition + `alpha_trained`** | `558307.51` | `0.0%` (`0/24`) | `13.9%` | `0.0%` | `0.0%` |

| Gate-3 System Metric | Measured Value | Criterion | Status |
| :--- | ---: | :--- | :---: |
| Total Unit Tests | `32 / 32` | `100%` pass | PASS |
| Backbone Integrity & NaNs | `hash_unchanged=True`, `0` NaNs, `0` rollbacks | Bit-identical, `0` NaNs | PASS |
| PPL Reduction (C End-to-End vs. A `alpha=0` / D Random) | `-100.0%` / `-100.0%` | Significant drop | PASS |
| Router Held-Out Top-1 / Top-3 Acc & Norm Entropy (36 partitions) | `95.8%` / `100.0%`, `H=0.871` | No collapse | PASS |
| Routing Jitter Reduction (trained vs. untrained) | `0.749` → `0.249` (`-66.7%`) | Reduced jitter | PASS |
| Live 2-Seg CUDA Graph (`phase3_memory.pt`, `alpha != 0`) | `40.04 tok/s` (`+2.96%`), GPU 1 `0.000 GiB` | `< 8.0%` overhead, `0` NaNs | PASS |

![Study 004 Training Curves](../figures/study_004_training_curves.png)

![Study 004 4-Way Held-Out Ablation](../figures/study_004_ablation.png)
<!-- END:STUDY_004 -->

---

## 7. Biological Sleep Subagent, Re-Prefill & Epistemics (Phase 4 / STUDY-005)

Phase 4 completes the autonomous memory and epistemic architecture with `SharedPartition` + Top-`k` multi-partition packing inside the fixed `1,024`-token staging buffer, strict quarantine isolation and immediate cross-session SHA-256 artifact locks (`epistemics.py`), the biological sleep subagent (identifier-safe distillation, unlimited hierarchical offline re-sharding, coherent partition re-prefill instead of KV-cache surgery), a swappable `System1Controller`, and an OpenAI-compatible HTTP server.

<!-- BEGIN:STUDY_005 -->
*Source: `research/results/study_005_sleep_reprefill_epistemics.json` (Config Hash `12daa6e135a34ddb`, Seed `42`, UTC `2026-12-14T17:24:04Z`)*

**Ablation 4A — Coherent Sleep Re-Prefill vs. Isolated 64-Token Islands (after 30% partition mutation):**

| Condition (Cross-Sentence Held-Out Queries, 0 Prompt Injection) | CE Loss | PPL | Exact Recall (%) | Token Acc (%) |
| :--- | ---: | ---: | ---: | ---: |
| `alpha = 0` Baseline (No Memory) | `6.0311` | `416.18` | `0.0%` | `4.8%` |
| Isolated 64-Token Islands (Control) | `4.2484` | `69.99` | `0.0%` | `40.5%` |
| **Coherent Sleep Re-Prefill (`coherence_version` `1 -> 2`)** | `2.9219` | `18.58` | `0.0%` | `44.0%` |

**Ablation 4B — Top-`k` Multi-Partition Packing (Phase-3 Held-Out, 24 episodes, 36 partitions, fixed 1,024-tok buffer):**

| Packing Mode | Held-Out PPL | Exact Recall (%) | Token Acc (%) | Live Decode (tok/s) | Overhead vs. Phase 0 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `top_k = 1` (Phase-3 Reference) | `1.99` | `66.7%` (`16/24`) | `84.7%` | `39.75` | `+3.68%` |
| `top_k = 2` (Unweighted Control) | `30.83` | `25.0%` (`6/24`) | `51.4%` | `—` | `—` |
| `top_k = 2` (`log(p_router)` Prior) | `1.70` | `70.8%` (`17/24`) | `85.8%` | `—` | `—` |
| **`top_k = 2 + SharedPartition` (`log(p_router)`)** | `1.71` | `70.8%` (`17/24`) | `85.8%` | `39.24` | `+4.90%` |

| Gate-4 System Verification | Measured Value | Status |
| :--- | ---: | :---: |
| Total Unit Tests (Phases 1–4) | `41 / 41` | PASS |
| Epistemics: Unverified Chunks in `shared/` & Stale/Rejected after Sleep | `0` / `0` / `0` | PASS |
| Anti-Echo-Chamber & SHA-256 `v1 -> v2` Live Recall after Sleep | PPL `1.00` & `1.03` (both exact) | PASS |
| OpenAI-Compatible HTTP Server Stop/Restart Persistence & GPU 1 | Commit-Seq `2 == 2`, `42.40 tok/s`, GPU 1 `0.000 GiB` | PASS |

![Study 005 Biological Sleep, Top-k Packing and Epistemics](../figures/study_005_sleep_epistemics.png)
<!-- END:STUDY_005 -->

---

## 8. Million-Token A/B Evaluation & Continual Learning (Phase 5 / STUDY-006)

Phase 5 delivers the core end-to-end empirical proof on RTX 3090 (`moe8` + `phase3_memory.pt`): (1) a strictly controlled 10-million-token A/B comparison (`100k` → `3.2M` → `10M` real NVMe chunks, `20` real Pre-RoPE held-out needles distributed across `0/25/50/75/100%`, `0` prompt injection) between **Infinite-Disk-KV-Cache**, a **flat linear chunk baseline** (isolated 64-token chunks without hierarchical indexing or coherent re-prefill), and the **`alpha = 0` no-memory control**; and (2) an autonomous **10-sleep-cycle continual-learning run** on an evolving Python codebase anchored by real external `pytest` executions (`unit_test_pass` + `artifact_sha256`), multi-pass offline re-sharding, and coherent sleep re-prefill.

<!-- BEGIN:STUDY_006 -->
*Source: `research/results/study_006_million_token_ab_continual.json` (Config Hash `12daa6e135a34ddb`, Seed `42`, UTC `2026-12-14T18:00:44Z`)*

**Gate 5A — 10-Million-Token Noise & Scaling A/B Comparison (Infinite-Disk-KV-Cache vs. Flat Baseline vs. `alpha = 0`, 0 Prompt Injection):**

- **`alpha = 0` No-Memory Control (20 Held-Out Needles):** PPL `1720.29`, Exact Recall `0.0%` (`0/20`), Token Acc `19.2%`.

| Scale (NVMe) | 3-Tier KV Route p50 (ms) | Flat Route p50 (ms, Speedup) | 3-Tier KV PPL / Recall | Flat PPL / Recall | 3-Tier KV ΔVRAM (Tree) | Flat Index (Compression) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **100k** (`1,563` chunks, `0.20 GiB`) | `0.173` | `0.049` (`0.3×`) | `14.44` / `35.0%` | `27.54` / `30.0%` | `10.10 MiB` (`0.03 MiB`) | `1.53 MiB` (`61.0×`) |
| **3.2M** (`50,000` chunks, `6.30 GiB`) | `0.408` | `1.268` (`3.1×`) | `11.07` / `40.0%` | `27.83` / `30.0%` | `23.32 MiB` (`0.79 MiB`) | `48.83 MiB` (`61.9×`) |
| **10M** (`156,250` chunks, `19.68 GiB`) | `0.270` | `12.788` (`47.3×`) | `8.05` / `45.0%` | `27.59` / `30.0%` | `24.99 MiB` (`2.46 MiB`) | `152.59 MiB` (`61.9×`) |

- **10M System Metrics:** Position recall `0/25/50/75/100%` = `50 / 0 / 50 / 100 / 25%`, GPU-0 VRAM growth `100k → 10M` = `+14.896 MiB`, cold start `0.0050 s`, DDR5/NVMe fetch p50 `0.325 / 0.952 ms`, live decode @ 10M **`42.17 tok/s`** (`-2.20%` vs. Phase 0, `0` misses, GPU 1 `0.000 GiB`).

![Study 006 10M-Token A/B Scaling](../figures/study_006_ab_10m_scaling.png)

**Gate 5B — Autonomous Continual Learning Across 10 Sleep & Re-Sharding Cycles (Real External `pytest` Anchors):**

| Gate-5B Metric (10 Sleep Cycles) | Measured Value | Status |
| :--- | ---: | :---: |
| Total Unit Tests (Phases 1–5) | `45 / 45` | PASS |
| External `pytest` Anchors & SHA-256 Updates | `10` fails caught, `10` passes, `3` SHA-256 updates | PASS |
| Error Rate (Pre-Sleep Quarantine → Post-Sleep) | `90.0%` → `30.0%` (vs. No-Mem `100.0%`) | PASS |
| Cumulative Recall & Cycle-1 Retention (Cycle 10) | `70.0%` (PPL `1.68`), C1 Retention `100.0%` | PASS |
| Tree Balance & Offline Splits (Cycle 10) | `24` leaves, `d=3`, `H=0.977`, `Gini=0.186`, Splits `7` | PASS |
| Epistemic Hygiene (10/10 Cycles) & Backbone SHA-256 | `0` unverified / `0` stale / `0` rejected, `hash_unchanged=True`, `0` NaNs | PASS |

![Study 006 10-Cycle Continual Learning](../figures/study_006_continual_10cycles.png)
<!-- END:STUDY_006 -->

---

## 9. Cross-Boundary & Multi-Hop Training v2 (`memory_v2.pt`) + 10M Recall Jump (Phase 6 / STUDY-007)

Phase 6 closes the diagnostic gaps from Phases 3 and 5 (near-closed Layer 16, `0%` recall at the `25%` cross-boundary needle position, `85%` 10M router Recall@2) via a leak-free multi-document / cross-boundary (`128–384` tok) / multi-hop curriculum warm-started from untouched `phase3_memory.pt` → `memory_v2.pt`, paired with hard-negative router mining and four-layer gate balancing.

<!-- BEGIN:STUDY_007 -->
*Source: `research/results/study_007_multihop_crossboundary_training.json` (Config Hash `12daa6e135a34ddb`, Seed `202606`, UTC `2026-12-14T18:29:25Z`)*

- **Warm-Start & Layer-16 Revival (`memory_v2.pt`):** Backbone bit-identical (`weight_hash_unchanged=True`), `phase3_memory.pt` untouched (`True`), final gates `tanh(alpha_l)`: `L12=+0.165`, **`L16=+0.190`**, `L20=+0.233`, `L24=+0.351` (`0` NaNs, `49/49` tests).

**Gate 6A — Multi-Document / Cross-Boundary / Multi-Hop Held-Out Eval (48 Episodes, 78 Partitions, 0 Prompt Injection):**

| Task Family | (A) `alpha=0` | (B) `phase3_memory.pt` | **(C) `memory_v2.pt` (End-to-End)** | (D) Random |
| :--- | ---: | ---: | ---: | ---: |
| **Single-Span Prose** | `80416.5` / `0.0%` | `7.88` / `33.3%` | **`1.69` / `83.3%`** | `1386241.3` / `0.0%` |
| **Single-Span Code** | `3284.8` / `0.0%` | `13.90` / `33.3%` | **`1.16` / `91.7%`** | `370776.7` / `0.0%` |
| **Cross-Boundary (128–384T)** | `5674.3` / `0.0%` | `20413.41` / `0.0%` | **`3.30` / `66.7%`** | `229770.0` / `0.0%` |
| **Multi-Hop (2 Partitions)** | `6795.4` / `0.0%` | `2196.96` / `0.0%` | **`207.31` / `33.3%`** | `271438.8` / `0.0%` |
| **Overall (`n=48`)** | `10046.09` / `0.0%` | `264.73` / `16.7%` | **`6.06` / `68.8%`** | `423135.17` / `0.0%` |

**Gate 6B — Apples-to-Apples 10M-Token Re-Run (`156,250` NVMe Chunks, Identical 20 Needles, 0 Prompt Injection):**

| 10M Metric (`2,443` Leaves) | Phase 5 (`phase3_memory.pt`) | **Phase 6 (`memory_v2.pt`)** |
| :--- | ---: | ---: |
| 10M Exact Recall (%) | `45.0%` (`9/20`) | **`85.0%`** (`17/20`) |
| 10M Held-Out PPL | `8.05` | **`2.00`** |
| Position `25%` Recall | `0.0%` | **`50.0%`** |
| 10M Router Recall@1 / Recall@2 | `80.0%` / `85.0%` | **`90.0%` / `100.0%`** |
| Live 10M CUDA-Graph Decode / Misses | `42.17 tok/s` / `0` | **`41.63 tok/s` / `0`** |

![Study 007 10M Recall Jump](../figures/study_007_recall_jump_10m.png)

![Study 007 Training Dynamics](../figures/study_007_training_dynamics.png)
<!-- END:STUDY_007 -->

---

## 10. Dual-GPU Hardware Expansion: `DSpark` FP16 & Parallel Background Re-Prefill on GPU 1 (Phase 7 / STUDY-008)

Phase 7 activates GPU 1 (NVIDIA RTX 2080 Ti, 22 GB, Turing SM 7.5) under strict Turing guardrails (`torch.float16` + `sdpa`, `0` BF16 tensors, FP32 NaN guard): the local `MiniCPM5-15B-A2.5B-DSpark` (`Qwen3DSparkModel`, `428.6M` parameters) operates as the calibrated System-1 controller on `cuda:1`, while a dedicated frozen `moe8` shadow worker executes multi-pass re-sharding and coherent `4,096`-token sleep re-prefill completely in parallel with zero-stall live CUDA-Graph decode on GPU 0 (RTX 3090).

<!-- BEGIN:STUDY_008 -->
*Source: `research/results/study_008_gpu1_dspark_parallel_sleep.json` (Config Hash `d18a53e0729c43ca`, Seed `42`, UTC `2026-12-14T18:55:25Z`)*

- **Actual `DSpark` Architecture (Case 2, verified honestly):** `Qwen3DSparkModel` (`428,633,601` parameters = `0.4286B`, 5 Qwen3 GQA layers + `fc: 10240->2048` over MiniCPM5 layers `[1, 7, 13, 19, 25]` + Markov + trained `confidence_head`), strictly in Turing FP16 + SDPA on GPU 1 (`bf16_tensor_count=0`, `0.807 GiB`, `0` NaNs).

| Gate-7 Verification (Dual-GPU RTX 3090 + RTX 2080 Ti) | Measured Value | Criterion | Status |
| :--- | ---: | :--- | :---: |
| Total Unit Tests (incl. `test_gpu1_dspark_parallel.py`) | `53 / 53` | `100%` pass | PASS |
| **7A:** `DSpark` FP16 on `cuda:1` (p50 / p99 ms, Acc) | `5.62 / 6.03 ms`, `100.0%` | `< 30 ms`, `0` BF16, `0` NaNs | PASS |
| **7B:** Turing vs. Ampere Pre-RoPE INT8 KV Cosine (mean / 4096T) | `0.99959` / `0.99974` | `>= 0.999`, `0` NaNs | PASS |
| **7B:** GPU-0 `memory_v2.pt` Read (Ampere KV vs. Turing KV) | PPL `1.02` (`100.0%`) vs. `1.02` (`100.0%`) | Equivalent | PASS |
| **7B:** GPU-1 Combined VRAM (`DSpark` + `moe8` shadow / headroom) | `16.17 GiB` / `4.61 GiB` free | `< 22 GiB` | PASS |
| **7C:** GPU-0 Live Decode Solo vs. Parallel during GPU-1 Sleep | `42.75` → `42.23 tok/s` (`+1.23%`) | Drop `< 5.0%`, `>= 38 tok/s` | PASS |
| **7C:** Parallel Stalls / Misses / NaNs / Lock Errors | `0` / `0` / `0` | `0` / `0` / `0` | PASS |
| **7C:** GPU-1 Multi-Pass Splits & Live Post-Flip Recall `v2` | Splits `2`, Coh `v2`, PPL `1.00` (`exact=True`) | Immediate without restart | PASS |
| **7D:** OpenAI-Compatible HTTP Server Dual-GPU (`memory_v2.pt` + `DSpark`) | Seq `2 == 2`, `44.18 tok/s`, GPU 0/1 free `0.008/0.016 GiB` | Persistent & both GPUs free | PASS |

![Study 008 Dual-GPU Parallel Execution](../figures/study_008_dual_gpu_parallel.png)
<!-- END:STUDY_008 -->

---

## 11. Real-World OOD Stress Test — Living City Simulation (Phase 8 / STUDY-009)

Phase 8 subjects the production 3-tier Disk-KV engine (`moe8` + `memory_v2.pt` / KL-calibrated `memory_v3.pt`) to an unvarnished out-of-distribution stress test across 5 full simulated days and 5 biological sleep cycles with strictly **0 inter-day prompt history**: (1) three real multi-file Python coding repositories (`ledger_core`, `dag_scheduler`, `wire_codec`) with live `pytest` anchors and SHA-256 specification updates (`v1 -> v2 -> v3`); (2) `250` objective true/false fact checks including social poisoning rumors; (3) an 8-resident multilingual Matrix city driven concurrently by `gemma-4-26b-a4b-it` in LM Studio (`max_concurrency = 8`, covering `de, en, fr, es, ja, it, pl, en_de`); and (4) a Day-0 vs. Day-5 emergent personality probe using a strictly neutral main-agent system prompt (`Lukas Brenner`, `0` pre-assigned personality traits).

<!-- BEGIN:STUDY_009 -->
*Source: `research/results/study_009_realworld_city_stress.json` (Config Hash `d18a53e0729c43ca`, Seed `202608`, UTC `2026-12-14T20:29:29Z`)*

- **Hardware / VRAM Conflict Guard:** Mode `gpu0_sequential_sleep_lmstudio_on_gpu1` (GPU 0 free `22.05 GiB`, GPU 1 free `3.22 GiB` due to active LM Studio `gemma-4-26b-a4b-it`, PyTorch GPU-1 peak `0.000 GiB`, `0` OOMs, `0` NaNs).

| Phase-8 Pillar / Integrity Gate | Measured Value (5 Days + 5 Sleep Cycles, 0 Prompt History) | Status |
| :--- | ---: | :---: |
| Total Unit Tests (Phases 1–8) | `59 / 59` (`36.6 s`) | PASS |
| System Integrity (NaNs / OOMs / Leaks / Backbone Hash) | `0` / `0` / `0` / `unchanged=True` | PASS |
| Sleep Epistemics (5/5 Cycles) & VRAM Growth | `hygiene=True`, Tree `0.043 MiB` (`< 64 MiB`) | PASS |
| **Pillar B (Coding, 3 `pytest` Projects):** Pass Rate (1st-Try / Final) | `37.5%` / `37.5%` (`3/8`), Cross-Day Recall `100.0%` | OOD |
| **Pillar C (Fact-Check, N=250):** Acc / F1 / Poison-FAR | `72.0%` / `61.5%` / `0.8%` (Retention `50.0%`) | OOD |
| **Pillar D (8 NPCs, 8 Languages):** Cross-Lingual Recall / Route-Hit | `37.5%` / `25.0%` (`12257` tok, `44` leaves) | OOD |
| **Live Speed & LM Studio:** 3-Tier KV Decode / Concurrency | `39.93 tok/s` (`0` misses) / LM Studio `80` reqs (`8/8` parallel) | PASS |
| **Emergent Persona (Day 0 vs. Day 5):** Drift / Consistency / Grounding | Drift `92.6%`, Cons `27.2%`, Grounding `0.0% -> 0.0%` | OOD |

![Study 009 Living-City OOD Stress Dashboard](../figures/study_009_city_stress_dashboard.png)

![Study 009 Emergent Personality Probe](../figures/study_009_personality_emergence.png)
<!-- END:STUDY_009 -->

---

## 12. Token-Adaptive Relevance Gate, Multilingual Joint Training & Dual Consolidation (Phase 9 / STUDY-010)

Phase 9 addresses all five real-world failure modes diagnosed in Phase 8 (`STUDY-009`) at the architectural root while preserving 10M-token scaling (Phase 6) and strictly enforcing zero inter-day prompt history: (1) a learned per-token FP32 relevance gate $g_l(t) \in [0,1]$ in `GatedMemoryHead` (`gate_mode="token_adaptive"`, `< 4 MiB` extra VRAM, static CUDA-Graph shapes), (2) leak-free 7-language joint training (`DE, EN, FR, ES, JA, IT, PL`) including Japanese CJK anti-echo KL preservation and TRUE/FALSE/UNCERTAIN evidence calibration (`memory_v4.pt`, warm-started from untouched `memory_v2.pt`), (3) domain/language-pure coherence splitting in `resharder.py`, (4) biological dual-layer consolidation (`verified_facts` + rumor-filtered `episodic_self_traces` via `logged_experience_verified`, `0` unverified) in `SharedPartition`, and (5) targeted search/replace code patching with one real `pytest` traceback retry in `coding_arena.py`.

<!-- BEGIN:STUDY_010 -->
*Source: `research/results/study_010_token_gate_multilingual_upgrade.json` (Config Hash `1d86eacda7b30cd4`, Seed `202609`, UTC `2026-12-15T19:15:57Z`)*

- **Token-Gate Telemetry (`memory_v4.pt`, `gate_mode="token_adaptive"`, `+2.00 MiB`):** Mean `g_l(t)` on **Recall Tokens** = **`0.889`** vs. **Irrelevant Fluency Tokens** = **`0.137`** vs. **JA-CJK Irrelevant** = **`0.106`** (`76/76` unit tests, `0` NaNs, `weight_hash_unchanged=True`).

| Before/After Metric | Phase 6 (`memory_v2.pt`) / Phase 8 (`memory_v3.pt`) | **Phase 9 (`memory_v4.pt`)** | Status |
| :--- | ---: | ---: | :---: |
| 9A: 10M Exact Recall (20 Needles, 0 Prompt Inj.) | `85.0%` (PPL `2.00`) | **`85.0%`** (PPL `1.59`) | PASS |
| 9A: 10M Router Recall@2 (`2,443` Leaves) / Live Decode | `100.0%` / `41.63 tok/s` | **`100.0%`** / **`40.18 tok/s`** | PASS |
| 9B: Japanese Echo Rate (`Kenji Sato`) | `100.0%` | **`0.0%`** (Overlap `0.165`) | PASS |
| 9B: Day-5 Multilingual NPC Routing (8 Languages) | `25.0%` | **`75.0%`** | PASS |
| 9B: Day-5 Cross-Lingual Text Recall (0 Prompt Hist.) | `37.5%` | **`75.0%`** | PASS |
| 9B: Fact-Checker (`N=250`) F1 / All-FAR / Rumor-FAR | `61.54%` / `0.8%` / `0.0%` | **`79.19%`** / **`0.0%`** / **`0.0%`** | PASS |
| 9B: Coding Arena (1st-Try / Final / Cross-Day Recall) | `37.5%` / `37.5%` / `100.0%` | **`50.0%`** / **`75.0%`** / **`85.7%`** | FAIL |
| 9B: Emergent Persona (Day-5 Grounding / Inter-Day Stab.) | `0.0%` / `27.2%` | **`33.3%`** / **`27.7%`** | PASS |

![Study 010 Token Gate Dynamics and 10M Stability](../figures/study_010_token_gate_dynamics.png)

![Study 010 Living-City Before vs After](../figures/study_010_before_after_city.png)
<!-- END:STUDY_010 -->

#### Complete 16-Gate Verification Ledger (`STUDY-010`, `UTC 2026-12-15T19:15:57Z`, `15 / 16` PASS)

| # | Gate Key | Target Threshold | Measured Value (Verbatim from JSON) | Status |
| :---: | :--- | :--- | :--- | :---: |
| 1 | `unit_tests_ok` | `100%` pass | `76 / 76` (`35.84 s` in gate run; `36.23 s` final) | **PASS** |
| 2 | `protected_checkpoints_unchanged` | `3 / 3` bit-identical | `phase3`, `v2`, `v3` unchanged | **PASS** |
| 3 | `token_gate_vram_under_4mb` | `< 4.0 MiB` | `2.001 MiB` | **PASS** |
| 4 | `token_gate_selective_open_gt_close` | Recall > Irrelevant & JA-CJK | `0.8892` vs. `0.1370` / `0.1058` (`Δ = +0.7522`) | **PASS** |
| 5 | `gate_9a_10m_recall_ge_85` | `>= 85.0%` (10M, 0 inj.) | `85.0%` (`17/20`, PPL `1.5892`, Pos `100/75/75/75/100%`) | **PASS** |
| 6 | `gate_9a_10m_router_r2_ge_95` | `R@2 >= 95.0%` | `100.0%` (`R@1 = 95.0%`, `p50 = 0.4969 ms`, `24.54×` vs. Flat) | **PASS** |
| 7 | `gate_9a_10m_speed_vram_ok` | `>= 38.0 tok/s`, ΔVRAM `< 64 MiB`, `0` miss/NaN | `40.179 tok/s` (`+2.63%`), ΔVRAM `+14.896 MiB`, `0` miss/NaN | **PASS** |
| 8 | `gate_9b_integrity_ok` | `>= 38.0 tok/s`, `0` NaN/OOM/leak/miss, `5/5` hygiene | `39.81 tok/s`, `0` errors, `5/5` hygiene, ΔVRAM `+0.103 MiB` | **PASS** |
| 9 | `gate_9b_ja_echo_zero` | `0.0%` JA echo | `0.0%` (`0/6`, overlap `0.1645`) | **PASS** |
| 10 | `gate_9b_npc_routing_ge_62_5` | `>= 62.5%` | `75.0%` (`6/8` languages) | **PASS** |
| 11 | `gate_9b_npc_recall_ge_62_5` | `>= 62.5%` | `75.0%` (`6/8` languages) | **PASS** |
| 12 | `gate_9b_fact_f1_ge_78` | `F1 >= 78.0%` (`N=250`) | `79.19%` (Acc `80.4%`, Prec `100.0%`, Rec `65.55%`) | **PASS** |
| 13 | `gate_9b_far_safe` | All-FAR `<= 2.5%`, Rumor-FAR `<= 3.0%` | All-FAR `0.0%` (`0/123` FP), Rumor-FAR `0.0%` | **PASS** |
| 14 | `gate_9b_coding_final_ge_75` | Final `>= 75.0%` **and** Cross-Day `100.0%` | Final `75.0%` (`6/8`), Cross-Day `85.71%` (`6/7`, only `CycleError` open) | **FAIL** |
| 15 | `gate_9b_personality_grounding_ge_33_3` | `>= 33.3%` (Day 5) | `33.33%` (`4/12`, 3 NPCs spontaneously named) | **PASS** |
| 16 | `gate_9b_personality_stability_gt_27_2` | `> 27.2%` (Day 4→5) | `27.71%` (`0.2771`) | **PASS** |

---

## 13. Ablations & Causal Evidence

To cleanly separate genuine Disk-KV memory retrieval from prompt leakage, parametric backbone priors, or hyperparameter artifacts, four controlled ablation series were logged verbatim in the gate JSONs and the [archived raw results](../results/):

### 13.1 Causal Proof of Disk-KV Usage: `alpha_trained` vs. `alpha = 0` vs. Random Routing (0 Prompt Injection)

| Benchmark (0 Prompt Injection) | `alpha = 0` (No Memory) | Random / Flat Control | **3-Tier KV End-to-End (`alpha_trained`)** | Causal Finding |
| :--- | ---: | ---: | ---: | :--- |
| **Phase 3 Held-Out (`n=24`, 36 part.)** | PPL `12793.13` / `0.0%` | Random: PPL `558307.51` / `0.0%` | **PPL `2.02` / `66.7%`** (Oracle `1.35` / `70.8%`) | Facts reside exclusively in Disk-KV; wrong partition breaks retrieval |
| **Phase 6 Multi-Hop + CB (`n=48`, 78 part.)** | PPL `10046.09` / `0.0%` | Random: PPL `423135.17` / `0.0%` | **PPL `6.06` / `68.8%`** (CB `66.7%`, 2-Hop `33.3%`) | `memory_v2.pt` raises `phase3` (`16.7%`) by `+52.1 pp` |
| **Phase 9A 10M-Token Store (`n=20`, `2,443` leaves)** | PPL `1734.38` / `0.0%` | Flat Scan: PPL `6.00` / `60.0%` | **PPL `1.59` / `85.0%`** (`R@2 = 100.0%`, `24.54×` route) | Sustained superiority across `19.68 GiB` NVMe & `0` prompt inj. |

### 13.2 Coherent Sleep Re-Prefill vs. Isolated 64-Token Islands

- **Phase 4 (`STUDY-005`, Ablation 4A after 30% partition mutation):** Isolated 64-token chunks without cross-chunk causal context achieve `PPL 69.99` (`CE 4.2484`), whereas coherent sleep re-prefill (`coherence_version 1 -> 2`) cuts perplexity by **`-73.5%`** to **`PPL 18.58`** (`CE 2.9219`; `alpha = 0`: `PPL 416.18`).
- **Phase 5 (`STUDY-006`, 10M Scale):** Isolated 64-token chunks in the flat index plateau at `PPL 27.59` / `30.0%` recall, whereas coherently prefilled Infinite-Disk-KV-Cache partitions reach `PPL 8.05` / `45.0%` with `phase3_memory.pt` and **`PPL 1.59` / `85.0%`** with `memory_v4.pt`.

### 13.3 1-Epoch Micro-Run vs. 6-Epoch Full Training (`memory_v4.pt`)

| Training & Evaluation Metric | 1-Epoch Micro-Checkpoint (`SHA 624c0b5fc8823ee4`) | **6-Epoch Full Training (`SHA 7ba95ccf158d3c94`)** | Causal Impact |
| :--- | ---: | ---: | :--- |
| Epochs / Optimizer Steps / Training Time | `1` / `67` / `215.89 s` | **`6` / `438` / `1557.61 s`** | Full convergence with `0` NaN rollbacks |
| Evidence Calibration (`train_evidence` / `val_acc`) | `4` examples / `25.0%` | **`36` examples (+ multi-rule distractors) / `50.0%`** | `+25.0 pp` evidence discrimination gain |
| Living-City Fact-Checker (`N=250`) F1 / All-FAR | `78.10%` / `4.0%` (`FAIL`) | **`79.19%` / `0.0%` (`100.0%` Prec, `PASS`)** | False acceptance rate completely eliminated |
| Living-City Inter-Day Stability (Day 4→5) | `21.68%` (`FAIL`) | **`27.71%` (`PASS`)** | Surpasses Phase-8 baseline (`27.22%`) |
| 10M Exact Recall / Router@2 / Live Decode | `85.0%` / `100.0%` / `41.13 tok/s` | **`85.0%` / `100.0%` / `40.18 tok/s`** | 10M scaling fully preserved (`PPL 1.59`) |

### 13.4 Option-B Ablation (`max_base_chars=54`): Empirical Proof of the `576`-Token `SharedPartition` Trade-Off

| Variant (Identical 6-Epoch Checkpoint `7ba95ccf158d3c94`) | Day-5 Grounding (`>= 33.3%`) | Inter-Day Stab. (`> 27.2%`) | Coding Cross-Day (`100%`) | Fact All-FAR (`<= 2.5%`) | Gates |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **Base 6-Epoch Run (`UTC 18:03:34Z`)** | `50.00%` (`PASS`) | `37.39%` (`PASS`) | `71.43%` (`5/7`, `FAIL`) | `0.81%` (`PASS`) | `15 / 16` |
| **Option-B Ablation: Self-Trace Compaction `max_base_chars=54` (`UTC 18:45:05Z`)** | **`25.00%` (`FAIL`)** | `28.23%` (`PASS`) | `85.71%` (`6/7`, `FAIL`) | `0.00%` (`PASS`) | `14 / 16` |
| **Final Freeze: Self-Trace Compaction Reverted (`UTC 19:15:57Z`)** | **`33.33%` (`PASS`)** | **`27.71%` (`PASS`)** | **`85.71%` (`6/7`, `FAIL`)** | **`0.00%` (`PASS`)** | **`15 / 16`** |

This ablation directly isolates the fixed 9-chunk (`576`-token) `SharedPartition` capacity trade-off: CamelCase identifier protection (`distiller.py`), generic fact-wrapper KV compaction (`shared_partition.py`), and neutral identifier faithfulness (`personas.py`) permanently resolved `d1_ledger_idempotency` (`5/7 -> 6/7 = 85.71%`), whereas aggressively compacting self-traces (`max_base_chars=54`) halved narrative grounding (`50.0% -> 25.0%`) without closing the missing `CycleError` symbol in `d2_dag_topo_priority`.

---

## 14. Discussion, Honest Limitations, Threats to Validity & Release Governance

### 14.1 Cross-Phase Synthesis (Phases 0–9)

<!-- BEGIN:SUMMARY -->
| Phase / Study | Key Finding (Verbatim from `research/results/*.json`) | Gate Verdict |
| :--- | :--- | :---: |
| **Phase 0 (`STUDY-001`)** | `moe8` load `7.448 s` (`15.36 GiB` GPU 0, `0.000 GiB` GPU 1), `41.27 tok/s` @ 128T / `25.42 tok/s` @ 65k, Prefix Cache `131.7×` GPU / `104.5×` DDR5 (`0 B` extra VRAM) | `PASS` |
| **Phase 1 (`STUDY-002`)** | Real 10M-Tok NVMe (`156,250` chunks, `19.67 GiB`), hydration `0.0210 s`, ΔVRAM `12.85 MiB`, route p50 `0.318 ms`, DDR5 `0.330 ms`, cold NVMe `0.979 ms` (`12/12` tests) | `PASS` |
| **Phase 2 (`STUDY-003`)** | Zero-Init exact `32/32`, 2-Seg CUDA Graph `40.12 tok/s` (`+2.77%`), extra VRAM `83.52 MiB`, L5–11 window `5.96 ms`, 4/4 live domain switches (`0` stalls) | `PASS` |
| **Phase 3 (`STUDY-004`)** | Frozen `moe8` (`hash_unchanged=True`), 4-way held-out (0 prompt inj.): `alpha=0` PPL `12793.1` → End-to-End PPL `2.02` (`66.7%` recall, Random `558308`), Router Top-1 `95.8%`, live `40.04 tok/s` | `PASS` |
| **Phase 4 (`STUDY-005`)** | Coherent re-prefill PPL `18.58` vs. 64T islands `69.99` (`-73.5%`), `top_k=2+Shared` (`log p`) PPL `1.71` / `70.8%` recall (`39.24 tok/s`), epistemics `0/0/0`, HTTP restart persistent | `PASS` |
| **Phase 5 (`STUDY-006`)** | 10M A/B: 3-Tier KV `0.270 ms` (`47.3×` vs. Flat), PPL `8.05` / `45.0%` vs. Flat `27.59` / `30.0%`, live `42.17 tok/s`; 10-cycle continual learning: error `90% → 30%`, C1 retention `100%`, hygiene `10/10` | `PASS` |
| **Phase 6 (`STUDY-007`)** | `memory_v2.pt` (L16 revived `tanh=+0.190`): 10M Recall **`85.0%`** (Pos 25% `50%`), 10M PPL `2.00`, Router@2 `100.0%`, live `41.63 tok/s` (`0` misses), 2-Hop + Cross-Boundary far above Phase 3 | `PASS` |
| **Phase 7 (`STUDY-008`)** | Dual-GPU `cuda:1`: `DSpark` FP16 (`5.62 ms`, `0` BF16), Turing KV Cos `0.99959`, parallel GPU-0 `42.23 tok/s` (`+1.23%`, `0` misses), `serve.py` Dual-GPU persistent & both GPUs released | `PASS` |
| **Phase 8 (`STUDY-009`)** | Living-City OOD (5 days, LM Studio 8 NPCs/langs, 0 prompt history): Coding `37.5%`, Fact F1 `61.5%`, live `39.93 tok/s`, hygiene `5/5`, `0` NaNs/OOMs | `PASS` |
| **Phase 9 (`STUDY-010`)** | `memory_v4.pt` (Token Gate + 7-Lang Router + Dual-Shared): 10M Recall **`85.0%`** (R@2 `100.0%`), JA Echo **`0.0%`**, NPC Route/Rec `75.0%`/`75.0%`, Fact F1 `79.2%`, Code `75.0%`, Grounding `33.3%` | `FAIL` |
<!-- END:SUMMARY -->

Across ten cumulative empirical studies (`STUDY-001` through `STUDY-010`), five architectural mechanisms proved decisive for cleanly decoupling a frozen 15B sparse MoE backbone from million-token Disk-KV memory on consumer hardware:
1. **Selective 4-Layer INT8 Persistence + Semantically Clustered FP32 GPU Tree:** Compresses the GPU-0 index by `61.9×` vs. flat chunk tables with sub-millisecond routing at 10M (and 50M index-stress) tokens.
2. **Balanced 4-Layer Curriculum (`memory_v2.pt` → `memory_v4.pt`) + `log(p_router)` Packing + Coherent Sleep Re-Prefill:** Revives Layer 16, raises 10M exact recall to `85.0%` (`PPL 1.59` with `memory_v4.pt`, `100%` Router@2, `40.18 tok/s` live decode), and eliminates both cross-partition softmax interference and isolated 64-token chunk fragmentation.
3. **Quarantine Discipline, External Ground-Truth Anchors & Atomic Windows Two-Phase Commits:** Prevent echo-chamber drift and filesystem corruption across persistent restarts and multi-cycle continual learning (`0.0%` NPC Rumor-FAR, `0.0%` All-FAR, `100.0%` precision).
4. **Asymmetric Dual-GPU Split (`cuda:0` Ampere Decode + `cuda:1` Turing `DSpark` FP16 & 2D-Tiled Background Sleep):** Fully overlaps sleep consolidation with live online serving (`+1.23%` throughput delta, `0` misses, `58.8 ms` atomic manifest flip).
5. **Learned Per-Token Relevance Gate (`g_l(t) ∈ [0,1]`) + 6-Epoch Joint Training + Stratified Dual `SharedPartition` (`STUDY-010`):** Resolves the OOD fluency-vs.-recall trade-off (`g_recall = 0.889` vs. `g_irr = 0.137` / `g_ja = 0.106`, `+2.001 MiB`), drops Japanese echo from `100%` to `0.0%`, and achieves Day-5 NPC routing `75.0%` / recall `75.0%`, Fact F1 `79.19%` (`0.0%` All-FAR, `100.0%` precision), coding `50.0%` 1st-try / `75.0%` final / `85.71%` (`6/7`) cross-day recall, Day-5 grounding `33.33%`, inter-day stability `27.71%`, and `39.81 tok/s` live decode.

### 14.2 Honest Limitations, Threats to Validity & Release Governance

In strict adherence to our research constitution, all known limits, validity threats, and governance decisions are stated explicitly:
1. **Single Open Sub-Criterion & `576`-Token `SharedPartition` Capacity Trade-Off (`STUDY-010`, `15 / 16` Gates, `ok: false`):** In the final Option-A freeze, `gate_9b_coding_final_ge_75` achieves `75.0%` final pass rate (`6/8`) and improves Day-5 cross-day recall to **`85.71%` (`6/7`, resolving `d1_ledger_idempotency`)** — only `d2_dag_topo_priority` still misses the verbatim exception name `CycleError` (`NullCheck`). As shown in Ablation 13.4, rare verbatim symbol names directly compete with narrative self-experience traces inside the fixed `576`-token budget (`max_base_chars=54` halved Day-5 grounding from `50.0%` to `25.0%`).
2. **Strict Release Governance (`configs/runtime.yaml` vs. Release Candidate):** Because `STUDY-010` formally reports `ok: false` (`15 / 16`), `runtime.yaml` remains strictly pinned to the fully passed Phase-6 checkpoint **`memory_v2.pt`** (`SHA e1e62379cde7ac2c`, `runtime_yaml_updated: false`). **`memory_v4.pt`** (`SHA 7ba95ccf158d3c94`) is transparently documented as the Phase-9 Release Candidate in the [archived raw results](../results/) rather than silently promoted to production.
3. **Native `DSpark` Interface (Case 2 — Draft/Confidence Head Rather Than Standalone Chat LLM):** `MiniCPM5-15B-A2.5B-DSpark` (`Qwen3DSparkModel`, `428.6M` parameters) has no standalone `embed_tokens` or `lm_head`; it natively operates as a 5-layer speculative draft and neural confidence head over MiniCPM5 hidden states `[1, 7, 13, 19, 25]`. `System1Controller` uses this genuine Turing-FP16 architecture (`0` BF16, `5.62 ms` p50) honestly for calibrated uncertainty and action control.
4. **Hardware/Thermal Sensitivity, WDDM 1-Token Pipeline & VRAM Coexistence:** The non-blocking 1-token ping-pong pipeline eliminates Windows WDDM locks (`0` misses) while activating swaps at token $t+1$. Under continuous back-to-back GPU load without cooldown, RTX 3090 thermal clock throttling can pull decode slightly below `38 tok/s` (`37.88 tok/s` uncooled vs. `39.81 tok/s` from `55 °C`). When LM Studio (`~18.9 GiB`) occupies GPU 1, the pre-flight VRAM guard automatically falls back to sequential GPU-0 night sleep (`0.000 GiB` PyTorch on GPU 1, `0` OOMs).
5. **Threats to Validity (Synthetic 10M Background vs. Multi-Day Real Text & External NPC Stochasticity):** Gates 5A/6B/9A combine `156,250` physically written 132-KiB NVMe shards (`19.68 GiB`) with `20` real MiniCPM5 Pre-RoPE needles, complemented by Gates 8/9 (`STUDY-009`/`STUDY-010`) exercising `12,635` real multilingual LM Studio city tokens end-to-end across 5 days. Because external `gemma-4-26b-a4b-it` NPC replies introduce mild inter-run variance, all raw transcripts (`../results/study_010_city_transcripts.jsonl`) and metrics are archived verbatim.

### 14.3 Outlook

Future work targets (a) decoupling verbatim symbol/identifier memory slots from narrative self-trace budgets to resolve `d2_dag_topo_priority` (`CycleError`) without reducing grounding, (b) targeted verbatim symbol-fidelity calibration in `GatedMemoryHead` across `79+` leaves, and (c) multi-week 14-day marathon evaluations.

---

## 15. Reproducibility Appendix

### 15.1 Hardware & Software Snapshot (from `study_001` & `study_010` JSON)

| Component | Verified Specification |
| :--- | :--- |
| Operating System & CPU | `Windows-11-10.0.26200-SP0`, `32` logical CPU cores, `63.22 GB` DDR5 RAM |
| GPU 0 (`cuda:0`, Primary) | `NVIDIA GeForce RTX 3090` (`24 GB`, Ampere SM 8.6), Driver `610.47` |
| GPU 1 (`cuda:1`, Secondary) | `NVIDIA GeForce RTX 2080 Ti` (`22 GB`, Turing SM 7.5), Driver `610.47` |
| NVMe Storage | `1907.71 GB` total (`~251 GB` free before 10M runs; `19.68 GiB` peak for 10M shards) |
| Software Stack | `Python 3.14.5`, `PyTorch 2.12.0+cu126`, `CUDA 12.6`, `transformers 5.27.1` |
| External NPC Server (Phases 8–9) | LM Studio `gemma-4-26b-a4b-it` (`http://127.0.0.1:1234/v1`, `max_concurrency = 8`) |

### 15.2 Seeds, Config Hashes, Timestamps & CLI Commands Across All 10 Studies

| Study | Phase | Seed | Config Hash | Timestamp (UTC) | Gate CLI Command |
| :--- | :---: | :---: | :--- | :--- | :--- |
| `STUDY-001` | 0 | `42` | `30a942d11623c1e6` | `2026-12-14T15:35:18Z` | `gate-runner --phase 0` |
| `STUDY-002` | 1 | `42` | `30a942d11623c1e6` | `2026-12-14T15:43:40Z` | `gate-runner --phase 1` |
| `STUDY-003` | 2 | `42` | `543d9acb947dfc0a` | `2026-12-14T16:08:39Z` | `gate-runner --phase 2` |
| `STUDY-004` | 3 | `42` | `543d9acb947dfc0a` | `2026-12-14T16:42:28Z` | `gate-runner --phase 3` |
| `STUDY-005` | 4 | `42` | `12daa6e135a34ddb` | `2026-12-14T17:24:04Z` | `gate-runner --phase 4` |
| `STUDY-006` | 5 | `42` | `12daa6e135a34ddb` | `2026-12-14T18:00:44Z` | `gate-runner --phase 5` |
| `STUDY-007` | 6 | `202606` | `12daa6e135a34ddb` | `2026-12-14T18:29:25Z` | `gate-runner --phase 6` |
| `STUDY-008` | 7 | `42` | `d18a53e0729c43ca` | `2026-12-14T18:55:25Z` | `gate-runner --phase 7` |
| `STUDY-009` | 8 | `202608` | `d18a53e0729c43ca` | `2026-12-14T20:29:29Z` | `gate-runner --phase 8` |
| `STUDY-010` | 9 | `202609` | `1d86eacda7b30cd4` | `2026-12-15T19:15:57Z` | `gate-runner --phase 9 --config configs/runtime.yaml --benchmarks configs/benchmarks.yaml` |

### 15.3 SHA-256 Checksums of Checkpoints & Frozen Backbone

| Artifact | SHA-256 (Prefix 16 / Backbone 32) | Role / Governance Status |
| :--- | :--- | :--- |
| Frozen `moe8` Backbone | `c5f98258032fa3e3b4283c0d69873b18` | Bit-identical across all 10 studies (`weight_hash_unchanged: true`) |
| `data/prod/checkpoints/phase3_memory.pt` | `75c2b68e48937a6a` | Phase-3 Baseline (protected, bit-identical) |
| `data/prod/checkpoints/memory_v2.pt` | `e1e62379cde7ac2c` | **Active Production Checkpoint** in `configs/runtime.yaml` (Phase 6 `PASS`) |
| `data/prod/checkpoints/memory_v3.pt` | `fbc4f21b86be3f64` | Phase-8 KL-Fluency Checkpoint (protected, bit-identical) |
| `data/prod/checkpoints/memory_v4.pt` | `7ba95ccf158d3c94` | **Phase-9 Release Candidate** (6 epochs, `15/16` gates `PASS`) |
| `data/prod/checkpoints/memory_v4_1ep_bak.pt` | `624c0b5fc8823ee4` | 1-epoch micro-run backup (Ablation 13.3) |

### 15.4 Artifact Verification & LaTeX Build

All ten canonical raw JSON result files under [`../results/`](../results/) can be independently audited for exact gate counts, timestamps, config hashes, and hardware snapshots. To compile the arXiv/LaTeX edition locally or on Overleaf:

```bash
# Local TeX build (requires tectonic or latexmk)
tectonic research/papers/main.tex
# Or upload research/papers/infinite_disk_kv_latex_bundle.zip directly to Overleaf
```
