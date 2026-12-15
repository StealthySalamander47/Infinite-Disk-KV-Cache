# STUDY-004: Local `float32` Training of `MoE2LibrarianRouter` & 4× `GatedMemoryHead` (Phase 3)

- **Study ID:** `STUDY-004`
- **Timestamp (UTC):** `2026-12-14T16:42:28Z`
- **Config Hash:** `543d9acb947dfc0a`
- **Seed:** `42`
- **Raw Data:** [`study_004_gated_memory_head_training.json`](../results/study_004_gated_memory_head_training.json)
- **Trained Checkpoint:** `data/prod/checkpoints/phase3_memory.pt` (`SHA 75c2b68e48937a6a`)
- **Gate-3 Verdict:** `ok: true` (`12 / 12` gates `PASS`)

---

## 1. Research Question & Hypothesis

**Research Question:** Can `MoE2LibrarianRouter` and the four zero-init `GatedMemoryHead` modules (`{12, 16, 20, 24}`) be trained locally in `torch.float32` on a single RTX 3090 (GPU 1 = `0.000 GiB`) with a **100% frozen `moe8` backbone** such that on **completely unseen held-out episodes** (0% subject or answer overlap, **0 prompt injection**, facts existing solely as real 4-layer Pre-RoPE INT8 Disk-KV partitions on NVMe), the system achieves a large, reproducible perplexity drop and non-trivial exact fact recall relative to both **(A) `alpha = 0`** and **(D) Random/Wrong Partition** — without router collapse, without NaNs, and while preserving fast 2-segment CUDA-Graph live decode (`< 8%` overhead)?

**Hypothesis:** Running Layers `0..11` under `torch.no_grad()`, applying non-reentrant gradient checkpointing (`use_reentrant=False`) over Layers `12..27` with exact FP32 backward through frozen `Int8MoeExperts`, combining subspace warm-start at strict `alpha_l = 0.0` with coupled InfoNCE + load-balancing + jitter losses and differentiable `log(p_router)` attention biases, and enforcing NaN-rollback and collapse guards will smoothly open the memory gates from exact `0.0` and read unseen facts directly from compressed INT8 Disk-KV shards.

---

## 2. Methodology & Exact Reproducibility

- **CLI Command:** `gate-runner --phase 3`
- **Configuration:** `configs/runtime.yaml` + `configs/training.yaml` + `configs/benchmarks.yaml` (Hash `543d9acb947dfc0a`)
- **Hardware Snapshot:**
  - OS: `Windows-11-10.0.26200-SP0` | Python `3.14.5` | PyTorch `2.12.0+cu126` | CUDA `12.6` | Transformers `5.27.1`
  - GPU 0: `NVIDIA GeForce RTX 3090` (`23.9995 GiB` total)
  - GPU 1: `NVIDIA GeForce RTX 2080 Ti` (`21.9997 GiB` total)
  - Host RAM: `63.22 GiB` total (`41.87 GiB` available)
- **Leak-Free Dataset & Zero Prompt Injection (`the leak-free benchmark dataset builder`):**
  - **6 Domains:** `api_config, deployment_ops, finance_ledger, hardware_regs, bio_protocol, network_sec`
  - **Splits:** `72` Train / `18` Val / `24` Held-Out Test + `12` extra distractor partitions → `36` candidate partitions in the held-out tree.
  - **Leakage Audit:** `subject_overlap = 0`, `answer_value_overlap = 0`, `prompt_injection_leaks = 0` across all `126` episodes.
  - **Disk-KV Materialization:** `126` real 132-KiB INT8 Pre-RoPE chunks (`16.24 MiB`) written atomically to NVMe and decoded cleanly via `decode_chunk_to_fp16`.

---

## 3. Measured Results (Verbatim from `study_004_gated_memory_head_training.json`)

### 3.1 Training Trajectory (`float32`, Backbone 100% Frozen)

- **Backbone SHA-256 Fingerprint Before/After Training:** `c5f98258032fa3e3b4283c0d69873b18` == `c5f98258032fa3e3b4283c0d69873b18` (`weight_hash_unchanged = True`)
- **Training Duration / Optimizer Steps:** `256.88 s` / `108` steps (`6` epochs)
- **Peak GPU-0 VRAM During Training:** `17.042 GiB` | **GPU-1 VRAM:** `0.000 GiB`
- **NaN Rollbacks / Collapse Blocks / Total NaNs:** `0` / `0` / `0`

| Epoch | Train LM Loss | Train Route Loss | Val PPL | Val Exact Recall | Val Router Top-1 | Val Norm Entropy | `tanh(alpha)` L12 / L16 / L20 / L24 |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E0` | `12.4366` | `0.0000` | `251856.12` | `0.0%` | `77.8%` | `0.883` | `+0.000 / +0.000 / +0.000 / +0.000` |
| `E1` | `5.2470` | `1.5767` | `1.24` | `88.9%` | `100.0%` | `1.000` | `+0.219 / -0.161 / +0.295 / +0.262` |
| `E2` | `0.1760` | `0.2737` | `1.15` | `88.9%` | `100.0%` | `1.000` | `+0.260 / -0.085 / +0.343 / +0.378` |
| `E3` | `0.0159` | `0.1032` | `1.11` | `94.4%` | `100.0%` | `1.000` | `+0.212 / -0.008 / +0.303 / +0.401` |
| `E4` | `0.0013` | `0.0327` | `1.21` | `94.4%` | `100.0%` | `1.000` | `+0.166 / +0.025 / +0.292 / +0.403` |
| `E5` | `0.0002` | `0.0181` | `1.21` | `94.4%` | `100.0%` | `1.000` | `+0.161 / +0.029 / +0.290 / +0.404` |
| `E6` | `0.0002` | `0.0161` | `1.20` | `94.4%` | `100.0%` | `1.000` | `+0.161 / +0.028 / +0.291 / +0.404` |

![Study 004 Training Curves](../figures/study_004_training_curves.png)

### 3.2 Four-Way Control Ablation on Unseen Held-Out Episodes (`24` Episodes, `36` Partitions, 0 Prompt Injection)

| Condition | Held-Out CE Loss | Held-Out PPL | Exact Recall (%) | Token Acc (%) | Semantic Recall (%) | Code Recall (%) | Router Top-1 / Top-3 | Norm Entropy |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **(A) `alpha = 0` Baseline (No Memory)** | `9.4567` | `12793.13` | `0.0%` (`0/24`) | `17.4%` | `0.0%` | `0.0%` | `—` | `—` |
| **(B) Oracle Partition + `alpha_trained`** | `0.3012` | `1.35` | `70.8%` (`17/24`) | `86.8%` | `58.3%` | `83.3%` | `Oracle` | `—` |
| **(C) End-to-End Router + `alpha_trained`** | `0.7031` | `2.02` | `66.7%` (`16/24`) | `84.7%` | `58.3%` | `75.0%` | `95.8% / 100.0%` | `0.871` |
| **(D) Random / Wrong Partition + `alpha_trained`** | `13.2327` | `558307.51` | `0.0%` (`0/24`) | `13.9%` | `0.0%` | `0.0%` | `Wrong` | `—` |

- **PPL Reduction (C) End-to-End vs. (A) `alpha = 0`:** `-99.98%` (Oracle vs. `alpha = 0`: `-99.99%`)
- **PPL Reduction (C) End-to-End vs. (D) Random Partition:** `-100.00%`
- **Routing Jitter on Held-Out Queries (Untrained vs. Trained):** `0.7485` → `0.2495` (`-66.7%` reduction)

![Study 004 4-Way Held-Out Ablation](../figures/study_004_ablation.png)

### 3.3 Live 2-Segment CUDA-Graph Inference Check with `phase3_memory.pt` (`alpha_trained != 0`)

| Live Inference Metric | Measured Value | Gate-3 Criterion | Status |
| :--- | ---: | :--- | :---: |
| Decode Throughput @ 128 Tok (`phase3_memory.pt`, cadence 1) | `40.04 tok/s` (`+2.96%` vs. Phase 0 `41.27`) | `< 8.0%` overhead (`>= 37.97`) | PASS |
| GPU 0 / GPU 1 VRAM During Live Decode | `17.211 GiB` / `0.000 GiB` | GPU 1 == `0.000 GiB` | PASS |
| Stalls (`deadline_misses`) / NaNs in Live CUDA Graph | `0` / `0` | `0` / `0` | PASS |
| Live-Trace Routing Jitter per 100 Tokens (Phase 3 trained vs. Phase 2 untrained) | `5.04` vs. `46.54` (`6` switches / `119` tok) | Reduced function-word flicker | PASS |

---

## 4. Ablations & Fact-Type Analysis (`semantic_word` vs. `alnum_code`)

1. **Causal Proof Against Template Fitting ((C) vs. (D) & (A)):** Neither **(A) `alpha = 0`** (`0.0%` recall, PPL `12793.13`) nor **(D) Random/Wrong Partition** (`0.0%` recall, PPL `558307.51`) allows the frozen model to guess novel held-out facts — feeding a wrong partition in **(D)** actively worsens perplexity (`12793.13` → `558307.51`) because the trained memory heads inject foreign facts into the residual stream. Only the MoE-routed Pre-RoPE Disk-KV partition in **(C)** drops perplexity by `-99.98%` to `2.02` with `66.7%` exact recall (Oracle **(B)**: PPL `1.35`, `70.8%`).
2. **Fact-Type Differentiation Across 4 Selective Pre-RoPE Heads:**
   - **Structured Alphanumeric Codes (`alnum_code`, e.g., `QX-714`, `VX-628`):** Oracle recall `83.3%` (mean PPL `1.11`), end-to-end recall `75.0%` (mean PPL `1353.12` due to a single Top-1 router miss among 24 episodes).
   - **Rare Semantic Mineral/Element Names (`semantic_word`, e.g., `cobalt`, `obsidian`, `malachite`, `scandium`, `hafnium`):** Oracle and end-to-end recall `58.3%` (mean PPL `2.11` / `2.09` vs. `1513736.73` at `alpha = 0`), where multi-piece BPE rare nouns occasionally lose greedy Top-1 to nearby domain subtokens.

---

## 5. Honest Error, Risk & Limitation Analysis

- **Contrastive Router Collapse in Diagnostic Run 1 (archived in the archived diagnostic logs (`../results/`)):** An initial run using a detached epoch centroid bank (`base_centroids`) and single-episode load balancing collapsed from Epoch 2 (`train_route_loss -> 4.260`, `normalized_entropy -> 0.000`). The collapse guard properly blocked all 8 checkpoint commits. Switching to fully differentiable symmetric full-corpus CLIP InfoNCE + batch load balancing eliminated collapse completely (`collapse_blocks = 0`, held-out `router_top1 = 95.8%`, `router_top3 = 100.0%`, `normalized_entropy = 0.871`).
- **Sensitivity to Wrong Partitions (D) & Pre-RoPE Subword Boundaries:** Because trained `GatedMemoryHead` modules inject Disk-KV signals strongly (`tanh(alpha_24) = +0.401`), even one Top-1 miss (`1/24`) raises mean `alnum_code` PPL, while `router_top3` already reaches `100.0%` — motivating Top-`k` multi-partition packing in Phase 4.
- **Layer Specialization & Training Compute:** The model spontaneously opened Layers `24` (`+0.401`), `20` (`+0.303`), and `12` (`+0.212`) far more than Layer `16` (`-0.008`), which is later resolved by the Phase-6 curriculum (`memory_v2.pt`). Peak training VRAM (`17.042 GiB`) remained safely within the 24 GB RTX 3090 with `0.000 GiB` on GPU 1.
