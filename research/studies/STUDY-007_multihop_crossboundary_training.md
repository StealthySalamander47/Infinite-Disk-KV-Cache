# STUDY-007: Cross-Boundary & Multi-Hop Training (`memory_v2.pt`) + 10M-Token Recall Jump (Phase 6)

- **Study ID:** `STUDY-007`
- **Timestamp (UTC):** `2026-12-14T18:29:25Z`
- **Config Hash:** `12daa6e135a34ddb`
- **Seed:** `202606`
- **Raw Data:** [`study_007_multihop_crossboundary_training.json`](../results/study_007_multihop_crossboundary_training.json)
- **Figures:** [`study_007_recall_jump_10m.png`](../figures/study_007_recall_jump_10m.png), [`study_007_training_dynamics.png`](../figures/study_007_training_dynamics.png)
- **Gate-6 Verdict:** `ok: true` (`10 / 10` gates `PASS`)

---

## 1. Research Question & Hypothesis

**Baseline Diagnosis (Phases 3 & 5):** The initial checkpoint `phase3_memory.pt` (trained on only 72 short episodes `<= 50` tokens) achieved `45.0%` exact recall (`PPL 8.05`), `85.0%` router Recall@2, and `0.0%` at the `25%` cross-boundary position on the 10M-token benchmark (`2,443` leaves), while Layer 16 remained nearly closed (`tanh(alpha_16) = -0.008`).

**Hypothesis:** A warm-start span curriculum (`64/96 → 128 → 256 → 384` tokens) over a strictly leak-free multi-document / cross-boundary / multi-hop corpus with hard-negative mining (including hyperspherical background negatives), latent 2-hop centroid coupling, and 4-layer gate balancing will revive Layer 16 (`|tanh(alpha_16)| >= 0.08`), lift 10M exact recall to `>= 65%` (target `>= 75%`), close the `25%` cross-boundary hole (`>= 50%`), and boost 10M router Recall@2 to `>= 93%` — with `0` prompt injection and a bit-identical backbone.

---

## 2. Methodology & Exact Reproducibility

- **CLI Command:** `gate-runner --phase 6`
- **Warm-Start & Integrity:** Warm-started from untouched `data/prod/checkpoints/phase3_memory.pt` (`phase3_checkpoint_untouched = True`), exported to `data/prod/checkpoints/memory_v2.pt` (`SHA e1e62379cde7ac2c`), bit-identical backbone (`weight_hash_unchanged = True`), `0` NaNs, GPU 1 `0.000 GiB`.
- **Leakage Verification (`verify_v2_zero_leakage`):** `192` episodes audited, `0` internal overlaps, `0` overlap with Phase 3 and all 20 Gate-5A 10M needles, `0` prompt-injection leaks.
- **Hardware Snapshot:** OS `Windows-11-10.0.26200-SP0` | PyTorch `2.12.0+cu126` | CUDA `12.6` | GPU 0 `NVIDIA GeForce RTX 3090` (Peak Training VRAM `17.145 GiB`) | GPU 1 `NVIDIA GeForce RTX 2080 Ti` (`0.000 GiB`).
- **Full Unit-Test Suite:** `49 / 49` passed (`17.97 s`).

---

## 3. Measured Results (Verbatim from `study_007_multihop_crossboundary_training.json`)

### 3.1 Training Dynamics & 4-Layer Gate Balance (`memory_v2.pt`)

- **Training Duration:** `373.0 s` (`6` epochs, `135` optimizer steps, `0` NaN rollbacks, `0` collapse blocks).
- **Best Val PPL:** `1.814` | **Final `tanh(alpha_l)`:** `L12 = +0.1655`, **`L16 = +0.1900`** (Phase 3: `-0.0080`), `L20 = +0.2332`, `L24 = +0.3510`.

![Study 007 Training Dynamics & 4-Layer Gate Balance](../figures/study_007_training_dynamics.png)

### 3.2 Gate 6A — Multi-Document / Cross-Boundary / Multi-Hop Held-Out Eval (`48` Unseen Episodes, `78` Partitions, 0 Prompt Injection)

| Task Family (0 Prompt Injection) | (A) `alpha = 0` PPL / Recall | (B) `phase3_memory.pt` PPL / Recall | **(C) `memory_v2.pt` (End-to-End) PPL / Recall** | (D) Random PPL / Recall |
| :--- | ---: | ---: | ---: | ---: |
| **Single-Span Prose (Multi-BPE)** (`n=12`) | `80416.5` / `0.0%` | `7.88` / `33.3%` | **`1.69` / `83.3%`** | `1386241.3` / `0.0%` |
| **Single-Span Code/Spec** (`n=12`) | `3284.8` / `0.0%` | `13.90` / `33.3%` | **`1.16` / `91.7%`** | `370776.7` / `0.0%` |
| **Cross-Boundary (128–384 Tok)** (`n=12`) | `5674.3` / `0.0%` | `20413.41` / `0.0%` | **`3.30` / `66.7%`** | `229770.0` / `0.0%` |
| **Multi-Hop (2 Partitions)** (`n=12`) | `6795.4` / `0.0%` | `2196.96` / `0.0%` | **`207.31` / `33.3%`** | `271438.8` / `0.0%` |
| **Overall (`n=48`)** | `10046.09` / `0.0%` | `264.73` / `16.7%` | **`6.06` / `68.8%`** | `423135.17` / `0.0%` |

- **Router Metrics (`memory_v2.pt` over 78 partitions):** Top-1 `91.7%`, Top-2 `100.0%`, Multi-Hop Both-Hops-Retrieved **`66.7%`**, Norm Entropy `H = 0.862`.

### 3.3 Gate 6B — Apples-to-Apples 10M-Token Re-Run (`156,250` NVMe Chunks = `19.68 GiB`, Identical 20 Needles)

| 10M Metric (`2,443` Leaves, 0 Prompt Injection) | Phase 5 (`phase3_memory.pt`) | **Phase 6 (`memory_v2.pt`)** | Delta / Target |
| :--- | ---: | ---: | ---: |
| **10M Exact Recall (%)** | `45.0%` (`9/20`) | **`85.0%`** (`17/20`) | `+40.0 pp` (`>= 65%`) |
| **10M Held-Out PPL** | `8.05` | **`2.00`** | `-75.1%` (`< 8.05`) |
| **10M Token Accuracy (%)** | `74.58%` | **`95.42%`** | `+20.84 pp` |
| **10M Router Recall@1 / Recall@2** | `80.0%` / `85.0%` | **`90.0%` / `100.0%`** | `>= 93.0%` @2 |
| **10M Routing p50 / Speedup vs. Flat** | `0.270 ms` | **`0.266 ms`** (`44.7×`) | `< 1.5 ms` |
| **Live 10M CUDA-Graph Decode (tok/s)** | `42.17` (`0` misses) | **`41.63`** (`0` misses) | `>= 38.0 tok/s` |
| **GPU-0 ΔVRAM (`100k → 10M` Growth) / Cold Start** | `24.99 MiB` / `0.0050 s` | **`24.99 MiB`** (`+14.90 MiB`) / `0.0048 s` | `< 64 MiB` / `< 1.5 s` |

**Position Breakdown at 10M Tokens (0/25/50/75/100%):**

| Memory Position | Phase 5 (`phase3_memory.pt`) | **Phase 6 (`memory_v2.pt`)** | Gain |
| :--- | ---: | ---: | ---: |
| Position `0%` | `50.0%` | **`100.0%`** | `+50.0 pp` |
| Position `25%` | `0.0%` | **`50.0%`** | `+50.0 pp` |
| Position `50%` | `50.0%` | **`75.0%`** | `+25.0 pp` |
| Position `75%` | `100.0%` | **`100.0%`** | `+0.0 pp` |
| Position `100%` | `25.0%` | **`100.0%`** | `+75.0 pp` |

![Study 007 10M Recall Jump & Task Breakdown](../figures/study_007_recall_jump_10m.png)

---

## 4. Ablations & Analysis

1. **Closing the `25%` Cross-Boundary Hole:** Explicit training on coherently prefilled 128–384-token episodes with anaphoric target resolution and hard-negative InfoNCE (including 256 hyperspherical background negatives) boosted 10M Router Recall@2 over `2,443` leaves from `85.0%` to `100.0%`, while all four active memory heads (including revived Layer 16 `tanh(alpha_16) = +0.1900`) lifted 10M exact recall from `45.0%` to `85.0%` and raised Position `25%` from `0.0%` to `50.0%`.
2. **True 2-Hop Composition Without Prompt Injection:** On unseen multi-hop episodes requiring composition across two separate Disk-KV partitions, `memory_v2.pt` drops perplexity from `2196.96` (`phase3_memory.pt`) to `207.31` and raises exact recall from `0.0%` to `33.3%` (random control `0.0%`).

---

## 5. Honest Error, Risk & Limitation Analysis

- **2-Hop Latency Under Latent Centroid Expansion:** Pure centroid-space 2-hop expansion (`q -> Hop 1 -> Hop 2`) requires a second `tree.route()` lookup (`~0.27 ms` on GPU); deeper 3+-hop chains would lengthen lookahead, whereas 2–3 medium partitions pack cleanly inside the fixed `1,024`-token buffer.
- **Residual Rare Multi-Piece BPE Errors:** A small fraction of rare multi-piece technical nouns or dense cross-boundary spans still show minor final-subtoken drift despite large perplexity drops.
- **Identical 10M Background Methodology:** Gate 6B reproduces the exact Gate-5A 10M NVMe corpus (`156,250` real 132-KiB chunks + 20 real MiniCPM5 Pre-RoPE needles) for a strict apples-to-apples before/after proof.
