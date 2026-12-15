# STUDY-005: Biological Sleep Subagent, Coherent Re-Prefill, Top-k Packing & Epistemics (Phase 4)

- **Study ID:** `STUDY-005`
- **Timestamp (UTC):** `2026-12-14T17:24:04Z`
- **Config Hash:** `12daa6e135a34ddb`
- **Seed:** `42`
- **Raw Data:** [`study_005_sleep_reprefill_epistemics.json`](../results/study_005_sleep_reprefill_epistemics.json)
- **Figure:** [`study_005_sleep_epistemics.png`](../figures/study_005_sleep_epistemics.png)
- **Gate-4 Verdict:** `ok: true` (`7 / 7` gates `PASS`)

---

## 1. Research Question & Hypothesis

**Research Question:** Does biological sleep re-prefilling (`the offline coherent re-prefill engine`) after a 30% partition mutation reliably prevent coherence degradation compared to isolated 64-token islands (Anti-Implosion Invariant 4), does Top-`k` (`k = 2`) multi-partition packing plus `SharedPartition` inside the fixed `1,024`-token buffer improve held-out retrieval with `< 8%` CUDA-Graph overhead, do epistemic quarantine, identifier protection, and global SHA-256 artifact locking (Invariant 7) hold live, and does the OpenAI-compatible HTTP server persist full state cleanly across a complete stop/restart cycle?

**Hypothesis:**
1. Coherent re-prefilling of surviving episodes preserves causal cross-sentence binding across 64-token chunk boundaries and yields markedly lower perplexity than isolated 64-token islands.
2. Packing `top_k = 2` routed leaves + `SharedPartition` with `log(p_router)` slot biases inside the fixed `1,024`-token double-buffer eliminates Phase-3 Top-1 boundary misses without changing CUDA-Graph tensor shapes (`< 8%` decode overhead).
3. Unverified claims stay strictly in `quarantine/`, SHA-256 artifact changes lock `v1` globally across all sessions before sleep, and sleep atomically swaps in `v2` (`0` stale/rejected remnants).

---

## 2. Methodology & Exact Reproducibility

- **CLI Command:** `gate-runner --phase 4`
- **Configuration:** `configs/runtime.yaml` + `configs/benchmarks.yaml` (Hash `12daa6e135a34ddb`)
- **Hardware Snapshot:**
  - OS: `Windows-11-10.0.26200-SP0` | Python `3.14.5` | PyTorch `2.12.0+cu126` | CUDA `12.6` | Transformers `5.27.1`
  - GPU 0: `NVIDIA GeForce RTX 3090` (`23.9995 GiB` total)
  - GPU 1: `NVIDIA GeForce RTX 2080 Ti` (`21.9997 GiB` total, `0.000 GiB` during single-GPU `moe8`)
- **System-1 Backend (`the System-1 decision controller`):**
  - Local check `models/MiniCPM5-15B-A2.5B-DSpark`: `dspark_available_locally = False` at Phase 4 time.
  - Active backend: `calibrated_policy` (swappable `System1Controller` interface; native `DSpark` FP16 on `cuda:1` is later activated in Phase 7 without refactoring).

---

## 3. Measured Results (Verbatim from `study_005_sleep_reprefill_epistemics.json`)

### 3.1 Gate 4A — Coherent Sleep Re-Prefill vs. Isolated 64-Token Islands (30% Mutation)

- **Setup:** `10` multi-sentence episodes spanning 64-token chunk boundaries; `3` (`30%`) rejected prior to sleep; `7` surviving episodes (`821` tokens) coherently re-prefilled via `SleepSubagent.run_sleep_cycle()`.
- **Atomic NVMe Swap:** `coherence_version` `1 -> 2`, `remaining_stale = 0`, `remaining_rejected = 0`, `shared_unverified_count = 0`.

| Condition (7 Surviving Cross-Sentence Queries, 0 Prompt Injection) | CE Loss | Held-Out PPL | Exact Recall (%) | Token Acc (%) |
| :--- | ---: | ---: | ---: | ---: |
| `alpha = 0` Baseline (No Memory) | `6.0311` | `416.18` | `0.0%` (`0/7`) | `4.8%` |
| Isolated 64-Token Islands (No Cross-Chunk Context) | `4.2484` | `69.99` | `0.0%` (`0/7`) | `40.5%` |
| **Coherent Sleep Re-Prefill (NVMe v2 INT8)** | `2.9219` | `18.58` | `0.0%` (`0/7`) | `44.0%` |

- **PPL Gain of Coherent Re-Prefill vs. Isolated 64-Token Islands:** `-73.46%` (vs. `alpha = 0`: `-95.54%`).

### 3.2 Gate 4B — Top-`k` Multi-Partition Packing + `SharedPartition` (24 Phase-3 Held-Out Episodes, 36 Partitions)

| Packing Mode (Fixed `1,024`-Token Buffer) | Router Recall@k | Held-Out PPL | Exact Recall (%) | Token Acc (%) | Max Packed Tok | Live Decode (tok/s) | Overhead vs. Phase 0 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `top_k = 1` (Phase-3 Reference) | `95.8%` | `1.99` | `66.7%` (`16/24`) | `84.7%` | `55` | `39.75` | `+3.68%` |
| `top_k = 2` (Unweighted Control, no `log(p)`) | `100.0%` | `30.83` | `25.0%` (`6/24`) | `51.4%` | `107` | `—` | `—` |
| `top_k = 2` (Router-Weighted `log(p_router)`) | `100.0%` | `1.70` | `70.8%` (`17/24`) | `85.8%` | `107` | `—` | `—` |
| **`top_k = 2 + SharedPartition` (`log(p_router)`)** | `100.0%` | `1.71` | `70.8%` (`17/24`) | `85.8%` | `176` | `39.24` | `+4.90%` |

- **Live CUDA-Graph Stability (`top_k = 2 + SharedPartition`):** `0` deadline misses, `0` NaNs, all packed chunks strictly `<= 1,024` tokens.

### 3.3 Gate 4C — Live Epistemics, Anti-Echo-Chamber & SHA-256 `v1 -> v2`

- **Quarantine Isolation:** `shared_unverified_chunks = 0` (strict zero invariant verified).
- **Anti-Echo-Chamber (`Hyperion-404`: wrong `wrongzone` → correction `emerald`):**
  - Blocked before sleep: `rejected_blocked_before_sleep = 1`
  - Physically purged after sleep: `rejected_purged_after_sleep = 1`, `remaining_rejected = 0`
  - Live post-sleep recall: corrected `emerald` PPL `1.00` (`exact = True`) vs. refuted `wrongzone` PPL `485165195.41`.
- **SHA-256 Artifact `v1 -> v2` (`Chronos-512`: `amber` → `cobalt`):**
  - Immediate cross-session global lock before sleep: `blocked_all_sessions_before_sleep = True`
  - Post-sleep: `remaining_stale = 0`, `coherence_version = 2`, `v2` (`cobalt`) PPL `1.03` (`exact = True`) vs. stale `v1` (`amber`) PPL `141462.76`.
- **Identifier Protection:** `protected_blocks = 1` (`service_002` / `VEXA-ALPHA-941` and `service_003` / `VEXA-BETA-942` kept strictly separate).

### 3.4 Gate 4D — OpenAI-Compatible HTTP Server & Stop/Restart Persistence

- **Subprocess Run 1 → Stop → Restart Run 2 (same `--data-dir`):**
  - Exit codes: Run 1 `0`, Run 2 `0`
  - Persisted manifest state: `commit_seq 2 == 2`, `tree_leaves = 1`, `shared_rules = 1`, `shared_unverified = 0`
  - Live post-restart query (`Solstice-901`): reply `"ZX-901 VX-901 ZX-901"`, `response_telemetry.active_front_partitions = [1, 900001]`, `decode_tok_s = 42.40 tok/s`, `deadline_misses = 0`, `nan_count = 0`, GPU 1 `0.000 GiB`, GPU 0 after stop `0.008 GiB`.

![Study 005 Biological Sleep, Top-k Packing and Epistemics](../figures/study_005_sleep_epistemics.png)

---

## 4. Ablations & Analysis

1. **Why Coherent Re-Prefill Outperforms Isolated 64-Token Islands (Gate 4A):** Once an episode crosses a 64-token chunk boundary (subject definition in chunk 0, anaphoric reference in chunk 1), isolated 64-token islands lose causal self-attention binding (`PPL = 69.99`, token acc `40.5%`). Coherent sleep re-prefill restores cross-chunk binding (`PPL = 18.58`, token acc `44.0%`, `-73.5%` PPL). Exact greedy recall staying at `0.0%` in both conditions honestly reflects 7-way template interference inside a single unsplit `821`-token leaf — empirically motivating `resharder.py` splitting.
2. **Effect of Top-`k` (`k = 2`) + `SharedPartition` & Role of `log(p_router)` Prior (Gate 4B):** Without router priors (unweighted `top_k = 2` control: PPL `30.83`, exact recall `25.0%`), blindly mixing two domain-similar Pre-RoPE partitions induces heavy softmax interference (honestly archived as Run 1). Propagating `log(p_router)` priors via the fixed `8-KiB` `slot_biases` buffer lifts router hit rate to `100.0%` and lowers held-out PPL from `1.99` to `1.70` (`1.71` with `SharedPartition`, exact recall `70.8%`) at `+4.90%` live decode overhead and `0` deadline misses.

---

## 5. Honest Error, Risk & Limitation Analysis

- **Local `DSpark` 0.4B Absence at Phase 4 Time:** At Phase 4 completion, only `MiniCPM5-15B-A2.5B` was present locally; `System1Controller` therefore ran honestly on `calibrated_policy` (`0.000 GiB` GPU 1) until `MiniCPM5-15B-A2.5B-DSpark` was installed and verified in Phase 7 (`STUDY-008`).
- **Single-GPU Sleep Serialization:** In single-backbone mode, sleep re-prefill runs under `runtime._op_lock` on GPU 0; full parallel background sleep on GPU 1 (`moe8` shadow in Turing FP16) is activated and proven in Phase 7 (`STUDY-008`).
- **Pre-RoPE Softmax Competition Under Multi-Partition Packing:** Sharing the fixed `1,024`-token buffer between `SharedPartition` and `top_k = 2` leaves introduces mild softmax competition when overfilled; capping `shared_max_chunks` keeps dilution controlled.
