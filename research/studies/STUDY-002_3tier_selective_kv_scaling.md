# STUDY-002: Selective-Layer 3-Tier Disk-KV Scaling (10k → 10M Tokens NVMe + 50M Index Stress, Phase 1)

- **Study ID:** `STUDY-002`
- **Timestamp (UTC):** `2026-12-14T15:43:40Z`
- **Config Hash:** `30a942d11623c1e6`
- **Seed:** `42`
- **Raw Data:** [`study_002_3tier_selective_kv_scaling.json`](../results/study_002_3tier_selective_kv_scaling.json)
- **Figure:** [`study_002_scaling.png`](../figures/study_002_scaling.png)
- **Gate-1 Verdict:** `ok: true` (`8 / 8` gates `PASS`)

---

## 1. Research Question & Hypothesis

**Research Question:** Do The 3-tier Disk-KV architecture's selective 4-layer INT8 Disk-KV store (layers `{12, 16, 20, 24}`, `132 KiB`/chunk, 4-KiB/32-KiB aligned), unlimited hierarchical FP32 GPU centroid tree, and fixed `8 MiB` double-buffer physically scale to **10,000,000 tokens** (`156,250` chunks = `19.67 GiB` on NVMe) with constant GPU-0 VRAM (`< 16 MiB` target, `< 64 MiB` hard cap), `< 1.5 s` cold hydration, `< 1.0 ms` tree routing, and `< 0.5 ms` (pinned DDR5) / `< 2.0 ms` (cold direct-IO NVMe miss) async fetch for `16` chunks (`1,024` tokens = `2.06 MiB`) — comfortably inside the `~5.7 ms` Layer `5..11` prefetch window?

**Hypothesis:** Selective 4-layer storage, pure FP32 centroid GPU indexing (`0` `surface_tokens` in VRAM), 4-KiB-aligned Windows Direct-IO reads (`FILE_FLAG_NO_BUFFERING`) into pinned DDR5 staging buffers, and vectorized GPU dequantization on a dedicated CUDA copy stream satisfy all Gate-1 scaling and crash-recovery invariants.

---

## 2. Methodology & Exact Reproducibility

- **CLI Command:** `gate-runner --phase 1`
- **Configuration:** `configs/runtime.yaml` + `configs/benchmarks.yaml` (Hash `30a942d11623c1e6`)
- **Hardware:** GPU 0 `NVIDIA GeForce RTX 3090` (`23.9995 GiB`), Host RAM `63.22 GiB`, NVMe (`252.15 GiB` free before benchmark, `252.15 GiB` free after cleanup).
- **Unit Tests (`pytest`):** `12 / 12` passed (`2.33 s`) — including 4-phase crash injection (`during_tmp_write`, `after_journal_write`, `before_manifest_replace`, `after_manifest_replace`) and unlimited re-sharding past `> 160` leaves.
- **Scale Points:** Physical creation of `156,250` valid `132-KiB` chunks (`2,442` leaf partitions `Partition_<node_id>_v1.kv8`) under `data/bench/phase1_10m` measured sequentially at `10k`, `3.2M` (`50,000` chunks), and `10M` (`156,250` chunks), followed by a `50M`-token index stress test (`12,208` leaves, depth `3`).
- **Cold-NVMe Integrity:** All cold NVMe fetch benchmarks explicitly bypass the Windows OS page cache via Win32 `CreateFileW(..., FILE_FLAG_NO_BUFFERING)` over randomly sampled leaves across the entire `19.67 GiB` store (`bypass_warm_tier=True`).

---

## 3. Measured Results (Verbatim from `study_002_3tier_selective_kv_scaling.json`)

| Scale | Chunks (64 Tok) | Leaves (Depth) | NVMe Size | GPU-0 Centroids | GPU-0 VRAM Delta (incl. Buffer) | Hydration | Routing p50 / p99 | Fetch DDR5 p50 | Fetch NVMe Cold p50 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **10k** | `160` | `3` (Depth `1`) | `0.020 GiB` | `0.003 MiB` | `10.068 MiB` | `0.0667 s` | `0.135 / 0.608 ms` | `0.346 ms` | `0.828 ms` |
| **3.2M** | `50,000` | `782` (Depth `2`) | `6.294 GiB` | `0.789 MiB` | `10.854 MiB` | `0.0101 s` | `0.344 / 0.721 ms` | `0.327 ms` | `0.936 ms` |
| **10M** | `156,250` | `2,443` (Depth `2`) | `19.669 GiB` | `2.464 MiB` | `12.852 MiB` | `0.0210 s` | `0.318 / 0.772 ms` | `0.330 ms` | `0.979 ms` |
| **50M Index Stress** | `781,250` | `12,208` (Depth `3`) | `— (Index-Only)` | `12.311 MiB` | `22.454 MiB` | `0.0280 s` | `0.524 / 1.013 ms` | `—` | `—` |

### Gate-1 Criteria Breakdown (`10M` Tokens)

| Gate-1 Criterion | Measured Value | Limit | Status |
| :--- | ---: | :--- | :---: |
| Unit Tests (`test_storage_atomic.py`, `test_tree_reshard.py`) | `12 / 12` | `100%` pass | PASS |
| Cold-Start Hydration (10M Tokens) | `0.0210 s` | `< 1.5 s` | PASS |
| Total GPU-0 VRAM Delta @ 10M (Centroids + `8 MiB` Double-Buffer + H2D Scratch) | `12.852 MiB` | `< 16 MiB` target / `< 64 MiB` hard | PASS |
| Pure VRAM Growth `10k → 10M` Tokens (`1,000×` more context) | `2.784 MiB` | `< 16 MiB` target / `< 64 MiB` hard | PASS |
| Tree Routing p50 over `2,443` Leaves (FP32) | `0.318 ms` (p99 `0.772 ms`) | `< 1.0 ms` | PASS |
| Async Fetch `2.06 MiB` from Pinned DDR5 (p50 / p99) | `0.330 / 0.453 ms` | `< 0.5 ms` | PASS |
| Async Fetch `2.06 MiB` from Cold NVMe Direct-IO (p50 / p99) | `0.979 / 1.292 ms` | `< 2.0 ms` (vs. `5.7 ms` window) | PASS |

![Study 002 3-Tier Selective-Layer KV Scaling](../figures/study_002_scaling.png)

---

## 4. Ablations & Controls

1. **Tier Comparison (`Pinned DDR5` vs. `Unbuffered Direct-IO NVMe` at 10M Tokens):** A warm-tier pinned DDR5 hit (`0.330 ms` p50 including H2D and GPU dequantization) is `2.96×` faster than a genuine cold NVMe miss (`0.979 ms` p50). Both fall well inside the `~5.7 ms` Layer `5..11` prefetch window.
2. **Scaling Ablation (`10k` → `3.2M` → `10M` → `50M Index`):** Between `10k` tokens (`10.068 MiB`) and `10M` tokens (`12.852 MiB`), GPU-0 VRAM grows by only `2.784 MiB` — scaling long-term context by `1,000×` costs just `2.78 MiB` of FP32 centroids. Even at `50M` tokens (`12,208` leaves, depth `3`), the full GPU index requires only `12.31 MiB` at `0.524 ms` routing latency.
3. **Crash-Recovery Control (Two-Phase Commit):** Deterministic fault injection at all four transaction boundaries proves `0` corrupted files, exact SHA-256 rollback before manifest swap, and clean orphan cleanup after manifest swap.

---

## 5. Honest Error, Risk & Limitation Analysis

- **Cold-NVMe Tail Latency (`p99 = 1.292 ms`):** Occasional NVMe garbage-collection or NTFS metadata spikes can exceed p50. Anti-Implosion Invariant 5 deterministically protects decode: if `ready_event.query()` returns `False` before Layer 12, Layer 12 continues stall-free on Front-Buffer A (`0` `cudaDeviceSynchronize()` calls in the critical path).
- **PCIe ASPM Idle Observation (RTX 3090):** Without active GPU load, Windows WDDM downclocks RTX 3090 after ~10 s idle from PCIe Gen 4 (`16 GT/s`, `DDR5_p50 ~0.30 ms`) to PCIe Gen 1 (`2.5 GT/s`, `DDR5_p50 ~1.0–2.4 ms`), honestly archived in the archived diagnostic logs (`../results/`) and `study_002_run4_pcie_gen1_aspm.json`. Under active decode (`pcie_link_gen = 4`), the link stays continuously at Gen 4.
- **Synthetic KV Data in Phase 1:** The `19.67 GiB` benchmark shards use realistically scaled INT8 KV distributions and exact 4-KiB headers with round-trip verification rather than live MiniCPM5 hidden states (real backbone coupling begins in Phases 2–3).
- **Temporary Shard Cleanup:** All `19.67 GiB` of temporary shards under `data/bench/phase1_10m` were cleanly removed after saving all JSON, CSV, study, and figure artifacts (`cleaned_up: True`).
