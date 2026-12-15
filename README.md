# Infinite-Disk-KV-Cache — MoE-Coupled Hierarchical 3-Tier Selective-Layer Disk-KV Memory

> **Status (`v1.0-paper-freeze`):** `Phases 0–8: 79/79 Gates PASS` | `Phase 9 RC: 15/16 Gates PASS` | `Total: 94/95` | `Verified Invariant Tests: 76/76` | `0 NaNs` | `Backbone 100% Frozen`

> **Repository Scope:** This repository contains **exclusively the scientific technical report, formal empirical studies (`STUDY-001` through `STUDY-010`), measurement figures, and untouched raw JSON/CSV/JSONL benchmark proofs**. Proprietary source code and training pipelines are maintained separately in a private repository.

**Infinite-Disk-KV-Cache** is a selective-layer 3-tier Disk-KV memory architecture for locally operated sparse Mixture-of-Experts language models (`MiniCPM5-15B-A2.5B`, `moe8`) that strictly decouples **parametric reasoning** (a bit-identically frozen FFN-MoE backbone) from **long-term KV memory** (a semantically partitioned 3-tier Disk-KV hierarchy spanning **VRAM → Pinned DDR5 → NVMe**) — with zero flat text RAG, zero prompt injection, and constant GPU-0 VRAM scaling up to **10 million tokens** (`19.68 GiB` real NVMe shards, `2.464 MiB` GPU centroid tree).

### Scientific Report & Empirical Evidence
- **Scientific Technical Report (PDF, complete with tables, equations & all 14 figures):** [`research/papers/Infinite_Disk_KV_Cache_Report.pdf`](research/papers/Infinite_Disk_KV_Cache_Report.pdf)
- **Scientific Technical Report (Markdown, GitHub-readable):** [`research/papers/manuscript.md`](research/papers/manuscript.md)
- **LaTeX / arXiv Source & BibTeX:** [`research/papers/main.tex`](research/papers/main.tex) · [`research/references.bib`](research/references.bib)
- **Ready-to-Compile Overleaf / arXiv Bundle:** [`research/papers/infinite_disk_kv_latex_bundle.zip`](research/papers/infinite_disk_kv_latex_bundle.zip)
- **Formal Empirical Studies (`STUDY-001`–`STUDY-010`):** [`research/studies/`](research/studies/)
- **Raw Measurement Proofs (JSON / CSV / JSONL):** [`research/results/`](research/results/)
- **License:** [`LICENSE`](LICENSE) (Apache-2.0) · **Citation:** [`CITATION.cff`](CITATION.cff)

---

## Architecture Overview

### Real-Time Dataflow per Decode Token (Layers 0–27)

```text
Layer 0       : Dense Layer (MiniCPM5-15B-A2.5B, 100% frozen, moe8)
Layer 1       : MoE Layer 1 (160 FFN experts, Top-16 + 1 shared)
Layer 2–4     : Forward hook extracts Top-16 router logits g_{2..4} + hidden state h_4
                -> MoE-to-KV Router (float32, cuda:0)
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

### Core Properties (8 Anti-Implosion Invariants)
- **Constant VRAM at 10M Tokens:** Only the four deep layers `{12, 16, 20, 24}` are persisted as 32-KiB-aligned INT8 blocks (`132 KiB` per 64-token chunk = `2.0625 KiB/token`). Total GPU-0 VRAM growth from `100k` to `10M` tokens is **`+14.896 MiB`** (`< 64 MiB` gate cap); zero `surface_tokens` in VRAM.
- **100% Frozen Backbone:** `MiniCPM5-15B-A2.5B` (`moe8`) remains bit-identically frozen across all 10 studies (`weight_hash: c5f98258032fa3e3b4283c0d69873b18`, `0` NaNs). Training updates exclusively compact `float32` routing and cross-attention heads (plus `+2.001 MiB` for per-token relevance gating).
- **3-Tier Storage & Crash Safety:** GPU-0 FP32 centroid tree + fixed `8 MiB` double-buffer → `32 GiB` pinned DDR5 warm tier + separate `4 GiB` write buffer → NVMe shards with atomic Windows two-phase commits (`*.tmp` → `fsync` → close → `os.replace`).
- **Coherent Offline Re-Prefill Instead of KV-Cache Surgery:** Offline consolidation never excises tokens mid-KV-block; mutated or split partitions undergo unlimited hierarchical re-sharding (`max_leaf_tokens <= 4096`) and coherent partition re-prefill (optionally in parallel on GPU 1 RTX 2080 Ti in Turing FP16 + SDPA, `0` BF16).
- **Epistemic Hygiene & Quarantine:** Unverified outputs land strictly in `quarantine/`. Promotion to `shared/` requires external ground-truth anchors (`unit_test_pass`, `compiler_output`, `artifact_sha256`, `user_correction`, `logged_experience_verified`) with immediate cross-session SHA-256 locking and identifier protection.

---

## Empirical Results (`STUDY-001` through `STUDY-010`)

Every metric is synchronized 1:1 with the untouched raw JSON measurement files under [`research/results/`](research/results/):

| Study | Phase | Focus | Measured Core Metrics (Verbatim from JSON) | Gates | Status | Links |
| :--- | :---: | :--- | :--- | :---: | :---: | :--- |
| **STUDY-001** | 0 | Backbone Baseline & Prefix Cache | Load `7.448 s`, `41.27 tok/s` (128T) / `25.42` (65k), Prefix `131.65×` GPU (`0 B` VRAM), GPU 1 `0.000 GiB` | `8 / 8` | **PASS** | [Study](research/studies/STUDY-001_backbone_baseline.md) · [JSON](research/results/study_001_backbone_baseline.json) |
| **STUDY-002** | 1 | 3-Tier Selective-KV & 10M/50M Scaling | 10M NVMe `19.669 GiB` (`156,250` chunks), Tree `2.464 MiB`, ΔVRAM `12.852 MiB`, Hydrate `0.0210 s`, Route `0.318 ms` | `8 / 8` | **PASS** | [Study](research/studies/STUDY-002_3tier_selective_kv_scaling.md) · [JSON](research/results/study_002_3tier_selective_kv_scaling.json) |
| **STUDY-003** | 2 | MoE-to-KV Bridge & Zero-Init | Zero-Init `32/32`, 2-Seg Graph `40.12 tok/s` (`+2.77%`), Extra VRAM `83.52 MiB`, L5–11 `5.96 ms`, `4/4` live domain switches | `8 / 8` | **PASS** | [Study](research/studies/STUDY-003_moe_librarian_bridge.md) · [JSON](research/results/study_003_moe_librarian_bridge.json) |
| **STUDY-004** | 3 | FP32 Training (`phase3_memory.pt`) | Held-out (0 inj.): `alpha=0` PPL `12793.13` → End-to-End `2.02` (`66.7%` recall, Random `558307.51`), Jitter `-66.7%` | `12 / 12` | **PASS** | [Study](research/studies/STUDY-004_gated_memory_head_training.md) · [JSON](research/results/study_004_gated_memory_head_training.json) |
| **STUDY-005** | 4 | Sleep Re-Prefill, Top-`k`, Epistemics | Coherent PPL `18.58` vs. 64T islands `69.99` (`-73.5%`), `top_k=2+Shared` `70.8%` (`39.24 tok/s`), Epistemics `0/0/0` | `7 / 7` | **PASS** | [Study](research/studies/STUDY-005_sleep_reprefill_epistemics.md) · [JSON](research/results/study_005_sleep_reprefill_epistemics.json) |
| **STUDY-006** | 5 | 10M A/B & 10-Cycle Continual Learning | 10M Route `0.270 ms` (`47.3×` vs. Flat), PPL `8.05`/`45.0%` vs. Flat `27.59`/`30.0%`; 10 cycles: error `90% → 30%`, C1 `100%` | `7 / 7` | **PASS** | [Study](research/studies/STUDY-006_million_token_ab_continual.md) · [JSON](research/results/study_006_million_token_ab_continual.json) |
| **STUDY-007** | 6 | Cross-Boundary & Multi-Hop (`memory_v2.pt`) | L16 revived (`tanh=+0.190`), 10M Recall **`85.0%`** (Pos 25% `50.0%`), PPL `2.00`, R@2 `100.0%`, `41.63 tok/s` | `10 / 10` | **PASS** | [Study](research/studies/STUDY-007_multihop_crossboundary_training.md) · [JSON](research/results/study_007_multihop_crossboundary_training.json) |
| **STUDY-008** | 7 | Dual-GPU `cuda:1`: `DSpark` & Parallel Sleep | `DSpark` FP16 `5.62 ms` (`0` BF16, `0.807 GiB`), Turing Cos `0.99959`, Parallel GPU-0 `42.23 tok/s` (`+1.23%`, `0` misses) | `7 / 7` | **PASS** | [Study](research/studies/STUDY-008_gpu1_dspark_parallel_sleep.md) · [JSON](research/results/study_008_gpu1_dspark_parallel_sleep.json) |
| **STUDY-009** | 8 | Living-City 5-Day OOD Stress Test | `12/12` integrity (`39.93 tok/s`, `0` NaNs/OOMs/leaks, `5/5` hygiene, LM Studio `8/8`); 5 OOD limits diagnosed | `12 / 12` | **PASS** | [Study](research/studies/STUDY-009_realworld_city_stress.md) · [JSON](research/results/study_009_realworld_city_stress.json) |
| **STUDY-010** | 9 | Token Gate & 7-Lang (`memory_v4.pt` RC) | 10M **`85.0%`** / PPL **`1.59`** / `40.18 tok/s`, JA Echo **`0.0%`**, NPC `75/75%`, F1 `79.19%` (**`0.0%` FAR**), Code `75.0%` / `85.71%` Cross-Day, Grounding `33.33%`, Stab. `27.71%`, Live `39.81 tok/s` | `15 / 16` | **FAIL (RC)** | [Study](research/studies/STUDY-010_token_gate_multilingual_upgrade.md) · [JSON](research/results/study_010_token_gate_multilingual_upgrade.json) |

### Key Empirical Figures

#### 10-Million-Token A/B Scaling (3-Tier Disk-KV vs. Flat Linear Scan, `STUDY-006`)
![Study 006 10M-Token A/B Scaling](research/figures/study_006_ab_10m_scaling.png)

#### 10M Recall Jump (`45.0%` → `85.0%`, `STUDY-007`)
![Study 007 10M Recall Jump](research/figures/study_007_recall_jump_10m.png)

#### Living-City OOD Before vs. After (`STUDY-009` vs. `STUDY-010` / `memory_v4.pt`)
![Study 010 Living-City Before vs After](research/figures/study_010_before_after_city.png)

---

## Repository Structure (Paper & Empirical Evidence Only)

```text
.
├── README.md                  # Research overview & empirical scorecard
├── LICENSE                    # Apache-2.0 License
├── CITATION.cff               # Citation metadata (CFF 1.2.0)
└── research/
    ├── references.bib         # Curated BibTeX references
    ├── studies/               # 10 formal study reports (STUDY-001 through STUDY-010)
    ├── results/               # Untouched raw JSON, CSV & JSONL measurement proofs
    ├── figures/               # 14 empirical PNG figures
    └── papers/
        ├── Infinite_Disk_KV_Cache_Report.pdf    # Complete 19-page PDF report
        ├── manuscript.md                        # Complete Markdown technical report
        ├── main.tex                             # arXiv / LaTeX source
        └── infinite_disk_kv_latex_bundle.zip    # Overleaf-ready source + figures bundle
```

---

## Known Limitations & Release Governance

1. **Single Open Sub-Criterion (`STUDY-010`, `15 / 16` Gates, `ok: false`):** In the 5-day Living-City OOD stress test, 6-epoch `memory_v4.pt` (`7ba95ccf158d3c94`) achieves `75.0%` final coding pass rate (`6/8`) and `85.71%` cross-day recall (`6/7`), missing only the verbatim exception class name `CycleError` in `d2_dag_topo_priority` (`NullCheck`). A controlled ablation (`max_base_chars=54`) empirically proved the direct capacity trade-off inside the fixed `576`-token `SharedPartition` budget (Day-5 grounding dropped from `50.0%` to `25.0%` without closing `CycleError`).
2. **Strict Release Governance:** Following hard gate discipline, the active production deployment stays pinned to the fully passed Phase-6 checkpoint **`memory_v2.pt`** (`SHA e1e62379cde7ac2c`, `79/79` Phase 0–8 gates `PASS`), while **`memory_v4.pt`** (`SHA 7ba95ccf158d3c94`) is transparently documented as the **Phase-9 Release Candidate (`15/16`)**.
3. **Additional Boundaries:** `DSpark` (`Qwen3DSparkModel`, `428.6M` params) natively serves as a 5-layer speculative draft and confidence head (not a standalone chat LLM); sustained back-to-back GPU load without cooldown can slightly throttle RTX 3090 decode (`37.88` vs. `39.81 tok/s`). Full analysis is documented in [`research/papers/manuscript.md`](research/papers/manuscript.md#142-honest-limitations-threats-to-validity--release-governance).

---

## Citation & License

This research documentation and empirical artifact archive is licensed under the **[Apache-2.0 License](LICENSE)**. Citation metadata is provided in [`CITATION.cff`](CITATION.cff) and as BibTeX:

```bibtex
@techreport{infinitediskkv2026,
  title   = {Infinite-Disk-KV-Cache: MoE-Coupled Hierarchical 3-Tier Selective-Layer Disk-KV Memory for Frozen Sparse Language Models},
  author  = {StealthySalamander47},
  year    = {2026},
  month   = dec,
  version = {1.0.0},
  url     = {https://github.com/StealthySalamander47/Infinite-Disk-KV-Cache},
  note    = {Release tag v1.0-paper-freeze; Phases 0--8 PASS (79/79 gates), Phase 9 RC (15/16 gates)}
}
```
