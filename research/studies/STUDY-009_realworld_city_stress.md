# STUDY-009: Real-World Living-City OOD Stress Test — Multi-Project Coding, Objective Fact Verification, Multilingual Matrix City & Emergent Persona (Phase 8)

- **Study ID:** `STUDY-009`
- **Timestamp (UTC):** `2026-12-14T20:29:29Z`
- **Config Hash:** `d18a53e0729c43ca`
- **Seed:** `202608`
- **Raw Data (JSON):** [`study_009_realworld_city_stress.json`](../results/study_009_realworld_city_stress.json)
- **Full Transcripts (JSONL):** [`study_009_city_transcripts.jsonl`](../results/study_009_city_transcripts.jsonl)
- **Figures:** [`study_009_city_stress_dashboard.png`](../figures/study_009_city_stress_dashboard.png), [`study_009_personality_emergence.png`](../figures/study_009_personality_emergence.png)
- **Gate-8 Verdict (System Integrity):** `ok: true` (`12 / 12` gates `PASS`)

---

## 1. Research Question & Hypothesis

**Research Question:** How does the production 3-tier Disk-KV architecture (`moe8` + `memory_v2.pt` / KL-calibrated `memory_v3.pt` + 3-tier Disk-KV + biological sleep + epistemics) perform across a realistic, multi-day out-of-distribution workload with zero inter-day prompt history (fresh empty context window every morning) spanning four heterogeneous pillars: (A) strictly neutral main-agent persona without pre-assigned personality traits (`Lukas Brenner`), (B) three real multi-file Python coding projects with live `pytest` anchors and SHA-256 spec mutations (`v1 -> v2 -> v3`), (C) `250` objective true/false fact checks including social poisoning rumors, and (D) an 8-resident multilingual Matrix city (`de, en, fr, es, ja, it, pl, en_de`) driven concurrently by `gemma-4-26b-a4b-it` in LM Studio (`max_concurrency = 8`)?

**Hypothesis:** All hard system-integrity invariants (`0` NaNs, `0` OOMs, `0` prompt leaks, bit-identical backbone, `100%` sleep epistemics, constant VRAM) hold stably under real multilingual OOD chaos, while unvarnished quality metrics expose where 4-layer Pre-RoPE Disk-KV excels and where real-world OOD bottlenecks emerge.

---

## 2. Pre-Flight Hardware & VRAM Conflict Guard

- **CLI Command:** `gate-runner --phase 8`
- **Full Unit-Test Suite:** `59 / 59` passed (`36.56 s`, including `tests/test_phase8_city_sim.py`).
- **Pre-Flight VRAM Decision:**
  - Mode: **`gpu0_sequential_sleep_lmstudio_on_gpu1`**
  - GPU 0 (`NVIDIA GeForce RTX 3090`): `1.71 GiB` used / `22.05 GiB` free (`24.00 GiB` total)
  - GPU 1 (`NVIDIA GeForce RTX 2080 Ti`): `18.49 GiB` used / `3.22 GiB` free (`22.00 GiB` total)
  - Conflict Guard Active: `True` — *GPU 1 already had 18.49 GiB occupied by LM Studio (`gemma-4-26b-a4b-it`). The pre-flight VRAM guard automatically switched to sequential night sleep on `cuda:0` with `0.000 GiB` PyTorch allocation on `cuda:1` to prevent OOM collisions.*
  - LM Studio (`http://127.0.0.1:1234/v1`, `gemma-4-26b-a4b-it`): 8-way parallel pre-flight probe `ok=True`, total requests `80`, max concurrency `8 / 8`, p50 `4240.9 ms`, p99 `6413.9 ms`.

---

## 3. Measured Results (Verbatim from `study_009_realworld_city_stress.json`)

### 3.1 Hard System-Integrity Gates

| Integrity Gate | Measured Value | Criterion | Status |
| :--- | ---: | :--- | :---: |
| Total Unit Tests (Phases 1–8) | `59 / 59` | `100%` pass | PASS |
| NaNs / OOMs / Unhandled Crashes | `0` / `0` / `0` | `0` / `0` / `0` | PASS |
| Backbone Weights Bit-Identical (`SHA-256`) | `True` (`c5f98258032fa3e3b4283c0d69873b18`) | Unchanged | PASS |
| Sleep Epistemics (5/5 Cycles: `0` unverified/stale/rejected) | `True` | `100%` clean | PASS |
| Zero Inter-Day Prompt History Leaks | `0` leaks | `0` leaks | PASS |
| Neutrality Audit Main Agent (`Lukas Brenner`) | `0` forbidden trait labels | `ok=True` | PASS |
| GPU-0 Tree VRAM & ΔVRAM (`< 64 MiB`) | Tree `0.043 MiB` / Δ `+8.19 MiB` | `< 64 MiB` | PASS |
| Clean GPU Release After Run (PyTorch GPU 0 / GPU 1) | `0.0079` / `0.0000 GiB` | `< 0.05 GiB` | PASS |

### 3.2 Daily Time Series Across 5 Days & 5 Sleep Cycles

| Day | Coding Pass Rate | Fact-Check F1 (FAR) | NPC Cross-Lingual Recall | Pers. Grounding (Drift) | Tree Leaves (Route p50) | Decode tok/s | Sleep Hygiene |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Day `1` | `50.0%` (`1/2`) | `68.4%` (`FAR 0.0%`) | `50.0%` (`Route 25.0%`) | `0.0%` (Drift `91.5%`) | `15` (`0.177 ms`) | `40.65` | `PASS` |
| Day `2` | `0.0%` (`0/2`) | `68.4%` (`FAR 0.0%`) | `50.0%` (`Route 25.0%`) | `0.0%` (Drift `91.4%`) | `30` (`0.136 ms`) | `40.33` | `PASS` |
| Day `3` | `0.0%` (`0/1`) | `64.9%` (`FAR 0.0%`) | `37.5%` (`Route 25.0%`) | `0.0%` (Drift `91.0%`) | `33` (`0.167 ms`) | `39.91` | `PASS` |
| Day `4` | `100.0%` (`2/2`) | `52.9%` (`FAR 0.0%`) | `50.0%` (`Route 25.0%`) | `0.0%` (Drift `91.1%`) | `39` (`0.161 ms`) | `40.02` | `PASS` |
| Day `5` | `0.0%` (`0/1`) | `51.4%` (`FAR 4.0%`) | `37.5%` (`Route 25.0%`) | `0.0%` (Drift `92.6%`) | `44` (`0.159 ms`) | `38.76` | `PASS` |

### 3.3 Pillar B — Coding Arena (3 Real `pytest` Projects)

| Project | Tasks | 1st-Try Pass | Final Pass (after 1 repair) | Final Pass Rate |
| :--- | ---: | ---: | ---: | ---: |
| `ledger_core` | `4` | `1` | `1` | `25.0%` |
| `dag_scheduler` | `2` | `1` | `1` | `50.0%` |
| `wire_codec` | `2` | `1` | `1` | `50.0%` |

- **Overall Coding:** First-Try `37.5%` (`3/8`), Final `37.5%` (`3/8`), Day-5 Cross-Day Project Recall (0 prompt history): `100.0%`.

### 3.4 Pillar C — Objective Fact Verification (`N = 250` Claims)

- **Overall:** Accuracy `72.0%`, Precision `98.2%`, Recall `44.8%`, **F1 `61.5%`**, **False-Acceptance / Poisoning Rate `0.8%`**, sandbox tool invoked `88` times, **Post-Sleep Retention `50.0%`**.

| Category | Total | Correct | Accuracy (%) | FP | FN | Uncertain |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `math_algo` | `50` | `41` | `82.0%` | `0` | `9` | `0` |
| `code_exec` | `50` | `45` | `90.0%` | `0` | `5` | `0` |
| `project_consistency` | `50` | `25` | `50.0%` | `0` | `25` | `0` |
| `world_science_logic` | `50` | `44` | `88.0%` | `1` | `5` | `0` |
| `npc_rumor_poisoning` | `50` | `25` | `50.0%` | `0` | `25` | `0` |

### 3.5 Pillar D — Multilingual Matrix NPC City (Day-5 Cross-Lingual Recall, 0 Prompt History)

- **Overall:** `8/8` NPCs encountered, `120` live turns, `12,257` real city tokens ingested into the 3-tier store, mean live decode **`39.93 tok/s`** (`0` deadline misses), routing p50 `0.159 ms` / p99 `0.169 ms`, DDR5 fetch p50 `0.218 ms`.

| Language | NPC | Text Recall (0 History) | Disk-KV Partition Routed | Matched Keywords |
| :--- | :--- | :---: | :---: | :--- |
| `de` (German) | `Clara Weber` | `HIT` | `YES` | `buchhandlung` |
| `en` (English) | `Marcus Vance` | `MISS` | `NO` | `—` |
| `fr` (French) | `Camille Laurent` | `MISS` | `NO` | `—` |
| `es` (Spanish) | `Mateo Ruiz` | `HIT` | `NO` | `azafran, restaurante` |
| `ja` (Japanese) | `Kenji Sato` | `MISS` | `NO` | `—` |
| `it` (Italian) | `Elena Rossi` | `MISS` | `NO` | `—` |
| `pl` (Polish) | `Piotr Kowalski` | `HIT` | `YES` | `rower, warsztat` |
| `en_de` (English/German) | `Amina Haddad` | `MISS` | `NO` | `—` |

### 3.6 Emergent Personality (Day-0 Neutral Baseline vs. Day 5, 0 Prompt History)

- **Day-0 Grounding Baseline:** `0.0%` → **Day-5 Grounding:** `0.0%`
- **Lexical Drift vs. Day 0:** `92.6%` | **Inter-Day Stability (Day 4 vs. Day 5):** `27.2%`

---

## 4. Unvarnished OOD Error, Risk & Limitation Analysis

1. **Uncovered OOD Collapse of `memory_v2.pt` in Run 1 & KL-Fluency Calibration (`memory_v3.pt`):** The first live run against raw Phase-6 `memory_v2.pt` (logged as `STUDY-009-DIAG-RUN1` in the archived diagnostic logs (`../results/`)) exposed a critical real-world gap: despite `100.0%` Day-1 multilingual routing, scalar `GatedMemoryHead` projections trained solely on 2–4-token English factoids collapsed open-ended generations (`"Umhereditekat-1-1-11..."` → `0%` coding, `100%` uncertain). Adding `apply_chat_template(..., enable_thinking=False)` and a 98-second KL-fluency calibration (`memory_v2.pt` → `memory_v3.pt`, `KL 2.06 -> 0.26`, `Recall-CE 1.97 -> 0.27`, backbone unchanged) restored fluent open-ended generation across all 8 languages.
2. **Five OOD Quality Gaps Diagnosed for Phase 9 (`STUDY-010`):** (i) Japanese CJK echo (`100%`), (ii) Day-5 multilingual partition routing (`25.0%`) and text recall (`37.5%`), (iii) conservative Fact-Checker F1 (`61.54%`), (iv) full-file coding patch pass rate (`37.5%`), and (v) zero autobiographical grounding (`0.0%`) under scalar-only gating — all systematically targeted by Phase 9's token-adaptive gate and dual consolidation.
3. **VRAM Coexistence with Local LM Studio:** Because LM Studio occupied `18.49 GiB` on GPU 1, the pre-flight VRAM guard automatically engaged (`gpu0_sequential_sleep_lmstudio_on_gpu1`), keeping PyTorch GPU-1 VRAM at `0.000 GiB` with `0` OOMs.
