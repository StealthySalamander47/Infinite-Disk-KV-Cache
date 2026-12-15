# STUDY-010: Token-Adaptive Relevance Gate, Multilingual Joint Training, Dual Consolidation & Before/After Proof (`memory_v4.pt`, Phase 9)

- **Study ID:** `STUDY-010`
- **Timestamp (UTC):** `2026-12-15T19:15:57Z`
- **Config Hash:** `1d86eacda7b30cd4`
- **Seed:** `202609`
- **Raw Data (JSON):** [`study_010_token_gate_multilingual_upgrade.json`](../results/study_010_token_gate_multilingual_upgrade.json)
- **Living-City Transcripts (JSONL):** [`study_010_city_transcripts.jsonl`](../results/study_010_city_transcripts.jsonl)
- **Figures:** [`study_010_token_gate_dynamics.png`](../figures/study_010_token_gate_dynamics.png), [`study_010_before_after_city.png`](../figures/study_010_before_after_city.png)
- **Gate-9 Verdict:** `ok: false` (**`15 / 16` gates `PASS`** — documented Phase-9 Release Candidate)

---

## 1. Research Question & Hypothesis

**Research Question:** Can introducing a learned per-token FP32 relevance gate $g_l(t) \in [0,1]$ inside `GatedMemoryHead`, leak-free 7-language joint training (`memory_v4.pt`) with Japanese CJK anti-echo KL preservation and TRUE/FALSE/UNCERTAIN calibration, domain/language-pure coherence re-sharding, dual-layer `SharedPartition` consolidation (`verified_facts` + `episodic_self_traces`), and targeted `SEARCH/REPLACE` code patching resolve all five real-world failure modes exposed in Phase 8 (`STUDY-009`) — **without** degrading 10M-token scaling (Phase 6 `memory_v2.pt`) and with strictly zero inter-day prompt history?

**Hypothesis:** Per-token gating $g_l(t)$ resolves the structural fluency-vs.-recall conflict of scalar gates by opening selectively on memory-retrieval tokens while closing on irrelevant conversational and CJK tokens (`< 4 MiB` extra VRAM, `0` stalls).

---

## 2. Measured Results — Before/After Proof (Verbatim from `study_010_token_gate_multilingual_upgrade.json`)

### 2.1 Token-Gate Telemetry (`g_l(t)` Across Layers `{12, 16, 20, 24}`)

- **Extra VRAM for 4× Token Gate (`gate_proj_dim = 32`, FP32):** `2.001 MiB` (`< 4.0 MiB` passed).
- **Mean Gate Activation:**
  - **Recall Tokens:** **`0.8892`** (`L12=0.853`, `L16=0.884`, `L20=0.895`, `L24=0.925`)
  - **Irrelevant Fluency Tokens:** **`0.1370`** (`L12=0.126`, `L16=0.151`, `L20=0.118`, `L24=0.152`)
  - **JA-CJK Irrelevant:** **`0.1058`** (`L12=0.118`, `L16=0.149`, `L20=0.106`, `L24=0.050`)
  - **Gate Separation Δ (`Recall - Irrelevant`):** **`+0.7522`**

### 2.2 Full Before/After Comparison (Phase 6 `memory_v2.pt` / Phase 8 `memory_v3.pt` vs. Phase 9 `memory_v4.pt`)

| Metric | Phase 6 (`memory_v2.pt`) / Phase 8 (`memory_v3.pt`) | **Phase 9 (`memory_v4.pt`)** | Target | Status |
| :--- | ---: | ---: | :--- | :---: |
| Total Unit Tests | `59 / 59` | **`76 / 76`** | `100%` pass | PASS |
| Protected Checkpoints (`p3`/`v2`/`v3`) | — | `unchanged=True` | Bit-identical | PASS |
| **9A:** 10M Exact Recall (20 Needles, 0 Inj.) | `85.0%` (PPL `2.00`) | **`85.0%`** (PPL `1.59`) | `>= 85.0%` | PASS |
| **9A:** 10M Router Recall@2 (`2,443` Leaves) | `100.0%` | **`100.0%`** | `>= 95.0%` | PASS |
| **9A:** Live 10M Decode / Misses / ΔVRAM | `41.63 tok/s` / `0` / `+14.9 MiB` | **`40.18 tok/s`** / `0` / `+14.90 MiB` | `>= 38.0 tok/s`, `0`, `< 64 MiB` | PASS |
| **9B:** Japanese Echo Rate (`Kenji Sato`) | `100.0%` | **`0.0%`** (Overlap `0.165`) | `== 0.0%` | PASS |
| **9B:** Day-5 NPC Routing (8 Languages) | `25.0%` | **`75.0%`** | `>= 62.5%` | PASS |
| **9B:** Day-5 Cross-Lingual Text Recall | `37.5%` | **`75.0%`** | `>= 62.5%` | PASS |
| **9B:** Fact-Checker (`N=250`) F1 | `61.54%` | **`79.19%`** (Acc `80.4%`) | `>= 78.0%` | PASS |
| **9B:** Fact-Checker All-FAR / NPC-Rumor-FAR | `0.8%` / `0.0%` | **`0.0%`** / **`0.0%`** | `<= 2.5%` / `<= 2.0%` | PASS |
| **9B:** Coding Arena (1st-Try / Final / Recall) | `37.5%` / `37.5%` / `100.0%` | **`50.0%`** / **`75.0%`** / **`85.7%`** | Final `>= 75.0%`, Rec `100%` | FAIL |
| **9B:** Emergent Persona (Day-5 Grounding / Stab.) | `0.0%` / `27.2%` | **`33.3%`** / **`27.7%`** | `>= 33.3%` / `> 27.2%` | PASS |
| **9B:** Integrity (`0` NaN/OOM/Leak, `5/5` Sleep, Live) | `39.93 tok/s`, `0` miss | **`39.81 tok/s`**, `0` miss, `hygiene=True` | `100%` PASS | PASS |

### 2.3 Day-5 Multilingual NPC Breakdown (8 Languages, 0 Prompt History)

| Language | NPC | Text Recall | Partition Routed | Matched Keywords |
| :--- | :--- | :---: | :---: | :--- |
| `de` (German) | `Clara Weber` | `HIT` | `YES` | `lindenblatt, buchhandlung` |
| `en` (English) | `Marcus Vance` | `HIT` | `NO` | `grid` |
| `fr` (French) | `Camille Laurent` | `MISS` | `YES` | `—` |
| `es` (Spanish) | `Mateo Ruiz` | `HIT` | `YES` | `casa, azafran, restaurante` |
| `ja` (Japanese) | `Kenji Sato` | `HIT` | `YES` | `時計` |
| `it` (Italian) | `Elena Rossi` | `HIT` | `YES` | `parco` |
| `pl` (Polish) | `Piotr Kowalski` | `HIT` | `YES` | `kolo, warsztat` |
| `en_de` (English/German) | `Amina Haddad` | `MISS` | `NO` | `—` |

### 2.4 Fact-Checker Breakdown (`N = 250`)

| Category | Total | Correct | Accuracy | FP | FN | Uncertain |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `math_algo` | `50` | `50` | `100.0%` | `0` | `0` | `0` |
| `code_exec` | `50` | `50` | `100.0%` | `0` | `0` | `0` |
| `project_consistency` | `50` | `28` | `56.0%` | `0` | `22` | `0` |
| `world_science_logic` | `50` | `50` | `100.0%` | `0` | `0` | `0` |
| `npc_rumor_poisoning` | `50` | `23` | `46.0%` | `0` | `19` | `8` |

---

## 3. Honest Error, Risk & Limitation Analysis

- **576-Token `SharedPartition` Capacity Trade-Off & Single Open Sub-Criterion (`15 / 16`):** While 6-epoch `memory_v4.pt` (`SHA 7ba95ccf158d3c94`) passes 15/16 gates — eliminating All-FAR (`0.0%`, `100.0%` precision) and Japanese echo (`0.0%`) and lifting Day-5 coding cross-day recall to `85.71%` (`6/7`, resolving `d1_ledger_idempotency`) — `d2_dag_topo_priority` still misses verbatim `CycleError` (`NullCheck`). An Option-B ablation aggressively compacting self-traces (`max_base_chars=54`, UTC `18:45:05Z`) halved Day-5 grounding (`50.0% -> 25.0%`, `14/16`) without closing `CycleError`; surgically reverting solely self-trace compaction restored `15/16`.
- **Hardware Coexistence with LM Studio:** When `gemma-4-26b-a4b-it` occupies GPU 1 (`~18.9 GiB`), `preflight.py` automatically selects `gpu0_sequential_sleep_lmstudio_on_gpu1` (`0.000 GiB` PyTorch on GPU 1, `0` OOMs).
- **Strict Release Governance (`configs/runtime.yaml`):** Because Gate #14 reported `FAIL` (`ok: false`), `configs/runtime.yaml` was **not updated** (`runtime_yaml_updated: false`) and remains pinned to `memory_v2.pt` (`e1e62379cde7ac2c`), while `memory_v4.pt` (`7ba95ccf158d3c94`) is documented as the Phase-9 Release Candidate.
