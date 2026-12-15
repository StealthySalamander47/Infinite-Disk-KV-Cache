# STUDY-008: Dual-GPU Hardware Expansion — `DSpark` (0.43B) FP16 & Parallel Background Re-Prefill on GPU 1 (Phase 7)

- **Study ID:** `STUDY-008`
- **Timestamp (UTC):** `2026-12-14T18:55:25Z`
- **Config Hash:** `d18a53e0729c43ca`
- **Seed:** `42`
- **Raw Data:** [`study_008_gpu1_dspark_parallel_sleep.json`](../results/study_008_gpu1_dspark_parallel_sleep.json)
- **Figure:** [`study_008_dual_gpu_parallel.png`](../figures/study_008_dual_gpu_parallel.png)
- **Gate-7 Verdict:** `ok: true` (`7 / 7` gates `PASS`)

---

## 1. Research Question & Hypothesis

**Research Question:** Can GPU 1 (NVIDIA RTX 2080 Ti, 22 GB, Turing `SM 7.5`) be fully activated under strict Turing numerical guardrails (`torch.float16` + `sdpa`, **0 `bfloat16` tensors**, FP32 NaN guard) for two complementary roles — (1) running local `MiniCPM5-15B-A2.5B-DSpark` (`0.43B`) as a calibrated System-1 decision layer and (2) running a dedicated `moe8` shadow worker for parallel multi-pass re-sharding and coherent `4,096`-token sleep re-prefill — while GPU 0 (RTX 3090) serves stall-free live 2-segment CUDA-Graph decode with `memory_v2.pt`?

**Hypothesis:** Strict device isolation (`cuda:1` vs. `cuda:0`), a 3-phase Snapshot / Compute / Atomic-Flip architecture (`BackgroundGpu1SleepWorker`), and verified Turing-vs.-Ampere Pre-RoPE INT8 KV equivalence (`cosine_sim >= 0.999`) keep GPU-0 live decode within `< 5.0%` (`>= 38.0 tok/s`, `0` stalls/misses, `0` NaNs) during active GPU-1 sleep and commit SHA-256 updates atomically without restarting the server.

---

## 2. Pre-Inspection of Native `DSpark` Architecture (Case 2 — Honestly Documented)

Full inspection of `models/MiniCPM5-15B-A2.5B-DSpark` (`config.json` + `model.safetensors`, `857 MB`, 62 tensors) confirmed **Case 2**:
- **Architecture:** `Qwen3DSparkModel` (`DSparkDraftModel`, `428,633,601` parameters = `0.4286B`) — not a standalone `AutoModelForCausalLM` (no standalone `embed_tokens` or `lm_head`; shares those with `MiniCPM5-15B-A2.5B`).
- **Native Components:**
  - `fc: [2048, 10240]` fuses 5 target-layer hidden states from MiniCPM5 (`target_layer_ids = [1, 7, 13, 19, 25]`).
  - `layers.0..4`: 5 Qwen3 GQA layers (`32` Q heads × `128`, `2` KV heads × `128`, `q_norm`/`k_norm`, RoPE `theta = 5,000,000`, SwiGLU `8192`).
  - `markov_head`: `markov_w1/w2 [130560, 256]` (low-rank token-transition projection).
  - `confidence_head`: trained linear confidence head `[1, 2304]` over `[h_final (2048), markov_vec (256)] -> sigmoid`.
- **Turing Implementation (`the Turing-FP16 DSpark runtime`):** All BF16 safetensors are cast on CPU to `torch.float16` (and `torch.float32` for RMSNorms, RoPE, and `confidence_head`) prior to `cuda:1` transfer (`bf16_tensor_count = 0`).

---

## 3. Methodology & Exact Reproducibility

- **CLI Command:** `gate-runner --phase 7`
- **Hardware:** GPU 0 `NVIDIA GeForce RTX 3090` (`23.9995 GiB`) + GPU 1 `NVIDIA GeForce RTX 2080 Ti` (`21.9997 GiB`) | PyTorch `2.12.0+cu126` | CUDA `12.6`.
- **Unit Tests:** `53 / 53` passed (`21.20 s`, including `tests/test_gpu1_dspark_parallel.py`).

---

## 4. Measured Results (Verbatim from `study_008_gpu1_dspark_parallel_sleep.json`)

### 4.1 Gate 7A — Native `DSpark` Activation on `cuda:1` (Turing FP16 + SDPA)

| Metric | Measured Value | Gate-7A Limit | Status |
| :--- | ---: | :--- | :---: |
| Architecture / Parameters | `Qwen3DSparkModel` / `428,633,601` | Native Case 2 | PASS |
| GPU-1 VRAM (`allocated / reserved`) | `0.8069 / 0.8203 GiB` | `~0.8–1.2 GiB` | PASS |
| BF16 Tensors on Turing GPU 1 / NaNs | `0` / `0` | `0` / `0` | PASS |
| System-1 Decision Latency (`p50 / p99 / mean`) | `5.625 / 6.028 / 5.589 ms` | `< 30.0 ms` | PASS |
| Classification Accuracy (16 cases, 4 classes) | `100.0%` (`16/16`) | `100%` | PASS |
| `DSpark` Confidence Range (`min / mean / max`) | `0.0425 / 0.2367 / 0.4007` | Finite `[0, 1]` | PASS |

### 4.2 Gate 7B — Turing vs. Ampere Pre-RoPE 4-Layer INT8 KV Equivalence (`cuda:1` → `cuda:0`)

| Metric | Measured Value | Gate-7B Limit | Status |
| :--- | ---: | :--- | :---: |
| GPU-1 Shadow Load (`moe8`, Turing FP16 + SDPA) | `6.570 s` (`bf16=0`) | `0` BF16 | PASS |
| GPU-1 Combined VRAM (`DSpark` + `moe8`) / Headroom | `16.166 GiB` / `4.613 GiB` free | `< 22 GiB` | PASS |
| Pre-RoPE 4-Layer INT8 KV Cosine Sim (mean / min across 8+1 ep.) | `0.999591` / `0.999324` | `>= 0.999` | PASS |
| `4,096`-Token Long Episode Cosine Sim (INT8 / Raw FP16) | `0.999739` / `0.999783` | `>= 0.999` | PASS |
| `4,096`-Token Prefill Time (GPU 0 vs. GPU 1) & GPU-1 Peak | `4.33 s` vs. `5.82 s` (Peak `16.49 GiB`) | `0` OOM, `0` NaNs | PASS |
| GPU-0 `memory_v2.pt` Live Read (Ampere KV vs. Turing KV) | PPL `1.016` (`100.0%`) vs. `1.017` (`100.0%`) | Equivalent | PASS |

### 4.3 Gate 7C — Live Dual-GPU Parallel Stress Test (GPU 0 Decode + GPU 1 Re-Prefill)

| Metric | Measured Value | Gate-7C Limit | Status |
| :--- | ---: | :--- | :---: |
| GPU-0 Live Decode Solo Baseline (`3` bursts) | `42.75 tok/s` | Reference | — |
| GPU-0 Live Decode **During GPU-1 Sleep** (`10` bursts) | `42.23 tok/s` (`+1.23%`) | Drop `< 5.0%`, `>= 38.0 tok/s` | PASS |
| GPU-0 Live Decode Post-Flip (`2` bursts) | `41.71 tok/s` | Stable | PASS |
| Parallel Deadline Misses / NaNs (GPU 0+1) / Lock Errors | `0` / `0` / `0` | `0` / `0` / `0` | PASS |
| GPU-1 Background Compute / Atomic Phase-C Flip | `14.31 s` / `58.80 ms` | Non-blocking | PASS |
| Offline Multi-Pass Splits / Stale / Rejected After Flip | `2` splits / `0` / `0` | `>= 1` / `0` / `0` | PASS |
| Immediate Post-Flip Recall `Titan-707 -> ZV-707` (No Restart) | `coherence_version = 2`, PPL `1.004` vs. Stale `326841.4` (`exact=True`) | Exact & immediate | PASS |

**Dual-GPU Parallel Execution Timeline (Verbatim from CSV/JSON):**

| Burst | Time | Phase | GPU-0 tok/s | GPU-0 GiB | GPU-1 GiB | BG State | Misses | NaNs |
| ---: | ---: | :--- | ---: | ---: | ---: | :--- | ---: | ---: |
| `1` | `1.68 s` | `solo_baseline` | `42.73` | `15.514` | `16.171` | `idle` | `0` | `0` |
| `2` | `3.36 s` | `solo_baseline` | `42.76` | `15.514` | `16.171` | `idle` | `0` | `0` |
| `3` | `5.04 s` | `solo_baseline` | `42.77` | `15.514` | `16.171` | `idle` | `0` | `0` |
| `4` | `6.75 s` | `parallel_gpu1_sleep` | `42.25` | `15.514` | `16.346` | `running` | `0` | `0` |
| `5` | `8.51 s` | `parallel_gpu1_sleep` | `42.46` | `15.514` | `16.370` | `running` | `0` | `0` |
| `6` | `10.29 s` | `parallel_gpu1_sleep` | `42.36` | `15.514` | `16.378` | `running` | `0` | `0` |
| `7` | `12.06 s` | `parallel_gpu1_sleep` | `42.20` | `15.514` | `16.339` | `running` | `0` | `0` |
| `8` | `13.84 s` | `parallel_gpu1_sleep` | `42.33` | `15.514` | `16.362` | `running` | `0` | `0` |
| `9` | `15.61 s` | `parallel_gpu1_sleep` | `42.12` | `15.514` | `16.367` | `running` | `0` | `0` |
| `10` | `17.38 s` | `parallel_gpu1_sleep` | `42.15` | `15.514` | `16.382` | `running` | `0` | `0` |
| `11` | `19.19 s` | `parallel_gpu1_sleep` | `42.10` | `15.514` | `16.252` | `running` | `0` | `0` |
| `12` | `20.95 s` | `parallel_gpu1_sleep` | `42.17` | `15.514` | `16.182` | `running` | `0` | `0` |
| `13` | `22.70 s` | `parallel_gpu1_sleep` | `42.18` | `15.514` | `16.179` | `idle` | `0` | `0` |
| `14` | `24.93 s` | `post_flip` | `41.39` | `15.514` | `16.179` | `idle` | `0` | `0` |
| `15` | `26.62 s` | `post_flip` | `42.02` | `15.514` | `16.179` | `idle` | `0` | `0` |

### 4.4 Gate 7D — End-to-End OpenAI-Compatible HTTP Server Dual-GPU & Restart Persistence Check

| Metric | Measured Value | Gate-7D Limit | Status |
| :--- | ---: | :--- | :---: |
| Production Checkpoint (`configs/runtime.yaml`) | `data/prod/checkpoints/memory_v2.pt` | `memory_v2.pt` | PASS |
| `DSpark` Active on `cuda:1` (`status` / `response_telemetry`) | `True` (`dspark_cuda1_fp16`, `0.807 GiB`) | Active on GPU 1 | PASS |
| `on_demand` Background Sleep (`?background=true`) | `jobs=1`, `ok=True`, compute `0.78 s`, GPU-1 after `0.815 GiB` | Non-blocking + shadow unloaded | PASS |
| Live Chat During GPU-1 Sleep (`mid_sleep_decode_tok_s`) | `43.76 tok/s` (`0` NaNs) | Uninterrupted | PASS |
| Restart Persistence (Run 1 → Run 2) | Commit-Seq `2 == 2`, Run 2 `44.18 tok/s`, `system1_latency=14.95 ms` | Fully persistent | PASS |
| Clean Release of **Both GPUs** After Stop | GPU 0 `0.0079 GiB`, GPU 1 `0.0159 GiB` | Both `< 0.05 GiB` | PASS |

---

## 5. Honest Error, Risk & Limitation Analysis

1. **Native `DSpark` Interface (Case 2 vs. Standalone LLM):** `MiniCPM5-15B-A2.5B-DSpark` is natively a speculative draft / confidence head (`Qwen3DSparkModel`) over MiniCPM5 hidden states `[1, 7, 13, 19, 25]`, not a standalone chat LLM. System 1 uses its genuine 5-layer Qwen3 + Markov + `confidence_head` forward pass on `cuda:1` honestly as a neural uncertainty signal without faking standalone text generation.
2. **GPU-1 Memory Trade-Off (`resident` vs. `on_demand`):** In `resident` mode, `DSpark` (`0.81 GiB`) + `moe8` shadow (`~15.36 GiB`) stay co-resident on GPU 1 (`16.17 GiB`, `~4.61 GiB` headroom for `4,096`-token re-prefill). In production default (`on_demand` in `configs/runtime.yaml`), GPU 1 holds only `0.81 GiB` for `DSpark` when idle and loads the `moe8` shadow only during sleep (`~6.6 s` load), saving power and heat.
3. **CUDA-Graph Recapture After Topology Changes:** When background sleep alters leaf counts (splits/merges), Phase C marks the GPU-0 decoder for a one-time recapture on the next request; in-flight decode steps during Phase B remain 100% unaffected (`0` stalls).
