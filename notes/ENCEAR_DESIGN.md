# ENCEAR Design Note: EAR@50 and Sampler-Aware EAR Calibration & Polishing

**Branch:** `feat/v082-encoder-yaqa-tui` (base `3d8ef9867`)  
**Scope:** Native C++/CUDA encoder (`tools/amp-quant/`) and E21 scorer (`tools/kld-depth/`, `tools/perplexity/kld-topk.h`)  
**Inspiration:** Expected Acceptance Rate (EAR@N), adapting Ben Marie's EAR@100 evaluation framing to quantization calibration and runtime top-k=20 sampling.

---

## 1. Verdict: Do We Agree That EAR Should Beat KLD for Top-k=20 Runtime?

**Yes — with four concrete mathematical safeguards.**

We audited the native encoder (`amp_cal_engine.cpp`, `amp_mckp_alloc.cpp`, `amp_yaqa.cpp`, `amp_kl_polish.cpp`) and analyzed the archived per-position E21 CSVs from the `q35_4b` 3.0 bpw hardware proof (`/home/jakek/nvfp4-workstreams/amp-native-enc-val/yaqa_proof_logs/kld_csv/`, `N = 7,327` positions across Coding, Agentic, and RAG).

### Empirical Evidence from Real `q35_4b` Hardware Data (`arm1_v2cal`, 3.0 bpw)

| Domain | Mean KLD | Mean EAR | Mean EAR@10 | Top-1 | Share of total KLD from worst 1% / 5% positions | Share of total `(1 - EAR)` from worst 1% positions |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Coding (`N=1,602`) | 0.1587 | 88.99% | 90.12% | 88.33% | **42.7% / 67.6%** | — |
| Agentic (`N=2,653`) | 0.7815 | 75.42% | 78.15% | 73.16% | **20.4% / 55.4%** | — |
| RAG (`N=3,072`) | 0.2857 | 85.41% | 86.97% | 83.50% | **42.7% / 71.6%** | — |
| **Pooled (`N=7,327`)** | **0.4375** | **82.58%** | **84.47%** | **80.81%** | **31.6%** | **5.7%** |

Two facts stand out immediately:
1. **Unbounded KLD is heavily dominated by rare tail outliers.** Just 1% of positions account for **31.6%** of overall KLD (and **42.7%** of Coding and RAG KLD; 5% of positions account for **~70%**). In contrast, because `1 - EAR = TV(p, q)` is bounded in `[0, 1]`, the worst 1% of positions account for only **5.7%** of total `(1 - EAR)`.
2. **KLD and EAR already disagree on real quantization changes.** Comparing `arm1_v2cal` vs `arm0_legacy` on `q35_4b`, both Coding (`0.1553 -> 0.1587`) and RAG (`0.2780 -> 0.2857`) looked *worse* by KLD while actually *improving* on EAR (`88.94% -> 88.99%` and `85.26% -> 85.41%`). Even on the overfit `arm3_yaqa_kl` run, Agentic KLD rose (`0.9478 -> 0.9750`) while Agentic EAR (`72.51% -> 72.73%`) and Top-1 (`69.96% -> 70.67%`) rose.

### Why EAR Aligns Better with Runtime Top-k=20 Sampling
- **Tail irrelevance:** On high-entropy positions (especially Agentic planning/tool calls), ranks `21..250,000` hold 15–40% of raw probability mass. Under our shipped runtime sampler (`temp=1.0, top_k=20, top_p=0.95, min_p=0.0`), relative log-odds distortions outside the top 20 are strictly zeroed out, yet full-vocab KLD spends substantial bit-allocation and polish budget matching them.
- **No temperature-hedging bias:** Forward `KL(p || q)` is unbounded when `q_v -> 0` on uncertain tail tokens, incentivizing post-encode optimizers to globally flatten/cool logits (increasing entropy) to avoid rare KLD spikes. Bounded EAR (`sum min(p, q)`) has an L1/TV geometry that does not over-react to tail outliers.
- **Cutoff boundary amplification:** Applying `top_k=20` independently to BF16 (`p^(S)`) and quantized (`q^(S)`) amplifies logit swaps near ranks `15..30`. A token swapped across rank 20 drops from full renormalized mass to 0 (and admits an intruder at full renormalized mass). Explicitly weighting the cutoff boundary directly targets the dominant runtime error mode.

### Four Caveats / Mathematical Safeguards (Where Naive EAR Fails)
1. **Low-entropy positions are nearly identical:** When `p_top1 > 0.90`, top-20 already captures `>99.9%` of mass. Most gains will appear on higher-entropy domains (Agentic, General, uncertain Coding steps), not deterministic syntax tokens.
2. **MCKP bit-allocation additivity (critical):** Single-tensor perturbation loss `1 - EAR_i = TV(p, q_i)` scales **linearly** with weight noise `sigma_i ~ 2^(-b_i)`, whereas KLD scales **quadratically** (`sigma_i^2 ~ 2^(-2 b_i)`). Across independent layers, zero-mean logit perturbations add in **variance**, so whole-model `1 - EAR_total ~ sqrt(sum_i (1 - EAR_i)^2)`. Plugging raw `1 - EAR_i` into `amp_mckp_alloc.cpp` with `power_law_alpha = 2.0` would square-root sensitivity ratios and starve critical layers (layer 0, attention, down projections). Squaring probe EAR loss `S_i = (1 - EAR_i)^2` restores both exact variance additivity across layers and `2^(-2 b)` scaling!
3. **Vanishing gradients in pure smooth-EAR:** Replacing `|q_v - p_v|` with Charbonnier `sqrt((q_v - p_v)^2 + eps^2) - eps` yields `dL/dz_v = (1/tau) * q_v * (g_v - sum_u q_u g_u)`. Because `q_v` multiplies the gradient, if a valid teacher token collapses to `q_v ~ 0`, its recovery gradient vanishes! Therefore, for gradient-based polishing, we must test pure smooth EAR alongside:
   - **Sampler-aware KLD** (`KL(p^(S) || q_tau)`, non-vanishing gradient `q_tau - p^(S)` focused strictly on the runtime top-20 support), and
   - **Soft sampler-aware EAR + cutoff-boundary margin** (smooth sigmoid top-k mask around student `theta_k = 0.5*(z_(k) + z_(k+1))`, plus explicit rank 15–20 vs 21–30 margin loss and a small KL anchor so collapsed tokens still recover).
4. **Anti-gaming / multi-metric discipline:** Polishing with top-k=20 objectives could over-sharpen logits to boost sampler EAR at the cost of full-vocab KLD or calibration outside top-20. Every experiment must report **EAR@50, sampler-aware EAR@20, full-vocab KLD, and Top-1** per domain (Coding, Agentic, RAG, General) with paired block-bootstrap CIs at identical exact byte count.

---

## 2. Where EAR Plugs Into the Native C++/CUDA Encoder

| Stage | File(s) | Plug-In Design | Default | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Pass 1: Input Hessian (`X^T X`)** | `amp_cal_engine.cpp` | **Do NOT reweight.** Keep unweighted 1M-token `X^T X`. | Unchanged | Proof Report showed losing 1M-token Hessian rank destroys wide layers (`K=9216`). |
| **Pass 2: Sensitivity Probe -> MCKP Bit Alloc** | `amp_cal_engine.cpp`, `amp_mckp_alloc.cpp`, `amp_cal_format.h` | Add `--probe-metric <kld\|ear50\|ear100\|sampler-ear>` (default `kld`). Forward-only (zeroth-order): exact hard `top_k=20, temp, top_p, min_p` works with zero differentiability issues! Store variance-additive `(1 - EAR)^2` into `AmpProbeRecord::delta_kld` (preserving `.ampcal` v2 binary compatibility!). | OFF (`kld`) | Zero extra runtime cost during probing; directly redirects bit budget toward layers that protect runtime top-20/top-50 acceptance. |
| **Post-Encode Whole-Model Polishing** | `amp_kl_polish.h/.cpp`, `llama_amp_quantize_main.cpp` | Add `--polish-loss <kl\|ear100\|ear50\|sampler-kl\|soft-ear20>` (default `kl`), sampler knobs (`--sampler-temp`, `--sampler-top-k`, `--sampler-top-p`, `--sampler-min-p`), `--polish-norms-only`, `--polish-val-tokens`, `--polish-l2`. Optimize on `>= 65K` diverse tokens; evaluate BOTH validation KLD and validation sampler-aware EAR@20 for the strict revert guard. | OFF (`kl` when `--kl-polish` enabled) | 0 extra output bytes (in-place 1D norms + FP16 slab scale headers). |
| **YAQA Output Fisher (`A`)** | `amp_yaqa.h/.cpp`, `llama_amp_quantize_main.cpp` | Add `--yaqa-target <full\|ear50\|sampler20>` (sample `y ~ p^(S)` so `F_z = diag(p^(S)) - p^(S) p^(S)^T` zeroes tail gradient noise) AND `--yaqa-keep-cal-b` (preserve full-rank 1M-token `.ampcal` input Hessian `B`, fixing the Proof Report regression). | OFF | Allows testing two-sided Fisher with EAR-focused output sensitivity without corrupting `B`. |
| **Held-Out E21 Scorer** | `tools/perplexity/kld-topk.h`, `tools/kld-depth/kld-depth.cpp` | Add reusable `ear_at_k` (EAR@50, KL@50), independent runtime `sampler_dist` (`temp/top_k/top_p/min_p`), `sampler_ear`, and `agree_at_k` (AGREE@20). Gated behind `KLD_EAR_METRICS=1` (zero change to `KLDDPTH2` base files or default CSV). | OFF (env opt-in) | Works directly against existing full-vocab `KLDDPTH2` teacher base files. |

---

## 3. Exact Mathematical Formulations

### 3.1 Evaluation Metrics (Scorer & Probe)
Given reference log-probs `lp[0..V-1]` and student logits `z[0..V-1]`:
- **EAR@N (`N=50` or `N=100`):** Let `S_N` be the `N` largest indices of `lp`. Renormalize `p_tilde_v = exp(lp_v) / sum_{u in S_N} exp(lp_u)` and `q_tilde_v = exp(z_v) / sum_{u in S_N} exp(z_u)` for `v in S_N`. Then `EAR@N = sum_{v in S_N} min(p_tilde_v, q_tilde_v)`. (Identical convention to existing `kld_topk::over` for `EAR@10`.)
- **Sampler-Aware EAR (`EAR_sampler`, default `top_k=20, temp=1.0, top_p=0.95, min_p=0.0`):**
  For a logit/log-prob vector `x`:
  1. Keep the `K = top_k` largest entries (ties broken by lower token ID).
  2. Scale by `1 / temp` and compute softmax probabilities over those `K` entries.
  3. If `min_p > 0`: discard entries with `p_i < min_p * p_max` (always keeping at least the top-1 entry).
  4. If `top_p < 1.0`: in descending order, keep the minimal prefix whose cumulative mass `>= top_p` (always keeping at least 1 entry).
  5. Renormalize surviving entries to sum to `1.0`.
  Apply steps 1–5 **independently** to reference `lp` -> `p^(S)` and student `z` -> `q^(S)`. Then:
  `EAR_sampler = sum_{v in supp(p^(S)) intersect supp(q^(S))} min(p^(S)_v, q^(S)_v)`.

### 3.2 Differentiable Optimization Objectives (Post-Encode Polishing)
In Pass A, for each training position we cache the teacher's top-256 `(ids, raw_logits_shifted, probs)` (shifted so `max_logit = 0`; storing raw top-256 logits costs only 1 KB/pos and allows computing exact `top-100`, `top-50`, `sampler-20`, and cutoff threshold `theta_ref_k = 0.5 * (z_ref_(k) + z_ref_(k+1))` cleanly).

1. **`kl` (Baseline):** Teacher `p` renormalized over top-256; student `q = softmax(z)` over full vocab.
   `L = KL(p || q)`, `dL/dz_v = q_v - p_v`.
2. **`ear100` / `ear50` (Smooth Bounded EAR@N):** Teacher `p^(N)` renormalized over top-N (`N=100` or `50`); student `q = softmax(z)` over full vocab (so leaked mass outside top-N is penalized!).
   `L = 0.5 * sum_v (sqrt((q_v - p^(N)_v)^2 + eps^2) - eps)` with `eps = 1e-4`.
   Let `g_v = 0.5 * (q_v - p^(N)_v) / sqrt((q_v - p^(N)_v)^2 + eps^2)`.
   Then `dL/dz_v = q_v * (g_v - sum_u q_u g_u)`.
   (Note: to prevent vanishing gradients on collapsed tokens where `q_v << p_v`, we also check pure smooth EAR vs adding a tiny `0.05 * KL(p^(N) || q)` stabilizer if needed; we keep `ear50`/`ear100` pure smooth-EAR so the ablation is clean!)
3. **`sampler-kl` (Top-20 Sampler-Focused KLD):** Teacher `p^(S)` via exact runtime sampler (`top_k=20, temp, top_p, min_p`); student `q_tau = softmax(z / temp)` over full vocab.
   `L = KL(p^(S) || q_tau)`, `dL/dz_v = (1 / temp) * (q_tau,v - p^(S)_v)`.
   Smooth, non-vanishing gradient, zero effort spent on relative ordering outside runtime top-20, still suppresses mass leaking outside top-20.
4. **`soft-ear20` (Soft Sampler-Aware EAR + Cutoff-Boundary Ranking Loss on Ranks 15–30):**
   - **Soft Top-K Student Distribution:** Find student's `k`-th and `(k+1)`-th largest logits (`k = top_k`, default 20), set `theta_s = 0.5 * (z_(k) + z_(k+1))`. Define smooth gate `m_v = sigmoid(beta * (z_v - theta_s) / temp)` with sharpness `beta = 4.0`, and effective logits `u_v = z_v / temp + log(m_v) = z_v / temp - softplus(-beta * (z_v - theta_s) / temp)`. Student soft top-k distribution is `q_soft = softmax(u)`.
   - **Soft EAR term:** Smooth Charbonnier TV between `p^(S)` and `q_soft`: `L_ear = 0.5 * sum_v (sqrt((q_soft,v - p^(S)_v)^2 + eps^2) - eps)`, backpropagated cleanly through `du_v/dz_v = (1/temp) * (1 + beta * (1 - m_v))` and `du_v/dtheta_s = -(beta/temp) * (1 - m_v)` into `z_(k), z_(k+1)`!
   - **Cutoff-Boundary Margin Term (ranks 15–30 for `k=20`):**
     Let `theta_t = 0.5 * (z_t_(k) + z_t_(k+1))` be the teacher's cutoff midpoint.
     - For teacher ranks `r in [max(0, k-6) .. k-1]` (ranks 15–20, just inside): target margin `d_r = (z_t_r - theta_t) / temp > 0`. Penalize shortfall `s_r = d_r - (z_r - theta_s) / temp` via `w_in * softplus(gamma * s_r) / gamma`.
     - For teacher ranks `r in [k .. min(K_cache-1, k+10)]` (ranks 21–30, just outside): target gap `d_r = (theta_t - z_t_r) / temp > 0`. Penalize intrusion `s_r = d_r - (theta_s - z_r) / temp` via `w_out * softplus(gamma * s_r) / gamma`.
   - **Small Anti-Collapse Anchor:** `+ 0.1 * KL(p^(S) || q_tau)` ensures any heavily suppressed in-support token always receives a clean recovery gradient.
   - Total loss: `L = L_ear + lambda_cut * L_cutoff + 0.1 * KL(p^(S) || q_tau)`.

---

## 4. Planned Controlled Experiment Matrix (Identical Exact Byte Count)

### Phase A: `q35_4b-bf16.gguf` at 3.0 bpw (2.12 GiB exact, RTX 3090 via cardq)
1. **Bit-Allocation Probe Ablation (no polish, 1M-token v2 calibration, identical bytes):**
   - `probe-kld` (baseline) vs `probe-ear50` vs `probe-sampler-ear20` (variance-additive `(1 - EAR)^2`).
2. **Post-Encode Polishing Objective Ablation (starting from the EXACT same quantized base GGUF, `>= 65K` diverse real calibration tokens, 0 extra bytes):**
   - `base` (unpolished 1M-cal 3.0 bpw)
   - `polish-kl` (full-vocab KL baseline)
   - `polish-ear100` (smooth EAR@100)
   - `polish-ear50` (smooth EAR@50)
   - `polish-sampler-kl` (top-20 sampler-focused KLD)
   - `polish-soft-ear20` (soft sampler-aware EAR@20 + ranks 15–30 cutoff-boundary loss)
   (Plus norm-only vs norm+scale check if overfitting appears.)
3. **Held-Out 4-Domain Evaluation (`llama-kld-depth`, `KLD_FULL_VOCAB=1 KLD_EAR_METRICS=1`, SJ-KVaRN 4/4, `ub=5`, vs BF16 parent):**
   - Coding (`coding_gate.txt`), Agentic (`agentic_gate.txt`), RAG (`rag_gate.txt`), and General (`kld_web.txt`, zero overlap with calibration).
   - Report **EAR@50, sampler-aware EAR@20, KLD (2 s.f.), Top-1 (0.1%)** with 95% moving-block bootstrap CIs and paired delta CIs vs baseline.

### Phase B: `Qwen4-35B-A3B` at 24 GB HQ Size
- Run the winning objective(s) vs full-KLD control at identical exact byte count on `Qwen4-35B-A3B` (24 GB HQ), evaluating all 4 domains with paired CIs.

---

## 5. Addendum: Tail-Lumped `kl-p999` & Long-Context Truncated-BPTT Polishing

### 5.1 Unbiased Tail-Lumped Formulation (`db34ee2a1`, `1e2a47e54`)
Comparing a renormalized top-K/sampler teacher distribution against an unrenormalized full-vocab student distribution creates a non-zero gradient at `z_student == z_teacher`, over-sharpening logits. Fixing all polish objectives to the **tail-lumped formulation** (`KL(p_S U {p_tail} || q_S U {q_tail})` and `TV(p_S U {p_tail}, q_S U {q_tail})`) guarantees exact zero loss and zero gradient (`||grad(z_teacher)||_inf < 1e-5`) at `z_student == z_teacher` while imposing zero penalty on relative ordering inside the lumped tail.
- **`kl-p999` (`--polish-loss kl-p999`, `--probe-metric kl-p999`, default OFF):** Selects the minimal teacher prefix `S` whose cumulative true full-vocab probability mass `>= 0.999` (up to top-1024 in polish, exact full-vocab in probe) and lumps the remaining `<= 0.001` tail into one bucket on both sides. Drops bottom-0.1% vocabulary noise while retaining smooth KL curvature and avoiding the `+5-7%` KLD drift observed on bounded L1/Charbonnier `ear100`/`ear50`.

### 5.2 Fixing Short-Context Polishing Regression on Long-Context RAG (`--polish-deep-frac`, `--polish-deep-ctx`, default OFF)
Round-2 polishing on isolated `512`-token windows (`llama_memory_clear` before every window) improved short-context General prose (`+0.25 pp`, KLD `-2.2%`) but mildly regressed long-context RAG (`-0.10` to `-0.26 pp`, 6.3K continuous tokens) on hybrid SSM+Attention `q35_4b`: optimizing 1D RMSNorms and FP16 row scales solely on positions `0..511` shifts normalization scales away from deep-context (`2K-6K`) recurrent SSM states and full-attention KV caches.
- **Truncated-BPTT Long-Context Window Mixing:** For a configurable fraction `--polish-deep-frac` (e.g., `0.50`) of both training and validation sequences, prefill a contiguous prefix of `P in {1024, 2048, 3072, 4096}` tokens without tape recording (populating the exact deep KV cache and recurrent SSM state at ~40 ms/seq on RTX 3090, ~301 MiB F32 KV VRAM at 4.6K), then run exact reverse-tape backward on the subsequent `512`-token target window at positions `[P, P + 512)` with exact causal mask / `kv_len` VJP in `GGML_OP_FLASH_ATTN_EXT` (accumulating `dQ` over all `0..P+qi` and `dK/dV` over `P..P+qi` into `SET_ROWS`). Both training steps and the strict validation revert guard evaluate mixed short + deep windows so polishing cannot overfit short context at the expense of long-context RAG.

---

## 8. Addendum (2026-12-09): Why Polishing Worsened Held-Out KLD (+2% to +7%) & KLD-Safe Fix

Per-position forensic decomposition of all 4 held-out E21 domains (`N=10,417`) plus a GGUF norm/row-scale drift audit of `arm_pol_long_kl.gguf` vs `arm_base_kld.gguf` isolated the exact mechanism behind the `+2%` to `+7%` held-out KLD regressions across all prior polish arms:

1. **82–96% of the entire KLD increase comes from ~8 extreme outlier transition spikes (`kld = 8..21`) per structured domain — NOT from typical tokens:**
   - On `general` (`kld_web.txt`, `max=4.97`, 0 positions `> 5`), EVERY polish arm improved KLD (`-1.32%` to `-2.64%`) at all depths (`0..6000`) and all quantiles.
   - On `coding`, `agentic`, and `rag`, median KLD ALSO improved (`-1.5%` to `-5.9%`), yet mean KLD rose `+5%` to `+19%` because ~8 positions per domain jumped to `kld = 8..21` (e.g. RAG `pos 4716: 2.04 -> 21.03` with `nll_ref=7.52, nll_q 2.48 -> 0.00`; Coding `pos 2378: 4.91 -> 13.91` with `nll_ref=9.03, nll_q 5.00 -> 1.31`).
2. **Three interacting root causes verified in logs and weights:**
   - **Recurrent SSM state amplification under detached truncated BPTT:** In `q35_4b` (24/32 `GATED_DELTA_NET` SSM layers), the top 13 largest-drifting 1D norms were ALL `blk.{10..30}.ssm_norm.weight`, shifting systematically positive (`+0.05%` to `+0.34%` RMS). Because truncated BPTT detaches the prefix recurrent state and `AmpReverseTape` has no `GATED_DELTA_NET`/`SSM_CONV` VJP, long-context prose polish boosts post-SSM output gain (`ssm_norm`), causing recurrent state saturation (`nll_q -> 0.00`, `kld -> 21`) on repetitive structured C++/XML/RAG templates. Compare 512-only `pol_kl_p999` (Coding `+0.38%`, RAG `-0.04%`, `>5` spikes `46->44`) vs 50% long-ctx `pol_long_kl_p999` (Coding `+18.94%`, RAG `+7.44%`, `>5` spikes `46->52`).
   - **Vanishing EAR gradient at `q -> 0`:** Pure smooth EAR multiplies gradients by `q_v`, so when a 3-bit student puts `q -> 0` on a BF16 top token (`p = 0.9`), EAR applies ~zero restoring force while KL (`q - p`) penalizes `q -> 0` strongly.
   - **Calibration regime mismatch & step aggressiveness:** `polish_diverse_120k.txt` had `val_KL = 0.0836` (same low-KLD prose regime as `general`, 0 spikes `> 5`), with `lr=0.002`, `l2=0.005`, `±0.25` log-scale clamp.
3. **KLD-Safe Polish Guardrails (all opt-in, DEFAULT OFF):**
   - `--polish-skip-ssm`: freezes recurrent SSM parameters (`ssm_*`, `attn_qkv`, `attn_gate`, SSM-layer `attn_norm`), polishing ONLY exact-gradient FFN + full-attention blocks.
   - `--polish-freeze-output-norm`, `--polish-max-delta <val>` (tight log-scale clamp e.g. `0.06`), `--polish-guard-kl` (val revert guard requires `val_kl <= val_kl_before`), and `--polish-loss kl-ear100` (unbiased hybrid `KL-p999 + w * smooth EAR@100` combining KL's `q -> 0` spike barrier with EAR@100's acceptance focus).
   - Non-eval mixed code + technical doc + prose calibration corpus (`polish_code_rag_mix.txt`, 0% overlap with E21 prompts).
4. **GPU Utilization & `flash=0ms` Bug Fix:**
   - Profiling `pol3-long-kl-gpu` (`06c9d52d8`) showed `2.34x` wall speedup (`1,765 s -> 755 s`) but `25.7%` mean GPU util (`p50=14%`) because `cb_d2h` (`2,478 ms`, synchronous D2H across all ~1,800 forward nodes) + `elem` (`2,975 ms`, single-threaded `eval_broadcast_val` with 4 modulos/float in `MUL` + unparallelized `GLU`/`RMS_NORM`/`UNARY`) took 86% of time — and also exposed that statically skipping `SET_ROWS`/`CPY` capture broke `FLASH_ATTN_EXT` backward (`flash=0ms`, `89/105` norms).
   - Fixed via exact per-`(n_tok, n_prefix)` dynamic capture filtering in `eval_callback` (recording topology in `ask==true`, discovering the exact minimal `NEED_VAL`/`NEED_AUX` mask on pass 1, and letting `ggml_backend_sched` batch ~80% of forward nodes with zero GPU sync/D2H on pass 2+ while restoring `gpu_flash_hits == 8`), plus zero-modulo fused parallel `MUL`/`GLU`/`RMS_NORM`/`UNARY` + zero-copy `accum_move_or_add`.

