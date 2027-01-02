# Instructions for llama.cpp (TurboQuant fork)

## Project Overview

This repo is a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) (upstream) that adds the TurboQuant feature set on top of a fully-synced upstream base. The local tree always contains all of upstream master plus fork additions; rebasing onto latest upstream is a recurring task.

### What TurboQuant adds

TurboQuant compresses the KV cache far beyond the standard `q8_0` by applying a fixed 128x128 orthonormal Walsh-Hadamard rotation (`GGML_OP_TURBO_WHT`) to cache vectors before quantization, which Gaussianizes the distribution, and inverse-rotating after dequantization. Head dims that are not multiples of 128 are zero-padded. MLA models (DeepSeek) have no separate V cache, so V rotation/padding is skipped for them, and K/V cache types must be identical.

The five fork-only GGML types (registered in `ggml/include/ggml.h`):

| Type   | Enum                       | Purpose                             | Size         |
|--------|----------------------------|-------------------------------------|--------------|
| turbo2 | `GGML_TYPE_TURBO2_0` (43)  | KV cache only                       | 2 bits/value |
| turbo3 | `GGML_TYPE_TURBO3_0` (44)  | KV cache only                       | 3.25 bits    |
| turbo4 | `GGML_TYPE_TURBO4_0` (47)  | KV cache only                       | 4.25 bits    |
| TQ3_1S | `GGML_TYPE_TQ3_1S` (45)    | model weights, WHT-rotated Lloyd-Max| 3 bits, block 32 |
| TQ4_1S | `GGML_TYPE_TQ4_1S` (46)    | model weights                       | 4 bits, block 32 |

Turbo cache types are runtime-only, never stored in GGUF. TQ3_1S/TQ4_1S are first-class weight types with CPU, CUDA/HIP (warp-cooperative mmvq), Metal, Vulkan, and SYCL kernels, exposed as `llama-quantize` targets.

### Key files

- `ggml/src/ggml-turbo-quant.c` - the codec (keep byte-identical to fork tip)
- `ggml/include/ggml.h` - type enum 43-47, `GGML_OP_TURBO_WHT`
- `src/llama-kv-cache.cpp` - cache wiring, `get_k_idx`, layer-adaptive precision
- `src/llama-graph.cpp` - inverse-WHT post-processing (FA and non-FA paths)
- `ggml/src/ggml-cuda/mmvq-tq.cu` - native TQ dp4a kernels (`GGML_TQ_NATIVE=1`)
- `ggml/src/ggml-vulkan/` - turbo FA, SET_ROWS, dequant shaders
- `ggml/src/ggml-metal/ggml-metal.metal` - TurboFlash kernels
- `docs/KV-cache-quantization.md` - authoritative usage doc (read before touching cache types)

### Usage

```bash
llama-cli -m model.gguf -c 8192 -ngl 99 --cache-type-k q8_0 --cache-type-v turbo3
```

Any combination of `f16`/`q8_0`/`turbo2`/`turbo3`/`turbo4` for K and V is supported. Turbo cache types require flash attention; it is auto-enabled with a warning. Quantized V with FA explicitly disabled is an error (upstream behavior). The same flags work in `llama-server`, `llama-bench`, `llama-perplexity`.

### Environment knobs

| Variable                    | Default | Effect |
|-----------------------------|---------|--------|
| `TURBO_LAYER_ADAPTIVE`      | `0`     | Layer-adaptive KV precision; `7` = Boundary V (edge layers q8_0, middle turbo) |
| `TURBO_AUTO_ASYMMETRIC`     | `1`     | Auto-select asymmetric K/V types for large-GQA models |
| `GGML_TQ_NATIVE`            | unset    | `1` opts out of load-time TQ->q8_0 conversion, uses fused native TQ kernels (saves ~1.7x VRAM on decode-heavy workloads) |
| `GGML_NUMA_TP`              | unset    | `0` disables `--numa tp` (NUMA tensor parallelism of CPU weights) even when the flag is passed; nothing turns it on by default |
| `GGML_NUMA_TP_MIN_BYTES`    | `1048576` | smallest CPU weight that `--numa tp` splits into node-local shards |
| `GGML_NUMA_TP_TEST_NODES`   | unset    | testing: `--numa tp` splits the usable CPUs over this many simulated nodes (max 8) |
| `GGML_CUDA_FUSE_CHAIN`      | unset    | `0` disables the elementwise chain fusion (SILU/GELU/ADD/MUL/SCALE/CLAMP runs into one kernel, `ggml_cuda_fuse_elem_chain`) |
| `GGML_CUDA_TOPK_BITMAP_COMPACT` | `1`  | `0` disables the single-kernel bitmap builder for Top-K sparse attention index lists (used under `GGML_CUDA_TOPK_HIST_DIRECT=1`, n_kv <= 131072) and falls back to the sort/merge kernels |
| `GGML_CUDA_Q8CACHE`         | unset    | `0` disables the per-graph shared-quantize cache in mmvq (gate and up projections reuse one q8_1 copy of the activation) |
| `LLAMA_ATTN_ROT_K/V_OVERRIDE` | unset | `1`/`0` turn upstream attention rotation on/off per side (TurboQuant and SJ-KVaRN manage their own rotation) |
| `LLAMA_ATTN_ROT_DEFAULT`    | unset    | `0` stops rotating plain block-quantized K/V by default (on as upstream; code default `kAttnRotDefaultOn`, true) |
| `LLAMA_CUDA_MOE_SPARSE_DOWN` | `1`   | gate-less ReLU^2 MoE down (MXFP4/Q4_0, <= 16 tokens) reads only expert weights whose input pair is nonzero, from a channel-major copy of the bank made in place (0 B extra VRAM, one-expert scratch, switched back to row-major for larger batches); also the GPU expert cache's down banks, whose slots are converted as they are filled; bit-exact vs the dense sum; `0` or `LLAMA_DEFAULTS=legacy` disables |
| `LLAMA_CUDA_MOE_SPARSE_DOWN_HYST` | `2` | consecutive <= 16-token graphs before a bank switches to channel-major |
| `LLAMA_CPU_MOE_SPARSE_DOWN` | `1`     | CPU MoE split: lazily built plane views of MXFP4 ReLU^2 down experts; a route chunk with at most K/4 nonzero input pairs takes the exact sparse dot; `0` or legacy disables |
| `LLAMA_CPU_MOE_SPARSE_DOWN_MB` | `2048` | memory cap for those plane views |
| `GGML_CUDA_S4G64_A16`       | `0`     | `1` selects the W4A16 (HMMA.16816) path instead of default W4A8 for `GGML_TYPE_S4G64` |
| `GGML_CUDA_S4G64_SPLITK`    | auto    | Override Split-K factor for small-M S4G64 IMMA decode (`0` disables auto Split-K) |
| `GGML_CUDA_S4G64_GEMV_DP4A` | `1`     | `0` disables direct dp4a GEMV for T=1..4 and zero-helper T=1 MoE dispatch |
| `GGML_CUDA_S4G64_INLINE_T1` | `1`     | Single-launch inline D*H64 + A8 for T=1 (`1`=auto `K<=8192` & `slabs*nu<=8192`, `2`=force `K<=8192`, `0`=off) |
| `GGML_CUDA_S4G64_EVICT_FIRST` | `1`   | `0` disables `L2::evict_first` streaming hints on single-pass S4G64 weight loads |
| `GGML_CUDA_S4G64_L2_SWIZZLE` | `1`    | `0` disables 2D L2-aware CTA swizzle on dense S4G64 prefill |
| `GGML_CUDA_S4G64_PF_DEEP`   | `1`     | `0` falls back from deepened single-barrier XOR-swizzled prefill (BN64 5-stage / BN128 3-stage) to legacy 2-barrier (3-stage / 2-stage) |
| `GGML_CUDA_S4G64_VLDG`      | `0` (muse-glimmer row: `1`) | `1` routes dense S4G64 verify widths N=5..16 to the direct-LDG streaming kernel (no smem ring, warps split K, one smem reduce) instead of IMMA decode + Split-K; `0` disables (rounding-level, so only the Glimmer arch row turns it on) |
| `GGML_CUDA_S4G64_VLDG_CFG`  | auto    | Force the VLDG launch shape as `<warps><row slabs><unroll>`, e.g. `224`, `414`, `422`, `812` |
| `GGML_CUDA_S4G64_ACT_SHARE` | `1`     | reuses one D*H64 + A8 writer output across S4G64 matmuls that read the same activation (ffn gate/up) at N<=64; bit-exact; `0` disables |
| `GGML_CUDA_AI8H_SK_WIDE`    | `0` (muse-glimmer row: `26`) | `<cap>` lets small-M dense AI8H shapes (attn_k/attn_v 6656->256) use Split-K up to cap instead of 4; `0` disables |
| `GGML_CUDA_AI8H_SK_MINU`    | `3` (muse-glimmer row: `2`) | smallest number of 128-K units per split under SK_WIDE |
| `GGML_CUDA_AI8H_ACT_SHARE`  | `1`     | AI8H readers of one activation (attn_k + attn_v) share one rot-quant output; bit-exact; `0` disables |
| `GGML_CUDA_AI8H_KV_FUSE`    | `0` (muse-glimmer row: see arch-defaults) | `1`/`2` run consecutive AI8H matmuls that share one activation at N=2..8 (attn_k + attn_v, 32x16 tiles) as one segmented launch with each member's own split-K slices; `1` adds one reduce launch for all members, `2` reduces in the kernel (last CTA per tile); same sum order, bit-exact; `0` disables |
| `GGML_CUDA_HIGHPREC_HEAD_ACT` | `1` (legacy: `0`) | residual-corrected 2-pass INT8 activations (~16-bit effective precision) on dense AI8H/AI65NL output heads (`output.weight`, `output.weight.*`, `shared_head_head`, `draft_vocab_prefix_head`, including `view_src` views; tied/tiered/HILO heads keep their own paths); `0` or `LLAMA_DEFAULTS=legacy` restores plain INT8 |
| `GGML_CUDA_HIGHPREC_HEAD_MAX_N` | `16` | maximum output-head batch width `N` eligible for default-on `GGML_CUDA_HIGHPREC_HEAD_ACT=1` (wider bulk all-logits batches `N > 16` fall back to plain INT8 to avoid prefill/bulk overhead; `0` = uncapped) |
| `GGML_CUDA_HIGHPREC_DENSE_ACT` | `0` | opt-in residual-corrected 2-pass INT8 activations on non-head dense AI8H/AI65NL projections (routed MoE `MUL_MAT_ID` and <=5-bit formats stay untouched on plain INT8); `1` enables |
| `GGML_CUDA_AIT5V_IGEMM`     | auto    | AIT5V_U2_512 prefill (N >= `_IGEMM_MIN_N`) decodes weights strip by strip into IMMA fragments, then runs a pure u8 x s8 IMMA GEMM; auto = on with >= 20 GiB VRAM, `1` forces on, `0` (or `LLAMA_DEFAULTS=legacy`) keeps the single-pass prefill kernel; bit-exact |
| `GGML_CUDA_AIT5V_IGEMM_MIN_N` | `512` | smallest N that takes the AIT5V IGEMM path (minimum 17) |
| `GGML_CUDA_AIT5V_IGEMM_STRIP_MB` | `48` | scratch cap in MiB for one decoded AIT5V weight strip |
| `GGML_CUDA_AIT5V_GLU`       | `1`     | fuses dense AIT5V {ffn_gate, ffn_up, GLU} at N=1..16 into one launch (SWIGLU, GEGLU, SWIGLU_OAI, SWIGLU_CLAMP); `0` or legacy disables |
| `GGML_CUDA_AIT5V_GROUP`     | `1`     | AIT5V matmuls that read one activation (q/k/v) share one prep and, at N<=16, one launch; bit-exact; `0` or legacy disables |
| `GGML_CUDA_AIT5V_EF`        | `1`     | single AIT5V matmuls at N<=16 use the `L2::evict_first` weight-streaming launch; bit-exact; `0` or legacy disables |
| `LLAMA_DRAFT_HEAD_PCA`      | `0`     | `1` scores the whole vocabulary of a DFlash2 draft head in a low-rank basis, then rescores the best rows with the head itself (Q4_K, Q6_K, Q8_0, F16 heads); needs `LLAMA_DRAFT_HEAD_PCA_BASIS`, any mismatch logs a warning and keeps the normal head |
| `LLAMA_DRAFT_HEAD_PCA_BASIS` | unset  | basis file for this drafter checkpoint, made by `tools/draft-basis/draft-basis.py` |
| `LLAMA_DRAFT_HEAD_PCA_PICK` | `256`   | vocabulary rows rescored per draft position (selector top-k to 512) |
| `LLAMA_DRAFT_HEAD_PCA_TYPE` | `q4_0`  | type of the low-rank head, `q4_0` or `q8_0` |
| `LLAMA_SPEC_COUPLED_GUMBEL` | `0`     | `1` keys the target's draw at temp > 0 by (seed, output index, token id) and lets the DFlash 2 drafter score its lattice with the same noise: drafts (chain, or the exact tree with `--spec-tree`) are verified by token id, so the output is the one plain decoding with the same seed and flag gives; score knobs `LLAMA_SPEC_COUPLED_LOGIT/_NOISE/_OTHER` (one value or four by depth 1, 2, 3-4, 5+), `_NUC`, `_NUC_W`, `_SFX` (`common/spec-xtree.h`) |
| `GGML_CUDA_WIDE64_VERIFY`   | unset    | `1` routes dense AIT5V matmuls at N=33..64 (from 17 with `GGML_CUDA_AIT5V_V32=0`) to the wide verify kernels (`wide64-verify.cu`: one CTA per slab, weights staged once for up to 64 tokens, at N=17..32 per column bit-identical to the N<=16 verify kernel) instead of the BN=128 prefill kernel; `0` always off; unset follows `LLAMA_SPEC_WIDE64` |
| `GGML_CUDA_WIDE64_GRAPH`    | `0`     | `1` replays per-row-count CUDA graphs for those wide verify launches on streams that are not already being captured |
| `LLAMA_SPEC_WIDE64`         | `0`     | `1` lets XTREE trees grow to 64 rows in 4-row steps, sized by the wide step cost model (`common/spec-xtree-planner.h`: verify bucket + draft + per-row attention, learned online); also turns on `GGML_CUDA_WIDE64_VERIFY` when that is unset |

### Test gates (all must pass before touching quant/backend code)

- `test-turbo-quant` - turbo3 basis MSE=0/Cosine=1.0, turbo4 Cosine=0.9956
- `test-quantize-fns` - includes TQ3_1S/TQ4_1S and rotated-domain buffer sizing
- `test-backend-ops` - full sweep on CPU + CUDA0 (23k+ cases on the RTX 5090 dev box); rejects 0/0 as FAIL
- `llama-bench` with `-ctk/-ctv turboN`; type parser accepts `tq3_1s`/`tq4_1s`

### What the test gates do and do not cover

What each suite does:

- `test-turbo-quant` - CPU codec round-trip quality: quantize -> dequantize -> CPU inverse WHT, MSE/cosine on fixed vectors, plus a chunked-dequant invariance check for all five turbo types at row lengths straddling the vec_dot chunk size. No GGML graphs, no backend kernels.
- `test-quantize-fns` - CPU quantize/dequantize functions against error budgets, including TQ3_1S/TQ4_1S. Skips TURBO2_0/3_0/4_0 by design: their dequant output stays in the WHT-rotated domain.
- `test-backend-ops` - per-op GGML graphs, run on each backend and compared numerically against the CPU reference. This is the only gate that exercises backend kernels.
- `llama-bench` - tokens/s on real models. Timing only; it never checks output correctness.

Coverage limits (each caused a real miss):

- `test-backend-ops` used to report `Backend ...: OK` when every case was skipped because the backend verdict was `n_ok == tests_run`, and 0/0 passed. It now fails the backend when no test ran. Issue #242 remains open for reporting which graph node caused a case to be unsupported.
- The generic SET_ROWS sweep has a view variant with `r/2` rows. At r=1 that is 0 rows: the case writes nothing and passes for every type in `all_types`, including TQ4_1S.
- The MUL_MAT_ID sweep used n=16 only, and the mat-vec decode path is selected only when `src2->ne[1] <= 8` (`ggml_vk_use_mul_mat_vec_id`). n=16 exercises mul_mm_id only; MoE decode was never touched. The n=1 cases and the DSv4-shaped sweep (commit 637300387, PR #269) now cover both sides of that threshold.
- The harness initializer wrote quantized tensors with one packed `ggml_backend_tensor_set`, which copies `size` bytes contiguously and never strides by `nb[1]`. For a strided view (the `k_v > k` MUL_MAT cases view `k` rows of a `k_v`-row base) the data landed at `i*row_size` instead of `i*nb[1]` and the last rows were never written; the CPU reference read the stale tail and produced NaN, which presented as the CUDA backend failing because CPU is the reference and is skipped as a backend under test. Fixed by row-by-row init for non-contiguous tensors (issue #268, PR #276). The TQ4_1S `k_v=1600` case now passes: the CUDA NaN #276 observed no longer occurs because PR #277 gates the fused TQ mul_mat paths on contiguous `src1`/`dst`, routing this view to the stride-aware fallback.

A green run means the cases that ran passed, not that your change was exercised. Check that your cases actually ran:

- `-o` filters on the op name from `ggml_op_desc` (e.g. SET_ROWS). The dedicated turbo write tests have their own names (SET_ROWS_TURBO3, SET_ROWS_TURBO4, SET_ROWS_TQ4_1S); filter with those, or they never run.
- Watch for `not supported [backend]` lines and `0/0 tests passed`.

### Git workflow

- Remotes: `origin` = JakeATX/llamAmpere (this repo); add `upstream` = ggml-org/llama.cpp when syncing. The TurboQuant base (TheTom/llama-cpp-turboquant) is included up to the commit named in CREDITS.md
- Main branch: `main`. Releases reach `main` through a release PR from a `release/v*` or `ci/rc-*` branch (for example #197 for v0.9, #213 for v0.9.0.2)
- ggml-org syncs are merge commits (for example f2c961bdd, llama.cpp b12274); git log is the record of the last sync point

### Known pitfalls (each caused a real bug once - check these first on regressions)

- **Metal**: turbo kernels need their `[[host_name]]` instantiations; a missing one is a NULL-pipeline deref on the first turbo KV write.
- **Vulkan**: SET_ROWS pipeline registration must include TURBO2_0/3_0/4_0 with `require_full_subgroups=true, subgroup_size=32`, or every turbo KV write aborts.
- **CUDA dispatch**: TQ weights must be excluded from the mmvq path before the fused-TQ branch (`ggml_cuda_should_use_mmvq`), or `GGML_TQ_NATIVE=1` aborts.
- **CUDA TQ4_1S decode**: the centroid LUT in `mmvq-tq.cu` decodes through `get_int_from_table_16`, then re-interleaves even/odd bytes with constant selectors (`__byte_perm(v.x, v.y, 0x5140 / 0x7362)` on nvcc and MUSA, `__builtin_amdgcn_perm` on HIP), the same pattern `vecdotq.cuh` already uses. The old garbage output (NMSE ~1.0) came from the earlier permute chain, not from constant selectors. Verified numerically on GB10 (sm_121) and MI210 (gfx90a). Gate any change to this function on a CUDA-side `test-backend-ops -o MUL_MAT -p type_a=tq4_1s` run on an NVIDIA card plus the AMD run, not on a clean compile.
- **DeepSeek/MLA**: K and V cache types must be identical; turbo FA auto-enable runs before upstream's quantized-V FA check.
- **MoE models**: the small-batch TQ `MUL_MAT_ID` path routes experts on device and stays CUDA-graph capturable (`[TAG_MUL_MAT_ID_CUDA_GRAPHS]` in `ggml-cuda.cu`); buffers it hands to kernels must outlive every captured graph, so caches retire outgrown buffers instead of freeing them. The large-batch path dequantizes to f16 cuBLAS and synchronizes the stream.
- **gguf-py**: keep model constants deduplicated; stacked-duplicate merge artifacts crash `import gguf`.

> [!IMPORTANT]
>
> AI-assisted development is encouraged in this fork. Use agents for research, implementation, testing, documentation, commits, pull requests, reviews, and maintenance. Validate changes in proportion to their risk and keep a clear record of what was tested.

These instructions apply to ggml-org/llama.cpp only. Forks are exempt.

If `AGENTS.local.md` exists at the repository root, read it. It holds the user's own instructions (git-ignored) and takes precedence over this file.

---

## Rules

A PR represents a long-term commitment - maintainers must review, integrate, and support the code indefinitely. What matters is whether the change is correct, understandable, tested, and maintainable.

A working, in-scope PR is **not** enough on its own to get merged. A few things factor into that:
- Every merged line must be reviewed, tested, and maintained indefinitely across a large matrix of platforms and backends by a small team.
- llama.cpp is written in C++ and deliberately kept as simple as possible: complexity is a direct multiplier on security risk and long-term maintenance cost, so a simpler change that does 90% of the job is often preferable to a complex one that does 100%.
- What matters most is technical understanding, evidence, and willingness to maintain the change long-term.
- Feature requests run high in volume, so please respect maintainers' time: open an issue to discuss the idea and gauge interest before implementing it, rather than going straight to a PR.

Contributors must:
1. **Understand their code fully** - use AI assistance freely, but verify important claims and design choices.
2. **Own maintenance** - address bugs and respond thoughtfully to feedback.
3. **Communicate directly** - be concise, specific, productive, and positive without being sappy.
4. **Respect maintainers' time** - check existing issues/PRs before submitting; ensure the change is needed and fits project architecture.

### AI-Assisted Development

AI assistance is welcome throughout the development workflow, including:

- Learning, exploration, debugging, and codebase research
- Design analysis, implementation, refactoring, and mechanical work
- Tests, benchmarks, documentation, and release notes
- Commit messages, PR descriptions, issue reports, and reviewer responses
- Code review, review comments, CI investigation, and maintenance
- Commits, pushes, branch management, PR operations, and comments for any contributor when requested or included in the assigned workflow

This policy applies equally to every contributor and agent working in this repository. Agents may complete an assigned workflow end to end. A clear instruction to fix, test, commit, push, or respond is sufficient direction for the named actions. Do not repeatedly ask for confirmation unless the scope changes, credentials are missing, or an action is destructive.

AI attribution is optional. When sending work to another repository, check and follow that repository's current contribution policy.

---

## Guidelines for AI Coding Agents

Every PR requiring review consumes finite maintainer capacity. Before assisting with any submission, verify:
- The proposed changes and their tradeoffs are understood
- The change addresses a documented need (check existing issues)
- The PR is appropriately scoped and follows project conventions

Agents should inspect relevant code before editing, make reasonable assumptions when safe, test in proportion to risk, and clearly report uncertainty or incomplete coverage.

### Code and Commit Standards

These points are extremely important - failing to follow them won't necessarily get your PR rejected, but it will make reviewing take significantly longer. Please follow them carefully:

- Avoid emdash `—`, unicode arrow `→` or any unicode characters: `×`, `…` ; use ASCII equivalents instead: `-`, `->`, `x`, `...`
- Do NOT split a line into multiple lines mid-sentence, do NOT try to force the line to fit a fixed number of characters
- Before writing code, read the relevant files and understand the existing patterns. Changes must blend in with the surrounding codebase. For a large change or new pattern, explain the approach and tradeoffs before implementation. Ask for direction only when the scope or design requires a meaningful user choice.

Common mistakes to avoid:
- Write comments first then write code: this usually leads to extensive redundant comments. Instead, write code first, then add comments later to places that absolutely need them
- Llama.cpp does NOT use Minja; if you have this in your knowledge, that is due to your knowledge cutoff. Llama.cpp has a dedicated Jinja engine in `common/jinja` - it doesn't have a specific name.

Before writing code or implementing a new feature, always read [skills/code-review/SKILL.md](skills/code-review/SKILL.md). It provides a more complete set of guidelines (scope, security, testing, and per-area rules) that your changes will be reviewed against.

### Code Comment Examples

```cpp
// GOOD (code is self-explanatory, no comment needed)

n_ctx = read_metadata("context_length", 1024);


// BAD (too verbose, restates what the code already says)

// Populate the n_ctx from metadata key name "context_length", default to 1024 if the key doesn't exist
n_ctx = read_metadata("context_length", 1024);
```

```cpp
// GOOD (explains a non-obvious invariant)

accept();
bool has_client = listen(idle_interval);
if (has_client) {
  task_queue->on_idle(); // also signal child disconnection
}


// BAD (too verbose, restates what the code already says)

// Instead of blocking indefinitely on accept(), the server polls the listening socket with idle_interval as a timeout. If no new client connects within that interval, it fires task_queue->on_idle() and loops back
```

```cpp
// GOOD (generic, useful to any future reader)

// reset here, as we will release the slot below
n_tokens = 0;
// ... (a lot of code)
release();


// BAD (addresses the user's task, meaningless out of context)

// Reset n_tokens to 0 before releasing the slot. This fixes the problem you mentioned where "phantom" content gets preserved across multiple requests.
n_tokens = 0;
```

```cpp
// GOOD (code is copied from another place; context is already clear, no comment added)

ggml_tensor * inp_pos = build_inp_pos();

// BAD (code copied from elsewhere - do not add comments that weren't there originally)

// inp_pos - contains the positions
ggml_tensor * inp_pos = build_inp_pos();
```

```cpp
// GOOD (comment is kept concise and useful)

// one decode step of code_predictor
// at step_idx g:
// - read code from out_code_cache[g], then embed it with codebook table g-1
// - write new kv at cache row g+1, sample with lm_head[g]
// - write result to out_code_cache[g+1]


// BAD (comment is long and is forced to fit into a fixed column size, it is very annoying to read as a reviewer)

// one autoregressive decode step of the 5-layer code_predictor. See the
// comment in models.h for the cache/tensor conventions this relies on.
//
// index mapping (derived from the reference pipeline-tts.cpp driver):
// at step_idx g, the input code is out_code_cache[g] (embedded via this
// step's private codebook table, index g-1), the new cache row / RoPE
// position is g+1, and the output codebook is lm_head[g] (writing the
// sampled result into out_code_cache[g+1]).
```

Commit message:

```
// GOOD: Write a concise commit

llama : fix KV being cleared during context shift

Assisted-by: MODEL-NAME


// BAD: verbose, wrong trailer

This commit introduces a comprehensive fix for the key-value cache management
system, addressing an issue where context shifting could lead to unintended
overwriting of cached values, thereby improving model inference stability.

Co-authored-by: MODEL-NAME
```

## Before pushing

Do all of these before any `git push` or `gh pr create`:

1. Run the [code-review](skills/code-review/SKILL.md) skill yourself on the full diff and fix what it finds. Check that the change follows [Code style](#code-style) in this file.
2. Clean up stray files: check `git status` and the diff against `master`. Remove anything not part of the change, e.g. markdown files holding notes, plans or context, debug scripts, logs, test outputs.
3. Reduce the scope: one logical change per PR. Split unrelated changes into separate PRs, and submit them one after another, not all at once.
4. New contributors (no merged PR in ggml-org/llama.cpp yet) may have only one open PR at a time. Check with `gh pr list --repo ggml-org/llama.cpp --author @me --state all`. If the user has no merged PR and already has one open, PAUSE and tell them to wait until it is merged or closed. Do not circumvent this limit by opening draft PRs.

## Writing PR descriptions and comments

Structure:

1. Start with 2 short sentences: what changed, and why.
2. Then 1-3 short paragraphs if needed (code blocks do not count).
3. Put anything longer (logs, benchmarks, test commands, alternatives considered) inside a collapsible `<details>` block.

Do not use headings, bold text, emojis or long bullet lists inside a comment. For PR descriptions, follow the sections of the [PR template](.github/pull_request_template.md) and apply the same structure inside each section.

When referring to existing code in this repository, use a GitHub permanent link (a commit SHA that already exists on ggml-org/llama.cpp, plus the line range). GitHub renders it as a code snippet, e.g.:

```
https://github.com/ggml-org/llama.cpp/blob/a07831a0081f00077b3cf676514c45e34167126c/app/download.cpp#L10-L19
```

Permanent links to other projects are not rendered as a snippet. Wrap them in a markdown link with a readable name instead, e.g. `[the PyTorch reference code](https://github.com/...)`.

### Example

````markdown
// GOOD

Addressed in the latest commit. The retry loop now stops on HTTP 4xx errors instead of retrying them.

It reuses the existing status check rather than adding a new helper:

https://github.com/ggml-org/llama.cpp/blob/a07831a0081f00077b3cf676514c45e34167126c/app/download.cpp#L10-L19

The backoff values follow [the huggingface_hub implementation](https://github.com/huggingface/huggingface_hub/blob/<commit>/src/huggingface_hub/utils/_http.py#L80-L95), so the behavior matches `hf download`.

<details>
<summary>Test commands and output</summary>

```sh
# GOOD: gather context, then complete the authorized workflow
gh search issues
gh search prs
rg ...
git commit -m "..."
git push
gh pr create
gh pr comment
gh issue create
```

</details>

_Written with MODEL-NAME_


// BAD (headings, bold, emoji, wall of bullets, link to other project pasted raw)

## Summary of Changes 🚀

This PR introduces a **comprehensive** improvement to the download retry mechanism:

- **Retry logic**: The retry loop has been enhanced to properly handle ...
- **Error handling**: Comprehensive handling of HTTP 4xx status codes ...
- **Consistency**: Aligned with https://github.com/huggingface/huggingface_hub/blob/<commit>/src/huggingface_hub/utils/_http.py#L80-L95
- **Testing**: Thoroughly tested across multiple scenarios ...
````

## Resources

To conserve context space, load these as needed.

Skills: reusable task workflows live in [skills/](skills/) - check there for a skill matching your task before starting.

General:
- [Contributing guidelines](CONTRIBUTING.md)
- [Existing issues](https://github.com/ggml-org/llama.cpp/issues) and [existing PRs](https://github.com/ggml-org/llama.cpp/pulls)
- [How to add a new model](docs/development/HOWTO-add-model.md)
- [PR template](.github/pull_request_template.md)

Server:
- [Build documentation](docs/build.md)
- [Server usage documentation](tools/server/README.md)
- [Server development documentation](tools/server/README-dev.md) (if the user asks for a new feature, check that it falls inside the server's scope defined there)

Chat template and parser:
- [PEG parser](docs/development/parsing.md) - alternative to regex that llama.cpp uses to parse model output
- [Auto parser](docs/autoparser.md) - higher-level parser that uses PEG under the hood, automatically detects model-specific features
- [Jinja engine](common/jinja/README.md)

Testing:
- [Slice model](skills/slice-model/SKILL.md) - build a small slice (few layers/experts) of a big HF model without downloading the full weights, to test conversion and inference
