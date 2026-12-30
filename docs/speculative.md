# Speculative Decoding

llama.cpp supports speculative decoding, a technique that can significantly accelerate token generation by predicting multiple tokens ahead of the main model.

[Speculative decoding](https://en.wikipedia.org/wiki/Transformer_(deep_learning)#Speculative_decoding) leverages the fact that computing n tokens in a batch (as in prompt processing) is more efficient than computing n sequentially (as in response generation). By generating draft tokens quickly and then verifying them with the target model in a single batch, this approach can achieve substantial speedups when the draft predictions are frequently correct.

## Implementations

The `llama-server` application supports several implementations of speculative decoding. An implementation with draft model can be mixed with an implementation without draft model.

### Draft Model (`draft`)

A much smaller model (called the _draft model_) generates drafts.
A draft model is the most used approach in speculative decoding.

### EAGLE-3 (`draft-eagle3`)

EAGLE-3 uses a small draft model that reads the target model's hidden states to predict the next tokens, so it
reaches higher acceptance than a standalone draft model of the same size. The draft is a one-layer transformer
trained for a specific target model; it shares the target model's tokenizer and, optionally, uses a reduced draft
vocabulary with its own `lm_head`, which is mapped back using a `d2t` table.

Convert the EAGLE-3 checkpoint with `--target-model-dir` so it inherits the target's tokenizer and the layer
indices to read. Both the SpecForge `LlamaForCausalLMEagle3` and the vLLM/AngelSlim `Eagle3LlamaForCausalLM`
checkpoint formats are supported (for example [`AngelSlim/Qwen3-4B_eagle3`](https://huggingface.co/AngelSlim/Qwen3-4B_eagle3)
for `Qwen/Qwen3-4B`):

```bash
python convert_hf_to_gguf.py AngelSlim/Qwen3-4B_eagle3 \
    --target-model-dir Qwen/Qwen3-4B --outtype bf16 --outfile Qwen3-4B-eagle3.gguf

llama-server -m Qwen3-4B.gguf -md Qwen3-4B-eagle3.gguf --spec-type draft-eagle3
```

Supported EAGLE-3 draft models include:

- [yuhuili/EAGLE3-LLaMA3.1-Instruct-8B](https://huggingface.co/yuhuili/EAGLE3-LLaMA3.1-Instruct-8B)
- [yuhuili/EAGLE3-LLaMA3.3-Instruct-70B](https://huggingface.co/yuhuili/EAGLE3-LLaMA3.3-Instruct-70B)
- [RedHatAI/gemma-4-31B-it-speculator.eagle3](https://huggingface.co/RedHatAI/gemma-4-31B-it-speculator.eagle3)
- [RedHatAI/gemma-4-26B-A4B-it-speculator.eagle3](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-speculator.eagle3)
- [Tengyunw/qwen3_8b_eagle3](https://huggingface.co/Tengyunw/qwen3_8b_eagle3)
- [Tengyunw/qwen3_30b_moe_eagle3](https://huggingface.co/Tengyunw/qwen3_30b_moe_eagle3)
- [AngelSlim/Qwen3-1.7B_eagle3](https://huggingface.co/AngelSlim/Qwen3-1.7B_eagle3)
- [AngelSlim/Qwen3-4B_eagle3](https://huggingface.co/AngelSlim/Qwen3-4B_eagle3)
- [AngelSlim/Qwen3-8B_eagle3](https://huggingface.co/AngelSlim/Qwen3-8B_eagle3)
- [AngelSlim/Qwen3-14B_eagle3](https://huggingface.co/AngelSlim/Qwen3-14B_eagle3)
- [AngelSlim/Qwen3-32B_eagle3](https://huggingface.co/AngelSlim/Qwen3-32B_eagle3)
- [AngelSlim/Qwen3-a3B_eagle3](https://huggingface.co/AngelSlim/Qwen3-a3B_eagle3)
- [RedHatAI/gpt-oss-20b-speculator.eagle3](https://huggingface.co/RedHatAI/gpt-oss-20b-speculator.eagle3)
- [lmsys/EAGLE3-gpt-oss-120b-bf16](https://huggingface.co/lmsys/EAGLE3-gpt-oss-120b-bf16)
- [nvidia/gpt-oss-120b-Eagle3-long-context](https://huggingface.co/nvidia/gpt-oss-120b-Eagle3-long-context)

For the full and up-to-date list of supported models, see #18039.

### DFlash (`draft-dflash`)

DFlash produces an entire block of draft tokens in a single forward pass (block diffusion) and
injects the target model's hidden states into the draft model's attention, instead of drafting one
token at a time. This keeps the draft model small while making drafting GPU-friendly. Unlike EAGLE-3
(a single-layer autoregressive draft), the DFlash draft uses several transformer layers but emits a
whole block per draft step.

The draft is a small block-diffusion model trained for a specific target (for example
`z-lab/Qwen3-4B-DFlash` for `Qwen/Qwen3-4B`). Convert it with `--target-model-dir` so it inherits the
target's tokenizer and token embeddings:

```bash
python convert_hf_to_gguf.py z-lab/Qwen3-4B-DFlash \
    --target-model-dir Qwen/Qwen3-4B --outtype bf16 --outfile Qwen3-4B-DFlash.gguf

llama-server -m Qwen3-4B.gguf -md Qwen3-4B-DFlash.gguf \
    --spec-type draft-dflash --spec-draft-n-max 15 -fa on --jinja
```

`--spec-draft-n-max` is clamped to the draft model's trained block size.

DFlash2, DSpark and LiliCorr drafts are DFlash backbones with a head on the block, and the head is read from the draft model.
`draft-dflash` runs each of them with the driver of its head.
The other spec types must match the head of the draft model: `draft-dspark` needs the Markov head, `draft-dflash2` the candidate selector and `draft-lilicorr` the candidate scorer. On a mismatch, speculative decoding is not initialized.
Without `--spec-type`, the type is detected from the draft model.

See:

- #22105


### Chained MTP (`--spec-chain N`)

Chained MTP drafts N tokens in one GPU decode. It currently supports dense Qwen3.5-family models and requires flash attention. For recurrent models, batch and ubatch sizes below N + 2 are raised to N + 2.

#### Merged catch-up and first chain row

`LLAMA_MTP_CHAIN_MERGE=1` runs the leading catch-up rows and the first chain row of a Qwen3.5 chain decode as one causal block. It is off by default; only the value `1` enables it, and only while the chain is armed. Later chain steps and the target verifier are unchanged. The block's row width changes, so the draft head's numbers can move by rounding: this is the same math, not a byte-identity claim for the draft. The log prints `MTP chain merge ENGAGED` once when the first merged graph is built. The value is part of the prompt-cache key.

#### Coalesced MTP prompt reads

`GGML_MTP_PREFILL_OVERLAP=1` coalesces the target hidden-state reads used by MTP catch-up into one synchronized read per logical batch, with one host copy per sequence. It is off by default; only the value `1` enables it. This removes a backend synchronization per prompt token and lets the host submit the next target batch sooner. Generation catch-up uses the same coalesced reads.

The option preserves hidden-state bytes, draft batch shapes, KV writes, and prompt-cache state. It does not add a CUDA stream or change GPU arithmetic. Target and draft compute buffers can still be shared, and hidden-state transfers between host and device still occur. There are no card-specific tuning parameters for this option.

#### GPU greedy verification

On CUDA, greedy MTP verification keeps token selection on the backend. It is opt-in
(`LLAMA_MTP_GPU_VERIFY=greedy` or `=1`) and then engages per request when the request's sampler chain is
greedy-equivalent:

```bash
# off unless asked for: LLAMA_MTP_GPU_VERIFY=greedy (greedy path) or =1 (greedy and sampled)
LLAMA_MTP_GPU_VERIFY=greedy \
llama-server -m model.gguf --spec-type draft-mtp --spec-draft-n-max 3
# a request that engages it:
curl ... -d '{"messages": [...], "temperature": 0, "top_k": 0, "top_p": 1, "min_p": 0}'
```

This still computes the target model's full output head. The optimization performs argmax on the
GPU over all verification rows and transfers only the selected token IDs instead of copying full
vocabulary logit rows to the CPU. The server logs `GPU greedy verification enabled` when a request
engages it and `GPU verification ineligible for sampler settings; using CPU verification` otherwise.

Eligibility (checked per request from its sampling parameters): `temperature <= 0`, no dynamic
temperature, no mirostat, `n_probs == 0`, no grammar, penalties/DRY inactive (`repeat_penalty 1.0`, `frequency_penalty 0`, `presence_penalty 0`, `dry_multiplier 0`),
`typical_p >= 1`, `top_n_sigma < 0`, `xtc_probability 0`, and only the samplers
penalties/dry/top_k/top_p/min_p/typical/top_n_sigma/xtc/temperature in the chain. When present,
truncation samplers must be disabled (`top_k <= 0`, `top_p >= 1`, `min_p <= 0`). Active truncation can
change the choice among tied maxima; the CPU top-k regression fixture selects token 18 where raw
argmax selects token 0. A common maximum score does not make these paths token-equivalent.
When `LLAMA_MTP_GPU_VERIFY` is unset or `0`, and for any ineligible request, verification runs on the CPU
exactly as before.

Logit biases and suppressed tokens do not disqualify a request. When the request carries a `logit_bias`
(this is also how the server expresses `ignore_eos`: an `-INFINITY` bias per EOG token) or the model
declares `tokenizer.ggml.suppress_tokens`, the greedy backend chain becomes `[logit-bias, greedy]`: the
same merged bias set the CPU chain uses is written into a one-row `[1, n_vocab]` tensor with `ggml_set_rows`
and broadcast-added to the `[n_vocab, n_rows]` logit block in front of the argmax. Only the bias values and
their token ids are uploaded (two tensors of `n_biases` elements per graph); nothing else moves across the
bus beyond the existing token-id readback. Repeated entries for one token are summed when the chain is
built, because the CPU sampler adds each of them while `ggml_set_rows` would keep only the last. Both sides
break argmax ties on the lowest token id (`ggml_argmax` keeps the lowest column, and the CPU greedy sampler
keeps the first maximum of a candidate list built in token-id order), so the selected token is identical.

A biased chain runs a real backend graph, unlike a bare `[greedy]` chain (for which the graph emits a single
argmax over the output rows regardless). If any of its samplers could not be offloaded, the request falls
back to CPU verification and the server logs `GPU greedy verification unavailable; using CPU verification`.

The bias is not applied inside a draft graph that uses a vocabulary shortlist (`--spec-draft-vocab-map`,
`--spec-draft-vocab-hot`): there the logit columns are compact shortlist positions rather than token ids,
so a token-indexed bias would land on the wrong column. It is not needed there either, because every draft
token is re-checked against the biased full-vocabulary argmax of the verification rows.

#### GPU sampled verification

For sampled requests (`temperature > 0`) the same idea applies to the whole sampler chain: when every
sampler of the request's chain has a backend implementation that works on a block of rows, all
verification rows of a draft are sampled in one graph on the GPU (top-k / top-p / min-p / temperature
/ dist, plus logit bias, and the empty placeholders of disabled samplers) and only the sampled token
ids are downloaded. This removes the per-round download of `(n_draft + 1)` full logit rows
(4 x 0.99 MB at MTP-3 with the 248K vocabulary) and the CPU sampling over them.

The sampled path keeps a `[n_vocab, n_rows]` working set per sequence for the graph, which is more memory
than is safe to take by default at long context (it can exhaust the device at 220K tokens), so it is behind
its own opt-in value:

```bash
# unset (or =0)         all verification on the CPU, greedy and sampled - the default
LLAMA_MTP_GPU_VERIFY=greedy  # only the greedy path above; sampled requests verify on the CPU
LLAMA_MTP_GPU_VERIFY=1       # greedy and sampled GPU verification when eligible
# any other value is treated as unset
```

Eligibility (per request): `temperature > 0`, no dynamic temperature, no mirostat, `n_probs == 0`,
`min_keep <= 1`, no grammar, penalties/DRY inactive, `typical_p >= 1`, `top_n_sigma < 0`,
`xtc_probability 0`. Anything else (grammar, active repetition/frequency/presence penalties, DRY, XTC,
typical, top-n-sigma, mirostat, `n_probs`) falls back to CPU verification for that request; the server
logs `GPU sampled verification enabled` or `GPU verification ineligible for sampler settings; using
CPU verification`.

Sampled outputs are drawn from the same truncated distribution as the CPU chain (the backend graph
applies the identical truncations and temperature; `tests/test-backend-sampler --test sampled_multi_output`
checks the sampled ids against the CPU candidate sets and the empirical distribution against the exact
truncated distribution). Same-seed outputs nevertheless differ from CPU verification: the CPU path
draws one uniform per sampled row from the request RNG as rows are consumed (and stops at the first
rejected draft token), while the backend draws `n_rows` uniforms per verification pass up front, so
the RNG stream is consumed in a different order. Compare acceptance statistics and throughput, not
content hashes, between the two paths.

### Adaptive MTP (`draft-mtp-adaptive`)

Multi Token Prediction (MTP) with an adaptive draft depth. Same machinery as `draft-mtp`
(MTP heads from the main model, see the Qwen3 MTP head docs), but the number of draft tokens is
tuned per sequence at runtime by a hysteresis controller instead of being fixed at
`--spec-draft-n-max`.

The depth starts at the floor `max(1, --spec-draft-n-min-adaptive)` (default 3) and stays in
`[floor, n_max]`. It climbs one step after a run of consecutive verifies that accepted every
drafted token (the run length required is low at the floor and at depth, high in the middle), and
drops one step when accumulated misses reach a depth-scaled budget. Content that verifies well
quickly reaches high depth; content that keeps missing sheds depth until it stops wasting
drafting compute. Use `--spec-draft-n-min-adaptive` to keep the depth above 1 on difficult
content:

```bash
llama-server -m Qwen3-4B.gguf --spec-type draft-mtp-adaptive \
    --spec-draft-n-max 8 --spec-draft-n-min-adaptive 2
```

`--spec-draft-n-min-adaptive` must be in `[1, --spec-draft-n-max]`.

### DFlash2 (`draft-dflash2`)

[DFlash2](https://inco.ai/blog/dflash2/) adds a local convolution to the DFlash layers and a _candidate selector_ on the block.

DFlash2 drafts convert like DFlash drafts, with `--target-model-dir`:

```bash
python convert_hf_to_gguf.py <dflash2-draft-dir> \
    --target-model-dir <target-model-dir> --outtype bf16 --outfile DFlash2.gguf

llama-server -m target.gguf -md DFlash2.gguf \
    --spec-type draft-dflash2 --spec-draft-n-max 7 -fa on --jinja
```

`--spec-draft-p-min P` truncates the draft at the first step whose selector probability falls below `P`.

With `--spec-draft-sampling probabilistic`, the draft samples the path at the request's temperature
and the target verifies it by rejection sampling.

See:

- #27816, #30663

### DSpark (`draft-dspark`)

[DSpark](https://arxiv.org/pdf/2607.05147) extends DFlash with a semi-autoregressive _Markov head_: the draft still emits a whole
block per forward pass, but each block position's logits are biased by a low-rank term keyed on
the previous token, chained in-graph across the block. This keeps drafting at one decode per
block while recovering some of the left-to-right signal that pure block diffusion loses.

The draft is a small DeepSpec checkpoint trained for a specific target (for example
[`deepseek-ai/dspark_qwen3_4b_block7`](https://huggingface.co/deepseek-ai/dspark_qwen3_4b_block7)
for `Qwen/Qwen3-4B`). Convert it with `--target-model-dir` so it inherits the target's tokenizer
and token embeddings:

```bash
python convert_hf_to_gguf.py deepseek-ai/dspark_qwen3_4b_block7 \
    --target-model-dir Qwen/Qwen3-4B --outtype bf16 --outfile Qwen3-4B-DSpark.gguf

llama-server -m Qwen3-4B.gguf -md Qwen3-4B-DSpark.gguf \
    --spec-type draft-dspark --spec-draft-n-max 7 -fa on --jinja
```

`--spec-draft-n-max` is clamped to the draft model's trained block size.

`--spec-draft-p-min P` truncates each drafted block at the first position whose predicted
acceptance (from the draft's confidence head) falls below `P` (default 0 = disabled).
Values above 0 require a draft with a confidence head.

Inkling 2 ships its DSpark drafter as `mtp.safetensors` in the model directory. Export it from a local
checkpoint with `--dspark`; the converter also reads the target's lm head and embedding norm from there:

```bash
python convert_hf_to_gguf.py /path/to/Inkling-2-Mini --dspark --outtype bf16 --outfile Inkling-2-Mini-DSpark.gguf

llama-server -m Inkling-2-Mini.gguf -md Inkling-2-Mini-DSpark.gguf \
    --spec-type draft-dspark --spec-draft-n-max 3 -fa on --jinja
```

The Inkling 2 drafter supports `--spec-draft-sampling probabilistic`:
at a positive request temperature, each drawn token conditions the next one, and the target verifies the draft by
rejection sampling.

Currently only drafts with a Qwen3 backbone are supported; support for other backbones
(e.g. Gemma4) is planned.

DSpark drafts exported in the [speculators](https://github.com/vllm-project/speculators) format
(for example [`RedHatAI/gemma-4-31B-it-speculator.dspark`](https://huggingface.co/RedHatAI/gemma-4-31B-it-speculator.dspark))
convert the same way.

See:

- #25173

### LiliCorr (`draft-lilicorr`)

[LiliCorr](https://arxiv.org/pdf/2608.20530) puts a _candidate scorer_ on the DFlash block: a small transformer over the top-k candidates
of each block position, conditioned on the target's hidden state at the last position, scores the paths through the block like the DFlash2 selector.

LiliCorr drafts (`LiLiCorrDraftModel`) convert with `--target-model-dir`:

```bash
python convert_hf_to_gguf.py <lilicorr-draft-dir> \
    --target-model-dir <target-model-dir> --outtype bf16 --outfile LiliCorr.gguf

llama-server -m target.gguf -md LiliCorr.gguf --spec-type draft-lilicorr -fa on --jinja
```

`--spec-draft-p-min P` truncates the draft at the first step whose scorer probability falls below `P`.

See:

- #30506

### Self-drafting (`draft-self`)

The target drafts for itself: a small suffix LoRA on its attention weights turns rows of mask tokens into a block draft. There is no draft model and no second KV cache, only the adapter (224 MiB in F16 for Muse Glimmer 1.5 30B). It is off unless `--spec-type draft-self` (or the short form `selfdraft`) is given.

```bash
llama-server -m Muse-Glimmer-1.5-30B.gguf --spec-type draft-self \
    --spec-selfdraft-adapter Muse-Glimmer-1.5-30B-SelfDraft-F16.gguf -np 1 --jinja
```

In the default `one-pass` mode each verify decode also carries the draft rows of the next round: 6 verify rows without the LoRA and 10 draft rows with it, 16 rows in total. `--spec-selfdraft-mode two-pass` drafts in a decode of its own. The drafts are verified by sampling from the target's own logits, so the output has the same distribution as without them. `--spec-draft-n-max` defaults to 5; a longer draft (at most 20) needs more than 16 rows per round, where the verify kernels are slower.

Limits of this version:

- one slot (`-np 1`), no `--lora` beside it, not combined with another `draft-*` type
- pure attention models only, recurrent and hybrid models are refused
- the whole target must be on the GPU. With layers or many weights on the CPU the drafter turns itself off and the server decodes normally, `LLAMA_SELFDRAFT_ALLOW_SPILLED=1` overrides this

| Variable | Default | Effect |
|----------|---------|--------|
| `GGML_CUDA_SELFDRAFT_FAST` | `1` | `0` builds the draft rows from plain ggml nodes and picks the draft ids on the CPU |
| `LLAMA_SELFDRAFT_STACK_QKV_A` | `1` | `0` keeps the A matrices of Q, K and V apart instead of one product for the three |
| `LLAMA_SELFDRAFT_ALLOW_SPILLED` | `0` | `1` allows a target that is partly on the CPU |

A PEFT adapter converts with `scripts/convert_selfdraft_to_gguf.py`. `--rope-unpermute` is needed when the converter of the target permutes `q_proj` and `k_proj`:

```bash
python scripts/convert_selfdraft_to_gguf.py <adapter-dir> -o SelfDraft-F16.gguf \
    --arch muse-glimmer --mask-token-id 201818 --rope-unpermute --head-dim 128
```

### n-gram Cache (`ngram-cache`)

An n-gram is a sequence of n tokens. The n-gram cache implementation maintains statistics about short n-gram sequences.
A draft is computed using probabilities derived from these statistics. External statistics can also be loaded from files for improved accuracy.

See:

- #5479, #6828, #6848

### n-gram Map (`ngram-simple`, `ngram-map-*`)

These implementations search the token history for patterns and use matching sequences as draft candidates.
They require no additional model but rely on patterns that have already appeared in the generated text.
An example to use this approach can be the rewriting of source code by a LLM.

#### n-gram Map (`ngram-simple`)

This implementation looks for the last n-gram in history that matches the current n-gram and creates a draft using the m tokens following the matched n-gram. It is the simplest self-speculative approach with minimal overhead.

```
llama-server [...] --spec-type ngram-simple --spec-draft-n-max 64
```

#### n-gram Map Key (`ngram-map-k`)

This implementation looks for the current n-gram of size n (called the _key_) in the token history. If the key n-gram is followed by the same m tokens (called the _mgram_) multiple times, it creates a draft using these m tokens. This approach requires a minimum number of occurrences (argument `--spec-ngram-map-k-min-hits`, default is 1) before generating drafts.

The number of accepted tokens is stored for each used n-gram.

**Example:**
```
llama-server [...] --spec-type ngram-map-k --spec-draft-n-max 64
```

#### n-gram Map Key-4-Values (`ngram-map-k4v`)

This experimental implementation looks for the current n-gram of size n (called the _key_) in the token history. For each key, up to four _values_ (n-grams of size m, called _mgrams_) are tracked. An internal statistic counts the occurrences of each mgram after the key n-gram. If one mgram is significantly more frequent than the others, it is used as the draft.

The number of accepted tokens is stored for each used n-gram.

**Example:** Server options to be used if there are a lot of longer repetitions.
```
llama-server [...] --spec-type ngram-map-k4v --spec-ngram-map-k4v-size-n 8 --spec-ngram-map-k4v-size-m 8 --spec-ngram-map-k4v-min-hits 2 --spec-draft-n-max 64
```

### n-gram Mod (`ngram-mod`)

Add basic ngram hasher for speculative decoding:

- For each ngram, compute a hash using LCG
- For each computed hash, store the next token
- During speculation, iteratively compute the rolling hash of the last n tokens and pick the next token from the storage

Some characteristics:

- Lightweight (~16 MB)
- Constant memory and complexity
- Can generate variable draft lengths (i.e. m is not fixed)

Currently, a single hash pool is shared across all server slots, so different requests can benefit from each other.

**Sample usage:**

```
# notes:
# - small `n` are not recommended
# - MoEs require long drafts
# - dense models: can reduce `--spec-ngram-mod-n-min` and `--spec-ngram-mod-n-max`

llama-server ... --spec-type ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64
```

Applications:

- Iterating over a block of text/code (e.g. in [llama.vim](https://github.com/ggml-org/llama.vim))
- Reasoning models (when they have to repeat their thinking in the final answer)
- Summarization

Example Video:

- See #19164

### Differences between ngram-simple, ngram-map and ngram-mod

- ngram-simple looks for a previous matching n-gram and inserts the following m-gram.
- ngram-map-k looks for a previous matching n-gram and inserts the following m-gram but uses an internal hash-map of n-grams in the current context window.
- ngram-mod uses a hash pool which is shared across all server slots. The hash pool is a map from n-gram hash to the next token (not the next m-gram as in ngram-map).

## Command-Line Options

If a draft model is combined with a draftless decoding the draftless decoding has higher precedence.

### Backend Sampling

Use `--backend-sampling` to run supported target-model samplers on the model backend. Draft-model sampling uses the backend by default and can be controlled with `--spec-draft-backend-sampling` and `--no-spec-draft-backend-sampling`.

Unsupported samplers and device layouts fall back to CPU sampling. Tensor split mode does not support backend sampling. A fixed seed produces repeatable random draws, but stochastic CPU and backend sampling can still select different tokens because floating-point operations can differ between implementations and devices. Use greedy sampling when exact output matching is required.

### Synthetic Acceptance

`llama-server` and `llama-cli` can replace normal speculative verification with synthetic decisions for benchmarking. The generated output is not valid model output because accepted draft tokens do not have to match the target model.

Use exactly one of these options:

- `--spec-synth-rates P0,P1,...` sets unconditional per-position acceptance probabilities. Entry `i` is the probability that the first `i+1` draft tokens are all accepted. The number of entries must match the effective maximum draft length. Values must be finite, within `[0, 1]`, and monotonically non-increasing.
- `--spec-synth-len L` sets the target mean acceptance length, including the target token. For `K` maximum draft tokens, `L` must be within `[1, K+1]`. The server finds a constant conditional probability `p` such that `p + p^2 + ... + p^K = L - 1`, then uses unconditional rates `[p, p^2, ..., p^K]`.

### General Speculative Parameters

```
--spec-type [none|draft-simple|draft-eagle3|draft-dflash|draft-dspark|draft-mtp|draft-mtp-adaptive|ngram-cache|ngram-simple|ngram-map-k|ngram-map-k4v|ngram-mod|draft-self]
                                        comma-separated list of types of speculative decoding to use
                                        (default: auto, i.e. the model's built-in drafter with its measured
                                        settings for qwen35 with an MTP head: draft-mtp-adaptive, none for other
                                        models; any explicit value, including none, turns auto off, explicit
                                        --spec-draft-* values are kept)
                                        (env: LLAMA_ARG_SPEC_TYPE)
--spec-default                          use default speculative decoding config
                                        (enables ngram-mod)
```

### Draft Model Parameters

```
--spec-draft-model, -md, --model-draft  FNAME
                                        draft model for speculative decoding (default: unused)
                                        (env: LLAMA_ARG_SPEC_DRAFT_MODEL)
--spec-draft-hf, -hfd, -hfrd, --hf-repo-draft  <user>/<model>[:quant]
                                        HuggingFace repository for the draft model
                                        (env: LLAMA_ARG_SPEC_DRAFT_HF_REPO)
--spec-draft-n-max                      N
                                        number of tokens to draft for speculative decoding (default: 3)
                                        (env: LLAMA_ARG_SPEC_DRAFT_N_MAX)
--spec-chain                            0|1|N
                                        chained MTP drafting: all draft tokens in one GPU decode (default: off).
                                        Use N to enable and set the draft depth.
                                        (env: LLAMA_ARG_SPEC_CHAIN)
--spec-draft-n-min                      N
                                        minimum number of draft tokens to use for speculative decoding (default: 0)
                                        (env: LLAMA_ARG_SPEC_DRAFT_N_MIN)
--spec-draft-n-min-adaptive             N
                                        minimum adaptive MTP draft depth; the depth starts here and never drops below it (default: 3)
                                        (env: LLAMA_ARG_SPEC_DRAFT_N_MIN_ADAPTIVE)
--spec-draft-n-ubatch                   N
                                        physical maximum batch size of the draft context, use a smaller value to spare VRAM (default: 0 - same as --n-ubatch)
                                        (env: LLAMA_ARG_SPEC_DRAFT_N_UBATCH)
--spec-draft-p-split, --draft-p-split   P
                                        speculative decoding split probability (default: 0.10)
                                        (env: LLAMA_ARG_SPEC_DRAFT_P_SPLIT)
--spec-draft-p-min, --draft-p-min       P
                                        minimum speculative decoding probability (greedy) (default: 0.00)
                                        (env: LLAMA_ARG_SPEC_DRAFT_P_MIN)
--spec-draft-ngl, -ngld, --gpu-layers-draft, --n-gpu-layers-draft  N
                                        max. number of draft model layers to store in VRAM, either an exact number, 'auto', or 'all' (default: auto)
                                        (env: LLAMA_ARG_N_GPU_LAYERS_DRAFT)
--spec-draft-device, -devd, --device-draft  <dev1,dev2,..>
                                        comma-separated list of devices to use for offloading the draft model
                                        (use --list-devices to see available devices)
```

### Draft Model CPU Scheduling Parameters

```
--spec-draft-threads, -td, --threads-draft  N
                                        number of CPU threads to use during generation
--spec-draft-threads-batch, -tbd, --threads-batch-draft  N
                                        number of threads to use during batch and prompt processing (default: same as --threads-draft)
--spec-draft-cpu-mask, -Cd, --cpu-mask-draft  M
                                        Draft model CPU affinity mask. Complements cpu-range-draft
--spec-draft-cpu-range, -Crd, --cpu-range-draft  lo-hi
                                        Ranges of CPUs for affinity. Complements --cpu-mask-draft
--spec-draft-cpu-strict, --cpu-strict-draft  <0|1>
                                        Use strict CPU placement for draft model (default: same as --cpu-strict)
--spec-draft-prio, --prio-draft  N
                                        set draft process/thread priority : 0-normal, 1-medium, 2-high, 3-realtime
--spec-draft-poll, --poll-draft  <0|1>
                                        Use polling to wait for draft model work (default: same as --poll)
--spec-draft-cpu-mask-batch, -Cbd, --cpu-mask-batch-draft  M
                                        Draft model CPU affinity mask for batch. Complements cpu-range-batch-draft
--spec-draft-cpu-range-batch, -Crbd, --cpu-range-batch-draft  lo-hi
                                        Ranges of CPUs for affinity for batch. Complements --cpu-mask-batch-draft
--spec-draft-cpu-strict-batch, --cpu-strict-batch-draft  <0|1>
                                        Use strict CPU placement for draft model batch (default: --cpu-strict-draft)
--spec-draft-prio-batch, --prio-batch-draft  N
                                        set draft process/thread priority for batch : 0-normal, 1-medium, 2-high, 3-realtime
--spec-draft-poll-batch, --poll-batch-draft  <0|1>
                                        Use polling to wait for draft model work for batch (default: --poll-draft)
```

### Draft Model KV Cache and Tensor Override Parameters

```
--spec-draft-type-k, -ctkd, --cache-type-k-draft  TYPE
                                        KV cache data type for K for the draft model
                                        allowed values: f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1, turbo2 (tq2), turbo3 (tq3_0), turbo4 (tq4_0), turbo5 (tq5_0), turbo6 (tq6_0)
                                        (default: the main model's K cache type from -ctk; pass f16 to force f16)
                                        (env: LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K)
--spec-draft-type-v, -ctvd, --cache-type-v-draft  TYPE
                                        KV cache data type for V for the draft model
                                        allowed values: f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1, turbo2 (tq2), turbo3 (tq3_0), turbo4 (tq4_0), turbo5 (tq5_0), turbo6 (tq6_0)
                                        (default: the main model's V cache type from -ctv; pass f16 to force f16)
                                        (env: LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V)
--spec-draft-override-tensor, -otd, --override-tensor-draft  <tensor name pattern>=<buffer type>,...
                                        override tensor buffer type for draft model
--spec-draft-cpu-moe, -cmoed, --cpu-moe-draft
                                        keep all Mixture of Experts (MoE) weights in the CPU for the draft model
                                        (env: LLAMA_ARG_SPEC_DRAFT_CPU_MOE)
--spec-draft-n-cpu-moe, --spec-draft-ncmoe, -ncmoed, --n-cpu-moe-draft  N
                                        keep the MoE weights of the first N layers in the CPU for the draft model
                                        (env: LLAMA_ARG_SPEC_DRAFT_N_CPU_MOE)
```

The TurboQuant cache types are named `turbo2` to `turbo6` by bit width; the `tq2` to `tq6` spellings (and
`tq3_0` to `tq6_0`) are accepted too ([KV-cache-quantization.md](KV-cache-quantization.md)).

### n-gram Mod Parameters

```
--spec-ngram-mod-n-match                N
                                        ngram-mod lookup length (default: 24)
--spec-ngram-mod-n-min                  N
                                        minimum number of ngram tokens to use for ngram-based speculative decoding (default: 48)
--spec-ngram-mod-n-max                  N
                                        maximum number of ngram tokens to use for ngram-based speculative decoding (default: 64)
```

### n-gram Simple Parameters

```
--spec-ngram-simple-size-n              N
                                        ngram size N for ngram-simple speculative decoding, length of lookup n-gram (default: 12)
--spec-ngram-simple-size-m              N
                                        ngram size M for ngram-simple speculative decoding, length of draft m-gram (default: 48)
--spec-ngram-simple-min-hits            N
                                        minimum hits for ngram-simple speculative decoding (default: 1)
```

### n-gram Map Key Parameters

```
--spec-ngram-map-k-size-n               N
                                        ngram size N for ngram-map-k speculative decoding, length of lookup n-gram (default: 12)
--spec-ngram-map-k-size-m               N
                                        ngram size M for ngram-map-k speculative decoding, length of draft m-gram (default: 48)
--spec-ngram-map-k-min-hits             N
                                        minimum hits for ngram-map-k speculative decoding (default: 1)
```

### n-gram Map Key-4-Values Parameters

```
--spec-ngram-map-k4v-size-n             N
                                        ngram size N for ngram-map-k4v speculative decoding, length of lookup n-gram (default: 12)
--spec-ngram-map-k4v-size-m             N
                                        ngram size M for ngram-map-k4v speculative decoding, length of draft m-gram (default: 48)
--spec-ngram-map-k4v-min-hits           N
                                        minimum hits for ngram-map-k4v speculative decoding (default: 1)
```

### `--spec-type TYPE`

Specifies a comma-separated list of speculative decoding types to use.

| Type | Description |
|------|-------------|
| `none` | No speculative decoding (default for models without a family default, see below) |
| `draft-simple` | Use a simple draft model for speculation |
| `draft-eagle3` | Use an EAGLE-3 draft model that reads the target's hidden states |
| `draft-dflash` | Use a DFlash block-diffusion draft model that emits a block per step (also DFlash2, DSpark and LiliCorr drafts, resolved from the model) |
| `draft-dflash2` | Use a DFlash2 draft model (DFlash + local convolution + candidate selector) |
| `draft-dspark` | Use a DSpark draft model (DFlash backbone + semi-autoregressive Markov head) |
| `draft-lilicorr` | Use a LiliCorr draft model (DFlash + candidate scorer conditioned on the target's hidden state) |
| `draft-mtp` | Use Multi Token Prediction (MTP) heads from the main model |
| `draft-mtp-adaptive` | MTP with an adaptive draft depth tuned per sequence at runtime |
| `draft-self` | The target drafts for itself with a suffix LoRA (`--spec-selfdraft-adapter`), short form `selfdraft` |
| `ngram-cache` | Use n-gram cache lookup |
| `ngram-simple` | Use simple n-gram pattern matching |
| `ngram-map-k` | Use n-gram pattern matching with n-gram-keys |
| `ngram-map-k4v` | Use n-gram pattern matching with n-gram-keys and up to four m-gram values (experimental) |
| `ngram-mod` | Use basic ngram hasher for speculative decoding with shared pool |

Without `--spec-type`, `llama-server` and `llama-cli` turn on a model family's built-in drafter with its measured
settings; today `qwen35` (Qwen3.8) models with an MTP head get `draft-mtp-adaptive`, n-max 4, n-min-adaptive 3,
p-min 0 and vocab map `auto`. Any explicit `--spec-type` (including `none`), `--spec-default`, a draft model
(`-md`), `--eagle3` or `--dflash` turns this off, and so does an explicit `--spec-draft-n-max 0`. Explicit
`--spec-draft-n-max`, `--spec-draft-n-min-adaptive`, `--spec-draft-p-min` and `--spec-draft-vocab-map` values are
kept on top of the default. The default does not set the draft KV cache types: like any drafter's, they follow
`-ctk`/`-ctv` unless `--spec-draft-type-k`/`-v` is given (over a SJ-KVaRN trunk: `tq5_0`/`turbo4`). Other tools (`llama-bench`, `llama-perplexity`, ...) are
unaffected. See [MTP drafter default](../tools/server/README.md#mtp-drafter-default).

**Example:** Server-instance used to refactor source code.
```bash
./llama-server [...] --spec-type ngram-simple
```

**Example:** Multiple speculative implementations.
```bash
./llama-server [...] --spec-type ngram-mod,ngram-map-k4v
```

**Laguna DFlash drafters** (for example `poolside/Laguna-XS-2.1-DFlash` for
`poolside/Laguna-XS-2.1`) go through the same `draft-dflash` flow. Their GGUF is
marked with `dflash.decoder_arch = laguna`, which switches the draft layers to the
Laguna decoder contract (softplus attention gate, per-aux feature norms, context
K/V through the input layernorm, causal noise block) instead of the generic DFlash
contract:
```bash
./llama-server -m Laguna-XS-2.1.gguf -md Laguna-XS-2.1-DFlash.gguf \
    --spec-type draft-dflash --spec-draft-n-max 15 -fa on --jinja
```

### `--spec-ngram-*-size-n N`

Sets the size N of the lookup n-gram for n-gram map based speculative decoding.
The n-gram size N determines how many tokens in a row to look back when searching for matching patterns.

Each n-gram implementation has its own parameter:

- `--spec-ngram-simple-size-n` for `ngram-simple`
- `--spec-ngram-map-k-size-n` for `ngram-map-k`
- `--spec-ngram-map-k4v-size-n` for `ngram-map-k4v`
- `--spec-ngram-mod-n-match` for `ngram-mod`

### `--spec-ngram-*-size-m M`

Sets the size M of the draft m-gram for n-gram map based speculative decoding.
The m-gram size determines how many tokens to draft when a match is found.
Larger values can provide more speedup but may reduce acceptance rate.

Each n-gram implementation has its own parameter:

- `--spec-ngram-simple-size-m` for `ngram-simple`
- `--spec-ngram-map-k-size-m` for `ngram-map-k`
- `--spec-ngram-map-k4v-size-m` for `ngram-map-k4v`

### `--spec-ngram-*-min-hits H`

This option defines how often a key has to appear in the token history to be used as a draft (default is 1).

Each n-gram implementation has its own parameter:

- `--spec-ngram-simple-min-hits` for `ngram-simple`
- `--spec-ngram-map-k-min-hits` for `ngram-map-k`
- `--spec-ngram-map-k4v-min-hits` for `ngram-map-k4v`

## Statistics
Each speculative decoding implementation prints statistics.

```
draft acceptance rate = 0.57576 (  171 accepted /   297 generated)
statistics ngram_simple: #calls = 15, #gen drafts = 5, #acc drafts = 5, #gen tokens = 187, #acc tokens = 73
statistics draft: #calls = 10, #gen drafts = 10, #acc drafts = 10, #gen tokens = 110, #acc tokens = 98
```

```
draft acceptance rate = 0.70312 (   90 accepted /   128 generated)
statistics ngram_mod: #calls = 810, #gen drafts = 15, #acc drafts = 15, #gen tokens = 960, #acc tokens = 730, dur(b,g,a) = 0.149, 0.347, 0.005 ms
```

```
statistics ngram_map_k: #calls(b,g,a) = 6 1690 26, #gen drafts = 26, #acc drafts = 26, #gen tokens = 1248, #acc tokens = 968, dur(b,g,a) = 2.234, 1.427, 0.016 ms
```


- `#calls(b,g,a)`: number of calls of begin (new prompt), generation and accumulation of this implementations
- `#gen drafts`: number of drafts generated by this implementation
- `#acc drafts`: number of drafts accepted (partially) by the main model
- `#gen tokens`: number of tokens generated by this implementation (including rejected tokens)
- `#acc tokens`: number of tokens accepted by the main model
- `dur(b,g,a): durations of begin (new prompt), generation and accumulation (process acceptance).

## Benchmarking

To measure the end-to-end effect of speculative decoding (throughput, latency, and draft acceptance) across diverse prompts, see the SPEED-Bench client in [tools/server/bench/speed-bench](../tools/server/bench/speed-bench/README.md).
It runs against a running `llama-server` and can compare a baseline run against a speculative-decoding run.

## Mode-biased MTP

mb-MTP (mode-biased MTP) on by default with MTP; --no-spec-mb-mtp for exact sampling. It uses a default maximum draft depth of 6 when enabled. Explicit `--spec-draft-n-max` values take precedence. Use `--spec-mb-mtp` to enable it explicitly or `LLAMA_ARG_SPEC_MB_MTP=0` to opt out through the environment. Mode-biased acceptance can change output; exact output, cache identity, and KL comparisons must pass `--no-spec-mb-mtp`.
