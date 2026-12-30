# Setup details: card presets, building from source, Docker

Moved here from the README as written. For the short version, see the [README quick start](../README.md#quick-start).

## Quick start

**Let your coding agent set it up:** paste this into Claude Code, Codex, Cursor or Copilot: *"Set up llamAmpere on this PC for me: https://github.com/JakeATX/llamAmpere - follow docs/AI_SETUP.md in that repository. Ask me before you install system packages or use sudo."* ([what it does](AI_SETUP.md))

### Quick start: Inkling 2 Mini

Download the release for your system from [Releases](https://github.com/JakeATX/llamAmpere/releases) (Linux tar or
Windows zip, RTX 30-series, NVIDIA driver R550 or newer) and the model files from Hugging Face.

**24 GB cards** ([jakeatx/Inkling-2-Mini-ATX-GGUF](https://huggingface.co/jakeatx/Inkling-2-Mini-ATX-GGUF)): put the
model and the drafter `Inkling-2-Mini-ATX-Drafter-Q8_0.gguf` in the same folder. `--preset 24ink` finds the drafter beside
the model (with `-hf` it fetches it from the same repo); without it decode is much slower, and startup prints a warning
with the fix. Add `--mmproj mmproj-Inkling-2-Mini-F16.gguf` for images.

```bash
# Linux
./llama-server --preset 24ink -m /path/to/Inkling-2-Mini-ATX-NVFP4Q8-5.4bpw.gguf -md /path/to/Inkling-2-Mini-ATX-Drafter-Q8_0.gguf
```

```bat
:: Windows
llama-server.exe --preset 24ink -m C:\models\Inkling-2-Mini-ATX-NVFP4Q8-5.4bpw.gguf -md C:\models\Inkling-2-Mini-ATX-Drafter-Q8_0.gguf
```

**8, 10 and 12 GB cards**
([jakeatx/Inkling-2-Mini-ATX-SmallCard-GGUF](https://huggingface.co/jakeatx/Inkling-2-Mini-ATX-SmallCard-GGUF) for 8 and
10 GB, [jakeatx/Inkling-2-Mini-ATX-v0.8-12GB-GGUF](https://huggingface.co/jakeatx/Inkling-2-Mini-ATX-v0.8-12GB-GGUF) for 12 GB): the
experts stay in system RAM with a VRAM cache, so plan for at least the model file size in free RAM and a PCIe 4.0 x16
slot. These presets run without the drafter (it measured slower on small cards).

```bash
llama-server --preset 12ink -m /path/to/Inkling-2-Mini-ATX-12GB-4.1bpw.gguf
llama-server --preset 10ink -m /path/to/Inkling-2-Mini-ATX-8GB-10GB-3.7bpw.gguf
llama-server --preset 8ink  -m /path/to/Inkling-2-Mini-ATX-8GB-10GB-3.7bpw.gguf
```

On Windows use `llama-server.exe` with the same flags. Speeds and quality are in the release notes of each release.

### Quick start: pick your card

Card presets assume a display is attached and aim for a 1,024 MiB margin, except 8dense, which is headless-only and aims for 500 MiB. The margin comes off the card's total memory; memory already in use, such as a desktop, counts toward it. The small-card Inkling presets (8ink, 10ink, 12ink) size their expert cache from the GPU memory that is free at start, so a desktop already using memory gets a smaller cache. 8ink and 10ink leave about 0.75 to 0.9 GB free with images in use, not the full 1,024 MiB: an RTX 3090 limited to 8,192 or 10,240 MiB used 7,447 or 9,321 MiB at peak. Close other GPU apps before starting, or run the card with no display attached. An explicit `--fit-target` keeps its free-memory meaning. `8dense headed` prints a note and uses the same headless settings. Append `headless` (`--preset 12dense headless`) or use `12dense-headless` for a 500 MiB margin on 10dense, 12dense, and 24dense. Headed defaults are 180,224 tokens for 10dense and 196,608 for 12dense, with CUDA graphs off for headed 12dense. Headless defaults remain 212,992 for 10dense, 262,144 for 12dense, and 204,800 for 8dense (with `mtp-dm.gguf` the 0.7.1 file peaks at 7,607 MiB on an RTX 3070, under the 7,692 MiB headless line). Headless 12dense at the full 262,144 tokens is tested on an RTX 3080 Ti 12 GB: a 262,142-token fill completed with 11,642 MiB peak (500 MiB margin line 11,788), 1,009 prompt tokens/s and 70.8 writing tokens/s at a 100K prompt. Fitting is on: the dynamic microbatch ladder remains enabled, and fitting may reduce a preset context to honor the margin. An explicit `-c`, `-fitt`, or `-fit` wins in either order. Startup reports the chosen context. Among small-card presets, `12dense`, `16dense`, `12qwen4`, and `16qwen4` support multi-user `-np 2..4` and `--slot-ctx` (v0.9.1+), while 8–10 GB presets and small Inkling presets stay `-np 1`.

Card presets target dense Swift 1.5 Qwen 27B (`8dense`..`24dense`), while `8qwen4`..`16qwen4` target Qwen4-35B-A3B (`--preset auto` picks the right tier from your GPU VRAM). All dense presets set sampler defaults to temperature 1.0, top-k 20, top-p 0.95, and min-p 0; explicit CLI flags and per-request sampler fields override them. All dense presets keep mb-MTP on with MTP; `--no-spec-mb-mtp` turns it off. Choose the matching model file and use one profile. The 24 GB file (4.2 bits per weight, 14.4 GB) is [qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4).

```bash
llama-server --preset 24dense -m /path/to/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf
llama-server --preset 24dense -m /path/to/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf -np 3 -c 352256 --slot-ctx 262144,0,0
llama-server --preset 16dense -m /path/to/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI3.gguf   # 16 GB card: the 12 GB file, KV cache on the card, 262,144 context
llama-server --preset 12dense -m /path/to/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI3.gguf
llama-server --preset 12dense headless -m /path/to/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI3.gguf   # no display on the card: full 262,144 context
llama-server --preset 10dense -m /path/to/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI2.gguf
llama-server --preset 8dense -m /path/to/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI2-8GB.gguf   # mtp-dm.gguf + LSA map in the same folder

# Qwen4-35B-A3B on 8 / 10 / 12 / 16 GB (--preset auto picks 8/10/12/16qwen4 from your free VRAM)
llama-server --preset 16qwen4 -m /path/to/Qwen4-35B-A3B-ATX-12GB-3.5bpw.gguf --ple /path/to/qwen4_ple_q8_0.gguf
llama-server --preset auto -m /path/to/Qwen4-35B-A3B-ATX-12GB-3.5bpw.gguf --ple /path/to/qwen4_ple_q8_0.gguf
```

Bare names work too: `llama-server 24dense -m MODEL`. `llama-cli -p TEXT` still takes a prompt; the server does not accept `-p`. Explicit flags override profile values in either order. Card profiles override config.ini defaults; environment values and CLI flags override the card profile. For adaptive MTP, lowering the maximum draft depth also lowers the profile's minimum depth unless you set both. Raising the minimum also raises the profile's maximum unless you set both. Changing a K/V cache type or SJ body type drops the profile's related KV/LSA defaults; supply the full cache configuration you want. A smaller batch caps the default microbatch. Profiles do not download models. Place `lsa-qwen38-27b-d2048.gguf` beside the 8/10/12 GB model, or set `LLAMA_LSA_MAP` / `--attn-sparse-map` to its path. 8dense also needs `mtp-dm.gguf` (127 MB MTP drafter) beside the model; startup stops and names the path if it is missing. Set `LLAMA_MODEL_OVERLAY_PATCH=` (empty) with `-c 114688` to use the model file's own MTP layer instead. Shell environment values override profile environment defaults. Startup prints the profile version and expanded defaults; a different model family gets a warning.

24dense and 8dense were re-measured for v0.7.1; 10dense and 12dense keep their v0.7.0.1 measurements; see [the preset checks](../PRESETS_RECHECK.md). These are not full-context fit guarantees. The 24 GB profile keeps f32 recurrent state and supports one to four slots with asymmetric context reservations; `0` gives a slot a share of the remaining pool. From v0.9.1, `12dense`, `16dense`, `12qwen4`, and `16qwen4` also support `-np 2..4` (and `--slot-ctx`), while `8dense`, `10dense`, `8qwen4`, `10qwen4`, and small Inkling presets remain `-np 1`. All dense presets enable dynamic microbatch sizing, with checks at most every 2 seconds of prompt processing and 10 seconds of decode. Set `LLAMA_DEEPCTX_LADDER=0` for static sizing. The microbatch ceilings are 2048 for 24dense with one slot (1024 with `-np 2` to `4`) and 512/512/256 for 12/10/8dense; an explicit `-ub` or `LLAMA_ARG_UBATCH` overrides the ceiling. The 8 GB profile uses the accepted F2 settings: reserve 7 rows, stage strips on, CUDA graphs off, 1% buffer growth, and mean chunks on. This build includes the reserve reader. Copy defaults off; earlier 8 GB measurements used copy on, so final measurements must be repeated with copy off. Packed masks remain opt-in. Eligible window-0 paths select DSJ/RM24H automatically, with `--no-spec-draft-sjkvarn` as the opt-out; 24dense with one slot drafts with window 0, gdn-replay off and adaptive depth 3 to 7, so it selects that path; with `-np 2` to `4` it uses the multi-user values (window 4096, gdn-replay on, depth 4 to 5). Context and memory fit depend on the model and overrides.

### Several requests at once

Every card preset starts with one slot (`--parallel 1`), because one slot is the fastest setting for one user. With one
slot, a second request waits until the first one is done; the server logs `card preset <name>: 1 slot` at start and
`all 1 slot(s) busy: request N waits for a free slot` when that happens. Agents and chat front ends that send several
requests at once need more slots:

```bash
# Qwen3.8 27B, 24 GB card: 4 slots sharing one 262,144-token pool
llama-server --preset 24dense -m /path/to/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf -np 4
# one long-context user plus two others (a reserved 262,144 slot and two slots sharing the rest)
llama-server --preset 24dense -m /path/to/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf -np 3 -c 352256 --slot-ctx 262144,0,0
# Qwen4-35B-A3B across 2x 24 GB GPUs: auto-replica mode partitions asymmetric --slot-ctx budgets by memory footprint ([1, 3] split)
llama-server -m /path/to/Qwen4-35B-A3B-ATX-24GB-4.6bpw.gguf --ple /path/to/qwen4_ple_q8_0.gguf -c 0 -np 4 --slot-ctx 1000000,300000,300000,300000
# Inkling 2 Mini, 24 GB card: up to 4 users, 106,496 tokens each, separate KV per user (drafter off at this size)
llama-server --preset 24ink-mu4 -m /path/to/Inkling-2-Mini-ATX-NVFP4Q8-5.4bpw.gguf
# Inkling 2 Mini, 4 users with shorter context: the drafter fits and stays on (v0.8.0.5+)
llama-server --preset 24ink -m /path/to/Inkling-2-Mini-ATX-NVFP4Q8-5.4bpw.gguf -np 4 -c 98304
```

- `-np N` on `24dense` switches the drafter to its multi-user settings (`96K` = `49,152`/slot at `-np 2` and `64K/np` at `-np 3..4` from v0.9.0.2; Qwen4 at `-np 4+` uses `192K` total draft window = `49,152`/slot at 4 users). One user alone runs faster than when splitting across multiple slots, while total throughput across concurrent users is higher.
- From v0.8.0.4, `--preset 24ink -np 2` to `-np 4` uses the 24ink-mu4 settings; earlier releases refuse to start and
  name `--preset 24ink-mu4`.
- From v0.8.0.5, `24ink-mu4` (and `--preset 24ink -np 2` to `4`) keeps the DSpark drafter whenever a memory estimate says it fits at your `-c` and slot
  count, and drops it otherwise; the start-up log prints the estimate and the largest `-c` that keeps it (with the
  5.4 bpw file: 244,154 at 4 slots, 317,650 at 2 slots; the default 4 x 106,496 is above that). `LLAMA_MU4_DRAFTER=0`
  turns it off. Measured on an RTX 3090 at 300 W (warm, 5,120-token replies, 2 runs each, total tokens/s, drafter
  kept vs off): 4 users x 3K 199-208 vs 181-182; 4 users x 16K 177-216 vs 176-177; 2 users x 100K 136-144 vs 115-116.
- Inkling with several users is still being sped up: each user runs well below one-user speed, and with 2 users
  at 100K the total is still a little below one user alone.
- The `12dense`, `16dense`, `12qwen4`, and `16qwen4` presets support explicit `-np 2` to `-np 4` (or `--slot-ctx ...`, auto-enabling unified KV and GDN replay while honoring desktop/headless VRAM margins); `8dense`, `10dense`, `8qwen4`, `10qwen4`, and the small Inkling presets (`8ink`, `10ink`, `12ink`) serve one request at a time (`-np` above 1 is refused).
- Without a preset, `llama-server` picks 4 slots on its own, as stock llama.cpp does.

### Looped Qwen3.8 27B files

Looped files run the middle layers 24 to 39 more than once per token (loop design by Jason Titus). `LLAMA_LOOP_PASSES`
sets the number of passes; unset, the file's default applies: **3 passes**. `LLAMA_LOOP_PASSES=1` gives output identical
to the stock file the looped file was built from. Two files: [24 GB](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4-Looped-GGUF)
(`--preset 24dense -c 131072`) and [12 GB](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-12GB-3.0bpw-Looped-GGUF) (`--preset 12dense-headless`, v0.8.0.2 or newer; v0.8.0.1 with `LLAMA_LOOP_LSA=1`).

On the 8, 10 and 12 GB presets the extra passes use LSA like the layers they repeat (on by default from v0.8.0.2;
v0.8.0.1 needed `LLAMA_LOOP_LSA=1`). `LLAMA_LOOP_LSA=0` turns it off. The 12 GB looped file on a 12 GB card with no
display on the card (`--preset 12dense-headless`) fits 180,224 tokens with 3 passes (the default; about 38-40 tokens/s,
at or below our 40 tokens/s bar) or 262,144 with 2 passes (about 54 tokens/s); with a display on the card, 3 passes do
not fit, so use the stock 12 GB file there (RTX 3090 at 300 W limited to 12 GB, ~96K-token prompt). Decode cost at a ~100K-token prompt: 2 passes about 0.71x to 0.77x of 1 pass,
3 passes about 0.54x to 0.58x. On 8 GB, 3 passes write about 33 tokens/s at a ~96K-token prompt (RTX 3090 at 300 W
limited to 8 GB), below our 40 tokens/s bar; set `LLAMA_LOOP_PASSES=1` or `2` for more speed. Only the 12 GB and 24 GB
looped files are published. `--preset 16dense` keeps the whole KV cache on the card and does not start with a looped
file at 3 passes; on a 16 GB card run the 12 GB looped file with `--preset 12dense`.

```bash
llama-server --preset 12dense-headless -c 180224 -m /path/to/qwen3.8-27b-Swift1.5-Uncensored-ATX-12GB-3.0bpw-Looped.gguf
LLAMA_LOOP_PASSES=2 llama-server --preset 12dense-headless -m /path/to/qwen3.8-27b-Swift1.5-Uncensored-ATX-12GB-3.0bpw-Looped.gguf
```

Windows (Command Prompt): `set LLAMA_LOOP_PASSES=2` before the same `llama-server.exe` command.

**Build and run (v0.6.3.11, Qwen3.8 Flash-Next, Linux).** For one RTX 30-series card with enough system RAM for the model and prompt workspace. Small-card tests used a 3090 limited to 12 GB with about 90 GiB of system RAM; native 12/16 GB cards remain unmeasured, and 64 GB of system RAM is not a fit promise. Small cards use memory-bounded prompt passes; see the [hardware limits](llamampere-v0.6.3.5/RELEASE_NOTES.md). The launcher keeps the tested `--fit off` setting; its own card planner still chooses the memory plan and keeps at least 5 GiB of RAM free. Automatic `--fit on` has not been measured on this file. Needs the CUDA 12 or newer toolkit (`nvcc`), CMake, git, a C++
compiler, the `hf` download tool (`pip install -U huggingface_hub`) and 81.63 GB for the model and drafter, plus space for the build, prompt scratch and saved prompts. The launcher uses a 5 GiB free-RAM floor. This
one paste clones or updates llamAmpere at v0.6.3.11, builds `llama-server`, downloads the model and its drafter and starts the server:

```bash
if [ -d llamAmpere ]; then
  git -C llamAmpere fetch --tags --force && git -C llamAmpere checkout v0.6.3.11
else
  git clone -b v0.6.3.11 https://github.com/JakeATX/llamAmpere.git
fi && cd llamAmpere && \
cmake -S . -B build-sm86 -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DLLAMA_BUILD_BORINGSSL=ON && \
cmake --build build-sm86 -j8 --target llama-server && \
hf download jakeatx/qwen3.8-flash-next-Swift1.5-ATX-AI3 --include '*.gguf' --local-dir models/flash-next && \
hf download jakeatx/Swift-1.5-Qwen3.8-Flash-Next-MTP-Drafter-GGUF mtp-Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2S-B.gguf --local-dir models/flash-next && \
LLAMA_SERVER_BIN=build-sm86/bin/llama-server \
FLASH_NEXT_DRAFTER=models/flash-next/mtp-Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2S-B.gguf \
scripts/flash-next-server.sh -m models/flash-next/qwen3.8-flash-next-Swift1.5-ATX-AI3-00001-of-00002.gguf
```

To start it again later, run the last three lines from the `llamAmpere` folder. The server listens on http://127.0.0.1:8080 (OpenAI-compatible API).

**Build and run (v0.7.1, Swift 1.5 27B, one 24 GB RTX 30-series card, Linux).** Needs the CUDA 12 or newer
toolkit (`nvcc`), CMake, git and a C++ compiler. Get the model file for 24 GB cards first:
[qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4) (4.2 bits per weight, 14.4 GB), for example with the `hf` tool (`pip install -U huggingface_hub`):
`hf download jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4 qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf --local-dir models`. Then replace `/path/to/` below with the full path of the folder you saved it in. This one paste clones or updates llamAmpere at v0.7.1, builds
`llama-server` and starts it with the 24 GB preset:

```bash
if [ -d llamAmpere ]; then
  git -C llamAmpere fetch --tags --force && git -C llamAmpere checkout v0.7.1
else
  git clone -b v0.7.1 https://github.com/JakeATX/llamAmpere.git
fi && cd llamAmpere && \
cmake -S . -B build-sm86 -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DLLAMA_BUILD_BORINGSSL=ON && \
cmake --build build-sm86 -j8 --target llama-server && \
./build-sm86/bin/llama-server --preset 24dense -m /path/to/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf
```

The preset sets the context, cache types, MTP drafting and the microbatch ladder; do not add `-b` or `-ub`.
For 12, 10 and 8 GB cards, swap in the matching preset and model file from **Quick start: pick your card**.

The server listens on http://127.0.0.1:8080 (OpenAI-compatible API). Add `--no-spec-mb-mtp` for exact drafting.
To use the IQ4_XS-M file (15.6 GB, also runs in mainline llama.cpp; not re-measured with the v0.7.1 preset) instead,
replace `-m /path/to/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf` with
`--hf-repo jakeatx/ATX-Swift-1.5-Qwen3.8-27B-Uncensored-IQ4_XS-M-GGUF --hf-file ATX-Swift-1.5-Qwen3.8-27B-Uncensored-IQ4_XS-M.gguf`.

## Turning off an automatic default (advanced)

Each automatic default has an environment variable that turns it off (set it before starting `llama-server`).
Use these only to compare or to work around a problem, and please report what you saw.

| Variable | Default | What it controls |
|---|---|---|
| `LLAMA_ATTN_ROT_DEFAULT` | on | Rotates plain block-quantized KV caches (`q8_0`, `q4_0`, ...) for better quality, as upstream llama.cpp does. `0` turns it off; that also lets slot/session files saved with plain-quant caches by older versions load again. |
| `LLAMA_TSPLIT_AUTO1` | on | With two matched local GPUs, one slot and a dense Qwen 27B-class model, the server picks `-sm tensor` (split each layer over both cards) by itself. `0` keeps the old layer split. Explicit `--device`, `--rpc` or `-sm` still win. |
| `LLAMA_ONEGPU_AUTO` | on | With two matched local GPUs, one slot and a Qwen4 MoE model (such as Qwen4-35B-A3B) that fits one card with its drafter, the server runs it on the first GPU alone, which is faster at 1 user than the old layer split over both cards. `0` keeps the layer split (so does `LLAMA_REPLICA_AUTO=0`). Any of `-sm`, `-ts`, `-mg`, `--device`, `-ot`, `--cpu-moe`/`--n-cpu-moe`, `-nkvo`, a partial `-ngl N`, `-mmdev`, `-devd`, `-ngld`, `--rpc` or `-np 2+` keeps the old behaviour. Without `-c` the context is sized for one GPU (the log line says so). |
| `LLAMA_FIT_REPLAY` | on with `-c` | With `-c` and several users, a `qwen35` model (such as Qwen3.8 27B) that would lose its default drafter keeps it with `--gdn-replay` if the whole KV cache then stays on the GPU (one GPU, or `-sm none`; off with `LLAMA_DEFAULTS=legacy`). `LLAMA_FIT_REPLAY=0` turns this automatic choice off; `LLAMA_GDN_REPLAY=0` does not stop it. A given `--gdn-replay` is kept. |
| `GGML_CUDA_TS_AR_POOL` | off (opt-in; re-gate pending) | Under `-sm tensor`, `8` makes the card-to-card AllReduce use an 8-slot ready pool (fewer waits between the two cards) instead of the 2-slot ring. Same tokens. Measured only on one-slot Qwen4-35B-A3B, 2x RTX 3090 at 300 W: +7.4% and +3.5% (one seed each) in one 2-seed screen; the 6-seed gate did not pass (2 of 5 valid seeds faster, mean +4.0% with a 95% interval of 13.7 points either way) because two-card runs vary about 15% per seed, so it is not proven either way. Not measured on other models (a one-seed 27B screen read -2.5%). Without `-sm tensor` this does nothing; the default one-GPU placement for one-slot 35A3B never uses it. Unset or `0` keeps the 2-slot ring. |
| `GGML_CUDA_WHOLE_GRAPH` | off (opt-in) | Captures an entire decode or verify step into one CUDA graph per card instead of launching each layer segment separately (requires CUDA graphs enabled and `GGML_CUDA_DISABLE_GRAPHS` off). On 2-card `-sm tensor`, collapses ~250+ per-round graph launches and intermediate host waits into 1 launch per card, and automatically enables capture-safe zero-copy mapped AllReduce and a 32-entry subgraph plan cache unless overridden. On 1-card (including multi-replica), disables graph chunking so each step stays in a single CUDA graph. On 2-card `-sm tensor`, automatically falls back to per-subgraph dispatch when dynamic host-expert caching, KV streaming, operation timing, prefill batches above `GGML_CUDA_WHOLE_GRAPH_MAX_ROWS` (default 32; 1-card uses `GGML_CUDA_GRAPH_MAX_ROWS`), or unsupported AllReduce modes are active. Same kernels and arithmetic when using the same AllReduce mode (on Linux without an explicit `GGML_CUDA_ALLREDUCE`, enabling it switches from NCCL to internal BF16-wire mapped AllReduce unless `GGML_CUDA_AR_BF16_THRESHOLD=0`; 1-AR fused-norm graphs fall back to mapped AllReduce + unfused norm). `1` turns it on (`GGML_CUDA_WHOLE_GRAPH_MAX` sets the captured-graph cache size, default 32; `GGML_CUDA_WHOLE_GRAPH_LOG=1` logs captures). |
| `GGML_CUDA_FLIGHT_RECORDER` | off (diagnostic) | `1` remembers the last 32 nodes each context sent to the GPU and prints them when a CUDA error ends the program. |
| `GGML_CUDA_DEBUG_SYNC_NODES` | off (diagnostic) | `1` turns CUDA graphs off and waits for and checks the GPU after every node, so a crash names the node that caused it. Slow; only for tracking down a CUDA error. |
| `LLAMA_MTP_STRICT_SYNC` | off (diagnostic) | `1` makes the main model and its MTP drafter wait for each other before every decode, also on several GPUs, and turns draft-ahead and pipelined MTP steps off. Slow; only for checking whether a crash comes from the two running at once. |
| `LLAMA_MTP_MULTI_RM24H` | on (`0` turns off) | Uses the ordered 24,576-token MTP draft shortlist (`auto:rm24h`, including its shared trailing hot slots) on multi-slot (`-np > 1`) non-SJ-KVaRN draft contexts when `--spec-draft-vocab-map` is `auto`, reducing shortlist rows from 65,536 to 24,576 when supported by the model's built-in shortlist. `0` restores `auto`. |
| `GGML_CUDA_AI4_FAST_BALANCED` | off (opt-in) | Enables width-specialized (`1`) or general balanced-trip (`2`) dense decode kernels for 2-, 3-, and 4-bit AmpInt unit weights (`K >= 2560`, `K % 256 == 0`, `N <= 8`) on Ampere GPUs. Bit-identical (0-ULP) output to the default fallback (`0`); removes runtime uneven-warp division and per-iteration tail checks on balanced widths including `K = 5120` and `K = 17408`. |
| `GGML_CUDA_AI4_FAST_M30` | off (opt-in) | Enables Mode-30 packed vector-`Xq` + transposed 8-column activation scales + single integer accumulation chain for dense 2-bit and 4-bit AmpInt unit weights (`K >= 2560`, `K % 256 == 0`, `N <= 8`) on Ampere GPUs. Bit-identical (0-ULP) output to the baseline path (`0`), halving summed activation sector requests on multi-token verify (`N = 2..8`). |
| `LLAMA_TSPLIT_D1C_VOCAB` | off (opt-in) | Under `-sm tensor`, an MTP drafter that runs on one card builds its own short vocabulary list, as it does on a single card, instead of scoring the full vocabulary. Cuts drafter time per round, but its end-to-end gain is not proven and replies at temperature 0 can differ (different draft widths change rounding). It adds about 72 MiB on the draft card that `--fit` does not count. `1` turns it on. |
| `LLAMA_TSPLIT_SJKV_HEADS` | on | Under `-sm tensor`, the SJ-KVaRN cache of Qwen 3.5 / Qwen3.8 27B and Gemma 4 is split by attention head across the cards (including when LSA is active unless `LLAMA_LSA_HEADSPLIT=0`). Per-card resident KV pools (`LLAMA_LSA_RESIDENT` and `--kv-gpu-tokens`) work on `-sm tensor` Meta devices, sized independently per card against each card's free VRAM while enforcing a shared 5 GiB host RAM floor (`LLAMA_LSA_RESIDENT_STICKY` stays disabled under `-sm tensor` so per-card picks stay identical). `0` turns head split off. |
| `LLAMA_LSA_HEADSPLIT` | on | Under `-sm tensor` with LSA enabled, keeps SJ-KVaRN attention head-split across cards so each card holds and attends only its own KV heads while sharing the LSA index/block selection. `0` turns it off. |
| `LLAMA_SJKVARN_NANBEIGE_Q8RING` | on (Nanbeige) | Uses an 8-bit (`q8_0`) recent ring with the sink following for Nanbeige SJ-KVaRN caches. `0` restores the TQ6 ring + f16 sink layout. |
| `GGML_META_CONV_RING_DEPS` | on for one-slot Qwen 3.5 / Qwen3.8 27B under `-sm tensor`, off elsewhere | Lets the fused short-convolution kernel run on both cards (measured on the 27B: about 480 fewer kernel launches per round, 3-4% faster decode on 2x RTX 3090). Same tokens. A run-time pointer check falls back to the unfused path when the layout does not fit. `0` turns it off, `1` turns it on for any slot count or model. |
| `LLAMA_MTP_ROUNDS_MOE` | on for Qwen 3.6 MoE files that hold their own MTP block | The drafter's hidden rows stay on the card between two rounds, and a prompt or an accepted draft only writes the keys and values of the MTP block. Same drafts, faster prompts with the drafter on. `0` = through host memory and the whole block, `1` = also for an MTP block in a file of its own (not measured), `LLAMA_DEFAULTS=legacy` = `0` where this switch is not set. |
| `LLAMA_SPEC_VGRAPH` | on for one-slot Qwen 3.5 / Qwen3.8 27B under `-sm tensor`, off elsewhere | Keeps one ready verify graph per draft width, so fewer rounds rebuild the verify graph when the draft length changes. Same tokens. Under the default only widths up to `LLAMA_SPEC_VGRAPH_MAXW` (default 8, range 2..64) are kept; wider n-gram verifies rebuild as before. Costs about 140-190 MiB of extra host RAM in use at the default cap (measured, 27B on 2x RTX 3090). `0` turns it off, `1` turns it on everywhere with every width kept. |
| `LLAMA_SPEC_VGRAPH_USERS` | off (`0`) | With several slots (`-np 2` and more) and a drafter, keeps the ready check graphs of the last `<n>` shapes (row count and which users draft), so a round whose draft length or number of users changed does not build its graph again. Same tokens. `1` keeps 8, other values up to 31. Needs a card of 16 GiB or more and no tensor split, as with one slot. |
| `LLAMA_SPEC_ROW_COST=1` | off | an MTP drafter chooses its depth (1 to 7, for Qwen 4 with experts 1 to 6; `--spec-draft-n-max` limits it) from the measured cost of one more draft on this card with this model, instead of fixed thresholds. For models with experts and for several users, where a deeper draft can cost more than it brings |
| `LLAMA_SLOT_GAP=3` | `2` | with several users of whom one is idle, the parts of a split draft step keep their graphs too. Same drafts, fewer graphs built. One card only |
| `LLAMA_UB_STEP_FINE=3` | off | on a full card a large prompt batch first borrows unused cache memory as today, and only when that is refused it takes the part that does not fit from free memory. It also tries batch sizes between the powers of two and does not stop at 1,536 rows as the values 1 and 2 do (`LLAMA_UB_STEP_FINE_MAX=1536` sets that limit) |
| `LLAMA_FIT_SCREEN_LINE=1` | off | on a card with a screen the fit keeps 1,024 MiB free less what other programs already use, 500 MiB at least, instead of 800 MiB in the fit and 1,024 MiB in the KV tier. Only together with `LLAMA_FIT_DISPLAY_CARD=1` (off by default), which looks for a screen on the card that is used |
| `LLAMA_SPEC_VGRAPH_WIDE` | on for one slot and a model without experts, off with experts, several slots or `-sm tensor` | Where a ready graph per draft width is kept, also keeps the ones for 16, 24 and 32 rows, the steps of rounds that copy long passages. Same tokens. File edits with Qwen3.8 27B on a 3090 Ti: +2.9% at 3K, +3.7% at 58K; chat unchanged. At most about 80 MiB of extra host RAM. `1` or `0` decides for every model. |
| `LLAMA_SPEC_PQ_GRAMMAR` | on | Drafts are accepted by their exact probability also when a request uses tools, a grammar or a reasoning budget. `0` = such requests accept a draft only when the token matches. |
| `LLAMA_SPEC_DEV_ACCEPT` | off (`0`) | Opt-in coalesced speculative verify accept and pinned-host async next-round metadata upload (`1` enables). Eliminates redundant per-row/per-peer host synchronizations and synchronous metadata H2D copies at the verify/draft round boundary on both 1-card and 2-card (`-sm tensor`) while preserving exact bit- and seed-identical `p`/`q`, mode-biased, and greedy sampling. |
| `LLAMA_TSPLIT_MTP_SJKV_HEADS` | on | Under `-sm tensor`, the built-in MTP drafter's SJ-KVaRN attention and KV cache are also split by attention head across the cards (27B). `0` keeps the drafter's cache whole on each card. |
| `GGML_META_SS_PREFILL` | on | Under `-sm tensor`, deep split-state lookups (for example the first graph after a context checkpoint is restored) are filled step by step instead of recursively, which keeps stack use small. `0` turns this off; use it only for diagnosis. |
| `LLAMA_SPEC_HYBRID_NGRAM_MAX` | 6 with `--preset 8dense`, 31 elsewhere | Widest span the n-gram copy drafter proposes in one round. On 8 GB cards the 24- and 32-token rounds measured 1 to 2 seconds each (a normal round is about 48 ms); a cap of 15 avoids them. `--preset 8dense` uses 6: at about 99K tokens a round of 16 rows takes more than three times as long as one of 7, and replies that repeat a passage of the chat were faster with 6 (same lowest free memory). Measured for 15 against 31: not slower on any seed and up to about 10% faster writing at 100K with 5,120-token replies, largest on agent-style replies). Same output distribution. `31` restores the old limit. |
| `LLAMA_SPEC_HYBRID_NGRAM_DEEP_CAP` | off (`0`) | `1` limits n-gram copy spans to 15 tokens when a slot has more than 524,288 tokens of context, the smallest card of the model has at most 24 GB and the model is not recurrent. One user reported very slow rounds of 24 and 32 tokens near 750K under Windows; on an RTX 3090 under Linux behind 743K tokens such rounds need no extra memory and less time per token checked than rounds of 16. It goes by the size of the context, not by how full it is, and does not act under `-sm tensor`. Same output distribution. `LLAMA_SPEC_HYBRID_NGRAM_MAX` wins when set. |
| `GGML_CUDA_AIF_STAGED_GEMM` | on with `--preset 8dense`, `10dense`, `12dense`, `16dense` | Faster prompt reading for fractional AI+ weights: each weight block is unpacked once and shared by a group of threads. Same output. `0` turns it off. |
| `LLAMA_TSPLIT_TOPK_SHARD` | on | Under `-sm tensor`, each card picks its top tokens from its half of the vocabulary before sampling. `0` turns it off. |
| `GGML_CUDA_AR_FUSE_SANDWICH` | on for Gemma 4 under `-sm tensor` | Fuses Gemma 4's extra normalization steps into the cross-card sync. `0` turns it off. |
| `GGML_CUDA_FA_Q8_D512` | on (Ampere) | Fast attention kernel for Gemma 4's wide (512) layers with a `q8_0` KV cache. `0` turns it off. |
| `LLAMA_NANBEIGE_DFLASH2` | on | Loads the Nanbeige DFlash 2 drafter when its file sits beside the model (one slot, 24 GB card). `0` turns it off. |
| `LLAMA_GEMMA4_ONE_SLOT` | on | Gemma 4 31B starts with one slot (the whole context for one user) and the SJ-KVaRN 4-bit KV cache, instead of 4 automatic slots with an F16 cache, which did not fit a 24 GB card and pushed part of the model onto the CPU. `-np N` still sets N slots: also with the SJ-KVaRN 4-bit cache, with and without the MTP draft model (on several cards with `-sm tensor` and that draft model: a q8_0 cache); `0` keeps the 4 automatic slots. With no `-c`, the context is sized to leave 1,024 MiB of each card free (room for a desktop; about 180K on a 24 GB card); `-c` or `--fit-target` overrides that. Other Gemma 4 sizes are unchanged. |
| `LLAMA_PRUNE_SHARED` | `2` | Models whose last layers reuse the cache of earlier ones (Gemma 4 E2B and E4B, Nemotron 3.5 Bolt): those layers compute only the rows that are needed, with one slot and with several. Logits can differ at rounding level. `1` = with one slot only; `0` = every row. |
| `LLAMA_FIT_SWA_USERS` | on | Models with a sliding window (Gemma 4, Muse Glimmer, Nemotron) with two or more slots and no `-c`, `-b` or `-ub`: the prompt batch size (`-ub`) starts at 4096 only if that costs less than a quarter of the context per slot, else at 2048. The log names both contexts. `0` = always 4096; `-ub N` sets your own size. |
| `LLAMA_SERVER_TOOL_ORDER` | on | When a client sends a tool call back with its arguments in another order, the server restores the order the model wrote, so the cached chat is not read again. Values are not changed. `0` = calls go into the prompt as sent. |
| `LLAMA_INK_KV44` | on (Inkling 2, Qwen4, Gemma 4 31B at one slot, NemoChonk, Muse Glimmer 1.5) | These models use the SJ-KVaRN 4-bit KV cache when you give no `-ctk`/`-ctv`. Muse Glimmer uses it on the global layers and keeps the sliding-window layers at F16. `0` keeps the plain F16 cache (on NemoChonk and Muse Glimmer `LLAMA_DEFAULTS=legacy` also keeps F16; set `0` for `llama-perplexity` / `llama-imatrix` runs you want to compare with older F16 numbers). |
| `LLAMA_GEMMA4_MTP` | on | Loads the Gemma 4 31B MTP drafter (`mtp-gemma-4-31B-it.gguf`) when it sits beside the model (one slot, 24 GB card), same as `-md <file>`. `0` or `--spec-type none` turns it off. |
| `LLAMA_QWEN4_MTP_CTX_MAX` | 163840 | Qwen4-35B-A3B on a 24 GB card with one slot: at or below this context the built-in MTP head drafts (instead of the DFlash 2 companion) and prompts are read in 4,096-token chunks. `0` turns it off. |
| `LLAMA_SAMPLER_RESERVE_KEEP` | on | Skip re-planning GPU memory when the sampler settings change between requests (same output). `0` turns it off. |
| `LLAMA_SAMPLER_RESERVE_SET` | on | The same for sampler settings that were in use before, not only the last ones: with thinking on, two of them take turns (same output). `0` turns it off. |
| `LLAMA_P35_SAMPSIG` | on (Qwen4-35B-A3B) | The same for the graph of the sampler (same output). `0` turns it off. |
| `GGML_CUDA_P35_HC_DOWN`, `GGML_CUDA_P35_AI65PF`, `LLAMA_P35_RBAN` | on (Qwen4-35B-A3B) | Faster decode kernels and a cheaper think-token ban (same output). `0` turns each off. |
| `LLAMA_NK_KV_PAD_MIN` | 0 (Qwen4-35B-A3B, one slot) | Short chats (under about 4,000 tokens of context) keep the same decode graphs for longer instead of rebuilding them every 256 tokens: about 10% faster decode at a ~300-token prompt, same text. `4096` restores the old behaviour. |
| `LLAMA_SJKV_PAIR_SPLIT` | on (only with `-ctk/-ctv sjkvarn4` on a model with 128-wide K/V heads, such as Nanbeige4.3-3B; Nanbeige's default KV is f16, which never reaches it) | Decode batches of 1 to 8 rows are split into two half-size attention nodes, which avoids a slow register-spilling kernel (2 pairs, one RTX 3090 Ti: 35.7 to 60-63 tok/s with sjkvarn4; screen only). `0` turns the split off. Plain `q8_0` KV is still faster on those models. |
| `LLAMA_SJKV_HALF` | on (only where `LLAMA_SJKV_PAIR_SPLIT` splits a decode batch) | Each of the two half-size attention nodes reads only its own half of the pair records, so the attention kernel needs fewer registers and runs faster (Nanbeige4.3-3B with its DFlash 2 drafter, one RTX 3090 Ti: at 100K context the verify step takes 0.59x the time, about +51% tok/s; same perplexity, 6-seed A/B pass). `0` turns it off. |
| `GGML_SJKVARN_FAST_CI` | auto (CI 4 on SJ-KVaRN fast decode kernels of 5 or more warps, i.e. 6 to 8 query rows on GQA-6 models such as Qwen3.8 27B, in the default fast mode 1 only) | Runs the wide verify batches through the folded kernel that accumulates in FP32 (the mode-1 6-warp kernel it replaces spills registers to local memory). On the 27B at 100K context, 8-token verify batches (llama-bench pp8 at depth 100,000, ub 8, one 3090 at 300 W, 2 reps per arm) run 2.0% faster (280.2/281.0 vs 286.7/286.0 tok/s). KLD against the f16-KV reference: -0.000091 over 192 chunks, within the 0.0001 gate on the mean. Speed gate, two 3090s with tensor split at 300 W, chat decode (q88 profile, temp 1, ABBA): at 100K, 6 valid seeds, decode tok/s 1.0033x (95% CI 0.948 to 1.059, spread from text divergence); at 3K, 8 seeds, 1.0009x (0.999 to 1.003). Not slower. `0` turns it off; `1` to `4` force that mode on every width; `GGML_SJKVARN_CI4_MIN_W` (default 5) sets the warp threshold. |
| `GGML_CUDA_AI65NL_SK_MAX` | 2 | Caps a matrix-multiply split so repeated runs with the same seed give the same text. `4` restores the old cap. |
| `--mmproj-rotate` (`LLAMA_ARG_MMPROJ_ROTATE`; `LLAMA_MMPROJ_ROTATE=0` forces it off) with `--mmproj-rotate-min-tokens N` (`LLAMA_ARG_MMPROJ_ROTATE_MIN_TOKENS`) | `--mmproj-rotate` off; N = 8192 | With an image projector on the card (and `--no-mmproj-dynamic` or `LLAMA_VISION_DYNAMIC=0`, since `--mmproj-dynamic` is on by default and supersedes `--mmproj-rotate` / `LLAMA_MMPROJ_ROTATE=1`), `--mmproj-rotate` lets the projector step off the card when a larger prompt chunk needs its memory, and loads it back for the next image (about 0.6 s on the 3090 Ti in issue #172). With it on, the projector steps off only when at least N prompt tokens are still to be read; a shorter prompt keeps it on the card, so the next image pays no reload. 8192 is a round-up of the break-even from the issue #172 numbers (a 3090 Ti, 27B 24dense), where 2048-row chunks (1,815 tok/s) save more than the reload costs against 512-row chunks (1,585 tok/s), assuming another image follows: 0.6 s / (1/1585 - 1/1815 s per token) is about 7,500 tokens. `0` always steps off (v0.8.2.3 behaviour). One log line `[VISROT] image projector kept on the card` appears per prompt that is too short. |
| `--mmproj-dynamic` / `--no-mmproj-dynamic` (`LLAMA_VISION_DYNAMIC`; `=0` forces it off) | on (for vision-only GPU projectors; `--no-mmproj-dynamic` or `LLAMA_VISION_DYNAMIC=0` pins vision in VRAM) | Dynamic vision VRAM borrowing for vision-only projectors: keeps 0 MiB of vision weights and 0 MiB of vision compute workspace on the GPU during text-only turns (not deducted from `--fit` or auto MoE cache sizing, freeing the full projector footprint for context/KV/experts). When an image arrives, estimates target-device weight and single-device batch compute workspace bytes without allocating GPU memory, cooperatively borrows strictly reversible GPU VRAM (stream-scoped idle compute buffers, shared temp pools, non-elastic expert caches) without touching active prompt KV or draft KV history, encodes on GPU, and immediately frees and returns the borrowed VRAM back to the LLM (falling back to CPU when admission fails or projector allocation fails). `LLAMA_VISION_DYNAMIC_MARGIN_MIB` (default 128, min 32) sets the safety margin kept free. |
| `--mmproj-stream` / `--no-mmproj-stream` (`LLAMA_ARG_MMPROJ_STREAM`) with `LLAMA_MMPROJ_STREAM_SINGLE=1` | off | Keeps the projector weights in pinned host RAM and streams them layer by layer through a small GPU buffer while an image is encoded; no projector GPU memory is held between images. Takes the place of `--mmproj-dynamic`, `--mmproj-on-demand` and `--mmproj-rotate`. `LLAMA_MMPROJ_STREAM_SINGLE=1` forces one staging slot instead of two (less VRAM, no upload during compute). |
| `LLAMA_MMPROJ_SWAP_LOCK=1` | off | With `--mmproj-vram-swap`, maps the projector file once and locks it in RAM (`mlock`) for the server's lifetime, so the page cache cannot evict it between images (for example during a large background copy or in a memory-limited group) and the next image does not re-read the whole projector from the disk. Costs the file size in locked RAM (about 860 MiB for a BF16 Qwen4-35B-A3B projector); the pages are the page cache's own, there is no second copy. Linux only; if the lock cannot be taken (`RLIMIT_MEMLOCK`, file error) one warning is logged and the behaviour is unchanged. |
| `LLAMA_CKPT_PLAN` | on | Plans prompt checkpoints before a prompt is read, on chunk boundaries. `0` restores the v0.8.2.3 behaviour. |
| `LLAMA_SWA_EARLY_CUT` | on | Sliding-window models with several users in one shared cache: the part of the old chat that a new prompt does not keep leaves the cache at once, so that no other user takes a position the prompt still needs. `0` = as before. |
| `LLAMA_CKPT_PIN_HIT_MIN` | 2048 | A new chat that shares a cached chat's system prompt (at least this many tokens) reuses it instead of reading it again. `0` turns it off. |
| `GGML_CUDA_MMQ_QSUM` | on | Prompt reading on Q4_0, Q4_1, Q5_1, Q4_K, Q5_K, Q2_K and IQ1_S weights uses the sum of the rounded activations in its correction term, as upstream llama.cpp does: closer to the full-precision model (Qwen2.5-7B Q4_K_M: KLD vs the F16 model 0.0208 -> 0.0198). Single-token generation is unchanged; speculative verify batches and multi-slot batches that use the same batched path follow the new arithmetic. `0` restores the v0.8.2.3 arithmetic. |
| `LLAMA_LSA_ADAPT` | on (when LSA is enabled; `8dense` preset keeps `0` for its 16K budget; kill switch: `0`) | Adaptive latent sparse attention keep controller: starts at the maximum attended keep supported by on-card KV residency, smoothly shrinks under context depth or live VRAM pressure, and never drops below the hard cell floor `LLAMA_LSA_KEEP_MIN_CELLS` (default `51072` when active; optional ceiling `LLAMA_LSA_KEEP_MAX_CELLS`). Logs both on-card resident tokens and attended keep cells at load and on shrink events. `0` restores flat-keep mode (`LLAMA_LSA_KEEP` / `LLAMA_LSA_KEEP_FRAC` / `LLAMA_LSA_KEEP_SCHED`). |
| `LLAMA_LSA_CKPT_KEEP` | on (with LSA and exact SJ-KVaRN checkpoints) | Sparse attention stays on when a chat goes back to a checkpoint (an edited or repeated message, a new turn). `0` or `LLAMA_DEFAULTS=legacy` turns it off: such a chat then runs with full attention, and slower, until it is read again from its start. With the block averages of `8dense` a checkpoint also keeps the rows of the block it cuts (up to 127 tokens). After a chat is loaded from a slot file or the prompt cache, going back to a checkpoint made before that still gives full attention. Versions before 1.0 load such slot files, but cannot go back to the checkpoints in them: they then read the whole prompt again. |
| `LLAMA_LSA_GRAPH_REUSE` | on (eligible single-stream LSA runs, including `8/10/12/16dense` presets and adaptive keep `LLAMA_LSA_ADAPT=1`) | Reuses settled single-stream LSA decode graphs (and their CUDA graph captures) across steps instead of rebuilding every step, including when `LLAMA_LSA_RESIDENT=auto` keeps KV bodies on-card (or under `-sm tensor`) and when fixed-buffer resident slots are active. Requires `LLAMA_LSA_IDX_CACHE=1`; when `LLAMA_LSA_ADAPT=1`, verifies the adaptive keep snapshot (`keep_lr` and dense/sparse mode) on every step and forces a rebuild whenever adaptive keep changes. Disabled for `LLAMA_LSA_J3`, `LLAMA_LSA_SPEC_RECALL`, `LLAMA_LSA_PICK_EVERY > 1`, `LLAMA_LSA_PICK_CHECK=1`, `LLAMA_LSA_MIN_POS > 0`, and diagnostic dumps, and invalidates whenever cache generation, ownership, validity, sequence identity, resident mode, or keep cap changes. `0` turns single-stream reuse off (`LLAMA_LSA_MULTI=1` is controlled separately by `LLAMA_LSA_MULTI_REUSE=0/1/2`). |
| `LLAMA_KV_VMM_POOL` | off (opt-in) | Packs a GPU card's eligible standard KV cache layers interleaved by token cell into one CUDA virtual-memory reservation (split into multiple reservations at <= 1920 MiB each when needed for 32-bit kernel offset safety). Virtual address space is reserved at boot with 0 MiB physical VRAM mapped, growing and shrinking in CUDA-reported VMM allocation granularity (typically 2 MiB) as cells are allocated and freed, and leaving idle per-stream slots unmapped. Excludes SJ-KVaRN (where on single-stream caches it enables elastic body mapping unless `LLAMA_ELASTIC_KV=0` is explicitly set), transposed V, host/streaming/indexer caches, and DeepSeek V4 / MiniMax M3 layouts; falls back cleanly to standard allocation when CUDA VMM is unavailable or slab geometry is unsupported. `1` turns it on. |
| `LLAMA_SLOT_STATE_LAZY` | off (opt-in) | Reserves virtual address space for multi-slot recurrent/conv states (and eligible multi-stream SJ-KVaRN staging rings whose row width is 512-element aligned when quantized) with 0 MiB physical VRAM mapped at boot, mapping CUDA VMM pages (typically 2 MiB granularity; small per-slot rows may share a page) only while slots are active and unmapping back to 0 MiB when idle or cleared while keeping fixed virtual addresses for CUDA graph stability. Falls back cleanly when CUDA VMM is unavailable. `1` turns it on. |
| `LLAMA_ELASTIC_KV_SOFT_FLOOR` | on | With the elastic KV cache (8/10/12ink presets), when VRAM runs short and nothing else can give room, the cache grows into the `--fit-target` margin down to 500 MiB free (800 MiB on Windows), with one warning, instead of failing the request. `0` keeps the margin. |
| `LLAMA_KV_EMPTY_RESTORE_CLEAR` | on | Restoring a saved sequence that holds no tokens (the `llama_state_seq_set_data` calls) empties the destination sequence, as a state with tokens replaces it. `0` or `LLAMA_DEFAULTS=legacy` = the destination keeps its old tokens. |
| `LLAMA_KV_TIER` | `auto` (on by default; kill switch: `LLAMA_KV_TIER=off` or `0`; `force`/`on`/`1` overrides fixed presets) | Dynamic 3-stage tiered KV cache across sparse and compressed attention layers (single-GPU, multi-GPU layer-split, and 2-card `-sm tensor` Meta device composition via `ggml_backend_meta_buffer_type_from_simple`, covering LSA 4/4 strips, LSA low-bit records, and QSA 4-cell pages). Starts in Stage 1 full-VRAM with boot-only VMM pages (deferred 0-page boot under Meta), zero pinned host RAM, and unmodified CUDA graphs; transitions smoothly in Stage 2 via bounded D2H evacuation and 2 MiB CUDA VMM page reclamation when VRAM headroom tightens (respecting the hard 5 GiB host RAM floor); runs Stage 3 hybrid hot-VRAM + event-ordered shared staging (importance-weighted CLOCK on single-GPU/layer-split; pure CLOCK + 2-hit admission + sink/stream protection on 2-card `-sm tensor` Meta); and resets cleanly to Stage 1 on cache clear. In `auto` mode, presets with explicit fixed static LSA slot budgets (`LLAMA_LSA_RESIDENT_MIB` / numeric `LLAMA_LSA_RESIDENT=<pct>`), `LLAMA_LSA_RESIDENT_FIRST` / `J3` whole-body leading layers, and tiny explicit `--kv-gpu-tokens` below the QSA floor preserve their static placement, while `LLAMA_LSA_RESIDENT=auto`, manual LSA runs, and QSA models automatically gain Dynamic Tiered KV as a wide safety net. Set `LLAMA_KV_TIER=off` (along with `--kv-gpu-tokens 0` on QSA if full card-only placement without host cutover is required) to disable. |
| `LLAMA_KV_TIER_FLOOR_CELLS` | `51072` (LSA) / `max(8192, 4*top_k)` (QSA) | Minimum hot-token cell floor kept in VRAM during Stage 3 hybrid tiering (honors explicit `LLAMA_KV_TIER_FLOOR_CELLS`, then `LLAMA_LSA_KEEP_MIN_CELLS`, otherwise `51072` for LSA — clamped only if an explicit smaller absolute `LLAMA_LSA_KEEP` is the active policy — and `max(8192, 4*indexer_top_k)` for QSA so default `--kv-gpu-tokens 32768` and 8/10/12 GB Qwen4 cards stay feasible with 16,512 hot body cells = 8x top-k). Additional tuning switches: `LLAMA_KV_TIER_HYSTERESIS_MIB` (default `256`), `LLAMA_KV_TIER_QUANTUM_MIB` (default `32`), `LLAMA_KV_TIER_HOST_FLOOR_MIB` (default `5120`, minimum `5120`), `LLAMA_KV_TIER_RESERVE_MIB` (default `1024`), `LLAMA_KV_TIER_HEADLESS` (default `0`). |
| `LLAMA_SPEC_FAIL_SOFT` | on | When a step of the draft model fails (no memory for its buffers), the replies go on without drafts and the next prompt gets them back. In a long chat (4,096 tokens or more in the cache) an MTP or block draft model starts with the new part of the text instead of reading all of it again, so fewer drafts are kept at first; parts of the chat may still be read again when a later prompt goes back in the text. A separate draft model of the simple or EAGLE3 kind needs the whole text: the chat is read again once, and a second failure right after that leaves this chat without drafts. This covers failures that are reported to the server, such as a buffer that does not fit. When the card runs out of memory in the middle of a computation, the server still ends. `0` = the running requests end with an error, as before. |
| `LLAMA_UB_DRAFT_ROWS` | `0` (off) | `1` = on a full card a prompt batch of the target may have as many rows as fit in the prompt buffer that the draft model in the file takes anyway, instead of 512. Only where `LLAMA_KV_TIER_DRAFT_ROOM` is on. |
| `LLAMA_KV_TIER_DRAFT_ROOM` | with `LLAMA_KV_TIER_LATE_CUTOVER` | `1` = the move of old cells to host memory leaves room on the card for the prompt buffer of the draft model, `0` = it does not. Not set: on for the layers that move late, else off. Only of use where that buffer is larger than the one of the target. Without room that buffer takes memory below the reserve, or the request goes on without drafts. |
| `LLAMA_KV_TIER_LATE_CUTOVER` | `0` (off) | `1` = cells of the KV cache stay on the card until the next growth step, together with the memory that moving them takes, no longer fits above the reserve (500 MiB headless, 1,024 MiB with a screen), instead of moving as soon as a full plan stops fitting. When the rest of the cache fits, nothing moves. Large prompt batches step down before cells move. Contexts that nearly fit on the card keep full speed for longer. Trade-off: on repacked KV formats (e.g. SJ-KVaRN) the move, when it comes, runs in one longer pause instead of bounded steps. `1` covers caches whose cells are all read; `2` also those with sparse attention or a hot ceiling. Unset, empty or `0` = the early move. |
| `LLAMA_KV_TIER_FIT` | `1` (on) | When the whole KV cache at the given `-c` leaves no room for all layers on the GPU, `--kv-tier auto` moves the oldest cells to host memory instead of leaving layers on the CPU or ending the start. `0` = as before. A cache with cells in host memory keeps the free memory given with `--fit-target`, too, where that is more than its own reserve. A smaller automatic prompt batch (`-ub`) that keeps the whole cache on the GPU comes first. Cells move only if the host memory (a container's limit counts) has room for them, else the start says so and works as with `0`. With `--fit-target A,B` each card keeps its own value free. Not for Gemma 4 31B: the cache of its full-attention layers (head size 512) cannot move yet, only head size 256 can, so a `-c` that is too large still leaves layers on the CPU and replies get very slow; give a smaller `-c`. |
| `LLAMA_FIT_CTX_HINT` | `1` (on) | When a given `-c` makes layers leave the GPU, the start says so in one line and names the largest `-c` that keeps all of them there. Finding that number takes a few more memory fits on such a start only (about 1 to 2 s each, no new one after 4 to 8 s, then the best number so far is named); the placement does not change. `0` skips both |
| `LLAMA_KV_TIER_COMPACT_CUTOVER` | `0` (off) | `1` = when the memory peak of the Stage 2 cutover does not fit, keep a smaller staging buffer (the largest of 4096, 2048, 1024, 512, 256, 128 units that fits) instead of none. `0` = drop the staging buffer at once. More strips can miss with `1` on some models. |
| `LLAMA_KV_TIER_PROBATION_SLOTS` | `0` (off) | Up to this many (`256` is a good value) per layer: recently staged or evicted strips kept in VRAM during Stage 3, so a strip that is selected again shortly after is copied from VRAM instead of host RAM. Uses only VRAM left after the hot slots and the staging buffer (steps down 256, 128, 64, 0; the `[KV-TIER] budget` line prints the result, which is 0 when the hot slots fill the budget). `0` = off, no VRAM. |
| `LLAMA_KV_TIER_ADMIT_WIN` | unset | A missed strip takes a hot slot when it was also selected at most this many resolves of the layer ago (minimum 1). Unset = `max(2, active streams + 1)`. The eviction protection of other streams does not change. |
| `LLAMA_LSA_J3_XLAYER` | `0` (off) | `1` = look-ahead across layers in Stage 3 (needs Dynamic Tiered KV and one stream, not `LLAMA_LSA_MULTI=1`; replaces the other `LLAMA_LSA_J3` predictors): when an LSA layer has picked its strips, the next LSA layer copies the best of the same strips it has no VRAM copy of into its staging buffer. Uses the scores of the pick already made, never takes a hot slot and never changes the output. `LLAMA_LSA_J3_XLAYER_K` (default `64`, 0 to 256) = at most this many strips per layer and step; `LLAMA_LSA_J3_XLAYER_SAFETY` (default `32`) = staging slots kept free on top of the layer's expected own misses, so a small staging buffer turns the look-ahead off; `LLAMA_LSA_J3_XLAYER_MARGIN` (default `0.25`, 0 to 1) = how far above the weakest picked strip a score must be, as a share of the distance to the best one. The `[KV-TIER] traffic summary` line at the end of Stage 3 prints issued, hit and wasted strips and the PCIe bytes. |

Additional opt-in and tuning switches (off unless you set them): `LLAMA_QWEN4_DF2_UB_CTX_MAX` (Qwen4-35B-A3B with DFlash 2:
keep 4,096-token prompt chunks at or below this context; unset = off), `GGML_CUDA_HC_PREFILL_MIN_T` (Qwen4-35B-A3B
multi-user verify kernel threshold; default 16 = unchanged), `GGML_CUDA_QSA_CLOCK_FAST` (faster sparse-attention cache bookkeeping kernel; default
off). On by default for Qwen4-35B-A3B from v0.8.3: `GGML_CUDA_Q4P_MU_LID_FAST` (faster multi-user indexer kernel; it sums
in a different order, so outputs can differ at rounding level only; `=0` turns it off), `GGML_CUDA_NVFP4_DQ8` (NVFP4 dequantize with 8 blocks per GPU thread group; default off),
`LLAMA_CKPT_SJ_END` and `LLAMA_CKPT_SJ_ONE` (models with recurrent state on an SJ-KVaRN cache: one exact checkpoint near the end
of every prompt (of a cold one from `LLAMA_CKPT_SJ_END_MIN` tokens on, default 16384) and only one per chat turn when the last
message is short; default on, `=0` turns each off),
`LLAMA_CKPT_SJ_LAZY` (the same models: a checkpoint leaves the newest, not yet compressed rows on the card and copies them to
host memory only before they are overwritten, and checkpoints sit where an F16 cache has them; default on, `=0` as before,
`=2` the same places with the rows copied at once),
`LLAMA_DRAFT_HOT_KEEP` (a new turn rebuilds only the rows of the draft vocabulary that changed; default on, `=0` turns it off),
`LLAMA_CKPT_REPLY` (also save a checkpoint at the end of each prompt; default off), `LLAMA_CKPT_TAIL` with
`LLAMA_CKPT_TAIL_TOKENS` (extra checkpoints near the prompt end, every 64 tokens by default; default off),
`LLAMA_MTP_MIXED_KVONLY` (MTP drafter computes only the cache for catch-up rows; default off),
`LLAMA_MTP_BATCH_DRAFT` (batch 2+ active slots into a single chained MTP draft decode on Qwen 3.5 / Qwen3.8 27B with unified KV; default off),
`LLAMA_SERVER_TOOL_SORTKEYS` (sort the keys of each tool's parameter schema before the chat template; default off),
`LLAMA_SPEC_DGATE` (per-depth confidence stop rules for drafting; default off) and `LLAMA_SPEC_DGATE_LOG=<path>`
(per-round drafting log; default off), `LLAMA_LOG_FEATURES=0` (hide the startup "features" block that says which speed features are on and
why others are off, plus the one-line warnings for feature env vars that cannot fire in this config; log only, default on), and `--keep-warm SECONDS` (`LLAMA_ARG_KEEP_WARM`; keep the GPU clocks up for that long
after the last request; default 0 = off), `--kv-tier auto|on|off` (`auto` default keeps standard all-VRAM KV whenever the full context fits and engages tiered VRAM+host spillover when needed), `--decensor [auto|off|pull[:FAMILY]|hf:REPO:FILE|PATH.gguf]` (along with `--decensor-dir`, `--decensor-repo`, `--decensor-strength`), `--moe-ram-mib off|auto|N` (`--moe-ram-headroom-mib`, `--moe-ram-reserve-mib` for bounded hot-expert RAM tiering when host MoE experts exceed RAM), and `--loop-effort-map SPEC` (maps OpenAI `reasoning_effort` levels to loop-adapter pass counts). Card-to-card P2P (`GGML_CUDA_AR_P2P=1`) defaults to auto-verify on Linux setups with explicit platform confirmation and full-VRAM ReBAR (`GGML_CUDA_AR_P2P=0` or `GGML_CUDA_P2P=0` disables); see [p2p-unlock.md](p2p-unlock.md).

### GLP control vectors

`--control-vector FILE.gguf` and `--decensor FILE.gguf` (or `hf:REPO:FILE`) also load [GLP](https://weightle.ss/spec/) files, versions 1 to 4: `project` and `add` mode, rank-k directions, `relu` clamping, probes, layer biases and all stream conventions, at the `residual_stream_post_layer` hook. The strength is the file's `glp.alpha_default` unless `--control-vector-scaled` or `--decensor-strength` sets one. A file that breaks a rule of the format, or that was made for another hook point, stops the model load with a message that names the rule. A GLP projection cannot be combined with another control vector.

In router mode, `decensor` and `decensor-strength` can be set per model in the `--models-preset` file. A bare `--decensor` on the router command line turns the feature on for all models without a `decensor` line of their own; `--decensor off` or `--decensor FILE.gguf` on the command line replaces the per-model setting.

## Docker (Linux)

From v0.8 on, each release also ships a Linux image at `ghcr.io/jakeatx/llamampere`, tagged `server-cuda12-<release>`
(e.g. `server-cuda12-v0.8`). It is built from the release commit with the same toolchain as the Linux tar (CUDA 12.4,
g++-13, Ubuntu 22.04); the host only needs an NVIDIA driver R550 or newer and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). Windows stays the zip.

```bash
docker run --gpus all --ulimit memlock=-1 --ipc=host -v /path/to/models:/models -p 8080:8080 \
  ghcr.io/jakeatx/llamampere:server-cuda12-v0.8 -m /models/model.gguf --preset 24dense
```

The entrypoint is `llama-server`, listening on `0.0.0.0:8080` inside the container; everything after the image name is passed to it, so the flags and card presets are the same as in the quick start above. Then open `http://localhost:8080`. To build the image yourself from source, see [.devops/llamampere-cuda.Dockerfile](../.devops/llamampere-cuda.Dockerfile).
