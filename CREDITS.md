# Credits

Mainline: [llama.cpp v1.0](https://github.com/ggml-org/llama.cpp/releases/tag/v1.0.0), by the ggml authors and contributors, under its MIT license.

TurboQuant: [TheTom/llama-cpp-turboquant](https://github.com/TheTom/llama-cpp-turboquant), including its TurboQuant KV-cache work. Our existing base includes that fork through [643956891](https://github.com/TheTom/llama-cpp-turboquant/commit/643956891).

The CUDA follow-ups included here are [PR #412](https://github.com/TheTom/llama-cpp-turboquant/pull/412) (source-less graph node check, 0218b23bd) and [PR #414](https://github.com/TheTom/llama-cpp-turboquant/pull/414) (all batched columns in fused/cuBLAS paths, 95ef72f20), contributed by jasstrong. Credit follows each original commit's author. Later fork commits and open PRs are not claimed as included.

Original authors, license headers, and third-party notices are retained. See [LICENSE](LICENSE) and the [third-party library notices](README.md#license-and-credits).

Looped Qwen3.8 Flash-Next loop support ported from alesha-pro's looped-qwen4exp work (MIT), adapter: https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next. Loop design: Jason Titus. Off by default (LLAMA_LOOP_ADAPTER).

MIT notice for the ported looped-qwen4exp code: Copyright (c) 2026 alesha-pro (Alexey Fateev). Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions: The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

`EXL3-KFC` support, native `.safetensors` directory loading, and repack cache ported from [spiritbuun/buun-llama-cpp](https://github.com/spiritbuun/buun-llama-cpp) (MIT License), complementing llamAmpere's `EXL3` support built on [Turboderp's exllamav3](https://github.com/turboderp-org/exllamav3) tile decode and GEMV/Hadamard kernels (MIT License, Copyright (c) 2025 Turboderp; see [licenses/LICENSE-exllamav3](licenses/LICENSE-exllamav3)). Also ported from spiritbuun's buun-llama-cpp (MIT License): the NemoChonk safetensors importer, the `EXL3_MIX` routed-expert copy for experts in host RAM (`-ot exps=CPU`, `CUDA_Host`, `--cpu-moe`), and the approach of giving cached `EXL3` experts their side vectors in VRAM.

GLP (GGUF Layer Projection) control vector files are read according to the [GLP specification](https://github.com/msuiche/weightless/blob/main/docs/spec/GLP.md) (Apache-2.0) by Matt Suiche and contributors. The reader is an independent implementation.
