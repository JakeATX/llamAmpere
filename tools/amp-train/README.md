# llamAmpere Direct AI+ GGUF LoRA / QAT Training Bridge (`tools/amp-train`)

Direct C++/CUDA shared library (`libamp_train.so`, `libamp_train_cpu.so`) and pure-Python PyTorch autograd bridge (`amp_train`) for LoRA fine-tuning and exact-stored-weight drafter QAT directly on top of llamAmpere AI+ and standard GGUF checkpoints without needing a 16-bit full checkpoint.

## Features
- **Direct AI+ GGUF Loading:** Reads all 25 native AI+ formats (`AIT2/3/4/2P`, `AIT2/3/4/5_U`, `AIT2P_U`, `AIT2/3/4_U2`, `AIT2/3/4_U2_512`, `AIF25_U`, `AIF25_U2`, `AIF25_U2_512`, `AIF175_U2`, `AIF25_V3`, `AIF25_V3_128`, `AIF35_V3`, `AIF35_V3_128`, `AI65NL`, `AI8H`) plus allowlisted standard GGUF formats (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `MXFP4`) via read-only mmap with `llama_ait_format_error()` contract validation.
- **On-the-Fly Tiled Rotated-Domain Forward & Backward:** Dequantizes only bounded `(N_chunk, M_tile)` tiles inside a PyTorch-owned workspace, applying forward/inverse FWHT on the smaller of `(M, N)` dimensions and promoting FP16 backward tiles to FP32 when incoming `dY` is FP32/BF16 so small gradients never underflow.
- **VRAM-Budgeted Hybrid Layer Streaming (`HybridOffloadManager`):** Plans resident vs pinned host RAM overflow units under `vram_budget_gb` and streams overflow units through a mutex-protected slot table and per-stream double-buffered async CUDA copy stream with refcount + generation tracking (threads sharing the same CUDA stream must serialize calls).
- **Two-Pass Chunked Vocabulary Head Loss (`amp_chunked_head_loss`):** Computes exact CE, Forward KL, and Reverse KL without materializing `[N, vocab]` logits or gradients.
- **Plug-and-Play `llama.cpp` LoRA GGUF Export (`export_lora_gguf`):** Exports trained 2D linear, 3D MoE expert, and non-tied `token_embd` LoRA weights matching `src/llama-adapter.cpp` directly for `llama-server --lora`.

## Build

Opt-in via `-DLLAMA_AMP_TRAIN=ON` (default `OFF`):

```bash
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="80-real;86-real" -DLLAMA_AMP_TRAIN=ON
cmake --build build --target amp_train amp_train_cpu test-amp-train test-amp-train-cuda
./build/bin/test-amp-train
```

## Bridge Usage Pattern

Bind your architecture-exact PyTorch model blocks (verified for logit parity against `llama-server`) directly to compressed GGUF handles via `AmpGGUFModelBinder` and `HybridOffloadManager`:

```python
import torch
from amp_train import (
    AmpGGUFFile,
    AmpGGUFModelBinder,
    HybridOffloadManager,
    amp_chunked_head_loss,
    export_lora_gguf,
)

with AmpGGUFFile("model-aiplus.gguf") as gf:
    n_blk = gf.kv_i64(f"{gf.arch}.block_count")
    units = [[n for n in gf.tensors if n.startswith(f"blk.{i}.")] for i in range(n_blk)]
    fixed = [n for n in gf.tensors if not n.startswith("blk.")]

    mgr = HybridOffloadManager(
        gf,
        unit_tensor_names=units,
        fixed_resident_tensor_names=fixed,
        vram_budget_gb=20.0,
        device="cuda:0",
    )
    binder = AmpGGUFModelBinder(
        gf,
        manager=mgr,
        device="cuda:0",
        lora_rank=16,
        lora_alpha=32.0,
        lora_target_patterns=("*attn_*", "*ffn_*"),
    )
    # Build your architecture-exact layers with binder.bind_linear / binder.bind_moe_linear /
    # binder.bind_embedding / binder.bind_norm_parameter, then verify strict coverage:
    # binder.verify_all_consumed()
    # hooks = mgr.attach_prefetch_hooks(model.layers, list(range(n_blk)))

    # Training step with memory-bounded two-pass chunked CE loss:
    # loss = amp_chunked_head_loss(hidden_states, student_handle=output_handle, targets=targets)
    # loss.backward()

    # Export plug-and-play llama.cpp LoRA GGUF:
    # export_lora_gguf(model, "trained-lora.gguf", arch=gf.arch, outtype="f16", is_tied_embeddings=gf.is_tied_embeddings)
```

## References

- **GPTQ:** Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2022). *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers.* arXiv:2210.17323.
- **LDLQ / QuIP#:** Tseng, A., Chee, J., Sun, Q., Kuleshov, V., & De Sa, C. (2024). *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks.* arXiv:2402.04396.
- **QTIP (trellis coding):** Tseng, A., Sun, Q., Hou, D., & De Sa, C. (2024). *QTIP: Quantization with Trellises and Incoherence Processing.* arXiv:2406.11235.
- **YAQA (Kronecker-Fisher / KL refinement):** Tseng, A., Sun, Z., & De Sa, C. (2025). *Model-Preserving Adaptive Rounding.* arXiv:2505.22988.
