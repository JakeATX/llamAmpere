# dependencies

find_package(Threads REQUIRED)

# third-party

# ...

# flags

llama_add_compile_flags()

# tools

if (EMSCRIPTEN)
else()
    add_subdirectory(kld-depth)
    add_subdirectory(m5)             # [M5-ENC] llama-m5-trace
    if (NOT WIN32 OR NOT BUILD_SHARED_LIBS) # [EXPTRACE-REPLAY] llama-moe-cache-replay (MCT1 trace policy replay)
        add_subdirectory(moe-cache-replay)  # uses libllama internals llama.dll does not export (as the internal-header tests)
    endif()
    add_subdirectory(loop-anchors)   # LOOPQ4: loop trainer anchors from the shipped runtime
    add_subdirectory(batched-bench)
    add_subdirectory(gguf-split)
    add_subdirectory(hotword-head)
    add_subdirectory(imatrix)
    add_subdirectory(kvcal)          # [KVCAL] SJ-KVaRN transform file fitter (SJWU)
    add_subdirectory(llama-bench)
    add_subdirectory(completion)
    add_subdirectory(perplexity)
    add_subdirectory(quantize)
    add_subdirectory(inkling-diet)
    if (LLAMA_BUILD_SERVER)
        # the chat app lives in ui/apps/chat, outside tools/
        add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../ui/apps/chat ${CMAKE_BINARY_DIR}/ui/apps/chat)
        add_subdirectory(cli)
        add_subdirectory(server)
    endif()
    add_subdirectory(tokenize)
    add_subdirectory(tts)
    add_subdirectory(mtmd)
    if (GGML_RPC)
        add_subdirectory(rpc)
    endif()
    if (LLAMA_CONNECT)
        add_subdirectory(connect)
    endif()
    if (NOT GGML_BACKEND_DL AND GGML_CPU)
        # these tools use backends directly (no dynamic loading) and depend on CPU backend symbols
        add_subdirectory(cvector-generator)
        add_subdirectory(export-lora)
    endif()
    add_subdirectory(fit-params)
    if (GGML_METAL)
        add_subdirectory(tuning)
    endif()
    # bench-ait5 (AIT5_U kernel A/B bench, CUDA, links ggml-cuda directly): opt-in, not part of default builds
    option(LLAMA_AIT5_BENCH "llama: build tools/ait5-polish bench-ait5" OFF)
    if (LLAMA_AIT5_BENCH AND GGML_CUDA AND NOT GGML_BACKEND_DL)
        add_subdirectory(ait5-polish)
    endif()
    # test-ai8h-cpu + bench-ai8h (AI8H test format; the bench links ggml-cuda directly): opt-in, not part of default builds
    option(LLAMA_AI68_TOOLS "llama: build tools/ai8h (test format)" OFF)
    if (LLAMA_AI68_TOOLS)
        add_subdirectory(ai8h)
    endif()
    add_subdirectory(results)
    add_subdirectory(dsparktrain)
    add_subdirectory(ait-chunkscale)   # lab encoder/evaluator, EXCLUDE_FROM_ALL
    add_subdirectory(draft-vocab-miss)
    add_subdirectory(aif25v3)
    add_subdirectory(ai4-v3-encode)
    add_subdirectory(amp-tape-live)
    if (GGML_CUDA AND NOT GGML_BACKEND_DL)
        enable_language(CUDA)
        add_subdirectory(amp-tape-ops)
        add_subdirectory(amp-tape-hc)
        add_subdirectory(amp-tape-misc)
    endif()
    if (NOT GGML_BACKEND_DL AND GGML_CPU)
        add_subdirectory(amp-quant)
        add_subdirectory(nano-encode)
    endif()
    if (GGML_CUDA AND NOT GGML_BACKEND_DL)
        add_subdirectory(ai65nl)
    endif()
    # amp-train (direct AI+ GGUF LoRA / QAT training & hybrid RAM/VRAM offload bridge): opt-in, default OFF
    option(LLAMA_AMP_TRAIN "llama: build tools/amp-train direct AI+ GGUF training bridge" OFF)
    if (LLAMA_AMP_TRAIN)
        add_subdirectory(amp-train)
    endif()
    add_subdirectory(enc-lanes)
endif()
