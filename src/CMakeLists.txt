llama_add_compile_flags()

#
# libraries
#

# llama

file(GLOB LLAMA_MODELS_SOURCES "models/*.cpp")

# DeepSeek-V4 checkpoints do not currently ship their canonical chat template.
# Keep the native safetensors loader and GGUF converter on the same repository asset.
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/../models/templates/deepseek-ai-DeepSeek-V4.jinja"
          LLAMA_SAFETENSORS_DEEPSEEK4_CHAT_TEMPLATE)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/../models/templates/deepseek-ai-DeepSeek-V4-Flash-0731.jinja"
          LLAMA_SAFETENSORS_DEEPSEEK4_0731_CHAT_TEMPLATE)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/../models/templates/unsloth-DeepSeek-V4.1-Flash-1017.jinja"
          LLAMA_DSV41_TEMPLATE)
string(SUBSTRING "${LLAMA_DSV41_TEMPLATE}" 8192 -1 LLAMA_DSV41_TAIL)
string(FIND "${LLAMA_DSV41_TAIL}" "\n" LLAMA_DSV41_SPLIT)
math(EXPR LLAMA_DSV41_SPLIT "8192 + ${LLAMA_DSV41_SPLIT} + 1")
string(SUBSTRING "${LLAMA_DSV41_TEMPLATE}" 0 ${LLAMA_DSV41_SPLIT} LLAMA_SAFETENSORS_DEEPSEEK41_CHAT_TEMPLATE_0)
string(SUBSTRING "${LLAMA_DSV41_TEMPLATE}" ${LLAMA_DSV41_SPLIT} -1 LLAMA_SAFETENSORS_DEEPSEEK41_CHAT_TEMPLATE_1)
# Mistral NemoChonk consolidated checkpoints ship tekken.json without chat_template.jinja.
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/../models/templates/mistralai-NemoChonk.jinja"
          LLAMA_SAFETENSORS_NEMOCHONK_CHAT_TEMPLATE)
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/llama-safetensors-templates.h.in"
    "${CMAKE_CURRENT_BINARY_DIR}/llama-safetensors-templates.h"
    @ONLY)

set(LLAMA_CORE_SOURCES
    llama.cpp
    llama-adapter.cpp
    llama-arch.cpp
    llama-batch.cpp
    llama-hydra.cpp
    llama-verify-ragged.cpp
    llama-chat.cpp
    llama-context.cpp
    llama-host-pipe.cpp
    llama-verify-prestage.cpp
    llama-spec-dev-accept.cpp
    llama-split-overlap.cpp
    llama-peer-experts.cpp
    llama-d1.cpp
    llama-cparams.cpp
    llama-grammar.cpp
    llama-graph.cpp
    llama-hotword.cpp
    llama-lsa.cpp
    llama-inklsa.cpp
    llama-hparams.cpp
    llama-impl.cpp
    llama-io.cpp
    llama-kv-cache.cpp
    llama-kv-elastic.cpp
    llama-kv-tier.cpp
    llama-vram-ledger.cpp
    llama-kv-swa-grow.cpp
    llama-kv-dwin.cpp
    llama-context-dloan.cpp
    llama-kv-ubloan.cpp
    llama-kv-cache-iswa.cpp
    llama-kv-cache-swacheck.cpp
    llama-kv-cache-dsa.cpp
    llama-kv-cache-dsa-iswa.cpp
    llama-kv-cache-msa.cpp
    llama-kv-cache-dsv4.cpp
    llama-kv-stream-config.cpp
    llama-kv-stream-plan.cpp
    llama-memory.cpp
    llama-moe-cache.cpp
    llama-moe-cache-policy.cpp
    llama-moe-warmboot-profile.cpp
    llama-moe-ramlock.cpp
    llama-moe-prefetch.cpp
    llama-moe-onegraph.cpp
    llama-moe-og-exact.cpp
    llama-moe-og-cpu-split.cpp
    llama-moe-og-cpu-kernels.cpp
    llama-moe-dual-prefill.cpp
    llama-nano-graph-handshake.cpp
    llama-ink-stream.cpp
    llama-ink-headloan.cpp
    llama-ink-host.cpp
    llama-moe-arena.cpp
    llama-moe-host-pin-plan.cpp
    llama-moe-ram-tier.cpp
    llama-moe-ram-tier-setup.cpp
    llama-numa-tp.cpp
    llama-moe-nvme.cpp
    llama-moe-nvme-stripe.cpp
    llama-moe-nvme-setup.cpp
    llama-b1.cpp
    llama-ple-cache.cpp
    llama-ple-prefetch.cpp
    llama-memory-hybrid.cpp
    llama-memory-hybrid-iswa.cpp
    llama-memory-hybrid-idx.cpp
    llama-memory-recurrent.cpp
    llama-mmap.cpp
    llama-repack-cache.cpp
    llama-sha256.cpp
    llama-fitq-reader.cpp
    llama-safetensors.cpp
    llama-safetensors-loader.cpp
    llama-safetensors-metadata.cpp
    llama-safetensors-names.cpp
    llama-safetensors-quant.cpp
    llama-safetensors-tensor.cpp
    llama-safetensors-qwen3.cpp
    llama-safetensors-qwen35.cpp
    llama-safetensors-qwen4exp.cpp
    llama-safetensors-muse-glimmer.cpp
    llama-safetensors-deepseek4.cpp
    llama-safetensors-glm5next.cpp
    llama-safetensors-inkling2.cpp
    llama-safetensors-nemochonk.cpp
    llama-model-loader.cpp
    llama-load-parallel.cpp
    llama-model-saver.cpp
    llama-model.cpp
    llama-mtp-vocab-builtin.cpp
    llama-spec-leaf.cpp
    llama-spec-leaf.h
    llama-selfdraft.cpp
    llama-selfdraft.h
    llama-quant.cpp
    llama-sampler.cpp
    llama-vocab.cpp
    unicode-data.cpp
    unicode.cpp
)

add_library(llama
            ../include/llama.h
            ${LLAMA_CORE_SOURCES}
            unicode.h
            ${LLAMA_MODELS_SOURCES}
            )

set_target_properties(llama PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION ${LLAMA_VERSION_MAJOR}
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
    UNITY_BUILD ON
    UNITY_BUILD_BATCH_SIZE 16
)

# exclude non-model sources from unity build
set_source_files_properties(${LLAMA_CORE_SOURCES} ../include/llama.h unicode.h
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

configure_file(llama-version.h.in ${CMAKE_CURRENT_BINARY_DIR}/llama-version.h @ONLY)

target_include_directories(llama PRIVATE . ${CMAKE_CURRENT_BINARY_DIR} ../vendor ../ggml/src) # ggml-fitq.h
target_include_directories(llama PUBLIC ../include)
target_compile_features   (llama PRIVATE cxx_std_17) # don't bump

find_package(Threads REQUIRED)
target_link_libraries(llama PUBLIC ggml PRIVATE Threads::Threads)

# [HOSTOVL] NVTX v3 headers (header only) for the LLAMA_HOSTPROF=1 host phase ranges (common/host-prof.h);
# a profiling aid, so Windows builds leave it out (no-op ranges)
if (GGML_CUDA AND NOT WIN32)
    find_package(CUDAToolkit QUIET)
    set(LLAMA_HOSTPROF_NVTX_DIR "")
    foreach(dir ${CUDAToolkit_INCLUDE_DIRS} /usr/include)
        if (NOT LLAMA_HOSTPROF_NVTX_DIR AND EXISTS "${dir}/nvtx3/nvToolsExt.h")
            set(LLAMA_HOSTPROF_NVTX_DIR "${dir}")
        endif()
    endforeach()
    if (LLAMA_HOSTPROF_NVTX_DIR)
        message(STATUS "llama: host phase NVTX ranges from ${LLAMA_HOSTPROF_NVTX_DIR}")
        target_include_directories(llama PUBLIC $<BUILD_INTERFACE:${LLAMA_HOSTPROF_NVTX_DIR}>)
        target_compile_definitions(llama PUBLIC LLAMA_HOSTPROF_NVTX)
        target_link_libraries(llama PUBLIC ${CMAKE_DL_LIBS})
    endif()
endif()

target_sources(llama PRIVATE ../vendor/hash/sha256/sha256.c)
set_property(SOURCE ../vendor/hash/sha256/sha256.c APPEND
             PROPERTY INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/../vendor/hash")

if (CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND
        NOT CMAKE_GENERATOR_PLATFORM MATCHES "^(ARM64|arm64)$" AND
        NOT CMAKE_OSX_ARCHITECTURES MATCHES "arm64")
    if (GGML_AVX2)
        if (MSVC)
            set_source_files_properties(llama-moe-og-cpu-split.cpp llama-moe-og-cpu-kernels.cpp llama-moe-dual-prefill.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
        else()
            set_source_files_properties(llama-moe-og-cpu-split.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
        endif()
    elseif (GGML_NATIVE AND NOT MSVC)
        set_source_files_properties(llama-moe-og-cpu-split.cpp PROPERTIES COMPILE_OPTIONS "-march=native")
    endif()
endif()

if (BUILD_SHARED_LIBS)
    set_target_properties(llama PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama PUBLIC  LLAMA_SHARED)
endif()
