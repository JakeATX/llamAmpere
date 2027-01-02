cmake_minimum_required(VERSION 3.18)  # for CMAKE_CUDA_ARCHITECTURES

# ARM64EC uses the x64 ABI, so it needs the x64 import libraries. The arm64 ones
# hold native ARM64 symbols and cannot satisfy EC references at link time.
# FindCUDAToolkit picks the library dir from the host arch, not the target, so
# anchor its search at lib/x64 here. It derives everything else from CUDA_CUDART.
string(TOLOWER "${CMAKE_GENERATOR_PLATFORM}" GGML_CUDA_PLATFORM_LWR)
if (MSVC AND GGML_CUDA_PLATFORM_LWR STREQUAL "arm64ec")
    find_library(CUDA_CUDART
        NAMES cudart
        HINTS ${CUDAToolkit_ROOT} ENV CUDA_PATH
        PATH_SUFFIXES lib/x64
    )
endif()

find_package(CUDAToolkit)

if (CUDAToolkit_FOUND)
    message(STATUS "CUDA Toolkit found")

    if (NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        # native == GPUs available at build time
        # 50     == Maxwell, lowest CUDA 12 standard
        # 60     == P100, FP16 CUDA intrinsics
        # 61     == Pascal, __dp4a instruction (per-byte integer dot product)
        # 70     == V100, FP16 tensor cores
        # 75     == Turing, int8 tensor cores
        # 80     == Ampere, asynchronous data loading, faster tensor core instructions
        # 86     == RTX 3000, needs CUDA v11.1
        # 89     == RTX 4000, needs CUDA v11.8
        # 90     == Hopper H100/200, needs CUDA v11.8
        # 120    == Blackwell, needs CUDA v12.8, FP4 tensor cores
        #
        # XX-virtual == compile CUDA code as PTX, do JIT compilation to binary code on first run
        # XX-real    == compile CUDA code as device code for this specific architecture
        # no suffix  == compile as both PTX and device code
        #
        # The default behavior for a non-native is to build virtual architectures as needed to cover all features needed
        #     for best performance and to also build real architectures for the most commonly used GPUs.
        if (GGML_NATIVE AND CUDAToolkit_VERSION VERSION_GREATER_EQUAL "11.6" AND CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
            set(CMAKE_CUDA_ARCHITECTURES "native")
        else()
            if (CUDAToolkit_VERSION VERSION_LESS "13")
                list(APPEND CMAKE_CUDA_ARCHITECTURES 50-virtual 61-virtual 70-virtual)
            endif ()

            list(APPEND CMAKE_CUDA_ARCHITECTURES 75-virtual 80-virtual 86-real)

            if (CUDAToolkit_VERSION VERSION_GREATER_EQUAL "11.8")
                list(APPEND CMAKE_CUDA_ARCHITECTURES 89-real 90)
            endif()

            if (CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
                # The CUDA architecture 120f-virtual would in principle work for Blackwell support
                #     but the newly added "f" suffix conflicted with a preexising regex for validating CUDA architectures in CMake.
                # So either a recent CMake version or one with the backported fix is needed.
                # The following versions should work:
                #   - CMake >= v3.31.8 && CMake < v4.0.0
                #   - CMake >= v4.0.2
                # This is NOT documented in the CMake release notes,
                #     check Modules/Internal/CMakeCUDAArchitecturesValidate.cmake in the CMake git repository instead.
                # However, the architectures 120a-real and 121a-real should work with basically any CMake version and
                #     until the release of e.g. Rubin there is no benefit to shipping virtual architectures for Blackwell.
                list(APPEND CMAKE_CUDA_ARCHITECTURES 120a-real)
            endif()
            if (CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.9")
                list(APPEND CMAKE_CUDA_ARCHITECTURES 121a-real)
            endif()
        endif()
    endif()

    # Gracefully drop requested CUDA architectures that exceed the installed CUDA Toolkit version
    # (e.g., release scripts passing "86;90-real;120a-real" on a CUDA 12.4 host).
    # Preserve the user's original requested list so upgrading CUDA in the same build dir restores omitted archs.
    if (DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "" AND
        NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "native" AND
        NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "all" AND
        NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "all-major")
        if (NOT DEFINED GGML_CUDA_LAST_FILTERED_ARCHS OR NOT CMAKE_CUDA_ARCHITECTURES STREQUAL GGML_CUDA_LAST_FILTERED_ARCHS)
            set(GGML_CUDA_USER_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}" CACHE INTERNAL "Original requested CUDA architectures")
        endif()
        set(GGML_CUDA_FILTERED_ARCHS "")
        set(GGML_CUDA_DROPPED_ARCHS "")
        foreach(ARCH IN LISTS GGML_CUDA_USER_ARCHITECTURES)
            if (ARCH MATCHES "^121(a|f)?(-real|-virtual)?$" AND CUDAToolkit_VERSION VERSION_LESS "12.9")
                list(APPEND GGML_CUDA_DROPPED_ARCHS "${ARCH}")
            elseif (ARCH MATCHES "^12[0-9](a|f)?(-real|-virtual)?$" AND CUDAToolkit_VERSION VERSION_LESS "12.8")
                list(APPEND GGML_CUDA_DROPPED_ARCHS "${ARCH}")
            elseif (ARCH MATCHES "^(89|90)(a|f)?(-real|-virtual)?$" AND CUDAToolkit_VERSION VERSION_LESS "11.8")
                list(APPEND GGML_CUDA_DROPPED_ARCHS "${ARCH}")
            else()
                list(APPEND GGML_CUDA_FILTERED_ARCHS "${ARCH}")
            endif()
        endforeach()
        if (GGML_CUDA_DROPPED_ARCHS)
            if (NOT GGML_CUDA_FILTERED_ARCHS)
                message(FATAL_ERROR
                    "None of the requested CMAKE_CUDA_ARCHITECTURES (${GGML_CUDA_USER_ARCHITECTURES}) are supported by "
                    "CUDA Toolkit ${CUDAToolkit_VERSION} (Blackwell 120a requires CUDA >= 12.8; 121a requires >= 12.9).")
            endif()
            message(WARNING
                "CUDA Toolkit ${CUDAToolkit_VERSION} does not support architecture(s) '${GGML_CUDA_DROPPED_ARCHS}'; "
                "omitting them from CMAKE_CUDA_ARCHITECTURES -> '${GGML_CUDA_FILTERED_ARCHS}'. "
                "Use CUDA Toolkit >= 12.8 to ship native Blackwell (sm_120a) cubins and avoid Blackwell CUDA 12.8 PTX JIT crashes.")
            set(GGML_CUDA_LAST_FILTERED_ARCHS "${GGML_CUDA_FILTERED_ARCHS}" CACHE INTERNAL "Last toolkit-filtered CUDA architectures")
            set(CMAKE_CUDA_ARCHITECTURES "${GGML_CUDA_FILTERED_ARCHS}" CACHE STRING "CUDA architectures" FORCE)
        elseif (DEFINED GGML_CUDA_LAST_FILTERED_ARCHS AND NOT CMAKE_CUDA_ARCHITECTURES STREQUAL GGML_CUDA_USER_ARCHITECTURES)
            set(GGML_CUDA_LAST_FILTERED_ARCHS "" CACHE INTERNAL "Last toolkit-filtered CUDA architectures")
            set(CMAKE_CUDA_ARCHITECTURES "${GGML_CUDA_USER_ARCHITECTURES}" CACHE STRING "CUDA architectures" FORCE)
        endif()
    endif()

    enable_language(CUDA)

    if (GGML_CUDA_CCCL_VERSION)
        include(FetchContent)

        FetchContent_Declare(
            CCCL
            GIT_REPOSITORY https://github.com/nvidia/cccl.git
            GIT_TAG        "${GGML_CUDA_CCCL_VERSION}"
            GIT_SHALLOW    TRUE
        )

        FetchContent_MakeAvailable(CCCL)
    endif()

    # Replace any plain 12X CUDA architectures with their "architecture-specific" equivalents 12Xa.
    # 12X is forwards-compatible, 12Xa is not.
    # Notably the Blackwell FP4 tensor core instructions are not forwards compatible and therefore need 12Xa.
    # But while 12X vs. 12Xa can be checked in device code there is (to my knowledge) no easy way to do the same check in host code.
    # So for now just replace all instances of 12X with 12Xa, this should be fine until Rubin is released.
    foreach(ARCHS IN ITEMS CMAKE_CUDA_ARCHITECTURES CMAKE_CUDA_ARCHITECTURES_NATIVE)
        set(FIXED_ARCHS "")
        foreach(ARCH IN LISTS ${ARCHS})
            if (ARCH MATCHES "^12[0-9](-real|-virtual)?$")
                string(REGEX REPLACE "^(12[0-9])((-real|-virtual)?)$" "\\1a\\2" FIXED_ARCH ${ARCH})
                message(STATUS "Replacing ${ARCH} in ${ARCHS} with ${FIXED_ARCH}")
                list(APPEND FIXED_ARCHS "${FIXED_ARCH}")
            else()
                list(APPEND FIXED_ARCHS "${ARCH}")
            endif()
        endforeach()
        set(${ARCHS} ${FIXED_ARCHS})
    endforeach()

    # If we try to compile a "native" build it will use the 12X architectures and fail.
    # So we should instead use the native architectures as determined by CMake after replacing 12X with 12Xa.
    # But if at the time of the build no GPUs are connected at all CMAKE_CUDA_ARCHITECTURES will contain garbage that we should not use.
    if (CMAKE_CUDA_ARCHITECTURES STREQUAL "native" AND CMAKE_CUDA_ARCHITECTURES_NATIVE MATCHES "^[0-9]+(a|f)?(-real|-virtual)?(;[0-9]+(a|f)?(-real|-virtual)?|;)*$")
        set(CMAKE_CUDA_ARCHITECTURES ${CMAKE_CUDA_ARCHITECTURES_NATIVE})
    endif()
    message(STATUS "Using CMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES} CMAKE_CUDA_ARCHITECTURES_NATIVE=${CMAKE_CUDA_ARCHITECTURES_NATIVE}")

    file(GLOB   GGML_HEADERS_CUDA "*.cuh")
    list(APPEND GGML_HEADERS_CUDA "../../include/ggml-cuda.h")

    file(GLOB   GGML_SOURCES_CUDA "*.cu") # includes nano-smqa-coop.cu, nano-aif25-fast.cu, nano-mxfp4-fast.cu, ai4-igemm-glue.cu, ai65-igemm.cu, ai8h-igemm-glue.cu, amp-sj.cu, amp-sjp.cu, ai4-prefill-v2.cu, keep-warm.cu, bf16-det.cu, ait-pf-do.cu, ait-fuse.cu, hc-q4p.cu, hc-q8-exact.cu, hc-q8-dp4a.cu, hc-mega-q4f.cu, hc-prefill-fast.cu, ssm-conv-zerocopy.cu, q8p-glu-q4f.cu, q8p-wide.cu, gdn-gates-q4p.cu, gdn-gates-fast.cu, qknr-q4p.cu, ew-q4p.cu, qsa-topk-fattn.cu, qsa-prefill-tc.cu, qsa-prefill-q8-tc.cu, moe-prefill-var.cu, q4p-mu.cu, q4p-mu-lid.cu, qsa-clock-fast.cu, q4p-round.cu, ssm-conv-tree-dilated.cu, fattn-sjkvarn-qsa-fused.cu, ai4-qwen4-fast.cu, ai4-qwen4-moeglu.cu, gdn-q4p.cu, moeg-q4p.cu, q8p.cu, kqtc-fast.cu, small-gemv.cu, vgemv-exp.cu, q4-qsa-topk-split.cu, q4-gdn-gates-bf16.cu, q4-gdn-fast-commit.cu, q4-attn-out-prep.cu, q4-fa-fixup-fast.cu, q4-qsa-gate-fuse.cu, hotcold-head.cu, mtp-draft-fast.cu, router-union.cu, dflash2-conv.cu, dflash2-sel.cu, sampler-tool-gpu.cu, pf-wave1-cache.cu, allreduce-wire-q8.cu, allreduce-p2p.cu, allreduce-mapped.cu, allreduce-l2pf.cu, allreduce-fuse-norm.cu, allreduce-tag3.cu, hc-p35.cu, p35-ai65.cu, whole-graph.cu, kv-tier-buf.cu, exl3-buun.cu, gdp-net.cu, gdp-prefill-wy.cu, sparse-mqa.cu, smqa-prefill-tc.cu, m5-res.cu, m5-moe.cu, ai4-u2-512-moe.cu, aif35v3.cu, nano-mmid2.cu, mmid-mxfp4-down.cu, mmvq-q8dense.cu, nano-hc-tail.cu, moe-og-exact.cu, moe-reduce-par.cu, hc-fuse.cu, gpu-mask.cu, topk-hist-direct.cu, fattn-union-sfa.cu, mtp-draft-ahead.cu, gdp-tapefold.cu, sjkvarn-seal-keep.cu, moe-router-epilogue.cu, outcold-ai8h.cu (re-glob trigger), mxfp4-k128.cu, nano-fpmv.cu, nano-bucket-remap.cu, nano-hc-ext.cu, nano-relu-prep.cu, nano-qsa-imma.cu, nano-smqa-fast.cu, nano-topk-sort.cu, g15-fuse.cu, pos-mask.cu, topk-bisect.cu, mmq-act-share.cu, q4fast-v10-moe.cu, g15-q4u-s4.cu, fattn-sjkvarn-gqa16h.cu, nk-iq-moe-tc.cu, amp-mv.cu, amp-act.cu, amp-qkv.cu, amp-mv-mix.cu, amp-attn.cu, amp-mm.cu, amp-mt.cu, amp-me.cu, amp-fa.cu, amp-fa8.cu, amp-q8s.cu, amp-mq8.cu, amp-router.cu, amp-qkp.cu, amp-ids.cu, amp-attn-q8.cu, amp-sj-seal.cu, amp-vtopk.cu, amp-sj-wide.cu, amp-gated.cu, amp-sjp-wide.cu, amp-norm.cu, amp-norm-outs.cu, amp-rms.cu, amp-q8v.cu, amp-mq8g.cu, amp-aif25.cu, amp-mla-front.cu
    # re-glob trigger: amp-mtn-iq4.cu, amp-mt-iq4.cu, amp-mew.cu, amp-mq8n.cu, amp-me-iq.cu, aitvl-verify-3stage.cu, aitvl-ait1v.cu, aitvl-mmid-igemm.cu, ait5v-igemm2.cu, amp-fa-wide.cu, ait45-n16-2tile.cu, aitvl-ait175v.cu, aitvl-ait25v.cu, aitvl-ait2v.cu, aitvl-ait35v.cu, aitvl-ait3v.cu, aitvl-dispatch.cu, aitvl-igemm.cu, ait4v-glu.cu, topk-bitmap-compact.cu, moe-sparse-down.cu, moe-sparse-down-bank.cu, gdp-prefill-wy-bf16.cu, moe-fused-relu2-q8.cu, moe-coalesced-mmvq.cu, amp-top64.cu, ait5v.cu, ait5v-igemm.cu, ait5v-glu.cu, ait4v.cu, aitv-igemm.cu, ampint-hilo.cu, batched-logit-filter.cu, set-rows-sjkvarn-v1.cu, amp-fa-rec.cu, amp-fa-few.cu, poison-smem.cu, amp-attn-old.cu, amp-attn-wide.cu, amp-attn-mla.cu, amp-sj-many.cu, amp-sj-gather.cu, amp-mmg.cu, amp-mtn.cu, mmq-q3k-old.cu, amp-mm2.cu, amp-mx.cu, ai65-qwen4-moeglu.cu, ai8-verify-fuse.cu, s4g64-ops.cu, gumbel-sample.cu, s4g64-verify-ldg.cu, ai65-verify-ldg.cu, nano-graph-sync.cu, compact-nucleus.cu, fast-topk-sample.cu, fattn-q8-verify.cu, aif-v3-igemm.cu, g15-q4u-igemm.cu, g15-u4v.cu, g15-attn-maskfree.cu, linattn-inproj-fused.cu, amp-fa-chunk.cu, aitv-prompt-act.cu, nvfp4-w8a8-pf.cu, dflash2-bmma-screen.cu, dflash2-bidir-wave.cu, q4k-xor8-tc.cu, ai-highprec-act.cu
    list(APPEND GGML_SOURCES_CUDA "moe-table-model.cpp")
    list(APPEND GGML_SOURCES_CUDA "win-vram.cpp")        # Windows WDDM device-wide NVML free-VRAM clamp
    list(APPEND GGML_SOURCES_CUDA "moe-cpu-split.cpp")   # fork MOEGAP: host expert pool (uses ggml-cpu kernels)
    list(APPEND GGML_SOURCES_CUDA "moe-cpu-split-dispatch.cpp" "moe-cpu-split-kernels.cpp")
    if (GGML_SYSTEM_ARCH STREQUAL "x86")
        list(APPEND GGML_SOURCES_CUDA "moe-cpu-split-avx2.cpp")
        set_property(SOURCE "moe-cpu-split-dispatch.cpp" APPEND PROPERTY COMPILE_DEFINITIONS MOE_CS_DISPATCH_AVX2)
        if (MSVC)
            set_property(SOURCE "moe-cpu-split-avx2.cpp" APPEND PROPERTY COMPILE_OPTIONS /arch:AVX2)
            if (CMAKE_SIZEOF_VOID_P EQUAL 4)
                set_property(SOURCE "moe-cpu-split.cpp" "moe-cpu-split-dispatch.cpp" "moe-cpu-split-kernels.cpp" APPEND PROPERTY COMPILE_OPTIONS /arch:SSE2)
            endif()
        else()
            set_property(SOURCE "moe-cpu-split-avx2.cpp" APPEND PROPERTY COMPILE_OPTIONS -march=x86-64 -mno-avx512f -mavx2 -mfma -mf16c -mbmi2)
            set_property(SOURCE "moe-cpu-split.cpp" "moe-cpu-split-dispatch.cpp" "moe-cpu-split-kernels.cpp" APPEND PROPERTY COMPILE_OPTIONS -march=x86-64 -mno-avx -mno-fma -mno-f16c -mno-bmi2)
        endif()
    endif()
    file(GLOB   SRCS "template-instances/fattn-tile*.cu")
    list(APPEND GGML_SOURCES_CUDA ${SRCS})
    file(GLOB   SRCS "template-instances/fattn-mma*.cu")
    list(APPEND GGML_SOURCES_CUDA ${SRCS})
    file(GLOB   SRCS "template-instances/mmq*.cu")
    list(APPEND GGML_SOURCES_CUDA ${SRCS})
    file(GLOB   SRCS "template-instances/mmf*.cu")
    list(APPEND GGML_SOURCES_CUDA ${SRCS})

    ggml_cuda_fattn_vec_instances(${CMAKE_CURRENT_SOURCE_DIR} SRCS)
    list(APPEND GGML_SOURCES_CUDA ${SRCS})

    ggml_add_backend_library(ggml-cuda
                             ${GGML_HEADERS_CUDA}
                             ${GGML_SOURCES_CUDA}
                            )

    # Keep hashing's include path local to its source. Linking vendor::hash adds
    # a target-wide include path and needlessly rebuilds every CUDA kernel.
    set(GGML_MOE_TABLE_HASH_DIR "${CMAKE_CURRENT_LIST_DIR}/../../../vendor/hash")
    if (EXISTS "${GGML_MOE_TABLE_HASH_DIR}/sha256/sha256.c" AND
        EXISTS "${GGML_MOE_TABLE_HASH_DIR}/sha256/sha256.h")
        target_sources(ggml-cuda PRIVATE "${GGML_MOE_TABLE_HASH_DIR}/sha256/sha256.c")
        set_property(SOURCE "${GGML_MOE_TABLE_HASH_DIR}/sha256/sha256.c" APPEND
                     PROPERTY INCLUDE_DIRECTORIES "${GGML_MOE_TABLE_HASH_DIR}")
    else()
        set_property(SOURCE "moe-table-model.cpp" APPEND
                     PROPERTY COMPILE_DEFINITIONS GGML_MOE_TABLE_NO_HASH)
    endif()

    if (GGML_CUDA_GRAPHS)
        add_compile_definitions(GGML_CUDA_USE_GRAPHS)
    endif()

    if (NOT GGML_CUDA_LSA_STAGE_STRIPS)
        add_compile_definitions(GGML_CUDA_LSA_STAGE_STRIPS_KERNEL=0)
    endif()

    if (GGML_CUDA_FORCE_MMQ)
        add_compile_definitions(GGML_CUDA_FORCE_MMQ)
    endif()

    if (GGML_CUDA_FORCE_CUBLAS)
        add_compile_definitions(GGML_CUDA_FORCE_CUBLAS)
    endif()

    if (GGML_CUDA_NO_VMM)
        add_compile_definitions(GGML_CUDA_NO_VMM)
    endif()

    if (NOT GGML_CUDA_FA)
        add_compile_definitions(GGML_CUDA_NO_FA)
    endif()

    if (GGML_CUDA_NO_PEER_COPY)
        add_compile_definitions(GGML_CUDA_NO_PEER_COPY)
    endif()

    if (GGML_CUDA_CCCL_VERSION)
        target_link_libraries(ggml-cuda PRIVATE CCCL::CCCL)
    endif()

    if (GGML_STATIC)
        if (WIN32)
            # As of 12.3.1 CUDA Toolkit for Windows does not offer a static cublas library
            target_link_libraries(ggml-cuda PRIVATE CUDA::cudart_static CUDA::cublas CUDA::cublasLt)
        else ()
            if (CUDAToolkit_VERSION VERSION_GREATER_EQUAL "10.1")
                target_link_libraries(ggml-cuda PRIVATE  CUDA::cudart_static CUDA::cublas_static CUDA::cublasLt_static)
            else()
                target_link_libraries(ggml-cuda PRIVATE  CUDA::cudart_static CUDA::cublas_static)
            endif()
        endif()
    else()
        target_link_libraries(ggml-cuda PRIVATE CUDA::cudart CUDA::cublas CUDA::cublasLt)
    endif()

    if (GGML_CUDA_NO_VMM)
        # No VMM requested, no need to link directly with the cuda driver lib (libcuda.so)
    else()
        target_link_libraries(ggml-cuda PRIVATE CUDA::cuda_driver)
    endif()

    if (GGML_CUDA_NCCL)
        find_package(NCCL)
        if (NCCL_FOUND)
            add_compile_definitions(GGML_USE_NCCL)
            target_link_libraries(ggml-cuda PRIVATE NCCL::NCCL)
        else()
            message(STATUS "Warning: NCCL not found, performance for multiple CUDA GPUs will be suboptimal")
        endif()
    endif()

    set(CUDA_CXX_FLAGS "")

    set(CUDA_FLAGS -use_fast_math -extended-lambda)

    if (GGML_CUDA_DEBUG)
        list(APPEND CUDA_FLAGS -lineinfo)
        add_compile_definitions(GGML_CUDA_DEBUG)
    endif()

    if (CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
        # Options are:
        # - none (not recommended)
        # - speed (nvcc's default)
        # - balance
        # - size
        list(APPEND CUDA_FLAGS -compress-mode=${GGML_CUDA_COMPRESSION_MODE})
    elseif (NOT GGML_CUDA_COMPRESSION_MODE STREQUAL "none")
        # CUDA < 12.8 only compresses PTX by default, leaving cubin images uncompressed;
        # multi-arch builds (e.g. sm_80;sm_86) can exceed the 2 GiB x86_64 PC32 relocation limit.
        list(APPEND CUDA_FLAGS -Xfatbin=-compress-all)
    endif()

    if (GGML_FATAL_WARNINGS)
        list(APPEND CUDA_FLAGS -Werror all-warnings)
    endif()

    if (GGML_ALL_WARNINGS AND NOT MSVC)
        set(NVCC_CMD ${CMAKE_CUDA_COMPILER} .c)
        if (NOT CMAKE_CUDA_HOST_COMPILER STREQUAL "")
            list(APPEND NVCC_CMD -ccbin ${CMAKE_CUDA_HOST_COMPILER})
        endif()

        execute_process(
            COMMAND ${NVCC_CMD} -Xcompiler --version
            OUTPUT_VARIABLE CUDA_CCFULLVER
            ERROR_QUIET
        )

        if (NOT CUDA_CCFULLVER MATCHES clang)
            set(CUDA_CCID "GNU")
            execute_process(
                COMMAND ${NVCC_CMD} -Xcompiler "-dumpfullversion -dumpversion"
                OUTPUT_VARIABLE CUDA_CCVER
                ERROR_QUIET
                OUTPUT_STRIP_TRAILING_WHITESPACE
            )
        else()
            if (CUDA_CCFULLVER MATCHES Apple)
                set(CUDA_CCID "AppleClang")
            else()
                set(CUDA_CCID "Clang")
            endif()
            string(REGEX REPLACE "^.* version ([0-9.]*).*$" "\\1" CUDA_CCVER ${CUDA_CCFULLVER})
        endif()

        message(STATUS "CUDA host compiler is ${CUDA_CCID} ${CUDA_CCVER}")

        ggml_get_flags(${CUDA_CCID} ${CUDA_CCVER})
        list(APPEND CUDA_CXX_FLAGS ${CXX_FLAGS} ${GF_CXX_FLAGS})  # This is passed to -Xcompiler later
    endif()

    if (NOT MSVC)
        list(APPEND CUDA_CXX_FLAGS -Wno-pedantic)
    else()
        # CCCL 3.2 onwards will require a cpp-standard-compliant preprocessor for MSVC
        # https://github.com/NVIDIA/cccl/pull/6827
        list(APPEND CUDA_CXX_FLAGS /Zc:preprocessor)
    endif()

    list(JOIN   CUDA_CXX_FLAGS " " CUDA_CXX_FLAGS_JOINED)  # pass host compiler flags as a single argument

    if (NOT CUDA_CXX_FLAGS_JOINED STREQUAL "")
        list(APPEND CUDA_FLAGS -Xcompiler ${CUDA_CXX_FLAGS_JOINED})
    endif()

    target_compile_options(ggml-cuda PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:${CUDA_FLAGS}>")
else()
    message(FATAL_ERROR "CUDA Toolkit not found")
endif()

# fork MOEGAP: moe-cpu-split.cpp calls the ggml-cpu dot kernels (the CPU backend is linked in when not loaded dynamically)
# re-glob: inksjd128-i8qk.cu, fattn-sjkvarn-gqa16h-imma.cu, fattn-sjkvarn-gqa16h-f16v.cu, fattn-f16-gqa16.cu, ai4_moe_mixed.cu, ai4_aif25.cu, mmvq_types_legacy.cu, mmvq_types_k.cu, mmvq_types_iq.cu, mmvq_moe.cu, fattn-sjkvarn-fast-split.cu
if (TARGET ggml-cuda AND TARGET ggml-cpu AND NOT GGML_BACKEND_DL)
    target_link_libraries(ggml-cuda PRIVATE ggml-cpu)
endif()

# MSVC (the AVX2 host kernels get /arch:AVX2 and their feature macros in moe-cpu-split-avx2.cpp and above; the
# baseline split files stay at the default ISA)
if (MSVC)
    # ai4.cu, ai4-fuse.cu, and exl3-buun.cu host stubs exceed the default COFF section limit (C1128); per-file so the other .cu objects stay cached
    set_property(SOURCE ai4.cu ai4_moe_mixed.cu ai4-fuse.cu exl3-buun.cu APPEND PROPERTY COMPILE_OPTIONS "-Xcompiler=/bigobj")
    # BUILDFAST: the generated ai4 launcher parts carry ~480 kernel instances each
    file(GLOB GGML_AI4_SPLIT_SRCS "${CMAKE_CURRENT_SOURCE_DIR}/ai4-split-*.cu")
    set_property(SOURCE ${GGML_AI4_SPLIT_SRCS} APPEND PROPERTY COMPILE_OPTIONS "-Xcompiler=/bigobj")
    # moe-cpu-split.cpp calls internal ggml-cpu helpers (ggml_vec_silu_f32 ...) that a .so exports by default but a DLL does not
    if (TARGET ggml-cpu AND NOT GGML_BACKEND_DL)
        set_target_properties(ggml-cpu PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
    endif()
endif()
