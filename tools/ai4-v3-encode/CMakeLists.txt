# Hardened Unified Fast GPU/CPU Encoder (v3) for the locked zero-SMEM sm_80/sm_86 format ladder
# Targets:
#   - test-v3-encoder-cpu : pure-CPU unit test (ZERO CUDA init calls, runs under CUDA_VISIBLE_DEVICES="")
#   - ai4-v3-encode       : hardened CUDA + CPU encoder CLI + L2-flushed real-data self-benchmark

add_executable(test-v3-encoder-cpu
    test_v3_encoder_cpu.cpp
    ai4_v3_encode_cpu.cpp
)
target_link_libraries(test-v3-encoder-cpu PRIVATE ggml-base)
target_include_directories(test-v3-encoder-cpu PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/ggml/include
    ${PROJECT_SOURCE_DIR}/ggml/src
)
target_compile_features(test-v3-encoder-cpu PRIVATE cxx_std_17)
target_compile_definitions(test-v3-encoder-cpu PRIVATE AI4_V3_TEST)

set(AI4_V3_ENC_SRCS
    ai4_v3_encode_cli.cpp
    ai4_v3_encode_cpu.cpp
)
if (GGML_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    list(APPEND AI4_V3_ENC_SRCS ai4_v3_encode.cu)
endif()

add_executable(ai4-v3-encode ${AI4_V3_ENC_SRCS})
target_link_libraries(ai4-v3-encode PRIVATE ggml-base)
if (GGML_CUDA)
    target_link_libraries(ai4-v3-encode PRIVATE CUDA::cudart CUDA::cublas)
    target_compile_definitions(ai4-v3-encode PRIVATE GGML_USE_CUDA)
    # CMAKE_CUDA_ARCHITECTURES is set in ggml-cuda's directory scope only; without an explicit value this target has
    # an empty CUDA_ARCHITECTURES when the build does not pass one on the command line (Windows CI configure error)
    get_target_property(AI4_V3_ENC_ARCHS ggml-cuda CUDA_ARCHITECTURES)
    if (AI4_V3_ENC_ARCHS)
        set_target_properties(ai4-v3-encode PROPERTIES CUDA_ARCHITECTURES "${AI4_V3_ENC_ARCHS}")
    endif()
    set_target_properties(ai4-v3-encode PROPERTIES
        CUDA_SEPARABLE_COMPILATION OFF
        CUDA_STANDARD 17
    )
    target_compile_options(ai4-v3-encode PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -Xptxas=-v>
    )
endif()
target_include_directories(ai4-v3-encode PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/ggml/include
    ${PROJECT_SOURCE_DIR}/ggml/src
)
target_compile_features(ai4-v3-encode PRIVATE cxx_std_17)

# Stage-timing + byte-compare harness for the GPU encoder (reads slices out of a GGUF, synthetic seeded Hessian)
if (GGML_CUDA)
    add_executable(ai4-v3-slice-bench ai4_v3_slice_bench.cpp ai4_v3_encode_cpu.cpp ai4_v3_encode.cu ../amp-quant/amp_cal_format.cpp)
    target_link_libraries(ai4-v3-slice-bench PRIVATE ggml-base CUDA::cudart CUDA::cublas)
    target_compile_definitions(ai4-v3-slice-bench PRIVATE GGML_USE_CUDA)
    option(AI4_V3_BENCH_BF16 "Experiment with BF16 AIF25 MM products in the slice benchmark only" OFF)
    if (AI4_V3_BENCH_BF16)
        target_compile_definitions(ai4-v3-slice-bench PRIVATE AI4_V3_BENCH_BF16)
    endif()
    if (AI4_V3_ENC_ARCHS)
        set_target_properties(ai4-v3-slice-bench PROPERTIES CUDA_ARCHITECTURES "${AI4_V3_ENC_ARCHS}")
    endif()
    set_target_properties(ai4-v3-slice-bench PROPERTIES CUDA_SEPARABLE_COMPILATION OFF CUDA_STANDARD 17)
    target_include_directories(ai4-v3-slice-bench PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/ggml/include
        ${PROJECT_SOURCE_DIR}/ggml/src
    )
    target_compile_features(ai4-v3-slice-bench PRIVATE cxx_std_17)
endif()
