# GPU/CPU Encoder (v3) for the sm_80/sm_86 format ladder
# Targets:
#   - test-v3-encoder-cpu : pure-CPU unit test (zero CUDA init calls)
#   - ai4-v3-encode       : CUDA + CPU encoder CLI + self-benchmark

add_executable(test-v3-encoder-cpu
    test_v3_encoder_cpu.cpp
    ai4_v3_encode_cpu.cpp
    ait5v_encode_cpu.cpp
    aitvl_encode_cpu.cpp
)
target_link_libraries(test-v3-encoder-cpu PRIVATE ggml-base)
target_include_directories(test-v3-encoder-cpu PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/ggml/include
    ${PROJECT_SOURCE_DIR}/ggml/src
)
target_compile_features(test-v3-encoder-cpu PRIVATE cxx_std_17)
target_compile_definitions(test-v3-encoder-cpu PRIVATE AI4_V3_TEST)
if (BUILD_TESTING)
    add_test(NAME test-v3-encoder-cpu COMMAND test-v3-encoder-cpu)
    # ~15 min (940-1500+ s) on the Windows MSVC runner: above the 1500 s ctest default
    set_tests_properties(test-v3-encoder-cpu PROPERTIES TIMEOUT 3600)
endif()

set(AI4_V3_ENC_SRCS
    ai4_v3_encode_cli.cpp
    ai4_v3_encode_cpu.cpp
    ait5v_encode_cpu.cpp
    aitvl_encode_cpu.cpp
)
if (GGML_CUDA)
    if (NOT CMAKE_CUDA_ARCHITECTURES AND TARGET ggml-cuda)
        get_target_property(AI4_V3_ENC_ARCHS ggml-cuda CUDA_ARCHITECTURES)
        if (AI4_V3_ENC_ARCHS)
            set(CMAKE_CUDA_ARCHITECTURES "${AI4_V3_ENC_ARCHS}")
        endif()
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    list(APPEND AI4_V3_ENC_SRCS ai4_v3_encode.cu ait5v_encode.cu aitvl_encode.cu)
endif()

add_executable(ai4-v3-encode ${AI4_V3_ENC_SRCS})
target_link_libraries(ai4-v3-encode PRIVATE ggml-base)
find_package(OpenMP COMPONENTS CXX)
if (OpenMP_CXX_FOUND)
    target_link_libraries(ai4-v3-encode PRIVATE OpenMP::OpenMP_CXX)
endif()
if (GGML_CUDA)
    target_link_libraries(ai4-v3-encode PRIVATE CUDA::cudart CUDA::cublas)
    if (TARGET CUDA::cusolver)
        target_link_libraries(ai4-v3-encode PRIVATE CUDA::cusolver)
        target_compile_definitions(ai4-v3-encode PRIVATE AMP_HAVE_CUSOLVER=1)
    endif()
    target_compile_definitions(ai4-v3-encode PRIVATE GGML_USE_CUDA)
    # CMAKE_CUDA_ARCHITECTURES is set in ggml-cuda's directory scope only; without an explicit value this target has
    # an empty CUDA_ARCHITECTURES when the build does not pass one on the command line (Windows CI configure error)
    if (TARGET ggml-cuda)
        get_target_property(AI4_V3_ENC_ARCHS ggml-cuda CUDA_ARCHITECTURES)
        if (AI4_V3_ENC_ARCHS)
            set_target_properties(ai4-v3-encode PROPERTIES CUDA_ARCHITECTURES "${AI4_V3_ENC_ARCHS}")
        endif()
    endif()
    set_target_properties(ai4-v3-encode PROPERTIES
        CUDA_SEPARABLE_COMPILATION OFF
        CUDA_STANDARD 17
    )
    if (OpenMP_CXX_FOUND AND OpenMP_CXX_FLAGS)
        target_compile_options(ai4-v3-encode PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${OpenMP_CXX_FLAGS}>
        )
    endif()
endif()
target_include_directories(ai4-v3-encode PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/ggml/include
    ${PROJECT_SOURCE_DIR}/ggml/src
)
target_compile_features(ai4-v3-encode PRIVATE cxx_std_17)

# Stage-timing + byte-compare harness for the GPU encoder (reads slices out of a GGUF, synthetic seeded Hessian)
if (GGML_CUDA)
    add_executable(ai4-v3-slice-bench ai4_v3_slice_bench.cpp ai4_v3_encode_cpu.cpp ait5v_encode_cpu.cpp aitvl_encode_cpu.cpp ai4_v3_encode.cu ait5v_encode.cu aitvl_encode.cu ../amp-quant/amp_cal_format.cpp ../amp-quant/amp_hessdown.cpp)
    target_link_libraries(ai4-v3-slice-bench PRIVATE ggml-base CUDA::cudart CUDA::cublas)
    if (TARGET CUDA::cusolver)
        target_link_libraries(ai4-v3-slice-bench PRIVATE CUDA::cusolver)
        target_compile_definitions(ai4-v3-slice-bench PRIVATE AMP_HAVE_CUSOLVER=1)
    endif()
    if (OpenMP_CXX_FOUND)
        target_link_libraries(ai4-v3-slice-bench PRIVATE OpenMP::OpenMP_CXX)
        if (OpenMP_CXX_FLAGS)
            target_compile_options(ai4-v3-slice-bench PRIVATE
                $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${OpenMP_CXX_FLAGS}>
            )
        endif()
    endif()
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

    if (BUILD_TESTING)
        add_executable(test-aitvl-closure
            test_aitvl_closure.cu
            ai4_v3_encode_cpu.cpp
            ait5v_encode_cpu.cpp
            aitvl_encode_cpu.cpp
            aitvl_encode.cu
        )
        target_link_libraries(test-aitvl-closure PRIVATE ggml-base CUDA::cudart CUDA::cublas)
        if (TARGET CUDA::cusolver)
            target_link_libraries(test-aitvl-closure PRIVATE CUDA::cusolver)
            target_compile_definitions(test-aitvl-closure PRIVATE AMP_HAVE_CUSOLVER=1)
        endif()
        if (OpenMP_CXX_FOUND)
            target_link_libraries(test-aitvl-closure PRIVATE OpenMP::OpenMP_CXX)
            if (OpenMP_CXX_FLAGS)
                target_compile_options(test-aitvl-closure PRIVATE
                    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${OpenMP_CXX_FLAGS}>
                )
            endif()
        endif()
        target_compile_definitions(test-aitvl-closure PRIVATE GGML_USE_CUDA)
        if (AI4_V3_ENC_ARCHS)
            set_target_properties(test-aitvl-closure PROPERTIES CUDA_ARCHITECTURES "${AI4_V3_ENC_ARCHS}")
        endif()
        set_target_properties(test-aitvl-closure PROPERTIES CUDA_SEPARABLE_COMPILATION OFF CUDA_STANDARD 17)
        target_include_directories(test-aitvl-closure PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${PROJECT_SOURCE_DIR}/ggml/include
            ${PROJECT_SOURCE_DIR}/ggml/src
        )
        target_compile_features(test-aitvl-closure PRIVATE cxx_std_17)
    endif()
endif()
