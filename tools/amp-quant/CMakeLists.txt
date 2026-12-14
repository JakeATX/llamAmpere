# llamAmpere Native C++/CUDA Open-Source Quantizer & Calibrator (Zero Python / Zero PyTorch)
# Targets:
#   - amp-quant-core     : shared static lib (.ampcal, graph inspector, folding, MCKP allocator, calibration, ai4-v3 encoder)
#   - llama-amp-cal      : standalone native C++/CUDA Hessian + graph topology + sensitivity calibrator
#   - llama-amp-quantize : one-command & two-command native C++/CUDA AmpInt+ quantizer
#   - test-amp-quant     : CPU + CUDA unit, guardrail, folding & end-to-end parity self-test suite

set(AMP_QUANT_CORE_SRCS
    amp_cal_format.cpp
    amp_graph_inspect.cpp
    amp_default_calib.cpp
    amp_depth_sched.cpp
    amp_cal_engine.cpp
    amp_fold.cpp
    amp_mckp_alloc.cpp
    amp_m5_tiers.cpp
    amp_m5_alloc.cpp
    amp_yaqa.cpp
    amp_kl_polish.cpp
    amp_tmask.cpp
    amp_tui.cpp
    ${PROJECT_SOURCE_DIR}/tools/ai4-v3-encode/ai4_v3_encode_cpu.cpp
)

if (GGML_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    list(APPEND AMP_QUANT_CORE_SRCS
        amp_cal_cuda.cu
        amp_yaqa_cuda.cu
        s4g64_gptq_cuda.cu
        ${PROJECT_SOURCE_DIR}/tools/ai4-v3-encode/ai4_v3_encode.cu
    )
    if (GGML_OPENMP)
        find_package(OpenMP)
        if (OpenMP_CXX_FOUND)
            set_source_files_properties(s4g64_gptq_cuda.cu PROPERTIES
                COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${OpenMP_CXX_FLAGS}>"
            )
        endif()
    endif()
endif()

add_library(amp-quant-core STATIC ${AMP_QUANT_CORE_SRCS})
target_include_directories(amp-quant-core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/tools/ai4-v3-encode
    ${PROJECT_SOURCE_DIR}/tools/perplexity
    ${PROJECT_SOURCE_DIR}/ggml/include
    ${PROJECT_SOURCE_DIR}/ggml/src
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/common
)
target_link_libraries(amp-quant-core PUBLIC llama-common llama ggml ggml-base Threads::Threads)
target_compile_features(amp-quant-core PUBLIC cxx_std_17)
find_package(OpenMP)
if (OpenMP_CXX_FOUND)
    target_link_libraries(amp-quant-core PUBLIC OpenMP::OpenMP_CXX)
endif()

if (GGML_CUDA)
    target_link_libraries(amp-quant-core PUBLIC CUDA::cudart CUDA::cublas)
    if (GGML_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(amp-quant-core PUBLIC OpenMP::OpenMP_CXX)
    endif()
    target_compile_definitions(amp-quant-core PUBLIC GGML_USE_CUDA)
    if (TARGET ggml-cuda)
        get_target_property(AMP_QUANT_CUDA_ARCHS ggml-cuda CUDA_ARCHITECTURES)
        if (AMP_QUANT_CUDA_ARCHS)
            set_target_properties(amp-quant-core PROPERTIES CUDA_ARCHITECTURES "${AMP_QUANT_CUDA_ARCHS}")
        endif()
    endif()
    set_target_properties(amp-quant-core PROPERTIES
        CUDA_SEPARABLE_COMPILATION OFF
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
    )
endif()

add_executable(llama-amp-cal llama_amp_cal_main.cpp)
target_link_libraries(llama-amp-cal PRIVATE amp-quant-core)
target_compile_features(llama-amp-cal PRIVATE cxx_std_17)
if (LLAMA_TOOLS_INSTALL)
    install(TARGETS llama-amp-cal RUNTIME)
endif()

add_executable(llama-amp-quantize llama_amp_quantize_main.cpp)
target_link_libraries(llama-amp-quantize PRIVATE amp-quant-core)
target_compile_features(llama-amp-quantize PRIVATE cxx_std_17)
if (LLAMA_TOOLS_INSTALL)
    install(TARGETS llama-amp-quantize RUNTIME)
endif()

if (GGML_CUDA)
    add_executable(llama-s4g64-quantize llama_s4g64_quantize_main.cpp)
    target_link_libraries(llama-s4g64-quantize PRIVATE amp-quant-core)
    target_compile_features(llama-s4g64-quantize PRIVATE cxx_std_17)
    if (LLAMA_TOOLS_INSTALL)
        install(TARGETS llama-s4g64-quantize RUNTIME)
    endif()
endif()

add_executable(test-amp-quant test_amp_quant.cpp)
target_link_libraries(test-amp-quant PRIVATE amp-quant-core)
target_compile_features(test-amp-quant PRIVATE cxx_std_17)
if (BUILD_TESTING)
    add_test(NAME test-amp-quant-cpu COMMAND test-amp-quant --cpu-only)
endif()

# [M5-ENC] NemoChonk per-expert plan + native-file scan (UNCOMPILED until the coordinator arranges a build)
# EXTREV-MTOKLOSS: masked agent-session corpus inspector / kld-depth agent-mask exporter (vocab-only, no weights)
add_executable(llama-amp-tmask llama_amp_tmask_main.cpp)
target_link_libraries(llama-amp-tmask PRIVATE amp-quant-core)
target_compile_features(llama-amp-tmask PRIVATE cxx_std_17)
if (LLAMA_TOOLS_INSTALL)
    install(TARGETS llama-amp-tmask RUNTIME)
endif()

add_executable(llama-m5-plan llama_m5_plan_main.cpp)
target_link_libraries(llama-m5-plan PRIVATE amp-quant-core)
target_compile_features(llama-m5-plan PRIVATE cxx_std_17)
add_executable(llama-m5-scan llama_m5_scan_main.cpp)
target_link_libraries(llama-m5-scan PRIVATE amp-quant-core)
target_compile_features(llama-m5-scan PRIVATE cxx_std_17)
if (LLAMA_TOOLS_INSTALL)
    install(TARGETS llama-m5-plan llama-m5-scan RUNTIME)
endif()

# the end-to-end M5 tests run these three executables next to test-amp-quant: build them with it
add_dependencies(test-amp-quant llama-amp-quantize llama-m5-plan llama-m5-scan)
