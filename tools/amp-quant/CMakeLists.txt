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
    amp_cal_engine.cpp
    amp_fold.cpp
    amp_mckp_alloc.cpp
    amp_m5_tiers.cpp
    amp_m5_alloc.cpp
    amp_yaqa.cpp
    amp_kl_polish.cpp
    amp_tui.cpp
    ${PROJECT_SOURCE_DIR}/tools/ai4-v3-encode/ai4_v3_encode_cpu.cpp
)

if (GGML_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    list(APPEND AMP_QUANT_CORE_SRCS
        amp_cal_cuda.cu
        amp_yaqa_cuda.cu
        ${PROJECT_SOURCE_DIR}/tools/ai4-v3-encode/ai4_v3_encode.cu
    )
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

add_executable(test-amp-quant test_amp_quant.cpp)
target_link_libraries(test-amp-quant PRIVATE amp-quant-core)
target_compile_features(test-amp-quant PRIVATE cxx_std_17)
if (BUILD_TESTING)
    add_test(NAME test-amp-quant-cpu COMMAND test-amp-quant --cpu-only)
endif()

# [ENCFIX-B] guards for missing / degraded evidence in the encoder (CPU tests; needs llama-m5-plan, llama-m5-scan, llama-amp-quantize in the same dir)
add_executable(test-encfix-b test_encfix_b.cpp)
target_link_libraries(test-encfix-b PRIVATE amp-quant-core)
target_compile_features(test-encfix-b PRIVATE cxx_std_17)
add_dependencies(test-encfix-b llama-amp-quantize llama-m5-plan llama-m5-scan)
if (BUILD_TESTING)
    add_test(NAME test-encfix-b COMMAND test-encfix-b)
endif()

# ENCFIX-A guards (calibration coverage, gate mass, ranking evidence, ...): CPU only, separate file so sibling lanes do not collide
add_executable(test-encfix-a test_encfix_a.cpp)
target_link_libraries(test-encfix-a PRIVATE amp-quant-core)
target_compile_features(test-encfix-a PRIVATE cxx_std_17)
if (BUILD_TESTING)
    add_test(NAME test-encfix-a COMMAND test-encfix-a)
endif()

# [M5-ENC] NemoChonk per-expert plan + native-file scan (UNCOMPILED until the coordinator arranges a build)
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

# [ENCFIX-C] model-free encoder guard tests (header-only helpers in amp_encfix_c.h)
add_executable(test-encfix-c test_encfix_c.cpp)
target_link_libraries(test-encfix-c PRIVATE amp-quant-core)
target_compile_features(test-encfix-c PRIVATE cxx_std_17)
add_dependencies(test-encfix-a llama-m5-plan llama-amp-quantize)   # ENCFIX-A: the planner CLI tests run it next to the test binary
