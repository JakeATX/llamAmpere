# llamAmpere Native C++/CUDA Open-Source Quantizer & Calibrator (Zero Python / Zero PyTorch)
# Targets:
#   - amp-quant-core     : shared static lib (.ampcal, graph inspector, folding, MCKP allocator, calibration, ai4-v3 encoder)
#   - llama-amp-cal      : standalone native C++/CUDA Hessian + graph topology + sensitivity calibrator
#   - llama-amp-quantize : one-command & two-command native C++/CUDA AmpInt+ quantizer
#   - test-amp-quant     : CPU + CUDA unit, guardrail, folding & end-to-end parity self-test suite

set(AMP_QUANT_CORE_SRCS
    amp_cal_format.cpp
    amp_cal_preset.cpp
    amp_graph_inspect.cpp
    amp_default_calib.cpp
    amp_depth_sched.cpp
    amp_cal_engine.cpp
    amp_cal_ckpt.cpp
    amp_hessdown.cpp
    amp_fold.cpp
    amp_mckp_alloc.cpp
    amp_global_alloc.cpp
    amp_floor_meter.cpp
    amp_hilo.cpp
    amp_m5_tiers.cpp
    amp_m5_alloc.cpp
    amp_dkl_alloc.cpp
    amp_yaqa.cpp
    amp_kl_polish.cpp
    amp_tmask.cpp
    amp_tui.cpp
    amp_multigpu.cpp
    ${PROJECT_SOURCE_DIR}/tools/ai4-v3-encode/ai4_v3_encode_cpu.cpp
    ${PROJECT_SOURCE_DIR}/tools/ai4-v3-encode/ait5v_encode_cpu.cpp
    ${PROJECT_SOURCE_DIR}/tools/ai4-v3-encode/aitvl_encode_cpu.cpp
)

if (GGML_CUDA)
    if (NOT CMAKE_CUDA_ARCHITECTURES AND TARGET ggml-cuda)
        get_target_property(AMP_QUANT_CUDA_ARCHS ggml-cuda CUDA_ARCHITECTURES)
        if (AMP_QUANT_CUDA_ARCHS)
            set(CMAKE_CUDA_ARCHITECTURES "${AMP_QUANT_CUDA_ARCHS}")
        endif()
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    list(APPEND AMP_QUANT_CORE_SRCS
        amp_cal_cuda.cu
        amp_yaqa_cuda.cu
        amp_polish_elem_cuda.cu
        amp_aif175_cuda.cu
        s4g64_gptq_cuda.cu
        ${PROJECT_SOURCE_DIR}/tools/ai4-v3-encode/ai4_v3_encode.cu
        ${PROJECT_SOURCE_DIR}/tools/ai4-v3-encode/ait5v_encode.cu
        ${PROJECT_SOURCE_DIR}/tools/ai4-v3-encode/aitvl_encode.cu
    )
    if (GGML_OPENMP)
        find_package(OpenMP COMPONENTS CXX)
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
include(${CMAKE_CURRENT_SOURCE_DIR}/amp_tape_deps.cmake)
find_package(OpenMP COMPONENTS CXX)
if (OpenMP_CXX_FOUND)
    target_link_libraries(amp-quant-core PUBLIC OpenMP::OpenMP_CXX)
    if (GGML_CUDA AND OpenMP_CXX_FLAGS)
        target_compile_options(amp-quant-core PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${OpenMP_CXX_FLAGS}>
        )
    endif()
endif()

if (GGML_CUDA)
    target_link_libraries(amp-quant-core PUBLIC CUDA::cudart CUDA::cublas)
    if (TARGET CUDA::cusolver)
        target_link_libraries(amp-quant-core PUBLIC CUDA::cusolver)
        target_compile_definitions(amp-quant-core PUBLIC AMP_HAVE_CUSOLVER=1)
    endif()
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
target_link_libraries(llama-amp-quantize PRIVATE amp-quant-core enc-lanes)
target_compile_definitions(llama-amp-quantize PRIVATE
    AITVL_ENCODER_REVISION_DECLARED
    AI4_V3_FORMAT_SUPPORTS_SINK_DECLARED
)
target_compile_features(llama-amp-quantize PRIVATE cxx_std_17)
if (LLAMA_TOOLS_INSTALL)
    install(TARGETS llama-amp-quantize RUNTIME)
endif()

add_executable(llama-kl-polish llama_kl_polish_main.cpp)
target_link_libraries(llama-kl-polish PRIVATE amp-quant-core)
target_compile_features(llama-kl-polish PRIVATE cxx_std_17)
if (LLAMA_TOOLS_INSTALL)
    install(TARGETS llama-kl-polish RUNTIME)
endif()

if (GGML_CUDA)
    add_executable(llama-s4g64-quantize llama_s4g64_quantize_main.cpp)
    target_link_libraries(llama-s4g64-quantize PRIVATE amp-quant-core)
    target_compile_features(llama-s4g64-quantize PRIVATE cxx_std_17)
    if (LLAMA_TOOLS_INSTALL)
        install(TARGETS llama-s4g64-quantize RUNTIME)
    endif()

    add_executable(bench-ait5v bench_ait5v.cu)
    target_link_libraries(bench-ait5v PRIVATE amp-quant-core CUDA::cudart)
    target_compile_features(bench-ait5v PRIVATE cxx_std_17)
    if (AMP_QUANT_CUDA_ARCHS)
        set_target_properties(bench-ait5v PROPERTIES CUDA_ARCHITECTURES "${AMP_QUANT_CUDA_ARCHS}")
    endif()
    set_target_properties(bench-ait5v PROPERTIES CUDA_SEPARABLE_COMPILATION OFF CUDA_STANDARD 17)
    add_executable(bench-ampint-hilo bench_ampint_hilo.cu)
    target_link_libraries(bench-ampint-hilo PRIVATE amp-quant-core CUDA::cudart)
    target_compile_features(bench-ampint-hilo PRIVATE cxx_std_17)
    if (AMP_QUANT_CUDA_ARCHS)
        set_target_properties(bench-ampint-hilo PROPERTIES CUDA_ARCHITECTURES "${AMP_QUANT_CUDA_ARCHS}")
    endif()
    set_target_properties(bench-ampint-hilo PROPERTIES CUDA_SEPARABLE_COMPILATION OFF CUDA_STANDARD 17)

    add_executable(bench-ait4v bench_ait4v.cu)
    target_link_libraries(bench-ait4v PRIVATE amp-quant-core CUDA::cudart)
    target_compile_features(bench-ait4v PRIVATE cxx_std_17)
    if (AMP_QUANT_CUDA_ARCHS)
        set_target_properties(bench-ait4v PROPERTIES CUDA_ARCHITECTURES "${AMP_QUANT_CUDA_ARCHS}")
    endif()
    set_target_properties(bench-ait4v PROPERTIES CUDA_SEPARABLE_COMPILATION OFF CUDA_STANDARD 17)

    add_executable(bench-aitvl bench_aitvl.cu)
    target_link_libraries(bench-aitvl PRIVATE amp-quant-core CUDA::cudart)
    target_compile_features(bench-aitvl PRIVATE cxx_std_17)
    if (AMP_QUANT_CUDA_ARCHS)
        set_target_properties(bench-aitvl PROPERTIES CUDA_ARCHITECTURES "${AMP_QUANT_CUDA_ARCHS}")
    endif()
    set_target_properties(bench-aitvl PROPERTIES CUDA_SEPARABLE_COMPILATION OFF CUDA_STANDARD 17)
endif()

add_executable(llama-amp-floor-meter llama_amp_floor_meter_main.cpp)
target_link_libraries(llama-amp-floor-meter PRIVATE amp-quant-core)
target_compile_features(llama-amp-floor-meter PRIVATE cxx_std_17)
if (LLAMA_TOOLS_INSTALL)
    install(TARGETS llama-amp-floor-meter RUNTIME)
endif()

# [HEADTIERS] Fast native C++/CUDA frequency-tiered output head splitter (supports scalar + AIT4_U2_512 / AIF175_U2 slab tiers)
add_executable(llama-head-tiers-split llama_head_tiers_split_main.cpp)
target_link_libraries(llama-head-tiers-split PRIVATE amp-quant-core)
target_compile_features(llama-head-tiers-split PRIVATE cxx_std_17)
if (LLAMA_TOOLS_INSTALL)
    install(TARGETS llama-head-tiers-split RUNTIME)
endif()

add_executable(test-amp-quant test_amp_quant.cpp)
target_link_libraries(test-amp-quant PRIVATE amp-quant-core)
target_compile_features(test-amp-quant PRIVATE cxx_std_17)
if (BUILD_TESTING)
    add_test(NAME test-amp-quant-cpu COMMAND test-amp-quant --cpu-only)
    set_tests_properties(test-amp-quant-cpu PROPERTIES TIMEOUT 5400)
endif()

# Evidence-guard self-tests (CPU; invokes llama-m5-plan, llama-m5-scan, llama-amp-quantize)
add_executable(test-encfix-b test_encfix_b.cpp)
target_link_libraries(test-encfix-b PRIVATE amp-quant-core)
target_compile_features(test-encfix-b PRIVATE cxx_std_17)
add_dependencies(test-encfix-b llama-amp-quantize llama-m5-plan llama-m5-scan)
if (BUILD_TESTING)
    add_test(NAME test-encfix-b COMMAND test-encfix-b)
    set_tests_properties(test-encfix-b PROPERTIES TIMEOUT 1800)
endif()

# Calibration coverage, gate mass, and ranking-evidence guards (CPU)
add_executable(test-encfix-a test_encfix_a.cpp)
target_link_libraries(test-encfix-a PRIVATE amp-quant-core)
target_compile_features(test-encfix-a PRIVATE cxx_std_17)
if (BUILD_TESTING)
    add_test(NAME test-encfix-a COMMAND test-encfix-a)
endif()

# Masked agent-session corpus inspector / kld-depth agent-mask exporter (vocab-only, no weights)
add_executable(llama-amp-tmask llama_amp_tmask_main.cpp)
target_link_libraries(llama-amp-tmask PRIVATE amp-quant-core)
target_compile_features(llama-amp-tmask PRIVATE cxx_std_17)
if (LLAMA_TOOLS_INSTALL)
    install(TARGETS llama-amp-tmask RUNTIME)
endif()

# NemoChonk per-expert plan + native-file scan tools
add_executable(llama-m5-plan llama_m5_plan_main.cpp)
target_link_libraries(llama-m5-plan PRIVATE amp-quant-core)
target_compile_features(llama-m5-plan PRIVATE cxx_std_17)
add_executable(llama-m5-scan llama_m5_scan_main.cpp)
target_link_libraries(llama-m5-scan PRIVATE amp-quant-core)
target_compile_features(llama-m5-scan PRIVATE cxx_std_17)
if (LLAMA_TOOLS_INSTALL)
    install(TARGETS llama-m5-plan llama-m5-scan RUNTIME)
endif()

# End-to-end M5 tests invoke these executables next to test-amp-quant
add_dependencies(test-amp-quant llama-amp-quantize llama-m5-plan llama-m5-scan)

# Model-free encoder guard tests (header-only helpers in amp_encfix_c.h)
add_executable(test-encfix-c test_encfix_c.cpp)
target_link_libraries(test-encfix-c PRIVATE amp-quant-core)
target_compile_features(test-encfix-c PRIVATE cxx_std_17)
if (BUILD_TESTING)
    add_test(NAME test-encfix-c COMMAND test-encfix-c)
endif()
add_dependencies(test-encfix-a llama-m5-plan llama-amp-quantize)

# Encoder allocation, graph bottleneck, ranking, PCIe cost & format policy tests
add_executable(test-enc-v2 test_enc_v2.cpp)
target_link_libraries(test-enc-v2 PRIVATE amp-quant-core)
target_compile_features(test-enc-v2 PRIVATE cxx_std_17)
add_dependencies(test-enc-v2 llama-amp-quantize llama-m5-plan)
if (BUILD_TESTING)
    add_test(NAME test-enc-v2 COMMAND test-enc-v2)
endif()

# Calibration checkpoint / resume self-tests (CPU only)
add_executable(test-cal-ckpt test_cal_ckpt.cpp)
target_link_libraries(test-cal-ckpt PRIVATE amp-quant-core)
target_compile_features(test-cal-ckpt PRIVATE cxx_std_17)
if (BUILD_TESTING)
    add_test(NAME test-cal-ckpt COMMAND test-cal-ckpt)
endif()

# v0.9.6.5 Cal/Polish/Diagnostics unit & GPU FP64 accumulator parity tests
add_executable(test-v0965-cal-polish test_v0965_cal_polish.cpp)
target_link_libraries(test-v0965-cal-polish PRIVATE amp-quant-core)
target_compile_features(test-v0965-cal-polish PRIVATE cxx_std_17)
if (BUILD_TESTING)
    add_test(NAME test-v0965-cal-polish COMMAND test-v0965-cal-polish)
endif()

# Integration hook for P4: register test_polish_ulp.cpp automatically once P4 merges
# (guarded with NOT TARGET so merging a branch that already registered it won't conflict).
if (NOT TARGET test-polish-ulp AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_polish_ulp.cpp")
    add_executable(test-polish-ulp test_polish_ulp.cpp)
    target_link_libraries(test-polish-ulp PRIVATE amp-quant-core)
    target_compile_features(test-polish-ulp PRIVATE cxx_std_17)
    if (BUILD_TESTING)
        add_test(NAME test-polish-ulp COMMAND test-polish-ulp)
    endif()
endif()

if (NOT TARGET test-polish-outer AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_polish_outer.cpp")
    add_executable(test-polish-outer test_polish_outer.cpp)
    target_link_libraries(test-polish-outer PRIVATE amp-quant-core)
    target_compile_features(test-polish-outer PRIVATE cxx_std_17)
    if (BUILD_TESTING)
        add_test(NAME test-polish-outer COMMAND test-polish-outer)
    endif()
endif()

if (NOT TARGET test-s12-batched AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_s12_batched.cpp")
    add_executable(test-s12-batched test_s12_batched.cpp)
    target_link_libraries(test-s12-batched PRIVATE amp-quant-core)
    target_compile_features(test-s12-batched PRIVATE cxx_std_17)
    if (BUILD_TESTING)
        add_test(NAME test-s12-batched COMMAND test-s12-batched)
    endif()
endif()

# High-confidence tail-flip (p >= 0.90) polish, hit-normalized MoE LR & dual-slice guard unit tests
add_executable(test-polish-tail test_polish_tail.cpp)
target_link_libraries(test-polish-tail PRIVATE amp-quant-core)
target_compile_features(test-polish-tail PRIVATE cxx_std_17)
if (BUILD_TESTING)
    add_test(NAME test-polish-tail COMMAND test-polish-tail)
endif()
# [HESSDOWN] full per-expert Hessians for the top cold ffn_down_exps experts: ranking tool + CPU tests
add_executable(llama-hessdown-rank llama_hessdown_rank_main.cpp)
target_link_libraries(llama-hessdown-rank PRIVATE amp-quant-core)
target_compile_features(llama-hessdown-rank PRIVATE cxx_std_17)
if (LLAMA_TOOLS_INSTALL)
    install(TARGETS llama-hessdown-rank RUNTIME)
endif()

# Degrade-One Delta-KL (dKL / dBytes) bit-allocator CLI + CPU unit tests
add_executable(llama-amp-dkl llama_amp_dkl_main.cpp)
target_link_libraries(llama-amp-dkl PRIVATE amp-quant-core)
target_compile_features(llama-amp-dkl PRIVATE cxx_std_17)
if (LLAMA_TOOLS_INSTALL)
    install(TARGETS llama-amp-dkl RUNTIME)
endif()
add_executable(test-dkl-alloc test_dkl_alloc.cpp)
target_link_libraries(test-dkl-alloc PRIVATE amp-quant-core)
target_compile_features(test-dkl-alloc PRIVATE cxx_std_17)
if (BUILD_TESTING)
    add_test(NAME test-dkl-alloc COMMAND test-dkl-alloc)
endif()

# Flip-aware calibration & margin-draw allocator CPU self-tests
add_executable(test-flip-aware-cal test_flip_aware_cal.cpp)
target_link_libraries(test-flip-aware-cal PRIVATE amp-quant-core)
target_compile_features(test-flip-aware-cal PRIVATE cxx_std_17)
if (BUILD_TESTING)
    add_test(NAME test-flip-aware-cal COMMAND test-flip-aware-cal)
endif()

# Multi-GPU encode orchestration: GPU selection, LPT sharding, child argv, process runner (CPU only; re-runs itself as mock workers)
add_executable(test-amp-multigpu test_amp_multigpu.cpp)
target_link_libraries(test-amp-multigpu PRIVATE amp-quant-core)
target_compile_features(test-amp-multigpu PRIVATE cxx_std_17)
add_dependencies(test-amp-multigpu llama-amp-quantize)
if (BUILD_TESTING)
    add_test(NAME test-amp-multigpu COMMAND test-amp-multigpu)
endif()

# Always-active bottleneck protection pins & override unit tests (CPU)
add_executable(test-mckp-pins test_mckp_pins.cpp)
target_link_libraries(test-mckp-pins PRIVATE amp-quant-core)
target_compile_features(test-mckp-pins PRIVATE cxx_std_17)
if (BUILD_TESTING)
    add_test(NAME test-mckp-pins COMMAND test-mckp-pins)
endif()

add_executable(test-hessdown test_hessdown.cpp)
add_dependencies(test-hessdown llama-amp-quantize llama-m5-plan llama-m5-scan)
target_link_libraries(test-hessdown PRIVATE amp-quant-core)
target_compile_features(test-hessdown PRIVATE cxx_std_17)
if (BUILD_TESTING)
    add_test(NAME test-hessdown COMMAND test-hessdown)
    # ~16 min on a 4-core Linux runner and slower on Windows: above the 1500 s ctest default
    set_tests_properties(test-hessdown PROPERTIES TIMEOUT 3600)
endif()
