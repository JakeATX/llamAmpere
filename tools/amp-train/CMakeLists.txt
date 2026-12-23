# llamAmpere Direct AI+ GGUF LoRA / QAT Training & Hybrid RAM/VRAM Offload Bridge
# Opt-in via -DLLAMA_AMP_TRAIN=ON (default OFF). Links ONLY ggml-base (never ggml-cuda).

set(AMP_TRAIN_COMMON_SRCS
    amp_train_gguf.cpp
    amp_train_dequant_cpu.cpp
    amp_train_offload.cpp
    amp_train_lora_export.cpp
)

set(AMP_TRAIN_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/ggml/include
    ${PROJECT_SOURCE_DIR}/ggml/src
    ${PROJECT_SOURCE_DIR}/src
)

# 1. Pure CPU shared library (zero CUDA runtime dependency, always loadable on CPU-only hosts).
add_library(amp_train_cpu SHARED ${AMP_TRAIN_COMMON_SRCS})
target_include_directories(amp_train_cpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} PRIVATE ${AMP_TRAIN_INCLUDE_DIRS})
target_link_libraries(amp_train_cpu PRIVATE ggml-base Threads::Threads)
target_compile_features(amp_train_cpu PUBLIC cxx_std_17)
target_compile_definitions(amp_train_cpu PRIVATE AMP_TRAIN_BUILD_DLL)
set_target_properties(amp_train_cpu PROPERTIES
    OUTPUT_NAME "amp_train_cpu"
    POSITION_INDEPENDENT_CODE ON
    BUILD_RPATH "$ORIGIN"
)

# 2. Primary shared library (CUDA-accelerated when GGML_CUDA=ON, CPU-only when GGML_CUDA=OFF).
if (GGML_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    add_library(amp_train SHARED ${AMP_TRAIN_COMMON_SRCS} amp_train_cuda.cu)
    target_include_directories(amp_train PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} PRIVATE ${AMP_TRAIN_INCLUDE_DIRS})
    target_link_libraries(amp_train PRIVATE ggml-base CUDA::cudart CUDA::cublas Threads::Threads)
    target_compile_features(amp_train PUBLIC cxx_std_17)
    target_compile_definitions(amp_train PRIVATE AMP_TRAIN_BUILD_DLL AMP_TRAIN_HAS_CUDA)
    if (CMAKE_CUDA_ARCHITECTURES)
        set(AMP_TRAIN_CUDA_ARCHS "${CMAKE_CUDA_ARCHITECTURES}")
    elseif (TARGET ggml-cuda)
        get_target_property(AMP_TRAIN_CUDA_ARCHS ggml-cuda CUDA_ARCHITECTURES)
    endif()
    if (NOT AMP_TRAIN_CUDA_ARCHS)
        set(AMP_TRAIN_CUDA_ARCHS "80-real;86-real")
    endif()
    set_target_properties(amp_train PROPERTIES
        OUTPUT_NAME "amp_train"
        POSITION_INDEPENDENT_CODE ON
        BUILD_RPATH "$ORIGIN"
        CUDA_ARCHITECTURES "${AMP_TRAIN_CUDA_ARCHS}"
        CUDA_SEPARABLE_COMPILATION OFF
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
    )
else()
    add_library(amp_train SHARED ${AMP_TRAIN_COMMON_SRCS})
    target_include_directories(amp_train PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} PRIVATE ${AMP_TRAIN_INCLUDE_DIRS})
    target_link_libraries(amp_train PRIVATE ggml-base Threads::Threads)
    target_compile_features(amp_train PUBLIC cxx_std_17)
    target_compile_definitions(amp_train PRIVATE AMP_TRAIN_BUILD_DLL)
    set_target_properties(amp_train PROPERTIES
        OUTPUT_NAME "amp_train"
        POSITION_INDEPENDENT_CODE ON
        BUILD_RPATH "$ORIGIN"
    )
endif()

# 3. C++ CPU unit test binary (links amp_train_cpu + ggml-base).
add_executable(test-amp-train test_amp_train.cpp)
target_include_directories(test-amp-train PRIVATE ${AMP_TRAIN_INCLUDE_DIRS})
target_link_libraries(test-amp-train PRIVATE amp_train_cpu ggml-base Threads::Threads)
target_compile_features(test-amp-train PRIVATE cxx_std_17)
set_target_properties(test-amp-train PROPERTIES BUILD_RPATH "$ORIGIN")

if (GGML_CUDA)
    add_executable(test-amp-train-cuda test_amp_train_cuda.cpp)
    target_include_directories(test-amp-train-cuda PRIVATE ${AMP_TRAIN_INCLUDE_DIRS})
    target_link_libraries(test-amp-train-cuda PRIVATE amp_train ggml-base CUDA::cudart Threads::Threads)
    target_compile_features(test-amp-train-cuda PRIVATE cxx_std_17)
    set_target_properties(test-amp-train-cuda PROPERTIES BUILD_RPATH "$ORIGIN")
endif()

if (BUILD_TESTING)
    add_test(NAME test-amp-train-cpu COMMAND test-amp-train)
    option(LLAMA_AMP_TRAIN_CTEST_CUDA "Register CUDA unit test in ctest (off by default to respect GPU queues)" OFF)
    if (GGML_CUDA AND LLAMA_AMP_TRAIN_CTEST_CUDA)
        add_test(NAME test-amp-train-cuda COMMAND test-amp-train-cuda)
        set_tests_properties(test-amp-train-cuda PROPERTIES LABELS "gpu" SKIP_RETURN_CODE 77)
    endif()
endif()
