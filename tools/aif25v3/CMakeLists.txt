# Standalone CPU verification and RTX 3090 L2-flushed benchmark suite for GGML_TYPE_AIF25_V3 / AIF25_V3_128

set(TARGET_CPU test-aif25v3-cpu)
add_executable(${TARGET_CPU}
    test_aif25v3_cpu.cpp
)
target_link_libraries(${TARGET_CPU} PRIVATE ggml-base ggml-cpu Threads::Threads)
target_include_directories(${TARGET_CPU} PRIVATE
    ${CMAKE_SOURCE_DIR}/ggml/include
    ${CMAKE_SOURCE_DIR}/ggml/src
    ${CMAKE_SOURCE_DIR}/ggml/src/ggml-cpu
)
target_compile_features(${TARGET_CPU} PRIVATE cxx_std_17)

if (GGML_CUDA AND NOT GGML_BACKEND_DL)
    if (NOT CMAKE_CUDA_ARCHITECTURES AND TARGET ggml-cuda)
        get_target_property(AIF25V3_CUDA_ARCHS ggml-cuda CUDA_ARCHITECTURES)
        if (AIF25V3_CUDA_ARCHS)
            set(CMAKE_CUDA_ARCHITECTURES "${AIF25V3_CUDA_ARCHS}")
        endif()
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)

    set(TARGET bench-aif25v3)
    add_executable(${TARGET}
        bench_aif25v3.cpp
        bwref_flush.cu
    )
    # ggml-cuda/aif25v3.cuh includes common.cuh, which needs the CUDA compiler
    set_source_files_properties(bench_aif25v3.cpp PROPERTIES LANGUAGE CUDA)
    target_link_libraries(${TARGET} PRIVATE ggml ggml-cuda ggml-cpu CUDA::cudart Threads::Threads)
    target_include_directories(${TARGET} PRIVATE
        ${CMAKE_SOURCE_DIR}/ggml/include
        ${CMAKE_SOURCE_DIR}/ggml/src
        ${CMAKE_SOURCE_DIR}/ggml/src/ggml-cpu
        ${CMAKE_SOURCE_DIR}/ggml/src/ggml-cuda
    )
    target_compile_features(${TARGET} PRIVATE cxx_std_17)
    if (TARGET ggml-cuda)
        get_target_property(AIF25V3_CUDA_ARCHS ggml-cuda CUDA_ARCHITECTURES)
        if (AIF25V3_CUDA_ARCHS)
            set_target_properties(${TARGET} PROPERTIES CUDA_ARCHITECTURES "${AIF25V3_CUDA_ARCHS}")
        endif()
    endif()
    set_target_properties(${TARGET} PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
    )
endif()
