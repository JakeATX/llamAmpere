if (NOT GGML_BACKEND_DL)
set(TARGET_CPU test-ai8h-cpu)
add_executable(${TARGET_CPU}
    verify_ai8h_cpu.cpp
)
target_link_libraries(${TARGET_CPU} PRIVATE ggml-base ggml-cpu Threads::Threads)
target_include_directories(${TARGET_CPU} PRIVATE
    ${CMAKE_SOURCE_DIR}/ggml/include
    ${CMAKE_SOURCE_DIR}/ggml/src
)
target_compile_features(${TARGET_CPU} PRIVATE cxx_std_17)
endif()

if (GGML_CUDA AND NOT GGML_BACKEND_DL)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)

    set(TARGET bench-ai8h)
    add_executable(${TARGET}
        bench_ai8h.cpp
        bwref_flush.cu
    )
    target_link_libraries(${TARGET} PRIVATE ggml ggml-cuda ggml-cpu CUDA::cudart Threads::Threads)
    target_include_directories(${TARGET} PRIVATE
        ${CMAKE_SOURCE_DIR}/ggml/include
        ${CMAKE_SOURCE_DIR}/ggml/src
    )
    target_compile_features(${TARGET} PRIVATE cxx_std_17)
    set_target_properties(${TARGET} PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
    )
endif()
