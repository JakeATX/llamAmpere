if (NOT CMAKE_CUDA_ARCHITECTURES AND TARGET ggml-cuda)
    get_target_property(AI65NL_CUDA_ARCHS ggml-cuda CUDA_ARCHITECTURES)
    if (AI65NL_CUDA_ARCHS)
        set(CMAKE_CUDA_ARCHITECTURES "${AI65NL_CUDA_ARCHS}")
    endif()
endif()
enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)

set(TARGET bench-ai65nl)

add_executable(${TARGET}
    bench_ai65nl.cpp
    bwref_flush.cu
)

target_link_libraries(${TARGET} PRIVATE ggml ggml-cuda CUDA::cudart Threads::Threads)
target_include_directories(${TARGET} PRIVATE
    ${CMAKE_SOURCE_DIR}/ggml/include
    ${CMAKE_SOURCE_DIR}/ggml/src
    ${CMAKE_SOURCE_DIR}/ggml/src/ggml-cuda
)
target_compile_features(${TARGET} PRIVATE cxx_std_17)
if (TARGET ggml-cuda)
    get_target_property(AI65NL_CUDA_ARCHS ggml-cuda CUDA_ARCHITECTURES)
    if (AI65NL_CUDA_ARCHS)
        set_target_properties(${TARGET} PROPERTIES CUDA_ARCHITECTURES "${AI65NL_CUDA_ARCHS}")
    endif()
endif()
set_target_properties(${TARGET} PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
)
