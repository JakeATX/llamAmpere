cmake_minimum_required(VERSION 3.18)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES "80;86;89")
    endif()
    project(amp_tape_misc LANGUAGES CXX CUDA)
    enable_testing()
else()
    if(NOT CMAKE_CUDA_ARCHITECTURES AND TARGET ggml-cuda)
        get_target_property(AMP_TAPE_MISC_CUDA_ARCHS ggml-cuda CUDA_ARCHITECTURES)
        if(AMP_TAPE_MISC_CUDA_ARCHS)
            set(CMAKE_CUDA_ARCHITECTURES "${AMP_TAPE_MISC_CUDA_ARCHS}")
        endif()
    endif()
    enable_language(CUDA)
endif()

find_package(CUDAToolkit REQUIRED)

if(CMAKE_CUDA_ARCHITECTURES)
    set(AMP_TAPE_MISC_CUDA_ARCHS "${CMAKE_CUDA_ARCHITECTURES}")
elseif(TARGET ggml-cuda)
    get_target_property(AMP_TAPE_MISC_CUDA_ARCHS ggml-cuda CUDA_ARCHITECTURES)
endif()
if(NOT AMP_TAPE_MISC_CUDA_ARCHS)
    set(AMP_TAPE_MISC_CUDA_ARCHS "80-real;86-real;89-real")
endif()

add_library(amp-tape-misc STATIC
    rowdot.cu
    misc_bwd.cu
)

target_include_directories(amp-tape-misc PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(amp-tape-misc PUBLIC CUDA::cudart CUDA::cublas)
target_compile_features(amp-tape-misc PUBLIC cxx_std_17)
set_target_properties(amp-tape-misc PROPERTIES
    CUDA_ARCHITECTURES "${AMP_TAPE_MISC_CUDA_ARCHS}"
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR OR BUILD_TESTING)
    add_executable(test-amp-tape-misc
        test_misc.cu
    )
    target_link_libraries(test-amp-tape-misc PRIVATE amp-tape-misc CUDA::cudart CUDA::cublas)
    target_compile_features(test-amp-tape-misc PRIVATE cxx_std_17)
    set_target_properties(test-amp-tape-misc PROPERTIES
        CUDA_ARCHITECTURES "${AMP_TAPE_MISC_CUDA_ARCHS}"
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
    )
    add_test(NAME amp-tape-misc COMMAND test-amp-tape-misc)
endif()
