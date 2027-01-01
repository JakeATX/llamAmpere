cmake_minimum_required(VERSION 3.18)

if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    if (NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES "80;86;89")
    endif()
    project(amp_tape_hc LANGUAGES CXX CUDA)
else()
    if (NOT CMAKE_CUDA_ARCHITECTURES AND TARGET ggml-cuda)
        get_target_property(AMP_TAPE_HC_CUDA_ARCHS ggml-cuda CUDA_ARCHITECTURES)
        if (AMP_TAPE_HC_CUDA_ARCHS)
            set(CMAKE_CUDA_ARCHITECTURES "${AMP_TAPE_HC_CUDA_ARCHS}")
        endif()
    endif()
    enable_language(CUDA)
endif()

find_package(CUDAToolkit REQUIRED)

if (CMAKE_CUDA_ARCHITECTURES)
    set(AMP_TAPE_HC_CUDA_ARCHS "${CMAKE_CUDA_ARCHITECTURES}")
elseif (TARGET ggml-cuda)
    get_target_property(AMP_TAPE_HC_CUDA_ARCHS ggml-cuda CUDA_ARCHITECTURES)
endif()
if (NOT AMP_TAPE_HC_CUDA_ARCHS)
    set(AMP_TAPE_HC_CUDA_ARCHS "80-real;86-real;89-real")
endif()

add_library(amp_tape_hc STATIC
    hc_bwd.cu
)
target_include_directories(amp_tape_hc PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(amp_tape_hc PUBLIC CUDA::cudart)
target_compile_features(amp_tape_hc PUBLIC cxx_std_17)
set_target_properties(amp_tape_hc PROPERTIES
    CUDA_ARCHITECTURES "${AMP_TAPE_HC_CUDA_ARCHS}"
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
)

if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    target_compile_options(amp_tape_hc PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>
    )
endif()

if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR OR BUILD_TESTING)
    add_executable(test_hc
        test_hc.cu
    )
    target_link_libraries(test_hc PRIVATE amp_tape_hc CUDA::cudart)
    target_compile_features(test_hc PRIVATE cxx_std_17)
    set_target_properties(test_hc PROPERTIES
        CUDA_ARCHITECTURES "${AMP_TAPE_HC_CUDA_ARCHS}"
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
    )
    if (BUILD_TESTING OR CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
        enable_testing()
        add_test(NAME test_hc COMMAND test_hc)
    endif()
endif()
