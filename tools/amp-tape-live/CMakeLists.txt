cmake_minimum_required(VERSION 3.14)

if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(amp_tape_live LANGUAGES CXX)
    include(CTest)
endif()

add_library(amp-tape-live INTERFACE)
target_include_directories(amp-tape-live INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/include
)

if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR OR BUILD_TESTING)
    add_executable(test-amp-tape-live test_liveness.cpp)
    target_link_libraries(test-amp-tape-live PRIVATE amp-tape-live)
    target_compile_features(test-amp-tape-live PRIVATE cxx_std_17)
    if (MSVC)
        target_compile_definitions(test-amp-tape-live PRIVATE _CRT_SECURE_NO_WARNINGS)
        target_compile_options(test-amp-tape-live PRIVATE /W4 /WX)
    else()
        target_compile_options(test-amp-tape-live PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()
    add_test(NAME test-amp-tape-live COMMAND test-amp-tape-live)
endif()
