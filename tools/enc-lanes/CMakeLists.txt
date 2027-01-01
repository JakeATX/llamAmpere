cmake_minimum_required(VERSION 3.16)

if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(enc_lanes LANGUAGES CXX)
    find_package(Threads REQUIRED)
    include(CTest)
endif()

add_library(enc-lanes STATIC
    enc_lanes.cpp
    enc_lanes.h
)
target_include_directories(enc-lanes PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(enc-lanes PUBLIC Threads::Threads)
target_compile_features(enc-lanes PUBLIC cxx_std_17)

if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(enc-lanes PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wconversion)
endif()

if (BUILD_TESTING)
    add_executable(test-enc-lanes test_enc_lanes.cpp)
    target_link_libraries(test-enc-lanes PRIVATE enc-lanes Threads::Threads)
    target_compile_features(test-enc-lanes PRIVATE cxx_std_17)
    if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test-enc-lanes PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wconversion)
    endif()
    add_test(NAME test-enc-lanes COMMAND test-enc-lanes)
endif()
