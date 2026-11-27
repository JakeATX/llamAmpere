# lab tool (CPU only, not part of default builds): cmake --build <dir> --target llama-ait-chunkscale
set(TARGET llama-ait-chunkscale)
add_executable(${TARGET} EXCLUDE_FROM_ALL ait-chunkscale.cpp)
target_link_libraries(${TARGET} PRIVATE ggml Threads::Threads)
target_include_directories(${TARGET} PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
target_compile_features(${TARGET} PRIVATE cxx_std_17)
