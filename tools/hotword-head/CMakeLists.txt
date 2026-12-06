set(TARGET llama-hotword-head)
add_executable(${TARGET} hotword-head.cpp)
target_link_libraries(${TARGET} PRIVATE ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()

# CPU smoke of the whole lever (tests/test-hotword-head.cpp): random qwen35 model from test-llama-archs, side file from
# this tool, logits flag off/on and the no_alloc memory-fit path
if (LLAMA_BUILD_TESTS AND TARGET test-llama-archs AND TARGET llama-common)
    add_executable(test-hotword-head ${PROJECT_SOURCE_DIR}/tests/test-hotword-head.cpp)
    target_link_libraries(test-hotword-head PRIVATE llama-common llama ggml)
    target_include_directories(test-hotword-head PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_compile_features(test-hotword-head PRIVATE cxx_std_17)
    add_dependencies(test-hotword-head test-llama-archs llama-hotword-head)
    if (NOT WIN32) # the smoke shells out with POSIX quoting
        add_test(NAME test-hotword-head
            COMMAND $<TARGET_FILE:test-hotword-head> $<TARGET_FILE:test-llama-archs> $<TARGET_FILE:llama-hotword-head>
                    ${CMAKE_CURRENT_BINARY_DIR}/smoke)
        set_property(TEST test-hotword-head PROPERTY LABELS main)
    endif()
endif()
