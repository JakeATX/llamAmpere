# offline miss rate of an ordered draft-vocabulary shortlist (header-only policy, no model, no backend)
set(TARGET llama-draft-vocab-miss)
add_executable(${TARGET} draft-vocab-miss.cpp)
target_include_directories(${TARGET} PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()

if(LLAMA_BUILD_TESTS)
    add_test(NAME test-draft-vocab-miss COMMAND ${TARGET} --selftest)
    set_property(TEST test-draft-vocab-miss PROPERTY LABELS main)
endif()
