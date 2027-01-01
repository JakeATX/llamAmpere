# Nano 3-Slot Driver Pipeline
# Targets:
#   - nano-v3-b5-encode        : Nano v3 multi-tier bucket encoder with 3-pinned-slot pipeline & batched GPU dispatch
#   - test-nano-v3-b5-pipeline : CPU + CUDA unit, parity, retry, cancel, kill-switch & E2E verification harness

add_executable(nano-v3-b5-encode nano_v3_b5_encode.cpp)
target_link_libraries(nano-v3-b5-encode PRIVATE amp-quant-core)
target_compile_definitions(nano-v3-b5-encode PRIVATE
    AITVL_ENCODER_REVISION_DECLARED
    AI4_V3_FORMAT_SUPPORTS_SINK_DECLARED
)
target_compile_features(nano-v3-b5-encode PRIVATE cxx_std_17)

if (BUILD_TESTING)
    add_executable(test-nano-v3-b5-pipeline test_nano_v3_b5_encode.cpp)
    add_dependencies(test-nano-v3-b5-pipeline nano-v3-b5-encode)
    target_link_libraries(test-nano-v3-b5-pipeline PRIVATE amp-quant-core)
    target_compile_definitions(test-nano-v3-b5-pipeline PRIVATE
        AITVL_ENCODER_REVISION_DECLARED
        AI4_V3_FORMAT_SUPPORTS_SINK_DECLARED
    )
    target_compile_features(test-nano-v3-b5-pipeline PRIVATE cxx_std_17)
    add_test(NAME test-nano-v3-b5-pipeline COMMAND test-nano-v3-b5-pipeline --cpu-unit)
endif()
