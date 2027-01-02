# Optional S1/S2/S3/S5 tape acceleration library dependencies for amp-quant-core.
# Included via a single line in tools/amp-quant/CMakeLists.txt to keep merges clean.

if (TARGET amp-tape-live)
    target_link_libraries(amp-quant-core PUBLIC amp-tape-live)
    target_compile_definitions(amp-quant-core PUBLIC AMP_HAVE_TAPE_LIVE=1)
endif()

if (GGML_CUDA)
    if (TARGET amp-tape-ops)
        target_link_libraries(amp-quant-core PUBLIC amp-tape-ops)
        target_compile_definitions(amp-quant-core PUBLIC AMP_HAVE_TAPE_OPS=1)
    endif()
    if (TARGET amp_tape_hc)
        target_link_libraries(amp-quant-core PUBLIC amp_tape_hc)
        target_compile_definitions(amp-quant-core PUBLIC AMP_HAVE_TAPE_HC=1)
    endif()
    if (TARGET amp-tape-misc)
        target_link_libraries(amp-quant-core PUBLIC amp-tape-misc)
        target_compile_definitions(amp-quant-core PUBLIC AMP_HAVE_TAPE_MISC=1)
    endif()
endif()
