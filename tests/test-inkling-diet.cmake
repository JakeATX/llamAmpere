# test-inkling-diet: run llama-inkling-diet on the generated inkling2 dummy model (BASE = SRC = the same file) with a
# q8_0 attention / q4_0 token_embd recipe from any base type, then --verify (untouched tensors byte-identical to BASE,
# re-quantized ones at the recipe type and within the relative RMSE bound), then a --dry-run with no recipe (0 re-quantized).
# cmake -DDIET=<tool> -DMODEL=<inkling2-moe.gguf> -DOUT=<dir> -P test-inkling-diet.cmake
file(MAKE_DIRECTORY "${OUT}")
set(D "${OUT}/inkling2-diet.gguf")
file(REMOVE "${D}")
execute_process(COMMAND "${DIET}" --base "${MODEL}" --src "${MODEL}" --out "${D}" --from any --attn-type q8_0 --embd-type q4_0 --threads 2
    RESULT_VARIABLE rc OUTPUT_VARIABLE o ERROR_VARIABLE e)
message("${o}${e}")
if (NOT rc EQUAL 0 OR NOT o MATCHES "DONE .* [1-9][0-9]* re-quantized")
    message(FATAL_ERROR "diet run failed (rc ${rc})")
endif()
execute_process(COMMAND "${DIET}" --verify "${D}" --base "${MODEL}" --src "${MODEL}" --max-rel-rmse 0.2
    RESULT_VARIABLE rc OUTPUT_VARIABLE o ERROR_VARIABLE e)
message("${o}${e}")
if (NOT rc EQUAL 0 OR NOT o MATCHES "VERIFY OK")
    message(FATAL_ERROR "verify failed (rc ${rc})")
endif()
execute_process(COMMAND "${DIET}" --base "${MODEL}" --src "${MODEL}" --dry-run
    RESULT_VARIABLE rc OUTPUT_VARIABLE o ERROR_VARIABLE e)
message("${o}${e}")
if (NOT rc EQUAL 0 OR NOT o MATCHES "PLAN 0 tensors re-quantized")
    message(FATAL_ERROR "no-recipe dry run changed tensors (rc ${rc})")
endif()
# a refused target type (AI family) must fail
execute_process(COMMAND "${DIET}" --base "${MODEL}" --src "${MODEL}" --dry-run --attn-type ait3_u
    RESULT_VARIABLE rc OUTPUT_VARIABLE o ERROR_VARIABLE e)
if (rc EQUAL 0)
    message(FATAL_ERROR "AI target type was not refused")
endif()
file(REMOVE "${D}")
message("OK: inkling-diet test passed")
