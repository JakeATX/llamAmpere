find_package(Threads REQUIRED)

llama_add_compile_flags()

# Optional args:
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build source)
    set(options)
    set(oneValueArgs)
    set(multiValueArgs LINK)
    cmake_parse_arguments(LLAMA_BUILD "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_BUILD_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_BUILD_LINK)
        set(LLAMA_BUILD_LINK llama-common)
    endif()

    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_BUILD_LINK})
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
endfunction()

function(llama_test target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    set(TEST_TARGET ${target})

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

function(llama_test_cmd target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND ${target}
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# Builds and runs a test source file.
# Optional args:
# - NAME: name of the executable & test target (defaults to the source file name without extension)
# - LABEL: label for the test (defaults to main)
# - ARGS: arguments to pass to the test executable
# - WORKING_DIRECTORY
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build_and_test source)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS LINK)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_TEST_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_TEST_LINK)
        set(LLAMA_TEST_LINK llama-common)
    endif()

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_TEST_LINK})

    add_test(
        NAME ${TEST_TARGET}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_TARGET} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# build test-tokenizer-0 target once and add many tests
llama_build(test-tokenizer-0.cpp)

llama_test(test-tokenizer-0 NAME test-tokenizer-0-bert-bge        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-bert-bge.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-command-r       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-command-r.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-coder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-coder.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-llm    LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-llm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-falcon          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gemma-4         LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gemma-4.gguf --check-decode)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gpt-2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-bpe       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-spm       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-mpt             LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-phi-3           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-phi-3.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen35          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen35.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-refact          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-starcoder       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

if (NOT WIN32)
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-tokenizers-repo.sh
        NAME test-tokenizers-ggml-vocabs
        LABEL behavior
        WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
        ARGS https://huggingface.co/ggml-org-dev/vocabs ${PROJECT_SOURCE_DIR}/models/ggml-vocabs
    )
endif()

if (LLAMA_LLGUIDANCE)
    llama_build_and_test(test-grammar-llguidance.cpp  LABEL "main behavior"  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
endif ()

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    # these call llama_context / llama_memory_hybrid internals that a Windows DLL does not export
    llama_build(test-recurrent-state-rollback.cpp)
    llama_build(test-rs-keep-next.cpp) # llama_rs_keep_next: a wide round taken back on the card, against a saved state (-m)
    llama_build(test-gdn-replay-lanes.cpp) # [TAG_GDN_REPLAY_LANES] joint vs split replay; needs a GDN model (-m)
    llama_build(test-dspine-rollback.cpp)
    llama_build(test-xtree-model-ident.cpp) # XTREE: tree verify identity on a real model (GPU, -m)
endif ()
llama_build(test-fit-recurrent-noalloc.cpp)
llama_build(test-spec-grammar-draft.cpp) # --spec-grammar-forced: draft cut/fill checks; needs a model vocab (argv[1])
llama_build(test-output-buffer-reuse.cpp)
llama_build(test-peer-experts.cpp LINK ggml) # GGML_PEER_EXPERTS transport; needs a CUDA device (same device twice is fine)
if (GGML_CUDA AND NOT GGML_BACKEND_DL)
    llama_build(test-iq-moe-tc.cpp LINK ggml) # GGML_CUDA_IQ_MOE_TC vs the existing MUL_MAT_ID path; needs a CUDA device
endif()
if (NOT GGML_BACKEND_DL)
    llama_build(test-inkmiss-cpu.cpp LINK ggml) # [INKMISS] CPU MUL_MAT_ID hashes: run flags off vs GGML_CPU_NVFP4_GROUPED=1 GGML_CPU_AI4_SCHEDULE=1, must match
endif()

llama_build_and_test(test-gdn-ingredient-replay.cpp LABEL "turbo")
llama_build_and_test(test-spec-shared-gumbel.cpp LABEL "turbo")
target_include_directories(test-spec-shared-gumbel PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
llama_build_and_test(test-spec-adaptive-width.cpp LABEL "turbo")
llama_build_and_test(test-spec-wide-cost.cpp LABEL "turbo") # LLAMA_SPEC_VGRAPH_WIDE=2 decision rule, pure CPU
llama_build_and_test(test-feature-status.cpp) # [FEATLOG] LLAMA_LOG_FEATURES decision table, pure CPU
# [KLM-TYPECOV] type x op x width coverage: "selftest" is pure CPU (GGUF header reader + plan + classifier); "run MODEL.gguf" needs a CUDA device
llama_build_and_test(test-typecov.cpp ARGS selftest --allow-file ${CMAKE_CURRENT_SOURCE_DIR}/typecov-allow.txt)
target_include_directories(test-typecov PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda ${PROJECT_SOURCE_DIR}/common)
llama_build_and_test(test-inkling2-conv-span.cpp LABEL "turbo")
llama_build_and_test(test-kq-mask-pack.cpp)
llama_build_and_test(test-kq-mask-bits.cpp)
llama_build_and_test(test-kld-topk.cpp)
target_include_directories(test-kld-topk PRIVATE ${PROJECT_SOURCE_DIR}/tools/perplexity)
llama_build_and_test(test-pass-scale.cpp) # [LOOPSCALE] per-pass expert row scales, absent = same graph
llama_build_and_test(test-expmix.cpp) # [EXPMIX] hot/cold expert banks = the one-bank bits
llama_build_and_test(test-gdn-prefix-lanes.cpp LABEL "turbo") # [TAG_GDN_REPLAY_LANES] per-lane prefix mask
llama_build_and_test(test-sjkvarn-codec.cpp LABEL "turbo")
target_include_directories(test-sjkvarn-codec PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS) # calls libllama/ggml internals that a Windows DLL does not export
    llama_build_and_test(test-sjkvarn-attn.cpp LABEL "turbo")
    target_include_directories(test-sjkvarn-attn PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    llama_build_and_test(test-sjkvarn-seal-keep.cpp LABEL "turbo")
    target_include_directories(test-sjkvarn-seal-keep PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
endif()
llama_build_and_test(test-sjkvarn-pair128.cpp LABEL "turbo")
target_include_directories(test-sjkvarn-pair128 PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
llama_build_and_test(test-sjkvarn-fused-rot.cpp LABEL "turbo")
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS) # calls libllama/ggml internals that a Windows DLL does not export
    llama_build_and_test(test-sjkvarn-state.cpp LABEL "turbo")
    target_include_directories(test-sjkvarn-state PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    foreach(name lsa-ckpt lsa-ckpt-window lsa-ckpt-means) # minutes each on a fast CPU: ctest -LE slow leaves them out
        llama_test(test-sjkvarn-state NAME test-sjkvarn-state-${name} LABEL "slow" ARGS --${name})
        set_tests_properties(test-sjkvarn-state-${name} PROPERTIES TIMEOUT 14400)
    endforeach()
endif()
llama_build_and_test(test-kvcal-fit.cpp LABEL "turbo") # [KVCAL] SJWU transform fitter math
target_include_directories(test-kvcal-fit PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/tools/kvcal)
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS) # calls libllama/ggml internals that a Windows DLL does not export
    llama_build_and_test(test-verify-ragged.cpp)
    llama_build_and_test(test-sjkvarn-split.cpp LABEL "turbo")
    target_include_directories(test-sjkvarn-split PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
endif()
llama_build_and_test(test-tspvocab-shard.cpp LABEL "tsplit")
target_include_directories(test-tspvocab-shard PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
set_tests_properties(test-tspvocab-shard PROPERTIES SKIP_RETURN_CODE 77)
llama_build_and_test(test-tsplit-ssdepth.cpp LABEL "tsplit")
target_include_directories(test-tsplit-ssdepth PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
set_tests_properties(test-tsplit-ssdepth PROPERTIES SKIP_RETURN_CODE 77)
llama_build_and_test(test-sjkvarn-fill.cpp LABEL "turbo")
# --cache-admission rule (pure function, no model)
llama_build_and_test(test-prompt-cache-admission.cpp LABEL "turbo")
# --cache-evict value pick rule (pure function, no model)
llama_build_and_test(test-prompt-cache-evict.cpp LABEL "turbo")
target_include_directories(test-prompt-cache-evict PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
# LLAMA_SERVER_WARM_STAGGER rules (pure functions, no model)
llama_build_and_test(test-warm-stagger.cpp LABEL "turbo")
target_include_directories(test-warm-stagger PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
# LLAMA_SERVER_CHUNKSTALL rules + fake scheduler (pure functions, no model)
llama_build_and_test(test-server-chunkstall.cpp LABEL "turbo")
target_include_directories(test-server-chunkstall PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
# LLAMA_MMPROJ_SWAP_LOCK switch, lock and fallbacks (no model)
llama_build_and_test(test-mmproj-swap-lock.cpp LABEL "behavior")
target_include_directories(test-mmproj-swap-lock PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
# LLAMA_SERVER_CB rules + fake 96-user scheduler (pure functions, no model)
llama_build_and_test(test-server-cb.cpp LABEL "turbo")
target_include_directories(test-server-cb PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
# Multi-user concurrent draft-slot cap & verify-token scheduler (pure functions, no model)
llama_build_and_test(test-server-draft-cap.cpp LABEL "turbo")
target_sources(test-server-draft-cap PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/server-draft-cap.cpp)
target_include_directories(test-server-draft-cap PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
llama_build_and_test(test-server-park.cpp LABEL "turbo") # [PARK] MEGAK3-PARK pool allocator
target_include_directories(test-server-park PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
llama_build_and_test(test-server-tool-order.cpp LABEL "turbo") # argument order of returning tool calls
target_include_directories(test-server-tool-order PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
# LLAMA_CUDA_SPIN host-wait policy parsing (pure, no GPU)
llama_build_and_test(test-cuda-host-wait-policy.cpp LABEL "turbo")
target_include_directories(test-cuda-host-wait-policy PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
# CUDA crash flight recorder ring and dump format (pure, no GPU)
llama_build_and_test(test-cuda-flight-recorder.cpp LABEL "turbo")
target_include_directories(test-cuda-flight-recorder PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
# LLAMA_LSA_RESIDENT=auto slot sizing (pure function, no model)
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS) # calls libllama/ggml internals that a Windows DLL does not export
    llama_build_and_test(test-lsa-resident-fit.cpp LABEL "turbo")
endif()
# Meta-backend custom per-device resident buffer types (CPU + 2-card CUDA)
llama_build_and_test(test-meta-resident-buft.cpp LABEL "turbo")
# Dynamic Tiered KV Cache (LLAMA_KV_TIER=auto): 3-stage VMM cutover + unified LSA/QSA controller (CPU + CUDA VMM)
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS) # calls libllama/ggml internals that a Windows DLL does not export
    llama_build_and_test(test-ub-rows.cpp LABEL "behavior")
    llama_build_and_test(test-kv-tier.cpp LABEL "turbo")
    target_include_directories(test-kv-tier PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    add_test(NAME test-kv-tier-slots COMMAND $<TARGET_FILE:test-kv-tier>)
    set_tests_properties(test-kv-tier-slots PROPERTIES LABELS "turbo" ENVIRONMENT "GGML_CUDA_AMP_SJ_TIER=0")
endif()
# FLASH_ATTN_EXT src[9]: upstream kv_rows vs the LSA LSE output (accessors)
llama_build_and_test(test-lsa-src9.cpp LABEL "turbo")
# [D1] exact head rescore: select, sidecar checks, scope, row states, threaded == serial (pure, no model)
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS) # calls libllama/ggml internals that a Windows DLL does not export
    llama_build_and_test(test-d1-rescore.cpp LABEL "turbo")
endif()
llama_build_and_test(test-head2.cpp) # [HEAD2] CPU reference of the exact two-stage head (optional args: model.gguf rows)
llama_build_and_test(test-hotcold-head.cpp) # [Q4-HOTCOLD-HEAD] split hot/cold AI65NL+OUTCOLD bounds, permutation, & CUDA parity
target_include_directories(test-hotcold-head PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
llama_build_and_test(test-outcold.cpp) # [OUTCOLD] hot/cold AI8H head: layout, codec, permutation, bounds, e2e exactness (pure, no model)
target_include_directories(test-outcold PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
llama_build_and_test(test-head-tiers.cpp) # [HEADTIERS] tiered output head == single head on CPU (pure, no model)
llama_build_and_test(test-moe-kvtail.cpp) # [ING-S1] LLAMA_MOE_KVTAIL tail-slot accounting and give-back order (pure, no model)
llama_build_and_test(test-moe-copy-dense.cpp) # [GS12] dense penalty table for expert copy coalescing: parser, run planner, byte equality (pure, no model)
llama_build_and_test(test-ub-step.cpp) # [UBSTEP] dynamic ub fine rungs + topped-up KV loan plan (pure, no model)
llama_build_and_test(test-ctx-slots.cpp) # slots of static per-context device counters go back with the context (pure, no model)
target_include_directories(test-ctx-slots PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
llama_build_and_test(test-smallfit.cpp) # [SMALLFIT] fit-line sizing of the 8/10/12ink expert cache (pure, no model)
llama_build_and_test(test-moe-one-keep.cpp) # [ONEKEEP] one kept-free line in the expert cache reserve (pure, no model)
llama_build_and_test(test-compact-draft-moe.cpp) # Compact Partial MoE Drafter planner & headroom clamp (pure, no model)
llama_build_and_test(test-h2d-budget.cpp) # [HOSTKV08-INK] shared host-to-device byte budget (pure, no model)
llama_build_and_test(test-kv-dryrun-purge.cpp) # INKKV shared SWA staging: the prepare() dry run restores purged cells (pure, no model)
llama_build_and_test(test-moe-host-pin-plan.cpp ../src/llama-moe-host-pin-plan.cpp) # [PINHOST-PARTIAL] RAM floor, WDDM guard, layer planner, rollback (pure, no model)
target_include_directories(test-moe-host-pin-plan PRIVATE ${PROJECT_SOURCE_DIR}/src)
# prompt-cache state round trip over every KV / drafter / recurrent-state type (needs an MTP model: -m)
llama_build(test-prompt-cache-types.cpp)

# llama_context state tests: KV and recurrent state save, load, copy, rollback
# (upstream replaced test-save-load-state with these; the fork keeps its own
#  test-recurrent-state-rollback gates as well, registered after test-llama-context below)
set(LLAMA_CONTEXT_TEST_SRC
    test-llama-context.cpp
    llama-context/cases-kv.cpp
    llama-context/cases-rs.cpp
    llama-context/test-case.cpp
    llama-context/test-log.cpp
    llama-context/test-runner.cpp
    llama-context/test-util.cpp
)
llama_build(${LLAMA_CONTEXT_TEST_SRC})

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    # these tests are disabled on Windows because they use internal functions not exported with LLAMA_API (when building with shared libraries)
    llama_build_and_test(test-unicode.cpp  LABEL behavior  LINK llama)
    llama_build(test-gpt4o-fuzz.cpp LINK llama)   # INKSPLIT-WIN: cross-platform GPT4O split identity (CI only)
    if (NOT WIN32)
        llama_build_and_test(test-lsa-state.cpp LABEL "turbo")
        llama_build_and_test(test-lsa-multi.cpp LABEL "turbo")
        llama_build_and_test(test-lsa-graph-reuse.cpp LABEL "turbo")
    endif()
    llama_build_and_test(test-sampling.cpp  LABEL behavior)   # fork: uses common/sampling.h, so keep the llama-common default link
    llama_build_and_test(test-sampler-topk-exact.cpp)
    llama_build_and_test(test-sampler-min-p-exact.cpp)
    llama_build_and_test(test-bookkeep-timing.cpp)                                              # HOSTCPU-2, flag on
    llama_build_and_test(test-bookkeep-timing.cpp NAME test-bookkeep-timing-off ARGS off)        # HOSTCPU-2, flag off
    llama_build_and_test(test-sampler-topk-law.cpp)    # [HOSTGAP08]
    llama_build_and_test(test-pit-calibration.cpp)     # PITGATE: randomized-PIT law tests (CPU)
    llama_build_and_test(test-sampler-presort-cull.cpp)   # fork LOGITCULL: opt-in pre-sort cull == no cull, bit for bit
    llama_build_and_test(test-spec-beat.cpp)
    llama_build_and_test(test-spec-row-cost.cpp)
    llama_build_and_test(test-spec-users-depth.cpp)
    llama_build_and_test(test-nano-idle-defaults.cpp)
    llama_build_and_test(test-spec-occdraft.cpp)
    llama_build_and_test(test-spec-tree1seq.cpp)
    llama_build_and_test(test-spec-xtree.cpp)    # XTREE: exact tree speculation law test (pure, no model)
    llama_build_and_test(test-coupled-gumbel.cpp)    # noise-coupled drafting: identity with plain decoding (pure, no model)
    llama_build_and_test(test-spec-xtree-planner.cpp)    # LLAMA_SPEC_WIDE64 planner: step cost, buckets, joint plan (pure, no model)
    llama_build_and_test(test-dflash-mu.cpp)     # DFlash-2 1-wave fill policy + multi-user fairness + 200K truncation exactness
    llama_build_and_test(test-moe-og-exact-policy.cpp LINK llama)
    target_include_directories(test-moe-og-exact-policy PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-moe-og-cpu-avx512.cpp LINK llama)
    target_include_directories(test-moe-og-cpu-avx512 PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-moe-cpu-aif25.cpp LINK llama) # AIF25_V3 kernels of the host expert pool against the scalar one
    target_include_directories(test-moe-cpu-aif25 PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/src)
    llama_build_and_test(test-moe-sparse-down-cpu.cpp LINK llama)
    target_include_directories(test-moe-sparse-down-cpu PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-sjkvarn-tree1seq.cpp LABEL "turbo")
    target_include_directories(test-sjkvarn-tree1seq PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    llama_build_and_test(test-spec-tree1seq-hybrid.cpp)   # W-NEON-TREE1SEQ N1+N2 (its branch named it test-spec-tree1seq-decode.cpp)
    target_include_directories(test-spec-tree1seq-hybrid PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-spec-lookconf.cpp)
    llama_build_and_test(test-spec-dgate.cpp)     # DGATE: LLAMA_SPEC_DGATE parser
    llama_build_and_test(test-spec-cinf.cpp)      # CINF calibrated copy gate + LLAMA_SPEC_SUFFIX automaton (pure, no model)
    llama_build_and_test(test-spec-xbyte.cpp)     # [XBYTE] cost-aware draft depth (pure, no model)
    llama_build_and_test(test-spec-cohort.cpp)    # fixed-width multi-user draft cohort (pure, no model)
    llama_build_and_test(test-spec-forced-gate.cpp) # width and gate of forced text without a draft model (pure, no model)
    llama_build_and_test(test-spec-confcal.cpp)   # CONF-CAL: calibrated draft stop (pure header)
    llama_build_and_test(test-spec-deep16.cpp)    # DEEP16: LLAMA_SPEC_DEEP16 parse + estimate
    llama_build_and_test(test-think-steer.cpp)
    llama_build_and_test(test-reasoning-budget.cpp  LABEL behavior)
    llama_build_and_test(test-grammar-parser.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-grammar-integration.cpp  LABEL behavior)
    llama_build_and_test(test-grammar-opaque.cpp NAME test-grammar-opaque-llama-bpe LABEL behavior ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
    llama_build_and_test(test-llama-grammar.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-grammar-clone.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-batch-alloc.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-kv-cache.cpp LABEL behavior)
    target_include_directories(test-kv-cache PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-nano-idx-kvquant.cpp LABEL behavior)
    target_include_directories(test-nano-idx-kvquant PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/src)
    llama_build_and_test(test-vmm-kv-pool.cpp LABEL behavior)
    target_include_directories(test-vmm-kv-pool PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_compile_definitions(llama PUBLIC $<BUILD_INTERFACE:LLAMA_MOE_CACHE_TEST>)
    llama_build_and_test(test-moe-cache-policy.cpp) # [INKCACHEUX] expert-cache controls, heat file, miss split fit (pure, no model)
    llama_build_and_test(test-moe-warmboot-profile.cpp LINK llama) # persistent hot-expert warm-boot residency profile
    target_include_directories(test-moe-warmboot-profile PRIVATE ${PROJECT_SOURCE_DIR}/src)
    if (NOT WIN32)
        llama_build_and_test(test-load-parallel.cpp) # [SWP-LOADFAST] background parallel host-tensor reads (temp file, no model; POSIX)
    endif()
    llama_build_and_test(test-moe-cache-arc.cpp LINK llama)
    target_include_directories(test-moe-cache-arc PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-moe-cache-bootfit.cpp) # [MOEOOM] automatic cache size + boot retry arithmetic (pure, no model)
    llama_build_and_test(test-moe-cache-replay.cpp LINK llama) # [EXPTRACE-REPLAY] MCT1 reader + policy replay
    target_include_directories(test-moe-cache-replay PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/tools/moe-cache-replay)
    llama_build_and_test(test-kv-moe-lend.cpp LINK llama)
    target_include_directories(test-kv-moe-lend PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-elastickv-mrope.cpp LINK llama)
    target_include_directories(test-elastickv-mrope PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/src)
    llama_build_and_test(test-elastickv-mgpu.cpp LINK llama)
    target_include_directories(test-elastickv-mgpu PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/src)
    if (NOT WIN32)
        llama_build_and_test(test-glimmer-2x12-fit.cpp) # multi-GPU 2x12 GB dynamic ub ceiling and balanced dense layer split
    endif()
    llama_build_and_test(test-scalar-quant-warn.cpp LINK llama) # boot warning classifier for scalar vs AmpInteger/EXL3 trunk weights
    target_include_directories(test-scalar-quant-warn PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/ggml/src)
    llama_build_and_test(test-chat.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-chat PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-chat PRIVATE server-context)
    # streaming parse benchmark, run manually from the source root: parse from scratch vs incremental over an 8K-token reply
    llama_build(test-chat-stream-bench.cpp)
    target_include_directories(test-chat-stream-bench PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-chat-stream-bench PRIVATE server-context)
    # UPSYNC-P2f: upstream chat request rules, once with our default and once with LLAMA_CHAT_UPSTREAM=1 (separate process)
    llama_build_and_test(test-chat-upstream-rules.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
                         ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
    target_include_directories(test-chat-upstream-rules PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-chat-upstream-rules PRIVATE server-context)
    llama_test(test-chat-upstream-rules  NAME test-chat-upstream-rules-on  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
               ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
    set_property(TEST test-chat-upstream-rules    PROPERTY ENVIRONMENT "LLAMA_CHAT_UPSTREAM=0")
    set_property(TEST test-chat-upstream-rules-on PROPERTY ENVIRONMENT "LLAMA_CHAT_UPSTREAM=1")
    llama_build_and_test(test-server-tfsrv.cpp) # --heat-gate (#236) + receipt (#230) unit tests
    target_include_directories(test-server-tfsrv PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-tfsrv PRIVATE server-context)
    # KEEPTHINK: re-insert of cached reasoning (LLAMA_SERVER_KEEP_THINKING), once on and once off (separate process)
    llama_build_and_test(test-server-keepthink.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
                         ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen35.gguf)
    target_include_directories(test-server-keepthink PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-keepthink PRIVATE server-context)
    llama_test(test-server-keepthink  NAME test-server-keepthink-off  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
               ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen35.gguf)
    set_property(TEST test-server-keepthink     PROPERTY ENVIRONMENT "LLAMA_SERVER_KEEP_THINKING=1")
    set_property(TEST test-server-keepthink-off PROPERTY ENVIRONMENT "LLAMA_SERVER_KEEP_THINKING=0")
    llama_build_and_test(test-server-sortkeys.cpp) # SORTKEYS tool schema key sort
    target_include_directories(test-server-sortkeys PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-sortkeys PRIVATE server-context)
    llama_build_and_test(test-prompt-cache-disk.cpp)
    target_include_directories(test-prompt-cache-disk PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-prompt-cache-disk PRIVATE server-context)
    if (GGML_CPU AND LLAMA_BUILD_TOOLS AND LLAMA_BUILD_SERVER)
        llama_build_and_test(test-nano-q8mv-cpu.cpp)
        target_include_directories(test-nano-q8mv-cpu PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/ggml/include ${PROJECT_SOURCE_DIR}/ggml/src)
        target_link_libraries(test-nano-q8mv-cpu PRIVATE server-context)
    endif()
    llama_build_and_test(test-prompt-cache-async.cpp) # LLAMA_CACHE_DISK_ASYNC: spill writer queue, rate limit, real tier in a temp dir
    target_include_directories(test-prompt-cache-async PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-prompt-cache-async PRIVATE server-context)
    llama_build_and_test(test-prompt-cache-ram.cpp) # LLAMA_CACHE_RAM_FOLLOW: real cache, made-up host, CPU only
    target_include_directories(test-prompt-cache-ram PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-prompt-cache-ram PRIVATE server-context)
    llama_build_and_test(test-prompt-cache-replay.cpp) # LLAMA_CACHE_DISK_ASYNC: the 6-user trace of the HOME re-test, real cache code, CPU only
    target_include_directories(test-prompt-cache-replay PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-prompt-cache-replay PRIVATE server-context)
    llama_build_and_test(test-prefix-borrow.cpp)
    target_include_directories(test-prefix-borrow PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-prefix-borrow PRIVATE server-context)
    llama_build_and_test(test-v097-server-wddm.cpp)
    target_include_directories(test-v097-server-wddm PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(test-v097-server-wddm PRIVATE server-context)
    llama_build_and_test(test-prefix-radix.cpp)
    target_include_directories(test-prefix-radix PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-prefix-radix PRIVATE server-context)
    llama_build_and_test(test-prompt-cache-radix.cpp)
    target_include_directories(test-prompt-cache-radix PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-prompt-cache-radix PRIVATE server-context)
    llama_build_and_test(test-prompt-cache-empty-entry.cpp) # GH #245
    target_include_directories(test-prompt-cache-empty-entry PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-prompt-cache-empty-entry PRIVATE server-context)
    llama_build_and_test(test-loop-guard.cpp)
    target_include_directories(test-loop-guard PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-loop-guard PRIVATE server-context)

    llama_build_and_test(test-loop-passes.cpp)
    target_include_directories(test-loop-passes PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-loop-passes PRIVATE server-context)
    llama_build_and_test(test-eval-cache.cpp)
    target_include_directories(test-eval-cache PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-eval-cache PRIVATE server-context)
    llama_build_and_test(test-server-component.cpp  LABEL behavior)
    target_include_directories(test-server-component PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-component PRIVATE server-context)
    llama_build_and_test(test-server-replica.cpp  LABEL behavior)
    target_include_directories(test-server-replica PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-replica PRIVATE llama-server-impl)

    llama_build_and_test(test-tsplit-half-sync.cpp LABEL behavior)

    # Unit tests for orthogonal-projection control vectors (uses internal llama_adapter_cvec methods)
    add_executable(test-cvec-project test-cvec-project.cpp)
    target_compile_features(test-cvec-project PRIVATE cxx_std_17)
    target_link_libraries(test-cvec-project PRIVATE llama-common llama ggml)
    target_include_directories(test-cvec-project PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/common ${PROJECT_SOURCE_DIR}/include)
    llama_test(test-cvec-project LABEL "main;cpu")

    # GLP control vector files and --decensor presets (uses internal llama_adapter_cvec methods)
    add_executable(test-glp-interop test-glp-interop.cpp)
    target_compile_features(test-glp-interop PRIVATE cxx_std_17)
    target_link_libraries(test-glp-interop PRIVATE llama-common llama ggml)
    target_include_directories(test-glp-interop PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/common ${PROJECT_SOURCE_DIR}/include)
    llama_test(test-glp-interop LABEL "main;cpu")

    target_include_directories(test-tsplit-half-sync PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/src)
    llama_build_and_test(test-tsplit-rotblk.cpp LABEL behavior)
    target_include_directories(test-tsplit-rotblk PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/src)
    llama_build_and_test(test-tsplit-slab.cpp LABEL behavior)
    target_include_directories(test-tsplit-slab PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/src)
    llama_build_and_test(test-nano-hybrid-tp.cpp LABEL behavior)
    target_include_directories(test-nano-hybrid-tp PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/src)
    llama_build_and_test(test-json-schema-to-grammar.cpp  LABEL behavior)

    if (NOT GGML_BACKEND_DL)
        llama_build(test-quantize-stats.cpp)
    endif()

    llama_build(test-gbnf-validator.cpp LINK llama)

    # build test-tokenizer-1-bpe target once and add many tests
    llama_build(test-tokenizer-1-bpe.cpp)

    # TODO: disabled due to slowness
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-aquila     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-aquila.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-falcon     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-2      LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-neox   LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-neox.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-llama-bpe  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf --ignore-merges)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-mpt        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-refact     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-starcoder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

    # build test-tokenizer-1-spm target once and add many tests
    llama_build(test-tokenizer-1-spm.cpp)

    llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-llama-spm  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
    #llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-baichuan  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-baichuan.gguf)

    # llama_build_and_test(test-double-float.cpp) # SLOW

    # fork: test-llama-archs, the generated models and test-fusion moved to top level with upstream (below)
    llama_build_and_test(test-mtp-state.cpp)
    llama_build_and_test(test-qwen4-day0.cpp ../src/llama-mtp-vocab-builtin.cpp LABEL "turbo")
    llama_build_and_test(test-dflash2.cpp ../src/llama-mtp-vocab-builtin.cpp LABEL "turbo")
    llama_build(test-mtp-q5-head.cpp)
    llama_build(test-mtp-qsa-compact.cpp)
    target_include_directories(test-mtp-qsa-compact PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_test(test-mtp-state NAME test-prompt-tail-chunks ARGS --tail-chunks)
    llama_test(test-mtp-state NAME test-mtp-draft-ring-restore ARGS --draft-ring-restore-only)
    llama_test(test-mtp-state NAME test-mtp-chain-merge ARGS --chain-merge-only)
    llama_test(test-mtp-state NAME test-mtp-draft-failure ARGS --draft-failure-only)
    llama_test(test-mtp-state NAME test-mtp-nan-state ARGS --nan-state-only)
    llama_test(test-mtp-state NAME test-mtp-moe-rounds ARGS --moe-rounds-only)
    llama_test(test-mtp-state NAME test-kept-graphs-users ARGS --kept-graphs-users-only)
    llama_test(test-mtp-state NAME test-slot-gap-draft ARGS --slot-gap-draft-only)
    llama_test(test-mtp-state NAME test-slot-gap-draft-old ARGS --slot-gap-draft-old-only)
    llama_test(test-mtp-state NAME test-gemma4-device-feedback ARGS --gemma4-feedback-only)
    llama_test(test-mtp-state NAME test-kv-empty-seq-restore ARGS --empty-seq-restore-only)
    # [S2-BORROW] explicit KV copy completion, with and without the copy-only reserve skip
    llama_test(test-mtp-state NAME test-memcp-update ARGS --qwen4exp-indexer-layout-only)
    llama_test(test-mtp-state NAME test-memcp-noreserve ARGS --qwen4exp-indexer-layout-only)
    llama_test(test-mtp-state NAME test-qwen4exp-idx-ring ARGS --qwen4exp-idx-ring-only)
    set_tests_properties(test-memcp-update    PROPERTIES ENVIRONMENT "LLAMA_MEMCP_NORESERVE=0")
    set_tests_properties(test-memcp-noreserve PROPERTIES ENVIRONMENT "LLAMA_MEMCP_NORESERVE=1")
endif()

llama_build(test-llama-archs.cpp)
if (GGML_CPU AND (NOT WIN32 OR NOT BUILD_SHARED_LIBS))
    llama_build(test-fp8.cpp)
    set(FP8_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8")
    file(MAKE_DIRECTORY "${FP8_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-models LABEL "main behavior backend"
        ARGS -a llama -s 1 -o "${FP8_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-models PROPERTIES FIXTURES_SETUP fp8-models)
    llama_test(test-fp8 NAME test-fp8-requantize LABEL "main behavior backend"
        ARGS --models "${FP8_MODEL_DIR}")
    llama_test(test-fp8 NAME test-fp8-kv LABEL "main behavior backend"
        ARGS --models "${FP8_MODEL_DIR}" --kv)
    set_tests_properties(test-fp8-requantize test-fp8-kv PROPERTIES FIXTURES_REQUIRED fp8-models)
endif()

# [ERPROB] checkpoint reuse and save/erase/restore read bit for bit like a cold run (Inkling, Nano, qwen35; CPU)
if (GGML_CPU)
    llama_test(test-llama-archs NAME test-ckpt-restore-exact LABEL "main behavior backend"
        ARGS --ckpt-restore -s 1)
    # a batch where only some rows are wanted, on every model type
    llama_test(test-llama-archs NAME test-output-rows LABEL "main behavior backend"
        ARGS --output-rows -s 1)
    # a control vector limited to some rows of a batch
    llama_test(test-llama-archs NAME test-cvec-rows LABEL "main behavior backend"
        ARGS --cvec-rows -s 1)
endif()

set(MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models/")
file(MAKE_DIRECTORY "${MODEL_DIR}")

llama_test(
    test-llama-archs
    NAME test-generate-models
    LABEL "main behavior backend"
    ARGS -o "${MODEL_DIR}"
)
set_tests_properties(test-generate-models PROPERTIES
    FIXTURES_SETUP generate-models
)

# FMTBEAT-DIET encode tool on the generated inkling2 model (tools/inkling-diet; needs the tools tree)
if (LLAMA_BUILD_TOOLS AND LLAMA_BUILD_COMMON AND NOT EMSCRIPTEN)
    add_custom_target(test-inkling-diet DEPENDS llama-inkling-diet test-llama-archs)
    add_test(NAME test-inkling-diet
        COMMAND ${CMAKE_COMMAND} -DDIET=$<TARGET_FILE:llama-inkling-diet> -DMODEL=${MODEL_DIR}inkling2-moe.gguf
                -DOUT=${CMAKE_CURRENT_BINARY_DIR}/inkling-diet-out -P ${CMAKE_CURRENT_SOURCE_DIR}/test-inkling-diet.cmake)
    set_tests_properties(test-inkling-diet PROPERTIES LABELS main FIXTURES_REQUIRED generate-models)
endif()

# llama-kld-depth KLD_TOP10_AGREE arm on the generated inkling2 model: flag off = unchanged output (tools/kld-depth)
if (LLAMA_BUILD_TOOLS AND LLAMA_BUILD_COMMON)
    add_custom_target(test-kld-depth-agree DEPENDS llama-kld-depth test-llama-archs)
    add_test(NAME test-kld-depth-agree
        COMMAND ${CMAKE_COMMAND} -DKLD=$<TARGET_FILE:llama-kld-depth> -DMODEL=${MODEL_DIR}inkling2-moe.gguf
                -DOUT=${CMAKE_CURRENT_BINARY_DIR}/kld-depth-agree-out -P ${CMAKE_CURRENT_SOURCE_DIR}/test-kld-depth-agree.cmake)
    set_tests_properties(test-kld-depth-agree PROPERTIES LABELS main FIXTURES_REQUIRED generate-models)
endif()

# Target model for test-speculative-rejection-sampling
set(SPEC_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-speculative-models/target")
file(MAKE_DIRECTORY "${SPEC_TARGET_DIR}")
llama_test(
    test-llama-archs
    NAME test-generate-speculative-target
    LABEL main
    ARGS -a llama -s 999 -o "${SPEC_TARGET_DIR}"
)
set_tests_properties(
    test-generate-speculative-target
    PROPERTIES FIXTURES_SETUP speculative-model
)

# To avoid recreating the model use the fixture exclude any option:
# -FA "^speculative-model$"
llama_build_and_test(test-speculative-rejection-sampling.cpp ARGS
    -m "${SPEC_TARGET_DIR}/llama-dense.gguf")
set_tests_properties(test-speculative-rejection-sampling PROPERTIES FIXTURES_REQUIRED speculative-model)

# TREE1SEQ decline paths on a real decode (CPU) with the same dummy llama model
llama_build_and_test(test-spec-tree1seq-decode.cpp ARGS
    -m "${SPEC_TARGET_DIR}/llama-dense.gguf")
set_tests_properties(test-spec-tree1seq-decode PROPERTIES FIXTURES_REQUIRED speculative-model)
add_dependencies(test-spec-tree1seq-decode test-llama-archs)

# self-draft: layout, schedule, tagged nodes (CPU always, CUDA when present) and whole rounds with the same dummy llama model
llama_build_and_test(test-selfdraft.cpp ARGS
    -m "${SPEC_TARGET_DIR}/llama-dense.gguf")
set_tests_properties(test-selfdraft PROPERTIES FIXTURES_REQUIRED speculative-model)
add_dependencies(test-selfdraft test-llama-archs)
llama_test(
    test-llama-archs
    NAME test-generate-selfdraft-swa-target
    LABEL main
    ARGS -a muse-glimmer -s 999 -o "${SPEC_TARGET_DIR}"
)
set_tests_properties(test-generate-selfdraft-swa-target PROPERTIES FIXTURES_SETUP selfdraft-swa-model)
llama_test(test-selfdraft NAME test-selfdraft-swa ARGS -m "${SPEC_TARGET_DIR}/muse-glimmer-dense.gguf")
llama_test(test-selfdraft NAME test-selfdraft-swa-plain-nodes ARGS -m "${SPEC_TARGET_DIR}/muse-glimmer-dense.gguf")
set_tests_properties(test-selfdraft-swa test-selfdraft-swa-plain-nodes PROPERTIES FIXTURES_REQUIRED selfdraft-swa-model)
set_tests_properties(test-selfdraft-swa-plain-nodes PROPERTIES ENVIRONMENT "GGML_CUDA_SELFDRAFT_FAST=0")

# Test context state handling across all architectures, using the generated dummy models
llama_test(
    test-llama-context
    LABEL "main behavior backend"
    ARGS --models "${MODEL_DIR}"
)
# abort on graph reallocations that the initial reserve should have covered
set_tests_properties(test-llama-context PROPERTIES
    FIXTURES_REQUIRED generate-models
    ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1"
)

# a pooling type that does not exist (-1 in older saved files) counts as not set; ergo is refused by name
llama_build(test-pooling-unset.cpp)
add_dependencies(test-pooling-unset test-llama-archs) # the generate-models fixture runs it
llama_test(test-pooling-unset LABEL main ARGS -m "${MODEL_DIR}/gemma4-dense.gguf")
set_tests_properties(test-pooling-unset PROPERTIES FIXTURES_REQUIRED generate-models)

# layers without a cache of their own take the output rows of a batch only: same logits as with all rows, one-bit masks as F16 masks
llama_build(test-prune-shared.cpp)
add_dependencies(test-prune-shared test-llama-archs) # the generate-models fixture runs it
llama_test(test-prune-shared LABEL main ARGS -m "${MODEL_DIR}/gemma4-dense.gguf")
set_tests_properties(test-prune-shared PROPERTIES FIXTURES_REQUIRED generate-models)

# rows of a table in host memory: sent as stored against expanded on the host, for every type of the table
llama_build(test-host-rows.cpp)
add_dependencies(test-host-rows test-llama-archs) # the generate-models fixture runs it
llama_test(test-host-rows LABEL main ARGS -m "${MODEL_DIR}/gemma4-dense.gguf")
set_tests_properties(test-host-rows PROPERTIES FIXTURES_REQUIRED generate-models)

# several sequences in one stream of a sliding-window cache, a batch of several ubatches: every token sees its whole window
llama_build(test-kv-swa-split.cpp)
add_dependencies(test-kv-swa-split test-llama-archs) # the generate-models fixture runs it
llama_test(test-kv-swa-split LABEL main ARGS -m "${MODEL_DIR}/gemma4-dense.gguf")
set_tests_properties(test-kv-swa-split PROPERTIES FIXTURES_REQUIRED generate-models)
# the dry run as it was: the same program passes when its cases show the fault, so that a case that cannot see it does not go unnoticed
llama_test(test-kv-swa-split NAME test-kv-swa-split-fault LABEL main ARGS -m "${MODEL_DIR}/gemma4-dense.gguf")
set_tests_properties(test-kv-swa-split-fault PROPERTIES FIXTURES_REQUIRED generate-models ENVIRONMENT "LLAMA_INKKV_SWA_DRYRUN_KEEP=0")

# drafts of one sequence in the same batch as the prompts of others, rejected: the next token sees its whole window
llama_build(test-kv-swa-drafts.cpp)
add_dependencies(test-kv-swa-drafts test-llama-archs) # the generate-models fixture runs it
llama_test(test-kv-swa-drafts LABEL main ARGS -m "${MODEL_DIR}/gemma4-dense.gguf")
set_tests_properties(test-kv-swa-drafts PROPERTIES FIXTURES_REQUIRED generate-models)

# checkpoints that a helper thread fills, against copies made at once
llama_build(test-ckpt-land.cpp)
add_dependencies(test-ckpt-land test-llama-archs) # the generate-models fixture runs it
llama_test(test-ckpt-land LABEL main ARGS -m "${MODEL_DIR}/gemma4-dense.gguf")
set_tests_properties(test-ckpt-land PROPERTIES FIXTURES_REQUIRED generate-models SKIP_RETURN_CODE 77) # 77: no card

# tree rounds on the same model: a purge of old window positions must not drop the armed tree
llama_build(test-tree1seq-window.cpp)
add_dependencies(test-tree1seq-window test-llama-archs) # the generate-models fixture runs it
llama_test(test-tree1seq-window LABEL main ARGS -m "${MODEL_DIR}/gemma4-dense.gguf" -ngl 0) # rounding on a card is as large as the fault
set_tests_properties(test-tree1seq-window PROPERTIES FIXTURES_REQUIRED generate-models)

# INKREL (wide-ubatch far/near attention split, default on) on the dummy Inkling 2 model with an F16 KV cache,
# against the single-call path (LLAMA_INKREL=0, the test re-runs itself for it)
llama_build(test-inkrel-dummy.cpp)
add_dependencies(test-inkrel-dummy test-llama-archs) # the generate-models fixture runs it
llama_test(test-inkrel-dummy LABEL main ARGS -m "${MODEL_DIR}/inkling2-moe.gguf")
set_tests_properties(test-inkrel-dummy PROPERTIES FIXTURES_REQUIRED generate-models)

# fork: recurrent-state rollback and -fit probe gates on the generated dummy models
# (they use internal symbols, so the same Windows shared-lib guard as before applies)
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    llama_test(
        test-recurrent-state-rollback
        LABEL main
        ARGS -m "${MODEL_DIR}/qwen35-dense.gguf"
    )
    set_tests_properties(test-recurrent-state-rollback PROPERTIES
        FIXTURES_REQUIRED generate-models
    )
    llama_test(
        test-rs-keep-next
        LABEL main
        ARGS -m "${MODEL_DIR}/qwen35-dense.gguf" -c 8192
    )
    set_tests_properties(test-rs-keep-next PROPERTIES
        FIXTURES_REQUIRED generate-models
    )
    llama_test(
        test-gdn-replay-lanes
        LABEL main
        ARGS -m "${MODEL_DIR}/qwen35-dense.gguf"
    )
    set_tests_properties(test-gdn-replay-lanes PROPERTIES
        FIXTURES_REQUIRED generate-models
    )
    llama_test(
        test-gdn-replay-lanes
        NAME test-gdn-replay-lanes-short
        LABEL main
        ARGS -m "${MODEL_DIR}/qwen35-dense.gguf"
    )
    set_tests_properties(test-gdn-replay-lanes-short PROPERTIES
        FIXTURES_REQUIRED generate-models
        ENVIRONMENT "LLAMA_GDN_REPLAY_SHORT=1"
    )
    # random rounds of 2 to 4 seqs whose cells move: replay without lanes, the same with one state per seq, and 1 + n_rs_seq states per seq
    foreach(model qwen35-dense qwen4exp-moe)
        foreach(layout replay one copies)
            set(cells_env "LLAMA_TEST_LANES_RANDOM=${layout};LLAMA_GDN_REPLAY_LANES=0;LLAMA_GDN_REPLAY_ONE=0")
            if (layout STREQUAL one)
                set(cells_env "LLAMA_TEST_LANES_RANDOM=replay;LLAMA_GDN_REPLAY_LANES=0;LLAMA_GDN_REPLAY_ONE=1")
            endif()
            llama_test(
                test-gdn-replay-lanes
                NAME test-recurrent-cells-${model}-${layout}
                LABEL main
                ARGS -m "${MODEL_DIR}/${model}.gguf"
            )
            set_tests_properties(test-recurrent-cells-${model}-${layout} PROPERTIES
                FIXTURES_REQUIRED generate-models
                ENVIRONMENT "${cells_env}"
            )
        endforeach()
    endforeach()

    # [DSPINE-V07] 16-row verify rounds rolled back to every depth, ring and gdn_replay layouts
    llama_test(
        test-dspine-rollback
        LABEL main
        ARGS -m "${MODEL_DIR}/qwen35-dense.gguf"
    )
    set_tests_properties(test-dspine-rollback PROPERTIES
        FIXTURES_REQUIRED generate-models
    )

    # the -fit probe (no_alloc) must size the recurrent state without allocating it
    llama_test(
        test-fit-recurrent-noalloc
        LABEL main
        ARGS -m "${MODEL_DIR}/qwen35-dense.gguf"
    )
    set_tests_properties(test-fit-recurrent-noalloc PROPERTIES
        FIXTURES_REQUIRED generate-models
    )
    # same check for the DSV4 compressor states
    llama_test(
        test-fit-recurrent-noalloc
        NAME test-fit-recurrent-noalloc-dsv4
        LABEL main
        ARGS -m "${MODEL_DIR}/deepseek4-moe.gguf"
    )
    set_tests_properties(test-fit-recurrent-noalloc-dsv4 PROPERTIES
        FIXTURES_REQUIRED generate-models
    )

    llama_build(test-inkling2-conv-span-model.cpp)
    add_dependencies(test-inkling2-conv-span-model test-llama-archs) # the generate-models fixture runs it
    llama_test(
        test-inkling2-conv-span-model
        LABEL main
        ARGS -m "${MODEL_DIR}/inkling2-moe.gguf" -ngl 0
    )
    set_tests_properties(test-inkling2-conv-span-model PROPERTIES
        FIXTURES_REQUIRED generate-models
    )

    llama_test(
        test-recurrent-state-rollback
        NAME test-recurrent-state-rollback-nemotron-h
        LABEL main
        ARGS -m "${MODEL_DIR}/nemotron_h-dense.gguf"
    )
    set_tests_properties(test-recurrent-state-rollback-nemotron-h PROPERTIES
        FIXTURES_REQUIRED generate-models
    )
    llama_test(
        test-recurrent-state-rollback
        NAME test-recurrent-state-rollback-dsv4
        LABEL main
        ARGS -m "${MODEL_DIR}/deepseek4-moe.gguf"
    )
    set_tests_properties(test-recurrent-state-rollback-dsv4 PROPERTIES
        FIXTURES_REQUIRED generate-models
    )
    llama_test(
        test-recurrent-state-rollback
        NAME test-recurrent-state-rollback-kimi-k3
        LABEL main
        ARGS -m "${MODEL_DIR}/kimi-k3-moe.gguf"
    )
    set_tests_properties(test-recurrent-state-rollback-kimi-k3 PROPERTIES
        FIXTURES_REQUIRED generate-models
    )
    llama_test(
        test-recurrent-state-rollback
        NAME test-recurrent-state-rollback-lfm2
        LABEL main
        ARGS -m "${MODEL_DIR}/lfm2-dense.gguf"
    )
    set_tests_properties(test-recurrent-state-rollback-lfm2 PROPERTIES
        FIXTURES_REQUIRED generate-models
    )
    llama_test(
        test-recurrent-state-rollback
        NAME test-recurrent-state-rollback-lfm2moe
        LABEL main
        ARGS -m "${MODEL_DIR}/lfm2moe-moe.gguf"
    )
    set_tests_properties(test-recurrent-state-rollback-lfm2moe PROPERTIES
        FIXTURES_REQUIRED generate-models
    )
    llama_test(
        test-recurrent-state-rollback
        NAME test-recurrent-state-rollback-bailingmoe3
        LABEL main
        ARGS -m "${MODEL_DIR}/bailingmoe3-moe.gguf"
    )
    set_tests_properties(test-recurrent-state-rollback-bailingmoe3 PROPERTIES
        FIXTURES_REQUIRED generate-models
    )
    llama_test(
        test-recurrent-state-rollback
        NAME test-recurrent-state-rollback-qwen4exp
        LABEL main
        ARGS -m "${MODEL_DIR}/qwen4exp-moe.gguf"
    )
    set_tests_properties(test-recurrent-state-rollback-qwen4exp PROPERTIES
        FIXTURES_REQUIRED generate-models
    )
    llama_test(
        test-recurrent-state-rollback
        NAME test-recurrent-state-rollback-qwen35moe
        LABEL main
        ARGS -m "${MODEL_DIR}/qwen35moe-moe.gguf"
    )
    set_tests_properties(test-recurrent-state-rollback-qwen35moe PROPERTIES
        FIXTURES_REQUIRED generate-models
    )
    llama_test(
        test-recurrent-state-rollback
        NAME test-recurrent-state-rollback-nemotron-h-moe
        LABEL main
        ARGS -m "${MODEL_DIR}/nemotron_h_moe-dense.gguf"
    )
    set_tests_properties(test-recurrent-state-rollback-nemotron-h-moe PROPERTIES
        FIXTURES_REQUIRED generate-models
    )
endif()

llama_build(test-fusion.cpp)

llama_build_and_test(test-chat-peg-parser.cpp peg-parser/simple-tokenize.cpp  LABEL behavior)
llama_build_and_test(test-tool-args-repair.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}) # LLAMA_TOOL_ARGS_REPAIR: cut-off tool-call arguments
llama_build_and_test(test-jinja.cpp  LABEL behavior)
llama_test(test-jinja  NAME test-jinja-py  ARGS -py  LABEL "python behavior")
llama_test_cmd(python3
    NAME test-conversion-fp8
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_conversion_fp8.py -v
)
llama_test_cmd(python3
    NAME test-kv-cache-scales
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_kv_cache_scales.py -v
)
llama_build_and_test(test-json-schema.cpp  LABEL behavior)
llama_build_and_test(test-chat-auto-parser.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-chat-template.cpp  LABEL behavior)
# debug tool for chat template differential analysis (not registered as a test, run it manually)
llama_build(test-chat-analysis.cpp)
llama_build_and_test(test-log.cpp  LABEL behavior)
llama_build_and_test(
    test-peg-parser.cpp
    peg-parser/simple-tokenize.cpp
    peg-parser/test-basic.cpp
    peg-parser/test-gbnf-generation.cpp
    peg-parser/test-incremental.cpp
    peg-parser/test-json-parser.cpp
    peg-parser/test-python-dict-parser.cpp
    peg-parser/test-unicode.cpp
    peg-parser/tests.h
    LABEL behavior
)

if (NOT ${CMAKE_SYSTEM_PROCESSOR} MATCHES "s390x")
    set(MODEL_NAME "stories15M-q4_0.gguf")
    set(MODEL_HASH "SHA256=66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739")
else()
    set(MODEL_NAME "stories15M-be.Q4_0.gguf")
    set(MODEL_HASH "SHA256=9aec857937849d976f30397e97eb1cabb53eb9dcb1ce4611ba8247fb5f44c65d")
endif()
set(MODEL_DEST "${CMAKE_BINARY_DIR}/${MODEL_NAME}")

add_test(NAME test-download-model COMMAND ${CMAKE_COMMAND}
    -DREPO=ggml-org-dev/stories15M
    -DDEST=${MODEL_DEST}
    -DNAME=${MODEL_NAME}
    -DHASH=${MODEL_HASH}
    -P ${PROJECT_SOURCE_DIR}/cmake/download-models.cmake
)
set_tests_properties(test-download-model PROPERTIES FIXTURES_SETUP test-download-model)

# the context state cases against a real model, the sweep above uses the generated dummy ones
llama_test(test-llama-context  NAME test-llama-context-model  LABEL "model behavior backend"  ARGS -m "${MODEL_DEST}")
set_tests_properties(test-llama-context-model PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-thread-safety.cpp  LABEL "main backend"  ARGS -m "${MODEL_DEST}" -ngl 99 -p "The meaning of life is" -n 128 -c 256 -ub 32 -np 4 -t 2)
set_tests_properties(test-thread-safety PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-arg-parser.cpp  LABEL behavior)
llama_build_and_test(test-arch-twin.cpp    LABEL behavior)
if (NOT WIN32)
    llama_build_and_test(test-arch-byname.cpp  LABEL behavior)
endif()
llama_build_and_test(test-sjkvarn-compact-rule.cpp LABEL behavior)
llama_build_and_test(test-visspec.cpp     LABEL behavior)
if (NOT WIN32)
    # UPSYNC 0.7: local FP8/TURBO2 type-ID load guard + FLASH_ATTN_EXT kv_rows (src[9]) / SJ-KVaRN slot guards (uses fork)
    llama_build_and_test(test-upsync-guards.cpp  LABEL behavior)
    # UPSYNC 0.7: KV state save/load with block KV streaming on (CPU: refused at creation; GPU part exits 77 without CUDA)
    llama_build_and_test(test-kv-stream-state.cpp  LABEL behavior)
    set_tests_properties(test-kv-stream-state PROPERTIES SKIP_RETURN_CODE 77)
    # [RADIX-PFX] llama_state_seq_set_data_upto: prefix-only sequence restore (CPU, generated model)
    llama_build_and_test(test-kv-state-upto.cpp  LABEL behavior)
endif()
if (NOT BUILD_SHARED_LIBS)
    llama_build_and_test(test-kv-stream-plan.cpp ${PROJECT_SOURCE_DIR}/src/llama-kv-stream-plan.cpp)
    target_include_directories(test-kv-stream-plan PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-kv-stream-config.cpp ${PROJECT_SOURCE_DIR}/src/llama-kv-stream-config.cpp)
    target_include_directories(test-kv-stream-config PRIVATE ${PROJECT_SOURCE_DIR}/src)
endif()
llama_build_and_test(test-kv-stream-softmax.cpp llama-kv-stream-softmax.cpp)
if (GGML_CUDA)
    enable_language(CUDA)
    llama_build_and_test(test-kv-fork-cuda.cpp LABEL cuda)
    set_tests_properties(test-kv-fork-cuda PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(test-moe-hf-copy test-moe-hf-copy.cu)
    set_target_properties(test-moe-hf-copy PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES CUDA_ARCHITECTURES 86)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS test-moe-hf-copy RUNTIME)
    endif()
    llama_test(test-moe-hf-copy LABEL cuda)
    set_tests_properties(test-moe-hf-copy PROPERTIES SKIP_RETURN_CODE 77)
    # exact-zero sparse MoE down kernels, bit for bit vs a host model of the dense sum (exits 77 without a CUDA device)
    add_executable(test-moe-sparse-down-cuda test-moe-sparse-down-cuda.cu ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda/moe-sparse-down.cu)
    target_include_directories(test-moe-sparse-down-cuda PRIVATE ${PROJECT_SOURCE_DIR}/ggml/include ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
    set_target_properties(test-moe-sparse-down-cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES CUDA_ARCHITECTURES 86)
    llama_test(test-moe-sparse-down-cuda LABEL cuda)
    set_tests_properties(test-moe-sparse-down-cuda PROPERTIES SKIP_RETURN_CODE 77)
    # FITQ kernels against a second implementation of the format, with the compiler flags of the backend, and FITQ graphs on the
    # backend (both exit 77 without a CUDA device)
    add_executable(test-fitq-cuda test-fitq-cuda.cu ${PROJECT_SOURCE_DIR}/ggml/src/ggml-fitq.c)
    target_include_directories(test-fitq-cuda PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
    target_compile_options(test-fitq-cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-use_fast_math>)
    set_target_properties(test-fitq-cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES CUDA_ARCHITECTURES 86)
    llama_test(test-fitq-cuda LABEL cuda)
    set_tests_properties(test-fitq-cuda PROPERTIES SKIP_RETURN_CODE 77)
    llama_build_and_test(test-fitq-cuda-graph.cpp LABEL cuda LINK ggml)
    target_include_directories(test-fitq-cuda-graph PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    set_tests_properties(test-fitq-cuda-graph PROPERTIES SKIP_RETURN_CODE 77)
    # keyed Gumbel-max kernels: the host's token on every row (exits 77 without a CUDA device)
    add_executable(test-coupled-gumbel-cuda test-coupled-gumbel-cuda.cu ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda/coupled-gumbel.cu)
    set_target_properties(test-coupled-gumbel-cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES CUDA_ARCHITECTURES 86)
    llama_test(test-coupled-gumbel-cuda LABEL cuda)
    set_tests_properties(test-coupled-gumbel-cuda PROPERTIES SKIP_RETURN_CODE 77)
    # kernels that are off by default, tested without the ggml library; built with the other tests, run by hand on a card
    add_executable(test-w4a8-imma-prefill test-w4a8-imma-prefill.cu ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda/w4a8-imma-prefill.cu)
    target_include_directories(test-w4a8-imma-prefill PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
    target_compile_definitions(test-w4a8-imma-prefill PRIVATE GGML_CUDA_W4A8_STANDALONE)
    set_target_properties(test-w4a8-imma-prefill PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES CUDA_ARCHITECTURES 86)
    add_executable(test-wide64-verify test-wide64-verify.cu)
    target_include_directories(test-wide64-verify PRIVATE ${PROJECT_SOURCE_DIR}/ggml/include)
    set_target_properties(test-wide64-verify PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES CUDA_ARCHITECTURES 86)
    if (NOT WIN32) # maps its files with mmap
        add_executable(test-draft-head-pca ${PROJECT_SOURCE_DIR}/tools/draft-basis/test-draft-head-pca.cu)
        set_target_properties(test-draft-head-pca PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES CUDA_ARCHITECTURES 86)
    endif()
    # Zero-calibration 1-bit bmma draft vocabulary screen head + exact top-8K merge
    add_executable(test-dflash2-bmma-screen test-dflash2-bmma-screen.cu ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda/dflash2-bmma-screen.cu)
    target_compile_definitions(test-dflash2-bmma-screen PRIVATE DFLASH2_BMMA_SCREEN_STANDALONE)
    target_include_directories(test-dflash2-bmma-screen PRIVATE ${PROJECT_SOURCE_DIR}/ggml/include ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
    set_target_properties(test-dflash2-bmma-screen PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES CUDA_ARCHITECTURES 86)
    llama_test(test-dflash2-bmma-screen LABEL cuda)
    set_tests_properties(test-dflash2-bmma-screen PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(test-q4k-xor8-tc test-q4k-xor8-tc.cu ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda/q4k-xor8-tc.cu)
    target_compile_definitions(test-q4k-xor8-tc PRIVATE Q4K_XOR8_STANDALONE)
    target_include_directories(test-q4k-xor8-tc PRIVATE ${PROJECT_SOURCE_DIR}/ggml/include ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
    set_target_properties(test-q4k-xor8-tc PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES CUDA_ARCHITECTURES 86)
    llama_test(test-q4k-xor8-tc LABEL cuda)
    set_tests_properties(test-q4k-xor8-tc PROPERTIES SKIP_RETURN_CODE 77)
    llama_build_and_test(test-moe-sparse-down-cache.cpp LABEL cuda LINK ggml)
    target_include_directories(test-moe-sparse-down-cache PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    set_tests_properties(test-moe-sparse-down-cache PROPERTIES SKIP_RETURN_CODE 77)
    llama_build_and_test(test-cuda-buft-names.cpp LABEL cuda LINK ggml)
    set_tests_properties(test-cuda-buft-names PROPERTIES SKIP_RETURN_CODE 77)
    llama_build_and_test(test-cuda-mmvf-bias-alias.cpp LABEL cuda LINK ggml)
    set_tests_properties(test-cuda-mmvf-bias-alias PROPERTIES SKIP_RETURN_CODE 77)
    # hyper-connection prompt kernels: each activation rounding against a double-precision reference
    llama_build(test-hc-prefill-bits.cpp LINK ggml Threads::Threads)
    foreach(bits 8 15 1 2)
        add_test(NAME test-hc-prefill-bits-${bits} COMMAND $<TARGET_FILE:test-hc-prefill-bits>)
        set_tests_properties(test-hc-prefill-bits-${bits} PROPERTIES
            ENVIRONMENT "GGML_CUDA_HC_PREFILL_BITS=${bits}" SKIP_RETURN_CODE 77 LABELS cuda)
    endforeach()
    llama_build_and_test(test-kv-stream-cuda-buffer.cpp LABEL cuda)
    target_include_directories(test-kv-stream-cuda-buffer PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
    # The test exits 77 when no CUDA device is present (e.g. a CUDA build run
    # on a GPU-less CI runner). ctest only treats that as a skip when
    # SKIP_RETURN_CODE says so; without it the skip is recorded as a failure.
    set_tests_properties(test-kv-stream-cuda-buffer PROPERTIES SKIP_RETURN_CODE 77)
    llama_build_and_test(test-kv-stream-cuda-attn.cpp LABEL cuda)
    target_include_directories(test-kv-stream-cuda-attn PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
    llama_build_and_test(test-kv-stream-cuda-set-rows.cpp LABEL cuda)
    target_include_directories(test-kv-stream-cuda-set-rows PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
    # [PP27] AIF25_U exact prompt kernel vs the 8-token kernel, bit for bit (exits 77 without a CUDA device)
    llama_build_and_test(test-aif25-mmq.cpp LABEL cuda)
    target_include_directories(test-aif25-mmq PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    set_tests_properties(test-aif25-mmq PROPERTIES SKIP_RETURN_CODE 77)
    # NVFP4 scale decode on the device for every UE4M3 byte, CUDA vs CPU (exits 77 without a GPU device)
    llama_build_and_test(test-nvfp4-ue4m3.cpp LABEL cuda)
    set_tests_properties(test-nvfp4-ue4m3 PROPERTIES SKIP_RETURN_CODE 77)
    # the kernel variant is read once per process: one ctest entry per built tile/strips variant
    foreach(v 32_1 128_1 32_2 64_2)
        string(REPLACE "_" ";" vp ${v})
        list(GET vp 0 v_tile)
        list(GET vp 1 v_strips)
        add_test(NAME test-aif25-mmq-${v} COMMAND $<TARGET_FILE:test-aif25-mmq>)
        set_tests_properties(test-aif25-mmq-${v} PROPERTIES
            ENVIRONMENT "GGML_CUDA_AIF25_MMQ=${v_tile};GGML_CUDA_AIF25_MMQ_STRIPS=${v_strips}"
            SKIP_RETURN_CODE 77 LABELS cuda)
    endforeach()
    # [KAIMULTI] prompt kernel only from 64 tokens: widths 9..32 take the decode-once narrow kernel, 33..63 stay on mmv
    add_test(NAME test-aif25-mmq-narrow COMMAND $<TARGET_FILE:test-aif25-mmq>)
    set_tests_properties(test-aif25-mmq-narrow PROPERTIES
        ENVIRONMENT "GGML_CUDA_AIF25_MMQ_MIN=64" SKIP_RETURN_CODE 77 LABELS cuda)
    # [OPT10] cp.async fractional AI+ matvec (GGML_CUDA_AIF_ASYNC=1): verify widths 9..32 on the async narrow tile and
    # 33..63 on the async mmv tiling; with the narrow kernel off, 9..63 all take the async mmv tiling
    add_test(NAME test-aif25-mmq-async COMMAND $<TARGET_FILE:test-aif25-mmq>)
    set_tests_properties(test-aif25-mmq-async PROPERTIES
        ENVIRONMENT "GGML_CUDA_AIF25_MMQ_MIN=64;GGML_CUDA_AIF_ASYNC=1" SKIP_RETURN_CODE 77 LABELS cuda)
    add_test(NAME test-aif25-mmq-async-nb1 COMMAND $<TARGET_FILE:test-aif25-mmq>)
    set_tests_properties(test-aif25-mmq-async-nb1 PROPERTIES
        ENVIRONMENT "GGML_CUDA_AIF25_MMQ_MIN=64;GGML_CUDA_AIF_NARROW=0;GGML_CUDA_AIF_ASYNC=1" SKIP_RETURN_CODE 77 LABELS cuda)
    # [K126-4] prompt widths on the cp.async-staged GEMM (GGML_CUDA_AIF_STAGED_GEMM=1), every CTA shape
    foreach(v 0 1 2)
        add_test(NAME test-aif25-mmq-staged-${v} COMMAND $<TARGET_FILE:test-aif25-mmq>)
        set_tests_properties(test-aif25-mmq-staged-${v} PROPERTIES
            ENVIRONMENT "GGML_CUDA_AIF_STAGED_GEMM=1;GGML_CUDA_AIF_STAGED_CFG=${v}" SKIP_RETURN_CODE 77 LABELS cuda)
    endforeach()
    # [KAIFUSE] shared AI+ prep (R1) and the AIF draft shortlist rows (R2), bit for bit (exits 77 without a CUDA device)
    llama_build_and_test(test-kaifuse.cpp LABEL cuda)
    llama_build_and_test(test-nano-smqa-coop.cpp LABEL cuda)
    target_include_directories(test-nano-smqa-coop PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    set_tests_properties(test-nano-smqa-coop PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(test-kaifuse PROPERTIES SKIP_RETURN_CODE 77)
    # [SPARSE-PRETHRESH] fused lightning indexer -> top-k: exactness, fallback, elided allocation, graph capture; --mode bench (exits 77 without sm_80..sm_89)
    llama_build_and_test(test-sparse-prethresh-cuda.cpp LABEL cuda)
    set_tests_properties(test-sparse-prethresh-cuda PROPERTIES SKIP_RETURN_CODE 77)
    llama_build(test-kaifuse-logits.cpp) # [KAIFUSE] real-model logit hashes for the R1 identity check (needs a model)
endif()
# [OPT10] CPU reference of the cp.async fractional AI+ matvec addressing and int -> float conversion (no GPU needed)
llama_build_and_test(test-aif-async-addr.cpp)
llama_build_and_test(test-model-resolution.cpp  LABEL behavior)
# the test serves its repos from an httplib server, and the library links it privately
target_link_libraries(test-model-resolution PRIVATE cpp-httplib)
llama_build_and_test(test-speculative-adaptive.cpp)
# LLAMA_INKDEPTH_MU: per-sequence depth controller timing by verify-row share (pure CPU, no model)
llama_build_and_test(test-inkdepth-mu.cpp)
llama_build_and_test(test-speculative-copy.cpp)
llama_build_and_test(test-speculative-copy-ctl.cpp)
llama_build_and_test(test-spec-hybrid-ngram.cpp)
llama_build_and_test(test-dev-rows.cpp) # rows of layer_inp_dev and the server's prompt chunk (pure, no model)
llama_build_and_test(test-reply-share.cpp) # LLAMA_SERVER_REPLY_SHARE: prompt vs reply-only steps (pure, no model)
llama_build_and_test(test-spec-chain.cpp)
# a draft ends at its first end-of-generation token (pure CPU, no model)
llama_build_and_test(test-spec-eog-cut.cpp)
llama_build(test-spec-copy-json.cpp)
llama_test(test-spec-copy-json LABEL "main;cpu" ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-coder.gguf)

llama_build(test-sampler-tool-gpu.cpp)
target_include_directories(test-sampler-tool-gpu PRIVATE ${PROJECT_SOURCE_DIR}/src)
llama_test(test-sampler-tool-gpu LABEL "main;cpu")
llama_build(test-sampler-gumbel.cpp)
target_include_directories(test-sampler-gumbel PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
llama_test(test-sampler-gumbel LABEL "main;cpu")
# MTPINVAR: probe of N=1 vs N=2..8 bit identity per op (report only; --strict is the gate)
llama_build(test-n-invariance.cpp)
# [DSPINE-V07] lattice walk, verify-length planner, p/q exactness at T=1 (pure CPU, no model)
llama_build_and_test(test-spec-lattice.cpp)
# TREESRC: DSpine lattice candidates as a tree source; walk identity + randomized exactness (pure CPU, no model)
llama_build_and_test(test-spec-treesrc.cpp)
# INKDEPTH_MU_B (LLAMA_INKDEPTH_MU_B, MU4X lever b): per-seq DSpark kept-depth allocation + stopping-time property (pure CPU, no model)
llama_build_and_test(test-spec-inkdepth-mu.cpp)
llama_build_and_test(test-ngram-cache-hot.cpp)

if (NOT LLAMA_SANITIZE_ADDRESS AND NOT GGML_SCHED_NO_REALLOC)
  # TODO: repair known memory leaks
  llama_build_and_test(test-opt.cpp  LABEL "main behavior backend"  LINK ggml)
endif()
if (GGML_METAL AND NOT GGML_BACKEND_DL)
    # calls the Metal backend's graph optimizer and fusion table directly
    llama_build_and_test(test-metal-graph-optimize.cpp  LABEL "main behavior backend"  LINK ggml ggml-metal)
    target_include_directories(test-metal-graph-optimize PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-metal)
endif()

llama_build_and_test(test-backend-ops.cpp LINK ggml Threads::Threads)
if (GGML_CUDA)
    # the packed SJ-KVaRN reader of Muse Glimmer (Ampere or newer): fails when its kernel was never launched
    add_test(NAME test-backend-ops-gqa32-reader COMMAND $<TARGET_FILE:test-backend-ops> test)
    set_tests_properties(test-backend-ops-gqa32-reader PROPERTIES ENVIRONMENT "GGML_TEST_GQA32_READER=1" SKIP_RETURN_CODE 77)
endif()
if (NOT GGML_BACKEND_DL AND GGML_CPU) # the tests call ggml_graph_compute_with_ctx
    llama_build_and_test(test-m5-moe.cpp LINK ggml Threads::Threads) # [M5-MOE] fused Nano expert op vs the plain op chain, CPU only
    target_include_directories(test-m5-moe PRIVATE ${PROJECT_SOURCE_DIR}/src)
    # the OFF side in its own process: LLAMA_M5_MOE_FUSED unset must build no M5_MOE node at all
    add_test(NAME test-m5-moe-off COMMAND $<TARGET_FILE:test-m5-moe> --off)
    if (NOT WIN32 AND NOT MSVC AND NOT APPLE) # needs pthread_barrier_t (POSIX, absent on macOS)
        llama_build_and_test(test-m5-moe-host-emu.cpp LINK Threads::Threads) # [M5-MOE] the kernel body on host threads, no GPU
        target_include_directories(test-m5-moe-host-emu PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
    endif()
endif()
llama_build_and_test(test-fattn-prefill-policy.cpp)
llama_build(test-i8qk-flagcache.cpp)
llama_build_and_test(test-fa-skip-dead.cpp) # [ROUNDFIX] dead-tile skip bit-identity; skips without a GPU backend
llama_build_and_test(test-topk-select-fast.cpp) # [ROUNDFIX] fast radix select bit-identity; skips without a GPU backend
llama_build_and_test(test-lid-gather.cpp) # [ROUNDFIX] pooled-key gather read in place, bit-identity; skips without a GPU backend
llama_build_and_test(test-mtp-vocab.cpp)
llama_build_and_test(test-mtp-vocab-builtin.cpp ../src/llama-mtp-vocab-builtin.cpp)
if (NOT WIN32)
    # fork (MOE-RAM-TIER, issue #196): CPU-only bounded hot-expert RAM tier test
    llama_build_and_test(test-moe-ram-tier.cpp ../src/llama-moe-ram-tier.cpp)
    target_include_directories(test-moe-ram-tier PRIVATE ${PROJECT_SOURCE_DIR}/src)
    # [BELADY] lookahead victim ordering of the expert LRU (ClassLRU, ARC) and the RAM tier (pure, no model)
    llama_build_and_test(test-moe-belady-eviction.cpp ../src/llama-moe-ram-tier.cpp)
    target_include_directories(test-moe-belady-eviction PRIVATE ${PROJECT_SOURCE_DIR}/src)
    # fork (NVMETIER): CPU-only NVMe expert tier test (O_DIRECT reads, eviction, bytes equal to the file)
    llama_build_and_test(test-moe-nvme-tier.cpp ../src/llama-moe-nvme.cpp ../src/llama-moe-nvme-stripe.cpp)
    target_include_directories(test-moe-nvme-tier PRIVATE ${PROJECT_SOURCE_DIR}/src)
    # fork (NVSTRIPE, BC-NV1): CPU-only two-copy striped reader test (bytes equal to the single-file reader, fallbacks)
    llama_build_and_test(test-moe-nvme-stripe.cpp ../src/llama-moe-nvme.cpp ../src/llama-moe-nvme-stripe.cpp)
    target_include_directories(test-moe-nvme-stripe PRIVATE ${PROJECT_SOURCE_DIR}/src)
endif()
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS) # calls libllama/ggml internals that a Windows DLL does not export
    llama_build_and_test(test-gdn-replay-split.cpp)
    # [TAG_GDN_REPLAY_LANES] short static rounds: joined (SHORT=1) and split (SHORT=1 SHORT_JOIN=0)
    llama_test(test-gdn-replay-split NAME test-gdn-replay-split-short)
    set_tests_properties(test-gdn-replay-split-short PROPERTIES ENVIRONMENT "LLAMA_GDN_REPLAY_SHORT=1")
    llama_test(test-gdn-replay-split NAME test-gdn-replay-split-short-nojoin)
    set_tests_properties(test-gdn-replay-split-short-nojoin PROPERTIES ENVIRONMENT "LLAMA_GDN_REPLAY_SHORT=1;LLAMA_GDN_REPLAY_SHORT_JOIN=0")
endif()
llama_build_and_test(test-add-rms-q8.cpp) # [#46] skips without a GPU backend
llama_build_and_test(test-amp-aif25.cpp) # skips without a CUDA device
llama_build_and_test(test-amp-mv.cpp) # one-user mat-vec path on Ampere against the exact result; skips without a CUDA device
llama_test(test-amp-mv NAME test-amp-mv-order-q8 ARGS order-q8)
llama_build_and_test(test-weight-tail.cpp) # the bytes behind the last row of a weight copy; skips without a GPU backend
llama_test(test-weight-tail NAME test-weight-tail-levers ARGS levers)
llama_build_and_test(test-amp-mtn-packed.cpp) # prompt products on packed Q4_K weights; skips without a CUDA device
llama_build_and_test(test-hc-norm-fuse.cpp) # [HCPN] skips without a GPU backend
llama_build_and_test(test-exl3-ffn-bridge.cpp) # [#74] skips without a GPU backend
llama_build_and_test(test-exl3-weight-major.cpp) # [#73] skips without a GPU backend
llama_build_and_test(test-exl3-decode.cpp) # [#41] skips without a GPU backend
llama_build_and_test(test-exl3-glue-fold.cpp) # [#136] skips without a GPU backend
if (NOT GGML_BACKEND_DL AND GGML_CPU)
    add_executable(test-exl3-cpu test-exl3-cpu.cpp)
    target_link_libraries(test-exl3-cpu PRIVATE ggml ggml-cpu)
    target_compile_features(test-exl3-cpu PRIVATE cxx_std_17)
    llama_test(test-exl3-cpu)
    target_include_directories(test-exl3-cpu PRIVATE ../ggml/src ../ggml/src/ggml-cpu)
    set_tests_properties(test-exl3-cpu PROPERTIES SKIP_RETURN_CODE 77)

    llama_build_and_test(test-numa-tp.cpp LINK ggml ggml-cpu) # --numa tp: node-local weight shards against the unsharded ops
    target_include_directories(test-numa-tp PRIVATE ../ggml/src ../ggml/src/ggml-cpu)
    set_tests_properties(test-numa-tp PROPERTIES ENVIRONMENT "OMP_WAIT_POLICY=passive") # threads that spin on shared CPUs make it 10x slower
endif()

# Native safetensors + EXL3/EXL3-KFC unit tests (ported from spiritbuun/buun-llama-cpp, MIT License)
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    llama_build(test-safetensors-registry.cpp)
    target_include_directories(test-safetensors-registry PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
    llama_test(test-safetensors-registry)

    llama_build_and_test(test-repack-cache.cpp)
    target_include_directories(test-repack-cache PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
    set_tests_properties(test-repack-cache PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 30)
endif()

if (NOT GGML_BACKEND_DL AND GGML_CPU)
    llama_build_and_test(test-exl3-buun-cpu.cpp)
endif()
if (TARGET ggml-cuda AND NOT GGML_BACKEND_DL)
    enable_language(CUDA)
    get_target_property(EXL3_CUDA_ARCHITECTURES ggml-cuda CUDA_ARCHITECTURES)

    llama_build_and_test(test-exl3-byte-dot.cu)
    target_include_directories(test-exl3-byte-dot PRIVATE ../ggml/src ../ggml/src/ggml-cuda)
    set_target_properties(test-exl3-byte-dot PROPERTIES CUDA_STANDARD 17 CUDA_ARCHITECTURES "${EXL3_CUDA_ARCHITECTURES}")
    set_tests_properties(test-exl3-byte-dot PROPERTIES SKIP_RETURN_CODE 77)

    llama_build(test-exl3-dense-batch.cpp)
    target_link_libraries(test-exl3-dense-batch PRIVATE ggml-cuda)
    llama_build(test-exl3-int8-parity.cpp) # GH244: int8 kernels vs fp64 oracle per width; run by hand with GGML_EXL3_INT8 unset/0/1/2
    target_link_libraries(test-exl3-int8-parity PRIVATE ggml-cuda)
    set(EXL3_CUDA_TEST_TARGETS test-exl3-dense-batch test-exl3-int8-parity)
    if (TARGET test-exl3-buun-cpu)
        list(APPEND EXL3_CUDA_TEST_TARGETS test-exl3-buun-cpu)
    endif()
    foreach(exl3_test ${EXL3_CUDA_TEST_TARGETS})
        target_sources(${exl3_test} PRIVATE test-cuda-exl3-arch.cu)
        target_include_directories(${exl3_test} PRIVATE ../ggml/src)
        target_compile_definitions(${exl3_test} PRIVATE EXL3_TEST_CUDA)
        target_link_libraries(${exl3_test} PRIVATE CUDA::cudart)
        set_target_properties(${exl3_test} PROPERTIES
            CUDA_STANDARD 17 CUDA_ARCHITECTURES "${EXL3_CUDA_ARCHITECTURES}")
    endforeach()
    if (TARGET test-exl3-buun-cpu)
        llama_test(test-exl3-buun-cpu NAME test-exl3-buun-gpu-oracle ARGS --gpu)
        set_tests_properties(test-exl3-buun-gpu-oracle PROPERTIES SKIP_RETURN_CODE 77)
        llama_test(test-exl3-buun-cpu NAME test-exl3-buun-head-oracle ARGS --gpu-head)
        set_tests_properties(test-exl3-buun-head-oracle PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT "GGML_EXL3_INT8=-1")
    endif()
    foreach(mode -1 1 2)
        llama_test(test-exl3-dense-batch NAME test-exl3-dense-batch-${mode})
        set_tests_properties(test-exl3-dense-batch-${mode} PROPERTIES
            SKIP_RETURN_CODE 77 ENVIRONMENT "GGML_EXL3_INT8=${mode}")
    endforeach()

    llama_build(test-exl3-glu-fusion.cpp)
    target_link_libraries(test-exl3-glu-fusion PRIVATE ggml-cuda)
    foreach(mode -1 1 2)
        llama_test(test-exl3-glu-fusion NAME test-exl3-glu-fusion-${mode})
        set_tests_properties(test-exl3-glu-fusion-${mode} PROPERTIES
            SKIP_RETURN_CODE 77 ENVIRONMENT "GGML_EXL3_INT8=${mode}")
    endforeach()

    llama_build(test-exl3-tensor-split.cpp)
    target_link_libraries(test-exl3-tensor-split PRIVATE ggml-cuda)
    llama_test(test-exl3-tensor-split)
    set_tests_properties(test-exl3-tensor-split PROPERTIES SKIP_RETURN_CODE 77)
endif()
add_executable(test-fattn-mma-config test-fattn-mma-config.cpp)
target_include_directories(test-fattn-mma-config PRIVATE ${PROJECT_SOURCE_DIR}/ggml/include)
target_compile_features(test-fattn-mma-config PRIVATE cxx_std_17)
llama_test(test-fattn-mma-config)

add_executable(test-fa-tilerot test-fa-tilerot.cpp) # [TILEROT] GGML_CUDA_FA_KVROT stream-K partition (CPU only)
target_compile_features(test-fa-tilerot PRIVATE cxx_std_17)
llama_test(test-fa-tilerot)

add_executable(test-rpb-knobs test-rpb-knobs.cpp)
target_include_directories(test-rpb-knobs PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
target_compile_features(test-rpb-knobs PRIVATE cxx_std_17)
llama_test(test-rpb-knobs)

add_executable(test-dspark-head test-dspark-head.cpp)
target_include_directories(test-dspark-head PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(test-dspark-head PRIVATE cxx_std_17)
llama_test(test-dspark-head)

llama_build_and_test(test-fattn-alloc-route.cpp) # [#64] skips without a GPU backend
llama_build_and_test(test-fattn-bounded-prefill.cpp) # [#22/#29] forks one child per GGML_CUDA_PREFILL_KV_MIB arm; skips without a GPU backend
llama_build_and_test(test-mtp-chain-sample.cpp) # [#69] CPU always, the GPU when present
llama_build_and_test(test-spec-dev-accept.cpp) # [DEVACCEPT] p/q/RNG identity + async upload ring (CPU always, GPU when present)
llama_build_and_test(test-mtp-gpu-verify-pq.cpp) # exact p/q verification on backend multi-row sampled outputs (LLAMA_MTP_GPU_VERIFY=1)
llama_build_and_test(test-nano-hybrid-tree-pq.cpp) # confidence-gated 2-child hybrid tree gating + 200K exact p/q marginal proof
llama_build_and_test(test-mtp-batch-draft.cpp) # batched multi-slot MTP chain parity & isolation
llama_build_and_test(test-gdn-ingr-compact.cpp) # [#63] CPU always, the GPU when present
llama_build_and_test(test-draft-vocab-hot.cpp)
llama_build_and_test(test-draft-vocab-compact.cpp)
llama_build_and_test(test-nano-draft-shortlist.cpp)
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    llama_build_and_test(test-nano-shortlist-nucleus.cpp)
endif()
llama_build_and_test(test-spec-tree-light.cpp) # TREELITE-b: leaf layout, leaf conv window graph (CPU), leaf pick
llama_build_and_test(test-spec-tree-ctx.cpp) # LLAMA_SPEC_TREE_CTX: context-dependent tree width (threshold ramp, verify-cost budget)
llama_build_and_test(test-nmse-masked-inf.cpp)
if (NOT LLAMA_USE_SYSTEM_GGML)
    llama_build(test-moe-cache.cpp)
    if (GGML_CUDA)
        # The test compares the cache's budget grants against cudaMemGetInfo,
        # the same query the cache uses. On UMA devices (GB10, Jetson) the
        # backend device memory API reports /proc/meminfo instead, so the
        # reserve calculation must match the cache's own view.
        find_package(CUDAToolkit QUIET)
        if (CUDAToolkit_FOUND)
            target_compile_definitions(test-moe-cache PRIVATE GGML_CUDA=1)
            target_include_directories(test-moe-cache PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
            target_link_libraries(test-moe-cache PRIVATE CUDA::cudart)
        endif()
    endif()
    llama_test(test-moe-cache LABEL "main;backend")
    # The test exits 77 when no CUDA device is present. ctest only treats that
    # as a skip when SKIP_RETURN_CODE says so; without it, every CPU-only
    # runner records the skip as a failure.
    set_tests_properties(test-moe-cache PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
endif()

# Manual fixed-token model gate; needs model paths and input IDs supplied by the caller.
llama_build(test-moe-prefetch-model.cpp)
llama_build(test-kq-mask-host.cpp)   # host-KV KQ mask: -ngl 0 logits finite and equal to LLAMA_KQ_MASK_DEVICE=0 (gate runs it twice)

llama_build_and_test(test-moe-cache-fit.cpp)
llama_build_and_test(test-moe-r2-plan.cpp)   # route 2: card slots sized by real AI+ bytes
llama_build_and_test(test-moe-expert-keep.cpp) # [#215/#217] CPU-only expert keep policy
llama_build_and_test(test-decode-phase.cpp)     # one-shot decode tag gates the #217 trunk keep map
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS) # calls libllama/ggml internals that a Windows DLL does not export
    llama_build_and_test(test-fit-extra.cpp)
    llama_build_and_test(test-moe-tiers-load.cpp LINK llama) # a made-up model with its experts split into tiers loads and gives the answers of the unsplit one
    target_include_directories(test-moe-tiers-load PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-fit-placement.cpp) # where a start puts the experts and the draft layer, on a test card (no GPU, no model)
    llama_build_and_test(test-qwen4-moe-buckets.cpp LINK llama) # Qwen4 per-expert mixed-precision N-bucket (<=8) load/eval + legacy compat
    target_include_directories(test-qwen4-moe-buckets PRIVATE ${PROJECT_SOURCE_DIR}/src)
endif()
llama_build_and_test(test-nv-p0.cpp)
llama_build_and_test(test-moe-bank.cpp)
llama_build_and_test(test-moe-stream-admit.cpp)   # [INKSTREAM] admit-by-structure decision (pure)
target_include_directories(test-moe-stream-admit PRIVATE ${PROJECT_SOURCE_DIR}/src)
llama_build_and_test(test-moe-bucket.cpp)
llama_build_and_test(test-q4fast-v10-moe.cpp)
llama_build_and_test(test-moe-ai-rows.cpp)   # fork AIPFIX D2: host AI+ slab kernel vs reference
if (NOT GGML_BACKEND_DL AND GGML_CPU)
    llama_build_and_test(test-ai4-avx2.cpp test-ai4-avx2-levels.cpp)   # AI+ unit SIMD CPU path (GGML_CPU_AI4_AVX2) vs the reference path
    if (NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64|i[3-6]86")
        # only this helper TU; the test calls it after a runtime AVX2 + FMA check
        set_source_files_properties(test-ai4-avx2-levels.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
    endif()
endif()
llama_build_and_test(test-moe-iq-signs.cpp)   # compile-time IQ sign bytes vs runtime ksigns_iq2xs
llama_build_and_test(test-moe-cs-plan.cpp)   # fork AIPFIX: CPU-split planner greedy step + per-type probe cost table
llama_build_and_test(test-moe-swap-async-gate.cpp)   # GGML_MOE_SWAP_ASYNC_AUTO: blocking/async planner gate
llama_build_and_test(test-moe-swap-residency.cpp)    # GGML_MOE_SWAP_RESIDENCY_SCAN: scan == per-candidate lookup
llama_build_and_test(test-moe-cs-wait.cpp)   # fork CPUSPLIT88: CPU-split join wait rule + GGML_MOE_CPU_SPLIT_TIMEOUT_ABORT

# the internal ops of the MoE expert cache, on the devices that have them
llama_build_and_test(test-moe-cache-ops.cpp LINK ggml)

llama_build_and_test(test-backend-tensor.cpp LINK ggml)
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    llama_build_and_test(test-model-mmap.cpp)
    llama_build_and_test(test-moe-arena-layout.cpp) # which expert layouts the loader page-locks (no model)
endif()

if (BUILD_SHARED_LIBS AND NOT WIN32) # llama-mmap.cpp calls llama_moe_arena, which a Windows DLL does not export
    llama_build_and_test(test-llama-mmap.cpp ${PROJECT_SOURCE_DIR}/src/llama-impl.cpp ${PROJECT_SOURCE_DIR}/src/llama-mmap.cpp LABEL behavior)
    target_compile_definitions(test-llama-mmap PRIVATE LLAMA_BUILD)
elseif (NOT BUILD_SHARED_LIBS)
    llama_build_and_test(test-llama-mmap.cpp LABEL behavior)
endif()

llama_build_and_test(test-tiled-mulmat.cpp  LABEL "main behavior backend"  LINK ggml)
llama_build_and_test(test-model-load-cancel.cpp LABEL "model behavior")
llama_build_and_test(test-autorelease.cpp       LABEL "model behavior")
llama_build_and_test(test-backend-sampler.cpp   LABEL "model behavior backend")

if (APPLE)
    llama_build(test-rset-release.cpp)
    llama_build_and_test(test-host-buffer-release.cpp LINK ggml)
endif()

if (NOT GGML_BACKEND_DL AND GGML_CPU)
    # these tests use the backends directly and cannot be built with dynamic loading
    llama_build_and_test(test-barrier.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-fns.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-perf.cpp  LABEL "main behavior backend"  LINK ggml)
    target_include_directories(test-quantize-fns PRIVATE ../ggml/src)
    target_include_directories(test-quantize-perf PRIVATE ../ggml/src)
    llama_build_and_test(test-rope.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-col2im-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-conv-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-gelu-quick.cpp  LABEL "main behavior backend"  LINK ggml)
endif()

# fork: test the actual host dispatch against direct kernels; the reference build has explicit ISA flags.
if (NOT GGML_BACKEND_DL AND GGML_CPU AND TARGET ggml-cuda AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND NOT MSVC)
    foreach(isa avx2 scalar)
        set(LLAMA_TEST_NAME test-moe-cs-dispatch-${isa})
        llama_build(test-moe-ai-rows.cpp)
        target_compile_definitions(${LLAMA_TEST_NAME} PRIVATE MOE_CS_TEST_DISPATCH)
        target_link_libraries(${LLAMA_TEST_NAME} PRIVATE ggml-cuda ggml-cpu)
        target_compile_options(${LLAMA_TEST_NAME} PRIVATE -march=x86-64)
        if (isa STREQUAL "avx2")
            target_compile_options(${LLAMA_TEST_NAME} PRIVATE -mavx2 -mfma -mf16c -mbmi2)
        endif()
    endforeach()
    unset(LLAMA_TEST_NAME)
endif()

# fork MOEGAP: host expert pool bandwidth bench (not a ctest; run by hand on the target box)
if (NOT GGML_BACKEND_DL AND GGML_CPU AND TARGET ggml-cuda AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    llama_build(test-moe-cs-bw.cpp)
    target_link_libraries(test-moe-cs-bw PRIVATE ggml-cuda ggml-cpu)
    llama_build(test-moe-iq-rows.cpp)
    target_link_libraries(test-moe-iq-rows PRIVATE ggml-cuda ggml-cpu)
    llama_build(test-mxfp4-mt.cpp)
    target_link_libraries(test-mxfp4-mt PRIVATE ggml-cuda ggml-cpu)
    target_compile_definitions(test-mxfp4-mt PRIVATE TEST_MOE_CS)
endif()

# fork ONEGRAPH (#101): doorbell handshake of ggml_moe_og_slots vs a host worker (not a ctest: needs a GPU)
if (TARGET ggml-cuda)
    llama_build(test-moe-onegraph.cpp)
    if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
        llama_build(test-moe-og-exact.cpp)
        target_include_directories(test-moe-og-exact PRIVATE ${PROJECT_SOURCE_DIR}/src)
    endif()
    llama_build(test-moe-og-pfremap.cpp) # fork PFPRIOR: prefetch submit with the split-bank remap table (needs a GPU)
endif()

# libmtmd
llama_build_and_test(test-mtmd-c-api.c  LABEL behavior  LINK mtmd)

llama_build_and_test(test-mtmd-impl.cpp  LABEL behavior  LINK mtmd)

llama_build_and_test(test-mtmd-model.cpp  LABEL "behavior backend"  LINK mtmd)

llama_build_and_test(test-vision-dyn-vram.cpp  LABEL behavior  LINK mtmd llama-common)

# --mmproj-on-demand: flags, effective modes, mtmd API, 0 B release cycles (optional args: model.gguf mmproj.gguf image)
llama_build_and_test(test-mmproj-ondemand.cpp  LABEL behavior  LINK mtmd llama-common)

# --mmproj-stream: flags, chunk placement, streamed vs direct graphs (optional args: mmproj.gguf image [image ...])
llama_build_and_test(test-mmproj-stream.cpp  LABEL "behavior backend"  LINK mtmd llama-common)

# GGUF model data fetcher library for tests that need real model metadata
# Only compile when cpp-httplib has SSL support (CPPHTTPLIB_OPENSSL_SUPPORT)
if (TARGET cpp-httplib)
    get_target_property(_cpp_httplib_defs cpp-httplib INTERFACE_COMPILE_DEFINITIONS)
    if (_cpp_httplib_defs MATCHES "CPPHTTPLIB_OPENSSL_SUPPORT")
        add_library(gguf-model-data STATIC gguf-model-data.cpp)
        target_link_libraries(gguf-model-data PRIVATE llama-common cpp-httplib)
        target_include_directories(gguf-model-data PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

        add_executable(test-gguf-model-data test-gguf-model-data.cpp)
        target_link_libraries(test-gguf-model-data PRIVATE gguf-model-data llama-common)
        llama_test(test-gguf-model-data  LABEL "model behavior")

        # test-quant-type-selection requires gguf-model-data for remote model metadata
        llama_build_and_test(test-quant-type-selection.cpp  LABEL "model behavior"  LINK llama)
        target_link_libraries(test-quant-type-selection PRIVATE gguf-model-data)
        target_compile_definitions(test-quant-type-selection PRIVATE
            SNAPSHOT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/snapshots")
    endif()
endif()

# dummy executable - not installed
get_filename_component(TEST_TARGET test-c.c NAME_WE)
add_executable(${TEST_TARGET} test-c.c)
target_link_libraries(${TEST_TARGET} PRIVATE llama)

# TurboQuant WHT round-trip test (links ggml turbo codec symbols via llama)
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS) # calls libllama/ggml internals that a Windows DLL does not export
    llama_build_and_test(test-turbo-quant.c LABEL "turbo")
    llama_build_and_test(test-drama3-rope.cpp)
endif()

if (NOT LLAMA_USE_SYSTEM_GGML)
    # Needs non-public ggml-impl.h
    llama_build_and_test(test-gguf.cpp  LABEL behavior  LINK ggml)

    # Needs non-public ggml{,-backend}-impl.h
    llama_build_and_test(test-alloc.cpp  LABEL "behavior backend"  LINK ggml)
endif()

llama_build(test-export-graph-ops.cpp)
if (TARGET gguf-model-data)
    target_link_libraries(test-export-graph-ops PRIVATE gguf-model-data)
    target_compile_definitions(test-export-graph-ops PRIVATE LLAMA_HF_FETCH)
endif()

if (NOT LLAMA_USE_SYSTEM_GGML AND (NOT WIN32 OR NOT BUILD_SHARED_LIBS)) # llama_log_internal is not exported from a Windows DLL
    add_executable(test-ple-cache test-ple-cache.cpp ../src/llama-ple-cache.cpp ../src/llama-moe-arena.cpp ../src/llama-moe-nvme-stripe.cpp)
    target_link_libraries(test-ple-cache PRIVATE llama ggml ggml-cpu ggml-base)
    target_compile_features(test-ple-cache PRIVATE cxx_std_17)
    llama_test(test-ple-cache LABEL "main;cpu")

    add_executable(test-moe-arena test-moe-arena.cpp ../src/llama-moe-arena.cpp ../src/llama-moe-nvme-stripe.cpp)
    target_link_libraries(test-moe-arena PRIVATE llama ggml ggml-cpu ggml-base)
    target_compile_features(test-moe-arena PRIVATE cxx_std_17)
    llama_test(test-moe-arena LABEL "main;cpu")
    llama_test(test-moe-arena NAME test-moe-arena-thp ARGS --thp LABEL "main;cpu")
    llama_test(test-moe-arena NAME test-moe-arena-ram ARGS --ram LABEL "main;cpu")

    # LLAMA_MOE_ARENA_STRIPE=1: arena load through the two-copy stripe reader (temp files)
    add_executable(test-moe-arena-stripe test-moe-arena-stripe.cpp ../src/llama-moe-arena.cpp ../src/llama-moe-nvme-stripe.cpp)
    target_link_libraries(test-moe-arena-stripe PRIVATE llama ggml ggml-cpu ggml-base)
    target_include_directories(test-moe-arena-stripe PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_compile_features(test-moe-arena-stripe PRIVATE cxx_std_17)
    llama_test(test-moe-arena-stripe LABEL "main;cpu")
endif()

if (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT LLAMA_USE_SYSTEM_GGML)
    add_executable(test-mmap-prefetch test-mmap-prefetch.cpp ../src/llama-mmap.cpp ../src/llama-ple-prefetch.cpp)
    target_link_libraries(test-mmap-prefetch PRIVATE llama ggml-cpu ggml-base)
    target_link_options(test-mmap-prefetch PRIVATE "LINKER:--wrap=mmap" "LINKER:--wrap=posix_madvise" "LINKER:--wrap=madvise" "LINKER:--wrap=pread" "LINKER:--wrap=posix_fadvise" "LINKER:--wrap=mincore" "LINKER:--wrap=_ZN15llama_moe_arena16available_memoryEv")
    target_include_directories(test-mmap-prefetch PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_compile_features(test-mmap-prefetch PRIVATE cxx_std_17)
    llama_test(test-mmap-prefetch LABEL "main;cpu")
endif()

# fork (R4, NEXTPF): next-layer expert prefetch worker and bookkeeping, CPU only
add_executable(test-moe-prefetch test-moe-prefetch.cpp ../src/llama-moe-prefetch.cpp)
target_link_libraries(test-moe-prefetch PRIVATE ggml-base Threads::Threads)
target_compile_features(test-moe-prefetch PRIVATE cxx_std_17)
llama_test(test-moe-prefetch LABEL "main;cpu")

if (UNIX AND NOT LLAMA_USE_SYSTEM_GGML)
    # safety: --load-mode dio reads through a plain bounce buffer and gives the same bytes as mmap
    add_executable(test-dio-bounce test-dio-bounce.cpp)
    target_link_libraries(test-dio-bounce PRIVATE llama ggml-base)
    target_compile_features(test-dio-bounce PRIVATE cxx_std_17)
    llama_test(test-dio-bounce LABEL "main;cpu")
    llama_test(test-dio-bounce NAME test-aligned-alloc LABEL "main;cpu" ARGS --alloc-only)
    set_tests_properties(test-dio-bounce PROPERTIES SKIP_RETURN_CODE 77)
endif()

if (UNIX)
    add_executable(test-moe-generation-profile test-moe-generation-profile.cpp)
    target_compile_features(test-moe-generation-profile PRIVATE cxx_std_17)
    llama_test(test-moe-generation-profile LABEL "main")
endif()

llama_build_and_test(test-gdn-conv-norm.cpp)
set_tests_properties(test-gdn-conv-norm PROPERTIES SKIP_RETURN_CODE 77)

add_executable(test-tensor-split-kld test-tensor-split-kld.cpp)
target_link_libraries(test-tensor-split-kld PRIVATE ggml ggml-base)
target_include_directories(test-tensor-split-kld PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
target_compile_features(test-tensor-split-kld PRIVATE cxx_std_17)
llama_test(test-tensor-split-kld LABEL "cuda")
set_tests_properties(test-tensor-split-kld PROPERTIES SKIP_RETURN_CODE 77)

llama_build(test-tensor-split-opdiff.cpp) # [TSPMAX-B2] per-op 1-card vs -sm tensor diff tool (needs -m MODEL [-f WIKI])
target_include_directories(test-tensor-split-opdiff PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
llama_build_and_test(test-ait-format.cpp)
llama_build_and_test(test-ai4-u2.cpp)
llama_build_and_test(test-ai4-turbo-ids-route.cpp)   # [TURBO-IDS] direct-ids routing math vs the ids_helper contract (CPU only)
llama_build_and_test(test-graph-share-class.cpp)   # [GRAPHSHARE] topology class of a captured CUDA graph (CPU only)
target_include_directories(test-graph-share-class PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
llama_build_and_test(test-head-topk-match.cpp)   # [HEADTOPK] LM-head -> top-k graph matcher (CPU only)
target_include_directories(test-head-topk-match PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
llama_build_and_test(test-ai65nl-cpu.cpp)
# AIT4V and AIT5V weights in host memory: MUL_MAT and MUL_MAT_ID against the decoded weights
llama_build_and_test(test-aitv-cpu.cpp)
llama_build_and_test(test-gguf-deprecated-ai.cpp)
llama_build_and_test(test-gguf-typemap.cpp)   # [TYPEMAP] upstream on-disk type IDs mapped at load (CPU only)

# [TRACEREPLAY] CPU-only tests of scripts/agentic-trace-replay.py (fake server, no model)
find_package(Python3 COMPONENTS Interpreter QUIET)
if (Python3_Interpreter_FOUND)
    add_test(NAME test-agentic-trace-replay COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_CURRENT_SOURCE_DIR}/test-agentic-trace-replay.py)
    set_tests_properties(test-agentic-trace-replay PROPERTIES LABELS "main;cpu")
endif()

llama_build_and_test(test-i8qk-ext-cpu.cpp LABEL "cpu" LINK ggml-base)
if (NOT LLAMA_USE_SYSTEM_GGML AND GGML_CPU)
    add_executable(test-sjkvarn-verify-cpu test-sjkvarn-verify-cpu.cpp)
    target_link_libraries(test-sjkvarn-verify-cpu PRIVATE ggml-cpu ggml-base)
    target_include_directories(test-sjkvarn-verify-cpu PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    target_compile_features(test-sjkvarn-verify-cpu PRIVATE cxx_std_17)
    llama_test(test-sjkvarn-verify-cpu LABEL "main;cpu")
endif()

if (GGML_CUDA AND NOT GGML_BACKEND_DL) # test-magic2-v2 links ggml-cuda directly (a MODULE under GGML_BACKEND_DL)
    enable_language(CUDA)
    add_executable(test-magic2-v2 test-magic2-v2.cu)
    target_link_libraries(test-magic2-v2 PRIVATE ggml-base ggml-cuda)
    set_target_properties(test-magic2-v2 PROPERTIES CUDA_STANDARD 17 CUDA_ARCHITECTURES 86)
    llama_test(test-magic2-v2 LABEL "cuda")
    set_tests_properties(test-magic2-v2 PROPERTIES SKIP_RETURN_CODE 77)

    if (NOT (WIN32 AND BUILD_SHARED_LIBS)) # internal nvfp4-w8a8-pf launchers are not exported from a DLL
        add_executable(test-nvfp4-w8a8-pf test-nvfp4-w8a8-pf.cu)
        target_link_libraries(test-nvfp4-w8a8-pf PRIVATE ggml ggml-base ggml-cuda ggml-cpu)
        target_include_directories(test-nvfp4-w8a8-pf PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda ${PROJECT_SOURCE_DIR}/ggml/src)
        set_target_properties(test-nvfp4-w8a8-pf PROPERTIES CUDA_STANDARD 17)
        llama_test(test-nvfp4-w8a8-pf LABEL "cuda")
        set_tests_properties(test-nvfp4-w8a8-pf PROPERTIES SKIP_RETURN_CODE 77)
        add_test(NAME test-nvfp4-w8a8-pf-legacy COMMAND $<TARGET_FILE:test-nvfp4-w8a8-pf> --expect-disabled)
        set_tests_properties(test-nvfp4-w8a8-pf-legacy PROPERTIES
            ENVIRONMENT "LLAMA_DEFAULTS=legacy" SKIP_RETURN_CODE 77 LABELS cuda)
        add_test(NAME test-nvfp4-w8a8-pf-killswitch COMMAND $<TARGET_FILE:test-nvfp4-w8a8-pf> --expect-disabled)
        set_tests_properties(test-nvfp4-w8a8-pf-killswitch PROPERTIES
            ENVIRONMENT "GGML_CUDA_NVFP4_W8A8_PF=0" SKIP_RETURN_CODE 77 LABELS cuda)
        add_test(NAME test-nvfp4-w8a8-pf-legacy-override COMMAND $<TARGET_FILE:test-nvfp4-w8a8-pf> --expect-enabled)
        set_tests_properties(test-nvfp4-w8a8-pf-legacy-override PROPERTIES
            ENVIRONMENT "LLAMA_DEFAULTS=legacy;GGML_CUDA_NVFP4_W8A8_PF=1" SKIP_RETURN_CODE 77 LABELS cuda)
        add_test(NAME test-nvfp4-w8a8-pf-strips COMMAND $<TARGET_FILE:test-nvfp4-w8a8-pf> --test-strips)
        set_tests_properties(test-nvfp4-w8a8-pf-strips PROPERTIES
            ENVIRONMENT "GGML_CUDA_NVFP4_W8A8_PF_STRIP_MB=16" SKIP_RETURN_CODE 77 LABELS cuda)
    endif()

    add_executable(bench-prefill-glue bench-prefill-glue.cu)
    target_link_libraries(bench-prefill-glue PRIVATE ggml-base ggml-cuda)
    target_include_directories(bench-prefill-glue PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda ${PROJECT_SOURCE_DIR}/ggml/src)
    set_target_properties(bench-prefill-glue PROPERTIES CUDA_STANDARD 17 CUDA_ARCHITECTURES 86)
    add_executable(bench-i8qk-unblock bench-i8qk-unblock.cu)
    target_link_libraries(bench-i8qk-unblock PRIVATE ggml ggml-base ggml-cpu ggml-cuda)
    target_include_directories(bench-i8qk-unblock PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
    set_target_properties(bench-i8qk-unblock PROPERTIES CUDA_STANDARD 17 CUDA_ARCHITECTURES 86)

    add_executable(bench-sjkvarn-verify bench-sjkvarn-verify.cu)
    target_link_libraries(bench-sjkvarn-verify PRIVATE ggml ggml-base ggml-cuda ggml-cpu)
    target_include_directories(bench-sjkvarn-verify PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/include)
    set_target_properties(bench-sjkvarn-verify PROPERTIES CUDA_STANDARD 17 CUDA_ARCHITECTURES 86)

    add_executable(bench-nano-q8mv bench-nano-q8mv.cu)
    target_link_libraries(bench-nano-q8mv PRIVATE ggml ggml-base ggml-cuda)
    target_include_directories(bench-nano-q8mv PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda ${PROJECT_SOURCE_DIR}/ggml/include)
    if (DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "")
        set_target_properties(bench-nano-q8mv PROPERTIES CUDA_STANDARD 17)
    else()
        set_target_properties(bench-nano-q8mv PROPERTIES CUDA_STANDARD 17 CUDA_ARCHITECTURES 86)
    endif()

    add_executable(bench-nano-fpmv bench-nano-fpmv.cu)
    target_link_libraries(bench-nano-fpmv PRIVATE ggml ggml-base ggml-cuda CUDA::cublas)
    target_include_directories(bench-nano-fpmv PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda ${PROJECT_SOURCE_DIR}/ggml/include)
    if (DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "")
        set_target_properties(bench-nano-fpmv PROPERTIES CUDA_STANDARD 17)
    else()
        set_target_properties(bench-nano-fpmv PROPERTIES CUDA_STANDARD 17 CUDA_ARCHITECTURES 86)
    endif()

    # GDP_NET prefill parity (split-BF16 / TF32 WY vs the sequential kernel) and timing; GPU only, not a ctest
    add_executable(bench-gdp-wy-bf16 bench-gdp-wy-bf16.cpp)
    target_link_libraries(bench-gdp-wy-bf16 PRIVATE ggml ggml-base ggml-cuda)
    target_compile_features(bench-gdp-wy-bf16 PRIVATE cxx_std_17)

    add_executable(test-nano-graph-sync test-nano-graph-sync.cu)
    target_link_libraries(test-nano-graph-sync PRIVATE llama ggml ggml-base ggml-cuda)
    target_include_directories(test-nano-graph-sync PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda ${PROJECT_SOURCE_DIR}/ggml/include)
    if (DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "")
        set_target_properties(test-nano-graph-sync PROPERTIES CUDA_STANDARD 17)
    else()
        set_target_properties(test-nano-graph-sync PROPERTIES CUDA_STANDARD 17 CUDA_ARCHITECTURES 86)
    endif()
    llama_test(test-nano-graph-sync LABEL "cuda")
    set_tests_properties(test-nano-graph-sync PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(test-allreduce-graph test-allreduce-graph.cu)
    target_link_libraries(test-allreduce-graph PRIVATE ggml ggml-base ggml-cuda)
    target_include_directories(test-allreduce-graph PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda ${PROJECT_SOURCE_DIR}/ggml/src)
    if (DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "")
        set_target_properties(test-allreduce-graph PROPERTIES CUDA_STANDARD 17)
    else()
        set_target_properties(test-allreduce-graph PROPERTIES CUDA_STANDARD 17 CUDA_ARCHITECTURES 86)
    endif()
    llama_test(test-allreduce-graph LABEL "cuda" ARGS --replays 320)
    set_tests_properties(test-allreduce-graph PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(test-allreduce-fuse test-allreduce-fuse.cu)
    target_link_libraries(test-allreduce-fuse PRIVATE ggml ggml-base ggml-cuda)
    target_include_directories(test-allreduce-fuse PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda ${PROJECT_SOURCE_DIR}/ggml/src)
    set_target_properties(test-allreduce-fuse PROPERTIES CUDA_STANDARD 17 CUDA_ARCHITECTURES 86)
    llama_test(test-allreduce-fuse LABEL "cuda")
    set_tests_properties(test-allreduce-fuse PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(test-ait1v-verify test-ait1v-verify.cu)
    target_link_libraries(test-ait1v-verify PRIVATE ggml ggml-base ggml-cuda CUDA::cudart)
    target_include_directories(test-ait1v-verify PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda ${PROJECT_SOURCE_DIR}/ggml/src)
    if (DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "")
        set_target_properties(test-ait1v-verify PROPERTIES CUDA_STANDARD 17)
    else()
        set_target_properties(test-ait1v-verify PROPERTIES CUDA_STANDARD 17 CUDA_ARCHITECTURES 86)
    endif()
    llama_test(test-ait1v-verify LABEL "cuda")
    set_tests_properties(test-ait1v-verify PROPERTIES SKIP_RETURN_CODE 77)

    if (GGML_CUDA_GRAPHS)
        add_executable(test-whole-graph test-whole-graph.cpp)
        target_link_libraries(test-whole-graph PRIVATE ggml ggml-base ggml-cuda)
        target_include_directories(test-whole-graph PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
        target_compile_features(test-whole-graph PRIVATE cxx_std_17)
        llama_test(test-whole-graph LABEL "cuda")
        set_tests_properties(test-whole-graph PROPERTIES SKIP_RETURN_CODE 77)
    endif()

    add_executable(test-ai4-decode-fast-balanced test-ai4-decode-fast-balanced.cpp)
    target_link_libraries(test-ai4-decode-fast-balanced PRIVATE ggml ggml-base ggml-cuda CUDA::cudart)
    target_include_directories(test-ai4-decode-fast-balanced PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    target_compile_features(test-ai4-decode-fast-balanced PRIVATE cxx_std_17)
    llama_test(test-ai4-decode-fast-balanced LABEL "cuda")
    set_tests_properties(test-ai4-decode-fast-balanced PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(test-head2-q6k test-head2-q6k.cpp)
    target_link_libraries(test-head2-q6k PRIVATE ggml ggml-base ggml-cuda)
    target_include_directories(test-head2-q6k PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    target_compile_features(test-head2-q6k PRIVATE cxx_std_17)
    llama_test(test-head2-q6k LABEL "cuda")
    set_tests_properties(test-head2-q6k PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(test-ait-fuse test-ait-fuse.cpp)
    target_link_libraries(test-ait-fuse PRIVATE ggml ggml-base ggml-cuda)
    target_include_directories(test-ait-fuse PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    target_compile_features(test-ait-fuse PRIVATE cxx_std_17)
    llama_test(test-ait-fuse LABEL "cuda")
    set_tests_properties(test-ait-fuse PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(test-aitv-prompt-act test-aitv-prompt-act.cpp)
    target_link_libraries(test-aitv-prompt-act PRIVATE ggml ggml-base ggml-cuda)
    target_compile_features(test-aitv-prompt-act PRIVATE cxx_std_17)
    llama_test(test-aitv-prompt-act LABEL "cuda")
    set_tests_properties(test-aitv-prompt-act PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(test-gdn-gates-fast test-gdn-gates-fast.cpp)
    target_link_libraries(test-gdn-gates-fast PRIVATE ggml ggml-base ggml-cuda)
    target_include_directories(test-gdn-gates-fast PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    target_compile_features(test-gdn-gates-fast PRIVATE cxx_std_17)
    llama_test(test-gdn-gates-fast LABEL "cuda")
    set_tests_properties(test-gdn-gates-fast PROPERTIES SKIP_RETURN_CODE 77)
    llama_test(test-gdn-gates-fast NAME test-gdn-gates-wide LABEL "cuda" ARGS --planar)
    set_tests_properties(test-gdn-gates-wide PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT "GGML_CUDA_AMP_GATES_WIDE=1")
endif()

# Pure-CPU verification harness for prefill-glue numerics (zero CUDA runtime / GPU device usage)
add_executable(test-prefill-glue-cpu test-prefill-glue-cpu.cpp)
target_link_libraries(test-prefill-glue-cpu PRIVATE ggml-base)
target_include_directories(test-prefill-glue-cpu PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda ${PROJECT_SOURCE_DIR}/ggml/src)
target_compile_features(test-prefill-glue-cpu PRIVATE cxx_std_17)
llama_test(test-prefill-glue-cpu LABEL "main;cpu")

# Pure-CPU verification harness for runtime activation & prefill optimizations (zero CUDA calls)
add_executable(test-ai-act-opt-cpu test-ai-act-opt-cpu.cpp)
target_link_libraries(test-ai-act-opt-cpu PRIVATE ggml-base)
target_include_directories(test-ai-act-opt-cpu PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda ${PROJECT_SOURCE_DIR}/ggml/src)
target_compile_features(test-ai-act-opt-cpu PRIVATE cxx_std_17)
llama_test(test-ai-act-opt-cpu LABEL "main;cpu")

if (GGML_CPU)
    # Pure-CPU verification harness for LLAMA_NANO_MMID2 routed-expert MUL_MAT_ID kernels (zero CUDA calls, DL-safe)
    add_executable(test-nano-mmid2-cpu test-nano-mmid2-cpu.cpp)
    target_link_libraries(test-nano-mmid2-cpu PRIVATE ggml ggml-base)
    target_include_directories(test-nano-mmid2-cpu PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda ${PROJECT_SOURCE_DIR}/ggml/src)
    target_compile_features(test-nano-mmid2-cpu PRIVATE cxx_std_17)
    llama_test(test-nano-mmid2-cpu LABEL "main;cpu")
endif()

# Pure-CPU verification harness for LLAMA_NANO_MMID_DOWN large-K MXFP4 MUL_MAT_ID kernel
add_executable(test-mmid-mxfp4-down-cpu test-mmid-mxfp4-down-cpu.cpp)
target_link_libraries(test-mmid-mxfp4-down-cpu PRIVATE ggml-base)
target_include_directories(test-mmid-mxfp4-down-cpu PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda ${PROJECT_SOURCE_DIR}/ggml/src)
target_compile_features(test-mmid-mxfp4-down-cpu PRIVATE cxx_std_17)
llama_test(test-mmid-mxfp4-down-cpu LABEL "main;cpu")

add_executable(test-moe-smem-compact test-moe-smem-compact.cpp)
target_link_libraries(test-moe-smem-compact PRIVATE ggml-base)
target_include_directories(test-moe-smem-compact PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda ${PROJECT_SOURCE_DIR}/ggml/src)
target_compile_features(test-moe-smem-compact PRIVATE cxx_std_17)
llama_test(test-moe-smem-compact LABEL "main;cpu")

# Pure-CPU verification harness for NANO-CLIMB Unit B helpers (flag parsing, view-chain provenance, edge guards, cache key)
add_executable(test-nano-hc-tail-cpu test-nano-hc-tail-cpu.cpp)
target_link_libraries(test-nano-hc-tail-cpu PRIVATE ggml-base)
target_include_directories(test-nano-hc-tail-cpu PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda ${PROJECT_SOURCE_DIR}/ggml/src)
target_compile_features(test-nano-hc-tail-cpu PRIVATE cxx_std_17)
llama_test(test-nano-hc-tail-cpu LABEL "main;cpu")

# Pure-CPU verification harness for GPU-side causal & sliding-window mask generation (zero CUDA calls)
add_executable(test-gpu-mask-cpu test-gpu-mask-cpu.cpp)
target_link_libraries(test-gpu-mask-cpu PRIVATE ggml-base)
target_include_directories(test-gpu-mask-cpu PRIVATE ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/include)
target_compile_features(test-gpu-mask-cpu PRIVATE cxx_std_17)
llama_test(test-gpu-mask-cpu LABEL "main;cpu")

# LLAMA_KQ_POSMASK: position-compare mask descriptor vs the host mask rule, and the kernel's ballot packing (CPU only)
add_executable(test-pos-mask test-pos-mask.cpp)
target_link_libraries(test-pos-mask PRIVATE ggml-base)
target_include_directories(test-pos-mask PRIVATE ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/include)
target_compile_features(test-pos-mask PRIVATE cxx_std_17)
llama_test(test-pos-mask LABEL "main;cpu")

add_executable(test-topk-bisect test-topk-bisect.cpp)
target_compile_features(test-topk-bisect PRIVATE cxx_std_17)
llama_test(test-topk-bisect LABEL "main;cpu")

# Pure-CPU regression test for per-graph backend sampler input isolation across VGRAPH slots
if (NOT WIN32)
    add_executable(test-sampler-vgraph-cpu test-sampler-vgraph-cpu.cpp)
    target_link_libraries(test-sampler-vgraph-cpu PRIVATE llama ggml ggml-base)
    target_include_directories(test-sampler-vgraph-cpu PRIVATE ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/include)
    target_compile_features(test-sampler-vgraph-cpu PRIVATE cxx_std_17)
    llama_test(test-sampler-vgraph-cpu LABEL "main;cpu")
endif()

# Pure-CPU verification harness for GPU Tail Speculative Draft-Ahead (zero CUDA calls)
add_executable(test-mtp-draft-ahead-cpu test-mtp-draft-ahead-cpu.cpp)
target_link_libraries(test-mtp-draft-ahead-cpu PRIVATE ggml-base)
target_include_directories(test-mtp-draft-ahead-cpu PRIVATE ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/include)
target_compile_features(test-mtp-draft-ahead-cpu PRIVATE cxx_std_17)
llama_test(test-mtp-draft-ahead-cpu LABEL "main;cpu")

# CPU regression test for hybrid KV input skip_kq_mask / non-host draft-ahead mask
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS) # calls libllama/ggml internals that a Windows DLL does not export
    llama_build_and_test(test-mtp-draft-ahead-mask.cpp LABEL "main")
    target_include_directories(test-mtp-draft-ahead-mask PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
endif()

# CPU parity test for exact p/q GPU draft-ahead acceptance & anchor prediction (LLAMA_MTP_AHEAD_EXACT_PQ=1)
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS) # calls libllama/ggml internals that a Windows DLL does not export
    llama_build_and_test(test-mtp-draft-ahead-pq.cpp LABEL "main")
endif()

# GRAMPQ: p/q draft verification under a grammar follows the plain grammar sampling law (CPU, no model file)
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS) # calls libllama internals that a Windows DLL does not export
    llama_build_and_test(test-sampler-grammar-pq.cpp LABEL "main")
    llama_build_and_test(test-sampler-grammar-pq.cpp NAME test-sampler-grammar-pq-off LABEL "main" ARGS off)
    llama_build_and_test(test-sampler-grammar-pq.cpp NAME test-sampler-grammar-pq-word LABEL "main" ARGS on on)
    llama_build_and_test(test-sampler-grammar-pq.cpp NAME test-sampler-grammar-pq-none LABEL "main" ARGS off none)
    llama_build_and_test(test-sampler-grammar-pq.cpp NAME test-sampler-grammar-pq-zeros LABEL "main" ARGS off 00)
    llama_build_and_test(test-sampler-grammar-pq.cpp NAME test-sampler-grammar-pq-zero-point LABEL "main" ARGS off 0.0)
    llama_build_and_test(test-sampler-grammar-pq.cpp NAME test-sampler-grammar-pq-space LABEL "main" ARGS off " off")
endif()
# LLAMA_LSA_PAGE_SUM compact page summaries: codec, CPU op, writer/score/select parity (GPU == CPU bits when a GPU is
# present), config, recall@k; --bench (CUDA builds) times the pick paths per layer
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS) # calls libllama internals that a Windows DLL does not export
    set(TEST_LSA_PAGE_SUM_SRC test-lsa-page-sum.cpp)
    if (GGML_CUDA AND NOT GGML_BACKEND_DL)
        list(APPEND TEST_LSA_PAGE_SUM_SRC test-lsa-page-sum-cuda.cu)
    endif()
    add_executable(test-lsa-page-sum ${TEST_LSA_PAGE_SUM_SRC})
    target_link_libraries(test-lsa-page-sum PRIVATE llama ggml ggml-base)
    target_include_directories(test-lsa-page-sum PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/include)
    target_compile_features(test-lsa-page-sum PRIVATE cxx_std_17)
    if (GGML_CUDA AND NOT GGML_BACKEND_DL)
        target_link_libraries(test-lsa-page-sum PRIVATE ggml-cuda ggml-cpu)
        target_compile_definitions(test-lsa-page-sum PRIVATE LSA_PAGE_SUM_CUDA)
        if (DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "")
            set_target_properties(test-lsa-page-sum PROPERTIES CUDA_STANDARD 17)
        else()
            set_target_properties(test-lsa-page-sum PROPERTIES CUDA_STANDARD 17 CUDA_ARCHITECTURES 86)
        endif()
    endif()
    llama_test(test-lsa-page-sum ARGS --test LABEL "turbo")
endif()
# Split-head LSA parity harness (runs on 2 CUDA GPUs if present, else 2 CPU backends via meta device)
add_executable(test-lsa-headsplit test-lsa-headsplit.cpp)
target_link_libraries(test-lsa-headsplit PRIVATE ggml ggml-base)
target_include_directories(test-lsa-headsplit PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/include)
target_compile_features(test-lsa-headsplit PRIVATE cxx_std_17)
llama_test(test-lsa-headsplit LABEL "main;cpu")
set_tests_properties(test-lsa-headsplit PROPERTIES SKIP_RETURN_CODE 77)

# Pure-CPU verification harness for Muse Glimmer 1.5 SJKV128 head-pair LSA gate and indexing math parity
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS) # calls libllama internals that a Windows DLL does not export
    add_executable(test-glimmer-lsa-pair128 test-glimmer-lsa-pair128.cpp)
    target_link_libraries(test-glimmer-lsa-pair128 PRIVATE llama ggml ggml-base)
    target_include_directories(test-glimmer-lsa-pair128 PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/include)
    target_compile_features(test-glimmer-lsa-pair128 PRIVATE cxx_std_17)
    llama_test(test-glimmer-lsa-pair128 LABEL "main;cpu")
    # GLIMLSA-RES: SJKV128 decode-split follower marker + resident 128-cell block pick
    add_executable(test-glimlsa-resident test-glimlsa-resident.cpp)
    target_link_libraries(test-glimlsa-resident PRIVATE llama ggml ggml-base)
    target_include_directories(test-glimlsa-resident PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/include)
    target_compile_features(test-glimlsa-resident PRIVATE cxx_std_17)
    llama_test(test-glimlsa-resident LABEL "main;cpu")
endif()

# Pure-CPU verification harness for [NANO-HC-FUSE] multi-token HC residual + RMSNorm fusion
add_executable(test-hc-fuse-cpu test-hc-fuse-cpu.cpp)
target_link_libraries(test-hc-fuse-cpu PRIVATE ggml-base)
target_include_directories(test-hc-fuse-cpu PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda ${PROJECT_SOURCE_DIR}/ggml/src)
target_compile_features(test-hc-fuse-cpu PRIVATE cxx_std_17)
llama_test(test-hc-fuse-cpu LABEL "main;cpu")

# Pure-CPU verification harness for [NANO-SMALLOPS] fusions (bucket remap, HC ext, softcap ReLU^2 + S128 prep)
add_executable(test-nano-smallops-cpu test-nano-smallops-cpu.cpp)
target_link_libraries(test-nano-smallops-cpu PRIVATE ggml)
target_include_directories(test-nano-smallops-cpu PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/src)
target_compile_features(test-nano-smallops-cpu PRIVATE cxx_std_17)
llama_test(test-nano-smallops-cpu LABEL "main;cpu")

# Pure-CPU & host-emulation verification harness for [TOPK_HIST_DIRECT]
add_executable(test-topk-hist-direct-cpu test-topk-hist-direct-cpu.cpp)
target_link_libraries(test-topk-hist-direct-cpu PRIVATE ggml-base)
target_include_directories(test-topk-hist-direct-cpu PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda ${PROJECT_SOURCE_DIR}/ggml/src)
target_compile_features(test-topk-hist-direct-cpu PRIVATE cxx_std_17)
llama_test(test-topk-hist-direct-cpu LABEL "main;cpu")

# [TOPK_BITMAP_COMPACT] host model of the bitmap compaction vs a sort/unique oracle; GPU parity when ggml-cuda is linked
add_executable(test-topk-bitmap-compact test-topk-bitmap-compact.cpp)
target_include_directories(test-topk-bitmap-compact PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda ${PROJECT_SOURCE_DIR}/ggml/src)
target_compile_features(test-topk-bitmap-compact PRIVATE cxx_std_17)
if (GGML_CUDA AND NOT GGML_BACKEND_DL AND NOT (WIN32 AND BUILD_SHARED_LIBS)) # the launcher is not exported from a DLL
    find_package(CUDAToolkit QUIET)
    if (CUDAToolkit_FOUND)
        target_compile_definitions(test-topk-bitmap-compact PRIVATE GGML_USE_CUDA)
        target_link_libraries(test-topk-bitmap-compact PRIVATE ggml-base ggml-cuda CUDA::cudart)
    endif()
endif()
llama_test(test-topk-bitmap-compact LABEL "main;cpu")

# Pure-CPU & host-emulation verification harness for DSA prefill indexer (mrange + sub-tile + packed mask + radix top-2048)
add_executable(test-nano-idx-prefill-cpu test-nano-idx-prefill-cpu.cpp)
target_link_libraries(test-nano-idx-prefill-cpu PRIVATE ggml)
target_include_directories(test-nano-idx-prefill-cpu PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda ${PROJECT_SOURCE_DIR}/ggml/src)
target_compile_features(test-nano-idx-prefill-cpu PRIVATE cxx_std_17)
llama_test(test-nano-idx-prefill-cpu LABEL "main;cpu")

# Pure-CPU mathematical equivalence verification harness for [UNION-SFA]
add_executable(test-union-sfa-cpu test-union-sfa-cpu.cpp)
target_link_libraries(test-union-sfa-cpu PRIVATE ggml-base)
target_include_directories(test-union-sfa-cpu PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda ${PROJECT_SOURCE_DIR}/ggml/src)
target_compile_features(test-union-sfa-cpu PRIVATE cxx_std_17)
llama_test(test-union-sfa-cpu LABEL "main;cpu")
if (GGML_CUDA)
    # GPU parity & physical FP32-skip verification harness for runtime activation & prefill optimizations
    add_executable(test-ai-act-opt-gpu test-ai-act-opt-gpu.cpp)
    target_link_libraries(test-ai-act-opt-gpu PRIVATE ggml)
    target_include_directories(test-ai-act-opt-gpu PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda ${PROJECT_SOURCE_DIR}/ggml/src)
    target_compile_features(test-ai-act-opt-gpu PRIVATE cxx_std_17)

    # GPU parity, quality (KLD/flip_p90), and latency harness for residual-corrected high-precision activations
    add_executable(test-highprec-act-gpu test-highprec-act-gpu.cpp)
    target_link_libraries(test-highprec-act-gpu PRIVATE ggml)
    target_include_directories(test-highprec-act-gpu PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda ${PROJECT_SOURCE_DIR}/ggml/src)
    target_compile_features(test-highprec-act-gpu PRIVATE cxx_std_17)
endif()

# [ROUTER_EPILOGUE_FUSE] Pure-CPU structural matcher + float32 parity harness (zero CUDA calls)
if (GGML_CPU)
    add_executable(test-moe-router-epilogue-cpu test-moe-router-epilogue-cpu.cpp)
    target_link_libraries(test-moe-router-epilogue-cpu PRIVATE ggml ggml-base)
    target_include_directories(test-moe-router-epilogue-cpu PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda ${PROJECT_SOURCE_DIR}/ggml/src)
    target_compile_features(test-moe-router-epilogue-cpu PRIVATE cxx_std_17)
    if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test-moe-router-epilogue-cpu PRIVATE -ffp-contract=off)
    endif()
    llama_test(test-moe-router-epilogue-cpu LABEL "main;cpu")

    add_executable(test-code-stickiness test-code-stickiness.cpp)
    target_link_libraries(test-code-stickiness PRIVATE ggml ggml-base)
    target_include_directories(test-code-stickiness PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda
        ${PROJECT_SOURCE_DIR}/ggml/src
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/include)
    target_compile_features(test-code-stickiness PRIVATE cxx_std_17)
    if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test-code-stickiness PRIVATE -ffp-contract=off)
    endif()
    llama_test(test-code-stickiness LABEL "main;cpu")

    add_executable(test-cache-prior-gates test-cache-prior-gates.cpp)
    target_link_libraries(test-cache-prior-gates PRIVATE ggml ggml-base)
    target_include_directories(test-cache-prior-gates PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/src
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/include)
    target_compile_features(test-cache-prior-gates PRIVATE cxx_std_17)
    if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test-cache-prior-gates PRIVATE -ffp-contract=off)
    endif()
    llama_test(test-cache-prior-gates LABEL "main;cpu")
endif()

# [MOESMALL] CPU order checks behind GGML_CUDA_TOPK_REDUX / GGML_CUDA_MOE_REDUCE_PAR (no ggml, no GPU)
add_executable(test-moe-small-cpu test-moe-small-cpu.cpp)
target_compile_features(test-moe-small-cpu PRIVATE cxx_std_17)
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(test-moe-small-cpu PRIVATE -ffp-contract=off)
endif()
llama_test(test-moe-small-cpu)

# Pure-CPU & PTX-emulation tests for Ampere Wave-1 lossless optimizations (ampere-opt.cuh)
add_executable(test-ampere-l2-opt-cpu test-ampere-l2-opt-cpu.cpp)
target_include_directories(test-ampere-l2-opt-cpu PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
target_compile_features(test-ampere-l2-opt-cpu PRIVATE cxx_std_17)
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(test-ampere-l2-opt-cpu PRIVATE -ffp-contract=off)
endif()
llama_test(test-ampere-l2-opt-cpu LABEL "main;cpu")

# Standalone CPU reference + CUDA host-emulation parity test for clean-room GDP-TAPE-FOLD
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS) # calls libllama/ggml internals that a Windows DLL does not export
    add_executable(test-gdp-tapefold-cpu test-gdp-tapefold-cpu.cpp)
    target_link_libraries(test-gdp-tapefold-cpu PRIVATE ggml)
    target_include_directories(test-gdp-tapefold-cpu PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cpu ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda ${PROJECT_SOURCE_DIR}/ggml/src)
    target_compile_features(test-gdp-tapefold-cpu PRIVATE cxx_std_17)
    llama_test(test-gdp-tapefold-cpu LABEL "main;cpu")
endif()

# Pure-CPU unit tests for opt-in NemoChonk Nano layer-major prefill planning & env gating
add_executable(test-nano-b1-prefill test-nano-b1-prefill.cpp)
target_link_libraries(test-nano-b1-prefill PRIVATE llama ggml)
target_include_directories(test-nano-b1-prefill PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_compile_features(test-nano-b1-prefill PRIVATE cxx_std_17)
llama_test(test-nano-b1-prefill LABEL "main;cpu")

add_executable(test-b1-split test-b1-split.cpp)
target_link_libraries(test-b1-split PRIVATE llama ggml)
target_include_directories(test-b1-split PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_compile_features(test-b1-split PRIVATE cxx_std_17)
llama_test(test-b1-split LABEL "main;cpu")

# Hybrid dual-engine interactive prefill unit & numerical parity tests (VRAM in-place + PCIe ring GPU + CPU tail)
add_executable(test-nano-dual-prefill test-nano-dual-prefill.cpp)
target_link_libraries(test-nano-dual-prefill PRIVATE llama ggml)
target_include_directories(test-nano-dual-prefill PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/ggml/src)
target_compile_features(test-nano-dual-prefill PRIVATE cxx_std_17)
llama_test(test-nano-dual-prefill LABEL "main;cpu")

# Single-sync batched GPU logit filter + IEEE-754 float-bias accumulator bit-exact parity tests
if (LLAMA_BUILD_COMMON)
    llama_build_and_test(test-gpu-logit-filter.cpp)
endif()

if (NOT WIN32) # setenv
    add_executable(test-vwide-rows test-vwide-rows.cpp)
    target_include_directories(test-vwide-rows PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
    target_compile_features(test-vwide-rows PRIVATE cxx_std_17)
    llama_test(test-vwide-rows LABEL "main;cpu")
endif()

if (TARGET ggml-cuda AND NOT GGML_BACKEND_DL AND NOT WIN32) # links ggml-cuda directly and uses internals a Windows DLL does not export
    # GPU parity & microbench harness for NANOSPD-EXPERTS sparse-attention levers
    add_executable(test-nano-sparse-attn-gpu test-nano-sparse-attn-gpu.cpp)
    target_link_libraries(test-nano-sparse-attn-gpu PRIVATE ggml ggml-cuda)
    target_include_directories(test-nano-sparse-attn-gpu PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
    target_compile_features(test-nano-sparse-attn-gpu PRIVATE cxx_std_17)

    # Fused 6-way linear-attention input projection + shortcut-MoE full-mixer overlap GPU tests
    add_executable(test-linattn-fuse6-overlap test-linattn-fuse6-overlap.cpp)
    target_link_libraries(test-linattn-fuse6-overlap PRIVATE ggml ggml-cuda)
    target_include_directories(test-linattn-fuse6-overlap PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
    target_compile_features(test-linattn-fuse6-overlap PRIVATE cxx_std_17)
endif()

# [FITQ] without arguments it only prints its usage; give it the format's vector folder to check conformance
llama_build_and_test(test-fitq.cpp)
# needs published manifests, run it through fitq-names.py
llama_build(test-fitq-names.cpp)
target_include_directories(test-fitq PRIVATE ../src ../ggml/src)

# Pure-CPU unit tests for v0.9.7 quick-wins bundle (hc_mean tap, think safety net, causal MU depth cap)
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    add_executable(test-v097-quickwins-cpu test-v097-quickwins-cpu.cpp)
    target_link_libraries(test-v097-quickwins-cpu PRIVATE llama-common llama ggml)
    target_include_directories(test-v097-quickwins-cpu PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/common
        ${PROJECT_SOURCE_DIR}/tools/server
        ${PROJECT_SOURCE_DIR}/ggml/include)
    target_compile_features(test-v097-quickwins-cpu PRIVATE cxx_std_17)
    llama_test(test-v097-quickwins-cpu)
    set_tests_properties(test-v097-quickwins-cpu PROPERTIES LABELS "main;cpu")
endif()

if (GGML_CUDA)
    add_executable(test-v097-quickwins-cuda test-v097-quickwins-cuda.cu)
    target_include_directories(test-v097-quickwins-cuda PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
    set_target_properties(test-v097-quickwins-cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES CUDA_ARCHITECTURES 86)
    llama_test(test-v097-quickwins-cuda LABEL cuda)
    set_tests_properties(test-v097-quickwins-cuda PROPERTIES SKIP_RETURN_CODE 77)
endif()
