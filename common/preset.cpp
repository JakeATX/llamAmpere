#include "arg.h"
#include "decensor.h"
#include "preset.h"
#include "peg-parser.h"
#include "log.h"
#include "download.h"
#include "speculative.h"

#include <algorithm>
#include <atomic>
#include <fstream>
#include <sstream>
#include <filesystem>
#include <regex>

// fork: runtime card profiles. Values stay here so each QC change has one table to update.
const common_card_preset & common_card_preset_get(const std::string & name, bool headless) {
    static const std::vector<common_card_preset> headless_profiles = [] {
        // Timed ub QC: V07/ASYMCTX/QC_READY_asymctx_24gb.md; ceiling stays bounded by -ub.
        // DRAFTCAP (12-04): the draft window default is min(slot ctx, 262144) (arg.cpp); the 4096 below is only the floor
        // of the fit step-down and the LLAMA_DRAFT_WINDOW_CAP=off value. GDN replay is a multi-user value; one slot turns
        // it off (and the window 0) unless set
        // explicitly (V07/SPEEDREG). No vocab map here, so a one-slot DSJ drafter resolves the ordered RM24H list.
        common_card_preset large {
            "24dense", "2026-11-19.1", "checked for v0.7.1", "", {
                {"--ctx-size", "262144"}, {"--parallel", "1"}, {"--batch-size", "4096"}, {"--fit", "on"},
                // 1024 is the multi-user ceiling; arg.cpp raises it to 2048 with one slot (V07/SPEEDREG).
                {"--ubatch-size", "1024"}, {"--gpu-layers", "99"}, {"--flash-attn", "on"},
                {"--cache-type-k", "sjkvarn4"}, {"--cache-type-v", "sjkvarn4"},
                {"--spec-type", "draft-mtp-adaptive"},
                {"--spec-draft-n-min-adaptive", "4"}, {"--spec-draft-n-max", "5"}, {"--spec-draft-n-min", "4"},
                {"--spec-draft-p-min", "0"}, {"--spec-draft-window", "4096"},
                {"--gdn-replay", "1"}, {"--kv-unified", "1"}
            }, {
                {"LLAMA_GDN_REPLAY_LANES", "1"}, {"LLAMA_DEEPCTX_LADDER", "1"}
            }
        };
        // Small-card profiles keep packed masks and one sequence.
        // TODO: multi-user for small cards (future).
        common_card_preset small {
            "10dense", "2026-11-17.3", "best known/recheck before ship", "", {
                {"--ctx-size", "212992"}, {"--parallel", "1"}, {"--batch-size", "4096"},
                {"--ubatch-size", "512"}, {"--gpu-layers", "99"}, {"--flash-attn", "on"},
                {"--fit", "on"}, {"--cache-type-k", "sjkvarn4"}, {"--cache-type-v", "sjkvarn4"},
                {"--sjkvarn-body-type", "sjkvarn4"}, {"--cache-type-s", "q8_0"},
                {"--cache-ram", "0"}, {"--no-cache-disk", "1"},
                {"--override-tensor", "token_embd.weight=CPU"}, {"--threads", "6"},
                {"--load-mode", "none"}, {"--spec-type", "draft-mtp"},
                {"--spec-draft-n-max", "4"}, {"--spec-draft-p-min", "0"},
                {"--spec-draft-vocab-map", "auto:65536"}, {"--spec-draft-window", "2048"},
                {"--spec-draft-type-k", "q8_0"}, {"--spec-draft-type-v", "q8_0"},
                {"--sjkvarn-sink", "128"}, {"--sjkvarn-tail", "4096"},
                // GHFIX-40: projector weights in pinned host RAM, projector still on the GPU (the F16 projector on
                // the GPU fails the 12dense fit at 196,608; CPU loads but its image turns are 5.4x slower).
                // Off: --no-mmproj-host-weights or LLAMA_ARG_MMPROJ_HOST_WEIGHTS=0; CPU: --no-mmproj-offload.
                {"--mmproj-host-weights", "1"}
            }, {
                {"LLAMA_DEEPCTX_LADDER", "1"},
                {"LLAMA_MTP_DRAFT_COMPUTE_LEAN", "1"}, {"LLAMA_KQ_MASK_PACKED", "1"},
                {"LLAMA_DRAFT_VOCAB_COMPACT", "0"}, {"LLAMA_LSA_MODE", "key"},
                {"LLAMA_LSA_MAP", "@model/lsa-qwen38-27b-d2048.gguf"},
                {"LLAMA_LSA_IDX_CACHE", "1"}, {"LLAMA_LSA_PACKED", "1"},
                {"LLAMA_LSA_KEEP", "51072"}, {"LLAMA_LSA_RESIDENT_MIB", "300.0"},
                {"LLAMA_LSA_IDX_Q8", "1"}, {"LLAMA_LSA_BLOCK", "128"},
                {"LLAMA_LSA_BLOCK_TAU", "2"}, {"LLAMA_LSA_SJ_SKIP", "1"},
                {"LLAMA_LSA_REFINE", "128"}, {"LLAMA_LSA_REFINE_MULT", "2"},
                {"LLAMA_LSA_SHARED", "1"}, {"LLAMA_LSA_FUSED_SEL", "1"},
                {"LLAMA_LSA_COMP", "0"},
                {"GGML_SJKVARN_TILE_SKIP", "1"},
                {"GGML_CUDA_LSA_RESIDENT_STAGE", "0"}, {"LLAMA_LSA_KEEP_FRAC", "0.195"},
                {"LLAMA_LSA_REFINE_SH", "1"},
                {"GGML_CUDA_AIF_STAGED_GEMM", "1"}
            }
        };
        auto medium = small;
        medium.name = "12dense";
        medium.options.front().second = "262144";
        medium.env.emplace_back("GGML_CUDA_GRAPH_MAX_ROWS", "16");
        // 16 GB (GitHub #77, RTX 3080 Ti Laptop 16 GB): 12dense with the sealed SJ-KVaRN body kept natively on the card
        // instead of in pinned host RAM (omitting LLAMA_LSA_RESIDENT_MIB puts all 2,015 records of a 262,144 context in
        // VRAM with 0 pinned host master, less VRAM, and no PCIe body reads during prefill or decode). Headed and headless
        // both start at 262,144.
        auto large16 = medium;
        large16.name = "16dense";
        for (auto it = large16.env.begin(); it != large16.env.end(); ) {
            if (it->first == "LLAMA_LSA_RESIDENT_MIB" || it->first == "GGML_CUDA_LSA_RESIDENT_STAGE") {
                it = large16.env.erase(it);
            } else {
                ++it;
            }
        }
        // 8 GB loop check: V07/PRESETS/SOL_HANDOFF.md, owner order 2026-11-17T04:03Z.
        // 0.7.1: the drafter is the mtp-dm.gguf overlay (127 MB sidecar beside the model, owner option B 2026-11-19)
        // instead of the file's own MTP layer; mb-MTP stays on as in the other profiles (owner small-card design:
        // LSA + MTP). With the overlay, 204800 peaks at 7,607 MiB nvidia-smi on a real RTX 3070 (headless line 7,692);
        // the in-file MTP layer peaks at 7,819 there (over), so LLAMA_MODEL_OVERLAY_PATCH= (empty) needs -c 114688.
        // Draft window 20480 and vocab map auto:65536 stay (small-card memory ruling, V07/PRESETS/SOL_HANDOFF.md).
        // V07/REL071/STATUS.md.
        common_card_preset tiny {
            "8dense", "2026-11-17.4", "checked for v0.7.1", "", {
                {"--ctx-size", "204800"}, {"--parallel", "1"}, {"--batch-size", "4096"},
                // 0.8.2 (FIT8D-LSAMEAN): 384 (3 LSA blocks, dynamic ub ladder ON) + Q8 block-mean cache + 256-row carry ring
                // + fused Q8 compensation merge keeps 204,800 ctx <= 7,692 MiB headless cap with full LSA resident/stage/ahead.
                {"--ubatch-size", "384"}, {"--gpu-layers", "99"}, {"--flash-attn", "on"},
                // 0.7.2.1: RAM + disk prompt cache at their defaults, warm-prefill on (V07/CACHE8).
                // Kill switches: --cache-ram 0, --no-cache-disk, --no-warm-prefill.
                {"--fit", "on"}, {"--warm-prefill", "1"},
                {"--cache-type-k", "sjkvarn3"}, {"--cache-type-v", "sjkvarn3"},
                {"--sjkvarn-body-type", "sjkvarn4t"}, {"--cache-type-s", "q8_0"},
                {"--override-tensor", "token_embd.weight=CPU"}, {"--load-mode", "none"},
                {"--spec-type", "draft-mtp"}, {"--spec-draft-n-max", "3"},
                {"--spec-n-rs-seq", "3"}, {"--spec-draft-p-min", "0"},
                {"--spec-draft-vocab-map", "auto:65536"},
                {"--spec-draft-window", "20480"}, {"--spec-draft-n-ubatch", "8"},
                {"--spec-draft-type-k", "q8_0"}, {"--spec-draft-type-v", "q8_0"},
                {"--mmproj-host-weights", "1"} // GHFIX-40, as 10dense
            }, {
                {"LLAMA_DEEPCTX_LADDER", "1"},
                {"LLAMA_LSA_MODE", "key"}, {"LLAMA_LSA_MAP", "@model/lsa-qwen38-27b-d2048.gguf"},
                {"LLAMA_LSA_KEEP", "16384"}, {"LLAMA_LSA_SHARED", "1"},
                {"LLAMA_LSA_IDX_CACHE", "1"}, {"LLAMA_LSA_PACKED", "1"},
                {"LLAMA_LSA_IDX_Q8", "1"}, {"LLAMA_LSA_IDX_Q4", "1"},
                {"LLAMA_LSA_BLOCK", "128"}, {"LLAMA_LSA_BLOCK_TAU", "2"},
                {"LLAMA_LSA_SJ_SKIP", "1"}, {"LLAMA_LSA_REFINE", "128"},
                {"LLAMA_LSA_REFINE_SH", "1"},
                {"LLAMA_LSA_REFINE_MULT", "2"}, {"LLAMA_LSA_RING_ROWS", "256"},
                {"LLAMA_LSA_MEAN_CHUNKS", "1"}, {"LLAMA_LSA_MEAN_Q8", "1"}, {"LLAMA_LSA_FUSED_COMP", "1"},
                {"LLAMA_RESERVE_VERIFY_ROWS", "7"},
                {"GGML_ALLOC_GROW_PCT", "1"},
                {"LLAMA_LSA_FUSED_SEL", "1"}, {"LLAMA_LSA_COMP", "2"},
                {"LLAMA_LSA_COMP_LB", "1"},
                // 8dense uses a calibrated 16,384-cell keep budget for 8 GB VRAM; keep flat-keep mode unless overridden.
                {"LLAMA_LSA_ADAPT", "0"},
                {"LLAMA_LSA_RESIDENT_MIB", "65.7"}, {"GGML_CUDA_LSA_RESIDENT_STAGE", "128"},
                {"LLAMA_KQ_MASK_PACKED", "1"}, {"GGML_SJKVARN_TILE_SKIP", "1"},
                {"GGML_SJKVARN_TRELLIS_PREFILL_MIB", "16"}, {"GGML_SJKVARN_TRELLIS_WIDTH", "1"},
                {"GGML_SJKVARN_TRELLIS_WIDTH_LSE", "1"},
                {"LLAMA_MTP_DRAFT_COMPUTE_LEAN", "0"}, {"LLAMA_DRAFT_VOCAB_FULL_HEAD", "1"},
                {"LLAMA_MODEL_OVERLAY_PATCH", "@model/mtp-dm.gguf"}, {"GGML_CUDA_GRAPH_MAX_ROWS", "16"},
                // AHEADON (V08-C2): the look-ahead LSA page copy also runs inside replayed CUDA graphs (graph cut right
                // after each record-page decode attention), so the next layer's host-to-GPU page copy overlaps compute.
                // Only 8dense engages it: it needs the record-page stage (GGML_CUDA_LSA_RESIDENT_STAGE > 0 with a pinned
                // host master), which 10/12dense (stage 0), 16dense (KV on the card) and the ink/24 presets do not run.
                // Same tokens (LG-T8-LSAAHEAD-IDENT-8dense IDENTICAL). 8dense, q88 docs ~100K, chat, temp 1, 5,120 tok,
                // ABBA 6 seeds/arm: Taichi RTX 3090 300 W decode 47.46 -> 52.50 tok/s (+10.62%, 6/6), prefill -0.10%;
                // HOME 3090 Ti 350 W +7.2% (4/4); Vast 3090 +13.88%. Kill switch: GGML_CUDA_LSA_AHEAD_GRAPHS=0.
                // AIF staged prompt GEMM (K126-ITEM4): each fractional AI+ weight block is decoded once per thread block
                // through a cp.async ring. Same tokens (MERGEAUDIT-AIFIDENT HOME 3090 Ti 350 W, 8dense ~9.8K + ~100K,
                // greedy 256 tok, A1 B A2 IDENTICAL, engaged on B only). TQF9-K126STAGED-8dense-F 6 seeds ABBA ~100K:
                // cold prefill 446.7 -> 565.7 tok/s (+26.65%, 6/6), decode +0.10%. Kill switch: GGML_CUDA_AIF_STAGED_GEMM=0.
                {"GGML_CUDA_LSA_AHEAD_GRAPHS", "2"}, {"GGML_CUDA_AIF_STAGED_GEMM", "1"},
                // 8D-NGRAM15: cap the hybrid 4-gram relay span at 15 tokens (default 31). On 8dense the 24/32-wide rounds
                // measured ~1.0 / ~1.9 s each (verify + "other" time; width-3 rounds ~48 ms); cause not isolated. Spec decode,
                // same output distribution. Gate G8c (LMX8G, cap alone vs 7b3bd8776, ABBA 2 visits per arm, 6 q88v2 seeds ~100K,
                // 5,120-token replies, HOME 3090 Ti 350 W held to a hard 8,192 MiB card): seeds valid in both arms rag 2 / rag 5 /
                // agentic 3 / agentic 6 = +5.2 / +0.2 / +10.9 / +9.8% (mean 60.94 -> 64.93 tok/s; replies differ at temp 1, agentic
                // acceptance +0.03, so treat the size as rough: not slower on any seed). Peak 7,665 -> 7,663 MiB, ctx 204,800.
                // Since then 6: at ~99K tokens a round of 16 rows takes more than three times as long as one of 7 (cause not isolated), so
                // 15 is no faster than the MTP drafter. Six pairs of replies that repeat a passage of the chat (HOME 3090 Ti 350 W held to
                // 7,859 MiB) were all faster with 6, at the same lowest free memory. Kill switch: LLAMA_SPEC_HYBRID_NGRAM_MAX=15 (31 = no cap).
                {"LLAMA_SPEC_HYBRID_NGRAM_MAX", "6"}
            }
        };
        tiny.fit_margin_mib = 500;
        // fork (INKSMALL2): Inkling 2 Mini small-card profiles (8/10/12 GB). Experts in host RAM with the VRAM expert
        // cache auto-sized (llama-context: free - reserve; --moe-cache-mib N overrides), SJ-KVaRN 4/4, op offload off,
        // ub 512 with the deep-ctx ladder, moe cache batch 512 (llama-context default without op offload). The ub 512 pick
        // came from rows measured with the prompt experts on the CPU (--op-offload 0: prefill 41-190 tok/s, GPU idle).
        // INKSTREAM: -ub 1024 is the prompt ceiling. Boot, the fit and the cache auto-size still use 512 rows; a
        // prompt call lends the cache, streams each visit's experts through two VRAM slots and runs up to 1024-row
        // ubatches (the ladder halves them when VRAM is short), then the cache is refilled before decode. 1024, not
        // 4096: the SWA KV and attention scratch grow with n_swa + n_ubatch, so 4096 took VRAM from the cache and the
        // ladder could not reach it on 8/10 GB (INKSTREAM 11-23, S34d x16: 8ink 7,223 prefill 620-719, decode 30.8/30.0
        // 3K/100K, cache 2,024 vs 1,746 MiB at 4096; 10ink 9,271 prefill 608, decode 48.8, cache 3,561 vs 2,872).
        // LLAMA_INK_STREAM=0 restores 512-row prompt ubatches through the cache.
        // ctx: Jake's ctx floor: 8 GB >= 200K, 10/12 GB >= 250K; the expert cache is sized from what is left after
        // KV + compute at this ctx (speed varies, ctx does not). 8ink 212,992, 10ink/12ink 262,144 (headless the same).
        // All three carry the DSpark drafter, but arg.cpp drops it by default
        // (--card-drafter auto = off; on forces it): the drafter's ~1.4 GB of VRAM (weights + KV + compute) comes out of
        // the expert cache, and at 100K depth the lost cache hits cost more than drafting gains on every small card.
        // 100K (S34d, 4/4, b7, RTX 3090 capped): 10 GB 35.5 drafter vs 50.0 tok/s without (-29%); 12 GB 66.7 vs 75.7 tok/s (-12%, A D D A,
        // 6+6 seeds). Short ctx differs: 3K 8 GB -43%, 10 GB -17%, 12 GB +12% (32K +10%). Resolved beside the model in
        // arg.cpp when on, off with a warning if the file is missing.
        // Evidence: lanes/INKSMALL.md + INKSMALL2.md (S34d, RTX 3090 capped at 7,168/9,216/11,264 MiB).
        common_card_preset ink8 {
            "8ink", "2026-12-03.1", "best known/recheck before ship", "", {
                {"--ctx-size", "212992"}, {"--parallel", "1"}, {"--batch-size", "4096"},
                {"--ubatch-size", "1024"}, {"--gpu-layers", "99"}, {"--flash-attn", "on"},
                {"--cpu-moe", "1"}, {"--op-offload", "0"},
                {"--cache-type-k", "sjkvarn4"}, {"--cache-type-v", "sjkvarn4"},
                {"--spec-draft-model", "@model/Inkling-2-Mini-ATX-Drafter-Q8_0.gguf"}, {"--spec-type", "draft-dspark"},
                {"--spec-draft-ngl", "99"},
                {"--mmproj-host-weights", "1"} // GHFIX-40, as 10dense (ink10/ink12 copy ink8)
            }, {
                {"LLAMA_DEEPCTX_LADDER", "1"},
                // fork (INKSMALL2): fit headroom kept for the expert cache (sized after the fit). The auto-size reserve
                // (900 + 256 + 2 KiB/cell) sits ~572 MiB above the fit's measured compute (measured at ctx 131,072), so
                // 1,152 keeps a >= ~580 MiB cache; with less free VRAM (a busy desktop) the fit lowers ctx first. Override by env.
                {"LLAMA_FIT_PRESET_MIN_FREE_MIB", "1152"},
                // fork (INKKV 0.7.4): the 1-sequence INKKV bias-chunk default is 1024 MiB (32K prefill +2.8%); the small
                // cards keep 512 so their fits (sized with 512) do not move
                {"LLAMA_INKKV_BIAS_MIB", "512"},
                // fork (ARENAFLIP): page-locked host experts (PINHOST auto: an anonymous arena copy of the mmap'd experts,
                // page-locked, only when free RAM covers it + max(4 GiB, 10%) headroom; Linux only) and direct DMA uploads
                // from them for the prompt streamer (no staging memcpy). Same tokens. HOME 3090 Ti 350 W, 8ink S34d, q88v2
                // ~110-117K, 5,120 tok, chat temp 1, ABBA 6 seeds (LG-T7-ARENA-8ink-F): decode 55.64 -> 69.75 tok/s (+25.4%,
                // 6/6), prefill 950 -> 1181 tok/s (+24%); 9.73 GiB page-locked. Kill switch: LLAMA_PINHOST=0.
                {"LLAMA_PINHOST", "auto"},
                {"LLAMA_INK_STREAM_DIRECT", "1"},
                // fork (ELASTICON, elastic KV default on 8/10/12ink): the SJ-KVaRN record pages past the live context sit in a
                // VMM buffer and are unmapped; the cache loan grows the expert cache onto them and gives them back (cache first,
                // then the grown prompt rows) before the KV maps them (llama-kv-elastic.cpp). Boot and the fit run with every page
                // mapped, so the worst case is today's footprint; KV contents are untouched. One sequence, one GPU, plain body only
                // (-np > 1, LSA resident/host bodies: off by construction; multi-GPU: off without LLAMA_ELASTIC_KV_MGPU=1). Same tokens (greedy identity 8/10/12ink at
                // 100K, 10ink at 200K). S34d, chat, temp 1, 5,120 tok: 10ink HOME 3090 Ti 350 W 100K +16.2% / 205K +4.5% (3 seeds,
                // real peak 10,016 <= 10,240 MiB; Vast 3090 +17.0%); 10ink 6-seed ABBA +15.0% / +17.1%; 8ink 6-seed ABBA +14.2%
                // (real 7,982 <= 8,192); 12ink 6-seed ABBA +15.8% (real 11,046 <= 11,264). Kill switch: LLAMA_ELASTIC_KV=0.
                {"LLAMA_ELASTIC_KV", "1"}
            }
        };
        // ink10/ink12 copy ink8, then take their own ctx (Jake's floor: 10/12 GB >= 250K) and prompt ceiling
        auto set_opt = [](common_card_preset & p, const char * name, const char * v) {
            for (auto & [opt, val] : p.options) {
                if (opt == name) { val = v; }
            }
        };
        auto set_ctx = [&](common_card_preset & p, const char * ctx) { set_opt(p, "--ctx-size", ctx); };
        auto ink10 = ink8;
        ink10.name = "10ink";
        set_ctx(ink10, "262144");
        // fork (ARENAFLIP, 10ink): PINHOST=auto + INK_STREAM_DIRECT=1 as on 8ink/12ink (copied from ink8). The 12-01 hold is lifted:
        // TQF4-PINHOST-10ink-F6 (Vast RTX 3090 350 W, 10ink S34d, q88v2 ~100K, 5,120 tok, chat temp 1, ABBA 6 seeds/arm) decode
        // 72.00 -> 75.36 tok/s (+4.66%, 6/6), prefill -0.02% (noise; the earlier 3-seed -2.31% screen did not repeat). Kill switch: LLAMA_PINHOST=0.
        // UBLOAN (LLAMA_UBLOAN=1 -ub 2048) stays opt-in here until its KLD rows run with UBLOAN engaged (COORD 12-02)
        ink10.version = "2026-12-03.1"; // ELASTICON: LLAMA_ELASTIC_KV=1 (ink8 table); 12-02.3 PINHOST=auto (F6 PASS)
        auto ink12 = ink8;
        ink12.name = "12ink";
        set_ctx(ink12, "262144");
        // 12 GB has room for the 2,048-row prompt step (INKSTREAM 11-23, X2 at 11,264, ladder reaches 2,048 rows: 100K
        // prefill 968 tok/s); 8/10 GB stay at 1024 (the 2,048 step does not fit: 10ink needs 3,028 vs 1,408 MiB free; LLAMA_UBLOAN=1 -ub 2048 opt-in)
        set_opt(ink12, "--ubatch-size", "2048");
        // fork (INKB1 on 12 GB): one layer-major call per prompt (LLAMA_INK_B1=1, -b 16384) streams each visit's experts
        // once for all of its ubatches instead of once per ubatch, with in-call checkpoints so a checkpoint spot does
        // not end the call. Same tokens (identity 24/24 vs 0.7.5). ABBA, S34d, chat, temp 1, 5,120-token replies, 6 seeds
        // per arm, RTX 3090 350 W at the 11,264 line: prefill 3K 483 -> 768, 32K 810 -> 2,434, 100K 848 -> 2,199 tok/s
        // (TTFT 100K 117.9 -> 45.5 s); decode -3.2% / -0.5% / -1.1%, inside the shared box's drift (a 3K rerun gave +4.6%).
        // Those rows also had LLAMA_INK_CORERES=12; without it (3 seeds) prefill is the same: 3K 773, 32K 2,437, 100K
        // 2,249 tok/s, so resident core layers stay off. Kill switch: LLAMA_INK_B1=0 -b 4096.
        set_opt(ink12, "--batch-size", "16384");
        ink12.env.push_back({"LLAMA_INK_B1", "1"});
        ink12.version = "2026-12-03.1"; // ELASTICON: LLAMA_ELASTIC_KV=1 (ink8 table); ARENAFLIP defaults; UBLOAN opt-in (LLAMA_UBLOAN=1)
        // fork (INKSTACK): Inkling 2 Mini on a 24 GB card, one slot, the whole model on the GPU, DSpark drafter on.
        // -b 2048 -ub 1024 (ladder on): at -c 262144 the NQ file runs out of VRAM at a fixed ub 2048 (rc8b boot check, RELREADY),
        // and --parallel 1 gives the entire context to one slot.
        // fork (INKUB): with one slot and no -ub/-b, 24ink takes the 24 GB auto ub ceiling instead (arch table: inkling2
        // 2048, -b 2048); the boot reserve and fit stay at 512 rows and the ladder steps prompt rows down to 1024/512
        // when 2048 does not fit (NQ at depth). LLAMA_INK_UBAUTO=0 = the fixed -ub 1024 -b 2048 above.
        // LLAMA_RTB_COPYCTL=1 (opt-in, not in the profile until its speed gate passes): copy-first (span cap 32) under
        // the cost-model controller. The server reads this key before the rest of the profile env (resolved at model load).
        common_card_preset ink24 {
            "24ink", "2026-12-03.1", "best known/recheck before ship", "", {
                {"--ctx-size", "262144"}, {"--parallel", "1"}, {"--batch-size", "2048"},
                {"--ubatch-size", "1024"}, {"--gpu-layers", "99"}, {"--flash-attn", "on"},
                {"--cache-type-k", "sjkvarn4"}, {"--cache-type-v", "sjkvarn4"},
                {"--spec-draft-model", "@model/Inkling-2-Mini-ATX-Drafter-Q8_0.gguf"}, {"--spec-type", "draft-dspark"},
                {"--spec-draft-ngl", "99"}, {"--spec-draft-ubatch", "64"}
            }, {
                {"LLAMA_DEEPCTX_LADDER", "1"}
            }
        };
        // fork (INKMU2 MU100K-FIT): Inkling 2 Mini on a 24 GB card, 4 users x 106,496 tokens (a 100K prompt + a 5,120-token
        // reply + headroom), the whole model on the GPU. Separate KV streams (-np 4, no --kv-unified): several deep sequences
        // take the INKKV far/near split together (llama_inkkv_multi_split_on), while a unified KV keeps every several-sequence
        // ubatch on the dense rel-bias path. -ub 512: the prompt step's compute buffer and the SWA window cache (window + ub
        // per stream) set the fit; at -c 425984 ub 1024 leaves 754 MiB short and the fit falls back to host experts.
        // Measured boot (GPU1 3090 300 W, NQ q8d): 23,083 MiB used, compute 1,518 MiB, KV 3,890 + SWA 1,152 MiB. The DSpark
        // drafter does not fit beside it (f16 draft KV 1,664 MiB; q4_0 draft KV needs a 1,681 MiB draft compute buffer), so
        // it is off unless --card-drafter on (which then needs a smaller -c).
        auto ink24mu4 = ink24;
        ink24mu4.name = "24ink-mu4";
        ink24mu4.version = "2026-12-03.1"; // CONCFIX: drafter kept when the estimate fits
        ink24mu4.status = "fit measured; 4-user 100K speed gate pending";
        set_ctx(ink24mu4, "425984");
        set_opt(ink24mu4, "--parallel", "4");
        // -ub stays 512 (CONCFIX r6 review): at 1024 a memory update (a KV copy between slots, n > 1 requests) re-reserves
        // at the full -ub over the whole 4 x 106K cache (AUDIT3 d174, fix behind LLAMA_MEMUPD_LADDER_RESERVE=1, off).
        set_opt(ink24mu4, "--ubatch-size", "512");
        // HOSTOVL LLAMA_PRESET_DRAFT_TB1=1 (default off): the drafter's batch threads to 1. A DSpark draft decode is an
        // 8-token batch whose only CPU work is a 1-row token-embedding lookup; an 8-thread team for it stalled 9-14 ms
        // per round (Taichi 3090, 100K). LLAMA_HOST_LITE1 is the general fix; this is the preset-only variant.
        if (const char * tb1 = std::getenv("LLAMA_PRESET_DRAFT_TB1"); tb1 && std::string(tb1) == "1") {
            ink24.options.push_back({"--spec-draft-threads-batch", "1"});
        }
        // fork (QWEN4SMALL): Qwen4-35B-A3B on 8 / 10 / 12 GB cards (one slot, SJ-KVaRN 4/4, built-in MTP on GPU,
        // experts in host RAM with auto-sized VRAM expert cache + ONEGRAPH + INKSTREAM dynamic ub up to 4096).
        // Fixed ctx floors (headed 4/4): 8qwen4 = 212,992 (>= 200K), 10qwen4 / 12qwen4 = 262,144 (>= 250K).
        common_card_preset qwen4_8 {
            "8qwen4", "2026-12-07.1", "v0.8.2 small-card Qwen4 preset", "", {
                {"--ctx-size", "212992"}, {"--parallel", "1"}, {"--batch-size", "4096"},
                {"--ubatch-size", "512"}, {"--gpu-layers", "99"}, {"--flash-attn", "on"},
                {"--cache-type-k", "sjkvarn4"}, {"--cache-type-v", "sjkvarn4"},
                {"--fit", "on"}, {"--mmproj-host-weights", "1"}
            }, {
                {"LLAMA_DEEPCTX_LADDER", "1"},
                {"LLAMA_PINHOST", "auto"},
                {"LLAMA_INK_STREAM_DIRECT", "1"},
                {"LLAMA_MTP_KEEP_GPU", "1"}
            }
        };
        auto qwen4_10 = qwen4_8;
        qwen4_10.name = "10qwen4";
        set_ctx(qwen4_10, "262144");
        auto qwen4_12 = qwen4_10;
        qwen4_12.name = "12qwen4";
        auto qwen4_16 = qwen4_12;
        qwen4_16.name = "16qwen4";
        // Muse Glimmer 1.5 30B, the commands of the published model cards. No cache type here: the engine default is
        // SJ-KVaRN 4/4 on the global layers. No slot count: -np is the user's. A card of another size has no preset.
        common_card_preset glim24 {
            "24glim", "2026-12-29.1", "published 24 GB command", "", {
                {"--ctx-size", "131072"}, {"--gpu-layers", "99"}, {"--kv-tier", "auto"},
                {"--model-draft", "@model/dflash-Muse-Glimmer-1.5-30B-ATX-2.0bpw.gguf"}
            }, {}
        };
        // 250,112 and not the 262,144 of the model card. The LSA map is used when its file is beside the model
        // (common_card_preset_apply_env); no drafter.
        common_card_preset glim10 {
            "10glim", "2026-12-29.1", "published 10 GB command at 250,112", "", {
                {"--ctx-size", "250112"}, {"--gpu-layers", "99"}, {"--kv-tier", "auto"}
            }, {
                {"LLAMA_LSA_MODE", "lsa"}, {"LLAMA_LSA_MAP", "@model/lsa-muse-glimmer-1.5-pca64.gguf"},
                // as --attn-sparse lsa sets them: the SJ-KVaRN cache refuses sparse attention without the index cache
                {"LLAMA_LSA_IDX_CACHE", "1"}, {"LLAMA_LSA_IDX_Q4", "1"}
            }
        };
        std::vector<common_card_preset> cards {large, large16, medium, small, tiny, ink8, ink10, ink12, ink24, ink24mu4, qwen4_8, qwen4_10, qwen4_12, qwen4_16, glim24, glim10};
        // fork (UBALL, Jake 12-03: "make dynamic ub the default path. turned off by flag. we can have model specific peak
        // caps"): every preset runs the dynamic ub ladder from a peak cap (common_init; the boot reserve and fit stay at
        // LLAMA_UB_FIT_ROWS rows, the ladder halves the rows when they do not fit). A row in the arch table
        // (ub.preset_caps, common/arch-defaults.cpp) overrides the cap for one model; -ub/-b, LLAMA_UB_CEILING win;
        // --no-ub-auto (LLAMA_ARG_UB_AUTO=0) = the v0.8.0.1 rule (the fixed -ub/-b options above; one-slot 24dense keeps the
        // arch-table ceiling as it did then); LLAMA_UBDEFAULT=0 = fixed options everywhere. Note: INKUB raised the inkling2
        // table ceiling to 2048, so Inkling with no preset and -c differs from v0.8.0.1 under either switch (INKUB's change).
        // Caps = the measured ceilings until a screen shows a higher one wins (handoffs/UBALL.md, per-preset table).
        // 0 = the model's 24 GB ceiling from the arch table (ceiling_24g/batch_24g on a 24 GB-class card, as with no
        // preset): 24dense one slot (qwen35 2048 = the arg.cpp one-slot rule; models without a row 4096) and 24ink
        // (INKUB: inkling2 2048, 1024 when the fit leaves < LLAMA_INK_UB2048_MIB). 24dense several slots 1024;
        // 16dense 4096, 10dense 2048 (verified 8,934 <= 9,216 MiB); 12dense stays at 512 and 8dense uses 384 (keeps 8 GB
        // headless peak <= 7,692 MiB with full resident LSA + Q8 mean cache) until dense UBLOAN lands
        // (raising ub_cap sizes the static SJ-KVaRN staging ring by 2*ub_cap -> +74/+171.5 MiB even when ub drops to 512);
        // 8ink/10ink 1024 (UBCEIL2048 LOSS: decode -6.6%/-5.6% at 2048, the expert cache shrinks); 12ink 2048 (INKSTREAM X2);
        // 24ink-mu4 512 (MU100K-FIT; 1024 waits on AUDIT3 d174).
        for (auto & card : cards) {
            const std::string & n = card.name;
            card.ub_cap    = (n == "24dense" || n == "24ink" || string_ends_with(n, "glim")) ? 0 :
                             (n == "16dense" || n == "8qwen4" || n == "10qwen4" || n == "12qwen4" || n == "16qwen4") ? 4096 :
                             (n == "10dense" || n == "12ink") ? 2048 :
                             (n == "8ink" || n == "10ink") ? 1024 :
                             (n == "8dense") ? 384 : 512;
            card.ub_cap_mu = (n == "24dense" || n == "16dense") ? 1024 :
                             (n == "12qwen4" || n == "16qwen4") ? 2048 : 0;
        }
        // fork (PRESET-CEILINGS): LLAMA_PRESET_UB_CEILING=<rows> (opt-in, 64..4096; unset, 0 or out of range = the table
        // values) raises the -ub ceiling of every small-card preset and of 24dense to <rows>, and -b with it; a preset
        // already at or above <rows> keeps its value. With the dynamic ub ladder (on in every preset) the boot reserve
        // and the memory fit stay at LLAMA_UB_FIT_ROWS rows, so on the dense presets the ceiling takes no context: prompt
        // rows above the fit rows come from free memory or the unused KV tail and go back before writing. The table
        // values (24dense 1024 with several slots, 16/12/10/8dense 512) date from the fixed-ub fits. On 8ink/10ink the
        // SWA KV and attention scratch are sized by n_swa + n_ubatch, so there a higher ceiling takes VRAM from the
        // expert cache (see the INKSTREAM note above); 24ink-mu4 keeps its measured values (one-slot 24ink takes the auto ceiling, arg.cpp INKUB). An explicit
        // -ub / -b still wins (arg.cpp), and one-slot 24dense keeps its own 2048 rule there.
        std::vector<std::string> ceiled; // presets whose values the ceiling changed (their version says so below)
        int ceil_rows = 0;
        if (const char * e = std::getenv("LLAMA_PRESET_UB_CEILING"); e && e[0]) {
            const int rows = std::atoi(e);
            if (rows >= 64 && rows <= 4096) {
                ceil_rows = rows;
                for (auto & card : cards) {
                    if (card.name == "24ink" || card.name == "24ink-mu4") {
                        continue;
                    }
                    bool changed = false;
                    for (auto & [opt, val] : card.options) {
                        if ((opt == "--ubatch-size" || opt == "--batch-size") && std::atoi(val.c_str()) < rows) {
                            val = std::to_string(rows);
                            changed = true;
                        }
                    }
                    if (card.ub_cap > 0 && card.ub_cap < rows) { // UBALL: the dynamic path's caps follow the raised -ub
                        card.ub_cap = rows;
                        changed = true;
                    }
                    if (card.ub_cap_mu > 0 && card.ub_cap_mu < rows) {
                        card.ub_cap_mu = rows;
                    }
                    if (changed) {
                        ceiled.push_back(card.name);
                    }
                }
            }
        }
        for (auto & card : cards) {
            if (string_ends_with(card.name, "glim")) {
                continue; // Glimmer presets keep their version and the model's sampling defaults
            }
            if (string_ends_with(card.name, "qwen4")) {
                continue; // Qwen4 small-card presets keep their own version and Qwen4 sampling defaults
            }
            if (string_ends_with(card.name, "ink") || card.name == "24ink-mu4") {
                // [VOCABDEF] the DSpark shortlist reads its 32,768 ids with one get_rows of 1-wide rows: the packed
                // (exact) kernel takes it from ~112 us to ~2 us a round. Only with the built-in list on.
                if (common_speculative_dspark_vocab_auto()) {
                    card.env.push_back({"GGML_CUDA_GET_ROWS_NARROW", "1"});
                }
                continue; // fork (INKSMALL2): Inkling profiles keep their own version and the model's sampling defaults
            }
            // 8dense and 12dense: CUDA graphs back on (HOSTGAP08 gates, V07/HOSTGAP08/RESULT.md)
            card.version = card.name == "16dense" ? "2026-11-28.1" : card.name == "8dense" ? "2026-12-30.1" : // FIT8D-LSAMEAN
                card.name == "12dense" ? "2026-12-07.1" : "2026-11-17.6"; // FIT12D-250K
            card.options.insert(card.options.end(), {
                {"--temp", "1.0"}, {"--top-k", "20"}, {"--top-p", "0.95"}, {"--min-p", "0"}
            });
        }
        // a flagged run reports which table it ran: "<version>+ubceil<rows>" (unset = the table version, unchanged)
        for (auto & card : cards) {
            if (ceil_rows > 0 && std::find(ceiled.begin(), ceiled.end(), card.name) != ceiled.end()) {
                card.version += "+ubceil" + std::to_string(ceil_rows);
            }
        }
        return cards;
    }();
    // Headed fit evidence: V07/SMALLUB/RESULT.md; owner order 2026-11-17T04:48Z.
    static const std::vector<common_card_preset> headed_profiles = [] {
        auto cards = headless_profiles;
        for (auto & card : cards) {
            if (card.name == "10dense") {
                card.options.front().second = "180224";
            } else if (card.name == "12dense") {
                // fork (FIT12D-250K): keep 262,144 ctx (>= 250K rule) headed under 11,264 MiB by sizing LSA resident
                // strip slots to 180 MiB (bit-exact vs 300 MiB: misses read the pinned host master). Headless keeps 300.
                for (auto & kv : card.env) {
                    if (kv.first == "LLAMA_LSA_RESIDENT_MIB") {
                        kv.second = "180.0";
                    }
                }
            }
        }
        return cards;
    }();
    headless = headless || string_ends_with(name, "-headless");
    const auto & profiles = headless ? headless_profiles : headed_profiles;
    const std::string base_name = string_ends_with(name, "-headless") ? name.substr(0, name.size() - 9) : name;
    for (const auto & profile : profiles) {
        if (profile.name == base_name) {
            return profile;
        }
    }
    throw std::invalid_argument("unknown card preset: expected 24dense, 16dense, 12dense, 10dense, 8dense, 24ink, 24ink-mu4, 12ink, 10ink, 8ink, 16qwen4, 12qwen4, 10qwen4, 8qwen4, 24glim, or 10glim");
}

bool common_card_preset_supports_multiuser(const std::string & preset, int32_t * max_parallel_out) {
    const std::string base = string_ends_with(preset, "-headless") ? preset.substr(0, preset.size() - 9) : preset;
    if (base == "24dense" || base == "24glim" || base == "10glim") {
        if (max_parallel_out) { *max_parallel_out = 0; }
        return true;
    }
    if (base == "24ink-mu4" || base == "12dense" || base == "16dense" || base == "12qwen4" || base == "16qwen4") {
        if (max_parallel_out) { *max_parallel_out = 4; }
        return true;
    }
    if (max_parallel_out) { *max_parallel_out = 1; }
    return false;
}

std::string common_card_preset_multiuser_hint(const std::string & preset) {
    const std::string base = string_ends_with(preset, "-headless") ? preset.substr(0, preset.size() - 9) : preset;
    if (base.empty()) {
        return "start with -np N for N requests at once";
    }
    if (base == "24dense" || base == "24glim" || base == "10glim") {
        return "start with -np 2 to -np 4 for that many requests at once";
    }
    if (base == "24ink" || base == "24ink-mu4") {
        return "start with -np 2 to -np 4 for that many requests at once (24ink-mu4 settings)";
    }
    if (base == "12dense" || base == "16dense" || base == "12qwen4" || base == "16qwen4") {
        return "start with -np 2 to -np 4 (or --slot-ctx ...) for that many requests at once";
    }
    return "this small-card preset serves one request at a time (multi-user requires 12-16 GB dense/qwen4 or a 24 GB preset)";
}

// FIT8: LLAMA_LSA_MAP as the process sees it (a card preset's "@model/" value or the shell's), when set and not a
// readable file; empty otherwise. Log text only: LSA itself already turns off on a map it cannot open.
std::string common_card_preset_lsa_map_missing() {
    const char * map = std::getenv("LLAMA_LSA_MAP");
    if (map == nullptr || map[0] == '\0') {
        return {};
    }
    std::error_code ec;
    return std::filesystem::is_regular_file(map, ec) ? std::string() : std::string(map);
}

// The LSA map the dense presets name, and a public repository that holds it
static const char * const LSA_MAP_FILE = "lsa-qwen38-27b-d2048.gguf";
static const char * const LSA_MAP_REPO = "jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI3";

std::string common_card_preset_lsa_map_hint(const std::string & missing) {
    if (std::filesystem::path(missing).filename() != LSA_MAP_FILE) {
        return "the LSA map " + missing + " is missing. Without it the preset may not hold its full context on the GPU. Put the file there, or fix LLAMA_LSA_MAP";
    }
    return std::string(LSA_MAP_FILE) + " is missing in the model's folder. Without it the preset may not hold its full context on the GPU. "
        "Download it from https://huggingface.co/" + LSA_MAP_REPO + " and put it beside the model (looked for " + missing + ")";
}

std::string common_card_preset_apply_env(const common_params & params) {
    std::string applied;
    if (params.card_preset.empty()) {
        return applied;
    }
    const auto & card = common_card_preset_get(params.card_preset, params.card_preset_headless);
    const bool sc_dense_mu = (card.name == "12dense" || card.name == "16dense") && params.n_parallel > 1;
    const bool sc_qwen4_mu = (card.name == "12qwen4" || card.name == "16qwen4") && params.n_parallel > 1;
    // 10glim: without its map file the preset starts without sparse attention, and says so once. A map the user named wins.
    bool no_glim_map = false;
    if (card.name == "10glim" && params.card_preset_kv_default && !std::getenv("LLAMA_LSA_MAP")) {
        for (const auto & kv : card.env) {
            if (kv.first == "LLAMA_LSA_MAP") {
                const std::string name = kv.second.substr(std::string("@model/").size());
                const auto file = std::filesystem::path(params.model.path).parent_path() / name;
                std::error_code ec;
                no_glim_map = params.model.path.empty() || !std::filesystem::is_regular_file(file, ec);
                static std::atomic<bool> said{false}; // this function runs more than once per start
                if (no_glim_map && !said.exchange(true)) {
                    LOG_WRN("card preset 10glim: %s is not beside the model: starting without sparse attention "
                            "(put the file there, or give --attn-sparse-map)\n", name.c_str());
                }
            }
        }
    }
    for (const auto & kv : card.env) {
        if (no_glim_map && kv.first.compare(0, 10, "LLAMA_LSA_") == 0) {
            continue;
        }
        if (card.name == "10glim" && kv.first == "LLAMA_LSA_IDX_Q4" && std::getenv("LLAMA_LSA_IDX_Q8")) {
            continue; // the user chose the other index type (Q4 would win over it), as with --attn-sparse lsa
        }
        if (!params.card_preset_kv_default && (kv.first.compare(0, 10, "LLAMA_LSA_") == 0 ||
            kv.first.compare(0, 14, "GGML_CUDA_LSA_") == 0 || kv.first == "GGML_SJKVARN_TILE_SKIP")) {
            continue;
        }
        // Multi-user 12dense/16dense uses LLAMA_LSA_MULTI=1 (per-stream LSA caches), which is incompatible with
        // LLAMA_LSA_PACKED=1 / LLAMA_KQ_MASK_PACKED=1; skip those single-stream flags unless the user set them.
        if (sc_dense_mu && (kv.first == "LLAMA_LSA_PACKED" || kv.first == "LLAMA_KQ_MASK_PACKED")) {
            continue;
        }
        if (!std::getenv(kv.first.c_str())) {
            auto model_path = [&](const std::string & value) {
                return value.compare(0, 7, "@model/") == 0 ?
                    (std::filesystem::path(params.model.path).parent_path() / value.substr(7)).string() : value;
            };
            std::string value;
            if (kv.first == "LLAMA_MODEL_OVERLAY_PATCH") {
                std::istringstream paths(kv.second);
                std::string path;
                while (std::getline(paths, path, ',')) {
                    if (!value.empty()) {
                        value += ",";
                    }
                    value += model_path(path);
                }
                // a missing profile sidecar stops here with the fix, not later as "failed to load overlay patch"
                std::error_code ec;
                for (size_t b = 0, e = 0; b <= value.size(); b = e + 1) {
                    e = value.find(',', b);
                    e = e == std::string::npos ? value.size() : e;
                    const std::string file = value.substr(b, e - b);
                    if (!file.empty() && !std::filesystem::is_regular_file(file, ec)) {
                        throw std::runtime_error("card preset " + card.name + " needs " + file + (ec ? " (" + ec.message() + ")" : std::string()) +
                            " beside the model (download it with the release), or set LLAMA_MODEL_OVERLAY_PATCH= (empty)"
                            " to use the model file's own MTP layer, with -c 114688 on an 8 GB card");
                    }
                }
            } else {
                value = model_path(kv.second);
            }
            common_set_env(kv.first, value);
            if (kv.first == "LLAMA_LSA_MAP") {
                common_set_env("LLAMA_LSA_MAP_PRESET", value); // chosen by the preset, not typed by the user
            }
        }
        const char * value = std::getenv(kv.first.c_str());
        if (!value) {
            throw std::runtime_error("cannot set card preset environment: " + kv.first);
        }
        applied += " " + kv.first + "=" + value;
    }
    auto apply_mu_env = [&](const char * k, const char * v) {
        if (!std::getenv(k)) {
            common_set_env(k, v);
        }
        if (const char * cur = std::getenv(k)) {
            applied += std::string(" ") + k + "=" + cur;
        }
    };
    if (sc_dense_mu) {
        if (params.card_preset_kv_default) {
            apply_mu_env("LLAMA_LSA_MULTI", "1");
            apply_mu_env("LLAMA_LSA_MULTI_BATCH", "1");
            apply_mu_env("LLAMA_LSA_MULTI_REUSE", "2");
        }
        apply_mu_env("LLAMA_GDN_REPLAY_LANES", "1");
    } else if (sc_qwen4_mu) {
        apply_mu_env("LLAMA_GDN_REPLAY_LANES", "1");
    }
    // fork (SMALLFIT, row 45v): LLAMA_SMALLFIT=1 (default off) sizes the 8/10/12ink expert cache to the fit line, not the
    // card total (src/llama-smallfit.h); the line margin comes from the preset (headed 1024, headless 500 MiB)
    const char * smallfit = std::getenv("LLAMA_SMALLFIT");
    if (smallfit && smallfit[0] && std::string(smallfit) != "0" &&
            (card.name == "8ink" || card.name == "10ink" || card.name == "12ink")) {
        const bool headless = params.card_preset_headless || string_ends_with(params.card_preset, "-headless");
        if (!std::getenv("LLAMA_SMALLFIT_MARGIN_MIB")) {
            common_set_env("LLAMA_SMALLFIT_MARGIN_MIB",
                    std::to_string(headless ? card.fit_margin_headless_mib : card.fit_margin_mib));
        }
        const char * margin = std::getenv("LLAMA_SMALLFIT_MARGIN_MIB");
        applied += std::string(" LLAMA_SMALLFIT=") + smallfit + " LLAMA_SMALLFIT_MARGIN_MIB=" + (margin ? margin : "?");
        // fork (SMALLFIT 45v-2): LLAMA_SMALLFIT_KVLEND=1 (default off) also lends the VRAM nothing reads at decode to the
        // cache: the SJ-KVaRN record pages past the live context (LLAMA_ELASTIC_KV=1) and the window cache's prompt cells
        // (LLAMA_INK_SWA_GROW=1); an explicit value of either wins. ELASTICON: the preset env above already sets
        // LLAMA_ELASTIC_KV=1 on 8/10/12ink, so KVLEND only adds LLAMA_INK_SWA_GROW there (the applied line lists ELASTIC_KV twice)
        const char * kvlend = std::getenv("LLAMA_SMALLFIT_KVLEND");
        if (kvlend && kvlend[0] && std::string(kvlend) != "0") {
            for (const char * name : { "LLAMA_ELASTIC_KV", "LLAMA_INK_SWA_GROW" }) {
                if (!std::getenv(name)) {
                    common_set_env(name, "1");
                }
                const char * v = std::getenv(name);
                applied += std::string(" ") + name + "=" + (v ? v : "?");
            }
        }
    }
    return applied;
}

static std::string rm_leading_dashes(const std::string & str) {
    size_t pos = 0;
    while (pos < str.size() && str[pos] == '-') {
        ++pos;
    }
    return str.substr(pos);
}

static std::string canonical_tag(const std::string & tag) {
    static const std::regex re_tag("[-.]([A-Z0-9_]+)$", std::regex::icase);
    std::smatch m;
    if (std::regex_search(tag, m, re_tag)) {
        std::string canon = m[1].str();
        for (char & c : canon) {
            c = (char) std::toupper((unsigned char) c);
        }
        return canon;
    }
    std::string upper = tag;
    for (char & c : upper) {
        c = (char) std::toupper((unsigned char) c);
    }
    return upper;
}

std::vector<std::string> common_preset::to_args(const std::string & bin_path) const {
    std::vector<std::string> args;

    if (!bin_path.empty()) {
        args.push_back(bin_path);
    }

    for (const auto & [opt, value] : options) {
        if (opt.is_preset_only) {
            continue; // skip preset-only options (they are not CLI args)
        }

        // use the last arg as the main arg (i.e. --long-form)
        args.push_back(opt.args.back());

        // handle value(s)
        if (opt.value_hint == nullptr && opt.value_hint_2 == nullptr) {
            // flag option, no value
            if (common_arg_utils::is_falsey(value)) {
                // use negative arg if available
                if (!opt.args_neg.empty()) {
                    args.back() = opt.args_neg.back();
                } else {
                    // otherwise, skip the flag
                    // TODO: maybe throw an error instead?
                    args.pop_back();
                }
            }
        }
        if (opt.value_hint != nullptr) {
            // single value
            args.push_back(value.empty() && opt.value_optional_default != nullptr ? opt.value_optional_default : value);
        }
        if (opt.value_hint != nullptr && opt.value_hint_2 != nullptr) {
            throw std::runtime_error(string_format(
                "common_preset::to_args(): option '%s' has two values, which is not supported yet",
                opt.args.back()
            ));
        }
    }

    return args;
}

std::string common_preset::to_ini() const {
    std::ostringstream ss;

    ss << "[" << name << "]\n";
    for (const auto & [opt, value] : options) {
        auto espaced_value = value;
        string_replace_all(espaced_value, "\n", "\\\n");
        ss << rm_leading_dashes(opt.args.back()) << " = ";
        ss << espaced_value << "\n";
    }
    ss << "\n";

    return ss.str();
}

void common_preset::set_option(const common_preset_context & ctx, const std::string & env, const std::string & value) {
    // try if option exists, update it
    for (auto & [opt, val] : options) {
        if (opt.env && env == opt.env) {
            val = value;
            return;
        }
    }
    // if option does not exist, we need to add it
    if (ctx.key_to_opt.find(env) == ctx.key_to_opt.end()) {
        throw std::runtime_error(string_format(
            "%s: option with env '%s' not found in ctx_params",
            __func__, env.c_str()
        ));
    }
    options[ctx.key_to_opt.at(env)] = value;
}

void common_preset::unset_option(const std::string & env) {
    for (auto it = options.begin(); it != options.end(); ) {
        const common_arg & opt = it->first;
        if (opt.env && env == opt.env) {
            it = options.erase(it);
            return;
        } else {
            ++it;
        }
    }
}

bool common_preset::get_option(const std::string & env, std::string & value) const {
    for (const auto & [opt, val] : options) {
        if (opt.env && env == opt.env) {
            value = val;
            return true;
        }
    }
    return false;
}

void common_preset::merge(const common_preset & other) {
    for (const auto & [opt, val] : other.options) {
        options[opt] = val; // overwrite existing options
    }
}

void common_preset::merge_router_args(const common_preset & router, bool has_own_decensor) {
    static const char * const env_decensor = "LLAMA_ARG_DECENSOR";
    static const char * const env_strength = "LLAMA_ARG_DECENSOR_STRENGTH";

    std::string router_spec;
    const bool keep_own = has_own_decensor && router.get_option(env_decensor, router_spec) && common_decensor_spec_is_auto(router_spec);
    if (!keep_own) {
        merge(router);
        return;
    }

    // the strength belongs to the map, so the two stay together
    common_preset rest = router;
    rest.unset_option(env_decensor);
    rest.unset_option(env_strength);
    merge(rest);
}

void common_preset::apply_to_params(common_params & params, const std::set<std::string> & handled_keys) const {
    for (const auto & [opt, val] : options) {
        if (!handled_keys.empty()) {
            if (!opt.env || handled_keys.find(opt.env) == handled_keys.end()) {
                continue;
            }
        }
        // apply each option to params
        if (opt.handler_string) {
            opt.handler_string(params, val);
        } else if (opt.handler_int) {
            opt.handler_int(params, std::stoi(val));
        } else if (opt.handler_bool) {
            opt.handler_bool(params, common_arg_utils::is_truthy(val));
        } else if (opt.handler_str_str) {
            // not supported yet
            throw std::runtime_error(string_format(
                "%s: option with two values is not supported yet",
                __func__
            ));
        } else if (opt.handler_void) {
            opt.handler_void(params);
        } else {
            GGML_ABORT("unknown handler type");
        }
    }
}

static std::map<std::string, std::map<std::string, std::string>> parse_ini_from_file(const std::filesystem::path & path) {
    std::map<std::string, std::map<std::string, std::string>> parsed;

    if (!std::filesystem::exists(path)) {
        throw std::runtime_error("preset file does not exist: " + path.string());
    }

    std::ifstream file(path);
    if (!file.good()) {
        throw std::runtime_error("failed to open server preset file: " + path.string());
    }

    std::string contents((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());

    static const auto parser = build_peg_parser([](auto & p) {
        // newline ::= "\r\n" / "\n" / "\r"
        auto newline = p.rule("newline", p.literal("\r\n") | p.literal("\n") | p.literal("\r"));

        // ws ::= [ \t]*
        auto ws = p.rule("ws", p.chars("[ \t]", 0, -1));

        // comment ::= [;#] (!newline .)*
        auto comment = p.rule("comment", p.chars("[;#]", 1, 1) + p.zero_or_more(p.negate(newline) + p.any()));

        // eol ::= ws comment? (newline / EOF)
        auto eol = p.rule("eol", ws + p.optional(comment) + (newline | p.end()));

        // ident ::= [a-zA-Z_] [a-zA-Z0-9_.-]*
        auto ident = p.rule("ident", p.chars("[a-zA-Z_]", 1, 1) + p.chars("[a-zA-Z0-9_.-]", 0, -1));

        // value ::= (!eol-start .)*
        auto eol_start = p.rule("eol-start", ws + (p.chars("[;#]", 1, 1) | newline | p.end()));
        auto value = p.rule("value", p.zero_or_more(p.negate(eol_start) + p.any()));

        // header-line ::= "[" ws ident ws "]" eol
        auto header_line = p.rule("header-line", "[" + ws + p.tag("section-name", p.chars("[^]]")) + ws + "]" + eol);

        // kv-line ::= ident ws "=" ws value eol
        auto kv_line = p.rule("kv-line", p.tag("key", ident) + ws + "=" + ws + p.tag("value", value) + eol);

        // comment-line ::= ws comment (newline / EOF)
        auto comment_line = p.rule("comment-line", ws + comment + (newline | p.end()));

        // blank-line ::= ws (newline / EOF)
        auto blank_line = p.rule("blank-line", ws + (newline | p.end()));

        // line ::= header-line / kv-line / comment-line / blank-line
        auto line = p.rule("line", header_line | kv_line | comment_line | blank_line);

        // ini ::= line* EOF
        auto ini = p.rule("ini", p.zero_or_more(line) + p.end());

        return ini;
    });

    common_peg_parse_context ctx(contents);
    const auto result = parser.parse(ctx);
    if (!result.success()) {
        throw std::runtime_error("failed to parse server config file: " + path.string());
    }

    std::string current_section = COMMON_PRESET_DEFAULT_NAME;
    std::string current_key;

    ctx.ast.visit(result, [&](const auto & node) {
        if (node.tag == "section-name") {
            const std::string section = std::string(ctx.ast.text(node));
            current_section = section;
            parsed[current_section] = {};
        } else if (node.tag == "key") {
            const std::string key = std::string(ctx.ast.text(node));
            current_key = key;
        } else if (node.tag == "value" && !current_key.empty() && !current_section.empty()) {
            parsed[current_section][current_key] = std::string(ctx.ast.text(node));
            current_key.clear();
        }
    });

    return parsed;
}

static std::map<std::string, common_arg> get_map_key_opt(common_params_context & ctx_params) {
    std::map<std::string, common_arg> mapping;
    for (const auto & opt : ctx_params.options) {
        for (const auto & env : opt.get_env()) {
            mapping[env] = opt;
        }
        for (const auto & arg : opt.get_args()) {
            mapping[rm_leading_dashes(arg)] = opt;
        }
    }
    return mapping;
}

static bool is_bool_arg(const common_arg & arg) {
    return !arg.args_neg.empty();
}

static std::string parse_bool_arg(const common_arg & arg, const std::string & key, const std::string & value) {
    // if this is a negated arg, we need to reverse the value
    for (const auto & neg_arg : arg.args_neg) {
        if (rm_leading_dashes(neg_arg) == key) {
            return common_arg_utils::is_truthy(value) ? "false" : "true";
        }
    }
    // otherwise, not negated
    return value;
}

common_preset_context::common_preset_context(llama_example ex)
        : ctx_params(common_params_parser_init(default_params, ex)) {
    common_params_add_preset_options(ctx_params.options);
    key_to_opt = get_map_key_opt(ctx_params);
}

common_presets common_preset_context::load_from_ini(const std::filesystem::path & path, common_preset & global) const {
    common_presets out;
    auto ini_data = parse_ini_from_file(path);

    for (auto section : ini_data) {
        common_preset preset;
        std::string section_name = section.first.empty() ? std::string(COMMON_PRESET_DEFAULT_NAME) : section.first;
        if (section_name != "*" && section_name != COMMON_PRESET_DEFAULT_NAME) {
            auto colon_idx = section_name.rfind(':');
            if (colon_idx != std::string::npos) {
                std::string tag       = section_name.substr(colon_idx + 1);
                std::string canon_tag = canonical_tag(tag);
                if (canon_tag != tag) {
                    section_name = section_name.substr(0, colon_idx + 1) + canon_tag;
                }
            }
        }
        preset.name = section_name;
        LOG_DBG("loading preset: %s\n", preset.name.c_str());
        for (const auto & [key, value] : section.second) {
            if (key == "version") {
                // skip version key (reserved for future use)
                continue;
            }

            LOG_DBG("option: %s = %s\n", key.c_str(), value.c_str());
            if (filter_allowed_keys && allowed_keys.find(key) == allowed_keys.end()) {
                throw std::runtime_error(string_format(
                    "option '%s' is not allowed in remote presets",
                    key.c_str()
                ));
            }
            if (key_to_opt.find(key) != key_to_opt.end()) {
                const auto & opt = key_to_opt.at(key);
                if (is_bool_arg(opt)) {
                    preset.options[opt] = parse_bool_arg(opt, key, value);
                } else if (value.empty() && opt.value_optional_default != nullptr) {
                    // "option =" is the bare option
                    preset.options[opt] = opt.value_optional_default;
                } else {
                    preset.options[opt] = value;
                }
                LOG_DBG("accepted option: %s = %s\n", key.c_str(), preset.options[opt].c_str());
            } else if (ignore_unknown_keys) {
                LOG_WRN("ignoring option '%s' from %s: not supported by this program\n", key.c_str(), path.string().c_str());
            } else {
                throw std::runtime_error(string_format(
                    "option '%s' not recognized in preset '%s'",
                    key.c_str(), preset.name.c_str()
                ));
            }
        }

        if (preset.name == COMMON_PRESET_DEFAULT_NAME && preset.options.empty()) {
            continue;
        }

        if (preset.name == "*") {
            // handle global preset
            global = preset;
        } else {
            out[preset.name] = preset;
        }
    }

    return out;
}

common_presets common_preset_context::load_from_cache() const {
    common_presets out;

    auto cached_models = common_list_cached_models();
    for (const auto & model : cached_models) {
        common_preset preset;
        preset.name = model.to_string();
        preset.set_option(*this, "LLAMA_ARG_HF_REPO", model.to_string());
        out[preset.name] = preset;
    }

    return out;
}

struct local_model {
    std::string name;
    std::string path;
    std::string path_mmproj;
    std::string path_draft;
};

// TODO @ngxson: handle "eagle3-" when it's supported by common_speculative_types_from_gguf()
static const char * draft_prefixes[] = { "mtp-", "dspark-", "dflash-" };

static bool is_mmproj_file(const std::string & fname) {
    return fname.find("mmproj") != std::string::npos;
}

static bool is_draft_file(const std::string & fname) {
    for (const auto & prefix : draft_prefixes) {
        if (fname.rfind(prefix, 0) == 0) {
            return true;
        }
    }
    return false;
}

common_presets common_preset_context::load_from_models_dir(const std::string & models_dir) const {
    const std::filesystem::path dir = models_dir;
    if (!std::filesystem::exists(dir) || !std::filesystem::is_directory(dir)) {
        throw std::runtime_error(string_format("error: '%s' does not exist or is not a directory\n", models_dir.c_str()));
    }

    std::vector<local_model> models;
    auto scan_subdir = [&models](const std::filesystem::path & subdir_path, const std::string & name) {
        std::filesystem::path model_file;
        std::filesystem::path first_shard_file;
        std::filesystem::path mmproj_file;
        std::filesystem::path draft_file;
        std::error_code ec;
        for (const auto & entry : std::filesystem::directory_iterator(subdir_path)) {
            if (!entry.is_regular_file(ec)) {
                continue;
            }
            const std::string fname = entry.path().filename().string();
            if (!string_ends_with(fname, ".gguf")) {
                continue;
            }
            if (is_mmproj_file(fname)) {
                mmproj_file = entry.path();
            } else if (is_draft_file(fname)) {
                if (draft_file.empty()) {
                    draft_file = entry.path(); // first sidecar found wins
                }
            } else if (fname.find("-00001-of-") != std::string::npos) {
                first_shard_file = entry.path();
            } else {
                model_file = entry.path();
            }
        }
        // single file model
        const std::filesystem::path & path = first_shard_file.empty() ? model_file : first_shard_file;
        if (!path.empty()) {
            models.push_back({
                /* name        */ name,
                /* path        */ path.string(),
                /* path_mmproj */ mmproj_file.string(), // can be empty
                /* path_draft  */ draft_file.string()   // can be empty
            });
        }
    };

    for (const auto & entry : std::filesystem::directory_iterator(dir)) {
        std::error_code ec;
        if (entry.is_directory(ec)) {
            scan_subdir(entry.path(), entry.path().filename().string());
            continue;
        }
        if (!entry.is_regular_file(ec)) {
            continue;
        }
        const std::string fname = entry.path().filename().string();
        if (!string_ends_with(fname, ".gguf")) {
            continue;
        }
        if (is_mmproj_file(fname) || is_draft_file(fname)) {
            continue; // companion file, cannot be loaded as a model on its own
        }
        // single file model
        std::string name = fname;
        string_replace_all(name, ".gguf", "");
        models.push_back({
            /* name        */ name,
            /* path        */ entry.path().string(),
            /* path_mmproj */ "",
            /* path_draft  */ ""
        });
    }

    // convert local models to presets
    common_presets out;
    for (const auto & model : models) {
        common_preset preset;
        preset.name = model.name;
        preset.set_option(*this, "LLAMA_ARG_MODEL", model.path);
        if (!model.path_mmproj.empty()) {
            preset.set_option(*this, "LLAMA_ARG_MMPROJ", model.path_mmproj);
        }
        if (!model.path_draft.empty()) {
            preset.set_option(*this, "LLAMA_ARG_SPEC_DRAFT_MODEL", model.path_draft);
        }
        out[preset.name] = preset;
    }

    return out;
}

common_preset common_preset_context::load_from_args(int argc, char ** argv) const {
    common_preset preset;
    preset.name = COMMON_PRESET_DEFAULT_NAME;

    bool ok = common_params_to_map(argc, argv, ctx_params.ex, preset.options);
    if (!ok) {
        throw std::runtime_error("failed to parse CLI arguments into preset");
    }

    return preset;
}

common_presets common_preset_context::cascade(const common_presets & base, const common_presets & added) const {
    common_presets out = base; // copy
    for (const auto & [name, preset_added] : added) {
        if (out.find(name) != out.end()) {
            // if exists, merge
            common_preset & target = out[name];
            target.merge(preset_added);
        } else {
            // otherwise, add directly
            out[name] = preset_added;
        }
    }
    return out;
}

common_presets common_preset_context::cascade(const common_preset & base, const common_presets & presets) const {
    common_presets out;
    for (const auto & [name, preset] : presets) {
        common_preset tmp = base; // copy
        tmp.name = name;
        tmp.merge(preset);
        out[name] = std::move(tmp);
    }
    return out;
}
