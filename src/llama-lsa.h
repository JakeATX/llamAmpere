#pragma once

// Latent sparse attention (LSA) quality probe, M0.
//
// Opt-in and lossy. Off unless LLAMA_LSA_MODE is set (or --attn-sparse is passed). For each full-attention layer
// that has a learned index map, each query row scores every KV cell in a small 64-dim index space, keeps the first
// `sinks` positions, the last `window` positions and the `keep` best-scoring others, and masks the rest out of the
// normal attention through the KQ mask. M0 stores no new state: the index keys are recomputed from the K cache in
// every step, so prompt-cache save/restore is unchanged.
//
// Modes:
//   key    : learned map. Index key = normalize(Wk^T k_nope), index query = Wq^T (sum of the group's q_nope heads).
//   pos    : like key, but cells are scored by the centroid of fixed blocks of `bucket` consecutive cells
//            (graph-level stand-in for the cluster step; the per-cell score breaks ties inside a block).
//   oracle : exact head-summed logits q.k; no map needed, upper bound for the selection.
//   mass   : exact attention mass; no map needed. Both diagnostics use LLAMA_LSA_LAYERS when no map is set.
//   quest  : training-free, real keys: blocks of `bucket` cells ranked per KV head by the upper bound
//            sum_c (Q+_c max_c + Q-_c min_c) from the block's per-channel K max/min (Q+/Q- = summed positive/negative
//            parts of the group's q heads). Plain K only, recomputed from K each step (probe; map = layer list only).
//
// The map lives in a sidecar GGUF written by scripts/lsa_convert_map.py: per layer `lsa.<il>.wq` and `lsa.<il>.wk`,
// f32, ne = [n_head_kv*head_dim, 64], with zero rows for the rotary dims so they apply to the cached (post-RoPE)
// keys and the post-RoPE queries directly.

#include "ggml.h"
#include "ggml-backend.h"

#include "llama.h"

#include <map>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

struct llama_lsa_config {
    enum mode_t { OFF = 0, KEY, POS, ORACLE, MASS, QUEST };

    mode_t      mode      = OFF;
    std::string map_path;           // LLAMA_LSA_MAP
    std::string missing_map;        // T20-FIXES: map_path when LSA was turned off because it could not be read (reason for the warning)
    std::string dropped_map;        // map_path when a preset's map was dropped (FITQ folder key order)
    int64_t     keep      = 4096;   // LLAMA_LSA_KEEP: long-range cells kept per query row
    bool        keep_set  = false;  // true when LLAMA_LSA_KEEP was explicitly provided in env
    double      keep_frac = 0.0;    // LLAMA_LSA_KEEP_FRAC: if > 0, keep = frac * n_kv instead
    int64_t     sinks     = 128;    // LLAMA_LSA_SINKS: first positions always kept
    int64_t     window    = 8192;   // LLAMA_LSA_WINDOW: last positions always kept (query position included)
    int64_t     bucket    = 8;      // LLAMA_LSA_BUCKET: block size for mode=pos
    int64_t     max_rows  = 16;     // LLAMA_LSA_MAX_ROWS: ubatches with more rows stay dense (prefill)
    int64_t     min_pos   = 0;      // LLAMA_LSA_MIN_POS: ubatches starting before this position stay dense
    bool        fa_sparse = false;  // LLAMA_LSA_FA_SPARSE: pass the kept count to FA (n_kv_max) for its sparse path
    bool        gather    = false;  // LLAMA_LSA_GATHER=1 (opt-in, plain f16/q8_0 K/V only): FA copies the union of the kept
                                    // cells into a compact K/V/mask and runs the normal kernel on it (exact vs the mask)
    bool        shared    = false;  // LLAMA_LSA_SHARED: one long-range pick per ubatch (summed row scores), not per row
    bool        shared_max = false; // LLAMA_LSA_SHARED=2 (block pick only): rank blocks by their best row's normalized
                                    // log share instead of the summed scores (FUSED_SEL: select op mode 2; else graph chain)
    bool        shared_union = false; // LLAMA_LSA_SHARED=3 (block or fused unit pick, one-sequence ubatch, T > 1): every row
                                    // picks its own keep budget, the rows' picks are OR-ed into one plane for all rows (each
                                    // row sees a superset of its own pick; the kernel reads the union, so BLKLIST applies)
    bool        blk_list  = false;  // LLAMA_LSA_BLKLIST=1 (SJ-KVaRN decode, shared block pick): the FA node takes the block
                                    // pick (ggml_flash_attn_ext_set_lsa_blocks) plus one per-graph mask, no per-layer mask
    bool        vk        = false;  // LLAMA_LSA_VK=1 (with BLKLIST=1 and COMP=2): compensation as virtual keys inside the
                                    // SJ-KVaRN stream kernel (ggml_flash_attn_ext_set_lsa_vk): no LSE output, no merge op;
                                    // the block means and rings of SJ-KVaRN layers are then kept in the rotated cache basis
    bool        packed    = false;  // LLAMA_LSA_PACKED=1: keep the packed I32 KQ mask for non-LSA layers (LSA layers get an F16 input)
    int64_t     pick_every = 1;     // LLAMA_LSA_PICK_EVERY=N (block pick, N > 1): reuse a layer's block pick for up to N - 1
                                    // decode/verify graphs; re-pick on invalidate, rewind, n_kv shrink or when a block
                                    // leaves the newest row's window. 1 = pick every graph (default)
    bool        blist_lean = false; // LLAMA_LSA_BLIST_LEAN=1: block-list compensation counts broadcast row 0 instead of
                                    // repeating it to [nu, T] (same values, one fewer full-width copy per layer)
    bool        pick_check = false; // LLAMA_LSA_PICK_CHECK=1 (diagnostic, unit pick + PICK_EVERY): a reuse graph also builds
                                    // the fresh pick and logs its overlap with the reused one; attention still uses the reused pick
    bool        elig_drop = false;  // LLAMA_LSA_ELIG=1 (block pick): a block may take a pick iff it has >= 1 visible droppable cell
                                    // (any row), not by its first cell's position (plain cache: holes / multi-seq cells)
    bool        smax_chain = false; // LLAMA_LSA_SMAX_CHAIN=1: SHARED=2 + FUSED_SEL keeps the graph chain (A/B; default fused op)
    bool        fast      = false;  // LLAMA_LSA_FAST: copy the kept cells out and attend over them only (llama-lsa-gather.h);
                                    // one pick per ubatch (as shared) with the window widened to cover every row
    bool        per_head  = false;  // LLAMA_LSA_PER_HEAD: each KV head picks its own cells (oracle/mass/key: one FA per group; SJ key + index cache: per-head index keys, per-head mask at decode widths)
    bool        sj_compact = false; // LLAMA_LSA_SJ_COMPACT: SJ-KVaRN only, pass the kept-union bound to FA (n_kv_max) so the
                                    // CUDA compact path gathers the kept cells and attends over them only (not the whole cache)
    bool        idx_cache = false;  // LLAMA_LSA_IDX_CACHE: keep the normalized 64-dim index keys in a side cache (M1a),
                                    // written as K is stored, instead of recomputing them from all of K every step
    bool        idx_q8    = false;  // LLAMA_LSA_IDX_Q8: index cache stored as q8_0 (34 B per 32 values instead of 64 B), so the
                                    // per-cell pick reads ~half the bytes; lossy in the pick only. Not with LLAMA_LSA_BLOCK_SUM.
    bool        idx_q4    = false;  // LLAMA_LSA_IDX_Q4 (8 GB test, opt-in): index cache stored as q4_0 (18 B per 32 values);
                                    // wins over IDX_Q8; lossy in the pick only. Not with LLAMA_LSA_BLOCK_SUM.
    bool        idx_skip_dense = false; // LLAMA_LSA_IDX_SKIP_DENSE (8 GB test, opt-in): no index cache on a layer that
                                    // LLAMA_LSA_KEEP_FRAC_LAYERS makes dense (L:1): it was written every token, never read
    bool        mean_chunks = false; // LLAMA_LSA_MEAN_CHUNKS=1 (8 GB profile, opt-in): a full block-means rebuild runs in at
                                    // most 8 chunks (bounds its F32 scratch; same means, bitwise)
    bool        mean_q8   = false;  // LLAMA_LSA_MEAN_Q8=1 (FIT8D-LSAMEAN): store LSA block-mean cache and carry ring as
                                    // q8_0 (34 B per 32 values instead of 64 B), halving mean-cache VRAM (~62 MiB on 8dense)
    double      topp      = 0.0;    // LLAMA_LSA_TOPP: if > 0, inside the keep cap keep only the smallest set of middle cells
                                    // whose index-softmax mass reaches this share (adaptive keep per row and layer)
    double      topp_tau  = 2.0;    // LLAMA_LSA_TOPP_TAU: softmax scale on row z-scores of the index score
    double      topp_min  = 0.02;   // LLAMA_LSA_TOPP_MIN: floor, this share of n_kv is always kept (best index scores)
    int64_t     block     = 0;      // LLAMA_LSA_BLOCK: key mode picks whole blocks of this many cells (aligned to cell 0),
                                    // ranked by the block's share of softmax(block_tau * index score); 0 = per-cell pick
    double      block_tau = 2.0;    // LLAMA_LSA_BLOCK_TAU: softmax scale for the block mass (box 11-04: 0.125 cost ~2.6x
                                    // KLD at m25 on SJ-KVaRN, 0.5 and 2.0 match the per-cell pick; was 0.125)
    bool        comp      = false;  // LLAMA_LSA_COMP: q8_0/f16 KV probe, T <= comp_max_t: every dropped block of `block` cells
                                    // (128 if no block mode) re-enters the softmax as one stand-in key/value (block mean K,
                                    // mean V) with log(dropped cells in it) added to its logit (centroid compensation)
    bool        comp_fast = false;  // LLAMA_LSA_COMP=2 (needs LLAMA_LSA_IDX_CACHE=1): same math without dense scores: masked
                                    // FA also writes its row log-sum-exp, block means come from a per-layer cache refreshed
                                    // for the blocks each ubatch writes (full rebuild when the index cache is invalid)
    double      comp_bias = 0.0;    // LLAMA_LSA_COMP_BIAS: added to the stand-in logits
    bool        comp_drop = false;  // LLAMA_LSA_COMP_DROP=1 (probe, COMP=1 only): stand-in key/value = mean over the block's
                                    // DROPPED cells only (today: mean over all B cells, kept ones included); the probe builds f32
                                    // [D*H_kv, T, n_blocks] tensors (T <= comp_max_t rows), not free
    bool        comp_var  = false;  // LLAMA_LSA_COMP_VAR=1 (probe, COMP=1 only): stand-in logit += 0.5*scale^2*sum_d q_d^2*var_d
                                    // (diagonal K variance of the same cell set: log E[exp] of a Gaussian); +1 K-sized plane
    int64_t     comp_max_t = 64;    // LLAMA_LSA_COMP_MAX_T: wider ubatches skip the compensation
    bool        comp_lb   = false;  // LLAMA_LSA_COMP_LB=1 (opt-in, A5): fast compensation also on the 3/2 and 3/3 trellis
                                    // SJ-KVaRN bodies (the low-bit tile kernel writes the LSE in its uniform fixup)
    bool        block_sum = false;  // LLAMA_LSA_BLOCK_SUM: with LLAMA_LSA_BLOCK and the index cache, rank blocks by an upper
                                    // bound from per-block channel max/min of the index keys (kept next to the index cache,
                                    // updated for the blocks each ubatch writes) instead of scoring every cell
    int         block_sum_mode = 1; // LLAMA_LSA_BLOCK_SUM=2: the two planes hold the channel mean and variance instead of
                                    // max/min; block score = tau*(q.mean) + tau^2/2*(q^2.var), the Gaussian estimate of the
                                    // block's log softmax mass (minus log B), i.e. of the exact unit logsumexp pick
    int         page_sum = 0;       // LLAMA_LSA_PAGE_SUM=16|32|64 (1 = 32): bytes per page of the compact page summaries
                                    // (ggml-lsa-page.h, quantized centroid of the index keys at d_idx = 64) that replace the
                                    // BLOCK_SUM planes; sets block_sum, keeps IDX_Q8/Q4. 0 = off. 256: 8 INT4 sub-page
                                    // centroids of 16 cells per 128-cell page (page score = best sub-page). 272: dual box
                                    // (INT4 channel min / max of 4 sub-pages of 32 cells on an fp16 scale), score = z-max of
                                    // the upper bound and the midpoint. 528: 256 + 272, score = z-max of the box upper
                                    // bound and the best sub-page centroid
    int64_t     page_rerank = 0;    // LLAMA_LSA_PAGE_RERANK=M (PAGE_SUM=256/272/528, default 2): the summary scores keep M x
                                    // keep candidate pages, their exact Q8 index logsumexp picks the final pages (0 = off);
                                    // runs with or without FUSED_SEL, not with SLICE or SHARED=2 at T > 1 (direct pick)
    bool        sum_op = false;     // LLAMA_LSA_SUM_OP=1 (with BLOCK_SUM + FUSED_SEL): the select op scores the blocks from the
                                    // summary planes itself (one launch; no matmuls / [nbs, T] score tensor in the graph)
    bool        blk_mask_legacy = false; // LLAMA_LSA_BLK_MASK_LEGACY=1: block-sum mask built per layer the old way
    bool        comp_cnt_legacy = false; // LLAMA_LSA_COMP_CNT_LEGACY=1: COMP=2 dropped counts from the full-width step/mul build
                                         // (control for the shared base mask; masks are bit-identical)
    bool        comp_cnt_exp = false;    // LLAMA_LSA_COMP_CNT_EXP=1: COMP=2 dropped counts from exp(mask) even when the block
                                         // pick hands them over (control for the block-count shortcut; same integers)
    bool        blk_lse   = false;  // LLAMA_LSA_BLK_LSE=1: per-cell block pick ranks blocks by the floor-free block logsumexp (REC_BLK always does)
    bool        fused_sel = false;  // LLAMA_LSA_FUSED_SEL=1: block pick (eligibility + top-k + select) as one op (GGML_OP_LSA_BLOCK_SELECT)
    bool        headsplit = true;   // LLAMA_LSA_HEADSPLIT=0 (default on; kill switch): allow SJ-KVaRN head split under -sm tensor when LSA is on
    bool        graph_reuse = true; // LLAMA_LSA_GRAPH_REUSE=1 (default on for eligible LSA runs, including adaptive keep and dense presets; kill switch =0): an LSA graph may be reused
                                    // like a dense one once its index and mean caches are settled (including when
                                    // LLAMA_LSA_RESIDENT=auto keeps bodies on-card or with fixed-buffer resident slots;
                                    // see llama_lsa_graph_reuse_eligible and llm_graph_input_attn_kv)
    bool        unit_op   = false;  // LLAMA_LSA_UNIT_OP=1 (with FUSED_SEL + REFINE): index scoring + unit logsumexp in one op (GGML_OP_LSA_UNIT_LSE), both selects read its [n_kv/F, T] output; no score tensor
    bool        fused_comp = false; // LLAMA_LSA_FUSED_COMP=1: COMP=2 stand-in scores + softmax + merge as one op (GGML_OP_LSA_COMP_MERGE)
    bool        ring_legacy = false; // LLAMA_LSA_RING_LEGACY=1: SJ-KVaRN COMP=2 staging ring of n_ubatch + 2 blocks per layer (old)
    int64_t     ring_rows  = 0;     // LLAMA_LSA_RING_ROWS: persistent per-layer carry ring (default 4 blocks, >= 2 blocks); the
                                    // ubatch's own rows are staged in graph scratch, shared by all layers
    bool        rec_blk   = false;  // LLAMA_LSA_REC_BLK=1 (with LLAMA_LSA_BLOCK, key mode): the record pick ranks whole blocks
                                    // by their tau block score (top-k over n_kv/B blocks, not n_kv cells) and builds the mask
                                    // from the shared per-graph base; drops the per-cell top-k's one partial block
    int64_t     refine    = 0;      // LLAMA_LSA_REFINE=F (with LLAMA_LSA_BLOCK=B, key mode, per-cell pick; 0 = off): two-stage
                                    // pick. Rank the middle blocks by the block score, keep REFINE_MULT x keep/B candidate
                                    // blocks, then take the best keep cells inside them by the logsumexp score of F-cell
                                    // units (F = 1: per cell; F = 16: SJ-KVaRN strips). F must divide B.
    int64_t     blist_min_unit = 16; // LLAMA_LSA_BLKLIST_FINE=1: units below 16 cells (REFINE = 1/2/4/8, power of 2) also go to
                                    // the SJ-KVaRN block list (the kernels resolve the pick per position; 16-cell strips with
                                    // no picked cell are skipped). Default 16: finer unit picks keep the per-layer mask
    bool        refine_sh = false;  // LLAMA_LSA_REFINE_SH=1 (REFINE + FUSED_SEL + SHARED, T > 1): both refine stages pick once
                                    // per ubatch (select op shared mode), so the unit pick can go to the SJ-KVaRN block list
    bool        refine_collapse = false; // LLAMA_LSA_REFINE_COLLAPSE=1 (default off): with
                                    // REFINE = BLOCK (F = B) and no slice the two refine selects (kc gating ku) are one select
                                    // of ku: the top ku of the top kc >= ku with the same keys and tie order is the top ku
    bool        compact_cpos = false; // LLAMA_LSA_COMPACT_CPOS=1 (default off): B-cell block
                                    // selects read one first-cell position per block instead of the per-cell row
    bool        q8_lse = false;     // LLAMA_LSA_Q8_LSE=1 (opt-in): Q8_0 d_idx = 64 index with REFINE = BLOCK = 128 scores
                                    // the pages with the dedicated Q8 unit logsumexp kernel (GGML_OP_LSA_UNIT_LSE) instead
                                    // of the index matmul + cells select
    double      refine_mult = 2.0;  // LLAMA_LSA_REFINE_MULT: candidate blocks = mult x keep/B (>= 1)
    double      r2_mult   = 0.0;    // LLAMA_LSA_R2_MULT=M (>= 1): two-stage shortlist rerank multiplier (M * keep)
    bool        r2_fused  = false;  // LLAMA_LSA_R2_FUSED=1 (opt-in, 1 user): fuse shortlist exact-K attention mass (GGML_OP_LSA_R2_MASS)
    bool        r2_sj     = false;  // LLAMA_LSA_R2_SJ=1 (opt-in, needs LLAMA_LSA_R2_FUSED=1): SJ-KVaRN 4/4 K-only scorer for R2 mass
    std::string dump;               // LLAMA_LSA_DUMP=<prefix>: probe only, plain K/V: the first decode graph (T <= 8,
                                    // n_kv >= LLAMA_LSA_DUMP_MIN_KV) of each LSA layer writes q, K, V, index/exact score,
                                    // mask and positions as f32 files <prefix>.L<il>.<name>.f32; attention stays dense
                                    // Oracle/mass mode needs no map, so calibration can precede the first fitted map.
    int64_t     dump_min_kv = 32768; // LLAMA_LSA_DUMP_MIN_KV
    std::string score_log;          // LLAMA_LSA_SCORE_LOG=<prefix> (diagnostic, needs LLAMA_LSA_UNIT_OP=1 + REFINE + FUSED_SEL):
                                    // every graph with n_kv >= LLAMA_LSA_SCORE_LOG_MIN_KV appends, per LSA layer, row 0's
                                    // position and the max over rows of each F-cell unit's logsumexp score (f16) to
                                    // <prefix>.L<il>.f16, so residency/keep studies can replay picks offline at any keep
    int64_t     score_log_min_kv = 32768; // LLAMA_LSA_SCORE_LOG_MIN_KV
    double      resident  = 0.0;    // LLAMA_LSA_RESIDENT=<pct> (opt-in, SJ-KVaRN, one stream, D 256, G 128):
                                    // the sealed body of each LSA layer lives in pinned host RAM and the card keeps <pct>%
                                    // of its 16-cell strips (scalar 4/4, ggml_backend_cuda_qsa_strip_buffer_type) or of
                                    // its whole 128-cell records (3/3t, 3/2t and other low-bit bodies,
                                    // ggml_backend_cuda_qsa_page_buffer_type) in CLOCK slots, filled from the pick before
                                    // each decode attention; records without a slot are read from the host master, so the
                                    // output does not depend on residency. Also turns on the exact tile skip.
                                    // 0 = off (body on the card, byte-identical)
    bool        sj_skip   = false;  // LLAMA_LSA_SJ_SKIP: SJ-KVaRN decode kernel walks only the body records some row keeps
                                    // (sets GGML_SJKVARN_LIVE_RECORDS=1; pair with LLAMA_LSA_BLOCK=128 so records die whole)
                                    // LLAMA_LSA_SJ_SKIP=2: also skip dead 16-cell strips inside live records (GGML_SJKVARN_LIVE_STRIPS=1)
    bool        recall    = false;  // LLAMA_LSA_RECALL: plain-K probe, T <= 64: per layer, the share of the true attention
                                    // probability (all q heads) that falls on the kept cells, logged at WARN every 256 steps
    bool        stats     = false;  // LLAMA_LSA_STATS: log the mean kept share per layer (WARN, every 256 steps; syncs)
    bool        spec_recall = false; // LLAMA_LSA_SPEC_RECALL: diagnostic only; queries one to three layers ahead
    // LLAMA_LSA_J3=1 (opt-in, needs LLAMA_LSA_RESIDENT record pages): look-ahead prefetch into the slots of later LSA
    // layers on a side copy stream. Never changes what attention reads (a record without a slot comes from the master).
    // Sources, each its own switch: _A3=<pct> stale query three mapped layers ahead (pct of the target's pick budget,
    // 100/110/125/150, default 150, 0 off); _A1=<pct> one layer ahead, top-up of what is not already resident (default
    // 150, 0 off); _PREV=0/1 the target's previous-step pick (default 1, also keeps those slots from prefetch eviction).
    // _FIRST=N: the first N mapped layers keep the whole body on the card (default 3; no earlier layer to predict them).
    bool        j3        = false;
    bool        j3_auto   = false; // disabled by default (opt-in look-ahead prefetch via LLAMA_LSA_J3=1)
    int         j3_a3     = 150;
    int         j3_a1     = 150;
    bool        j3_prev   = true;
    int         j3_first  = 3;
    // LLAMA_LSA_J3_LEAD=1 (opt-in, needs J3 and LLAMA_LSA_RESIDENT_FIRST=N): look-ahead N mapped layers instead of 3
    // (j3_first = N too), so the N whole-body leading layers are the lead time of every prefetch; also runs on 4/4
    // strip slots and per stream under LLAMA_LSA_MULTI
    bool        j3_lead   = false;
    int         j3_ahead  = 3;
    // LLAMA_LSA_J3_XLAYER=1 (opt-in, needs Dynamic Tiered KV, one stream; replaces the other J3 predictors): when an LSA
    // layer has picked its strips, the next LSA layer stages the best of the same strips that it has no VRAM copy of. Uses
    // the scores of the pick already made (no matmul, no index scan) and only free stage slots, never a hot slot.
    // _K=N: at most N strips per layer and step (0..256); _SAFETY=N: stage slots kept free on top of the layer's expected
    // own misses; _MARGIN=x: a strip must score at least x of the way from the weakest to the best picked strip (0..1).
    bool        j3_xlayer        = false;
    int         j3_xlayer_k      = 64;
    int         j3_xlayer_safety = 32;
    double      j3_xlayer_margin = 0.25;
    // LLAMA_LSA_MULTI=1 (opt-in, MULTI4LSA): SJ-KVaRN with several streams (one per sequence, -np > 1) keeps one set of
    // LSA side caches (index, block means, staging ring, pick, owner) per stream and builds the LSA mask per stream, so
    // every slot runs LSA at once. Off: one set, one owner (unchanged). Refused with LLAMA_LSA_PACKED, _J3 and _GATHER.
    bool        multi     = false;
    // LLAMA_LSA_MULTI_BATCH=1 (opt-in, needs LLAMA_LSA_MULTI=1): the part of the per-stream chain that only reads the
    // ubatch's own rows runs once for all streams: the index keys rms_norm(Wk^T k) and the index query Wq^T sum_g(q)
    // are one node each over every row, and each stream takes its columns. Same math per row; the matmul sees more
    // columns at once, so the last bits may differ from the per-stream nodes. Off: one chain per stream (unchanged).
    bool        multi_batch = false;
    // LLAMA_LSA_MULTI_REUSE=1|2 (opt-in, needs LLAMA_LSA_MULTI=1): a graph built under LLAMA_LSA_MULTI may be kept for
    // the next ubatch (default: rebuilt every ubatch) when each stream chunk is still the same sequence, no chunk starts
    // at position 0, every stream's attended length is unchanged, its caches are settled (nothing to commit) and no LSA
    // cache changed since the build (llama_lsa_graph_gen). 1 = under the settings LLAMA_LSA_GRAPH_REUSE accepts (no
    // resident slots); 2 = also with resident slots (LLAMA_LSA_RESIDENT / _MIB; never J3). See llama_lsa_multi_reuse_on.
    int         multi_reuse = 0;
    // LLAMA_LSA_RESIDENT_FIRST=N (opt-in, MULTI4LSA W4): with LLAMA_LSA_RESIDENT the first N mapped LSA layers keep their
    // whole body on the card (no slots, no fetch), independent of J3; 0 = off (J3 keeps its own _J3_FIRST rule)
    int         resident_first = 0;
    std::string layers;             // LLAMA_LSA_LAYERS: comma list of layer ids to sparsify (default: all mapped)
    std::string keep_frac_layers;   // LLAMA_LSA_KEEP_FRAC_LAYERS: "il:frac,il:frac" per-layer override of keep_frac
                                    // (frac of n_kv; 1 or more = that layer stays dense)
    std::string keep_sched;         // LLAMA_LSA_KEEP_SCHED="64K:0.5,128K:0.4,192K:0.3,260K:0.25" (opt-in): keep fraction
                                    // by context length (n_kv of the graph, K = 1024). Below the first point every layer
                                    // stays dense (no pick); at or past a point its fraction holds until the next point.
                                    // Replaces LLAMA_LSA_KEEP_FRAC / LLAMA_LSA_KEEP; per-layer KEEP_FRAC_LAYERS still win.
                                    // n_kv is part of every graph's shape, so a step never reuses a stale graph.
    double      resident_mib = 0.0; // LLAMA_LSA_RESIDENT_MIB=<MiB> (opt-in): fixed on-card slot budget for all
                                    // LLAMA_LSA_RESIDENT layers together, split evenly; wins over the <pct> size.
                                    // Setting it alone turns residency on.
    bool        resident_auto = false; // LLAMA_LSA_RESIDENT=auto (opt-in): size the slots from the VRAM left after the
                                    // model, the rest of the KV cache and LLAMA_LSA_RESIDENT_RESERVE_MIB (compute + margin),
                                    // aiming for >= LLAMA_LSA_RESIDENT_TARGET % of records on the card; residency stays off
                                    // when the whole body fits or the pinned master would leave < 5 GiB host RAM.
                                    // One log line gives the choice and the reason (llama_lsa_resident_fit, llama-lsa-fit.h).
                                    // LLAMA_LSA_RESIDENT=<pct> or LLAMA_LSA_RESIDENT_MIB win over auto.
    double      resident_reserve_mib = 1536.0; // LLAMA_LSA_RESIDENT_RESERVE_MIB (auto): compute buffers (~860 MiB at 100K) + margin
    bool        resident_reserve_set = false; // the env set LLAMA_LSA_RESIDENT_RESERVE_MIB / _COMPUTE_MIB: a measured compute
    bool        resident_compute_set = false; // buffer (llama_lsa_note_compute) does not replace that value
    double      resident_compute_mib = 1024.0; // LLAMA_LSA_RESIDENT_COMPUTE_MIB (auto): compute buffers alone, no margin; the
                                    // non-resident fall-back is only taken if the bodies fit next to this
    double      resident_margin_mib = -1.0; // LLAMA_LSA_RESIDENT_MARGIN_MIB (auto): free VRAM left after slots + compute;
                                    // < 0 = the default (reserve - compute, 512 MiB). Explicit --fit-target sets it (common.cpp)
                                    // when the env is unset, so auto keeps the same free margin as the fit (7,680 MiB cap on
                                    // an 8 GB card = --fit-target 512). LLAMA_LSA_RESIDENT_RESERVE_MIB still wins over both.
    std::string resident_margin_from; // LLAMA_LSA_RESIDENT_MARGIN_FROM: where the margin came from, for the auto log line
    double      resident_target = 80.0; // LLAMA_LSA_RESIDENT_TARGET (auto): wanted % of records on the card
    bool        resident_keep_fit = false; // LLAMA_LSA_RESIDENT_LOWER_KEEP=1 (old name _KEEP_FIT; auto, opt-in, lossy): if the auto share is
                                    // below one row's read set, cap the keep fraction so the read set fits the slots
    double      resident_keep_min = 0.25; // LLAMA_LSA_RESIDENT_KEEP_MIN: the cap never goes under this fraction
    bool        adapt             = false; // LLAMA_LSA_ADAPT (default on when LSA is enabled; =0 kill switch for flat-keep):
                                    // start-max / shrink-to-floor runtime keep controller; starts at max on-card keep,
                                    // smoothly gives back under depth or VRAM pressure, never below keep_min_cells
    int64_t     keep_min_cells    = 0;     // LLAMA_LSA_KEEP_MIN_CELLS: hard floor in cells (default 51072 when adapt is on, 0 otherwise;
                                    // also enforces a cell floor on LLAMA_LSA_RESIDENT_LOWER_KEEP when > 0)
    int64_t     keep_max_cells    = 0;     // LLAMA_LSA_KEEP_MAX_CELLS: optional ceiling on start-max long-range keep cells (0 = auto from VRAM/residency)
    bool        resident_stage_auto = true; // LLAMA_LSA_RESIDENT_AUTO_STAGE (auto, default 1): when auto keeps a slot pool
                                    // below one step's read set, size the record-page stage for the excess; an explicit
                                    // GGML_CUDA_LSA_RESIDENT_STAGE wins (auto stage then off)
                                    // LLAMA_LSA_RESIDENT_FREE_MIB (auto, test hook): use this as the device's free VRAM
    int64_t     slice           = 0;   // LLAMA_LSA_SLICE=<cells> (opt-in, lossy vs the global pick): every select node
                                    // (cells / block / summary, both refine stages) cuts the units into slices of this many cells; each
                                    // slice keeps its own share of keep (largest remainder), no global top-k. A fused
                                    // decode kernel could then pick per slice in one launch. 0 = global pick (unchanged)
    bool        resident_block_auto = false; // LLAMA_LSA_BLOCK unset + explicit LLAMA_LSA_RESIDENT / _MIB: block = 128 and
                                    // blk_lse = 1 unless LLAMA_LSA_BLK_LSE / _REC_BLK is set (LLAMA_LSA_RESIDENT_BLOCK=0 = old pick)
    double      resident_sticky = 0.0; // LLAMA_LSA_RESIDENT_STICKY=<b> (opt-in, record pages only): the pick adds b (log
                                    // scale, so e^b times the mass) to a unit whose 128-cell record is already in a card
                                    // slot, so near-ties go to resident records and fewer are fetched. Output then depends
                                    // on slot history: a restore is exact vs a run with the same slots, not vs any run.

    bool   mapless_probe() const {
        return map_path.empty() && (mode == ORACLE || mode == MASS);
    }
    bool   layer_enabled(int il) const;
    double keep_frac_for(int il) const; // per-layer override, else keep_frac
    double keep_frac_for(int il, double base) const; // per-layer override, else base
    // LLAMA_LSA_KEEP_SCHED: fraction at this n_kv; 0 = below the first point (dense), < 0 = no schedule
    double keep_frac_sched(int64_t n_kv) const;
};

// parse freshly from the current environment (used by llama_lsa_cfg() and unit tests)
llama_lsa_config llama_lsa_cfg_from_env();

// parsed once from the environment
const llama_lsa_config & llama_lsa_cfg();
// turns LSA off for the whole process (a preset's map that does not fit the loaded model)
void llama_lsa_drop_map();
// the dropped map, nullptr if none was (declared for common/ in llama-ext.h)
LLAMA_API const char * llama_lsa_dropped_map();

// Config-level guard for LLAMA_LSA_R2_FUSED: nullptr if active, else reason string for the one-shot inactive log line.
const char * llama_lsa_r2_inactive_reason(const llama_lsa_config & c, int n_seq_max, bool one_seq);

// Build the logging probe's coarse gate and fine pick with the same cell-to-unit map.
ggml_tensor * llama_lsa_build_recall_pick(ggml_context * ctx, ggml_tensor * scores, ggml_tensor * mask,
        ggml_tensor * cell_pos, ggml_tensor * q_pos, int block, int refine, float tau,
        int window, int sinks, int coarse_keep, int fine_keep, int budget_pct = 100);

// LLAMA_LSA_GRAPH_REUSE (default on, =0 kill switch) and no setting whose graph depends on more than
// (n_tokens, n_kv, settled caches, fixed resident buffers): pick reuse, min_pos, dumps/score logs, spec_recall
// and J3 keep rebuilding per ubatch. LLAMA_LSA_J3_XLAYER is eligible: its ops have a fixed shape, and whether they are
// built depends only on what the input checks compare anyway (tier stage, n_kv against the hot cells, rows). Both on-card bodies (has_resident = false, e.g. RESIDENT=auto on-card or
// -sm tensor meta backend) and fixed-buffer resident slots (has_resident = true) are eligible.
bool llama_lsa_graph_reuse_eligible(const llama_lsa_config & c, bool has_resident);
bool llama_lsa_graph_reuse_on(bool has_resident = false);
struct llama_lsa_reuse_state {
    bool     has_cell_pos    = false;
    bool     training        = false;
    bool     tree1seq_live   = false;
    bool     is_sj_kvarn     = false;
    bool     built_resident  = false;
    bool     cur_resident    = false;
    int32_t  built_seq       = -1;
    int32_t  cur_seq         = -1;
    int64_t  built_pos0      = 0;
    bool     cur_pos0_nz     = false;
    int64_t  built_n_kv      = 0;
    int64_t  cur_n_kv        = 0;
    uint64_t built_graph_gen = 0;
    uint64_t cur_graph_gen   = 0;
    bool     commits_empty   = true;
    bool     built_adapt_valid   = false;
    bool     cur_adapt_valid     = false;
    int64_t  built_adapt_keep_lr = -1;
    int64_t  cur_adapt_keep_lr   = -1;
    bool     built_adapt_dense   = false;
    bool     cur_adapt_dense     = false;
};
// Full single-stream LSA reuse check used by lsa_graph_reusable() in llama-graph.cpp
bool llama_lsa_reuse_step_ok(const llama_lsa_config & c, const llama_lsa_reuse_state & s);
// LLAMA_LSA_MULTI_REUSE and a configuration it serves (the rules of llama_lsa_graph_reuse_eligible; level 1 requires
// !has_resident, level 2 also serves active resident slots; never J3 or spec_recall); LLAMA_LSA_GRAPH_REUSE is not needed
bool llama_lsa_multi_reuse_eligible(const llama_lsa_config & c, bool has_resident);
bool llama_lsa_multi_reuse_on();
bool llama_lsa_multi_reuse_on(bool has_resident);
// gate count of LLAMA_LSA_MULTI_REUSE (this thread). 1: an attention input of the graph being checked accepts the kept
// graph. 2 / 0: llama_context kept / rebuilt that graph; a kept graph with an accepting input is counted and logged at
// powers of two ("LSA multi-stream graph reuse: N graphs reused"). No-op unless llama_lsa_multi_reuse_on().
void llama_lsa_multi_reuse_note(int what);
// rows [o, o + n) of a ubatch are one sequence each, all of the stream strm, and the first is not position 0
bool llama_lsa_chunk_is_stream(const int32_t * pos, const int32_t * n_seq_id, int32_t * const * seq_id, uint32_t o, uint32_t n,
        int32_t strm);
// bumped whenever a built LSA graph may have gone stale: a cache entry was created, invalidated, forgotten or restored
uint64_t llama_lsa_graph_gen();

// LLAMA_LSA_RESIDENT_LOWER_KEEP: cap on the keep fraction (frac) or cells (absolute LLAMA_LSA_KEEP) set once by the KV
// cache's resident sizing before any graph is built; 0 = no cap (default, every pick unchanged)
void   llama_lsa_set_keep_cap(double frac, int64_t cells);
double llama_lsa_keep_cap_frac();
int64_t llama_lsa_keep_cap_cells();

// LLAMA_LSA_ADAPT=1: per-KV-cache runtime start-max / shrink-to-floor controller.
// init() registers the cache's context capacity, on-card resident tokens, VRAM reserve/span, and KV devices,
// and logs both on-card resident tokens and initial attended keep cells.
// eval() resolves keep_lr for the current n_kv and live VRAM pressure (logging on shrink/change when !is_reserve).
// resolve_keep_lr() is the single keep resolver for graph builds (adaptive when cfg.adapt, legacy otherwise);
// returns false if the layer should stay dense, true with *keep_lr_out set if sparse.
void    llama_lsa_adapt_init(const void * ctx_key, int64_t kv_size, int64_t resident_tokens,
        int64_t reserve_bytes, int64_t span_bytes, const ggml_backend_dev_t * devs, size_t n_devs);
void    llama_lsa_adapt_set_resident_tokens(const void * ctx_key, int64_t resident_tokens);
void    llama_lsa_adapt_begin_graph(bool is_reserve);
int64_t llama_lsa_adapt_eval(const llama_lsa_config & cfg, int64_t n_kv, bool is_reserve);
bool    llama_lsa_adapt_peek(const llama_lsa_config & cfg, int64_t n_kv, int64_t * keep_lr_out, bool * dense_out);
bool    llama_lsa_resolve_keep_lr(const llama_lsa_config & cfg, int il, int64_t n_kv, bool is_reserve, int64_t * keep_lr_out);

// LLAMA_LSA_RESIDENT=auto: compute buffer bytes a memory-check pass (no_alloc context) measured for a device (largest
// seen per device); the real context's resident sizing uses it instead of the default reserve (llama_lsa_resident_reserve).
// 0 = no measurement.
void    llama_lsa_note_compute(const void * dev, int64_t bytes);
int64_t llama_lsa_measured_compute(const void * dev);

// Per-layer map tensors on the given buffer type. Returns false if there is no map for this layer
// (or, for mode=oracle, if the layer is not listed in the map), and logs once if the file cannot be read.
// the layer is LSA-enabled and the map has its index rows (host check, no device copy)
bool llama_lsa_map_has_layer(int il);
bool llama_lsa_test_load_map(const char * path); // tests: the production map loader on a throwaway map
// fork (LOOPSC): a KV slot that repeats another layer (qwen35 looped core, T > 1) reads that layer's map rows;
// phys < 0 removes the alias. Set at model load, before any context is built; every qwen35 load clears the table first
// (one alias table per process: two qwen35 files with different loop settings in one process are not supported).
void llama_lsa_set_layer_alias(int slot, int phys);
void llama_lsa_clear_layer_alias();
bool llama_lsa_get_map(int il, ggml_backend_buffer_type_t buft, ggml_tensor ** wq, ggml_tensor ** wk);

// M1a index-key side cache (LLAMA_LSA_IDX_CACHE=1): one F16 (q8_0 with LLAMA_LSA_IDX_Q8) [d_idx, kv_size, n_head]
// tensor per KV cache layer tensor; n_head = 1 for the shared key, n_head_kv for the per-KV-head key (head-major, so
// each head's keys are one contiguous [d_idx, kv_size] matrix the score matmul reads in place)
// (keyed by the K cache tensor), holding rms-normalized Wk^T k for every cell. Cells are written by the graph as
// K is stored. Anything that changes K outside the graph (state load = prompt-cache restore, K shift, stream
// copies) calls llama_lsa_idx_invalidate(); the next executed graph then rebuilds the whole layer from the K
// cache once. So prompt caching keeps working with no new state in the saved file. Validity is committed only
// when a graph that did the rebuild is about to execute (set_input), never at build time (reserve graphs).
struct llama_lsa_idx_slot {
    ggml_tensor * t     = nullptr;
    ggml_tensor * smax  = nullptr; // LLAMA_LSA_BLOCK_SUM: F16 [d_idx, kv_size/block] channel max / min of each block's
    ggml_tensor * smin  = nullptr; // index keys (same validity as t; a state restore recomputes them on the host)
    ggml_tensor * psum  = nullptr; // LLAMA_LSA_PAGE_SUM: I32 [words, kv_size/block] packed page summaries (instead of smax/smin)
    int           psum_bits = 0;
    int           psum_fmt  = 0;     // LLAMA_LSA_PAGE_SUM=256/272/528: sub-page format of psum (ggml_lsa_page_sum_fmt), 0 = centroids
    bool          psum_frag = false; // the stream is fragmented (llama_lsa_seal_state::fragmented): dense attention
    bool          valid = false; // false: this graph must rebuild [0, n_kv) from the K cache
    uint64_t      epoch = 0;     // epoch to commit with llama_lsa_idx_commit after the rebuild graph is set up
};
// kv_size = rows of the index cache (0: kcache->ne[1]; SJ-KVaRN passes the cell count, its K tensor holds only the ring)
bool llama_lsa_idx_get(const ggml_tensor * kcache, int64_t d_idx, ggml_backend_buffer_type_t buft, llama_lsa_idx_slot * out,
        int64_t kv_size = 0, int64_t n_head = 1);
void llama_lsa_idx_commit(const ggml_tensor * kcache, uint64_t epoch);
// kcaches = the K cache tensors whose cells changed outside the graph (each KV cache passes only its own layers, so the
// MTP drafter's restore or shift no longer marks the main model's layers stale); nullptr = every layer of every context
// strm >= 0 (LLAMA_LSA_MULTI=1 only): that stream's caches only (a restore of one sequence); -1: every stream
void llama_lsa_idx_invalidate(const ggml_tensor * const * kcaches, size_t n, const char * why = nullptr, int32_t strm = -1);
// An exact checkpoint of sequence seq was put back into these K caches. same: no cell below it was removed since it was made.
// The index has one row a cell, so then it stays right as it is; only the picks and the block means of INKLSA (stream strm) go.
// The compensation means of the blocks below the checkpoint, at cell n_cells, stay right, too. The block it cuts, from cell blk
// on, gets its mean from the carry ring when it is full; rows: the caller puts these cells back there (llama_lsa_mean_carry).
// 1: kept. 2: the index holds another sequence and is not touched. 0: not kept (not the same cells, nothing valid, block
// summaries, which count cells behind the checkpoint, or means without rows): the caller has to invalidate.
bool llama_lsa_idx_cut_keep(const ggml_tensor * const * kcaches, size_t n, int32_t seq, int32_t strm, int64_t c0); // cells of seq were cut from c0 on, inside a block. false, nothing done: its index has block summaries, or the carry ring of the means no longer holds that block
int llama_lsa_idx_restore_keep(const ggml_tensor * const * kcaches, size_t n, int32_t seq, int32_t strm, bool same,
        int64_t n_cells, int64_t blk, bool rows);
int64_t llama_lsa_block_cells(); // cells of a block of the means
bool llama_lsa_mean_carry(const ggml_tensor * kcache, ggml_tensor ** k, ggml_tensor ** v); // false: no valid means. Their carry rings (null: none)
bool llama_lsa_mean_carry_holds(const ggml_tensor * kcache, int32_t seq, int64_t blk, int64_t n_cells, int64_t * row); // cells [blk, n_cells) of seq stand there, from this row on
// LLAMA_LSA_PAGE_SUM publication state of the caches' streams (strm as above): cleared cache / emptied stream, and
// cells removed by seq_rm (cells = the cells that became empty, used_end = one past the last used cell left)
void llama_lsa_idx_reset(const ggml_tensor * const * kcaches, size_t n, int32_t strm = -1);
// keep = cells freed by seq_keep (llama_lsa_seal_state::on_remove)
void llama_lsa_idx_removed(const ggml_tensor * const * kcaches, size_t n, const uint32_t * cells, size_t n_cells,
        int64_t used_end, int32_t strm = -1, bool keep = false);
// cells restored by a state load: pos = the stream's cell positions [0, n_pos), -1 = empty cell
// (llama_lsa_seal_state::on_restore_cells)
void llama_lsa_idx_restored(const ggml_tensor * const * kcaches, size_t n, const int32_t * pos, int64_t n_pos, int32_t strm = -1);
// the K caches are being destroyed: drop their index/mean entries and free the buffers
void llama_lsa_idx_forget(const ggml_tensor * const * kcaches, size_t n);
bool llama_lsa_idx_trace(); // LLAMA_LSA_IDX_TRACE=1: invalidate/save/restore/stale events logged at WARN
// one WARN per process (no IDX_TRACE needed) when a prompt-cache restore leaves LSA layers dense: the saved state
// had no LSA index suffix (saved with LSA off or by an older build) or some of its layers did not match this context
void llama_lsa_warn_restore_dense(const char * why, uint32_t n_ok, uint32_t n);
// LLAMA_LSA_COMP=2: F16 block-mean cache of K [dk, n_blk] and V [dv, n_blk] for this K cache tensor (dk = head dim x KV
// heads), same epoch rule as the index cache (*valid false: rebuild every whole block this graph, then commit)
// n_ring > 0 (SJ-KVaRN): also an F16 [dk|dv, n_ring] staging ring of the newest K/V rows (row = position mod n_ring),
// because the sealed records cannot be read back as F16; the block means are taken from it (kr/vr)
// rot: the caller feeds rows in the rotated SJ-KVaRN basis (LLAMA_LSA_VK); a cache built in the other basis is refused
bool llama_lsa_mean_get(const ggml_tensor * kcache, int64_t dk, int64_t dv, int64_t n_blk, ggml_backend_buffer_type_t buft,
        ggml_tensor ** km, ggml_tensor ** vm, bool * valid, uint64_t * epoch,
        int64_t n_ring = 0, ggml_tensor ** kr = nullptr, ggml_tensor ** vr = nullptr, bool rot = false);
void llama_lsa_mean_commit(const ggml_tensor * kcache, uint64_t epoch);

// LLAMA_LSA_PICK_EVERY: per K cache tensor, an F32 [n_cap] 0/1 block selection that later graphs reuse. get() decides
// for this graph (pos0 = first row, edge = window-edge block of the last row, nbs = block count now): *reuse true =
// read *sel[0, nbs) instead of picking; false = pick and write all n_cap entries. The decision is committed in
// set_input (reserve graphs never run it), with the gen get() returned.
struct llama_lsa_pick_slot {
    ggml_tensor * sel   = nullptr;
    bool          reuse = false;
    uint64_t      gen   = 0;
    int64_t       age   = 0; // reuse: graphs since the pick graph (1 = the graph right after it)
};
// seq = the ubatch's only sequence id: a pick is reused only by the sequence that made it (callers skip the pick
// cache for ubatches with more than one sequence, whose rows must not share row 0's pick).
bool llama_lsa_pick_get(const ggml_tensor * kcache, int64_t n_cap, ggml_backend_buffer_type_t buft, int64_t pos0,
        int64_t edge, int64_t nbs, int32_t seq, llama_lsa_pick_slot * out);
// expire = true: drop the stored pick (any gen) so the next graph re-picks; the other fields are ignored
void llama_lsa_pick_commit(const ggml_tensor * kcache, uint64_t gen, bool reuse, int64_t pos0, int64_t edge, int64_t nbs,
        int32_t seq, bool expire = false);

// SJ-KVaRN + index cache: an invalid layer cannot be rebuilt from its rotated, sealed K, so it is only made valid
// again by a ubatch that starts the sequence (position 0); until then the layer stays dense. Fills the I64 query-row
// cell tensor (cell == position on SJ-KVaRN); no-op for nullptr or an unallocated tensor.
struct llama_ubatch;
void llama_lsa_set_q_cell(ggml_tensor * q_cell, const llama_ubatch * ubatch);
// LLAMA_LSA_BLOCK_SUM: I32 [n_tokens] block of each query row's index-cache row (cells / block, clamped to the last
// whole block), from the I64 row tensor the index store uses (q_cell on SJ-KVaRN, the K store rows otherwise)
void llama_lsa_set_q_blk(ggml_tensor * q_blk, const ggml_tensor * rows_i64, int64_t n_blocks);

// write-on-seal page ids (LLAMA_LSA_PAGE_SEAL): blk[i] (the page of rows[i]) stays when this batch writes the page's
// last row or the page was sealed before, else -1; the pages whose last row is written are marked in sealed
void llama_lsa_seal_ids(const int64_t * rows, int64_t n, int64_t B, int64_t n_blocks, uint8_t * sealed, int32_t * blk);

// LLAMA_LSA_PAGE_SUM publication state of one cache stream (all its layers share the cell layout and the writer ids)
//   sealed[p]: page p was summarized complete; any later write into it re-emits it (cell reuse, rollback refill)
//   holes:     page -> its cells removed below the used end (interior seq_rm), not written since: the summary still holds
//              their stale rows; a refill re-emits the page
//   rows_end:  one past the highest row written since the last reset (the complete pages of a full rebuild)
//   fragmented: sticky, set by an interior removal (a hole below the used end), a seq_keep removal or a restored layout
//              that is not one chronological run, and cleared only by reset(). A refilled hole can hold a newer position than the rest of its page, so a page's first cell no
//              longer bounds its live positions and the block eligibility could drop live keys: LSA stays dense
struct llama_lsa_seal_state {
    std::vector<uint8_t> sealed;
    std::map<int64_t, std::vector<uint8_t>> holes;
    int64_t rows_end = 0;
    bool fragmented = false;

    void reset();                                  // cache cleared or stream emptied
    void unseal();                                 // index invalidated: the rebuild re-marks its complete pages
    // cells removed from the cache; used_end = one past the last used cell left in the stream. Pages at or past the
    // used end are unsealed (partial or empty, inside the window or the future), removed cells below it become holes.
    // keep = removal by seq_keep: fragmented even when every removed cell lies at or past the used end
    void on_remove(const uint32_t * cells, size_t n, int64_t used_end, int64_t B, bool keep = false);
    void on_rebuild(int64_t B, int64_t n_pages);   // full rebuild: the whole pages below rows_end are published
    void on_restore(int64_t n_rows, int64_t B, int64_t n_pages); // restored rows [0, n_rows): whole pages published
    // the stream's cells after a state load (pos[i] = -1: empty): an empty cell below the last live one or a live position
    // below an earlier one fragments the stream. Returns true when fragmented changed
    bool on_restore_cells(const int32_t * pos, int64_t n);
    // writer ids of one ubatch (llama_lsa_seal_ids, a hole page always re-emitted); clears the refilled holes.
    // Returns true when the holes state changed between none and some
    bool ids(const int64_t * rows, int64_t n, int64_t B, int64_t n_blocks, int32_t * blk);
    bool has_holes() const { return !holes.empty(); }
};
// LLAMA_LSA_ELIG=1: the fused selects and the rerank read one any-row eligibility position per block, which equals the
// per-row eligibility only for one row or a shared pick (shmode 1/2). Unshared rows at T > 1 (SHARED=0, SHARED=3 before
// its union) need the per-row top-k chain
bool llama_lsa_elig_fused_ok(int shmode, int64_t T);
// LLAMA_LSA_COMP=2 block-mean refresh inputs: u_blk I32 [n_u] = the distinct blocks of rows_i64 (clamped to
// n_blocks - 1, padded with the last one), u_rblk I32 [n_u] = their staging-ring blocks (block mod n_ring/B; SJ-KVaRN),
// q_ring I64 [n_tokens] = each row's staging-ring row (row mod n_ring; SJ-KVaRN). Null tensors are skipped.
// ring_rows (carry ring, LLAMA_LSA_RING_ROWS): u_rblk I32 [n_u*B] = for each row of each block, its row in the graph's
// [carry ring ; this ubatch's rows] concat (n_ring + ubatch row, else row mod n_ring), q_ring I64 [m] = carry-ring rows
// of the ubatch's last m = min(n_tokens, n_ring) rows.
void llama_lsa_set_mean_inputs(ggml_tensor * u_blk, ggml_tensor * u_rblk, ggml_tensor * q_ring, const ggml_tensor * rows_i64,
        int64_t n_blocks, int64_t n_ring, bool ring_rows = false, int32_t seq = -1);
// the one sequence of a ubatch, -1 when it holds several (or none): the staging ring follows one sequence at a time
int32_t llama_lsa_ubatch_seq(const llama_ubatch * ubatch);

// SJ-KVaRN + index cache: the prompt cache carries the index cache, because an invalid layer cannot be rebuilt from
// the sealed K. Written by llama_memory_hybrid as an optional suffix behind the recurrent state, only when
// LLAMA_LSA_IDX_CACHE=1 and at least one layer is valid, so states saved with LSA off are unchanged. Rows [0, n_rows)
// (cells == positions). The read marks each restored layer valid for the current epoch (the K restore just bumped
// it); a layer that is unknown here (or LSA off) is skipped and stays dense as before. With LLAMA_LSA_COMP=2 on
// Version 4 checks the loaded projection-map SHA256 before restoring any index layer. Legacy unbound suffixes
// are rejected with LSA on; rebuild the prompt cache. A flag says whether block means and staging rings follow.
class llama_io_write_i;
class llama_io_read_i;
void llama_lsa_idx_state_write(llama_io_write_i & io, int64_t n_rows,
        const ggml_tensor * const * kcaches = nullptr, size_t n_kcaches = 0);
void llama_lsa_idx_state_read(llama_io_read_i & io,
        const ggml_tensor * const * kcaches = nullptr, size_t n_kcaches = 0);

// one-line summary for the log
std::string llama_lsa_describe();
// T20-FIXES: once per process, from a real context (the config is first built inside the memory-fit dry run, whose logger demotes WARN)
void llama_lsa_warn_missing_map_once();

// Startup check of the LSA config against the KV cache (llama_init_from_model refuses the context when it fails).
// LSA runs on SJ-KVaRN 3/2 and 3/3 trellis bodies, SJ-KVaRN 4/4 scalar bodies and plain f16 / q8_0 K and V; every
// other cache, and every sub-feature that would silently do nothing on the cache it was given, is refused here.
// bits_k == 0 means a plain cache (type_k / type_v); body = resolved SJ-KVaRN body codec (F32 scalar, I16 trellis).
// Returns an empty string when the combination is supported, else the reason.
std::string llama_lsa_check_cache(uint32_t bits_k, uint32_t bits_v, ggml_type body, ggml_type type_k, ggml_type type_v);
// Startup check for SJ-KVaRN 128-channel head-pair caches (SJKV128): only Muse Glimmer 1.5 is unlocked for LSA,
// restricted to shared masked KEY/POS mode (no per_head, no vk 256-pt WHT rotation, no blk_list direct GQA<=8 kernel).
std::string llama_lsa_check_pair128_cfg(const llama_lsa_config & cfg, bool is_muse_glimmer, bool is_mtp_ctx);
std::string llama_lsa_check_pair128(bool is_muse_glimmer, bool is_mtp_ctx);

// One-shot LSA log lines ("... active", "... stays off"): the first graphs are built inside the server's memory-fit
// dry run, whose logger drops WARN, so a plain static flag spent its line there and server.log never showed it (the
// e2e guards then read a working arm as off). llama_context bumps the epoch once per context; a line fires once per
// epoch (a few repeats at most: dry run, main, MTP draft context).
void llama_lsa_log_epoch_bump();
bool llama_lsa_log_once(uint32_t & seen);
// LLAMA_LSA_COMP=2 state line, printed when it changes for a sequence (WARN, so server.log keeps it):
// "lsa comp on mode=2 seq=N" / "lsa comp OFF mode=2 seq=N: why". A run that must keep compensation greps for these.
// OFF is kept until `fresh` (a ubatch at position 0), so layers or contexts that disagree cannot flip the line.
void llama_lsa_seq_guard(int32_t seq, bool fresh, bool mixed, bool is_reserve); // one-owner rule of the SJ-KVaRN LSA caches
void llama_lsa_comp_note(bool on, int32_t seq, int mode, const char * why, bool fresh);

// LLAMA_LSA_MULTI=1: the stream whose side caches the calls above act on (this thread). Always 0 unless multi is on,
// so a default build keeps one set. Graph build, set_input and the state suffix of a sequence scope it to the stream.
constexpr int32_t LLAMA_LSA_MAX_STREAMS = 64;
int32_t llama_lsa_stream();
void    llama_lsa_set_stream(int32_t strm); // no-op unless multi; strm outside [0, LLAMA_LSA_MAX_STREAMS) aborts
// the one rule "stream = sequence id" under LLAMA_LSA_MULTI=1: SJ-KVaRN runs non-unified (seq_to_stream[s] = s) when
// n_seq_max > 1 (llama-context forces kv_unified off). -1 when MULTI is off or seq is outside [0, MAX_STREAMS)
int32_t llama_lsa_stream_of(int32_t seq);
// startup check of the sequence count: empty when served (MULTI off, or n_seq_max <= LLAMA_LSA_MAX_STREAMS)
std::string llama_lsa_check_streams(uint32_t n_seq_max);
// what to say at start when several sequences share the one set of side caches of an SJ-KVaRN cache (llama_lsa_seq_guard);
// empty when LSA is off, with one sequence or under LLAMA_LSA_MULTI
std::string llama_lsa_shared_hint(uint32_t n_seq_max);
struct llama_lsa_stream_scope {
    int32_t prev;
    explicit llama_lsa_stream_scope(int32_t strm) : prev(llama_lsa_stream()) { llama_lsa_set_stream(strm); }
    ~llama_lsa_stream_scope() { llama_lsa_set_stream(prev); }
    llama_lsa_stream_scope(const llama_lsa_stream_scope &) = delete;
    llama_lsa_stream_scope & operator=(const llama_lsa_stream_scope &) = delete;
};

// Per-KV-cache scope isolating LSA side caches, owners, and ring tracking across concurrent contexts
const void * llama_lsa_ctx();
void         llama_lsa_set_ctx(const void * ctx_key);
void         llama_lsa_ctx_forget(const void * ctx_key);
std::map<ggml_backend_buffer_type_t, size_t> llama_lsa_held_bytes(const void * ctx_key); // index, block means and picks of every stream
struct llama_lsa_ctx_scope {
    const void * prev;
    explicit llama_lsa_ctx_scope(const void * ctx_key) : prev(llama_lsa_ctx()) { llama_lsa_set_ctx(ctx_key); }
    ~llama_lsa_ctx_scope() { llama_lsa_set_ctx(prev); }
    llama_lsa_ctx_scope(const llama_lsa_ctx_scope &) = delete;
    llama_lsa_ctx_scope & operator=(const llama_lsa_ctx_scope &) = delete;
};
