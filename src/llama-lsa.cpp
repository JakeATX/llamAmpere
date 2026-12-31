#include "llama-lsa.h"
#include "llama-lsa-fit.h"
#include "llama-inklsa.h"
#include "llama-kv-tier.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"

#include "../ggml/src/ggml-lsa-page.h"

#include "gguf.h"
#include "ggml-defaults.h"

#include <array>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <io.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
extern "C" {
#include "../vendor/hash/sha256/sha256.h"
}

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <mutex>
#include <iterator>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static std::string llama_lsa_describe_cfg(const llama_lsa_config & c);

// setenv(name, value, 0) on every platform: set only when not already set (MSVC/MinGW have no setenv)
static void llama_lsa_setenv(const char * name, const char * value, int overwrite) {
#ifdef _WIN32
    if (!overwrite && std::getenv(name) != nullptr) {
        return;
    }
    _putenv_s(name, value);
#else
    setenv(name, value, overwrite);
#endif
}

ggml_tensor * llama_lsa_build_recall_pick(ggml_context * ctx, ggml_tensor * scores, ggml_tensor * mask,
        ggml_tensor * cell_pos, ggml_tensor * q_pos, int block, int refine, float tau,
        int window, int sinks, int coarse_keep, int fine_keep, int budget_pct) {
    GGML_ASSERT(block == 128 && (refine == 16 || refine == 128));
    GGML_ASSERT((budget_pct == 100 || budget_pct == 110 || budget_pct == 125 || budget_pct == 150) && coarse_keep >= 1 && fine_keep >= 1);
    coarse_keep = (int) std::min<int64_t>(scores->ne[0]/block, ((int64_t) coarse_keep*budget_pct + 99)/100);
    fine_keep = (int) std::min<int64_t>(scores->ne[0]/refine, ((int64_t) fine_keep*budget_pct + 99)/100);
    ggml_tensor * gate = ggml_lsa_block_select_cells(ctx, scores, mask, cell_pos, q_pos,
            block, tau, window, sinks, coarse_keep, 0);
    return ggml_lsa_block_select_cells_gated_ext(ctx, scores, mask, cell_pos, q_pos,
            refine, tau, window, sinks, fine_keep, gate, block/refine, 0);
}

static int64_t lsa_env_i64(const char * name, int64_t def) {
    const char * v = getenv(name);
    return v && *v ? strtoll(v, nullptr, 10) : def;
}

static double lsa_env_f64(const char * name, double def) {
    const char * v = getenv(name);
    return v && *v ? strtod(v, nullptr) : def;
}

static std::string lsa_env_str(const char * name) {
    const char * v = getenv(name);
    return v ? std::string(v) : std::string();
}

// Opens the LSA map for reading, or returns nullptr when it is not a regular file. Used by the config probe AND the real load
// (lsa_load_host): a FIFO / device / named pipe with no writer blocks a plain open forever. POSIX: non-blocking open, then fstat on
// the opened descriptor (no replace-after-check race). Windows: UTF-8 aware ggml_fopen, then GetFileType must say FILE_TYPE_DISK.
static FILE * lsa_open_map_file(const char * path) {
#if !defined(_WIN32)
    const int fd = open(path, O_RDONLY | O_NONBLOCK);
    if (fd < 0) {
        return nullptr;
    }
    struct stat st;
    FILE * f = nullptr;
    if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode)) {
        f = fdopen(fd, "rb");
    }
    if (!f) {
        close(fd);
    }
    return f;
#else
    FILE * f = ggml_fopen(path, "rb");
    if (f) {
        // a named pipe whose server never writes would block the first fread: only disk files are maps (checked on the open handle)
        const HANDLE h = (HANDLE) _get_osfhandle(_fileno(f));
        if (h == INVALID_HANDLE_VALUE || GetFileType(h) != FILE_TYPE_DISK) {
            fclose(f);
            f = nullptr;
        }
    }
    return f;
#endif
}

llama_lsa_config llama_lsa_cfg_from_env() {
        llama_lsa_config c;
        const std::string mode = lsa_env_str("LLAMA_LSA_MODE");
        if (mode == "key" || mode == "lsa" || mode == "1") {
            c.mode = llama_lsa_config::KEY;
        } else if (mode == "pos" || mode == "lsa-pos") {
            c.mode = llama_lsa_config::POS;
        } else if (mode == "oracle" || mode == "lsa-oracle") {
            c.mode = llama_lsa_config::ORACLE;
        } else if (mode == "mass" || mode == "lsa-mass") {
            c.mode = llama_lsa_config::MASS; // diagnostic: rank cells by summed attention probability
        } else if (mode == "quest" || mode == "lsa-quest") {
            c.mode = llama_lsa_config::QUEST; // real-K block bound, no learned map
        } else if (!mode.empty() && mode != "0" && mode != "off" && mode != "none") {
            LLAMA_LOG_WARN("%s: unknown LLAMA_LSA_MODE=%s, LSA stays off\n", __func__, mode.c_str());
        }
        c.map_path  = lsa_env_str("LLAMA_LSA_MAP");
        c.keep      = lsa_env_i64("LLAMA_LSA_KEEP",      c.keep);
        {
            const char * ks = getenv("LLAMA_LSA_KEEP");
            c.keep_set = ks != nullptr && ks[0] != '\0';
        }
        c.keep_frac = lsa_env_f64("LLAMA_LSA_KEEP_FRAC", c.keep_frac);
        c.sinks     = lsa_env_i64("LLAMA_LSA_SINKS",     c.sinks);
        c.window    = lsa_env_i64("LLAMA_LSA_WINDOW",    c.window);
        c.bucket    = lsa_env_i64("LLAMA_LSA_BUCKET",    c.bucket);
        c.max_rows  = lsa_env_i64("LLAMA_LSA_MAX_ROWS",  c.max_rows);
        c.min_pos   = lsa_env_i64("LLAMA_LSA_MIN_POS",   c.min_pos);
        c.fa_sparse = lsa_env_i64("LLAMA_LSA_FA_SPARSE", 0) != 0;
        c.gather    = lsa_env_i64("LLAMA_LSA_GATHER",    0) != 0;
        c.shared    = lsa_env_i64("LLAMA_LSA_SHARED",    0) != 0;
        c.shared_max = lsa_env_i64("LLAMA_LSA_SHARED",   0) == 2;
        c.shared_union = lsa_env_i64("LLAMA_LSA_SHARED", 0) == 3;
        c.shared    = c.shared && !c.shared_union; // SHARED=3 picks per row (then OR), not the summed shared pick
        c.smax_chain = lsa_env_i64("LLAMA_LSA_SMAX_CHAIN", 0) != 0;
        c.elig_drop = lsa_env_i64("LLAMA_LSA_ELIG",      0) != 0;
        c.pick_every = std::max<int64_t>(1, lsa_env_i64("LLAMA_LSA_PICK_EVERY", 1));
        c.pick_check = lsa_env_i64("LLAMA_LSA_PICK_CHECK", 0) != 0;
        c.blist_lean = lsa_env_i64("LLAMA_LSA_BLIST_LEAN", 0) != 0;
        c.packed    = lsa_env_i64("LLAMA_LSA_PACKED",    0) != 0;
        c.blk_list  = lsa_env_i64("LLAMA_LSA_BLKLIST",   0) != 0;
        c.vk        = lsa_env_i64("LLAMA_LSA_VK",        0) != 0;
        c.packed    = c.packed || c.blk_list; // the block list keeps the packed I32 KQ mask for the rest of the context
        c.fast      = lsa_env_i64("LLAMA_LSA_FAST",      0) != 0;
        c.idx_cache = lsa_env_i64("LLAMA_LSA_IDX_CACHE", 0) != 0;
        c.idx_q8    = lsa_env_i64("LLAMA_LSA_IDX_Q8",    0) != 0 && c.idx_cache;
        c.idx_q4    = lsa_env_i64("LLAMA_LSA_IDX_Q4",    0) != 0 && c.idx_cache;
        c.idx_skip_dense = lsa_env_i64("LLAMA_LSA_IDX_SKIP_DENSE", 0) != 0;
        c.mean_chunks = lsa_env_i64("LLAMA_LSA_MEAN_CHUNKS", 0) != 0;
        c.mean_q8   = lsa_env_i64("LLAMA_LSA_MEAN_Q8",   0) != 0;
        c.sj_compact = lsa_env_i64("LLAMA_LSA_SJ_COMPACT", 0) != 0;
        if (c.sj_compact) {
            llama_lsa_setenv("GGML_SJKVARN_COMPACT_MAX_BOUND", "262144", 0); // the kept set is 10-20K cells; ggml's default cap is 4096
            llama_lsa_setenv("GGML_SJKVARN_COMPACT_HEADS4", "1", 0); // ggml takes 4 KV heads only when asked
        }
        c.per_head  = lsa_env_i64("LLAMA_LSA_PER_HEAD",  0) != 0;
        c.topp      = lsa_env_f64("LLAMA_LSA_TOPP",      c.topp);
        c.topp_tau  = lsa_env_f64("LLAMA_LSA_TOPP_TAU",  c.topp_tau);
        c.topp_min  = lsa_env_f64("LLAMA_LSA_TOPP_MIN",  c.topp_min);
        c.stats     = lsa_env_i64("LLAMA_LSA_STATS",     0) != 0;
        c.spec_recall = lsa_env_i64("LLAMA_LSA_SPEC_RECALL", 0) != 0;
        c.j3        = lsa_env_i64("LLAMA_LSA_J3",       0) != 0;
        c.j3_a3     = (int) lsa_env_i64("LLAMA_LSA_J3_A3",    150);
        c.j3_a1     = (int) lsa_env_i64("LLAMA_LSA_J3_A1",    150);
        c.j3_prev   = lsa_env_i64("LLAMA_LSA_J3_PREV",  1) != 0;
        c.j3_first  = (int) std::max<int64_t>(0, lsa_env_i64("LLAMA_LSA_J3_FIRST", 3));
        c.j3_lead   = lsa_env_i64("LLAMA_LSA_J3_LEAD",  0) != 0;
        // Look-ahead predictive KV fetch-ahead for Dynamic Tiered KV Stage 3 (keeps graph_reuse ON).
        // Default OFF: compact-stage cutover (4096 -> 256) cuts on-demand 250K PCIe transfers by -63%,
        // leaving on-demand Stage 3 fastest out of the box; set LLAMA_LSA_J3_AUTO=1 to opt in.
        c.j3_auto   = lsa_env_i64("LLAMA_LSA_J3_AUTO", 0) != 0 && !c.j3;
        c.j3_xlayer        = lsa_env_i64("LLAMA_LSA_J3_XLAYER", 0) != 0;
        c.j3_xlayer_k      = (int) std::min<int64_t>(256, std::max<int64_t>(0, lsa_env_i64("LLAMA_LSA_J3_XLAYER_K", c.j3_xlayer_k)));
        c.j3_xlayer_safety = (int) std::min<int64_t>(4096, std::max<int64_t>(0, lsa_env_i64("LLAMA_LSA_J3_XLAYER_SAFETY", c.j3_xlayer_safety)));
        c.j3_xlayer_margin = std::min(1.0, std::max(0.0, lsa_env_f64("LLAMA_LSA_J3_XLAYER_MARGIN", c.j3_xlayer_margin)));
        c.multi     = lsa_env_i64("LLAMA_LSA_MULTI",    0) != 0;
        c.multi_batch = c.multi && lsa_env_i64("LLAMA_LSA_MULTI_BATCH", 0) != 0;
        c.multi_reuse = c.multi ? (int) std::min<int64_t>(2, std::max<int64_t>(0, lsa_env_i64("LLAMA_LSA_MULTI_REUSE", 0))) : 0;
        c.resident_first = (int) std::max<int64_t>(0, lsa_env_i64("LLAMA_LSA_RESIDENT_FIRST", 0));
        c.recall    = lsa_env_i64("LLAMA_LSA_RECALL",    0) != 0;
        c.block     = lsa_env_i64("LLAMA_LSA_BLOCK",     0);
        // GLIMLSA-RES: explicit residency (LLAMA_LSA_RESIDENT=<pct> or LLAMA_LSA_RESIDENT_MIB) with no LLAMA_LSA_BLOCK picks
        // whole 128-cell blocks (= one SJ-KVaRN record each), ranked by the block logsumexp (LLAMA_LSA_BLK_LSE, below). A
        // per-cell pick of 20% touches 95-99% of the records (Muse Glimmer 1.5 at 95K), so the slots could never hold one
        // step's read set. Every shipped resident preset already sets LLAMA_LSA_BLOCK=128 (with REFINE=128).
        // LLAMA_LSA_RESIDENT_BLOCK=0 (or any explicit LLAMA_LSA_BLOCK) keeps the old pick.
        if (getenv("LLAMA_LSA_BLOCK") == nullptr && lsa_env_i64("LLAMA_LSA_RESIDENT_BLOCK", 1) != 0 &&
                (lsa_env_f64("LLAMA_LSA_RESIDENT", 0.0) > 0.0 || lsa_env_f64("LLAMA_LSA_RESIDENT_MIB", 0.0) > 0.0)) {
            c.block = 128;
            c.resident_block_auto = true;
        }
        c.block_tau = lsa_env_f64("LLAMA_LSA_BLOCK_TAU", c.block_tau);
        c.block_sum = lsa_env_i64("LLAMA_LSA_BLOCK_SUM", 0) != 0 && c.block > 1 && c.idx_cache && c.mode == llama_lsa_config::KEY;
        c.block_sum_mode = lsa_env_i64("LLAMA_LSA_BLOCK_SUM", 0) == 2 ? 2 : 1;
        c.sum_op    = c.block_sum && lsa_env_i64("LLAMA_LSA_SUM_OP", 0) != 0;
        if (const int64_t ps = lsa_env_i64("LLAMA_LSA_PAGE_SUM", 0); ps != 0) {
            if (ps != 1 && ps != 16 && ps != 32 && ps != 64 && ps != 256 && ps != 272 && ps != 528) {
                LLAMA_LOG_WARN("%s: LLAMA_LSA_PAGE_SUM=%lld is not 1, 16, 32, 64, 256, 272 or 528, page summaries off\n", __func__,
                        (long long) ps);
            } else if (c.block <= 1 || !c.idx_cache || c.mode != llama_lsa_config::KEY || c.per_head) {
                LLAMA_LOG_WARN("%s: LLAMA_LSA_PAGE_SUM needs LLAMA_LSA_BLOCK > 1, the index cache, key mode and no PER_HEAD, off\n", __func__);
            } else if (ps >= 256 && c.block != GGML_LSA_SUB8_N*GGML_LSA_SUB8_ROWS) {
                LLAMA_LOG_WARN("%s: LLAMA_LSA_PAGE_SUM=%lld (sub-page summaries) needs LLAMA_LSA_BLOCK=128, off\n", __func__,
                        (long long) ps);
            } else if (c.window < c.block) {
                // a rollback plus one append could make a partly rewritten page eligible while its summary still covers
                // the discarded rows: the always-kept window must hold at least one whole page
                LLAMA_LOG_WARN("%s: LLAMA_LSA_PAGE_SUM=%lld needs LLAMA_LSA_WINDOW >= LLAMA_LSA_BLOCK (%lld < %lld), off\n",
                        __func__, (long long) ps, (long long) c.window, (long long) c.block);
            } else {
                c.page_sum  = ps == 1 ? 32 : (int) ps;
                c.block_sum = true;
                c.block_sum_mode = 1;
                c.sum_op    = false;
            }
        }
        if (c.block_sum && !c.page_sum && (c.idx_q8 || c.idx_q4)) {
            LLAMA_LOG_WARN("%s: LLAMA_LSA_IDX_Q8/Q4 is not supported with LLAMA_LSA_BLOCK_SUM, index cache stays f16\n", __func__);
            c.idx_q8 = false;
            c.idx_q4 = false;
        }
        const int64_t comp_lvl = lsa_env_i64("LLAMA_LSA_COMP", 0);
        c.comp       = comp_lvl != 0;
        c.comp_fast  = comp_lvl == 2 && c.idx_cache;
        if (comp_lvl == 2 && !c.idx_cache) {
            LLAMA_LOG_WARN("%s: LLAMA_LSA_COMP=2 needs LLAMA_LSA_IDX_CACHE=1, using the dense-score compensation probe\n", __func__);
        }
        c.comp_bias  = lsa_env_f64("LLAMA_LSA_COMP_BIAS", c.comp_bias);
        c.comp_drop  = lsa_env_i64("LLAMA_LSA_COMP_DROP", 0) != 0;
        c.comp_var   = lsa_env_i64("LLAMA_LSA_COMP_VAR", 0) != 0;
        if ((c.comp_drop || c.comp_var) && (comp_lvl != 1 || c.comp_fast)) {
            LLAMA_LOG_WARN("%s: LLAMA_LSA_COMP_DROP/COMP_VAR are probes of the dense compensation: they need LLAMA_LSA_COMP=1, "
                    "LSA refused them (off)\n", __func__);
            c.comp_drop = c.comp_var = false;
        }
        c.comp_max_t = lsa_env_i64("LLAMA_LSA_COMP_MAX_T", c.comp_max_t);
        c.comp_lb    = lsa_env_i64("LLAMA_LSA_COMP_LB", 0) != 0;
        c.blk_mask_legacy = lsa_env_i64("LLAMA_LSA_BLK_MASK_LEGACY", 0) != 0;
        c.comp_cnt_legacy = lsa_env_i64("LLAMA_LSA_COMP_CNT_LEGACY", 0) != 0;
        c.comp_cnt_exp    = lsa_env_i64("LLAMA_LSA_COMP_CNT_EXP", 0) != 0;
        c.rec_blk         = lsa_env_i64("LLAMA_LSA_REC_BLK", 0) != 0;
        c.blk_lse         = lsa_env_i64("LLAMA_LSA_BLK_LSE", 0) != 0;
        if (c.resident_block_auto && getenv("LLAMA_LSA_BLK_LSE") == nullptr && !c.rec_blk) {
            // GLIMLSA-RES: rank the auto blocks by the floor-free block logsumexp. The default share score floors most
            // blocks at log(1e-30) (softmax(tau*S) is near one-hot), the 1e-4 cell tie-break then spreads the pick over
            // ~90% of the records (Glimmer 29K smoke: 1,405 strips per resolve vs 628 with the logsumexp score)
            c.blk_lse = true;
        }
        c.fused_sel       = lsa_env_i64("LLAMA_LSA_FUSED_SEL", 0) != 0;
        c.headsplit       = lsa_env_i64("LLAMA_LSA_HEADSPLIT", 1) != 0;
        c.graph_reuse     = lsa_env_i64("LLAMA_LSA_GRAPH_REUSE", 1) != 0;
        c.unit_op         = lsa_env_i64("LLAMA_LSA_UNIT_OP", 0) != 0;
        c.slice           = std::max<int64_t>(0, lsa_env_i64("LLAMA_LSA_SLICE", 0));
        c.fused_comp      = lsa_env_i64("LLAMA_LSA_FUSED_COMP", 0) != 0;
        c.ring_legacy     = lsa_env_i64("LLAMA_LSA_RING_LEGACY", 0) != 0;
        {
            const int64_t Bc = c.block > 1 ? c.block : 128;
            const int64_t rr = std::max<int64_t>(lsa_env_i64("LLAMA_LSA_RING_ROWS", 4*Bc), 2*Bc);
            c.ring_rows = (rr + Bc - 1)/Bc*Bc;
        }
        const int64_t sj_skip_lvl = lsa_env_i64("LLAMA_LSA_SJ_SKIP", 0);
        c.sj_skip   = sj_skip_lvl != 0;
        if (sj_skip_lvl >= 2 && c.mode != llama_lsa_config::OFF) {
            llama_lsa_setenv("GGML_SJKVARN_LIVE_STRIPS", "1", 0); // 2 = also skip the dead 16-cell strips of a live record
        }
        if (c.sj_skip && c.mode != llama_lsa_config::OFF) {
            llama_lsa_setenv("GGML_SJKVARN_LIVE_RECORDS", "1", 0);
        }
        c.refine      = lsa_env_i64("LLAMA_LSA_REFINE", 0);
        c.refine_mult = std::max(1.0, lsa_env_f64("LLAMA_LSA_REFINE_MULT", c.refine_mult));
        c.refine_sh   = lsa_env_i64("LLAMA_LSA_REFINE_SH", 0) != 0;
        c.refine_collapse = lsa_env_i64("LLAMA_LSA_REFINE_COLLAPSE", 0) != 0;
        c.compact_cpos    = lsa_env_i64("LLAMA_LSA_COMPACT_CPOS", 0) != 0;
        c.q8_lse      = lsa_env_i64("LLAMA_LSA_Q8_LSE", 0) != 0;
        c.page_rerank = c.page_sum >= 256 ? std::max<int64_t>(0, lsa_env_i64("LLAMA_LSA_PAGE_RERANK", 2)) : 0;
        c.r2_mult     = lsa_env_f64("LLAMA_LSA_R2_MULT", 0.0);
        c.r2_fused    = lsa_env_i64("LLAMA_LSA_R2_FUSED", 0) != 0;
        c.r2_sj       = lsa_env_i64("LLAMA_LSA_R2_SJ", 0) != 0;
        c.blist_min_unit = lsa_env_i64("LLAMA_LSA_BLKLIST_FINE", 0) != 0 ? 1 : 16;
        if (c.refine > 0 && (c.block <= 1 || c.block % c.refine != 0)) {
            LLAMA_LOG_WARN("%s: LLAMA_LSA_REFINE=%lld needs LLAMA_LSA_BLOCK > 1 and a divisor of it, refine stays off\n",
                    __func__, (long long) c.refine);
            c.refine = 0;
        }
        c.dump        = lsa_env_str("LLAMA_LSA_DUMP");
        c.dump_min_kv = lsa_env_i64("LLAMA_LSA_DUMP_MIN_KV", c.dump_min_kv);
        c.score_log        = lsa_env_str("LLAMA_LSA_SCORE_LOG");
        c.score_log_min_kv = lsa_env_i64("LLAMA_LSA_SCORE_LOG_MIN_KV", c.score_log_min_kv);
        c.resident         = std::min(100.0, std::max(0.0, lsa_env_f64("LLAMA_LSA_RESIDENT", 0.0)));
        c.layers    = lsa_env_str("LLAMA_LSA_LAYERS");
        c.keep_frac_layers = lsa_env_str("LLAMA_LSA_KEEP_FRAC_LAYERS");
        c.keep_sched       = lsa_env_str("LLAMA_LSA_KEEP_SCHED");
        c.resident_mib     = std::max(0.0, lsa_env_f64("LLAMA_LSA_RESIDENT_MIB", 0.0));
        c.resident_sticky  = lsa_env_f64("LLAMA_LSA_RESIDENT_STICKY", 0.0);
        c.resident_auto        = lsa_env_str("LLAMA_LSA_RESIDENT") == "auto" && c.resident_mib <= 0.0;
        c.resident_reserve_mib = std::max(0.0, lsa_env_f64("LLAMA_LSA_RESIDENT_RESERVE_MIB", c.resident_reserve_mib));
        c.resident_compute_mib = std::max(0.0, lsa_env_f64("LLAMA_LSA_RESIDENT_COMPUTE_MIB", c.resident_compute_mib));
        c.resident_reserve_set = getenv("LLAMA_LSA_RESIDENT_RESERVE_MIB") != nullptr;
        c.resident_compute_set = getenv("LLAMA_LSA_RESIDENT_COMPUTE_MIB") != nullptr;
        c.resident_margin_mib  = getenv("LLAMA_LSA_RESIDENT_MARGIN_MIB") ? std::max(0.0, lsa_env_f64("LLAMA_LSA_RESIDENT_MARGIN_MIB", 0.0)) : -1.0;
        c.resident_margin_from = c.resident_margin_mib >= 0.0 ? lsa_env_str("LLAMA_LSA_RESIDENT_MARGIN_FROM") : std::string();
        c.resident_target      = std::min(100.0, std::max(1.0, lsa_env_f64("LLAMA_LSA_RESIDENT_TARGET", c.resident_target)));
        c.resident_keep_fit    = lsa_env_i64("LLAMA_LSA_RESIDENT_LOWER_KEEP", lsa_env_i64("LLAMA_LSA_RESIDENT_KEEP_FIT", 0)) != 0;
        c.resident_keep_min    = std::min(1.0, std::max(0.0, lsa_env_f64("LLAMA_LSA_RESIDENT_KEEP_MIN", c.resident_keep_min)));
        c.resident_stage_auto  = lsa_env_i64("LLAMA_LSA_RESIDENT_AUTO_STAGE", 1) != 0 && getenv("GGML_CUDA_LSA_RESIDENT_STAGE") == nullptr;
        if (c.resident_auto) {
            c.resident = 100.0; // marks residency on; the slot count comes from llama_lsa_resident_fit at cache build
        }
        if (c.resident_mib > 0.0 && c.resident <= 0.0) {
            c.resident = 100.0; // marks residency on; the slot count comes from resident_mib
        }
        if (c.bucket < 1) {
            c.bucket = 1;
        }
        if (c.j3 && c.mode != llama_lsa_config::OFF) {
            auto pct_ok = [](int p) { return p == 0 || p == 100 || p == 110 || p == 125 || p == 150; };
            const char * pf = getenv("GGML_CUDA_LSA_PREFETCH");
            if (!pct_ok(c.j3_a3) || !pct_ok(c.j3_a1)) {
                LLAMA_LOG_WARN("%s: LLAMA_LSA_J3_A3/_A1 must be 0, 100, 110, 125 or 150 (got %d/%d): J3 off\n", __func__,
                        c.j3_a3, c.j3_a1);
                c.j3 = false;
            } else if (c.spec_recall || (pf && atoi(pf) > 0)) {
                LLAMA_LOG_WARN("%s: LLAMA_LSA_J3 does not combine with LLAMA_LSA_SPEC_RECALL or GGML_CUDA_LSA_PREFETCH: J3 off\n", __func__);
                c.j3 = false;
            } else if (c.resident <= 0.0 && !llama_kv_tier_cfg().enabled) {
                LLAMA_LOG_WARN("%s: LLAMA_LSA_J3 needs LLAMA_LSA_RESIDENT or Dynamic Tiered KV (--kv-tier auto|on): J3 off\n", __func__);
                c.j3 = false;
            }
            if (c.j3 && c.j3_lead) {
                if (c.resident_first < 1) {
                    LLAMA_LOG_WARN("%s: LLAMA_LSA_J3_LEAD needs LLAMA_LSA_RESIDENT_FIRST=N >= 1: J3_LEAD off\n", __func__);
                    c.j3_lead = false;
                } else {
                    c.j3_first = c.resident_first; // the leading N layers have no source N ahead of them
                    c.j3_ahead = c.resident_first;
                    // the side stream is one FIFO: an ahead-1 top-up queues behind the far passes and its join stalls
                    // the target, so under LEAD it is off unless LLAMA_LSA_J3_A1 is set (review B-S3)
                    if (getenv("LLAMA_LSA_J3_A1") == nullptr) {
                        c.j3_a1 = 0;
                    }
                }
            }
        }
        if (c.j3_xlayer && c.mode != llama_lsa_config::OFF) {
            const char * why = !llama_kv_tier_cfg().enabled ? "needs Dynamic Tiered KV (--kv-tier auto|on)" :
                               c.multi                      ? "does not combine with LLAMA_LSA_MULTI=1" :
                               c.pick_every > 1             ? "does not combine with LLAMA_LSA_PICK_EVERY" :
                               c.j3_xlayer_k == 0           ? "has nothing to do with LLAMA_LSA_J3_XLAYER_K=0" : nullptr;
            if (why) {
                LLAMA_LOG_WARN("%s: LLAMA_LSA_J3_XLAYER %s: off\n", __func__, why);
                c.j3_xlayer = false;
            }
        }
        if (c.mode == llama_lsa_config::OFF) {
            c.j3_xlayer = false;
            c.j3 = false;
            c.j3_auto = false;
            c.j3_lead = false;
            c.multi = false;
            c.multi_batch = false;
            c.multi_reuse = 0;
        }
        if (c.mode != llama_lsa_config::OFF && c.map_path.empty() && !c.mapless_probe()) {
            LLAMA_LOG_WARN("%s: LLAMA_LSA_MODE set but LLAMA_LSA_MAP is empty, LSA stays off\n", __func__);
            c.mode = llama_lsa_config::OFF;
        }
        // T20-FIXES: a map file that is not there. Before, LSA stayed "on" here, the map loader logged one ERROR on first
        // use and the prompt-cache state code threw "cannot identify the LSA map" mid-request. Now it is one clear
        // warning at start and LSA is off for the whole process. LLAMA_LSA_MISSING_MAP_OFF=0 restores the old path.
        if (c.mode != llama_lsa_config::OFF && !c.map_path.empty() && !c.mapless_probe() &&
                lsa_env_i64("LLAMA_LSA_MISSING_MAP_OFF", 1) != 0) {
            // open for reading with the loader's own UTF-8 aware call, read one byte: covers a missing file, a directory
            // and a file the server account cannot read (a malformed but readable file still goes to the loader)
            bool readable = false;
            FILE * f = lsa_open_map_file(c.map_path.c_str());
            if (f) {
                char b1;
                const size_t n = fread(&b1, 1, 1, f);
                readable = n == 1 || (feof(f) && !ferror(f));
                fclose(f);
            }
            if (!readable) {
                c.missing_map = c.map_path;
                c.mode = llama_lsa_config::OFF;
                c.j3_xlayer = false;
                c.j3 = false;
                c.j3_auto = false;
                c.j3_lead = false;
                c.multi = false;
                c.multi_batch = false;
                c.multi_reuse = 0;
            }
        }
        // Adaptive 51K-floor controller: default ON whenever LSA is enabled (LLAMA_LSA_ADAPT=0 restores flat-keep mode).
        const bool lsa_on = c.mode != llama_lsa_config::OFF;
        c.adapt           = lsa_on && lsa_env_i64("LLAMA_LSA_ADAPT", 1) != 0;
        c.keep_min_cells  = std::max<int64_t>(0, lsa_env_i64("LLAMA_LSA_KEEP_MIN_CELLS", c.adapt ? 51072 : 0));
        c.keep_max_cells  = std::max<int64_t>(0, lsa_env_i64("LLAMA_LSA_KEEP_MAX_CELLS", 0));
        if (lsa_on) {
            // exact radix select for the wide index-score rows (k = thousands of cells); without it ggml-cuda sorts
            // whole 100K-200K rows. Same kept set as the sort (ggml-cuda top-k.cu), rows it does not take are unchanged.
            // An explicit GGML_CUDA_TOPK_SELECT (0 = off) wins.
            llama_lsa_setenv("GGML_CUDA_TOPK_SELECT", "1", 0);
            // the "LSA probe ON" WARN line is logged per context (llama_context ctor), not here: this static is first
            // built inside the server's memory-fit dry run, whose logger drops WARN
        }
        return c;
}

void llama_lsa_warn_missing_map_once() {
    const auto & cfg = llama_lsa_cfg();
    static std::atomic<bool> done{false};
    if (cfg.missing_map.empty() || done.exchange(true)) {
        return;
    }
    LLAMA_LOG_WARN("%s: [LSA-MAP] ENGAGED: LSA map file \"%s\" (from LLAMA_LSA_MAP / --attn-sparse-map) cannot be opened for reading "
                   "(missing, a directory or no permission), so LSA is OFF for this run and attention uses the full KV cache. Put the map "
                   "beside the model, or fix --attn-sparse-map / LLAMA_LSA_MAP, or set LLAMA_LSA_MODE=off to silence this.\n",
                   __func__, cfg.missing_map.c_str());
}

static llama_lsa_config & llama_lsa_cfg_mutable() {
    static llama_lsa_config cfg = llama_lsa_cfg_from_env();
    return cfg;
}

const llama_lsa_config & llama_lsa_cfg() {
    return llama_lsa_cfg_mutable();
}

void llama_lsa_drop_map() {
    llama_lsa_config & c = llama_lsa_cfg_mutable();
    c.dropped_map = c.map_path;
    c.mode = llama_lsa_config::OFF;
    c.adapt = false;
    c.j3 = c.j3_auto = c.j3_lead = c.j3_xlayer = false;
    c.multi = c.multi_batch = false;
    c.multi_reuse = 0;
}

const char * llama_lsa_dropped_map() {
    const llama_lsa_config & c = llama_lsa_cfg();
    return c.dropped_map.empty() ? nullptr : c.dropped_map.c_str();
}

static std::string llama_lsa_describe_cfg(const llama_lsa_config & c) {
    static const char * names[] = { "off", "key", "pos", "oracle", "mass", "quest" };
    std::ostringstream os;
    os << "mode=" << names[c.mode] << " keep=" << c.keep << " keep_frac=" << c.keep_frac << " sinks=" << c.sinks
       << " window=" << c.window << " bucket=" << c.bucket << " max_rows=" << c.max_rows << " min_pos=" << c.min_pos
       << " graph_reuse=" << (c.graph_reuse ? 1 : 0) << " fa_sparse=" << (c.fa_sparse ? 1 : 0) << " shared=" << (c.shared_union ? 3 : c.shared ? (c.shared_max ? 2 : 1) : 0) << " smax_chain=" << (c.smax_chain ? 1 : 0) << " elig=" << (c.elig_drop ? 1 : 0) << " pick_every=" << c.pick_every << " pick_check=" << (c.pick_check ? 1 : 0) << " blist_lean=" << (c.blist_lean ? 1 : 0) << " packed=" << (c.packed ? 1 : 0) << " blk_list=" << (c.blk_list ? 1 : 0) << " vk=" << (c.vk ? 1 : 0) << " fast=" << (c.fast ? 1 : 0) << " idx_cache=" << (c.idx_cache ? 1 : 0) << " idx_q8=" << (c.idx_q8 ? 1 : 0) << " idx_q4=" << (c.idx_q4 ? 1 : 0) << " idx_skip_dense=" << (c.idx_skip_dense ? 1 : 0) << " mean_chunks=" << (c.mean_chunks ? 1 : 0) << " mean_q8=" << (c.mean_q8 ? 1 : 0) << " sj_compact=" << (c.sj_compact ? 1 : 0) << " block=" << c.block << (c.resident_block_auto ? " (resident auto)" : "") << " block_tau=" << c.block_tau << " block_sum=" << (c.block_sum ? c.block_sum_mode : 0) << " page_sum=" << c.page_sum << " comp=" << (c.comp ? (c.comp_fast ? 2 : 1) : 0) << " comp_bias=" << c.comp_bias << (c.comp_drop ? " comp_drop=1" : "") << (c.comp_var ? " comp_var=1" : "") << " comp_max_t=" << c.comp_max_t << " comp_lb=" << (c.comp_lb ? 1 : 0) << " blk_mask_legacy=" << (c.blk_mask_legacy ? 1 : 0) << " comp_cnt_legacy=" << (c.comp_cnt_legacy ? 1 : 0) << " comp_cnt_exp=" << (c.comp_cnt_exp ? 1 : 0) << " rec_blk=" << (c.rec_blk ? 1 : 0) << " fused_sel=" << (c.fused_sel ? 1 : 0) << " unit_op=" << (c.unit_op ? 1 : 0) << " fused_comp=" << (c.fused_comp ? 1 : 0) << " ring=" << (c.ring_legacy ? std::string("legacy") : std::to_string(c.ring_rows)) << " blk_lse=" << (c.blk_lse ? 1 : 0) << " refine=" << c.refine << " refine_mult=" << c.refine_mult << " refine_sh=" << (c.refine_sh ? 1 : 0) << " refine_collapse=" << (c.refine_collapse ? 1 : 0) << " compact_cpos=" << (c.compact_cpos ? 1 : 0) << " q8_lse=" << (c.q8_lse ? 1 : 0) << " page_rerank=" << c.page_rerank << " blist_fine=" << (c.blist_min_unit < 16 ? 1 : 0) << " dump=" << (c.dump.empty() ? 0 : 1) << " sj_skip=" << (c.sj_skip ? 1 : 0) << " per_head=" << (c.per_head ? 1 : 0) << " headsplit=" << (c.headsplit ? 1 : 0) << " resident=" << c.resident << " res_auto=" << (c.resident_auto ? 1 : 0) << " layers=" << (c.layers.empty() ? "all" : c.layers)
       << " keep_frac_layers=" << (c.keep_frac_layers.empty() ? "none" : c.keep_frac_layers)
       << " keep_sched=" << (c.keep_sched.empty() ? "none" : c.keep_sched)
       << " adapt=" << (c.adapt ? 1 : 0) << " keep_min_cells=" << c.keep_min_cells
       << (c.keep_max_cells > 0 ? " keep_max_cells=" + std::to_string(c.keep_max_cells) : std::string())
       << " resident_mib=" << c.resident_mib << " sticky=" << c.resident_sticky
       << " topp=" << c.topp << " topp_tau=" << c.topp_tau << " topp_min=" << c.topp_min << " stats=" << (c.stats ? 1 : 0) << " recall=" << (c.recall ? 1 : 0)
       << " spec_recall=" << (c.spec_recall ? 1 : 0)
       << " j3=" << (c.j3 ? 1 : 0) << " j3_a3=" << c.j3_a3 << " j3_a1=" << c.j3_a1 << " j3_prev=" << (c.j3_prev ? 1 : 0)
       << " j3_first=" << c.j3_first << (c.j3 && c.j3_lead ? " j3_lead=1 j3_ahead=" + std::to_string(c.j3_ahead) : std::string()) << (c.j3_xlayer ? " j3_xlayer=1 xl_k=" + std::to_string(c.j3_xlayer_k) + " xl_safety=" + std::to_string(c.j3_xlayer_safety) + " xl_margin=" + std::to_string(c.j3_xlayer_margin) : std::string()) << (c.gather ? " gather=1" : "") << (c.multi ? " multi=1" : "") << (c.multi_batch ? " multi_batch=1" : "") << (c.multi_reuse ? " multi_reuse=" + std::to_string(c.multi_reuse) : std::string()) << (c.resident_first > 0 ? " resident_first=" + std::to_string(c.resident_first) : std::string()) << (c.r2_fused ? " r2_fused=1" : "") << (c.r2_sj ? " r2_sj=1" : "") << (c.r2_mult > 0.0 ? " r2_mult=" + std::to_string(c.r2_mult) : std::string()) << " map=" << c.map_path;
    return os.str();
}

const char * llama_lsa_r2_inactive_reason(const llama_lsa_config & c, int n_seq_max, bool one_seq) {
    if (!c.r2_fused) { return "LLAMA_LSA_R2_FUSED unset"; }
    if (c.r2_mult < 1.0) { return "LLAMA_LSA_R2_MULT < 1"; }
    if (n_seq_max > 1) { return "n_seq_max > 1"; }
    if (!one_seq) { return "ubatch has >1 sequence"; }
    if (c.mode != llama_lsa_config::KEY) { return "not key mode"; }
    if (c.refine > 0) { return "REFINE set"; }
    if (c.fused_sel) { return "FUSED_SEL set"; }
    if (c.shared || c.shared_max || c.shared_union) { return "SHARED set"; }
    if (c.per_head) { return "PER_HEAD set"; }
    if (c.fast) { return "FAST set"; }
    if (c.topp > 0.0) { return "TOPP set"; }
    if (c.rec_blk) { return "REC_BLK set"; }
    if (c.block_sum) { return "BLOCK_SUM set"; }
    if (c.blk_list) { return "BLKLIST set"; }
    if (c.resident > 0.0 || c.resident_auto || c.resident_mib > 0.0) { return "RESIDENT set"; }
    if (c.block > 1) { return "BLOCK set"; }
    if (c.multi) { return "MULTI set"; }
    return nullptr;
}

static std::atomic<uint32_t> g_lsa_log_epoch{1};
static std::atomic<uint64_t> g_lsa_graph_gen{1};

static std::atomic<double>  g_lsa_keep_cap_frac{0.0};
static std::atomic<int64_t> g_lsa_keep_cap_cells{0};

void llama_lsa_set_keep_cap(double frac, int64_t cells) {
    const double  prev_frac  = g_lsa_keep_cap_frac.exchange(frac, std::memory_order_relaxed);
    const int64_t prev_cells = g_lsa_keep_cap_cells.exchange(cells, std::memory_order_relaxed);
    if (prev_frac != frac || prev_cells != cells) {
        g_lsa_graph_gen.fetch_add(1, std::memory_order_relaxed);
    }
}

double llama_lsa_keep_cap_frac() {
    return g_lsa_keep_cap_frac.load(std::memory_order_relaxed);
}

int64_t llama_lsa_keep_cap_cells() {
    return g_lsa_keep_cap_cells.load(std::memory_order_relaxed);
}

struct lsa_adapt_stream_state {
    bool    has_eval   = false;
    bool    last_dense = true;
    int64_t last_keep  = 0;
};

struct lsa_adapt_state {
    int64_t kv_size         = 0;
    int64_t resident_tokens = 0;
    int64_t reserve_bytes   = 0;
    int64_t span_bytes      = 0;
    std::vector<ggml_backend_dev_t> devs;

    // Runtime tracking (updated only when !is_reserve)
    std::array<lsa_adapt_stream_state, LLAMA_LSA_MAX_STREAMS> streams = {};
    int64_t cached_free      = -1;
    int64_t baseline_free    = -1; // free VRAM sampled on first non-reserve graph (before first-prefill pool growth)
    std::chrono::steady_clock::time_point last_vram_poll = {};
    bool    has_vram_poll    = false;
    bool    has_baseline     = false;
};

static std::mutex g_lsa_adapt_mtx;
static std::unordered_map<const void *, lsa_adapt_state> g_lsa_adapt_st;

static int64_t lsa_adapt_query_free_bytes(const std::vector<ggml_backend_dev_t> & devs) {
    if (const char * fm = getenv("LLAMA_LSA_ADAPT_FREE_MIB")) {
        if (*fm) {
            return std::max<int64_t>(0, (int64_t) (strtod(fm, nullptr) * 1024.0 * 1024.0));
        }
    }
    if (devs.empty()) {
        return -1;
    }
    int64_t min_free = -1;
    for (ggml_backend_dev_t dev : devs) {
        if (!dev) {
            continue;
        }
        size_t dfree = 0, dtotal = 0;
        ggml_backend_dev_memory(dev, &dfree, &dtotal);
        if (dtotal > 0) {
            const int64_t f = (int64_t) dfree;
            min_free = (min_free < 0) ? f : std::min(min_free, f);
        }
    }
    return min_free;
}

static int64_t lsa_adapt_step_cells(const llama_lsa_config & cfg) {
    const int64_t block = cfg.block > 1 ? cfg.block : 128;
    return ((4096 + block - 1) / block) * block;
}

void llama_lsa_adapt_init(const void * ctx_key, int64_t kv_size, int64_t resident_tokens,
        int64_t reserve_bytes, int64_t span_bytes, const ggml_backend_dev_t * devs, size_t n_devs) {
    const auto & cfg = llama_lsa_cfg();
    lsa_adapt_state st;
    st.kv_size         = std::max<int64_t>(0, kv_size);
    st.resident_tokens = (resident_tokens > 0 && st.kv_size > 0)
                             ? std::min(resident_tokens, st.kv_size)
                             : st.kv_size;
    st.reserve_bytes   = std::max<int64_t>(0, reserve_bytes);
    st.span_bytes      = std::max<int64_t>(0, span_bytes);
    if (devs && n_devs > 0) {
        st.devs.assign(devs, devs + n_devs);
    }

    const int64_t free_bytes = lsa_adapt_query_free_bytes(st.devs);
    st.cached_free    = free_bytes;
    st.last_vram_poll = std::chrono::steady_clock::now();
    st.has_vram_poll  = true;

    llama_lsa_adapt_in in;
    in.kv_size             = st.kv_size;
    in.n_kv                = 0;
    in.resident_tokens     = st.resident_tokens;
    in.sinks               = cfg.sinks;
    in.window              = cfg.window;
    in.keep_floor          = cfg.keep_min_cells;
    in.keep_ceil           = cfg.keep_max_cells;
    in.step_cells          = lsa_adapt_step_cells(cfg);
    in.free_bytes          = free_bytes;
    in.reserve_bytes       = st.reserve_bytes;
    in.pressure_span_bytes = st.span_bytes;
    const auto out = llama_lsa_adapt_keep(in);
    for (auto & s : st.streams) {
        s.last_keep  = out.keep_lr;
        s.last_dense = true;
    }

    {
        std::lock_guard<std::mutex> lk(g_lsa_adapt_mtx);
        g_lsa_adapt_st[ctx_key] = st;
    }

    constexpr double MiB = 1024.0 * 1024.0;
    LLAMA_LOG_WARN("%s: LSA adaptive keep ON: on-card resident tokens=%lld/%lld, initial attended keep=%lld cells "
            "(floor=%lld, start_max=%lld, sinks+window=%lld, free=%.0f MiB, reserve=%.0f MiB, span=%.0f MiB)\n",
            __func__, (long long) st.resident_tokens, (long long) st.kv_size, (long long) out.keep_lr,
            (long long) cfg.keep_min_cells, (long long) out.keep_start, (long long) (cfg.sinks + cfg.window),
            free_bytes >= 0 ? free_bytes / MiB : -1.0, st.reserve_bytes / MiB, st.span_bytes / MiB);
    if (!cfg.keep_sched.empty() || cfg.keep_frac > 0.0 || getenv("LLAMA_LSA_KEEP") != nullptr) {
        LLAMA_LOG_WARN("%s: LLAMA_LSA_ADAPT=1 overrides LLAMA_LSA_KEEP_SCHED / LLAMA_LSA_KEEP_FRAC / LLAMA_LSA_KEEP "
                "(per-layer dense overrides in LLAMA_LSA_KEEP_FRAC_LAYERS still apply; set LLAMA_LSA_ADAPT=0 for flat-keep mode)\n", __func__);
    }
}

void llama_lsa_adapt_set_resident_tokens(const void * ctx_key, int64_t resident_tokens) {
    if (!ctx_key || !llama_lsa_cfg().adapt) {
        return;
    }
    int64_t prev_res = -1;
    int64_t next_res = 0;
    int64_t kv_sz    = 0;
    {
        std::lock_guard<std::mutex> lk(g_lsa_adapt_mtx);
        auto it = g_lsa_adapt_st.find(ctx_key);
        if (it == g_lsa_adapt_st.end()) {
            return;
        }
        kv_sz    = it->second.kv_size;
        next_res = (resident_tokens > 0 && kv_sz > 0)
                ? std::min(resident_tokens, kv_sz)
                : kv_sz;
        if (it->second.resident_tokens == next_res) {
            return;
        }
        prev_res = it->second.resident_tokens;
        it->second.resident_tokens = next_res;
    }
    g_lsa_graph_gen.fetch_add(1, std::memory_order_relaxed);
    LLAMA_LOG_INFO("%s: [KV-TIER] LSA adaptive resident pool updated: %lld -> %lld / %lld tokens\n",
            __func__, (long long) prev_res, (long long) next_res, (long long) kv_sz);
}

void llama_lsa_adapt_begin_graph(bool is_reserve) {
    if (is_reserve || !llama_lsa_cfg().adapt) {
        return;
    }
    const void * ctx_key = llama_lsa_ctx();
    std::vector<ggml_backend_dev_t> devs;
    const auto now = std::chrono::steady_clock::now();
    bool need_poll = false;
    const bool env_override = getenv("LLAMA_LSA_ADAPT_FREE_MIB") != nullptr;
    {
        std::lock_guard<std::mutex> lk(g_lsa_adapt_mtx);
        auto it = g_lsa_adapt_st.find(ctx_key);
        if (it == g_lsa_adapt_st.end()) {
            return;
        }
        if (!it->second.has_baseline || env_override || !it->second.has_vram_poll ||
                std::chrono::duration_cast<std::chrono::milliseconds>(now - it->second.last_vram_poll).count() >= 250) {
            need_poll = true;
            devs = it->second.devs;
        }
    }
    if (!need_poll) {
        return;
    }
    const int64_t free_bytes = lsa_adapt_query_free_bytes(devs);
    std::lock_guard<std::mutex> lk(g_lsa_adapt_mtx);
    auto it = g_lsa_adapt_st.find(ctx_key);
    if (it != g_lsa_adapt_st.end()) {
        it->second.cached_free    = free_bytes;
        it->second.last_vram_poll = now;
        it->second.has_vram_poll  = true;
        if (!it->second.has_baseline && !env_override) {
            if (free_bytes > 0) {
                it->second.baseline_free = free_bytes;
            }
            it->second.has_baseline = true;
        }
    }
}

int64_t llama_lsa_adapt_eval(const llama_lsa_config & cfg, int64_t n_kv, bool is_reserve) {
    const void * ctx_key = llama_lsa_ctx();
    const int32_t strm = std::max<int32_t>(0, std::min<int32_t>(LLAMA_LSA_MAX_STREAMS - 1, llama_lsa_stream()));

    int64_t kv_size         = std::max<int64_t>(0, n_kv);
    int64_t resident_tokens = kv_size;
    int64_t reserve_bytes   = 0;
    int64_t span_bytes      = 0;
    int64_t free_bytes      = -1;
    int64_t baseline_free   = -1;
    bool    found           = false;
    {
        std::lock_guard<std::mutex> lk(g_lsa_adapt_mtx);
        auto it = g_lsa_adapt_st.find(ctx_key);
        if (it != g_lsa_adapt_st.end()) {
            found           = true;
            kv_size         = it->second.kv_size;
            resident_tokens = it->second.resident_tokens;
            reserve_bytes   = it->second.reserve_bytes;
            span_bytes      = it->second.span_bytes;
            free_bytes      = is_reserve ? -1 : it->second.cached_free;
            baseline_free   = it->second.baseline_free;
        }
    }

    if (!found && !is_reserve) {
        static uint32_t warned_uninit_ep = 0;
        if (llama_lsa_log_once(warned_uninit_ep)) {
            LLAMA_LOG_WARN("%s: LSA adaptive keep running on an uninitialized cache (using floor=%lld)\n",
                    __func__, (long long) cfg.keep_min_cells);
        }
    }

    // Calibrate the live VRAM pressure band against the initial non-reserve baseline minus expected CUDA
    // temp-pool / workspace growth so normal prefill pool growth stays at p_vram == 0.0.
    int64_t eff_reserve = reserve_bytes;
    int64_t eff_span    = span_bytes;
    llama_lsa_adapt_vram_band(reserve_bytes, span_bytes, baseline_free, &eff_reserve, &eff_span);

    llama_lsa_adapt_in in;
    in.kv_size             = kv_size;
    in.n_kv                = std::max<int64_t>(0, n_kv);
    in.resident_tokens     = resident_tokens;
    in.sinks               = cfg.sinks;
    in.window              = cfg.window;
    in.keep_floor          = cfg.keep_min_cells;
    in.keep_ceil           = cfg.keep_max_cells;
    in.step_cells          = lsa_adapt_step_cells(cfg);
    in.free_bytes          = free_bytes;
    in.reserve_bytes       = eff_reserve;
    in.pressure_span_bytes = eff_span;
    in.is_reserve          = is_reserve;
    const auto out = llama_lsa_adapt_keep(in);

    if (found && !is_reserve) {
        bool    do_log    = false;
        bool    is_shrink = false;
        int64_t prev_keep = 0;
        bool    had_eval  = false;
        {
            std::lock_guard<std::mutex> lk(g_lsa_adapt_mtx);
            auto it = g_lsa_adapt_st.find(ctx_key);
            if (it != g_lsa_adapt_st.end()) {
                auto & ss = it->second.streams[(size_t) strm];
                const bool changed = !ss.has_eval ||
                                     out.keep_lr != ss.last_keep ||
                                     out.dense != ss.last_dense;
                if (changed) {
                    had_eval  = ss.has_eval;
                    prev_keep = ss.last_keep;
                    is_shrink = had_eval && !out.dense && (ss.last_dense || out.keep_lr < ss.last_keep);
                    ss.has_eval   = true;
                    ss.last_keep  = out.keep_lr;
                    ss.last_dense = out.dense;
                    do_log = true;
                }
            }
        }
        if (do_log) {
            constexpr double MiB = 1024.0 * 1024.0;
            const char * kind = is_shrink ? "shrink" : (had_eval ? "update" : "state");
            LLAMA_LOG_WARN("%s: LSA adaptive keep %s (stream=%d): n_kv=%lld, on-card resident tokens=%lld/%lld, "
                    "attended keep=%lld -> %lld cells (total attended=%lld, mode=%s, floor=%lld, reason=%s, free=%.0f MiB)\n",
                    __func__, kind, (int) strm, (long long) n_kv, (long long) resident_tokens, (long long) kv_size,
                    (long long) prev_keep, (long long) out.keep_lr, (long long) out.attended_cells,
                    out.dense ? "dense" : "sparse", (long long) cfg.keep_min_cells, out.reason,
                    free_bytes >= 0 ? free_bytes / MiB : -1.0);
        }
    }

    return out.keep_lr;
}

bool llama_lsa_adapt_peek(const llama_lsa_config & cfg, int64_t n_kv, int64_t * keep_lr_out, bool * dense_out) {
    if (!cfg.adapt) {
        return false;
    }
    const void * ctx_key = llama_lsa_ctx();
    int64_t kv_size         = 0;
    int64_t resident_tokens = 0;
    int64_t reserve_bytes   = 0;
    int64_t span_bytes      = 0;
    int64_t free_bytes      = -1;
    int64_t baseline_free   = -1;
    bool    found           = false;
    {
        std::lock_guard<std::mutex> lk(g_lsa_adapt_mtx);
        auto it = g_lsa_adapt_st.find(ctx_key);
        if (it != g_lsa_adapt_st.end()) {
            found           = true;
            kv_size         = it->second.kv_size;
            resident_tokens = it->second.resident_tokens;
            reserve_bytes   = it->second.reserve_bytes;
            span_bytes      = it->second.span_bytes;
            free_bytes      = it->second.cached_free;
            baseline_free   = it->second.baseline_free;
        }
    }
    if (!found) {
        return false;
    }
    int64_t eff_reserve = reserve_bytes;
    int64_t eff_span    = span_bytes;
    llama_lsa_adapt_vram_band(reserve_bytes, span_bytes, baseline_free, &eff_reserve, &eff_span);

    llama_lsa_adapt_in in;
    in.kv_size             = kv_size;
    in.n_kv                = std::max<int64_t>(0, n_kv);
    in.resident_tokens     = resident_tokens;
    in.sinks               = cfg.sinks;
    in.window              = cfg.window;
    in.keep_floor          = cfg.keep_min_cells;
    in.keep_ceil           = cfg.keep_max_cells;
    in.step_cells          = lsa_adapt_step_cells(cfg);
    in.free_bytes          = free_bytes;
    in.reserve_bytes       = eff_reserve;
    in.pressure_span_bytes = eff_span;
    in.is_reserve          = false;
    const auto out = llama_lsa_adapt_keep(in);
    if (keep_lr_out) {
        *keep_lr_out = out.keep_lr;
    }
    if (dense_out) {
        *dense_out = out.dense;
    }
    return true;
}

bool llama_lsa_resolve_keep_lr(const llama_lsa_config & cfg, int il, int64_t n_kv, bool is_reserve, int64_t * keep_lr_out) {
    int64_t keep_lr = 0;
    if (cfg.adapt) {
        if (cfg.keep_frac_for(il, -1.0) >= 1.0) {
            return false; // per-layer dense override still wins
        }
        keep_lr = llama_lsa_adapt_eval(cfg, n_kv, is_reserve);
    } else {
        // LLAMA_LSA_KEEP_SCHED (opt-in): the fraction follows the context length; below the first point the layer stays dense
        const double sched = cfg.keep_frac_sched(n_kv);
        if (sched == 0.0) {
            return false;
        }
        const double frac = sched > 0.0 ? cfg.keep_frac_for(il, sched) : cfg.keep_frac_for(il);
        if (frac >= 1.0) {
            return false; // per-layer override: this layer stays dense
        }
        keep_lr = frac > 0.0 ? (int64_t) (frac * (double) n_kv) : cfg.keep;
        // LLAMA_LSA_RESIDENT_LOWER_KEEP (opt-in): the resident sizing capped keep so one row's reads fit the card slots
        if (const double cf = llama_lsa_keep_cap_frac(); cf > 0.0 && frac > 0.0 && frac > cf) {
            const int64_t orig   = keep_lr;
            const int64_t capped = (int64_t) (cf * (double) n_kv);
            keep_lr = cfg.keep_min_cells > 0 ? std::min(orig, std::max(capped, cfg.keep_min_cells)) : capped;
        } else if (const int64_t cc = llama_lsa_keep_cap_cells(); cc > 0 && frac <= 0.0) {
            const int64_t orig   = keep_lr;
            const int64_t capped = std::min(orig, cc);
            keep_lr = cfg.keep_min_cells > 0 ? std::min(orig, std::max(capped, cfg.keep_min_cells)) : capped;
        }
    }
    const int64_t sinks  = std::max<int64_t>(0, cfg.sinks);
    const int64_t window = std::max<int64_t>(0, cfg.window);
    const int64_t klr    = std::max<int64_t>(0, keep_lr);
    const int64_t fixed  = sinks <= INT64_MAX - window ? sinks + window : INT64_MAX;
    if (klr >= n_kv || fixed >= n_kv - klr) {
        return false;
    }
    if (keep_lr_out) {
        *keep_lr_out = keep_lr;
    }
    return true;
}

static std::mutex g_lsa_compute_mtx;
static std::vector<std::pair<const void *, int64_t>> g_lsa_compute;

void llama_lsa_note_compute(const void * dev, int64_t bytes) {
    if (!dev || bytes <= 0) {
        return;
    }
    std::lock_guard<std::mutex> lk(g_lsa_compute_mtx);
    for (auto & [d, b] : g_lsa_compute) {
        if (d == dev) {
            b = std::max(b, bytes);
            return;
        }
    }
    g_lsa_compute.emplace_back(dev, bytes);
}

int64_t llama_lsa_measured_compute(const void * dev) {
    std::lock_guard<std::mutex> lk(g_lsa_compute_mtx);
    for (const auto & [d, b] : g_lsa_compute) {
        if (d == dev) {
            return b;
        }
    }
    return 0;
}

void llama_lsa_log_epoch_bump() {
    g_lsa_log_epoch.fetch_add(1, std::memory_order_relaxed);
}

// Per-KV-cache isolation key (default nullptr for callers outside a scoped KV cache)
thread_local const void * g_lsa_ctx = nullptr;

// state of the "lsa comp on/OFF" line per (context, sequence) (llama_lsa_comp_note)
static std::mutex g_lsa_comp_mtx;
static std::map<std::pair<const void *, int32_t>, bool> g_lsa_comp_st;
static uint32_t g_lsa_comp_ep = 0;

// the one-owner guard fired: every sequence that printed "lsa comp on" gets its OFF line (same format), so a restart at
// position 0 prints "lsa comp on" again. No sequence is on (compensation not in use, or one slot): prints nothing.
// only >= 0 (LLAMA_LSA_MULTI=1): just that sequence, the owner of the stream whose guard fired; the others keep theirs
static void lsa_comp_note_all_off(const char * why, int32_t only = -1) {
    std::lock_guard<std::mutex> lock(g_lsa_comp_mtx);
    if (g_lsa_log_epoch.load(std::memory_order_relaxed) != g_lsa_comp_ep) {
        return; // a new context: llama_lsa_comp_note starts again
    }
    const void * ctx_key = g_lsa_ctx;
    for (auto & it : g_lsa_comp_st) {
        if (it.first.first == ctx_key && it.second && (only < 0 || it.first.second == only)) {
            it.second = false;
            LLAMA_LOG_WARN("llama_lsa_comp_note: lsa comp OFF mode=%d seq=%d: %s; compensation off until this sequence "
                    "restarts at position 0\n", 2, (int) it.first.second, why);
        }
    }
}

void llama_lsa_comp_note(bool on, int32_t seq, int mode, const char * why, bool fresh) {
    if (seq < 0) {
        return; // graph reserve / mixed ubatch
    }
    auto & st = g_lsa_comp_st;
    auto & ep = g_lsa_comp_ep;
    std::lock_guard<std::mutex> lock(g_lsa_comp_mtx);
    const uint32_t e = g_lsa_log_epoch.load(std::memory_order_relaxed);
    if (e != ep) { // a new context: say it again (the fit dry run drops WARN, see llama_lsa_log_once)
        ep = e;
        st.clear();
    }
    const std::pair<const void *, int32_t> key(g_lsa_ctx, seq);
    auto it = st.find(key);
    if (it != st.end() && (it->second == on || (on && !fresh))) {
        return;
    }
    st[key] = on;
    if (on) {
        LLAMA_LOG_WARN("%s: lsa comp on mode=%d seq=%d\n", __func__, mode, (int) seq);
    } else {
        LLAMA_LOG_WARN("%s: lsa comp OFF mode=%d seq=%d: %s; compensation off until this sequence restarts at "
                "position 0\n", __func__, mode, (int) seq, why ? why : "?");
    }
}

bool llama_lsa_log_once(uint32_t & seen) {
    const uint32_t e = g_lsa_log_epoch.load(std::memory_order_relaxed);
    if (seen == e) {
        return false;
    }
    seen = e;
    return true;
}

uint64_t llama_lsa_graph_gen() {
    return g_lsa_graph_gen.load(std::memory_order_relaxed);
}

bool llama_lsa_graph_reuse_eligible(const llama_lsa_config & c, bool has_resident) {
    (void) has_resident;
    return c.graph_reuse && c.idx_cache && c.pick_every <= 1 && !c.pick_check && c.min_pos <= 0 &&
            c.dump.empty() && c.score_log.empty() && !c.spec_recall && (!c.j3 || c.j3_xlayer) && !c.mapless_probe();
}

bool llama_lsa_graph_reuse_on(bool has_resident) {
    return llama_lsa_graph_reuse_eligible(llama_lsa_cfg(), has_resident);
}

bool llama_lsa_reuse_step_ok(const llama_lsa_config & c, const llama_lsa_reuse_state & s) {
    if (!s.has_cell_pos) {
        const bool lsa_sj_ok = c.idx_cache && !c.fast &&
                (c.mode == llama_lsa_config::KEY || c.mode == llama_lsa_config::POS);
        if (c.mode != llama_lsa_config::OFF && !s.training && !s.tree1seq_live &&
                s.is_sj_kvarn && lsa_sj_ok) {
            return false;
        }
        return true;
    }
    return llama_lsa_graph_reuse_eligible(c, s.cur_resident) &&
            s.built_resident == s.cur_resident &&
            s.built_seq >= 0 && s.cur_seq == s.built_seq &&
            s.cur_pos0_nz && s.built_pos0 != 0 &&
            s.built_n_kv == s.cur_n_kv &&
            s.built_graph_gen == s.cur_graph_gen &&
            s.commits_empty &&
            (!c.adapt || (s.built_adapt_valid && s.cur_adapt_valid &&
                          s.built_adapt_keep_lr == s.cur_adapt_keep_lr &&
                          s.built_adapt_dense == s.cur_adapt_dense));
}

bool llama_lsa_multi_reuse_eligible(const llama_lsa_config & c, bool has_resident) {
    return c.multi && c.multi_reuse > 0 && c.idx_cache && c.pick_every <= 1 && !c.pick_check && c.min_pos <= 0 &&
            c.dump.empty() && c.score_log.empty() && !c.spec_recall && !c.j3 && !c.adapt && !c.mapless_probe() &&
            (c.multi_reuse >= 2 || !has_resident);
}

bool llama_lsa_multi_reuse_on(bool has_resident) {
    return llama_lsa_multi_reuse_eligible(llama_lsa_cfg(), has_resident);
}

bool llama_lsa_multi_reuse_on() {
    const auto & c = llama_lsa_cfg();
    const bool cfg_resident = c.resident > 0.0 || c.resident_auto || c.resident_mib > 0.0;
    return llama_lsa_multi_reuse_eligible(c, cfg_resident);
}

void llama_lsa_multi_reuse_note(int what) {
    static thread_local bool accepted = false;
    if (what == 1) {
        accepted = true;
        return;
    }
    if (!accepted) {
        return;
    }
    accepted = false;
    if (what == 2) {
        static std::atomic<uint64_t> n_kept{0};
        const uint64_t n = n_kept.fetch_add(1, std::memory_order_relaxed) + 1;
        if ((n & (n - 1)) == 0) {
            LLAMA_LOG_WARN("%s: LSA multi-stream graph reuse: %llu graphs reused (LLAMA_LSA_MULTI_REUSE=%d)\n", __func__,
                    (unsigned long long) n, llama_lsa_cfg().multi_reuse);
        }
    }
}

bool llama_lsa_chunk_is_stream(const int32_t * pos, const int32_t * n_seq_id, int32_t * const * seq_id, uint32_t o, uint32_t n,
        int32_t strm) {
    if (pos == nullptr || n_seq_id == nullptr || seq_id == nullptr || n == 0 || strm < 0 || pos[o] == 0) {
        return false;
    }
    for (uint32_t i = o; i < o + n; ++i) {
        if (n_seq_id[i] != 1 || seq_id[i] == nullptr || llama_lsa_stream_of(seq_id[i][0]) != strm) {
            return false;
        }
    }
    return true;
}

std::string llama_lsa_check_cache(uint32_t bits_k, uint32_t bits_v, ggml_type body, ggml_type type_k, ggml_type type_v) {
    const auto & c = llama_lsa_cfg();
    if (c.mode == llama_lsa_config::OFF) {
        return {};
    }
    const bool sj = bits_k > 0 || bits_v > 0;
    const bool resident = c.resident > 0.0 || c.resident_auto || c.resident_mib > 0.0;
    // plain K types the LSA probe scores (llama-graph.cpp lsa_k_plain); V any plain type the FA node takes
    const auto k_plain = [](ggml_type t) {
        return t == GGML_TYPE_F16 || t == GGML_TYPE_BF16 || t == GGML_TYPE_F32 || t == GGML_TYPE_Q8_0 ||
               t == GGML_TYPE_Q5_0 || t == GGML_TYPE_Q5_1 || t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q4_1 ||
               t == GGML_TYPE_IQ4_NL;
    };
    if (c.gather) {
        // the gather path is not part of this build: plain f16 / q8_0 run the masked LSA node
        return "LLAMA_LSA_GATHER=1 is not available in this build (plain f16/q8_0 LSA runs the masked path; unset it)";
    }
    if (c.multi && (!sj || c.packed || (c.j3 && !c.j3_lead) || c.spec_recall)) {
        // per-stream side caches are wired for the SJ-KVaRN masked path only; the packed mask (LLAMA_LSA_PACKED,
        // LLAMA_LSA_BLKLIST) and the plain J3 prefetch still assume one stream (LLAMA_LSA_J3_LEAD runs per stream)
        return !sj ? "LLAMA_LSA_MULTI=1 needs an SJ-KVaRN cache (plain caches keep one stream of LSA caches)" :
                     "LLAMA_LSA_MULTI=1 does not combine with LLAMA_LSA_PACKED / LLAMA_LSA_BLKLIST, LLAMA_LSA_SPEC_RECALL, or LLAMA_LSA_J3 without LLAMA_LSA_J3_LEAD";
    }
    if (sj && c.fa_sparse) {
        return "LLAMA_LSA_FA_SPARSE is for plain K/V (an SJ-KVaRN node ignores the sparse bound)";
    }
    if (!sj) {
        if (!k_plain(type_k) || !k_plain(type_v)) {
            return std::string("plain K/V cache ") + ggml_type_name(type_k) + "/" + ggml_type_name(type_v) +
                   " (LSA scores plain f16/bf16/f32/q8_0/q5/q4/iq4_nl caches, SJ-KVaRN 3/2t, 3/3t and 4/4 scalar)";
        }
        if (resident || c.j3) {
            return "LLAMA_LSA_RESIDENT / LLAMA_LSA_J3 need an SJ-KVaRN body (a plain cache has no record pages)";
        }
        if (c.sj_compact) {
            return "LLAMA_LSA_SJ_COMPACT needs an SJ-KVaRN body";
        }
        if (c.sj_skip) {
            LLAMA_LOG_WARN("%s: LLAMA_LSA_SJ_SKIP has no effect on a plain cache (the pick still applies)\n", __func__);
        }
        return {};
    }
    const bool trellis = body == GGML_TYPE_I16;
    const bool lb  = trellis && bits_k == 3 && (bits_v == 2 || bits_v == 3);
    const bool s44 = body == GGML_TYPE_F32 && bits_k == 4 && bits_v == 4;
    if (!lb && !s44) {
        return "SJ-KVaRN " + std::to_string(bits_k) + "/" + std::to_string(bits_v) + (trellis ? " trellis" :
               body == GGML_TYPE_F32 ? " scalar" : " turbo4") +
               " body (LSA runs on SJ-KVaRN 3/2t, 3/3t and 4/4 scalar, plain f16 and q8_0)";
    }
    if (!c.idx_cache || c.fast || (c.mode != llama_lsa_config::KEY && c.mode != llama_lsa_config::POS)) {
        return "SJ-KVaRN needs LLAMA_LSA_IDX_CACHE=1, mode key or pos, and no LLAMA_LSA_FAST (else every layer would "
               "stay dense)";
    }
    if (lb && (c.per_head || c.sj_compact)) {
        return "LLAMA_LSA_PER_HEAD / LLAMA_LSA_SJ_COMPACT are 4/4 scalar only (on 3/2t and 3/3t use "
               "GGML_SJKVARN_TILE_SKIP=1)";
    }
    if (lb && c.sj_skip) {
        // the 8 GB presets set it; on the low-bit tile kernel it skips nothing, the pick still applies
        LLAMA_LOG_WARN("%s: LLAMA_LSA_SJ_SKIP has no effect on SJ-KVaRN %u/%u trellis (GGML_SJKVARN_TILE_SKIP=1 skips "
                       "dead tiles there)\n", __func__, bits_k, bits_v);
    }
    if (s44 && c.j3 && !c.j3_lead && !llama_kv_tier_cfg().enabled) {
        return "LLAMA_LSA_J3 needs record pages (SJ-KVaRN 3/2t or 3/3t); the 4/4 scalar 16-cell strips need LLAMA_LSA_J3_LEAD=1 or Dynamic Tiered KV";
    }
    return {};
}

std::string llama_lsa_check_pair128_cfg(const llama_lsa_config & cfg, bool is_muse_glimmer, bool is_mtp_ctx) {
    if (cfg.mode == llama_lsa_config::OFF || is_mtp_ctx) {
        return {};
    }
    if (!is_muse_glimmer) {
        return "LSA";
    }
    if (cfg.per_head) {
        return "LLAMA_LSA_PER_HEAD=1 on SJKV128 head pairs (uses packed pair width instead of per-head slices)";
    }
    if (cfg.vk) {
        return "LLAMA_LSA_VK=1 on SJKV128 head pairs (256-pt WHT basis mismatch with per-half 128-pt rotation)";
    }
    if (cfg.blk_list) {
        return "LLAMA_LSA_BLKLIST=1 on SJKV128 head pairs (direct stream kernel requires GQA <= 8; packed GQA is 32)";
    }
    return {};
}

std::string llama_lsa_check_pair128(bool is_muse_glimmer, bool is_mtp_ctx) {
    return llama_lsa_check_pair128_cfg(llama_lsa_cfg(), is_muse_glimmer, is_mtp_ctx);
}

std::string llama_lsa_describe() {
    return llama_lsa_describe_cfg(llama_lsa_cfg());
}

// fork (LOOPSC): looped-core pass slots read the map of the physical core layer they repeat (llama_lsa_set_layer_alias)
static std::mutex         g_lsa_alias_mtx;
static std::map<int, int> g_lsa_alias;

void llama_lsa_clear_layer_alias() {
    std::lock_guard<std::mutex> lk(g_lsa_alias_mtx);
    g_lsa_alias.clear();
}

void llama_lsa_set_layer_alias(int slot, int phys) {
    std::lock_guard<std::mutex> lk(g_lsa_alias_mtx);
    if (phys < 0) {
        g_lsa_alias.erase(slot);
    } else {
        g_lsa_alias[slot] = phys;
    }
}

static int lsa_map_layer(int il) {
    std::lock_guard<std::mutex> lk(g_lsa_alias_mtx);
    const auto it = g_lsa_alias.find(il);
    return it == g_lsa_alias.end() ? il : it->second;
}

bool llama_lsa_config::layer_enabled(int il) const {
    if (layers.empty()) {
        return true;
    }
    static std::once_flag once;
    static std::set<int> ids;
    std::call_once(once, [this] {
        std::stringstream ss(layers);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) {
                ids.insert(atoi(item.c_str()));
            }
        }
    });
    return ids.count(lsa_map_layer(il)) != 0; // fork (LOOPSC): a pass slot follows its core layer
}

double llama_lsa_config::keep_frac_for(int il) const {
    return keep_frac_for(il, keep_frac);
}

double llama_lsa_config::keep_frac_sched(int64_t n_kv) const {
    if (keep_sched.empty()) {
        return -1.0;
    }
    static std::once_flag once;
    static std::vector<std::pair<int64_t, double>> pts; // (n_kv threshold, fraction), ascending
    std::call_once(once, [this] {
        std::stringstream ss(keep_sched);
        std::string item;
        while (std::getline(ss, item, ',')) {
            const size_t c = item.find(':');
            if (c == std::string::npos || c == 0) {
                LLAMA_LOG_WARN("%s: LLAMA_LSA_KEEP_SCHED item '%s' is not <ctx>:<frac>, ignored\n", __func__, item.c_str());
                continue;
            }
            char * end = nullptr;
            double t = strtod(item.c_str(), &end);
            if (end && (*end == 'K' || *end == 'k')) {
                t *= 1024.0;
            }
            const double f = strtod(item.c_str() + c + 1, nullptr);
            if (t <= 0.0 || f <= 0.0) {
                LLAMA_LOG_WARN("%s: LLAMA_LSA_KEEP_SCHED item '%s' needs ctx > 0 and frac > 0, ignored\n", __func__, item.c_str());
                continue;
            }
            pts.emplace_back((int64_t) t, f);
        }
        std::sort(pts.begin(), pts.end());
        std::string d;
        for (const auto & p : pts) {
            d += " " + std::to_string(p.first) + ":" + std::to_string(p.second);
        }
        LLAMA_LOG_WARN("%s: LSA keep schedule (n_kv:frac, dense below the first):%s\n", __func__, d.empty() ? " none (all dense)" : d.c_str());
    });
    double f = 0.0;
    for (const auto & p : pts) {
        if (n_kv >= p.first) {
            f = p.second;
        }
    }
    return f;
}

double llama_lsa_config::keep_frac_for(int il, double base) const {
    if (keep_frac_layers.empty()) {
        return base;
    }
    il = lsa_map_layer(il); // fork (LOOPSC): a pass slot follows its core layer
    static std::once_flag once;
    static std::map<int, double> fr;
    std::call_once(once, [this] {
        std::stringstream ss(keep_frac_layers);
        std::string item;
        while (std::getline(ss, item, ',')) {
            const size_t c = item.find(':');
            if (c == std::string::npos) {
                LLAMA_LOG_WARN("%s: LLAMA_LSA_KEEP_FRAC_LAYERS item '%s' has no ':', ignored\n", __func__, item.c_str());
                continue;
            }
            fr[atoi(item.substr(0, c).c_str())] = strtod(item.c_str() + c + 1, nullptr);
        }
    });
    const auto it = fr.find(il);
    return it == fr.end() ? base : it->second;
}

namespace {

struct lsa_host_map {
    std::mutex    mtx;
    bool          tried    = false;
    bool          ok       = false;
    ggml_context * host_ctx = nullptr; // tensor data loaded by gguf (never freed: the probe keeps it for the process)
    gguf_context * gguf     = nullptr;
    std::array<uint8_t, SHA256_DIGEST_SIZE> identity = {};
    std::map<std::pair<int, ggml_backend_buffer_type_t>, std::pair<ggml_tensor *, ggml_tensor *>> dev;
};

lsa_host_map & lsa_map() {
    static lsa_host_map * m = new lsa_host_map(); // leaked on purpose: device buffers must outlive static teardown
    return *m;
}

bool lsa_load_host(lsa_host_map & m, const std::string & path) {
    gguf_init_params params = { /*.no_alloc =*/ false, /*.ctx =*/ &m.host_ctx };
    // the checked, already open regular file goes to the GGUF reader (never the pathname again: a FIFO swapped in after the config
    // probe would block gguf_init_from_file forever); gguf_init_from_file_ptr leaves the stream to us
    FILE * mf = lsa_open_map_file(path.c_str());
    m.gguf = mf ? gguf_init_from_file_ptr(mf, params) : nullptr;
    if (mf) {
        fclose(mf);
    }
    if (!m.gguf) {
        LLAMA_LOG_ERROR("%s: cannot read LSA map %s, LSA stays off\n", __func__, path.c_str());
        return false;
    }
    const int64_t kid = gguf_find_key(m.gguf, "lsa.index_dim");
    const int64_t idim = kid >= 0 ? (int64_t) gguf_get_val_u32(m.gguf, kid) : -1;
    int n_layers = 0;
    sha256_t hash;
    sha256_init(&hash);
    // walk the file's named tensors: with no_alloc=false the ctx also holds the gguf data blob tensor
    for (int64_t i = 0; i < gguf_get_n_tensors(m.gguf); ++i) {
        ggml_tensor * t = ggml_get_tensor(m.host_ctx, gguf_get_tensor_name(m.gguf, i));
        if (!t || t->type != GGML_TYPE_F32 || ggml_n_dims(t) != 2 || (idim > 0 && t->ne[1] != idim)) {
            LLAMA_LOG_ERROR("%s: LSA map tensor %s has an unexpected type/shape, LSA stays off\n", __func__, gguf_get_tensor_name(m.gguf, i));
            return false;
        }
        n_layers += strstr(t->name, ".wk") != nullptr;
        sha256_update(&hash, (const uint8_t *) t->name, strlen(t->name) + 1);
        sha256_update(&hash, (const uint8_t *) t->ne, sizeof(t->ne));
        sha256_update(&hash, (const uint8_t *) t->data, ggml_nbytes(t));
    }
    sha256_final(&hash, m.identity.data());
    LLAMA_LOG_INFO("%s: LSA map %s: %d layers, index_dim %lld\n", __func__, path.c_str(), n_layers, (long long) idim);
    return n_layers > 0;
}

} // namespace

// test hook: load a map through the production loader into a throwaway host map (the process-wide map and config are untouched)
bool llama_lsa_test_load_map(const char * path) {
    lsa_host_map m;
    return lsa_load_host(m, path);
}

static std::array<uint8_t, SHA256_DIGEST_SIZE> lsa_map_identity() {
    const auto & cfg = llama_lsa_cfg();
    std::array<uint8_t, SHA256_DIGEST_SIZE> digest;
    if (cfg.mapless_probe()) {
        const char * tag = cfg.mode == llama_lsa_config::ORACLE ? "lsa-mapless-oracle-v1" : "lsa-mapless-mass-v1";
        sha256_hash(digest.data(), (const uint8_t *) tag, strlen(tag));
        return digest;
    }
    auto & m = lsa_map();
    std::lock_guard<std::mutex> lock(m.mtx);
    if (!m.tried) {
        m.tried = true;
        m.ok = lsa_load_host(m, cfg.map_path);
    }
    if (!m.ok) {
        throw std::runtime_error("cannot identify the LSA map for prompt-cache state");
    }
    return m.identity;
}

bool llama_lsa_map_has_layer(int il) {
    const auto & cfg = llama_lsa_cfg();
    if (cfg.mode == llama_lsa_config::OFF || !cfg.layer_enabled(il)) {
        return false;
    }
    auto & m = lsa_map();
    std::lock_guard<std::mutex> lock(m.mtx);
    if (!m.tried) {
        m.tried = true;
        m.ok = lsa_load_host(m, cfg.map_path);
    }
    char name_k[64];
    snprintf(name_k, sizeof(name_k), "lsa.%d.wk", lsa_map_layer(il));
    return m.ok && ggml_get_tensor(m.host_ctx, name_k) != nullptr;
}

bool llama_lsa_get_map(int il, ggml_backend_buffer_type_t buft, ggml_tensor ** wq, ggml_tensor ** wk) {
    const auto & cfg = llama_lsa_cfg();
    if (cfg.mode == llama_lsa_config::OFF || !cfg.layer_enabled(il)) {
        return false;
    }

    auto & m = lsa_map();
    std::lock_guard<std::mutex> lock(m.mtx);

    if (!m.tried) {
        m.tried = true;
        m.ok = lsa_load_host(m, cfg.map_path);
    }
    if (!m.ok) {
        return false;
    }

    const int  ml  = lsa_map_layer(il); // fork (LOOPSC): a loop pass slot shares its core layer's map rows
    const auto key = std::make_pair(ml, buft);
    auto it = m.dev.find(key);
    if (it != m.dev.end()) {
        *wq = it->second.first;
        *wk = it->second.second;
        return *wq != nullptr;
    }

    char name_q[64];
    char name_k[64];
    snprintf(name_q, sizeof(name_q), "lsa.%d.wq", ml);
    snprintf(name_k, sizeof(name_k), "lsa.%d.wk", ml);
    ggml_tensor * hq = ggml_get_tensor(m.host_ctx, name_q);
    ggml_tensor * hk = ggml_get_tensor(m.host_ctx, name_k);
    if (!hq || !hk || !ggml_are_same_shape(hq, hk)) {
        m.dev[key] = { nullptr, nullptr };
        return false;
    }

    ggml_init_params ip = { /*.mem_size =*/ 2*ggml_tensor_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
    ggml_context * dctx = ggml_init(ip);
    ggml_tensor * dq = ggml_dup_tensor(dctx, hq);
    ggml_tensor * dk = ggml_dup_tensor(dctx, hk);
    ggml_set_name(dq, name_q);
    ggml_set_name(dk, name_k);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(dctx, buft);
    if (!buf) {
        LLAMA_LOG_ERROR("%s: cannot allocate the LSA map for layer %d\n", __func__, il);
        m.dev[key] = { nullptr, nullptr };
        return false;
    }
    ggml_backend_tensor_set(dq, hq->data, 0, ggml_nbytes(hq));
    ggml_backend_tensor_set(dk, hk->data, 0, ggml_nbytes(hk));

    m.dev[key] = { dq, dk };
    *wq = dq;
    *wk = dk;
    return true;
}

namespace {
struct lsa_idx_entry {
    ggml_tensor *         t     = nullptr;
    ggml_tensor *         smax  = nullptr; // LLAMA_LSA_BLOCK_SUM block summaries (same buffer)
    ggml_tensor *         smin  = nullptr;
    ggml_tensor *         psum  = nullptr; // LLAMA_LSA_PAGE_SUM page summaries (same buffer)
    int                   psum_bits = 0;
    int                   psum_fmt  = 0;
    ggml_backend_buffer_t buf   = nullptr;
    uint64_t              built = UINT64_MAX; // generation the cell contents match; UINT64_MAX = never built
    uint64_t              gen   = 0;          // bumped when this K cache's cells change outside the graph
    uint64_t              touch = 0;          // lsa_idx_store::seq at the last invalidate: a restore picks the newest
    std::string           name;               // K cache tensor name: the key in saved states
    ggml_context *        ctx   = nullptr;
};
struct lsa_mean_entry {
    ggml_tensor *         km    = nullptr;
    ggml_tensor *         vm    = nullptr;
    ggml_tensor *         kr    = nullptr; // SJ-KVaRN staging ring (n_ring > 0)
    ggml_tensor *         vr    = nullptr;
    ggml_backend_buffer_t buf   = nullptr;
    uint64_t              built = UINT64_MAX;
    uint64_t              gen   = 0; // same rule as lsa_idx_entry::gen
    uint64_t              touch = 0; // same rule as lsa_idx_entry::touch
    std::string           name;      // K cache tensor name (the key in saved states);
                                     // "#rot" appended when the means are in the rotated SJ-KVaRN basis (LLAMA_LSA_VK),
                                     // so a state holding one basis never restores into a cache of the other
    bool                  rot   = false;
    ggml_context *        ctx   = nullptr;
};
struct lsa_pick_entry {
    ggml_tensor *         sel   = nullptr; // F32 [n_cap]
    ggml_backend_buffer_t buf   = nullptr;
    ggml_context *        ctx   = nullptr;
    uint64_t              gen   = 0;          // bumped by invalidate
    uint64_t              built = UINT64_MAX; // gen of the committed pick
    int64_t               pos0  = -1;         // first row position of the pick graph, then of the last reuse
    int64_t               edge  = 0;
    int64_t               nbs   = 0;
    int64_t               n_use = 0;          // graphs that used this pick (1 = the pick itself)
    int32_t               seq   = -1;         // sequence of the pick graph
};
struct lsa_idx_store {
    std::mutex                                     mtx;
    std::map<const ggml_tensor *, lsa_idx_entry>   e;
    std::map<const ggml_tensor *, lsa_mean_entry>  means;
    std::map<const ggml_tensor *, lsa_pick_entry>  picks;
    int32_t                                        owner    = -1; // guarded by mtx; LLAMA_LSA_MULTI=1: per stream
    int64_t                                        ring_hi  = 0;  // LLAMA_LSA_COMP=2 on SJ-KVaRN: staging ring holds positions [ring_hi - n_ring, ring_hi)
    int32_t                                        ring_seq = -1; // sequence of the last ubatch that moved ring_hi (-1: none or mixed)
    int64_t                                        ring_lo  = 0;  // ... but none below ring_lo: set by a far rewind to a block start, where the
                                                                  // ring rows under the rewind point still hold higher (old) positions
    uint64_t                                       seq      = 0;  // invalidate counter (entry touch)
    llama_lsa_seal_state                           psum_seal;     // LLAMA_LSA_PAGE_SUM publication state of this stream
};
struct lsa_ctx_bucket {
    std::array<lsa_idx_store, LLAMA_LSA_MAX_STREAMS> stores;
};
struct lsa_ctx_registry {
    std::mutex mtx;
    std::unordered_map<const void *, std::unique_ptr<lsa_ctx_bucket>> buckets;
};
lsa_ctx_registry & lsa_registry() {
    static auto * reg = new lsa_ctx_registry(); // leaked on purpose, like the map buffers
    return *reg;
}
lsa_ctx_bucket & lsa_bucket_for(const void * ctx_key) {
    auto & reg = lsa_registry();
    std::lock_guard<std::mutex> lock(reg.mtx);
    auto & ptr = reg.buckets[ctx_key];
    if (!ptr) {
        ptr = std::make_unique<lsa_ctx_bucket>();
    }
    return *ptr;
}
// LLAMA_LSA_MULTI=1: one store (and one block-mean / pick map, one owner) per (context, KV stream); stream 0 otherwise
thread_local int32_t g_lsa_stream = 0;
lsa_idx_store & lsa_idx() {
    return lsa_bucket_for(g_lsa_ctx).stores[(size_t) g_lsa_stream];
}
std::map<const ggml_tensor *, lsa_mean_entry> & lsa_means() { // guarded by lsa_idx().mtx (same stream)
    return lsa_idx().means;
}
std::map<const ggml_tensor *, lsa_pick_entry> & lsa_picks() { // guarded by lsa_idx().mtx (same stream)
    return lsa_idx().picks;
}
// run f once per stream (strm < 0: every stream that may hold entries; else that stream), with it current
template <typename F> void lsa_for_streams(int32_t strm, F && f) {
    const int32_t prev = g_lsa_stream;
    const int32_t n = llama_lsa_cfg().multi ? LLAMA_LSA_MAX_STREAMS : 1;
    for (int32_t i = 0; i < n; ++i) {
        if (strm >= 0 && i != strm) {
            continue;
        }
        g_lsa_stream = i;
        f();
    }
    g_lsa_stream = prev;
}
} // namespace

int32_t llama_lsa_stream() {
    return g_lsa_stream;
}

int32_t llama_lsa_stream_of(int32_t seq) {
    return llama_lsa_cfg().multi && seq >= 0 && seq < LLAMA_LSA_MAX_STREAMS ? seq : -1;
}

std::string llama_lsa_check_streams(uint32_t n_seq_max) {
    if (llama_lsa_cfg().multi && n_seq_max > (uint32_t) LLAMA_LSA_MAX_STREAMS) {
        return "LLAMA_LSA_MULTI=1 serves at most " + std::to_string(LLAMA_LSA_MAX_STREAMS) + " sequences (n_seq_max " +
               std::to_string(n_seq_max) + "): a sequence past that would share sequence 0's LSA caches";
    }
    return {};
}

std::string llama_lsa_shared_hint(uint32_t n_seq_max) {
    const auto & c = llama_lsa_cfg();
    if (c.mode == llama_lsa_config::OFF || c.multi || n_seq_max < 2) {
        return {};
    }
    // the settings llama_lsa_check_cache refuses beside LLAMA_LSA_MULTI
    std::string off;
    off += c.packed && !c.blk_list ? " LLAMA_LSA_PACKED"      : "";
    off += c.blk_list              ? " LLAMA_LSA_BLKLIST"     : "";
    off += c.spec_recall           ? " LLAMA_LSA_SPEC_RECALL" : "";
    off += c.j3 && !c.j3_lead      ? " LLAMA_LSA_J3"          : "";
    return "sparse attention works only while a single user is active: " + std::to_string(n_seq_max) +
        " sequences share one index. It belongs to the chat that started last; when another one goes on, all run dense until a chat starts anew. "
        "LLAMA_LSA_MULTI=1 gives each its own index" + (off.empty() ? std::string() : " (not together with" + off + ")");
}

const void * llama_lsa_ctx() {
    return g_lsa_ctx;
}

void llama_lsa_set_ctx(const void * ctx_key) {
    g_lsa_ctx = ctx_key;
}

void llama_lsa_ctx_forget(const void * ctx_key) {
    if (ctx_key == nullptr) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(g_lsa_adapt_mtx);
        g_lsa_adapt_st.erase(ctx_key);
    }
    {
        std::lock_guard<std::mutex> lock(g_lsa_comp_mtx);
        for (auto it = g_lsa_comp_st.begin(); it != g_lsa_comp_st.end(); ) {
            if (it->first.first == ctx_key) {
                it = g_lsa_comp_st.erase(it);
            } else {
                ++it;
            }
        }
    }
    std::unique_ptr<lsa_ctx_bucket> dropped;
    {
        auto & reg = lsa_registry();
        std::lock_guard<std::mutex> lock(reg.mtx);
        auto it = reg.buckets.find(ctx_key);
        if (it != reg.buckets.end()) {
            dropped = std::move(it->second);
            reg.buckets.erase(it);
        }
    }
    if (dropped) {
        for (auto & s : dropped->stores) {
            std::lock_guard<std::mutex> lock(s.mtx);
            for (auto & it : s.e) {
                if (it.second.buf) { ggml_backend_buffer_free(it.second.buf); }
                if (it.second.ctx) { ggml_free(it.second.ctx); }
            }
            for (auto & it : s.means) {
                if (it.second.buf) { ggml_backend_buffer_free(it.second.buf); }
                if (it.second.ctx) { ggml_free(it.second.ctx); }
            }
            for (auto & it : s.picks) {
                if (it.second.buf) { ggml_backend_buffer_free(it.second.buf); }
                if (it.second.ctx) { ggml_free(it.second.ctx); }
            }
        }
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_lsa_held_bytes(const void * ctx_key) {
    std::map<ggml_backend_buffer_type_t, size_t> ret;
    lsa_ctx_bucket * bucket = nullptr; // not both locks at once: elsewhere the registry is asked with a store locked
    {
        auto & reg = lsa_registry();
        std::lock_guard<std::mutex> lock(reg.mtx);
        auto it = reg.buckets.find(ctx_key);
        bucket = it != reg.buckets.end() ? it->second.get() : nullptr;
    }
    if (bucket == nullptr) {
        return ret;
    }
    auto add = [&](ggml_backend_buffer_t buf) {
        if (buf != nullptr) { // the driver gives buffers of 1 MiB and more whole pages of 2 MiB
            constexpr size_t page = size_t(2) << 20;
            const size_t n = ggml_backend_buffer_get_size(buf);
            ret[ggml_backend_buffer_get_type(buf)] += n >= page / 2 ? GGML_PAD(n, page) : n;
        }
    };
    for (auto & s : bucket->stores) {
        std::lock_guard<std::mutex> lock(s.mtx);
        for (const auto & e : s.e)     { add(e.second.buf); }
        for (const auto & e : s.means) { add(e.second.buf); }
        for (const auto & e : s.picks) { add(e.second.buf); }
    }
    return ret;
}

void llama_lsa_set_stream(int32_t strm) {
    if (!llama_lsa_cfg().multi) {
        return; // one set of caches: always stream 0
    }
    GGML_ASSERT(strm >= 0 && strm < LLAMA_LSA_MAX_STREAMS && "LLAMA_LSA_MULTI=1 serves at most 64 streams");
    g_lsa_stream = strm;
}

bool llama_lsa_idx_get(const ggml_tensor * kcache, int64_t d_idx, ggml_backend_buffer_type_t buft, llama_lsa_idx_slot * out,
        int64_t kv_size, int64_t n_head) {
    if (!llama_lsa_cfg().idx_cache) {
        return false;
    }
    if (kv_size <= 0) {
        kv_size = kcache->ne[1];
    }
    auto & s = lsa_idx();
    std::lock_guard<std::mutex> lock(s.mtx);
    auto & en = s.e[kcache];
    const ggml_type type = llama_lsa_cfg().idx_q4 && d_idx % ggml_blck_size(GGML_TYPE_Q4_0) == 0 ? GGML_TYPE_Q4_0 :
                           llama_lsa_cfg().idx_q8 && d_idx % ggml_blck_size(GGML_TYPE_Q8_0) == 0 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    if (en.t && (en.t->ne[0] != d_idx || en.t->ne[1] != kv_size || en.t->ne[2] != n_head)) {
        return false; // shape changed under the same tensor: never expected, stay on the recompute path
    }
    if (!en.t) {
        ggml_init_params ip = { /*.mem_size =*/ 3*ggml_tensor_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * t = ggml_new_tensor_3d(ctx, type, d_idx, kv_size, n_head);
        ggml_format_name(t, "lsa_idx_%s", kcache->name);
        const auto & cfg = llama_lsa_cfg();
        const int pbits = cfg.page_sum ? (int) (cfg.page_sum*8/d_idx) : 0;
        if (const int fmt = ggml_lsa_page_sum_fmt(cfg.page_sum); fmt && n_head == 1 && d_idx == GGML_LSA_SUB8_D && kv_size >= cfg.block) {
            en.psum = ggml_lsa_sub_new(ctx, fmt, kv_size/cfg.block, n_head);
            en.psum_bits = 4;
            en.psum_fmt  = fmt;
            ggml_format_name(en.psum, "lsa_psum%d_%s", cfg.page_sum, kcache->name);
        } else if (cfg.page_sum && !fmt && n_head == 1 && kv_size >= cfg.block && cfg.page_sum*8 % d_idx == 0 && ggml_lsa_page_dim_ok(d_idx, pbits)) {
            en.psum = ggml_lsa_page_new(ctx, d_idx, pbits, kv_size/cfg.block, n_head);
            en.psum_bits = pbits;
            ggml_format_name(en.psum, "lsa_psum_%s", kcache->name);
        } else if (cfg.page_sum) {
            LLAMA_LOG_WARN("%s: LLAMA_LSA_PAGE_SUM=%d does not fit d_idx %lld (n_head %lld), %s ranks every cell\n", __func__,
                    cfg.page_sum, (long long) d_idx, (long long) n_head, kcache->name);
        } else if (cfg.block_sum && kv_size >= cfg.block) {
            // per-KV-head cache (LLAMA_LSA_PER_HEAD=1): one summary plane per head, head-major like the keys
            en.smax = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d_idx, kv_size/cfg.block, n_head);
            en.smin = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d_idx, kv_size/cfg.block, n_head);
            ggml_format_name(en.smax, "lsa_smax_%s", kcache->name);
            ggml_format_name(en.smin, "lsa_smin_%s", kcache->name);
        }
        en.buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!en.buf) {
            LLAMA_LOG_ERROR("%s: cannot allocate the LSA index cache (%lld x %lld x %lld %s), using the recompute path\n",
                    __func__, (long long) d_idx, (long long) kv_size, (long long) n_head, ggml_type_name(type));
            ggml_free(ctx);
            s.e.erase(kcache);
            return false;
        }
        ggml_backend_buffer_clear(en.buf, 0);
        g_lsa_graph_gen.fetch_add(1, std::memory_order_relaxed);
        if (en.psum && s.psum_seal.sealed.size() < (size_t) en.psum->ne[1]) {
            s.psum_seal.sealed.resize((size_t) en.psum->ne[1], 0);
        }
        en.t = t;
        en.ctx = ctx;
        en.name = kcache->name;
        LLAMA_LOG_INFO("%s: LSA index cache for %s: %lld x %lld x %lld %s (%.1f MiB)\n", __func__, kcache->name,
                (long long) d_idx, (long long) kv_size, (long long) n_head, ggml_type_name(type), ggml_nbytes(t)/1048576.0);
    }
    out->t     = en.t;
    out->smax  = en.smax;
    out->smin  = en.smin;
    out->psum  = en.psum;
    out->psum_bits = en.psum_bits;
    out->psum_fmt  = en.psum_fmt;
    out->psum_frag = en.psum != nullptr && s.psum_seal.fragmented;
    out->valid = en.built == en.gen;
    out->epoch = en.gen;
    return true;
}

void llama_lsa_idx_commit(const ggml_tensor * kcache, uint64_t epoch) {
    auto & s = lsa_idx();
    std::lock_guard<std::mutex> lock(s.mtx);
    auto it = s.e.find(kcache);
    if (it != s.e.end() && epoch == it->second.gen && it->second.built != epoch) {
        it->second.built = epoch;
        g_lsa_graph_gen.fetch_add(1, std::memory_order_relaxed);
        if (it->second.psum) { // the rebuild graph wrote every whole page: the complete ones are published
            const int64_t B = llama_lsa_cfg().block > 1 ? llama_lsa_cfg().block : 128;
            s.psum_seal.on_rebuild(B, it->second.psum->ne[1]);
        }
    }
}

// Per-context K-cache tensor filter helper for state serialization/deserialization
static bool lsa_kcache_allowed(const ggml_tensor * kcache, const std::unordered_set<const ggml_tensor *> & filter) {
    return filter.empty() || filter.find(kcache) != filter.end();
}

bool llama_lsa_mean_get(const ggml_tensor * kcache, int64_t dk, int64_t dv, int64_t n_blk, ggml_backend_buffer_type_t buft,
        ggml_tensor ** km, ggml_tensor ** vm, bool * valid, uint64_t * epoch,
        int64_t n_ring, ggml_tensor ** kr, ggml_tensor ** vr, bool rot) {
    if (!llama_lsa_cfg().comp_fast || n_blk <= 0 || (n_ring > 0 && (!kr || !vr))) {
        return false;
    }
    auto & s = lsa_idx();
    std::lock_guard<std::mutex> lock(s.mtx);
    auto & en = lsa_means()[kcache];
    if (en.km && (en.km->ne[0] != dk || en.vm->ne[0] != dv || en.km->ne[1] != n_blk ||
                  (en.kr ? en.kr->ne[1] : 0) != n_ring || en.rot != rot)) {
        return false;
    }
    if (!en.km) {
        const ggml_type mtype = (llama_lsa_cfg().mean_q8 && !rot &&
                dk % ggml_blck_size(GGML_TYPE_Q8_0) == 0 && dv % ggml_blck_size(GGML_TYPE_Q8_0) == 0)
            ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
        ggml_init_params ip = { /*.mem_size =*/ 4*ggml_tensor_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * k = ggml_new_tensor_2d(ctx, mtype, dk, n_blk);
        ggml_tensor * v = ggml_new_tensor_2d(ctx, mtype, dv, n_blk);
        ggml_format_name(k, "lsa_kmean_%s", kcache->name);
        ggml_format_name(v, "lsa_vmean_%s", kcache->name);
        if (n_ring > 0) {
            en.kr = ggml_new_tensor_2d(ctx, mtype, dk, n_ring);
            en.vr = ggml_new_tensor_2d(ctx, mtype, dv, n_ring);
            ggml_format_name(en.kr, "lsa_kring_%s", kcache->name);
            ggml_format_name(en.vr, "lsa_vring_%s", kcache->name);
        }
        en.buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!en.buf) {
            LLAMA_LOG_ERROR("%s: cannot allocate the LSA block-mean cache, compensation off for %s\n", __func__, kcache->name);
            ggml_free(ctx);
            lsa_means().erase(kcache);
            return false;
        }
        ggml_backend_buffer_clear(en.buf, 0);
        g_lsa_graph_gen.fetch_add(1, std::memory_order_relaxed);
        en.km = k;
        en.vm = v;
        en.ctx = ctx;
        en.name = std::string(kcache->name) + (rot ? "#rot" : "");
        en.rot  = rot;
        LLAMA_LOG_INFO("%s: LSA block-mean cache for %s: %lld blocks, ring %lld rows %s (%.1f MiB)\n", __func__, kcache->name,
                (long long) n_blk, (long long) n_ring, ggml_type_name(mtype), ggml_backend_buffer_get_size(en.buf)/1048576.0);
    }
    *km    = en.km;
    *vm    = en.vm;
    if (n_ring > 0) {
        *kr = en.kr;
        *vr = en.vr;
    }
    *valid = en.built == en.gen;
    *epoch = en.gen;
    return true;
}

void llama_lsa_mean_commit(const ggml_tensor * kcache, uint64_t epoch) {
    auto & s = lsa_idx();
    std::lock_guard<std::mutex> lock(s.mtx);
    auto it = lsa_means().find(kcache);
    if (it != lsa_means().end() && epoch == it->second.gen && it->second.built != epoch) {
        it->second.built = epoch;
        g_lsa_graph_gen.fetch_add(1, std::memory_order_relaxed);
    }
}

// (lsa_pick_entry and lsa_picks() live inside lsa_idx_store / lsa_ctx_bucket)

bool llama_lsa_pick_get(const ggml_tensor * kcache, int64_t n_cap, ggml_backend_buffer_type_t buft, int64_t pos0,
        int64_t edge, int64_t nbs, int32_t seq, llama_lsa_pick_slot * out) {
    const auto & cfg = llama_lsa_cfg();
    if (cfg.pick_every <= 1 || !cfg.idx_cache || n_cap <= 0 || nbs > n_cap) { // invalidate hooks only run with the index cache
        return false;
    }
    auto & s = lsa_idx();
    std::lock_guard<std::mutex> lock(s.mtx);
    auto & en = lsa_picks()[kcache];
    if (en.sel && en.sel->ne[0] != n_cap) {
        return false;
    }
    if (!en.sel) {
        ggml_init_params ip = { /*.mem_size =*/ ggml_tensor_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_cap);
        ggml_format_name(t, "lsa_pick_%s", kcache->name);
        en.buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!en.buf) {
            ggml_free(ctx);
            lsa_picks().erase(kcache);
            return false;
        }
        ggml_backend_buffer_clear(en.buf, 0);
        en.sel = t;
        en.ctx = ctx;
    }
    out->sel   = en.sel;
    out->gen   = en.gen;
    out->reuse = en.built == en.gen && en.n_use < cfg.pick_every && pos0 > en.pos0 && edge == en.edge && nbs >= en.nbs &&
                 seq == en.seq;
    out->age   = out->reuse ? en.n_use : 0;
    return true;
}

void llama_lsa_pick_commit(const ggml_tensor * kcache, uint64_t gen, bool reuse, int64_t pos0, int64_t edge, int64_t nbs,
        int32_t seq, bool expire) {
    auto & s = lsa_idx();
    std::lock_guard<std::mutex> lock(s.mtx);
    auto it = lsa_picks().find(kcache);
    if (it != lsa_picks().end() && expire) {
        it->second.built = UINT64_MAX;
        return;
    }
    if (it == lsa_picks().end() || gen != it->second.gen) {
        return;
    }
    auto & en = it->second;
    if (reuse) {
        en.n_use++;
        en.pos0 = pos0; // a rewind below the last reused graph re-picks
    } else {
        en.built = gen;
        en.pos0  = pos0;
        en.edge  = edge;
        en.nbs   = nbs;
        en.n_use = 1;
        en.seq   = seq;
    }
}

bool llama_lsa_idx_trace() {
    static const bool on = lsa_env_i64("LLAMA_LSA_IDX_TRACE", 0) != 0; // diagnostics at WARN (server.log drops INFO)
    return on;
}

// SJ-KVaRN keeps one index cache, one set of block means and one staging ring per K cache tensor, keyed by position:
// they hold ONE sequence. The owner is the last sequence that started at position 0. A ubatch of another sequence, or
// one that mixes sequences (LSA skips it, so its rows never reach the caches), makes every cache stale: LSA goes
// dense and compensation off, with a warning, until a sequence restarts at position 0. One sequence: never fires.
void llama_lsa_seq_guard(int32_t seq, bool fresh, bool mixed, bool is_reserve) {
    if (is_reserve || (seq < 0 && !mixed)) {
        return; // graph reserve / measure: placeholder sequences, the graph never runs
    }
    auto & s = lsa_idx();
    std::lock_guard<std::mutex> lock(s.mtx);
    int32_t & own = s.owner;
    if (!mixed && (fresh || own < 0 || seq == own)) {
        if (own != seq) {
            own = seq;
            g_lsa_graph_gen.fetch_add(1, std::memory_order_relaxed);
        }
        return;
    }
    bool was_on = false;
    for (auto & it : s.e)         { was_on = was_on || it.second.built == it.second.gen; it.second.gen++; }
    for (auto & it : lsa_means()) { was_on = was_on || it.second.built == it.second.gen; it.second.gen++; }
    for (auto & it : lsa_picks()) { it.second.gen++; }
    g_lsa_graph_gen.fetch_add(1, std::memory_order_relaxed);
    if (was_on) {
        LLAMA_LOG_WARN("%s: LSA caches hold sequence %d, ubatch is %s %d: LSA dense and compensation OFF for every "
                "sequence until one restarts at position 0 (LSA on SJ-KVaRN serves one sequence at a time)\n", __func__,
                (int) own, mixed ? "mixed, first sequence" : "sequence", (int) seq);
    }
    // LLAMA_LSA_MULTI=1: the stream is its sequence's (stream = sequence id); only that sequence's caches went stale
    lsa_comp_note_all_off("the LSA caches hold another sequence (one-owner guard)", llama_lsa_cfg().multi ? g_lsa_stream : -1);
    own = -1;
}

void llama_lsa_idx_invalidate(const ggml_tensor * const * kcaches, size_t n, const char * why, int32_t strm) {
    llama_inklsa_invalidate_stream(kcaches, n, strm); // INKLSA block-mean index (stream-isolated for multi-slot SJ-KVaRN)
    static const bool test_skip = lsa_env_i64("LLAMA_LSA_IDX_TEST_SKIP_INVALIDATE", 0) != 0; // negative control only
    // LLAMA_LSA_IDX_TEST_GLOBAL_INVALIDATE=1: old behaviour (any cache's restore/shift invalidates every layer of every
    // context, e.g. the MTP drafter's restore after the main one left SJ-KVaRN dense); negative control only
    static const bool test_global = lsa_env_i64("LLAMA_LSA_IDX_TEST_GLOBAL_INVALIDATE", 0) != 0;
    if (!llama_lsa_cfg().idx_cache || test_skip) {
        return;
    }
    g_lsa_graph_gen.fetch_add(1, std::memory_order_relaxed);
    lsa_for_streams(strm, [&] {
    auto & s = lsa_idx();
    std::lock_guard<std::mutex> lock(s.mtx);
    if (test_global) {
        for (auto & it : s.e)         { it.second.gen++; }
        for (auto & it : lsa_means()) { it.second.gen++; }
        for (auto & it : lsa_picks()) { it.second.gen++; }
        if (llama_lsa_idx_trace()) {
            LLAMA_LOG_WARN("%s: [lsa-trace] %s: global (test rule), %zu index + %zu mean entries\n", __func__,
                    why ? why : "?", s.e.size(), lsa_means().size());
        }
        return;
    }
    // only this K cache's layers: entries not created yet start unbuilt anyway. An empty list (a cache without
    // layers; std::vector::data() of an empty vector may be null) invalidates nothing - it used to fall into the
    // global rule above and leave every restored layer of every context dense.
    size_t n_idx = 0, n_mean = 0;
    for (size_t i = 0; kcaches != nullptr && i < n; ++i) {
        auto ie = s.e.find(kcaches[i]);
        if (ie != s.e.end()) {
            ie->second.gen++;
            ie->second.touch = ++s.seq;
            if (ie->second.psum) {
                s.psum_seal.unseal();
            }
            ++n_idx;
        }
        auto ip = lsa_picks().find(kcaches[i]);
        if (ip != lsa_picks().end()) {
            ip->second.gen++;
        }
        auto im = lsa_means().find(kcaches[i]);
        if (im != lsa_means().end()) {
            im->second.gen++;
            im->second.touch = ++s.seq;
            ++n_mean;
        }
    }
    if (llama_lsa_idx_trace()) {
        LLAMA_LOG_WARN("%s: [lsa-trace] %s: %zu K tensors, bumped %zu/%zu index + %zu/%zu mean entries\n", __func__,
                why ? why : "?", n, n_idx, s.e.size(), n_mean, lsa_means().size());
    }
    });
}

int64_t llama_lsa_block_cells() {
    return llama_lsa_cfg().block > 1 ? llama_lsa_cfg().block : 128;
}

bool llama_lsa_mean_carry(const ggml_tensor * kcache, ggml_tensor ** k, ggml_tensor ** v) {
    auto & s = lsa_idx();
    std::lock_guard<std::mutex> lock(s.mtx);
    const auto it = lsa_means().find(kcache);
    if (it == lsa_means().end() || it->second.built != it->second.gen) {
        return false;
    }
    *k = it->second.kr;
    *v = it->second.vr;
    return true;
}

bool llama_lsa_mean_carry_holds(const ggml_tensor * kcache, int32_t seq, int64_t blk, int64_t n_cells, int64_t * row) {
    auto & s = lsa_idx();
    std::lock_guard<std::mutex> lock(s.mtx);
    const auto it = lsa_means().find(kcache);
    if (it == lsa_means().end() || !it->second.kr || s.owner != seq || s.ring_seq != seq) {
        return false;
    }
    const int64_t n_ring = it->second.kr->ne[1];
    *row = blk % n_ring;
    return n_cells <= s.ring_hi && blk >= std::max<int64_t>(s.ring_hi - n_ring, s.ring_lo) && *row + (n_cells - blk) <= n_ring;
}

bool llama_lsa_idx_cut_keep(const ggml_tensor * const * kcaches, size_t n, int32_t seq, int32_t strm, int64_t c0) {
    const int32_t one = llama_lsa_stream_of(seq);
    const int64_t b0  = c0 - c0 % llama_lsa_block_cells();
    bool plain = true;
    lsa_for_streams(one, [&] {
        auto & s = lsa_idx();
        std::lock_guard<std::mutex> lock(s.mtx);
        for (size_t i = 0; i < n && (s.owner < 0 || s.owner == seq); ++i) { // the index of another sequence stays as it is
            const auto ie = s.e.find(kcaches[i]);
            plain = plain && !(ie != s.e.end() && (ie->second.smax || ie->second.smin || ie->second.psum));
            const auto im = lsa_means().find(kcaches[i]);
            if (im != lsa_means().end()) { // means that are not valid: full attention, not sparse attention without them
                const int64_t lo = im->second.kr ? std::max<int64_t>(s.ring_hi - im->second.kr->ne[1], s.ring_lo) : INT64_MAX;
                plain = plain && im->second.built == im->second.gen && c0 <= s.ring_hi && (b0 == c0 || b0 >= lo); // as llama_lsa_set_mean_inputs
            }
        }
    });
    if (!plain) {
        return false;
    }
    lsa_for_streams(one, [&] {
        auto & s = lsa_idx();
        std::lock_guard<std::mutex> lock(s.mtx);
        for (size_t i = 0; i < n; ++i) {
            const auto ip = lsa_picks().find(kcaches[i]);
            if (ip != lsa_picks().end()) {
                ip->second.gen++; // LLAMA_LSA_PICK_EVERY: a pick made behind the cut is not used again
            }
        }
    });
    llama_inklsa_invalidate_stream(kcaches, n, strm);
    g_lsa_graph_gen.fetch_add(1, std::memory_order_relaxed);
    return true;
}

int llama_lsa_idx_restore_keep(const ggml_tensor * const * kcaches, size_t n, int32_t seq, int32_t strm, bool same,
        int64_t n_cells, int64_t blk, bool rows) {
    if (kcaches == nullptr || n == 0 || seq < 0 || llama_lsa_cfg().mode == llama_lsa_config::OFF || !llama_lsa_cfg().idx_cache) {
        return 0;
    }
    int res = 0;
    lsa_for_streams(llama_lsa_cfg().multi ? llama_lsa_stream_of(seq) : 0, [&] {
        auto & s = lsa_idx();
        std::lock_guard<std::mutex> lock(s.mtx);
        if (s.owner < 0) {
            return;
        }
        if (s.owner != seq) {
            res = 2;
            return;
        }
        if (!same) {
            return;
        }
        size_t n_valid = 0;
        bool   means   = false;
        for (size_t i = 0; i < n; ++i) {
            const auto ie = s.e.find(kcaches[i]);
            const auto im = lsa_means().find(kcaches[i]);
            const bool mv = im != lsa_means().end();
            if ((ie != s.e.end() && (ie->second.smax || ie->second.smin || ie->second.psum)) || (mv && (im->second.built != im->second.gen || !rows || !im->second.kr))) {
                return;
            }
            means = means || mv;
            n_valid += ie != s.e.end() && ie->second.t && ie->second.built == ie->second.gen;
        }
        if (n_valid == 0) {
            return;
        }
        if (means) {
            s.ring_hi  = n_cells;
            s.ring_lo  = blk;
            s.ring_seq = seq;
        }
        for (size_t i = 0; i < n; ++i) {
            const auto ip = lsa_picks().find(kcaches[i]);
            if (ip != lsa_picks().end()) {
                ip->second.gen++;
            }
        }
        res = 1;
    });
    if (res != 0) {
        llama_inklsa_invalidate_stream(kcaches, n, strm);
        g_lsa_graph_gen.fetch_add(1, std::memory_order_relaxed);
    }
    return res;
}

// true if one of the caches has page summaries in the current stream's store (s.mtx held)
static bool lsa_store_has_psum(const lsa_idx_store & s, const ggml_tensor * const * kcaches, size_t n) {
    for (size_t i = 0; kcaches != nullptr && i < n; ++i) {
        auto ie = s.e.find(kcaches[i]);
        if (ie != s.e.end() && ie->second.psum) {
            return true;
        }
    }
    return false;
}

void llama_lsa_idx_reset(const ggml_tensor * const * kcaches, size_t n, int32_t strm) {
    if (!llama_lsa_cfg().idx_cache || !llama_lsa_cfg().page_sum || kcaches == nullptr || n == 0) {
        return;
    }
    lsa_for_streams(strm, [&] {
    auto & s = lsa_idx();
    std::lock_guard<std::mutex> lock(s.mtx);
    if (lsa_store_has_psum(s, kcaches, n)) {
        const bool frag = s.psum_seal.fragmented;
        s.psum_seal.reset();
        if (frag) {
            g_lsa_graph_gen.fetch_add(1, std::memory_order_relaxed);
        }
    }
    });
}

void llama_lsa_idx_removed(const ggml_tensor * const * kcaches, size_t n, const uint32_t * cells, size_t n_cells,
        int64_t used_end, int32_t strm, bool keep) {
    const auto & cfg = llama_lsa_cfg();
    if (!cfg.idx_cache || !cfg.page_sum || kcaches == nullptr || n == 0 || cells == nullptr || n_cells == 0) {
        return;
    }
    const int64_t B = cfg.block > 1 ? cfg.block : 128;
    lsa_for_streams(strm, [&] {
    auto & s = lsa_idx();
    std::lock_guard<std::mutex> lock(s.mtx);
    if (lsa_store_has_psum(s, kcaches, n)) {
        const bool frag = s.psum_seal.fragmented;
        s.psum_seal.on_remove(cells, n_cells, used_end, B, keep);
        if (frag != s.psum_seal.fragmented) {
            g_lsa_graph_gen.fetch_add(1, std::memory_order_relaxed); // LSA turns dense
        }
        if (llama_lsa_idx_trace()) {
            LLAMA_LOG_WARN("%s: [lsa-trace] %zu cells removed%s, used end %lld: %zu page(s) with holes%s\n", __func__, n_cells,
                    keep ? " by seq_keep" : "", (long long) used_end, s.psum_seal.holes.size(),
                    s.psum_seal.fragmented ? " (fragmented: dense until the stream is cleared)" : "");
        }
    }
    });
}

void llama_lsa_idx_restored(const ggml_tensor * const * kcaches, size_t n, const int32_t * pos, int64_t n_pos, int32_t strm) {
    const auto & cfg = llama_lsa_cfg();
    if (!cfg.idx_cache || !cfg.page_sum || kcaches == nullptr || n == 0 || pos == nullptr || n_pos <= 0) {
        return;
    }
    lsa_for_streams(strm, [&] {
    auto & s = lsa_idx();
    std::lock_guard<std::mutex> lock(s.mtx);
    if (lsa_store_has_psum(s, kcaches, n) && s.psum_seal.on_restore_cells(pos, n_pos)) {
        g_lsa_graph_gen.fetch_add(1, std::memory_order_relaxed); // LSA turns dense
        if (llama_lsa_idx_trace()) {
            LLAMA_LOG_WARN("%s: [lsa-trace] restored cells are fragmented (dense until the stream is cleared)\n", __func__);
        }
    }
    });
}

void llama_lsa_idx_forget(const ggml_tensor * const * kcaches, size_t n) {
    llama_inklsa_forget(kcaches, n);
    // a K cache is being destroyed (context freed, e.g. the server's memory-fit dry runs): drop its index/mean entries
    // and free their device buffers. Without this, dead entries kept VRAM, could be picked by a restore of the same
    // name, and a later tensor at the same address would inherit them.
    g_lsa_graph_gen.fetch_add(1, std::memory_order_relaxed);
    if (kcaches == nullptr || n == 0) {
        return;
    }
    lsa_for_streams(-1, [&] {
    auto & s = lsa_idx();
    std::lock_guard<std::mutex> lock(s.mtx);
    size_t n_idx = 0, n_mean = 0;
    for (size_t i = 0; i < n; ++i) {
        auto ie = s.e.find(kcaches[i]);
        if (ie != s.e.end()) {
            if (ie->second.buf) { ggml_backend_buffer_free(ie->second.buf); }
            if (ie->second.ctx) { ggml_free(ie->second.ctx); }
            s.e.erase(ie);
            ++n_idx;
        }
        auto ip = lsa_picks().find(kcaches[i]);
        if (ip != lsa_picks().end()) {
            if (ip->second.buf) { ggml_backend_buffer_free(ip->second.buf); }
            if (ip->second.ctx) { ggml_free(ip->second.ctx); }
            lsa_picks().erase(ip);
        }
        auto im = lsa_means().find(kcaches[i]);
        if (im != lsa_means().end()) {
            if (im->second.buf) { ggml_backend_buffer_free(im->second.buf); }
            if (im->second.ctx) { ggml_free(im->second.ctx); }
            lsa_means().erase(im);
            ++n_mean;
        }
    }
    if (std::none_of(s.e.begin(), s.e.end(), [](const auto & it) { return it.second.psum != nullptr; })) {
        s.psum_seal = {};
    }
    if (llama_lsa_idx_trace() && (n_idx || n_mean)) {
        LLAMA_LOG_WARN("%s: [lsa-trace] forget: %zu index + %zu mean entries freed, %zu + %zu left\n", __func__,
                n_idx, n_mean, s.e.size(), lsa_means().size());
    }
    });
}

static const uint32_t LSA_IDX_STATE_MAGIC   = 0x4941534c; // "LSAI"
static const uint32_t LSA_IDX_STATE_VERSION = 2; // 2: per layer d_idx, n_head, ggml type; head-major rows (1: f16, n_head 1)
static const uint32_t LSA_IDX_STATE_VERSION_MEANS = 3; // 3 = 2 + LLAMA_LSA_COMP=2 block means and staging rings behind
                                                       // the layers; written only when compensation has valid means
static const uint32_t LSA_IDX_STATE_VERSION_MAP = 4; // flags + SHA256 of the loaded map before the layer header

namespace {
struct lsa_mean_save {
    std::string   name;
    ggml_tensor * km, * vm, * kr, * vr;
};
}

void llama_lsa_idx_state_write(llama_io_write_i & io, int64_t n_rows,
        const ggml_tensor * const * kcaches, size_t n_kcaches) {
    static const bool test_no_state = lsa_env_i64("LLAMA_LSA_IDX_TEST_NO_STATE", 0) != 0; // negative control only
    if (llama_lsa_cfg().mode == llama_lsa_config::OFF || !llama_lsa_cfg().idx_cache || n_rows <= 0 || test_no_state) {
        return;
    }
    std::unordered_set<const ggml_tensor *> filter;
    if (kcaches != nullptr && n_kcaches > 0) {
        filter.insert(kcaches, kcaches + n_kcaches);
    }
    std::vector<std::pair<std::string, ggml_tensor *>> valid;
    {
        auto & s = lsa_idx();
        std::lock_guard<std::mutex> lock(s.mtx);
        for (const auto & it : s.e) {
            if (!lsa_kcache_allowed(it.first, filter)) {
                continue;
            }
            const auto & en = it.second;
            if (en.t && en.built == en.gen && n_rows <= en.t->ne[1]) {
                valid.emplace_back(en.name, en.t);
            }
        }
    }
    if (llama_lsa_idx_trace()) {
        size_t n_all = 0;
        {
            auto & s = lsa_idx();
            std::lock_guard<std::mutex> lock(s.mtx);
            for (const auto & it : s.e) {
                if (lsa_kcache_allowed(it.first, filter)) {
                    ++n_all;
                }
            }
        }
        LLAMA_LOG_WARN("%s: [lsa-trace] save: %zu/%zu index layers valid at %lld rows\n", __func__, valid.size(), n_all,
                (long long) n_rows);
    }
    if (valid.empty()) {
        return; // nothing valid: no suffix, the restore leaves the layers dense
    }
    std::sort(valid.begin(), valid.end()); // same byte layout for the size pass and the write pass
    // SJ-KVaRN compensation: the block means cannot be rebuilt from the sealed records, so they travel with the state
    std::vector<lsa_mean_save> means;
    int64_t ring_n = 0;
    static const bool test_no_means = lsa_env_i64("LLAMA_LSA_COMP_TEST_NO_STATE", 0) != 0; // negative control only
    if (!test_no_means) {
        auto & s = lsa_idx();
        std::lock_guard<std::mutex> lock(s.mtx);
        for (const auto & it : lsa_means()) {
            if (!lsa_kcache_allowed(it.first, filter)) {
                continue;
            }
            const auto & en = it.second;
            // the ring must still hold the tail block [B*floor((n_rows-1)/B), n_rows); rows past n_rows are rejected
            // draft rows (seq_rm after verify) and count as stale after the restore
            const int64_t B = llama_lsa_cfg().block > 1 ? llama_lsa_cfg().block : 128;
            const bool tail_in_ring = en.kr && n_rows <= s.ring_hi &&
                    ((n_rows - 1)/B)*B >= std::max<int64_t>(s.ring_hi - en.kr->ne[1], s.ring_lo);
            if (en.km && en.kr && en.built == en.gen && tail_in_ring && (ring_n == 0 || en.kr->ne[1] == ring_n)) {
                ring_n = en.kr->ne[1];
                means.push_back({ en.name, en.km, en.vm, en.kr, en.vr });
            }
        }
    }
    std::sort(means.begin(), means.end(), [](const lsa_mean_save & a, const lsa_mean_save & b) { return a.name < b.name; });
    bool means_typed = false;
    for (const auto & m : means) {
        if (m.km->type != GGML_TYPE_F16 || m.vm->type != GGML_TYPE_F16 ||
                m.kr->type != GGML_TYPE_F16 || m.vr->type != GGML_TYPE_F16) {
            means_typed = true;
            break;
        }
    }
    const uint32_t version = LSA_IDX_STATE_VERSION_MAP;
    const uint32_t flags = (means.empty() ? 0u : 1u) | (means_typed ? 2u : 0u);
    const auto identity = lsa_map_identity();
    const uint32_t n = (uint32_t) valid.size();
    io.write(&LSA_IDX_STATE_MAGIC, sizeof(uint32_t));
    io.write(&version,             sizeof(uint32_t));
    io.write(&flags, sizeof(flags));
    io.write(identity.data(), identity.size());
    io.write(&n,      sizeof(n));
    io.write(&n_rows, sizeof(n_rows));
    for (const auto & v : valid) {
        ggml_tensor *  t      = v.second;
        const int64_t  d_idx  = t->ne[0];
        const int64_t  n_head = t->ne[2];
        const int32_t  type   = (int32_t) t->type;
        io.write_string(v.first);
        io.write(&d_idx,  sizeof(d_idx));
        io.write(&n_head, sizeof(n_head));
        io.write(&type,   sizeof(type));
        for (int64_t h = 0; h < n_head; ++h) {
            io.write_tensor(t, (size_t) h*t->nb[2], (size_t) n_rows*t->nb[1]);
        }
    }
    if (flags & 1) {
        const int64_t  B  = llama_lsa_cfg().block > 1 ? llama_lsa_cfg().block : 128;
        const uint32_t nm = (uint32_t) means.size();
        io.write(&nm,     sizeof(nm));
        io.write(&ring_n, sizeof(ring_n));
        io.write(&B,      sizeof(B));
        for (const auto & m : means) {
            const int64_t dk = m.km->ne[0], dv = m.vm->ne[0];
            const int64_t nb = std::min<int64_t>((n_rows + B - 1)/B, m.km->ne[1]); // the partial tail block too
            const int32_t mtype = (int32_t) m.km->type;
            GGML_ASSERT(m.vm->type == m.km->type && m.kr->type == m.km->type && m.vr->type == m.km->type);
            io.write_string(m.name);
            io.write(&dk, sizeof(dk));
            io.write(&dv, sizeof(dv));
            io.write(&nb, sizeof(nb));
            if (flags & 2) {
                io.write(&mtype, sizeof(mtype));
            }
            io.write_tensor(m.km, 0, (size_t) nb*m.km->nb[1]);
            io.write_tensor(m.vm, 0, (size_t) nb*m.vm->nb[1]);
            io.write_tensor(m.kr, 0, ggml_nbytes(m.kr)); // rows of the tail block that later ubatches re-read
            io.write_tensor(m.vr, 0, ggml_nbytes(m.vr));
        }
    }
}

// LLAMA_LSA_BLOCK_SUM: the summaries are not in the saved state; after a restore they are recomputed here from the
// restored index rows [0, n_rows) (whole blocks only; a partial tail block lies inside the always-kept window)
static void lsa_sum_from_host(const ggml_tensor * t, int64_t n_rows) {
    const auto & cfg = llama_lsa_cfg();
    ggml_tensor * smax = nullptr;
    ggml_tensor * smin = nullptr;
    ggml_tensor * psum = nullptr;
    int           pbits = 0;
    int           pfmt  = 0;
    {
        auto & s = lsa_idx();
        std::lock_guard<std::mutex> lock(s.mtx);
        for (auto & it : s.e) {
            if (it.second.t == t) {
                smax = it.second.smax;
                smin = it.second.smin;
                psum = it.second.psum;
                pbits = it.second.psum_bits;
                pfmt  = it.second.psum_fmt;
                if (psum) { // restored whole pages are complete: a later write into one re-emits it
                    s.psum_seal.on_restore(n_rows, cfg.block, psum->ne[1]);
                }
            }
        }
    }
    if (psum) { // LLAMA_LSA_PAGE_SUM: same pages and math as the graph writer, from the restored rows of any index type
        const int64_t B  = cfg.block;
        const int64_t nb = std::min<int64_t>(n_rows/B, psum->ne[1]);
        if (nb <= 0 || t->ne[2] != 1) {
            return;
        }
        std::vector<uint8_t>  rows((size_t) nb*B*t->nb[1]);
        std::vector<uint32_t> words((size_t) nb*psum->ne[0]);
        ggml_backend_tensor_get(t, rows.data(), 0, rows.size());
        for (int64_t b = 0; b < nb; ++b) {
            if (pfmt) {
                ggml_lsa_sub_build_ref(rows.data(), t->nb[1], (int) t->type, b, pfmt, words.data() + b*psum->ne[0]);
            } else {
                ggml_lsa_page_build_ref(rows.data(), t->nb[1], (int) t->type, t->ne[0], B, b, pbits, words.data() + b*psum->ne[0]);
            }
        }
        GGML_ASSERT(psum->nb[1] == (size_t) psum->ne[0]*sizeof(uint32_t));
        ggml_backend_tensor_set(psum, words.data(), 0, words.size()*sizeof(uint32_t));
        return;
    }
    if (!smax || !smin || t->type != GGML_TYPE_F16 || smax->ne[2] != t->ne[2]) {
        return; // summaries exist only for the f16 cache (IDX_Q8 is refused with BLOCK_SUM)
    }
    const int64_t d = t->ne[0], B = cfg.block;
    const int64_t nb = std::min<int64_t>(n_rows/B, smax->ne[1]);
    if (nb <= 0) {
        return;
    }
    std::vector<ggml_fp16_t> rows((size_t) nb*B*d), mx((size_t) nb*d), mn((size_t) nb*d);
    for (int64_t h = 0; h < t->ne[2]; ++h) { // one plane per KV head (1 for the shared cache)
    ggml_backend_tensor_get(t, rows.data(), (size_t) h*t->nb[2], rows.size()*sizeof(ggml_fp16_t));
    for (int64_t b = 0; b < nb; ++b) {
        for (int64_t c = 0; c < d; ++c) {
            float hi = -INFINITY, lo = INFINITY, s1 = 0.0f, s2 = 0.0f;
            for (int64_t r = 0; r < B; ++r) {
                const float x = ggml_fp16_to_fp32(rows[(size_t) (b*B + r)*d + c]);
                hi = std::max(hi, x);
                lo = std::min(lo, x);
                s1 += x;
                s2 += x*x;
            }
            if (cfg.block_sum_mode == 2) { // mean, variance (same order of operations as the graph: avg, avg of squares)
                const float mu = s1/(float) B;
                hi = mu;
                lo = std::max(0.0f, s2/(float) B - mu*mu);
            }
            mx[(size_t) b*d + c] = ggml_fp32_to_fp16(hi);
            mn[(size_t) b*d + c] = ggml_fp32_to_fp16(lo);
        }
    }
    ggml_backend_tensor_set(smax, mx.data(), (size_t) h*smax->nb[2], mx.size()*sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(smin, mn.data(), (size_t) h*smin->nb[2], mn.size()*sizeof(ggml_fp16_t));
    }
}

// version 3 tail: block means + staging rings per K cache tensor; a layer that does not match this process (LSA or
// compensation off, other -ub or block size) is skipped and its compensation stays off until a restart at position 0
static void lsa_means_state_read(llama_io_read_i & io, int64_t n_rows,
        const std::unordered_set<const ggml_tensor *> & filter, bool means_typed) {
    uint32_t nm = 0;
    int64_t  ring_n = 0, B = 0;
    io.read(&nm,     sizeof(nm));
    io.read(&ring_n, sizeof(ring_n));
    io.read(&B,      sizeof(B));
    if (nm > 4096 || ring_n <= 0 || ring_n > (1 << 20) || B <= 0 || B > 4096 || ring_n % B != 0) {
        throw std::runtime_error("corrupt LSA block-mean state header");
    }
    const auto & cfg = llama_lsa_cfg();
    const bool on = cfg.comp_fast && (cfg.block > 1 ? cfg.block : 128) == B;
    uint32_t n_ok = 0;
    std::vector<uint8_t> skip;
    for (uint32_t i = 0; i < nm; ++i) {
        std::string name;
        int64_t dk = 0, dv = 0, nb = 0;
        int32_t mtype = (int32_t) GGML_TYPE_F16;
        io.read_string(name);
        io.read(&dk, sizeof(dk));
        io.read(&dv, sizeof(dv));
        io.read(&nb, sizeof(nb));
        if (means_typed) {
            io.read(&mtype, sizeof(mtype));
        }
        if (dk <= 0 || dk > 65536 || dv <= 0 || dv > 65536 || nb <= 0 || nb > (n_rows + B - 1)/B ||
                (mtype != GGML_TYPE_F16 && mtype != GGML_TYPE_Q8_0) ||
                dk % ggml_blck_size((ggml_type) mtype) != 0 || dv % ggml_blck_size((ggml_type) mtype) != 0) {
            throw std::runtime_error("corrupt LSA block-mean state layer");
        }
        const size_t rk = ggml_row_size((ggml_type) mtype, dk);
        const size_t rv = ggml_row_size((ggml_type) mtype, dv);
        const size_t nbytes = (size_t) nb*(rk + rv) + (size_t) ring_n*(rk + rv);
        lsa_mean_entry * en = nullptr;
        if (on) {
            auto & s = lsa_idx();
            std::lock_guard<std::mutex> lock(s.mtx);
            // several contexts can hold a cache of the same name (MTP drafter, a fit dry run before the forget hook):
            // the K restore that just ran touched this process's live one last
            for (auto & it : lsa_means()) {
                if (!lsa_kcache_allowed(it.first, filter)) {
                    continue;
                }
                auto & e = it.second;
                if (e.km && e.kr && name == e.name && e.km->ne[0] == dk && e.vm->ne[0] == dv &&
                        e.km->type == (ggml_type) mtype && e.vm->type == (ggml_type) mtype &&
                        e.kr->type == (ggml_type) mtype && e.vr->type == (ggml_type) mtype &&
                        e.km->ne[1] >= nb && e.kr->ne[1] == ring_n && (!en || e.touch > en->touch)) {
                    en = &e;
                }
            }
        }
        if (en) {
            io.read_tensor(en->km, 0, (size_t) nb*en->km->nb[1]);
            io.read_tensor(en->vm, 0, (size_t) nb*en->vm->nb[1]);
            io.read_tensor(en->kr, 0, ggml_nbytes(en->kr));
            io.read_tensor(en->vr, 0, ggml_nbytes(en->vr));
            auto & s = lsa_idx();
            std::lock_guard<std::mutex> lock(s.mtx);
            en->built = en->gen; // the K restore already bumped this layer's generation
            s.ring_hi = n_rows;
            // the saved ring is only known good from the tail block on (the save rule; ring_lo is not in the state)
            s.ring_lo = ((n_rows - 1)/B)*B;
            ++n_ok;
        } else {
            for (size_t done = 0; done < nbytes; ) {
                const size_t c = std::min(nbytes - done, (size_t) 16 << 20);
                skip.resize(c);
                io.read(skip.data(), c);
                done += c;
            }
        }
    }
    LLAMA_LOG_INFO("%s: LSA block means restored for %u/%u layers (ring %lld rows)\n", __func__, n_ok, nm, (long long) ring_n);
    if (llama_lsa_idx_trace()) {
        LLAMA_LOG_WARN("%s: [lsa-trace] restore: means %u/%u layers (ring %lld rows)\n", __func__, n_ok, nm, (long long) ring_n);
    }
}

void llama_lsa_warn_restore_dense(const char * why, uint32_t n_ok, uint32_t n) {
    const auto & cfg = llama_lsa_cfg();
    if (cfg.mode == llama_lsa_config::OFF || !cfg.idx_cache) {
        return;
    }
    static std::atomic<uint32_t> n_warn{0};
    const uint32_t k = n_warn.fetch_add(1);
    if (k == 0) {
        LLAMA_LOG_WARN("%s: LSA stays OFF (dense attention) for this restored conversation: %s (index %u/%u layers); "
                "it turns on again when a prompt is processed from position 0. Further cases are not logged.\n",
                __func__, why, n_ok, n);
    }
}

void llama_lsa_idx_state_read(llama_io_read_i & io,
        const ggml_tensor * const * kcaches, size_t n_kcaches) {
    g_lsa_graph_gen.fetch_add(1, std::memory_order_relaxed);
    std::unordered_set<const ggml_tensor *> filter;
    if (kcaches != nullptr && n_kcaches > 0) {
        filter.insert(kcaches, kcaches + n_kcaches);
    }
    uint32_t magic = 0, version = 0, n = 0;
    int64_t  n_rows = 0;
    io.read(&magic, sizeof(magic));
    if (magic != LSA_IDX_STATE_MAGIC) {
        // not ours (e.g. a caller passed a longer buffer): leave the rest unread, as before this suffix existed
        LLAMA_LOG_WARN("%s: unknown bytes behind the recurrent state, ignored (LSA index cache not restored)\n", __func__);
        llama_lsa_warn_restore_dense("unknown bytes instead of the LSA index suffix", 0, 0);
        return;
    }
    io.read(&version, sizeof(version));
    if (version != 1 && version != LSA_IDX_STATE_VERSION && version != LSA_IDX_STATE_VERSION_MEANS &&
            version != LSA_IDX_STATE_VERSION_MAP) {
        throw std::runtime_error("unsupported LSA index cache state version");
    }
    const bool on = llama_lsa_cfg().mode != llama_lsa_config::OFF && llama_lsa_cfg().idx_cache;
    uint32_t flags = version == LSA_IDX_STATE_VERSION_MEANS ? 1 : 0;
    if (version == LSA_IDX_STATE_VERSION_MAP) {
        std::array<uint8_t, SHA256_DIGEST_SIZE> identity;
        io.read(&flags, sizeof(flags));
        io.read(identity.data(), identity.size());
        if ((flags & ~3u) || ((flags & 2u) && !(flags & 1u))) {
            throw std::runtime_error("corrupt LSA index cache state flags");
        }
        if (on && identity != lsa_map_identity()) {
            throw std::runtime_error("LSA prompt-cache map SHA256 mismatch; rebuild the prompt cache with the current map");
        }
    } else if (on) {
        throw std::runtime_error("LSA prompt cache has no map identity; rebuild the prompt cache with the current map");
    }
    io.read(&n, sizeof(n));
    io.read(&n_rows, sizeof(n_rows));
    if (n_rows <= 0 || n > 4096) {
        throw std::runtime_error("corrupt LSA index cache state header");
    }
    uint32_t n_ok = 0;
    std::vector<uint8_t> skip;
    for (uint32_t i = 0; i < n; ++i) {
        std::string name;
        int64_t d_idx = 0, n_head = 1;
        int32_t type  = GGML_TYPE_F16;
        io.read_string(name);
        io.read(&d_idx, sizeof(d_idx));
        if (version >= 2) {
            io.read(&n_head, sizeof(n_head));
            io.read(&type,   sizeof(type));
        }
        if (d_idx <= 0 || d_idx > 4096 || n_head <= 0 || n_head > 64 ||
                (type != GGML_TYPE_F16 && type != GGML_TYPE_Q8_0 && type != GGML_TYPE_Q4_0) || d_idx % ggml_blck_size((ggml_type) type) != 0) {
            throw std::runtime_error("corrupt LSA index cache state layer");
        }
        const size_t row_bytes = ggml_row_size((ggml_type) type, d_idx);
        const size_t nbytes    = (size_t) n_rows*row_bytes; // per head
        ggml_tensor * t = nullptr;
        if (on) {
            auto & s = lsa_idx();
            std::lock_guard<std::mutex> lock(s.mtx);
            // newest-touched entry of this name = the cache whose K restore just ran (see lsa_means_state_read)
            lsa_idx_entry * best = nullptr;
            for (auto & it : s.e) {
                if (!lsa_kcache_allowed(it.first, filter)) {
                    continue;
                }
                auto & en = it.second;
                if (en.t && en.name == name && en.t->ne[0] == d_idx && en.t->ne[1] >= n_rows && en.t->ne[2] == n_head &&
                        en.t->type == (ggml_type) type && (!best || en.touch > best->touch)) {
                    best = &en;
                }
            }
            if (best) {
                t = best->t;
                best->built = best->gen; // the K restore already bumped this layer's generation; it matches again
            }
        }
        if (t) {
            for (int64_t h = 0; h < n_head; ++h) {
                io.read_tensor(t, (size_t) h*t->nb[2], nbytes);
            }
            lsa_sum_from_host(t, n_rows);
            ++n_ok;
        } else {
            // unknown layer (other process, LSA off): skip the bytes, the layer stays dense. Host/file readers hold
            // tensor bytes inline; a device reader only restores states this process wrote, which always match.
            for (size_t done = 0; done < nbytes*n_head; ) {
                const size_t c = std::min(nbytes*n_head - done, (size_t) 16 << 20);
                skip.resize(c);
                io.read(skip.data(), c);
                done += c;
            }
        }
    }
    LLAMA_LOG_INFO("%s: LSA index cache restored for %u/%u layers (%lld rows)\n", __func__, n_ok, n, (long long) n_rows);
    if (on && n_ok < n) {
        llama_lsa_warn_restore_dense("saved index layers did not match this context", n_ok, n);
    }
    if (llama_lsa_idx_trace()) {
        LLAMA_LOG_WARN("%s: [lsa-trace] restore: index %u/%u layers (%lld rows), version %u\n", __func__, n_ok, n,
                (long long) n_rows, version);
    }
    if (flags & 1) {
        lsa_means_state_read(io, n_rows, filter, (flags & 2) != 0);
    }
}

void llama_lsa_set_q_cell(ggml_tensor * q_cell, const llama_ubatch * ubatch) {
    if (!q_cell || !q_cell->buffer) {
        return;
    }
    GGML_ASSERT(q_cell->type == GGML_TYPE_I64 && q_cell->ne[0] == (int64_t) ubatch->n_tokens);
    std::vector<int64_t> rows(ubatch->n_tokens);
    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        rows[i] = ubatch->pos[i];
    }
    ggml_backend_tensor_set(q_cell, rows.data(), 0, rows.size()*sizeof(int64_t));
}

int32_t llama_lsa_ubatch_seq(const llama_ubatch * ubatch) {
    if (!ubatch || !ubatch->seq_id || !ubatch->n_seq_id || ubatch->n_tokens == 0) {
        return -1;
    }
    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        if (ubatch->n_seq_id[i] != 1 || ubatch->seq_id[i][0] != ubatch->seq_id[0][0]) {
            return -1;
        }
    }
    return ubatch->seq_id[0][0];
}

void llama_lsa_seal_ids(const int64_t * rows, int64_t n, int64_t B, int64_t n_blocks, uint8_t * sealed, int32_t * blk) {
    std::vector<uint8_t> done(n_blocks, 0);
    for (int64_t i = 0; i < n; ++i) {
        const int64_t r = std::max<int64_t>(rows[i], 0);
        if (r/B < n_blocks && r % B == B - 1) {
            done[r/B] = 1;
        }
    }
    for (int64_t i = 0; i < n; ++i) {
        if (blk[i] >= 0 && blk[i] < n_blocks && !done[blk[i]] && !sealed[blk[i]]) {
            blk[i] = -1;
        }
    }
    for (int64_t p = 0; p < n_blocks; ++p) {
        sealed[p] |= done[p];
    }
}

void llama_lsa_seal_state::reset() {
    std::fill(sealed.begin(), sealed.end(), 0);
    holes.clear();
    rows_end = 0;
    fragmented = false;
}

void llama_lsa_seal_state::unseal() {
    std::fill(sealed.begin(), sealed.end(), 0);
}

void llama_lsa_seal_state::on_remove(const uint32_t * cells, size_t n, int64_t used_end, int64_t B, bool keep) {
    if (B <= 0) {
        return;
    }
    fragmented = fragmented || (keep && n > 0);
    used_end = std::max<int64_t>(used_end, 0);
    for (size_t i = 0; i < n; ++i) {
        const int64_t c = cells[i];
        const int64_t p = c/B;
        if (c >= used_end) {
            continue;
        }
        fragmented = true;
        auto & h = holes[p];
        if (h.empty()) {
            h.assign((size_t) B, 0);
        }
        h[(size_t) (c - p*B)] = 1;
        if (p < (int64_t) sealed.size()) {
            sealed[(size_t) p] = 1; // any write into it (a refill) re-emits it
        }
    }
    // the page holding the used end and every page after it are partial (inside the window) or empty: they publish
    // again when their last row is written, and their cells at or past the used end are free cells, not holes
    for (int64_t p = used_end/B; p < (int64_t) sealed.size(); ++p) {
        sealed[(size_t) p] = 0;
    }
    for (auto it = holes.lower_bound(used_end/B); it != holes.end(); ) {
        for (int64_t j = std::max<int64_t>(0, used_end - it->first*B); j < B; ++j) {
            it->second[(size_t) j] = 0;
        }
        if (std::find(it->second.begin(), it->second.end(), 1) == it->second.end()) {
            it = holes.erase(it);
        } else {
            ++it;
        }
    }
    rows_end = std::min(rows_end, used_end);
}

void llama_lsa_seal_state::on_rebuild(int64_t B, int64_t n_pages) {
    if (B <= 0 || n_pages <= 0) {
        return;
    }
    if ((int64_t) sealed.size() < n_pages) {
        sealed.resize((size_t) n_pages, 0);
    }
    const int64_t np = std::min(rows_end/B, n_pages);
    std::fill(sealed.begin(), sealed.begin() + np, 1);
}

void llama_lsa_seal_state::on_restore(int64_t n_rows, int64_t B, int64_t n_pages) {
    rows_end = std::max(rows_end, n_rows);
    on_rebuild(B, n_pages);
}

bool llama_lsa_seal_state::on_restore_cells(const int32_t * pos, int64_t n) {
    int64_t end = n;
    while (end > 0 && pos[end - 1] < 0) {
        --end;
    }
    bool frag = false;
    for (int64_t i = 0; i < end && !frag; ++i) {
        frag = pos[i] < 0 || (i > 0 && pos[i] < pos[i - 1]);
    }
    const bool was = fragmented;
    fragmented = fragmented || frag;
    return fragmented != was;
}

bool llama_lsa_elig_fused_ok(int shmode, int64_t T) {
    return shmode != 0 || T <= 1;
}

bool llama_lsa_seal_state::ids(const int64_t * rows, int64_t n, int64_t B, int64_t n_blocks, int32_t * blk) {
    const bool had = !holes.empty();
    if ((int64_t) sealed.size() < n_blocks) {
        sealed.resize((size_t) n_blocks, 0);
    }
    for (int64_t i = 0; i < n; ++i) {
        const int64_t r = std::max<int64_t>(rows[i], 0);
        rows_end = std::max(rows_end, r + 1);
        auto it = holes.find(r/B);
        if (it != holes.end()) {
            it->second[(size_t) (r % B)] = 0;
            if (std::find(it->second.begin(), it->second.end(), 1) == it->second.end()) {
                holes.erase(it); // its last hole is written now; the page is sealed, so this ubatch re-emits it
            }
        }
    }
    if (blk) {
        llama_lsa_seal_ids(rows, n, B, n_blocks, sealed.data(), blk);
    }
    return had != !holes.empty();
}

void llama_lsa_set_q_blk(ggml_tensor * q_blk, const ggml_tensor * rows_i64, int64_t n_blocks) {
    if (!q_blk || !q_blk->buffer || !rows_i64 || !rows_i64->buffer) {
        return;
    }
    const auto & cfg = llama_lsa_cfg();
    GGML_ASSERT(q_blk->type == GGML_TYPE_I32 && rows_i64->type == GGML_TYPE_I64 && q_blk->ne[0] == rows_i64->ne[0]);
    GGML_ASSERT(n_blocks > 0);
    const int64_t B = cfg.block > 1 ? cfg.block : 128; // LLAMA_LSA_COMP=2 without a block mode uses 128-cell blocks
    const int64_t n = q_blk->ne[0];
    const int64_t last = n_blocks - 1;
    std::vector<int64_t> rows(n);
    ggml_backend_tensor_get(rows_i64, rows.data(), 0, n*sizeof(int64_t));
    std::vector<int32_t> blk(n);
    for (int64_t i = 0; i < n; ++i) {
        blk[i] = (int32_t) std::min<int64_t>(std::max<int64_t>(rows[i], 0)/B, last);
    }
    // LLAMA_LSA_PAGE_SEAL=0 (default on, off with LLAMA_DEFAULTS=legacy): summarize every touched page
    static const bool seal_on = lsa_env_i64("LLAMA_LSA_PAGE_SEAL", ggml_defaults_legacy() ? 0 : 1) != 0;
    if (cfg.page_sum) {
        // write-on-seal: a page is summarized when this ubatch writes its last row (the writer runs after the whole
        // ubatch's index store) or when it was summarized before (rollback, cell reuse, restore). Other pages are
        // partial and lie in the always-kept window, so their summary is never read before they seal: id -1.
        // One state per stream: every layer's writer reads the same ids. Without write-on-seal every touched page is
        // written; the state still tracks the refilled holes and the written rows.
        const bool seal = cfg.window >= B && seal_on;
        auto & s = lsa_idx();
        std::lock_guard<std::mutex> lock(s.mtx);
        bool psum = false;
        for (const auto & it : s.e) {
            if (it.second.psum) {
                psum = true;
                break;
            }
        }
        // a refill clears holes but never the sticky fragmented flag, so the route does not change here
        if (psum && s.psum_seal.ids(rows.data(), n, B, n_blocks, seal ? blk.data() : nullptr) && llama_lsa_idx_trace()) {
            LLAMA_LOG_WARN("%s: [lsa-trace] page summaries %s\n", __func__,
                    s.psum_seal.has_holes() ? "hold removed cells" : "refilled (dense while fragmented)");
        }
    }
    ggml_backend_tensor_set(q_blk, blk.data(), 0, n*sizeof(int32_t));
}

void llama_lsa_set_mean_inputs(ggml_tensor * u_blk, ggml_tensor * u_rblk, ggml_tensor * q_ring, const ggml_tensor * rows_i64,
        int64_t n_blocks, int64_t n_ring, bool ring_rows, int32_t seq) {
    if (!u_blk || !u_blk->buffer || !rows_i64 || !rows_i64->buffer || n_blocks <= 0) {
        return;
    }
    const auto & cfg = llama_lsa_cfg();
    GGML_ASSERT(u_blk->type == GGML_TYPE_I32 && rows_i64->type == GGML_TYPE_I64);
    const int64_t B = cfg.block > 1 ? cfg.block : 128;
    const int64_t n = rows_i64->ne[0];
    std::vector<int64_t> rows(n);
    ggml_backend_tensor_get(rows_i64, rows.data(), 0, n*sizeof(int64_t));
    std::vector<int64_t> blks;
    for (int64_t r : rows) {
        const int64_t b = std::max<int64_t>(r, 0)/B;
        if (std::find(blks.begin(), blks.end(), b) == blks.end()) {
            blks.push_back(b);
        }
    }
    const int64_t n_u = u_blk->ne[0];
    GGML_ASSERT(!blks.empty());
    if ((int64_t) blks.size() > n_u) {
        // non-consecutive cells (plain cache with holes): refresh what fits, and let the next graph rebuild every block
        static std::atomic<int> warned{-1};
        if (llama_log_once(warned)) {
            LLAMA_LOG_WARN("%s: ubatch touches %zu blocks (> %lld); LSA block means rebuilt by the next graph\n", __func__,
                    blks.size(), (long long) n_u);
        }
        blks.resize(n_u);
        auto & s = lsa_idx();
        std::lock_guard<std::mutex> lock(s.mtx);
        bool was_on = false;
        for (auto & en : lsa_means()) {
            was_on = was_on || en.second.built != UINT64_MAX;
            en.second.built = UINT64_MAX;
        }
        if (was_on) {
            g_lsa_graph_gen.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (n_ring > 0) {
        // the refresh re-reads rows [block start of p0, p0) from the staging ring: after a rewind further back than
        // the ring reaches (server prefix reuse, seq_rm) or a gap, they are gone and that block's mean would be wrong
        // for good, so the means go invalid (compensation off until a restart at position 0 or a restore)
        const int64_t p0 = std::max<int64_t>(*std::min_element(rows.begin(), rows.end()), 0);
        const int64_t p1 = *std::max_element(rows.begin(), rows.end()) + 1;
        auto & s = lsa_idx();
        std::lock_guard<std::mutex> lock(s.mtx);
        // a rewind to a block start needs no ring row: the blocks below p0 keep their means (their rows did not
        // change) and every block from p0 on is gathered from rows decoded from here on. This is the server's
        // rollback to a context checkpoint (multi-turn prompt reuse), which sits at a batch start.
        const int64_t lo  = std::max<int64_t>(s.ring_hi - n_ring, s.ring_lo);
        const bool    far_rewind = (p0/B)*B < lo;
        if (p0 == 0) {
            s.ring_lo = 0;
        } else if (far_rewind && p0 % B == 0 && p0 <= s.ring_hi && seq >= 0 && seq == s.ring_seq) {
            // same sequence only: the means and the ring are one set per K cache tensor, shared by all its sequences
            s.ring_lo = p0; // ring rows for positions below p0 are stale from now on
        } else if (far_rewind || p0 > s.ring_hi) {
            bool was_on = false;
            for (auto & en : lsa_means()) {
                was_on = was_on || en.second.built != UINT64_MAX;
                en.second.built = UINT64_MAX;
            }
            if (was_on) { // once per loss, not once per process: a later sequence that loses it says so too
                g_lsa_graph_gen.fetch_add(1, std::memory_order_relaxed);
                LLAMA_LOG_WARN("%s: ubatch at position %lld is outside the LSA staging ring [%lld, %lld) and not at a "
                        "block start; compensation off until a sequence restarts at position 0\n", __func__, (long long) p0,
                        (long long) std::max<int64_t>(lo, 0), (long long) s.ring_hi);
            }
        } else {
            s.ring_lo = lo; // a rewind inside the ring lowers ring_hi, but the rows below lo stay overwritten
        }
        s.ring_hi  = p1;
        s.ring_seq = seq;
    }
    if (ring_rows && n_ring > 0) {
        // carry ring: the graph gathers each block row by row from [carry ring (n_ring rows) ; this ubatch's rows]
        std::vector<int32_t> ub(n_u), rr(n_u*B);
        std::unordered_map<int64_t, int64_t> at; // position -> ubatch row
        at.reserve(2*n);
        for (int64_t i = 0; i < n; ++i) {
            at[std::max<int64_t>(rows[i], 0)] = i;
        }
        for (int64_t i = 0; i < n_u; ++i) {
            const int64_t b = blks[std::min<int64_t>(i, (int64_t) blks.size() - 1)];
            ub[i] = (int32_t) std::min<int64_t>(b, n_blocks - 1);
            for (int64_t j = 0; j < B; ++j) {
                // rows before the ubatch come from the carry ring; rows past it are unwritten (stale, inside the window)
                const int64_t r  = b*B + j;
                const auto    it = at.find(r);
                rr[i*B + j] = (int32_t) (it != at.end() ? n_ring + it->second : r % n_ring);
            }
        }
        ggml_backend_tensor_set(u_blk, ub.data(), 0, n_u*sizeof(int32_t));
        if (u_rblk && u_rblk->buffer) {
            GGML_ASSERT(u_rblk->type == GGML_TYPE_I32 && u_rblk->ne[0] == n_u*B);
            ggml_backend_tensor_set(u_rblk, rr.data(), 0, rr.size()*sizeof(int32_t));
        }
        if (q_ring && q_ring->buffer) {
            const int64_t m = q_ring->ne[0];
            GGML_ASSERT(q_ring->type == GGML_TYPE_I64 && m == std::min<int64_t>(n, n_ring));
            std::vector<int64_t> qr(m);
            for (int64_t k = 0; k < m; ++k) {
                qr[k] = std::max<int64_t>(rows[n - m + k], 0) % n_ring;
            }
            ggml_backend_tensor_set(q_ring, qr.data(), 0, m*sizeof(int64_t));
        }
        return;
    }
    std::vector<int32_t> ub(n_u), ur(n_u);
    const int64_t n_rb = n_ring > 0 ? n_ring/B : 1;
    for (int64_t i = 0; i < n_u; ++i) {
        const int64_t b = blks[std::min<int64_t>(i, (int64_t) blks.size() - 1)];
        ub[i] = (int32_t) std::min<int64_t>(b, n_blocks - 1);
        ur[i] = (int32_t) (b % n_rb);
    }
    ggml_backend_tensor_set(u_blk, ub.data(), 0, n_u*sizeof(int32_t));
    if (u_rblk && u_rblk->buffer && n_ring > 0) {
        GGML_ASSERT(u_rblk->type == GGML_TYPE_I32 && u_rblk->ne[0] == n_u);
        ggml_backend_tensor_set(u_rblk, ur.data(), 0, n_u*sizeof(int32_t));
    }
    if (q_ring && q_ring->buffer && n_ring > 0) {
        GGML_ASSERT(q_ring->type == GGML_TYPE_I64 && q_ring->ne[0] == n);
        std::vector<int64_t> qr(n);
        for (int64_t i = 0; i < n; ++i) {
            qr[i] = std::max<int64_t>(rows[i], 0) % n_ring;
        }
        ggml_backend_tensor_set(q_ring, qr.data(), 0, n*sizeof(int64_t));
    }
}
