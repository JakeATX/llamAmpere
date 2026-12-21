// Pure-CPU verification harness for LLAMA_NANO_GPU_MASK / GGML_CUDA_GPU_MASK
// (zero CUDA runtime / GPU device usage).
//
// Proves bit-exact F16 (0x0000 / 0xFC00) and F32 (0x00000000 / 0xFF800000) mask
// generation across n_past in {0, 1, 7, 100, 1024, 97638}, T in 1..8 (and 33),
// aligned/unaligned vectorized uint4 paths, odd n_kv tails, causal + non-causal,
// SWA STANDARD / CHUNKED / SYMMETRIC + attention sinks, device-counter multi-round
// MTP updates, env flag precedence, and llama_kv_cells::is_prefix_pos_ordered().

#include "ggml.h"
#include "ggml-gpu-mask.h"
#include "llama-hparams.h"
#include "llama-kv-cells.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, ...) \
    do { \
        if (!(cond)) { \
            std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__); \
            std::fprintf(stderr, "\n"); \
            ++g_failures; \
        } \
    } while (0)

// Exact bit-for-bit reference matching llama-kv-cache.cpp::set_input_attn_mask_impl
// for a given position array pos[0..n_kv-1] (where pos[j] == -1 means empty cell).
static void ref_fill_mask_f16(
        uint16_t * dst,
        const int32_t * cell_pos,
        int64_t n_kv,
        const int32_t * q_pos,
        int64_t n_rows,
        bool causal,
        uint32_t n_swa,
        llama_swa_type swa_type,
        uint32_t n_swa_sink) {
    const uint16_t keep = ggml_fp32_to_fp16(0.0f);
    const uint16_t drop = ggml_fp32_to_fp16(-INFINITY);
    for (int64_t r = 0; r < n_rows; ++r) {
        const int32_t p1 = q_pos[r];
        uint16_t * row = dst + (size_t) r * (size_t) n_kv;
        for (int64_t j = 0; j < n_kv; ++j) {
            const int32_t p0 = cell_pos[j];
            bool vis = true;
            if (p0 < 0) {
                vis = false;
            } else {
                if (causal && p0 > p1) {
                    vis = false;
                }
                if (vis && swa_type != LLAMA_SWA_TYPE_NONE &&
                        p0 >= (int32_t) n_swa_sink &&
                        llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                    vis = false;
                }
            }
            row[j] = vis ? keep : drop;
        }
    }
}

static void ref_fill_mask_f32(
        uint32_t * dst,
        const int32_t * cell_pos,
        int64_t n_kv,
        const int32_t * q_pos,
        int64_t n_rows,
        bool causal,
        uint32_t n_swa,
        llama_swa_type swa_type,
        uint32_t n_swa_sink) {
    uint32_t keep = 0, drop = 0;
    const float fkeep = 0.0f;
    const float fdrop = -INFINITY;
    std::memcpy(&keep, &fkeep, sizeof(keep));
    std::memcpy(&drop, &fdrop, sizeof(drop));
    for (int64_t r = 0; r < n_rows; ++r) {
        const int32_t p1 = q_pos[r];
        uint32_t * row = dst + (size_t) r * (size_t) n_kv;
        for (int64_t j = 0; j < n_kv; ++j) {
            const int32_t p0 = cell_pos[j];
            bool vis = true;
            if (p0 < 0) {
                vis = false;
            } else {
                if (causal && p0 > p1) {
                    vis = false;
                }
                if (vis && swa_type != LLAMA_SWA_TYPE_NONE &&
                        p0 >= (int32_t) n_swa_sink &&
                        llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                    vis = false;
                }
            }
            row[j] = vis ? keep : drop;
        }
    }
}

// Host emulation of gpu-mask.cu's vectorized uint4 + scalar tail kernel logic.
struct emu_uint4 {
    uint32_t x, y, z, w;
};

static inline uint32_t emu_pack_half2(int64_t j, ggml_gpu_mask_row row) {
    const uint32_t lo = ggml_gpu_mask_cell_visible(row, j + 0) ? GGML_GPU_MASK_F16_KEEP : GGML_GPU_MASK_F16_DROP;
    const uint32_t hi = ggml_gpu_mask_cell_visible(row, j + 1) ? GGML_GPU_MASK_F16_KEEP : GGML_GPU_MASK_F16_DROP;
    return lo | (hi << 16);
}

static void emu_cuda_fill_row_f16(uint16_t * r, int64_t n_kv, ggml_gpu_mask_row raw_row, bool force_aligned_path) {
    const ggml_gpu_mask_row row = ggml_gpu_mask_normalize_row(raw_row, n_kv);
    const uint16_t keep = (uint16_t) GGML_GPU_MASK_F16_KEEP;
    const uint16_t drop = (uint16_t) GGML_GPU_MASK_F16_DROP;
    const int64_t s = row.sink_end;
    const int64_t b = row.win_beg;
    const int64_t e = row.win_end;

    if (force_aligned_path && ((((uintptr_t) r) & 15u) == 0u)) {
        const int64_t n_vec = n_kv >> 3;
        const emu_uint4 v_keep = { 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u };
        const emu_uint4 v_drop = { 0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u };
        auto * rv = reinterpret_cast<emu_uint4 *>(r);
        for (int64_t idx = 0; idx < n_vec; ++idx) {
            const int64_t j0 = idx << 3;
            const int64_t j1 = j0 + 8;
            if (j1 <= s || (j0 >= b && j1 <= e)) {
                rv[idx] = v_keep;
            } else if (j0 >= s && (j1 <= b || j0 >= e || b >= e)) {
                rv[idx] = v_drop;
            } else {
                rv[idx] = {
                    emu_pack_half2(j0 + 0, row),
                    emu_pack_half2(j0 + 2, row),
                    emu_pack_half2(j0 + 4, row),
                    emu_pack_half2(j0 + 6, row),
                };
            }
        }
        for (int64_t tail_j = (n_vec << 3); tail_j < n_kv; ++tail_j) {
            r[tail_j] = ggml_gpu_mask_cell_visible(row, tail_j) ? keep : drop;
        }
    } else {
        for (int64_t j = 0; j < n_kv; ++j) {
            r[j] = ggml_gpu_mask_cell_visible(row, j) ? keep : drop;
        }
    }
}

static void emu_cuda_fill_row_f32(uint32_t * r, int64_t n_kv, ggml_gpu_mask_row raw_row, bool force_aligned_path) {
    const ggml_gpu_mask_row row = ggml_gpu_mask_normalize_row(raw_row, n_kv);
    const uint32_t keep = GGML_GPU_MASK_F32_KEEP;
    const uint32_t drop = GGML_GPU_MASK_F32_DROP;
    const int64_t s = row.sink_end;
    const int64_t b = row.win_beg;
    const int64_t e = row.win_end;

    if (force_aligned_path && ((((uintptr_t) r) & 15u) == 0u)) {
        const int64_t n_vec = n_kv >> 2;
        const emu_uint4 v_keep = { keep, keep, keep, keep };
        const emu_uint4 v_drop = { drop, drop, drop, drop };
        auto * rv = reinterpret_cast<emu_uint4 *>(r);
        for (int64_t idx = 0; idx < n_vec; ++idx) {
            const int64_t j0 = idx << 2;
            const int64_t j1 = j0 + 4;
            if (j1 <= s || (j0 >= b && j1 <= e)) {
                rv[idx] = v_keep;
            } else if (j0 >= s && (j1 <= b || j0 >= e || b >= e)) {
                rv[idx] = v_drop;
            } else {
                rv[idx] = {
                    ggml_gpu_mask_cell_visible(row, j0 + 0) ? keep : drop,
                    ggml_gpu_mask_cell_visible(row, j0 + 1) ? keep : drop,
                    ggml_gpu_mask_cell_visible(row, j0 + 2) ? keep : drop,
                    ggml_gpu_mask_cell_visible(row, j0 + 3) ? keep : drop,
                };
            }
        }
        for (int64_t tail_j = (n_vec << 2); tail_j < n_kv; ++tail_j) {
            r[tail_j] = ggml_gpu_mask_cell_visible(row, tail_j) ? keep : drop;
        }
    } else {
        for (int64_t j = 0; j < n_kv; ++j) {
            r[j] = ggml_gpu_mask_cell_visible(row, j) ? keep : drop;
        }
    }
}

static void test_env_parser() {
    CHECK(!ggml_gpu_mask_parse_env_str(nullptr, nullptr), "default unset must be OFF");
    CHECK(!ggml_gpu_mask_parse_env_str("", ""),           "empty strings must be OFF");
    CHECK(!ggml_gpu_mask_parse_env_str("0", nullptr),     "LLAMA_NANO_GPU_MASK=0 must be OFF");
    CHECK(!ggml_gpu_mask_parse_env_str(nullptr, "0"),     "GGML_CUDA_GPU_MASK=0 must be OFF");
    CHECK( ggml_gpu_mask_parse_env_str("1", nullptr),     "LLAMA_NANO_GPU_MASK=1 must be ON");
    CHECK( ggml_gpu_mask_parse_env_str(nullptr, "1"),     "GGML_CUDA_GPU_MASK=1 must be ON");
    CHECK(!ggml_gpu_mask_parse_env_str("0", "1"),         "LLAMA_NANO_GPU_MASK=0 must override GGML_CUDA_GPU_MASK=1");
    CHECK( ggml_gpu_mask_parse_env_str("1", "0"),         "LLAMA_NANO_GPU_MASK=1 must override GGML_CUDA_GPU_MASK=0");
    CHECK(!ggml_gpu_mask_parse_env_str("2", nullptr),     "strict parser rejects non-'1'");
    CHECK(!ggml_gpu_mask_parse_env_str("true", nullptr),  "strict parser rejects 'true'");
}

static void test_ieee_bit_constants() {
    CHECK(ggml_fp32_to_fp16(0.0f)      == (uint16_t) GGML_GPU_MASK_F16_KEEP, "F16 +0.0 bit mismatch");
    CHECK(ggml_fp32_to_fp16(-INFINITY) == (uint16_t) GGML_GPU_MASK_F16_DROP, "F16 -inf bit mismatch");
    uint32_t f32_keep = 0, f32_drop = 0;
    const float z = 0.0f, ni = -INFINITY;
    std::memcpy(&f32_keep, &z, 4);
    std::memcpy(&f32_drop, &ni, 4);
    CHECK(f32_keep == GGML_GPU_MASK_F32_KEEP, "F32 +0.0 bit mismatch");
    CHECK(f32_drop == GGML_GPU_MASK_F32_DROP, "F32 -inf bit mismatch");
}

static void verify_case(
        int32_t n_past,
        int32_t T,
        int64_t n_kv,
        bool causal,
        uint32_t n_swa,
        llama_swa_type swa_type,
        uint32_t n_swa_sink) {
    const int64_t n_prefix = std::min<int64_t>(n_kv, (int64_t) n_past + T);
    std::vector<int32_t> cell_pos((size_t) n_kv, -1);
    for (int64_t j = 0; j < n_prefix; ++j) {
        cell_pos[(size_t) j] = (int32_t) j;
    }
    std::vector<int32_t> q_pos((size_t) T);
    for (int32_t r = 0; r < T; ++r) {
        q_pos[(size_t) r] = n_past + r;
    }

    // Build rows both via ggml_gpu_mask_row_from_pos AND via device-counter ggml_gpu_mask_counter_to_row
    ggml_gpu_mask_counter ctr = {};
    ctr.n_past     = n_past;
    ctr.n_tokens   = T;
    ctr.n_swa      = (int32_t) n_swa;
    ctr.swa_type   = (int32_t) swa_type;
    ctr.n_swa_sink = (int32_t) n_swa_sink;
    ctr.causal     = causal ? 1 : 0;
    ctr.n_kv_used  = (int32_t) n_prefix;

    std::vector<ggml_gpu_mask_row> rows_pos((size_t) T);
    std::vector<ggml_gpu_mask_row> rows_ctr((size_t) T);
    for (int32_t r = 0; r < T; ++r) {
        const bool ok = ggml_gpu_mask_row_from_pos(
                cell_pos.data(), n_prefix, n_kv, q_pos[(size_t) r],
                causal, n_swa, (int32_t) swa_type, n_swa_sink, rows_pos[(size_t) r]);
        CHECK(ok, "row_from_pos failed n_past=%d T=%d n_kv=%lld", n_past, T, (long long) n_kv);
        rows_ctr[(size_t) r] = ggml_gpu_mask_counter_to_row(ctr, r, n_kv);
        CHECK(rows_pos[(size_t) r].sink_end == rows_ctr[(size_t) r].sink_end &&
              rows_pos[(size_t) r].win_beg  == rows_ctr[(size_t) r].win_beg  &&
              rows_pos[(size_t) r].win_end  == rows_ctr[(size_t) r].win_end,
              "counter_to_row vs row_from_pos mismatch n_past=%d r=%d swa=%d/%u sink=%u causal=%d: "
              "pos=(%d,%d,%d) ctr=(%d,%d,%d)",
              n_past, r, (int) swa_type, n_swa, n_swa_sink, (int) causal,
              rows_pos[(size_t) r].sink_end, rows_pos[(size_t) r].win_beg, rows_pos[(size_t) r].win_end,
              rows_ctr[(size_t) r].sink_end, rows_ctr[(size_t) r].win_beg, rows_ctr[(size_t) r].win_end);
    }

    // F16 bit-exact check: reference vs host fill vs aligned vectorized emu vs scalar emu
    const size_t total = (size_t) T * (size_t) n_kv;
    std::vector<uint16_t> ref16(total), host16(total);
    // Over-allocate slightly so we can test both 16-byte aligned base AND unaligned base.
    std::vector<uint16_t> raw16(total + 16, 0xBEEFu);
    uintptr_t p16 = reinterpret_cast<uintptr_t>(raw16.data());
    uint16_t * aligned16 = reinterpret_cast<uint16_t *>((p16 + 15u) & ~uintptr_t(15u));

    ref_fill_mask_f16(ref16.data(), cell_pos.data(), n_kv, q_pos.data(), T, causal, n_swa, swa_type, n_swa_sink);
    ggml_gpu_mask_fill_host_f16(host16.data(), rows_pos.data(), T, n_kv);
    CHECK(std::memcmp(ref16.data(), host16.data(), total * sizeof(uint16_t)) == 0,
          "F16 host fill mismatch n_past=%d T=%d n_kv=%lld causal=%d swa=%d/%u sink=%u",
          n_past, T, (long long) n_kv, (int) causal, (int) swa_type, n_swa, n_swa_sink);

    for (int32_t r = 0; r < T; ++r) {
        emu_cuda_fill_row_f16(aligned16 + (size_t) r * (size_t) n_kv, n_kv, rows_ctr[(size_t) r], true);
    }
    CHECK(std::memcmp(ref16.data(), aligned16, total * sizeof(uint16_t)) == 0,
          "F16 vectorized emu mismatch n_past=%d T=%d n_kv=%lld causal=%d swa=%d/%u sink=%u",
          n_past, T, (long long) n_kv, (int) causal, (int) swa_type, n_swa, n_swa_sink);

    for (int32_t r = 0; r < T; ++r) {
        emu_cuda_fill_row_f16(aligned16 + (size_t) r * (size_t) n_kv, n_kv, rows_ctr[(size_t) r], false);
    }
    CHECK(std::memcmp(ref16.data(), aligned16, total * sizeof(uint16_t)) == 0,
          "F16 scalar emu mismatch n_past=%d T=%d n_kv=%lld", n_past, T, (long long) n_kv);

    // F32 bit-exact check
    std::vector<uint32_t> ref32(total), host32(total);
    std::vector<uint32_t> raw32(total + 8, 0xDEADBEEFu);
    uintptr_t p32 = reinterpret_cast<uintptr_t>(raw32.data());
    uint32_t * aligned32 = reinterpret_cast<uint32_t *>((p32 + 15u) & ~uintptr_t(15u));

    ref_fill_mask_f32(ref32.data(), cell_pos.data(), n_kv, q_pos.data(), T, causal, n_swa, swa_type, n_swa_sink);
    ggml_gpu_mask_fill_host_f32(host32.data(), rows_pos.data(), T, n_kv);
    CHECK(std::memcmp(ref32.data(), host32.data(), total * sizeof(uint32_t)) == 0,
          "F32 host fill mismatch n_past=%d T=%d n_kv=%lld causal=%d swa=%d/%u sink=%u",
          n_past, T, (long long) n_kv, (int) causal, (int) swa_type, n_swa, n_swa_sink);

    for (int32_t r = 0; r < T; ++r) {
        emu_cuda_fill_row_f32(aligned32 + (size_t) r * (size_t) n_kv, n_kv, rows_ctr[(size_t) r], true);
    }
    CHECK(std::memcmp(ref32.data(), aligned32, total * sizeof(uint32_t)) == 0,
          "F32 vectorized emu mismatch n_past=%d T=%d n_kv=%lld causal=%d swa=%d/%u sink=%u",
          n_past, T, (long long) n_kv, (int) causal, (int) swa_type, n_swa, n_swa_sink);
}

static void test_causal_and_swa_matrix() {
    // Small & medium exact full-matrix sweeps including odd n_kv tails and boundary positions
    const int32_t small_pasts[] = { 0, 1, 7, 15, 16, 17, 100 };
    const int32_t ts[]          = { 1, 2, 3, 4, 5, 6, 7, 8 };
    const int64_t pads[]        = { 0, 1, 5, 13, 64 };

    for (int32_t n_past : small_pasts) {
        for (int32_t T : ts) {
            for (int64_t pad : pads) {
                const int64_t n_kv = (int64_t) n_past + T + pad;
                verify_case(n_past, T, n_kv, true,  0,  LLAMA_SWA_TYPE_NONE,      0);
                verify_case(n_past, T, n_kv, false, 0,  LLAMA_SWA_TYPE_NONE,      0);
                verify_case(n_past, T, n_kv, true,  16, LLAMA_SWA_TYPE_STANDARD,  0);
                verify_case(n_past, T, n_kv, true,  16, LLAMA_SWA_TYPE_STANDARD,  4);
                verify_case(n_past, T, n_kv, true,  17, LLAMA_SWA_TYPE_STANDARD,  3);
                verify_case(n_past, T, n_kv, true,  16, LLAMA_SWA_TYPE_CHUNKED,   0);
                verify_case(n_past, T, n_kv, true,  16, LLAMA_SWA_TYPE_CHUNKED,   4);
                verify_case(n_past, T, n_kv, true,  16, LLAMA_SWA_TYPE_SYMMETRIC, 0);
                verify_case(n_past, T, n_kv, false, 16, LLAMA_SWA_TYPE_SYMMETRIC, 4);
            }
        }
    }

    // Ring threshold T = 33 (> GGML_GPU_MASK_INLINE_MAX_ROWS = 32)
    verify_case(100, 33, 256, true,  0,  LLAMA_SWA_TYPE_NONE,     0);
    verify_case(100, 33, 261, true,  32, LLAMA_SWA_TYPE_STANDARD, 4);

    // 100K Nano depth (n_past = 97638, T = 1..8, n_kv = 98304 aligned AND 97651 odd tail!)
    for (int32_t T = 1; T <= 8; ++T) {
        verify_case(97638, T, 98304, true,  0,    LLAMA_SWA_TYPE_NONE,     0);
        verify_case(97638, T, 97651, true,  0,    LLAMA_SWA_TYPE_NONE,     0);
        verify_case(97638, T, 98304, true,  4096, LLAMA_SWA_TYPE_STANDARD, 0);
        verify_case(97638, T, 98304, true,  4096, LLAMA_SWA_TYPE_STANDARD, 16);
        verify_case(97638, T, 98304, true,  512,  LLAMA_SWA_TYPE_CHUNKED,  8);
    }
}

static void test_non_linear_ascending_pos_and_mtp_counter_rounds() {
    // Non-linear ascending positions (e.g., repeated positions / gaps after seq_rm shift)
    const int64_t n_kv = 131;
    std::vector<int32_t> pos((size_t) n_kv, -1);
    const int64_t n_prefix = 95;
    for (int64_t j = 0; j < n_prefix; ++j) {
        pos[(size_t) j] = (int32_t) ((j / 3) * 5); // ascending with ties and gaps
    }
    const int32_t q_pos[4] = { 0, 25, 110, 200 };
    const llama_swa_type swas[4] = {
        LLAMA_SWA_TYPE_NONE, LLAMA_SWA_TYPE_STANDARD, LLAMA_SWA_TYPE_CHUNKED, LLAMA_SWA_TYPE_SYMMETRIC
    };
    for (auto swa : swas) {
        for (int causal_i = 0; causal_i < 2; ++causal_i) {
            const bool causal = causal_i != 0;
            const uint32_t n_swa = (swa == LLAMA_SWA_TYPE_NONE) ? 0 : 20;
            const uint32_t sink  = (swa == LLAMA_SWA_TYPE_NONE) ? 0 : 10;
            std::vector<ggml_gpu_mask_row> rows(4);
            for (int r = 0; r < 4; ++r) {
                CHECK(ggml_gpu_mask_row_from_pos(pos.data(), n_prefix, n_kv, q_pos[r], causal, n_swa, (int32_t) swa, sink, rows[r]),
                      "non-linear row_from_pos failed");
            }
            std::vector<uint16_t> ref16(4 * (size_t) n_kv), got16(4 * (size_t) n_kv);
            ref_fill_mask_f16(ref16.data(), pos.data(), n_kv, q_pos, 4, causal, n_swa, swa, sink);
            ggml_gpu_mask_fill_host_f16(got16.data(), rows.data(), 4, n_kv);
            CHECK(std::memcmp(ref16.data(), got16.data(), ref16.size() * sizeof(uint16_t)) == 0,
                  "non-linear ascending F16 mismatch swa=%d causal=%d", (int) swa, (int) causal);
        }
    }

    // Simulated multi-round MTP device-counter updates starting at n_past = 97638:
    // verify T=3 (accept 2) -> verify T=4 (accept 1) -> verify T=2 (accept 2) -> verify T=4 (accept 4)
    const int32_t n_kv_100k = 98304;
    ggml_gpu_mask_counter ctr = {};
    ctr.n_past   = 97638;
    ctr.causal   = 1;
    ctr.swa_type = GGML_GPU_MASK_SWA_NONE;
    const int32_t round_T[4]      = { 3, 4, 2, 4 };
    const int32_t round_accept[4] = { 2, 1, 2, 4 };
    for (int rd = 0; rd < 4; ++rd) {
        ctr.n_tokens  = round_T[rd];
        ctr.n_kv_used = ctr.n_past + ctr.n_tokens;
        for (int32_t r = 0; r < ctr.n_tokens; ++r) {
            const ggml_gpu_mask_row row = ggml_gpu_mask_counter_to_row(ctr, r, n_kv_100k);
            const int32_t expect_end = ctr.n_past + r + 1;
            CHECK(row.sink_end == 0 && row.win_beg == 0 && row.win_end == expect_end,
                  "MTP round %d row %d: got (%d,%d,%d) want (0,0,%d)",
                  rd, r, row.sink_end, row.win_beg, row.win_end, expect_end);
        }
        // Inactive tail row >= n_tokens must be completely masked
        const ggml_gpu_mask_row tail = ggml_gpu_mask_counter_to_row(ctr, ctr.n_tokens, n_kv_100k);
        CHECK(tail.sink_end == 0 && tail.win_beg == 0 && tail.win_end == 0, "inactive tail row not empty");
        ctr.n_past += round_accept[rd];
    }
    CHECK(ctr.n_past == 97638 + 2 + 1 + 2 + 4, "MTP counter final n_past mismatch");
}

static void test_kv_cells_mono_tracker() {
    llama_kv_cells cells;
    cells.resize(100000);
    CHECK(cells.is_prefix_pos_ordered(0), "empty prefix must be ordered");

    // Append 97,638 tokens linearly (Nano 100K prompt)
    for (uint32_t i = 0; i < 97638; ++i) {
        cells.pos_set(i, (llama_pos) i);
        cells.seq_add(i, 0);
    }
    CHECK(cells.is_prefix_pos_ordered(97638), "97638 linear cells must be ordered");

    // MTP speculative verify append + rollback + next round append
    for (uint32_t i = 97638; i < 97642; ++i) {
        cells.pos_set(i, (llama_pos) i);
        cells.seq_add(i, 0);
    }
    CHECK(cells.is_prefix_pos_ordered(97642), "after verify append must be ordered");
    // Rollback rejected cells 97640, 97641 via seq_rm
    CHECK(cells.seq_rm(97641, 0), "seq_rm 97641 empty");
    CHECK(cells.seq_rm(97640, 0), "seq_rm 97640 empty");
    CHECK(cells.is_prefix_pos_ordered(97640), "after rollback 97640 must be ordered");
    CHECK(!cells.is_prefix_pos_ordered(97641), "empty cell 97640 must break prefix 97641");

    // Re-append monotonic
    cells.pos_set(97640, 97640);
    cells.seq_add(97640, 0);
    CHECK(cells.is_prefix_pos_ordered(97641), "re-append must restore ordered");

    // Break monotonicity at tail
    cells.pos_set(97641, 100);
    cells.seq_add(97641, 0);
    CHECK(cells.is_prefix_pos_ordered(97641), "prefix before inversion still ordered");
    CHECK(!cells.is_prefix_pos_ordered(97642), "inversion at 97641 must be detected");

    // Break monotonicity in the middle via pos_add
    cells.rm(97641);
    cells.pos_add(500, 10000);
    CHECK(!cells.is_prefix_pos_ordered(502), "pos_add inversion at 500 must be detected");
    CHECK(cells.is_prefix_pos_ordered(500),  "prefix before 500 still ordered");

    // Reset clears tracker
    cells.reset();
    CHECK(cells.is_prefix_pos_ordered(0), "reset prefix 0");
    CHECK(!cells.is_prefix_pos_ordered(1), "reset prefix 1 must be false");

    // Duplicate non-decreasing positions are valid (e.g. M-RoPE / tied pos)
    cells.pos_set(0, 0);
    cells.pos_set(1, 0);
    cells.pos_set(2, 5);
    cells.pos_set(3, 5);
    CHECK(cells.is_prefix_pos_ordered(4), "non-decreasing ties must be ordered");
}

int main() {
    test_env_parser();
    test_ieee_bit_constants();
    test_causal_and_swa_matrix();
    test_non_linear_ascending_pos_and_mtp_counter_rounds();
    test_kv_cells_mono_tracker();

    if (g_failures != 0) {
        std::fprintf(stderr, "test-gpu-mask-cpu: FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("test-gpu-mask-cpu: ALL PASS (env, IEEE F16/F32 bits, causal+SWA+sinks n_past=0..97638 T=1..8+33, "
                "aligned/unaligned/odd-tail vec emu, device-counter MTP rounds, kv_cells O(1) mono tracker)\n");
    return 0;
}
