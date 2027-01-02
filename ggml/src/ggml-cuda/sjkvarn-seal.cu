#include "sjkvarn-seal.cuh"
#include "amp-sj-seal.cuh"
#include "sjkvarn-seal-keep.cuh"
#include "kv-tier-buf.cuh"
#include "qsa-resident.cuh"
#include "turbo-quant.cuh"
#include "sjkvarn-lowbits.cuh"
#include "../ggml-sjkvarn.h"

#include <atomic>
#include <mutex>

// Pack gathers device bytes into coalesced host stores; unpack reads full host sectors before device scatter.
static __global__ void sj_kvarn_strip_master_copy(uint8_t * master, size_t master_records, uint8_t * canonical,
        size_t n_records, const int32_t * record_ids, sj_kvarn_lowbits::strip_master_layout l, bool pack) {
    for (size_t i = blockIdx.x; i < n_records; i += gridDim.x) {
        const int32_t record = record_ids[i];
        if (record < 0 || size_t(record) >= master_records) {
            __trap();
            return;
        }
        uint8_t * out = master + size_t(record)*size_t(l.bytes);
        uint8_t * in = canonical + i*size_t(l.canonical_bytes);
        for (int q = threadIdx.x; q < l.bytes/16; q += blockDim.x) {
            uint4 value;
            uint8_t * bytes = reinterpret_cast<uint8_t *>(&value);
            if (pack) {
                for (int b = 0; b < 16; ++b) {
                    const int from = sj_kvarn_lowbits::strip_master_source_byte(l, q*16 + b);
                    bytes[b] = from < 0 ? 0 : in[from];
                }
                reinterpret_cast<uint4 *>(out)[q] = value;
            } else {
                value = reinterpret_cast<const uint4 *>(out)[q];
                for (int b = 0; b < 16; ++b) {
                    const int from = sj_kvarn_lowbits::strip_master_source_byte(l, q*16 + b);
                    // History is duplicated; only its unique payload byte may write the canonical result.
                    if (from >= 0 && sj_kvarn_lowbits::strip_master_byte(l, from) == q*16 + b) in[from] = bytes[b];
                }
            }
        }
    }
}

bool ggml_cuda_sj_kvarn_strip_master_copy(ggml_backend_cuda_context & ctx, void * master, size_t master_records,
        void * canonical, size_t n_records, const int32_t * record_ids, int bits_k, int bits_v, bool pack) {
    sj_kvarn_lowbits::strip_master_layout l;
    size_t logical, physical;
    if (!sj_kvarn_lowbits::make_strip_master_layout(bits_k, bits_v, l) || n_records > master_records ||
        master_records > size_t(INT32_MAX) ||
        !sj_kvarn_lowbits::strip_master_records_size(l, master_records, logical, physical)) return false;
    if (!n_records) return true;
    if (!master || !canonical || !record_ids || reinterpret_cast<uintptr_t>(master)%16 ||
        reinterpret_cast<uintptr_t>(canonical)%16 || reinterpret_cast<uintptr_t>(record_ids)%alignof(int32_t)) return false;
    const unsigned blocks = unsigned(n_records < 65535 ? n_records : 65535);
    sj_kvarn_strip_master_copy<<<blocks, 128, 0, ctx.stream()>>>(static_cast<uint8_t *>(master), master_records,
        static_cast<uint8_t *>(canonical), n_records, record_ids, l, pack);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static __global__ void sj_kvarn_strip_master_stage(const uint8_t * master, size_t master_records, uint8_t * stage,
        size_t n_records, const int32_t * record_ids, const uint8_t * masks, sj_kvarn_lowbits::strip_master_layout l) {
    for (size_t i = blockIdx.x; i < n_records; i += gridDim.x) {
        const int32_t record = record_ids[i];
        if (record < 0 || size_t(record) >= master_records) {
            __trap();
            return;
        }
        const uint8_t * src = master + size_t(record)*size_t(l.bytes);
        uint8_t * dst = stage + i*size_t(l.bytes);
        const uint8_t wanted = masks[i];
        for (int q = threadIdx.x; q < 1536/16; q += blockDim.x) {
            reinterpret_cast<uint4 *>(dst)[q] = reinterpret_cast<const uint4 *>(src)[q];
        }
        int rank = 0;
        for (int s = 0; s < 8; ++s) {
            if (!(wanted & (1u << s))) continue;
            const uint4 * in = reinterpret_cast<const uint4 *>(src + 1536 + s*l.strip_bytes);
            uint4 * out = reinterpret_cast<uint4 *>(dst + 1536 + rank++*l.strip_bytes);
            for (int q = threadIdx.x; q < l.strip_bytes/16; q += blockDim.x) out[q] = in[q];
        }
    }
}

bool ggml_cuda_sj_kvarn_strip_master_stage(ggml_backend_cuda_context & ctx, const void * master, size_t master_records,
        void * stage, size_t stage_capacity, size_t n_records, const int32_t * record_ids, const uint8_t * masks,
        int bits_k, int bits_v) {
    sj_kvarn_lowbits::strip_master_layout l;
    size_t logical, physical;
    if (!sj_kvarn_lowbits::make_strip_master_layout(bits_k, bits_v, l) || master_records > size_t(INT32_MAX) ||
        !sj_kvarn_lowbits::strip_master_records_size(l, master_records, logical, physical) ||
        n_records > SIZE_MAX/size_t(l.bytes) || stage_capacity < n_records*size_t(l.bytes)) return false;
    if (!n_records) return true;
    if (!master_records || !master || !stage || !record_ids || !masks || reinterpret_cast<uintptr_t>(master)%16 ||
        reinterpret_cast<uintptr_t>(stage)%16 || reinterpret_cast<uintptr_t>(record_ids)%alignof(int32_t)) return false;
    const unsigned blocks = unsigned(n_records < 65535 ? n_records : 65535);
    sj_kvarn_strip_master_stage<<<blocks, 128, 0, ctx.stream()>>>(static_cast<const uint8_t *>(master), master_records,
        static_cast<uint8_t *>(stage), n_records, record_ids, masks, l);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// One tile per (record, K/V): tile_index = 2*record + is_V. The fp16 tile lives in shared memory
// token-major ([G][D], exactly the source rows); the balanced value cur(r, c) = M(r, c) / s_col[c] / s_row[r]
// is recomputed on the fly with IEEE division. K tiles use rows = channels (r = d, c = t), V tiles rows =
// tokens (r = t, c = d), so for both the per-row quantities (lo, step -> scale/zero) index the row and the
// column scale is the remaining metadata vector (Ktok / Vch). Reductions follow the SJKVARN_RED_LANES contract
// of ggml-sjkvarn.h: 8 consecutive lanes own contiguous chunks, sequential double sums, xor butterfly.

#define SJKVARN_SEAL_THREADS 256
#define SJKVARN_SEAL_MAX_DIM 256
#define SJKVARN_SEAL_WIDE_DEFAULT 512

// trellis-coded 4-bit body (body type GGML_TYPE_I16, ggml-sjkvarn.h "sjkvarn4t"): warp-parallel Viterbi, one warp per
// (channel tile, fragment lane) sequence of G/2 values. Lane owns windows w = lane + 32*i (i < NWIN/32), i.e. states
// lane + 32*(i % SPL) and new nibble j = i / SPL; the next state of window w is w >> 4 = (lane >> 4) + 2*i.
namespace sj_kvarn_tr = ggml_sj_kvarn::trellis;
static_assert(sj_kvarn_tr::L >= 9 && sj_kvarn_tr::L <= 10, "CUDA trellis sealer supports window lengths 9..10");
#define SJKVARN_TR_WPL  (sj_kvarn_tr::NWIN/32)   // windows per lane
#define SJKVARN_TR_SPL  (sj_kvarn_tr::NSTATE/32) // states per lane
#define SJKVARN_TR_NVAL 64                     // values per sequence = G/2, G <= 128
#define SJKVARN_TR_ARGW (SJKVARN_TR_NVAL*sj_kvarn_tr::NSTATE/8)
static __device__ uint16_t sj_kvarn_seal_cb_k[sj_kvarn_tr::NWIN] = SJKVARN_CB_K_INIT;
static __device__ uint16_t sj_kvarn_seal_cb_v[sj_kvarn_tr::NWIN] = SJKVARN_CB_V_INIT;

// 3-bit trellis body (ggml-sjkvarn.h "sjkvarn3t"): warp-parallel Viterbi over one SEQ-channel sequence of a token row.
// Lane owns windows w = lane + 32*i (i < NWIN/32 = 16): state lane + 32*(i % 2), new code j = i / 2, next state
// w >> 3 = (lane >> 3) + 4*i. The traceback packs the 3-bit codes into the SEQ*3/32 words of the sequence.
namespace sj_kvarn_tr3 = ggml_sj_kvarn::trellis3;
#define SJKVARN_TR3_WPL   (sj_kvarn_tr3::NWIN/32)              // 16 windows per lane
#define SJKVARN_TR3_SPL   (sj_kvarn_tr3::NSTATE/32)            // 2 states per lane
#define SJKVARN_TR3_NVAL  (sj_kvarn_tr3::SEQ)                  // 128 values per sequence
#define SJKVARN_TR3_ARGW  (SJKVARN_TR3_NVAL*sj_kvarn_tr3::NSTATE/8) // 1024 words per warp (global scratch, p.tr3_arg)
#define SJKVARN_TR3_WORDS (sj_kvarn_tr3::SEQ*sj_kvarn_tr3::BITS/32)  // 12 payload words per sequence
static __device__ uint16_t sj_kvarn_seal_cb3_k[sj_kvarn_tr3::NWIN] = SJKVARN_CB3_TRAINED_K_INIT; // built-in trained (ggml-sjkvarn-cb-lowbits.h), overridden by the env copy below
static __device__ uint16_t sj_kvarn_seal_cb3_v[sj_kvarn_tr3::NWIN] = SJKVARN_CB3_TRAINED_V_INIT;
// 2-bit trellis body (ggml-sjkvarn.h "sjkvarn2t"): the same warp layout at 256 windows (8 per lane), 4 branches, L = 8
namespace sj_kvarn_tr2 = ggml_sj_kvarn::trellis2;
static __device__ uint16_t sj_kvarn_seal_cb2_k[sj_kvarn_tr2::NWIN] = SJKVARN_CB2_TRAINED_K_INIT;
static __device__ uint16_t sj_kvarn_seal_cb2_v[sj_kvarn_tr2::NWIN] = SJKVARN_CB2_TRAINED_V_INIT;
// 4-bit token-axis trellis (ggml-sjkvarn.h "trellis4", explicit GGML_SJKVARN_TRELLIS_TOKENS=1 only): 1024 windows (32 per lane), 16 branches
namespace sj_kvarn_tr4 = ggml_sj_kvarn::trellis4;
static __device__ uint16_t sj_kvarn_seal_cb4_k[sj_kvarn_tr4::NWIN] = SJKVARN_CB4_TOK_K_INIT;
static __device__ uint16_t sj_kvarn_seal_cb4_v[sj_kvarn_tr4::NWIN] = SJKVARN_CB4_TOK_V_INIT;

struct sj_kvarn_trellis_cb_registry {
    std::vector<std::pair<const void *, const void *>> syms;
    std::vector<std::pair<const void *, const void *>> syms3;
    std::vector<std::pair<const void *, const void *>> syms2;
    std::vector<std::pair<const void *, const void *>> syms4;
    std::vector<const void *> tok;
    std::atomic<bool> done[GGML_CUDA_MAX_DEVICES]{};
    std::mutex mtx;
};
static sj_kvarn_trellis_cb_registry & sj_kvarn_trellis_cb_reg() {
    static sj_kvarn_trellis_cb_registry r;
    return r;
}
void ggml_cuda_sj_kvarn_trellis_cb_register(const void * sym_k, const void * sym_v) {
    sj_kvarn_trellis_cb_reg().syms.push_back({sym_k, sym_v});
}
void ggml_cuda_sj_kvarn_trellis_cb3_register(const void * sym_k, const void * sym_v) {
    sj_kvarn_trellis_cb_reg().syms3.push_back({sym_k, sym_v});
}
void ggml_cuda_sj_kvarn_trellis_cb2_register(const void * sym_k, const void * sym_v) {
    sj_kvarn_trellis_cb_reg().syms2.push_back({sym_k, sym_v});
}
void ggml_cuda_sj_kvarn_trellis_cb4_register(const void * sym_k, const void * sym_v) {
    sj_kvarn_trellis_cb_reg().syms4.push_back({sym_k, sym_v});
}
void ggml_cuda_sj_kvarn_trellis_tok_register(const void * sym) {
    sj_kvarn_trellis_cb_reg().tok.push_back(sym);
}
// Graph-capture-safe upload to a registered __device__ symbol pointer.
// Synchronous cudaMemcpyToSymbol fails with cudaErrorStreamCaptureImplicit (906) even under Relaxed capture.
static cudaError_t sj_kvarn_capture_safe_memcpy_to_symbol(const void * symbol, const void * src, size_t count) {
    if (count == 0) {
        return cudaSuccess;
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(CUDART_VERSION) && (CUDART_VERSION >= 10010)
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    cudaError_t err = cudaThreadExchangeStreamCaptureMode(&mode);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        return err;
    }
    struct capture_mode_restore {
        cudaStreamCaptureMode saved;
        ~capture_mode_restore() {
            cudaStreamCaptureMode cur = saved;
            (void) cudaThreadExchangeStreamCaptureMode(&cur);
        }
    } restore_guard{mode};

    cudaStream_t side_stream = nullptr;
    err = cudaStreamCreateWithFlags(&side_stream, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        return err;
    }

    err = cudaMemcpyToSymbolAsync(symbol, src, count, 0, cudaMemcpyHostToDevice, side_stream);
    if (err == cudaSuccess) {
        err = cudaStreamSynchronize(side_stream);
    }
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
    }
    const cudaError_t destroy_err = cudaStreamDestroy(side_stream);
    if (destroy_err != cudaSuccess) {
        (void) cudaGetLastError();
    }
    return err != cudaSuccess ? err : destroy_err;
#else
    return cudaMemcpyToSymbol(symbol, src, count, 0, cudaMemcpyHostToDevice);
#endif
}
static int sj_kvarn_trellis_cb_copy(const std::vector<std::pair<const void *, const void *>> & syms, const uint16_t * hk, const uint16_t * hv, size_t nwin) {
    int n_ok = 0;
    for (const auto & s : syms) {
        // a translation unit whose device code dropped its unreferenced copy has no symbol: skip only cudaErrorInvalidSymbol
        const cudaError_t ek = sj_kvarn_capture_safe_memcpy_to_symbol(s.first,  hk, nwin*sizeof(uint16_t));
        if (ek == cudaErrorInvalidSymbol) {
            (void) cudaGetLastError();
            continue;
        }
        CUDA_CHECK(ek);
        const cudaError_t ev = sj_kvarn_capture_safe_memcpy_to_symbol(s.second, hv, nwin*sizeof(uint16_t));
        if (ev == cudaErrorInvalidSymbol) {
            (void) cudaGetLastError();
            continue;
        }
        CUDA_CHECK(ev);
        ++n_ok;
    }
    return n_ok;
}
void ggml_cuda_sj_kvarn_trellis_cb_init() {
    sj_kvarn_trellis_cb_registry & r = sj_kvarn_trellis_cb_reg();
    const int id = ggml_cuda_get_device();
    GGML_ASSERT(id >= 0 && id < GGML_CUDA_MAX_DEVICES);
    if (r.done[id].load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> lock(r.mtx);
    if (r.done[id].load(std::memory_order_relaxed)) {
        return;
    }
    if (getenv("GGML_SJKVARN_TRELLIS_CB") != nullptr) {
        const int n_ok = sj_kvarn_trellis_cb_copy(r.syms, ggml_sj_kvarn::trellis::cb(false), ggml_sj_kvarn::trellis::cb(true), sj_kvarn_tr::NWIN);
        GGML_LOG_INFO("%s: trellis codebook override copied to %d of %zu device symbol pairs (device %d)\n", __func__, n_ok, r.syms.size(), id);
    }
    // the device tables start as the channel-axis built-ins; the token axis (default) and env overrides copy the host tables
    if (getenv("GGML_SJKVARN_TRELLIS_CB3") != nullptr || ggml_sj_kvarn::trellis3::tokens()) {
        const int n_ok = sj_kvarn_trellis_cb_copy(r.syms3, ggml_sj_kvarn::trellis3::cb(false), ggml_sj_kvarn::trellis3::cb(true), sj_kvarn_tr3::NWIN);
        GGML_LOG_INFO("%s: trellis3 host codebook copied to %d of %zu device symbol pairs (device %d)\n", __func__, n_ok, r.syms3.size(), id);
        // the seal encodes with the host tables: a failed copy would decode with the other axis' codebook (silent mismatch)
        GGML_ASSERT(r.syms3.empty() || n_ok > 0);
    }
    // token-axis flags for the decoders (fattn_sj_kvarn_trtok): bit 0 = low-bit (3/2-bit) token axis (default on,
    // GGML_SJKVARN_TRELLIS_TOKENS=0 clears it), bit 1 = the opt-in 4/4 trellis4 body (explicit GGML_SJKVARN_TRELLIS_TOKENS=1)
    if (ggml_sj_kvarn::trellis3::tokens() || ggml_sj_kvarn::trellis3::tokens4()) {
        const int flags = (ggml_sj_kvarn::trellis3::tokens() ? 1 : 0) | (ggml_sj_kvarn::trellis3::tokens4() ? 2 : 0);
        int n_ok = 0;
        for (const void * s : r.tok) {
            const cudaError_t et = sj_kvarn_capture_safe_memcpy_to_symbol(s, &flags, sizeof(flags));
            if (et == cudaErrorInvalidSymbol) {
                (void) cudaGetLastError();
                continue;
            }
            CUDA_CHECK(et);
            ++n_ok;
        }
        GGML_LOG_INFO("%s: trellis token-traversal flags %d set in %d of %zu decoder symbols (device %d)\n", __func__, flags, n_ok, r.tok.size(), id);
        GGML_ASSERT(r.tok.empty() || n_ok > 0); // the seal uses the token axis: the decoders must see the flag
    }
    if (getenv("GGML_SJKVARN_TRELLIS_CB2") != nullptr || ggml_sj_kvarn::trellis3::tokens()) {
        const int n_ok = sj_kvarn_trellis_cb_copy(r.syms2, ggml_sj_kvarn::trellis2::cb(false), ggml_sj_kvarn::trellis2::cb(true), sj_kvarn_tr2::NWIN);
        GGML_LOG_INFO("%s: trellis2 host codebook copied to %d of %zu device symbol pairs (device %d)\n", __func__, n_ok, r.syms2.size(), id);
        GGML_ASSERT(r.syms2.empty() || n_ok > 0);
    }
    if (getenv("GGML_SJKVARN_TRELLIS_CB4") != nullptr || ggml_sj_kvarn::trellis3::tokens4()) {
        const int n_ok = sj_kvarn_trellis_cb_copy(r.syms4, ggml_sj_kvarn::trellis4::cb(false), ggml_sj_kvarn::trellis4::cb(true), sj_kvarn_tr4::NWIN);
        GGML_LOG_INFO("%s: trellis4 (token axis) host codebook copied to %d of %zu device symbol pairs (device %d)\n", __func__, n_ok, r.syms4.size(), id);
        GGML_ASSERT(r.syms4.empty() || n_ok > 0);
    }
    r.done[id].store(true, std::memory_order_release);
}
struct sj_kvarn_seal_cb_registrar {
    sj_kvarn_seal_cb_registrar() {
        ggml_cuda_sj_kvarn_trellis_cb_register((const void *) sj_kvarn_seal_cb_k, (const void *) sj_kvarn_seal_cb_v);
        ggml_cuda_sj_kvarn_trellis_cb3_register((const void *) sj_kvarn_seal_cb3_k, (const void *) sj_kvarn_seal_cb3_v);
        ggml_cuda_sj_kvarn_trellis_cb2_register((const void *) sj_kvarn_seal_cb2_k, (const void *) sj_kvarn_seal_cb2_v);
        ggml_cuda_sj_kvarn_trellis_cb4_register((const void *) sj_kvarn_seal_cb4_k, (const void *) sj_kvarn_seal_cb4_v);
    }
};
static sj_kvarn_seal_cb_registrar sj_kvarn_seal_cb_registrar_instance;

struct sj_kvarn_seal_params {
    int D, G, iters, hkv;
    int trellis;
    int refit;           // trellis3 per-row affine refit mode (ggml_sj_kvarn::trellis3::refit_mode)
    float clip_k, clip_v; // GGML_SJKVARN_SCALAR_CLIP (1 = off)
    int trtok;           // token-axis bits: 1 = low-bit trellis along tokens (trellis3::tokens, default), 2 = 4/4 trellis4 (tokens4, opt-in)
    uint32_t * tr3_arg;  // trellis3 Viterbi back-pointers, global scratch: [block][warp][SJKVARN_TR3_ARGW] (static + tile smem leave no room)
    int bits_k, bits_v;
    int type_k, type_v;
    size_t rec_bytes;
    size_t k_payload, v_payload, k_scale, k_zero, k_tok, v_ch, v_scale, v_zero;
    size_t k_nb1, v_nb1; // bytes per token row of the sources
    int n_groups_max;    // > 0: descriptor-driven (dynamic) seal
    bool compact_output;
    int source_rows;
    size_t master_records, desc_entries;
};

static __device__ int sj_kvarn_strip_seal_location(const int32_t * desc, const sj_kvarn_seal_params & p,
        int local, int & row, int & record) {
    const bool paged = desc[GGML_SJKVARN_DESC_TABLE] != 0;
    return sj_kvarn_lowbits::strip_master_seal_location(desc[GGML_SJKVARN_DESC_S], desc[GGML_SJKVARN_DESC_CAP],
        desc[GGML_SJKVARN_DESC_B], desc[GGML_SJKVARN_DESC_B_OLD], p.source_rows, p.n_groups_max,
        paged ? desc + GGML_SJKVARN_DESC_N_ENTRIES : nullptr, p.desc_entries - GGML_SJKVARN_DESC_N_ENTRIES,
        p.master_records, p.hkv, local, row, record);
}

static __global__ void sj_kvarn_strip_pack_sealed(uint8_t * master, const uint8_t * scratch,
        const int32_t * desc, sj_kvarn_seal_params p, sj_kvarn_lowbits::strip_master_layout l) {
    const int local = blockIdx.x;
    int row, record;
    const int active = sj_kvarn_strip_seal_location(desc, p, local, row, record);
    if (active < 0) { __trap(); return; }
    if (!active) return;
    const uint8_t * src = scratch + size_t(local)*size_t(l.canonical_bytes);
    uint4 * dst = reinterpret_cast<uint4 *>(master + size_t(record)*size_t(l.bytes));
    for (int q = threadIdx.x; q < l.bytes/16; q += blockDim.x) {
        uint4 value;
        uint8_t * bytes = reinterpret_cast<uint8_t *>(&value);
        for (int b = 0; b < 16; ++b) {
            const int from = sj_kvarn_lowbits::strip_master_source_byte(l, q*16 + b);
            bytes[b] = from < 0 ? 0 : src[from];
        }
        dst[q] = value;
    }
}

static __device__ __forceinline__ float sj_kvarn_cur(const half * tile, const float * s_row, const float * s_col,
                                                  const int r, const int c, const int sr, const int sc) {
    const float m = __half2float(tile[r*sr + c*sc]);
    return __fdiv_rn(__fdiv_rn(m, s_col[c]), s_row[r]);
}

// one balancing pass over n_vec vectors of n = CHUNK*SJKVARN_RED_LANES elements; vector index is the column
// (col_pass) or the row of the tile; updates log_s[vec] and s_out[vec] (the vector's own scale only)
template <int CHUNK, bool col_pass, int NT>
static __device__ __forceinline__ void sj_kvarn_std_pass(const half * tile, float * s_row, float * s_col,
                                                      double * log_s, float * s_out, double * m2_buf,
                                                      const int n_vec, const int sr, const int sc) {
    constexpr int n = CHUNK*SJKVARN_RED_LANES;
    for (int task = threadIdx.x; task < n_vec*SJKVARN_RED_LANES; task += NT) {
        const int vec  = task / SJKVARN_RED_LANES;
        const int lane = task % SJKVARN_RED_LANES;
        float vals[CHUNK];
#pragma unroll
        for (int i = 0; i < CHUNK; ++i) {
            const int idx = lane*CHUNK + i;
            vals[i] = col_pass ? sj_kvarn_cur(tile, s_row, s_col, idx, vec, sr, sc)
                               : sj_kvarn_cur(tile, s_row, s_col, vec, idx, sr, sc);
        }
        double acc = 0.0;
#pragma unroll
        for (int i = 0; i < CHUNK; ++i) {
            acc += (double) vals[i];
        }
#pragma unroll
        for (int w = 1; w < SJKVARN_RED_LANES; w <<= 1) {
            acc += __shfl_xor_sync(0xFFFFFFFF, acc, w, 32);
        }
        const double mean = acc / (double) n;
        double m2 = 0.0;
#pragma unroll
        for (int i = 0; i < CHUNK; ++i) {
            const double d = (double) vals[i] - mean;
            m2 = fma(d, d, m2);
        }
#pragma unroll
        for (int w = 1; w < SJKVARN_RED_LANES; w <<= 1) {
            m2 += __shfl_xor_sync(0xFFFFFFFF, m2, w, 32);
        }
        if (lane == 0) {
            m2_buf[vec] = m2;
        }
    }
    // [SEAL08] the per-vector FP64 tail (sqrt, log, exp) runs one vector per lane after the reductions instead of
    // on 1 lane in 8 inside them: same operations on the same m2, so the same bits, at 1/8 of the FP64 warp issues.
    // No vector of this pass reads another vector's scale, so publishing them after the loop changes nothing.
    __syncthreads();
    for (int vec = threadIdx.x; vec < n_vec; vec += NT) {
        float sd = (float) sqrt(m2_buf[vec] / (double) (n - 1));
        sd = fminf(fmaxf(sd, 1e-3f), 1e3f);
        double ls = log_s[vec] + log((double) sd);
        ls = fmin(fmax(ls, -0.3), 10.0);
        log_s[vec] = ls;
        s_out[vec] = (float) exp(ls);
    }
}

template <bool col_pass, int NT>
static __device__ __forceinline__ void sj_kvarn_std_pass_n(const half * tile, float * s_row, float * s_col,
                                                        double * log_s, float * s_out, double * m2_buf,
                                                        const int n_vec, const int n, const int sr, const int sc) {
    switch (n) {
        case  32: sj_kvarn_std_pass< 4, col_pass, NT>(tile, s_row, s_col, log_s, s_out, m2_buf, n_vec, sr, sc); break;
        case  64: sj_kvarn_std_pass< 8, col_pass, NT>(tile, s_row, s_col, log_s, s_out, m2_buf, n_vec, sr, sc); break;
        case 128: sj_kvarn_std_pass<16, col_pass, NT>(tile, s_row, s_col, log_s, s_out, m2_buf, n_vec, sr, sc); break;
        case 256: sj_kvarn_std_pass<32, col_pass, NT>(tile, s_row, s_col, log_s, s_out, m2_buf, n_vec, sr, sc); break;
        case 512: sj_kvarn_std_pass<64, col_pass, NT>(tile, s_row, s_col, log_s, s_out, m2_buf, n_vec, sr, sc); break;
        default: break; // rejected by supports_op
    }
}

// inverse of ggml_sj_kvarn::code_bit for 4-bit fragment order: (word, nibble) -> (token, channel) of a G x D tile
static __device__ __forceinline__ void sj_kvarn_frag_pos(const int word, const int nib, const bool is_V, const int D,
                                                      int & t, int & d) {
    const int lane = word & 31;
    const int tile = (word >> 5) % (D/16);
    const int s    = (word >> 5) / (D/16);
    const int l = nib & 3, e = nib >> 2;
    // A-fragment (tile<16,8,half2>) register l of a lane: row (l%2)*8 + lane/4, half2 column (l/2)*4 + lane%4
    const int row = (l & 1)*8 + (lane >> 2);
    const int col = 2*((l >> 1)*4 + (lane & 3)) + e;
    if (!is_V) {
        t = s*16 + row; d = tile*16 + col;
    } else {
        d = tile*16 + row; t = s*16 + col;
    }
}

static __device__ __forceinline__ uint32_t sj_kvarn_rtn(const float x, const float lo, const float step, const float qmaxf) {
    float r = rintf(__fdiv_rn(__fsub_rn(x, lo), step));
    r = fmaxf(r, 0.0f);
    r = fminf(r, qmaxf);
    return (uint32_t) r;
}

// Arithmetic contract shared with ggml_sj_kvarn::trellis_encode (records bit-identical to the CPU reference):
// y = (cur - lo)/step, d = y - cb[w], e = d*d, cost = e + M[w >> 4], all IEEE without contraction; strict < over
// ascending j per state; start state 0, no termination.
static __device__ void sj_kvarn_trellis_phase_b(const half * tile, const float * s_row, const float * s_col,
                                             const float * q_lo, const float * q_step, const int sr, const int sc,
                                             const bool is_V, const int D, const int G, uint32_t * dst32,
                                             float * ys, float * M, uint32_t * arg) {
    using namespace sj_kvarn_tr;
    constexpr int WPL = SJKVARN_TR_WPL, SPL = SJKVARN_TR_SPL;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    constexpr int nwarps = SJKVARN_SEAL_THREADS/32;
    const int ntiles_c = D/16, nstrips = G/16, n = G/2;
    const uint16_t * cb = is_V ? sj_kvarn_seal_cb_v : sj_kvarn_seal_cb_k;
    float cbf[WPL];
#pragma unroll
    for (int i = 0; i < WPL; ++i) {
        cbf[i] = __half2float(__ushort_as_half(cb[lane + 32*i]));
    }
    for (int seq = warp; seq < ntiles_c*32; seq += nwarps) {
        const int c = seq >> 5, fl = seq & 31;
        for (int i = lane; i < n; i += 32) {
            const int word = ((i >> 3)*ntiles_c + c)*32 + fl;
            int t, d;
            sj_kvarn_frag_pos(word, i & 7, is_V, D, t, d);
            const int r = is_V ? t : d, col = is_V ? d : t;
            ys[i] = __fdiv_rn(__fsub_rn(sj_kvarn_cur(tile, s_row, s_col, r, col, sr, sc), q_lo[r]), q_step[r]);
        }
        for (int s = lane; s < NSTATE; s += 32) M[s] = 0.0f;
        __syncwarp();
        for (int i = n - 1; i >= 0; --i) {
            const float y = ys[i];
            float best[SPL]; int bj[SPL];
#pragma unroll
            for (int k = 0; k < SPL; ++k) { best[k] = INFINITY; bj[k] = 0; }
#pragma unroll
            for (int w = 0; w < WPL; ++w) {
                const float d   = __fsub_rn(y, cbf[w]);
                const float e   = __fmul_rn(d, d);
                const float cst = __fadd_rn(e, M[(lane >> 4) + 2*w]);
                const int k = w % SPL;
                if (cst < best[k]) { best[k] = cst; bj[k] = w / SPL; }
            }
            __syncwarp();
#pragma unroll
            for (int k = 0; k < SPL; ++k) {
                M[lane + 32*k] = best[k];
                uint32_t v = (uint32_t) bj[k] << (4*(lane & 7));
                v |= __shfl_xor_sync(0xFFFFFFFF, v, 1, 32);
                v |= __shfl_xor_sync(0xFFFFFFFF, v, 2, 32);
                v |= __shfl_xor_sync(0xFFFFFFFF, v, 4, 32);
                if ((lane & 7) == 0) {
                    arg[(i*NSTATE + lane + 32*k) >> 3] = v;
                }
            }
            __syncwarp();
        }
        uint32_t word = 0;
        int s = 0;
        for (int i = 0; i < n; ++i) {
            const int j = (arg[(i*NSTATE + s) >> 3] >> (4*(s & 7))) & 15;
            if ((i >> 3) == lane) {
                word |= (uint32_t) j << (4*(i & 7));
            }
            s = (s + NSTATE*j) >> 4;
        }
        if (lane < nstrips) {
            dst32[(lane*ntiles_c + c)*32 + fl] = word;
        }
        __syncwarp();
    }
}

// Arithmetic contract shared with ggml_sj_kvarn::trellis_lb_encode<BITS> (records bit-identical to the CPU reference).
// BITS = 3: 16 windows per lane, next state (lane >> 3) + 4*w; BITS = 2: 8 windows per lane, next state (lane >> 2) + 8*w.
template<int BITS>
static __device__ void sj_kvarn_trellis_lb_phase_b(const half * tile, const float * s_row, const float * s_col,
                                                const float * q_lo, const float * q_step, const int sr, const int sc,
                                                const bool is_V, const int D, const int G, uint32_t * dst32,
                                                float * ys, float * M, uint32_t * arg, const bool tok) {
    static_assert(BITS >= 2 && BITS <= 4, "low-bit trellis sealer (4 = token-axis trellis4)");
    constexpr int NSTATE = sj_kvarn_tr3::NSTATE, SEQ = sj_kvarn_tr3::SEQ;
    constexpr int WPL = (1 << (6 + BITS))/32, SPL = SJKVARN_TR3_SPL, n = SJKVARN_TR3_NVAL, WORDS = SEQ*BITS/32;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    constexpr int nwarps = SJKVARN_SEAL_THREADS/32;
    const int nseq_row = D/SEQ;
    const uint16_t * cb = BITS == 4 ? (is_V ? sj_kvarn_seal_cb4_v : sj_kvarn_seal_cb4_k) : BITS == 3 ? (is_V ? sj_kvarn_seal_cb3_v : sj_kvarn_seal_cb3_k) : (is_V ? sj_kvarn_seal_cb2_v : sj_kvarn_seal_cb2_k);
    float cbf[WPL];
#pragma unroll
    for (int i = 0; i < WPL; ++i) {
        cbf[i] = __half2float(__ushort_as_half(cb[lane + 32*i]));
    }
    // tok (GGML_SJKVARN_TRELLIS_TOKENS): one sequence per channel along its G == SEQ tokens, channel-major payload
    for (int seq = warp; seq < (tok ? D : G*nseq_row); seq += nwarps) {
        const int t = seq / nseq_row, h = seq % nseq_row;
        for (int i = lane; i < n; i += 32) {
            const int d = tok ? seq : h*SEQ + i;
            const int tt = tok ? i : t;
            const int r = is_V ? tt : d, c = is_V ? d : tt;
            ys[i] = __fdiv_rn(__fsub_rn(sj_kvarn_cur(tile, s_row, s_col, r, c, sr, sc), q_lo[r]), q_step[r]);
        }
        for (int s = lane; s < NSTATE; s += 32) M[s] = 0.0f;
        __syncwarp();
        for (int i = n - 1; i >= 0; --i) {
            const float y = ys[i];
            float best[SPL]; int bj[SPL];
#pragma unroll
            for (int k = 0; k < SPL; ++k) { best[k] = INFINITY; bj[k] = 0; }
#pragma unroll
            for (int w = 0; w < WPL; ++w) {
                const float d   = __fsub_rn(y, cbf[w]);
                const float e   = __fmul_rn(d, d);
                const float cst = __fadd_rn(e, M[(lane >> BITS) + (32 >> BITS)*w]);
                const int k = w % SPL;
                if (cst < best[k]) { best[k] = cst; bj[k] = w / SPL; }
            }
            __syncwarp();
#pragma unroll
            for (int k = 0; k < SPL; ++k) {
                M[lane + 32*k] = best[k];
                uint32_t v = (uint32_t) bj[k] << (4*(lane & 7));
                v |= __shfl_xor_sync(0xFFFFFFFF, v, 1, 32);
                v |= __shfl_xor_sync(0xFFFFFFFF, v, 2, 32);
                v |= __shfl_xor_sync(0xFFFFFFFF, v, 4, 32);
                if ((lane & 7) == 0) {
                    arg[(i*NSTATE + lane + 32*k) >> 3] = v;
                }
            }
            __syncwarp();
        }
        uint32_t word = 0;
        int s = 0;
        for (int i = 0; i < n; ++i) {
            const int j = (arg[(i*NSTATE + s) >> 3] >> (4*(s & 7))) & 15;
            const int b = BITS*i - 32*lane;
            if (b > -BITS && b < 32) {
                word |= b >= 0 ? ((uint32_t) j << b) : ((uint32_t) j >> -b);
            }
            s = (s + NSTATE*j) >> BITS;
        }
        if (lane < WORDS) {
            dst32[(tok ? (size_t) seq*G : (size_t) t*D + (size_t) h*SEQ)*BITS/32 + lane] = word;
        }
        __syncwarp();
    }
}

// per-row affine refit of a coded low-bit trellis payload (ggml_sj_kvarn::trellis_lb_refit_rows<BITS>): one thread per row,
// sequential double sums in column order
template<int BITS>
static __device__ void sj_kvarn_trellis_lb_refit(const half * tile, const float * s_row, const float * s_col, const int sr, const int sc,
                                              const bool is_V, const int D, const int G, const int R, const int C,
                                              const uint8_t * payload, uint8_t * out, const size_t o_scale, const size_t o_zero,
                                              const int bits, const int mode, const bool tok) {
    const uint16_t * cb = BITS == 4 ? (is_V ? sj_kvarn_seal_cb4_v : sj_kvarn_seal_cb4_k) : BITS == 3 ? (is_V ? sj_kvarn_seal_cb3_v : sj_kvarn_seal_cb3_k) : (is_V ? sj_kvarn_seal_cb2_v : sj_kvarn_seal_cb2_k);
    for (int r = threadIdx.x; r < R; r += SJKVARN_SEAL_THREADS) {
        double Sx = 0.0, Sy = 0.0, Sxx = 0.0, Syy = 0.0, Sxy = 0.0;
        for (int c = 0; c < C; ++c) {
            const int t = is_V ? r : c, d = is_V ? c : r;
            const double x  = (double) sj_kvarn_cur(tile, s_row, s_col, r, c, sr, sc);
            const double yh = (double) __half2float(__ushort_as_half(cb[ggml_sj_kvarn::trellis_lb_window_any<BITS>(payload, t, d, D, G, tok)]));
            Sx = __dadd_rn(Sx, x); Sy = __dadd_rn(Sy, yh);
            Sxx = __dadd_rn(Sxx, __dmul_rn(x, x)); Syy = __dadd_rn(Syy, __dmul_rn(yh, yh)); Sxy = __dadd_rn(Sxy, __dmul_rn(x, yh));
        }
        float a, b;
        if (!ggml_sj_kvarn::trellis3_refit_solve(mode, (double) C, Sx, Sy, Sxx, Syy, Sxy, a, b)) { continue; }
        const int ri = is_V ? r : ggml_sj_kvarn::k_ch_idx(r, D, G, bits);
        ((half *) (out + o_scale))[ri] = __float2half_rn(__fmul_rn(s_row[r], a));
        ((half *) (out + o_zero))[ri]  = __float2half_rn(__fmul_rn(s_row[r], b));
    }
}

// NT = threads per block. Every loop below hands out independent tasks (a vector's 8 reduction lanes stay one aligned
// group of lanes in one warp for any NT that is a multiple of 32), so the record bytes do not depend on NT. The trellis
// sealers keep the 256-thread instance (per-warp scratch); the scalar body uses a wider block (SEAL08: the 16 balancing
// iterations are double-pipe bound, and 8 warps per SM leave that pipe idle on latency).
// max_dim > SJKVARN_SEAL_MAX_DIM (512-channel heads): the [G][D] tile lives in a per-CTA global scratch tile.
// One record tile (tile_index = 2*record + is_V); k_sj_kvarn_seal below runs one per CTA (wide heads: a CTA loops).
template <int NT, int max_dim = SJKVARN_SEAL_MAX_DIM>
static __device__ __forceinline__ void sj_kvarn_seal_record(const char * __restrict__ ksrc, const char * __restrict__ vsrc,
                                    uint8_t * __restrict__ body, const int32_t * __restrict__ desc,
                                    const sj_kvarn_seal_params p, half * global_tile, const int tile_index) {
    extern __shared__ half shared_tile[]; // [G][D] token-major
    half * tile = max_dim > SJKVARN_SEAL_MAX_DIM ? global_tile + (size_t) blockIdx.x*p.G*p.D : shared_tile;
    __shared__ float  s_row[max_dim];
    __shared__ float  s_col[max_dim];
    __shared__ double log_sr[max_dim];
    __shared__ double log_sc[max_dim];
    __shared__ double red_m2[max_dim]; // per-vector m2 of the current balancing pass
    __shared__ float  q_lo[max_dim];
    __shared__ float  q_step[max_dim];
    constexpr bool trellis_ok = NT == SJKVARN_SEAL_THREADS && max_dim <= SJKVARN_SEAL_MAX_DIM;
    constexpr int  TRW = trellis_ok ? SJKVARN_SEAL_THREADS/32 : 1; // trellis scratch only in the 256-thread instance
    __shared__ float    tr_y[TRW][SJKVARN_TR3_NVAL > SJKVARN_TR_NVAL ? SJKVARN_TR3_NVAL : SJKVARN_TR_NVAL];
    __shared__ float    tr_M[TRW][sj_kvarn_tr::NSTATE];
    __shared__ uint32_t tr_arg[TRW][SJKVARN_TR_ARGW];

    // Wide heads only use scalar records (trellis_ok is false there: no trellis code or shared scratch).
    const bool trellis = trellis_ok && p.trellis; // the host launches trellis bodies on the 256-thread instance only
    const bool is_V = tile_index & 1;
    const int  D = max_dim == 512 ? 512 : p.D;
    const int  G = max_dim == 512 ? 128 : p.G;
    const int  tid = threadIdx.x;
    int rec  = tile_index >> 1; // record index into body
    int row0;                   // first source token row of the group
    if (p.compact_output) {
        int physical;
        const int active = sj_kvarn_strip_seal_location(desc, p, rec, row0, physical);
        if (active < 0) { __trap(); return; }
        if (!active) return;
    } else if (desc == nullptr) {
        row0 = (rec / p.hkv)*G;
    } else {
        const int S     = desc[GGML_SJKVARN_DESC_S];
        const int cap   = desc[GGML_SJKVARN_DESC_CAP];
        const int B     = desc[GGML_SJKVARN_DESC_B];
        const int B_old = desc[GGML_SJKVARN_DESC_B_OLD];
        const int n_new = B > B_old ? (B - B_old) / G : 0;
        const int g     = rec / p.hkv;
        if (g >= n_new) {
            return;
        }
        row0 = S + (B_old + g*G - S) % cap; // cap % G == 0 -> the group never wraps
        const int lg    = (B_old - S)/G + g; // logical group; a paged pool (multi-sequence cache) maps it to a record
        const int pg    = desc[GGML_SJKVARN_DESC_TABLE] ? desc[GGML_SJKVARN_DESC_N_ENTRIES + lg] : lg;
        rec  = pg*p.hkv + rec % p.hkv;
    }
    const int h = rec % p.hkv;

    // tile load: token rows row0 + t, channels h*D .. h*D + D
    {
        const int type = is_V ? p.type_v : p.type_k;
        const size_t head_bytes = type == GGML_TYPE_TQ6_0 ? (D/QK_TQ6)*sizeof(block_tq6_0) : type == GGML_TYPE_Q8_0 ? (D/QK8_0)*sizeof(block_q8_0) : D*sizeof(half);
        const char * src = (is_V ? vsrc : ksrc) + (size_t) h*head_bytes;
        const size_t nb1 = is_V ? p.v_nb1 : p.k_nb1;
        const int chunks_per_row = D/8; // uint4 = 8 halves
        for (int i = tid; i < G*chunks_per_row; i += NT) {
            const int t = i / chunks_per_row, c = i % chunks_per_row;
            if (type == GGML_TYPE_TQ6_0) {
                const block_tq6_0 * b = ((const block_tq6_0 *) (src + (size_t) (row0 + t)*nb1)) + c/(QK_TQ6/8);
                const float norm = __half2float(b->norm);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    tile[(size_t) t*D + c*8 + j] = __float2half_rn(tq6_dequant_element(b, (c*8+j)%QK_TQ6, norm));
                }
            } else if (type == GGML_TYPE_Q8_0) {
                const block_q8_0 & b = ((const block_q8_0 *) (src + (size_t) (row0 + t)*nb1))[c/4];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    tile[(size_t) t*D + c*8 + j] = __float2half_rn(__half2float(b.d)*b.qs[(c%4)*8 + j]);
                }
            } else {
                const uint4 x = *(const uint4 *) (src + (size_t) (row0 + t)*nb1 + (size_t) c*16);
                *(uint4 *) (tile + (size_t) t*D + c*8) = x;
            }
        }
    }
    // (R, C, sr, sc): K rows = channels (stride 1), cols = tokens (stride D); V rows = tokens, cols = channels
    const int R  = is_V ? G : D;
    const int C  = is_V ? D : G;
    const int sr = is_V ? D : 1;
    const int sc = is_V ? 1 : D;
    for (int i = tid; i < max_dim; i += NT) {
        s_row[i] = 1.0f; s_col[i] = 1.0f; log_sr[i] = 0.0; log_sc[i] = 0.0;
    }
    __syncthreads();

    for (int it = 0; it < p.iters; ++it) {
        sj_kvarn_std_pass_n<true,  NT>(tile, s_row, s_col, log_sc, s_col, red_m2, C, R, sr, sc); // columns: vectors over rows
        __syncthreads();
        sj_kvarn_std_pass_n<false, NT>(tile, s_row, s_col, log_sr, s_row, red_m2, R, C, sr, sc); // rows: vectors over columns
        __syncthreads();
    }

    uint8_t * out = body + (size_t) rec*p.rec_bytes;
    const int      bits    = is_V ? p.bits_v : p.bits_k;
    const uint32_t qmax    = (1u << bits) - 1;
    const float    qmaxf   = (float) qmax;
    const float    clipf   = is_V ? p.clip_v : p.clip_k;
    const size_t   payload = is_V ? p.v_payload : p.k_payload;
    const size_t   o_scale = is_V ? p.v_scale : p.k_scale;
    const size_t   o_zero  = is_V ? p.v_zero  : p.k_zero;
    const size_t   o_col   = is_V ? p.v_ch    : p.k_tok;
    const size_t   row_bytes = (size_t) D*bits/8;

    // phase A: per row lo/hi over the columns, 2 threads per row
    for (int task = tid; task < 2*R; task += NT) {
        const int r = task >> 1, half_ = task & 1;
        const int c0 = half_*(C/2), c1 = c0 + C/2;
        float lo = sj_kvarn_cur(tile, s_row, s_col, r, c0, sr, sc), hi = lo;
        for (int c = c0 + 1; c < c1; ++c) {
            const float x = sj_kvarn_cur(tile, s_row, s_col, r, c, sr, sc);
            lo = fminf(lo, x);
            hi = fmaxf(hi, x);
        }
        lo = fminf(lo, __shfl_xor_sync(0xFFFFFFFF, lo, 1, 32));
        hi = fmaxf(hi, __shfl_xor_sync(0xFFFFFFFF, hi, 1, 32));
        if (!trellis && clipf < 0.0f) { // GGML_SJKVARN_SCALAR_CLIP=row: ggml_sj_kvarn::row_clip_search, this thread = one half
            float best = 0.0f; int bi = 0;
            for (int i = 0; i < SJKVARN_CLIP_NCAND; ++i) {
                float clo, cstep;
                ggml_sj_kvarn::clip_cand_range(lo, hi, i, qmax, clo, cstep);
                float part = 0.0f;
                for (int c = c0; c < c1; ++c) {
                    part = __fadd_rn(part, ggml_sj_kvarn::clip_err_term(sj_kvarn_cur(tile, s_row, s_col, r, c, sr, sc), clo, cstep, qmax));
                }
                const float other = __shfl_xor_sync(0xFFFFFFFF, part, 1, 32);
                const float e = half_ == 0 ? __fadd_rn(part, other) : __fadd_rn(other, part);
                if (i == 0 || e < best) { best = e; bi = i; }
            }
            if (bi > 0) { ggml_sj_kvarn::clip_range(lo, hi, ggml_sj_kvarn::clip_cand(bi)); }
        } else if (!trellis && clipf != 1.0f) { ggml_sj_kvarn::clip_range(lo, hi, clipf); } // GGML_SJKVARN_SCALAR_CLIP
        const float step = fmaxf(__fdiv_rn(__fsub_rn(hi, lo), qmaxf), 1e-10f);
        if (half_ == 0) {
            q_lo[r]   = lo;
            q_step[r] = step;
            // K rows are channels: Kscale/Kzero are stored in fragment order; V rows are tokens (natural order)
            const int ri = is_V ? r : ggml_sj_kvarn::k_ch_idx(r, D, G, bits);
            ((half *) (out + o_scale))[ri] = __float2half_rn(__fmul_rn(s_row[r], step));
            ((half *) (out + o_zero))[ri]  = __float2half_rn(__fmul_rn(s_row[r], lo));
        }
    }
    for (int c = tid; c < C; c += NT) {
        // K columns are tokens (Ktok, natural order); V columns are channels (Vch, fragment order)
        const int ci = is_V ? ggml_sj_kvarn::v_ch_idx(c, D, G, bits) : c;
        ((half *) (out + o_col))[ci] = __float2half_rn(s_col[c]);
    }
    __syncthreads();

    // phase B: 4-bit payloads in fragment order (ggml_sj_kvarn::code_bit), one 32-bit word = 8 codes per task;
    // other widths as a token-major bit stream, 2 threads per token row.
    if (ggml_sj_kvarn::frag_order(bits, D, G)) {
        uint32_t * dst32 = (uint32_t *) (out + payload);
        if (trellis && (p.trtok & 2)) { // 4-bit token-axis trellis (trellis4, opt-in): low-bit sealer at BITS = 4, then the refit
            uint32_t * tr3_arg = p.tr3_arg + ((size_t) blockIdx.x*(SJKVARN_SEAL_THREADS/32) + (tid >> 5))*SJKVARN_TR3_ARGW;
            sj_kvarn_trellis_lb_phase_b<4>(tile, s_row, s_col, q_lo, q_step, sr, sc, is_V, D, G, dst32, tr_y[tid >> 5], tr_M[tid >> 5], tr3_arg, true);
            if (p.refit) {
                __syncthreads();
                sj_kvarn_trellis_lb_refit<4>(tile, s_row, s_col, sr, sc, is_V, D, G, R, C, out + payload, out, o_scale, o_zero, bits, p.refit, true);
            }
            return;
        }
        if (trellis) {
            const int warp = tid >> 5;
            sj_kvarn_trellis_phase_b(tile, s_row, s_col, q_lo, q_step, sr, sc, is_V, D, G, dst32,
                                  tr_y[warp], tr_M[warp], tr_arg[warp]);
            return;
        }
        const int n_words = G*D/8;
        for (int w = tid; w < n_words; w += NT) {
            uint32_t word = 0;
#pragma unroll
            for (int nib = 0; nib < 8; ++nib) {
                int t, d;
                sj_kvarn_frag_pos(w, nib, is_V, D, t, d);
                const int r = is_V ? t : d, c = is_V ? d : t;
                const uint32_t q = sj_kvarn_rtn(sj_kvarn_cur(tile, s_row, s_col, r, c, sr, sc), q_lo[r], q_step[r], qmaxf);
                word |= q << (4*nib);
            }
            dst32[w] = word;
        }
    } else if (trellis && (bits == 3 || bits == 2)) {
        uint32_t * dst32 = (uint32_t *) (out + payload);
        uint32_t * tr3_arg = p.tr3_arg + ((size_t) blockIdx.x*(SJKVARN_SEAL_THREADS/32) + (tid >> 5))*SJKVARN_TR3_ARGW;
        if (bits == 3) {
            sj_kvarn_trellis_lb_phase_b<3>(tile, s_row, s_col, q_lo, q_step, sr, sc, is_V, D, G, dst32, tr_y[tid >> 5], tr_M[tid >> 5], tr3_arg, (p.trtok & 1) != 0);
        } else {
            sj_kvarn_trellis_lb_phase_b<2>(tile, s_row, s_col, q_lo, q_step, sr, sc, is_V, D, G, dst32, tr_y[tid >> 5], tr_M[tid >> 5], tr3_arg, (p.trtok & 1) != 0);
        }
        if (p.refit) {
            __syncthreads();
            if (bits == 3) {
                sj_kvarn_trellis_lb_refit<3>(tile, s_row, s_col, sr, sc, is_V, D, G, R, C, out + payload, out, o_scale, o_zero, bits, p.refit, (p.trtok & 1) != 0);
            } else {
                sj_kvarn_trellis_lb_refit<2>(tile, s_row, s_col, sr, sc, is_V, D, G, R, C, out + payload, out, o_scale, o_zero, bits, p.refit, (p.trtok & 1) != 0);
            }
        }
    } else {
        for (int task = tid; task < 2*G; task += NT) {
            const int t = task >> 1, half_ = task & 1;
            const int i0 = half_*(D/2);
            uint8_t * dst = out + payload + (size_t) t*row_bytes + (size_t) half_*(row_bytes/2);
            // LSB-first bit stream, streamed through a register accumulator (no per-thread
            // array: a dynamically indexed buffer here put 256 B of local memory on the kernel,
            // and the driver sizes the per-thread stack reservation of every SM to it).
            const int nbytes = (D/2)*bits/8;
            uint32_t acc = 0;
            int nacc = 0, nout = 0;
            for (int j = 0; j < D/2; ++j) {
                const int i = i0 + j;
                const int r = is_V ? t : i, c = is_V ? i : t;
                const uint32_t q = sj_kvarn_rtn(sj_kvarn_cur(tile, s_row, s_col, r, c, sr, sc), q_lo[r], q_step[r], qmaxf);
                acc |= (q & qmax) << nacc;
                nacc += bits;
                while (nacc >= 8) {
                    if (nout < nbytes) {
                        dst[nout] = (uint8_t) acc;
                    }
                    ++nout;
                    acc >>= 8;
                    nacc -= 8;
                }
            }
            if (nacc > 0 && nout < nbytes) {
                dst[nout] = (uint8_t) acc;
            }
        }
    }
}

template <int NT, int max_dim = SJKVARN_SEAL_MAX_DIM>
static __global__ void __launch_bounds__(NT, 1) k_sj_kvarn_seal(const char * __restrict__ ksrc, const char * __restrict__ vsrc,
                                    uint8_t * __restrict__ body, const int32_t * __restrict__ desc,
                                    const sj_kvarn_seal_params p, half * global_tile = nullptr, const int n_tiles = 0) {
    if constexpr (max_dim > SJKVARN_SEAL_MAX_DIM) {
        int tile_end = n_tiles;
        if (desc != nullptr) {
            const int B = desc[GGML_SJKVARN_DESC_B], B_old = desc[GGML_SJKVARN_DESC_B_OLD];
            const int n_new = B > B_old ? (B - B_old)/p.G : 0;
            const int64_t active_tiles = int64_t(2)*p.hkv*n_new;
            if (active_tiles < tile_end) { tile_end = (int) active_tiles; }
        }
        for (int tile_index = blockIdx.x; tile_index < tile_end; tile_index += gridDim.x) {
            sj_kvarn_seal_record<NT, max_dim>(ksrc, vsrc, body, desc, p, global_tile, tile_index);
            // All threads must finish this record before this CTA reuses its tile and metadata.
            __syncthreads();
        }
    } else {
        sj_kvarn_seal_record<NT, max_dim>(ksrc, vsrc, body, desc, p, global_tile, blockIdx.x);
    }
}

// Each thread converts one 128-value block in the existing rotation basis.
static __global__ void k_tiered_tq_seal(const char * K, const char * V, char * body,
        const int32_t * desc, sj_kvarn_seal_params p) {
    int record = blockIdx.x;
    const int head = record%p.hkv;
    const int group = record/p.hkv;
    int row0 = group*p.G;
    if (desc) {
        const int S = desc[GGML_SJKVARN_DESC_S], old = desc[GGML_SJKVARN_DESC_B_OLD];
        const int count = (desc[GGML_SJKVARN_DESC_B] - old)/p.G;
        if (group >= count) return;
        row0 = S + (old + group*p.G - S)%desc[GGML_SJKVARN_DESC_CAP];
        const int lg = (old-S)/p.G + group;
        record = (desc[GGML_SJKVARN_DESC_TABLE] ? desc[GGML_SJKVARN_DESC_N_ENTRIES + lg] : lg)*p.hkv + head;
    }
    const int is_v = blockIdx.y;
    const int type = is_v ? p.type_v : p.type_k;
    const size_t stride = is_v ? p.v_nb1 : p.k_nb1;
    const int blocks_per_row = p.D/QK_TURBO4;
    const size_t head_bytes = type == GGML_TYPE_TQ6_0 ? blocks_per_row*sizeof(block_tq6_0) :
        type == GGML_TYPE_Q8_0 ? (p.D/QK8_0)*sizeof(block_q8_0) : p.D*sizeof(half);
    for (int task = threadIdx.x; task < p.G*blocks_per_row; task += blockDim.x) {
        const int token = task/blocks_per_row, block = task%blocks_per_row;
        const char * row = (is_v ? V : K) + (row0+token)*stride + head*head_bytes;
        block_turbo4_0 * out = (block_turbo4_0 *) (body + record*p.rec_bytes) + is_v*p.G*blocks_per_row + task;
        float norm2 = 0.0f;
        for (int j = 0; j < QK_TURBO4; ++j) {
            const int col = block*QK_TURBO4+j;
            float value;
            if (type == GGML_TYPE_TQ6_0) {
                const block_tq6_0 * b = (const block_tq6_0 *) row + block;
                value = tq6_dequant_element(b, j, __half2float(b->norm));
            } else if (type == GGML_TYPE_Q8_0) {
                const block_q8_0 & b = ((const block_q8_0 *) row)[col/QK8_0];
                value = __fmul_rn(__half2float(b.d), (float) b.qs[col%QK8_0]);
            } else value = __half2float(((const half *) row)[col]);
            value = __half2float(__float2half_rn(value));
            norm2 = __fadd_rn(norm2, __fmul_rn(value, value));
        }
        const float norm = __fsqrt_rn(norm2);
        const float inv = norm > 1e-10f ? __fdiv_rn(1.0f, norm) : 0.0f;
        float recon2 = 0.0f;
        for (int j = 0; j < QK_TURBO4; j += 2) {
            uint8_t packed = 0;
            for (int e = 0; e < 2; ++e) {
                const int col = block*QK_TURBO4+j+e;
                float value;
                if (type == GGML_TYPE_TQ6_0) {
                    const block_tq6_0 * b = (const block_tq6_0 *) row + block;
                    value = tq6_dequant_element(b, j+e, __half2float(b->norm));
                } else if (type == GGML_TYPE_Q8_0) {
                    const block_q8_0 & b = ((const block_q8_0 *) row)[col/QK8_0];
                    value = __fmul_rn(__half2float(b.d), (float) b.qs[col%QK8_0]);
                } else value = __half2float(((const half *) row)[col]);
                value = __half2float(__float2half_rn(value));
                const uint8_t code = turbo_nearest_centroid_4bit(__fmul_rn(value, inv));
                packed |= code << (4*e);
                const float centroid = TURBO_CENTROIDS_4BIT[code];
                recon2 = __fadd_rn(recon2, __fmul_rn(centroid, centroid));
            }
            out->qs[j/2] = packed;
        }
        const float recon = __fsqrt_rn(recon2);
        out->norm = __float2half_rn(recon > 1e-10f ? __fdiv_rn(norm, recon) : norm);
    }
}

bool ggml_cuda_sj_kvarn_seal_supported(const ggml_tensor * op) {
    const ggml_tensor * k = op->src[0];
    const ggml_tensor * v = op->src[1];
    if (k == nullptr || v == nullptr || (k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_Q8_0 && k->type != GGML_TYPE_TQ6_0) || (v->type != GGML_TYPE_F16 && v->type != GGML_TYPE_Q8_0 && v->type != GGML_TYPE_TQ6_0) || op->type != GGML_TYPE_I8) {
        return false;
    }
    const int32_t D = ggml_get_op_params_i32(op, 0);
    const int32_t G = ggml_get_op_params_i32(op, 1);
    const int32_t bits_k = ggml_get_op_params_i32(op, 2);
    const int32_t bits_v = ggml_get_op_params_i32(op, 3);
    if (D < 32 || D > 512 || (D & (D - 1)) != 0) return false;
    if (D == 512 && (G != 128 || bits_k != 4 || bits_v != 4 || ggml_get_op_params_i32(op, 7) != GGML_TYPE_F32)) return false;
    if (ggml_get_op_params_i32(op, 7) == GGML_TYPE_TURBO4_0 && D % QK_TURBO4 != 0) return false;
    if (ggml_get_op_params_i32(op, 7) == GGML_TYPE_I16) {
        for (const int32_t bits : {bits_k, bits_v}) {
            if (bits == 4) { if (G > 2*SJKVARN_TR_NVAL || G < 16) return false; }
            else if (bits == 3 || bits == 2) { if (D % sj_kvarn_tr3::SEQ != 0) return false; }
            else return false;
        }
    }
    if ((k->type == GGML_TYPE_TQ6_0 || v->type == GGML_TYPE_TQ6_0) && D % QK_TQ6 != 0) return false;
    if (G < 32 || G > SJKVARN_SEAL_MAX_DIM || (G & (G - 1)) != 0) return false;
    if (bits_k < 2 || bits_k > 8 || bits_v < 2 || bits_v > 8) return false;
    if (k->nb[0] != ggml_type_size(k->type) || v->nb[0] != ggml_type_size(v->type)) return false;
    if ((k->type == GGML_TYPE_F16 && k->nb[1] % 16 != 0) ||
        (v->type == GGML_TYPE_F16 && v->nb[1] % 16 != 0)) return false; // uint4 row loads
    return true;
}

static void sj_kvarn_seal_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        void * master = nullptr, size_t master_records = 0) {
    if (!master) ggml_cuda_qsa_resident_invalidate(ctx, dst);
    const ggml_tensor * k = dst->src[0];
    const ggml_tensor * v = dst->src[1];
    GGML_ASSERT(ggml_cuda_sj_kvarn_seal_supported(dst));

    sj_kvarn_seal_params p{};
    p.D      = ggml_get_op_params_i32(dst, 0);
    p.G      = ggml_get_op_params_i32(dst, 1);
    p.bits_k = ggml_get_op_params_i32(dst, 2);
    p.bits_v = ggml_get_op_params_i32(dst, 3);
    p.iters  = ggml_get_op_params_i32(dst, 4);
    p.hkv    = (int) (k->ne[0] / p.D);
    p.n_groups_max = ggml_get_op_params_i32(dst, 5);
    const ggml_tensor * desc = dst->src[2];
    const int n_groups = p.n_groups_max > 0 ? p.n_groups_max : (int) (k->ne[1] / p.G);
    const ggml_sj_kvarn::layout l = ggml_sj_kvarn::make_layout(p.D, p.G, p.bits_k, p.bits_v);
    const bool turbo4_body = ggml_get_op_params_i32(dst, 7) == GGML_TYPE_TURBO4_0;
    p.trellis = ggml_get_op_params_i32(dst, 7) == GGML_TYPE_I16;
    p.trtok   = p.trellis ? (ggml_sj_kvarn::trellis3::tokens() ? 1 : 0) | (ggml_sj_kvarn::trellis3::tokens4() ? 2 : 0) : 0;
    p.refit   = p.trellis && (p.bits_k == 3 || p.bits_v == 3 || p.bits_k == 2 || p.bits_v == 2 || (p.trtok & 2)) ? ggml_sj_kvarn::trellis3::refit_mode() : 0;
    p.clip_k  = ggml_sj_kvarn::scalar_clip::factors()[0];
    p.clip_v  = ggml_sj_kvarn::scalar_clip::factors()[1];
    GGML_ASSERT(!p.trtok || p.G == sj_kvarn_tr3::SEQ);
    p.rec_bytes = turbo4_body ? 2*p.G*ggml_row_size(GGML_TYPE_TURBO4_0, p.D) : l.bytes;
    p.k_payload = l.k_payload; p.v_payload = l.v_payload;
    p.k_scale = l.k_scale; p.k_zero = l.k_zero; p.k_tok = l.k_tok;
    p.v_ch = l.v_ch; p.v_scale = l.v_scale; p.v_zero = l.v_zero;
    p.k_nb1 = k->nb[1]; p.v_nb1 = v->nb[1];
    p.type_k = k->type; p.type_v = v->type;
    if (p.n_groups_max > 0) {
        GGML_ASSERT(desc != nullptr && desc->type == GGML_TYPE_I32);
        GGML_ASSERT((int64_t) ggml_nelements(dst) % ((int64_t) p.rec_bytes * p.hkv) == 0);
    } else {
        GGML_ASSERT((int64_t) ggml_nelements(dst) == (int64_t) p.rec_bytes * p.hkv * n_groups);
    }

    const bool seal_keep_emu = ggml_cuda_sj_kvarn_seal_keep_emu_enabled();
    if (seal_keep_emu && (turbo4_body || p.trellis || master != nullptr || p.bits_k != 4 || p.bits_v != 4)) {
        GGML_LOG_ERROR("SEALTOP5 phase-1 EMU: seal supports 4/4 scalar SJ-KVaRN bodies only\n");
        abort();
    }

    if (p.trellis) {
        ggml_cuda_sj_kvarn_trellis_cb_init();
    }
    if (turbo4_body) {
        GGML_ASSERT(p.D % QK_TURBO4 == 0);
        k_tiered_tq_seal<<<dim3(p.hkv*n_groups, 2), 128, 0, ctx.stream()>>>(
            (const char *) k->data, (const char *) v->data, (char *) ggml_cuda_kv_tier_seal_output(dst),
            desc ? (const int32_t *) desc->data : nullptr, p);
        CUDA_CHECK(cudaGetLastError());
        ggml_cuda_qsa_clock_refresh(ctx, dst);
        return;
    }

    const bool tr3 = p.trellis && (p.bits_k == 3 || p.bits_v == 3 || p.bits_k == 2 || p.bits_v == 2 || (p.trtok & 2));
    const size_t smem = (size_t) p.G * p.D * sizeof(half);
    const size_t smem_max = (size_t) SJKVARN_SEAL_MAX_DIM*SJKVARN_SEAL_MAX_DIM/2*sizeof(half);
    static bool smem_set[GGML_CUDA_MAX_DEVICES] = { false };
    const int id = ggml_cuda_get_device();
    if (!smem_set[id]) {
        CUDA_CHECK(cudaFuncSetAttribute(k_sj_kvarn_seal<SJKVARN_SEAL_THREADS>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_max));
        CUDA_CHECK(cudaFuncSetAttribute(k_sj_kvarn_seal<512>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smem_max));
        CUDA_CHECK(cudaFuncSetAttribute(k_sj_kvarn_seal<1024>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_max));
        smem_set[id] = true;
    }
    // [SEAL08] block width of the scalar (non-trellis) sealer; bytes are identical at every width.
    // GGML_SJKVARN_SEAL_THREADS=256 restores the v0.7.2.1 block width (kill switch for the width; the deferred FP64
    // tail in sj_kvarn_std_pass is always on and is bit-identical by construction).
    static const int seal_threads = [] {
        const char * e = getenv("GGML_SJKVARN_SEAL_THREADS");
        const int v = e ? atoi(e) : SJKVARN_SEAL_WIDE_DEFAULT;
        return v == 256 || v == 512 || v == 1024 ? v : SJKVARN_SEAL_WIDE_DEFAULT;
    }();
    GGML_ASSERT(p.D == 512 || smem <= smem_max);

    const int n_rec = p.hkv * n_groups;
    if (n_rec == 0) {
        return;
    }
    if (!p.trellis && !master && ggml_cuda_amp_sj_seal_fits(ctx.device, p.D, p.G, p.bits_k, p.bits_v)) {
        ggml_cuda_amp_sj_seal_launch({ (const char *) k->data, (const char *) v->data, ggml_cuda_kv_tier_seal_output(dst), p.n_groups_max > 0 ? (const int32_t *) desc->data : nullptr,
                p.k_nb1, p.v_nb1, p.type_k, p.type_v, p.D, p.hkv, n_groups, p.iters }, ctx.stream());
        if (seal_keep_emu) {
            ggml_cuda_sj_kvarn_seal_keep_on_seal(ctx, dst, k, p.n_groups_max > 0 ? desc : nullptr, p.D, p.G, p.hkv, n_groups, p.rec_bytes);
        }
        ggml_cuda_qsa_clock_refresh(ctx, dst);
        return;
    }
    ggml_cuda_pool_alloc<uint32_t> tr3_arg_alloc(ctx.pool());
    p.tr3_arg = nullptr;
    if (tr3) {
        p.tr3_arg = tr3_arg_alloc.alloc((size_t) 2*n_rec*(SJKVARN_SEAL_THREADS/32)*SJKVARN_TR3_ARGW);
    }
    ggml_cuda_pool_alloc<uint8_t> scratch(ctx.pool());
    uint8_t * output = ggml_cuda_kv_tier_seal_output(dst);
    if (master) {
        p.compact_output = true;
        p.master_records = master_records;
        p.desc_entries = size_t(ggml_nelements(desc));
        p.source_rows = int(std::min(k->ne[1], v->ne[1]));
        output = scratch.alloc(size_t(n_rec)*p.rec_bytes);
    }
    const int32_t * seal_desc = p.n_groups_max > 0 ? (const int32_t *) desc->data : nullptr;
    const int nt = p.trellis ? SJKVARN_SEAL_THREADS : seal_threads;
    ggml_cuda_pool_alloc<half> wide_tile(ctx.pool());
    if (p.D == 512) {
        // Bound wide scratch to 16 MiB even when the descriptor covers a large context.
        GGML_ASSERT(!master); // strip master layout is 256-channel only
        const int n_blocks = std::min(2*n_rec, 128);
        half * wide_scratch = wide_tile.alloc((size_t) n_blocks*p.G*p.D);
        k_sj_kvarn_seal<SJKVARN_SEAL_THREADS, 512><<<n_blocks, SJKVARN_SEAL_THREADS, 0, ctx.stream()>>>(
            (const char *) k->data, (const char *) v->data, output, seal_desc, p, wide_scratch, 2*n_rec);
    } else if (nt == 1024) {
        k_sj_kvarn_seal<1024><<<2*n_rec, 1024, smem, ctx.stream()>>>((const char *) k->data, (const char *) v->data, output, seal_desc, p);
    } else if (nt == 512) {
        k_sj_kvarn_seal<512><<<2*n_rec, 512, smem, ctx.stream()>>>((const char *) k->data, (const char *) v->data, output, seal_desc, p);
    } else {
        k_sj_kvarn_seal<SJKVARN_SEAL_THREADS><<<2*n_rec, SJKVARN_SEAL_THREADS, smem, ctx.stream()>>>(
            (const char *) k->data, (const char *) v->data, output, seal_desc, p);
    }
    CUDA_CHECK(cudaGetLastError());
    if (seal_keep_emu) {
        ggml_cuda_sj_kvarn_seal_keep_on_seal(ctx, dst, k, p.n_groups_max > 0 ? desc : nullptr,
            p.D, p.G, p.hkv, n_groups, p.rec_bytes);
    }
    if (master) {
        sj_kvarn_lowbits::strip_master_layout ml;
        GGML_ASSERT(sj_kvarn_lowbits::make_strip_master_layout(p.bits_k, p.bits_v, ml));
        sj_kvarn_strip_pack_sealed<<<n_rec, 128, 0, ctx.stream()>>>(static_cast<uint8_t *>(master), output,
            static_cast<const int32_t *>(desc->data), p, ml);
        CUDA_CHECK(cudaGetLastError());
    } else {
        ggml_cuda_qsa_clock_refresh(ctx, dst);
    }
}

void ggml_cuda_sj_kvarn_seal(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (ggml_cuda_qsa_clock_seal_strip_master(ctx, dst)) return;
    sj_kvarn_seal_impl(ctx, dst);
}

bool ggml_cuda_sj_kvarn_seal_strip_master(ggml_backend_cuda_context & ctx, ggml_tensor * op,
        void * master, size_t master_records, size_t master_capacity) {
    const char * enabled = getenv("GGML_CUDA_LSA_RESIDENT_STRIP_MASTER");
    if (!enabled || strcmp(enabled, "1") || !op || !op->src[0] || !op->src[1] ||
        !ggml_cuda_sj_kvarn_seal_supported(op)) return false;
    const auto * k = op->src[0];
    const auto * v = op->src[1];
    const auto * desc = op->src[2];
    const int groups = ggml_get_op_params_i32(op, 5);
    const int64_t heads = k->ne[0]/256;
    sj_kvarn_lowbits::strip_master_layout l;
    size_t canonical, physical;
    if (ggml_get_op_params_i32(op, 0) != 256 || ggml_get_op_params_i32(op, 1) != 128 ||
        ggml_get_op_params_i32(op, 7) != GGML_TYPE_I16 || !sj_kvarn_tr3::tokens() ||
        !sj_kvarn_lowbits::make_strip_master_layout(ggml_get_op_params_i32(op, 2), ggml_get_op_params_i32(op, 3), l) ||
        !master || !master_records || reinterpret_cast<uintptr_t>(master)%16 || master_records > size_t(INT32_MAX) ||
        !sj_kvarn_lowbits::strip_master_records_size(l, master_records, canonical, physical) || master_capacity < physical ||
        !heads || master_records%heads || groups <= 0 || groups > INT32_MAX/(2*heads) ||
        size_t(groups)*size_t(heads) > SIZE_MAX/size_t(l.canonical_bytes) ||
        k->ne[0] != v->ne[0] || k->ne[0]%256 || k->ne[1] > INT32_MAX || v->ne[1] > INT32_MAX ||
        !k->data || !v->data || !desc || !desc->data || reinterpret_cast<uintptr_t>(desc->data)%alignof(int32_t) ||
        desc->type != GGML_TYPE_I32 || !ggml_is_contiguous(desc) ||
        ggml_nelements(desc) < GGML_SJKVARN_DESC_N_ENTRIES || ggml_nbytes(op) != canonical) return false;
    sj_kvarn_seal_impl(ctx, op, master, master_records);
    return true;
}
