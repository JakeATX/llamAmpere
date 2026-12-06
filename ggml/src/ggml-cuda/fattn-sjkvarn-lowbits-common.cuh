#pragma once

#include "common.cuh"
#include "l2-hints.cuh"
#include "convert.cuh"
#include "vecdotq.cuh"
#include "turbo-quant.cuh"
#include "fattn-sjkvarn-rot.cuh"
#include "qsa-resident-clock.cuh"

#include <cstdint>

#define FATTN_KQ_STRIDE       256
#define HALF_MAX_HALF         __float2half(65504.0f/2) // Use neg. of this instead of -INFINITY to initialize KQ max vals to avoid NaN upon subtraction.
#define SOFTMAX_FTZ_THRESHOLD -20.0f                   // Softmax exp. of values smaller than this are flushed to zero to avoid NaNs.

// log(2) = 0.6931, by adding this to the KQ maximum used for the softmax the numerical range representable
//     by the VKQ accumulators is effectively being shifted up by a factor of 2.
// This reduces issues with numerical overflow but also causes larger values to be flushed to zero.
// However, as the output from FlashAttention will usually be used as an input for a matrix multiplication this should be negligible.
// Still, the value range should be shifted as much as necessary but as little as possible.
// The macro on the following line shifts it by a factor of 2**3=8, as was needed to fix https://github.com/ggml-org/llama.cpp/issues/18606 .
#define FATTN_KQ_MAX_OFFSET (3.0f*0.6931f)

typedef void (* fattn_kernel_t)(
        const char * __restrict__ Q,
        const char * __restrict__ K,
        const char * __restrict__ V,
        const char * __restrict__ mask,
        const char * __restrict__ sinks,
        const int  * __restrict__ KV_max,
        float      * __restrict__ dst,
        float2     * __restrict__ dst_meta,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t nb01, const int32_t nb02, const int32_t nb03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t nb11, const int32_t nb12, const int64_t nb13,
                            const int32_t nb21, const int32_t nb22, const int64_t nb23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t nb31, const int32_t nb32, const int64_t nb33,
        const char    * __restrict__ sj_kvarn_body,   // SJ-KVaRN sealed records (dst->src[5]) or nullptr
        const int32_t * __restrict__ sj_kvarn_desc);  // SJ-KVaRN descriptor (dst->src[6]) or nullptr

// Per-KV-head view of a SJ-KVaRN cache inside the MMA kernel (see ggml_flash_attn_ext_set_sj_kvarn).
// Position p resolves to: p < S -> exact ring row p; S <= p < B -> record (p-S)/G of the body, token (p-S)%G;
// p >= B -> exact ring row S + (p-S)%cap. Offsets are byte offsets inside one record (ggml_sj_kvarn::make_layout).
// 3-bit trellis body (GGML_TYPE_I16 with 3-bit K/V, ggml-sjkvarn.h "trellis3"): fp16 codebooks indexed by the
// 9-bit stream window ending at each code (built-in trained codebooks; GGML_SJKVARN_TRELLIS_CB3=identity reproduces the scalar codes).
#include "../ggml-sjkvarn.h"
#define FATTN_SJKVARN_TR3_NWIN 512
static __device__ uint16_t fattn_sj_kvarn_cb3_k[FATTN_SJKVARN_TR3_NWIN] = SJKVARN_CB3_TRAINED_K_INIT; // built-in trained (ggml-sjkvarn-cb-lowbits.h), env override copied in by sjkvarn-seal.cu
static __device__ uint16_t fattn_sj_kvarn_cb3_v[FATTN_SJKVARN_TR3_NWIN] = SJKVARN_CB3_TRAINED_V_INIT;
// 2-bit trellis body ("trellis2"): 8-bit windows, 256 entries
#define FATTN_SJKVARN_TR2_NWIN 256
static __device__ uint16_t fattn_sj_kvarn_cb2_k[FATTN_SJKVARN_TR2_NWIN] = SJKVARN_CB2_TRAINED_K_INIT;
static __device__ uint16_t fattn_sj_kvarn_cb2_v[FATTN_SJKVARN_TR2_NWIN] = SJKVARN_CB2_TRAINED_V_INIT;
void ggml_cuda_sj_kvarn_trellis_cb3_register(const void * sym_k, const void * sym_v); // sjkvarn-seal.cu
void ggml_cuda_sj_kvarn_trellis_cb2_register(const void * sym_k, const void * sym_v); // sjkvarn-seal.cu
void ggml_cuda_sj_kvarn_trellis_cb4_register(const void * sym_k, const void * sym_v); // sjkvarn-seal.cu
// 4-bit token-axis trellis (ggml-sjkvarn.h "trellis4", explicit GGML_SJKVARN_TRELLIS_TOKENS=1 only): 10-bit windows, 1024 entries
#define FATTN_SJKVARN_TR4_NWIN 1024
static __device__ uint16_t fattn_sj_kvarn_cb4_k[FATTN_SJKVARN_TR4_NWIN] = SJKVARN_CB4_TOK_K_INIT;
static __device__ uint16_t fattn_sj_kvarn_cb4_v[FATTN_SJKVARN_TR4_NWIN] = SJKVARN_CB4_TOK_V_INIT;
void ggml_cuda_sj_kvarn_trellis_cb_init();                                            // sjkvarn-seal.cu
void ggml_cuda_sj_kvarn_trellis_tok_register(const void * sym);                       // sjkvarn-seal.cu
// token-axis flags, set by cb_init: bit 0 = channel-major low-bit trellis payload (ggml_sj_kvarn::trellis3::tokens, default on,
// GGML_SJKVARN_TRELLIS_TOKENS=0 clears it), bit 1 = the 4/4 trellis4 body (trellis3::tokens4, explicit GGML_SJKVARN_TRELLIS_TOKENS=1)
static __device__ int fattn_sj_kvarn_trtok = 0;
struct fattn_sj_kvarn_cb3_registrar {
    fattn_sj_kvarn_cb3_registrar() {
        ggml_cuda_sj_kvarn_trellis_cb3_register((const void *) fattn_sj_kvarn_cb3_k, (const void *) fattn_sj_kvarn_cb3_v);
        ggml_cuda_sj_kvarn_trellis_cb2_register((const void *) fattn_sj_kvarn_cb2_k, (const void *) fattn_sj_kvarn_cb2_v);
        ggml_cuda_sj_kvarn_trellis_cb4_register((const void *) fattn_sj_kvarn_cb4_k, (const void *) fattn_sj_kvarn_cb4_v);
        ggml_cuda_sj_kvarn_trellis_tok_register((const void *) &fattn_sj_kvarn_trtok);
    }
};
static fattn_sj_kvarn_cb3_registrar fattn_sj_kvarn_cb3_registrar_instance;

// Shared-memory copy of the 2/3-bit trellis codebooks (#126). The window lookups are lane-divergent: through L1 a warp
// load of 32 random entries of a 1 KB table costs up to 8 wavefronts plus the global-load latency; from shared memory
// it is one LDS with bank conflicts. The trellis builds of flash_attn_ext_f16 (template bits_k | 8 word-load, bits_k |
// 16 byte-load) copy the K table to [0, 512) and the V table to [FATTN_SJKVARN_CB_SMEM_V, +512) once per CTA, from the
// per-device __device__ symbols, i.e. after ggml_cuda_sj_kvarn_trellis_cb_init() has copied any GGML_SJKVARN_TRELLIS_CB*
// override in. 2-bit tables fill the first 256 entries of their half. Only kernels that reference the array allocate it
// (2 KB, static: on top of the dynamic tile smem, below the SM86 per-CTA limit for every lowbits instance). Every
// 2/3-bit trellis decode reads this copy; the 4-bit token-axis trellis4 table (opt-in) stays global.
#define FATTN_SJKVARN_CB_SMEM_V FATTN_SJKVARN_TR3_NWIN
static __shared__ uint16_t fattn_sj_kvarn_cb_smem[2*FATTN_SJKVARN_CB_SMEM_V];

// Block-wide: every thread of the CTA must call it (it ends in __syncthreads()).
template<int BITS_K, int BITS_V>
static __device__ __forceinline__ void fattn_sj_kvarn_trellis_cb_stage() {
    static_assert(BITS_K >= 2 && BITS_K <= 3 && BITS_V >= 2 && BITS_V <= 3, "trellis codebook staging: 2/3-bit tables");
    constexpr int nk = BITS_K == 3 ? FATTN_SJKVARN_TR3_NWIN : FATTN_SJKVARN_TR2_NWIN;
    constexpr int nv = BITS_V == 3 ? FATTN_SJKVARN_TR3_NWIN : FATTN_SJKVARN_TR2_NWIN;
    const uint16_t * cbk = BITS_K == 3 ? fattn_sj_kvarn_cb3_k : fattn_sj_kvarn_cb2_k;
    const uint16_t * cbv = BITS_V == 3 ? fattn_sj_kvarn_cb3_v : fattn_sj_kvarn_cb2_v;
    const int tid  = threadIdx.y*blockDim.x + threadIdx.x;
    const int nthr = blockDim.x*blockDim.y;
    for (int i = tid; i < nk; i += nthr) {
        fattn_sj_kvarn_cb_smem[i] = cbk[i];
    }
    for (int i = tid; i < nv; i += nthr) {
        fattn_sj_kvarn_cb_smem[FATTN_SJKVARN_CB_SMEM_V + i] = cbv[i];
    }
    __syncthreads();
}

// [RTBT4] GGML_SJKVARN_TRELLIS4_SMEM=1 (opt-in, with GGML_SJKVARN_TRELLIS_TOKENS=1): the 4/4 token-axis trellis4 build
// (template bits_k = 4 | 32) copies the two 1024-entry trellis4 tables (4 KB) into shared memory once per CTA and the
// tile loader reads them through kv.cb4 (a generic pointer to that copy) instead of the lane-divergent global table.
// Only the bits_k | 32 kernel references this array, so no other build gains static shared memory. Values are the same
// table entries: output identical to the global-table build.
static __shared__ uint16_t fattn_sj_kvarn_cb4_smem[2*FATTN_SJKVARN_TR4_NWIN];

// Block-wide: every thread of the CTA must call it (it ends in __syncthreads()).
static __device__ __forceinline__ const uint16_t * fattn_sj_kvarn_trellis_cb4_stage() {
    const int tid  = threadIdx.y*blockDim.x + threadIdx.x;
    const int nthr = blockDim.x*blockDim.y;
    for (int i = tid; i < FATTN_SJKVARN_TR4_NWIN; i += nthr) {
        fattn_sj_kvarn_cb4_smem[i]                          = fattn_sj_kvarn_cb4_k[i];
        fattn_sj_kvarn_cb4_smem[FATTN_SJKVARN_TR4_NWIN + i] = fattn_sj_kvarn_cb4_v[i];
    }
    __syncthreads();
    return fattn_sj_kvarn_cb4_smem;
}

// Staged codebook entry for a 2/3-bit trellis window (fattn_sj_kvarn_trellis_cb_stage must have run in this CTA).
template<bool is_V>
static __device__ __forceinline__ uint16_t fattn_sj_kvarn_trellis_cb_at(const uint32_t win) {
    return fattn_sj_kvarn_cb_smem[(is_V ? FATTN_SJKVARN_CB_SMEM_V : 0) + win];
}

// The 8 values of MMA fragment word `word` (same nibble -> (token, channel) map as sj_kvarn_lowbits::fragment_word)
// decoded through the BITS-bit trellis codebook, packed as q[l] = (value l, value l+4) like fattn_sj_kvarn_lowbits_decode_word.
// BITS 2/3 read the shared codebook copy: only call from a kernel that ran fattn_sj_kvarn_trellis_cb_stage first.
template<int BITS, bool is_V>
static __device__ __forceinline__ void fattn_sj_kvarn_trellis_lb_word(const uint8_t * __restrict__ payload, const int word, half2 * const __restrict__ q /* [4] */,
        const uint16_t * cb4 = nullptr /* [RTBT4] staged trellis4 tables (K then V), nullptr = global */) {
    static_assert(BITS >= 2 && BITS <= 4, "low-bit trellis decode (4 = token-axis trellis4)");
    const int lane  = word & 31;
    const int tile  = (word >> 5) & 15;
    const int strip = word >> 9;
    const bool tok  = (fattn_sj_kvarn_trtok & (BITS == 4 ? 2 : 1)) != 0; // bit 0 low-bit token axis (default), bit 1 trellis4
    half vals[8];
#pragma unroll
    for (int nib = 0; nib < 8; ++nib) {
        const int l = nib & 3, e = nib >> 2;
        const int row = (l & 1)*8 + (lane >> 2);
        const int col = 2*((l >> 1)*4 + (lane & 3)) + e;
        const int token   = strip*16 + (is_V ? col : row);
        const int channel = tile*16  + (is_V ? row : col);
        const uint32_t win = ggml_sj_kvarn::trellis_lb_window_any<BITS>(payload, token, channel, 256, 128, tok);
        if constexpr (BITS == 4) {
            vals[nib] = __ushort_as_half(cb4 ? cb4[(is_V ? FATTN_SJKVARN_TR4_NWIN : 0) + win]
                                             : (is_V ? fattn_sj_kvarn_cb4_v : fattn_sj_kvarn_cb4_k)[win]); // global unless [RTBT4]
        } else {
            vals[nib] = __ushort_as_half(fattn_sj_kvarn_trellis_cb_at<is_V>(win));
        }
    }
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        q[l] = __halves2half2(vals[l], vals[l + 4]);
    }
}

// Word-load decode (default; GGML_SJKVARN_TRELLIS_WORDS=0 selects the byte loader): the same 8 values as fattn_sj_kvarn_trellis_lb_word, bit-identical, read with aligned
// 32-bit payload loads (one 2-3 word run per token covers 2-4 codes plus their history) instead of two byte loads
// per code, codebook from the staged shared copy (the kernel must run fattn_sj_kvarn_trellis_cb_stage first). K: 2 tokens x 4 channels per lane; V: 4 tokens x 2 channels per lane.
// Every word read lies inside the record (payloads are followed by metadata; record/payload offsets are 4-byte aligned).
template<int BITS, bool is_V>
static __device__ __forceinline__ void fattn_sj_kvarn_trellis_lb_word_w(const uint8_t * __restrict__ payload, const int word, half2 * const __restrict__ q /* [4] */) {
    static_assert(BITS == 2 || BITS == 3, "low-bit trellis decode");
    constexpr int D = 256;
    const uint32_t * p32 = reinterpret_cast<const uint32_t *>(payload);
    const int lane  = word & 31;
    const int tile  = (word >> 5) & 15;
    const int strip = word >> 9;
    half vals[8];
    // nib = (e << 2) | (j << 1) | r with row = r*8 + lane/4, col = 2*(j*4 + lane%4) + e (fattn_sj_kvarn_trellis_lb_word)
    if (fattn_sj_kvarn_trtok & 1) {
        // token-traversal payload (GGML_SJKVARN_TRELLIS_TOKENS): channel-major stream, bit (channel*128 + token)*BITS,
        // history along the tokens of a channel (h = token % 128). The roles of the two branches below swap:
        // K: per channel one run over tokens t0, t0+8 (2 words); V: per channel one run over tokens t1..t1+9 (2-3 words).
        constexpr int G = 128;
        if constexpr (!is_V) {
            static_assert(37 + 9*BITS <= 64, "K token-traversal span");
            const int t0 = strip*16 + (lane >> 2);
            const int g0 = tile*16 + 2*(lane & 3);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int ch = g0 + 8*j + e;
                    const uint32_t b0   = ((uint32_t) ch*G + (uint32_t) t0)*BITS;
                    const uint32_t base = (b0 >= 6u ? b0 - 6u : 0u) >> 5;
                    const uint32_t w0 = __ldg(p32 + base);
                    const uint32_t w1 = __ldg(p32 + base + 1);
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const uint32_t rel = b0 + (uint32_t) (8*r)*BITS - 32u*base;
                        const uint32_t win = ggml_sj_kvarn::trellis_lb_window_w<BITS>(w0, w1, 0u, rel, (t0 + 8*r) & 127);
                        vals[(e << 2) | (j << 1) | r] = __ushort_as_half(fattn_sj_kvarn_trellis_cb_at<is_V>(win));
                    }
                }
            }
        } else {
            constexpr bool need_w2 = 37 + 10*BITS > 64;
            const int t1 = strip*16 + 2*(lane & 3);
            const int d0 = tile*16 + (lane >> 2);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int ch = d0 + 8*r;
                const uint32_t b0   = ((uint32_t) ch*G + (uint32_t) t1)*BITS;
                const uint32_t base = (b0 >= 6u ? b0 - 6u : 0u) >> 5;
                const uint32_t w0 = __ldg(p32 + base);
                const uint32_t w1 = __ldg(p32 + base + 1);
                const uint32_t w2 = need_w2 ? __ldg(p32 + base + 2) : 0u;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const uint32_t rel = b0 + (uint32_t) (8*j + e)*BITS - 32u*base;
                        const uint32_t win = ggml_sj_kvarn::trellis_lb_window_w<BITS>(w0, w1, w2, rel, (t1 + 8*j + e) & 127);
                        vals[(e << 2) | (j << 1) | r] = __ushort_as_half(fattn_sj_kvarn_trellis_cb_at<is_V>(win));
                    }
                }
            }
        }
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            q[l] = __halves2half2(vals[l], vals[l + 4]);
        }
        return;
    }
    if constexpr (!is_V) {
        // span per token: codes g0 .. g0+9 plus 6 history bits, <= 31 + 6 + 10*BITS bits -> 3 words (3-bit), 2 (2-bit)
        constexpr bool need_w2 = 37 + 10*BITS > 64;
        const int g0 = tile*16 + 2*(lane & 3);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int token = strip*16 + r*8 + (lane >> 2);
            const uint32_t b0   = ((uint32_t) token*D + (uint32_t) g0)*BITS;
            const uint32_t base = (b0 >= 6u ? b0 - 6u : 0u) >> 5;
            const uint32_t w0 = __ldg(p32 + base);
            const uint32_t w1 = __ldg(p32 + base + 1);
            const uint32_t w2 = need_w2 ? __ldg(p32 + base + 2) : 0u;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int ch = g0 + 8*j + e;
                    const uint32_t rel = b0 + (uint32_t) (8*j + e)*BITS - 32u*base;
                    const uint32_t win = ggml_sj_kvarn::trellis_lb_window_w<BITS>(w0, w1, w2, rel, ch & 127);
                    vals[(e << 2) | (j << 1) | r] = __ushort_as_half(fattn_sj_kvarn_trellis_cb_at<is_V>(win));
                }
            }
        }
    } else {
        // span per token: channels d0 and d0+8 plus 6 history bits, <= 31 + 6 + 9*BITS <= 64 bits -> 2 words
        static_assert(37 + 9*BITS <= 64, "V trellis span");
        const int d0 = tile*16 + (lane >> 2);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int token = strip*16 + 2*(j*4 + (lane & 3)) + e;
                const uint32_t b0   = ((uint32_t) token*D + (uint32_t) d0)*BITS;
                const uint32_t base = (b0 >= 6u ? b0 - 6u : 0u) >> 5;
                const uint32_t w0 = __ldg(p32 + base);
                const uint32_t w1 = __ldg(p32 + base + 1);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int ch = d0 + 8*r;
                    const uint32_t rel = b0 + (uint32_t) (8*r)*BITS - 32u*base;
                    const uint32_t win = ggml_sj_kvarn::trellis_lb_window_w<BITS>(w0, w1, 0u, rel, ch & 127);
                    vals[(e << 2) | (j << 1) | r] = __ushort_as_half(fattn_sj_kvarn_trellis_cb_at<is_V>(win));
                }
            }
        }
    }
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        q[l] = __halves2half2(vals[l], vals[l + 4]);
    }
}

struct fattn_sj_kvarn_lowbits_ctx {
    bool trellis;        // 2/3-bit trellis build (template bits_k | 8 or | 16): codebooks staged in fattn_sj_kvarn_cb_smem (#126)
    bool trellis_words;  // word-load trellis build (template bits_k | 8, default): fattn_sj_kvarn_trellis_lb_word_w
    const char * body;   // first record of this KV head; group g sits at body + g*rec_stride
    int S, cap, B, G;
    int bits_k, bits_v;
    int type_k, type_v;
    int sink_type, sink_stride;
    int64_t sink_head_delta_k, sink_head_delta_v;
    int body_type;
    int rec_stride;      // n_head_kv * rec_bytes
    const int32_t * table; // paged pool (multi-sequence cache): group g sits at record table[g]; nullptr = identity
    int k_scale, k_zero, k_tok, v_payload, v_ch, v_scale, v_zero;
    int k_payload = 0;
    bool stage_token_strip = false;
    int flags;           // desc[GGML_SJKVARN_DESC_FLAGS_FORK]: bit 0 = skip fully masked body tiles (GGML_SJKVARN_TILE_SKIP)
    // LLAMA_LSA_RESIDENT record pages (opt-in, nullptr otherwise): record r of this head sits in card slot page_table[r]
    // (page_card + slot*rec_stride) when that is >= 0, else in the pinned master at body + r*rec_stride
    const char * page_card;
    const int32_t * page_table;
    const char * page_stage; // GGML_CUDA_LSA_RESIDENT_STAGE: table entry -3 - k = stage index k (page_stage + k*rec_stride)
    const ggml_cuda_qsa_clock_map * page_map = nullptr; // compact-stage metadata only
    int page_head = 0;
    // GGML_SJKVARN_LIVE_TILES (opt-in, nullptr otherwise): [0] = count, then the physical KV tile ids that some query
    // row can see, ascending; the tile kernel's kb0 then counts list entries (flash_attn_ext_f16_iter maps it)
    const int * live_tiles = nullptr;
    // [RTBT4] staged trellis4 codebooks (bits_k | 32 build only), nullptr = the global tables
    const uint16_t * cb4 = nullptr;
};

// fork: descriptor entry 15 (zero in every writer, below GGML_SJKVARN_DESC_N_ENTRIES) carries per-call flags without a
// ggml.h change; must match llama-kv-cache.cpp
#define GGML_SJKVARN_DESC_FLAGS_FORK 15
static_assert(GGML_SJKVARN_DESC_FLAGS_FORK < GGML_SJKVARN_DESC_N_ENTRIES && GGML_SJKVARN_DESC_FLAGS_FORK > GGML_SJKVARN_DESC_TABLE,
              "the fork flags entry must be a spare fixed descriptor entry");
#define GGML_SJKVARN_FLAG_TILE_SKIP 1
#define GGML_SJKVARN_FLAG_STAGE_ALL 2

// record of group g of this stream: g itself, or the paged-pool slot of a multi-sequence cache (desc[GGML_SJKVARN_DESC_TABLE])
#ifndef FATTN_SJKVARN_REC_DEFINED
#define FATTN_SJKVARN_REC_DEFINED
template <typename ctx_t>
static __device__ __forceinline__ const char * fattn_sj_kvarn_rec(const ctx_t & kv, const int g) {
    return kv.body + (size_t) (kv.table ? kv.table[g] : g)*kv.rec_stride;
}
#endif

// low-bit record lookup: the paged-pool table, then the LSA resident slot if the record has one (same bytes either way)
static __device__ __forceinline__ const char * fattn_sj_kvarn_rec(const fattn_sj_kvarn_lowbits_ctx & kv, const int g) {
    const int r = kv.table ? kv.table[g] : g;
    if (kv.page_table != nullptr) {
        const int slot = kv.page_table[r];
        if (slot >= 0) {
            return kv.page_card + (size_t) slot*kv.rec_stride;
        }
        if (slot <= -3) { // staged for this resolve only (never written unless GGML_CUDA_LSA_RESIDENT_STAGE is set)
            return kv.page_stage + (size_t) (-3 - slot)*(GGML_CUDA_LSA_STAGE_STRIPS_KERNEL && kv.page_map ? kv.page_map->stage_stride : kv.rec_stride);
        }
    }
    if (kv.flags & GGML_SJKVARN_FLAG_STAGE_ALL) {
        __trap(); // LSA full-stage decode: record r has no device copy (no device printf here: it is inlined into every
                  // low-bit FA kernel and costs per-thread stack on the whole card)
    }
    return kv.body + (size_t) r*kv.rec_stride;
}

static __device__ __forceinline__ fattn_sj_kvarn_lowbits_ctx fattn_sj_kvarn_lowbits_make_ctx(
        const char * body, const int32_t * desc, const int z_KV, const int D, const int bits_k, const int bits_v, const size_t k_head_stride, const size_t v_head_stride, const int n_q = 0) {
    fattn_sj_kvarn_lowbits_ctx c;
    const int G         = desc[GGML_SJKVARN_DESC_G];
    const int rec_bytes = desc[GGML_SJKVARN_DESC_RECBYTES];
    c.trellis       = (bits_k & 24) != 0; // compile-time in every caller: bits_k | 8 word-load, | 16 byte-load trellis build
    // (bits_k | 32 = [RTBT4] trellis4 with staged tables: not a 2/3-bit trellis build, the kernel sets c.cb4)
    c.trellis_words = (bits_k & 8) != 0;
    c.bits_k = bits_k & 7;
    c.bits_v = bits_v;
    c.S          = desc[GGML_SJKVARN_DESC_S];
    c.cap        = desc[GGML_SJKVARN_DESC_CAP];
    c.B          = desc[GGML_SJKVARN_DESC_B];
    c.G          = G;
    c.body_type  = desc[GGML_SJKVARN_DESC_BODY_TYPE];
    c.type_k     = desc[GGML_SJKVARN_DESC_TYPE_K];
    c.type_v     = desc[GGML_SJKVARN_DESC_TYPE_V];
    c.sink_type  = desc[GGML_SJKVARN_DESC_SINK_TYPE];
    c.sink_stride = desc[GGML_SJKVARN_DESC_HKV]*D*sizeof(half);
    c.sink_head_delta_k = (int64_t) z_KV*((int64_t) D*sizeof(half) - (int64_t) k_head_stride);
    c.sink_head_delta_v = (int64_t) z_KV*((int64_t) D*sizeof(half) - (int64_t) v_head_stride);
    c.rec_stride = desc[GGML_SJKVARN_DESC_HKV] * rec_bytes;
    c.table      = desc[GGML_SJKVARN_DESC_TABLE] ? desc + GGML_SJKVARN_DESC_N_ENTRIES : nullptr;
    c.page_card  = nullptr;
    c.page_table = nullptr;
    c.page_stage = nullptr;
    c.flags = desc[GGML_SJKVARN_DESC_FLAGS_FORK];
    if ((reinterpret_cast<uintptr_t>(body) & 3) == 2) {
        // LLAMA_LSA_RESIDENT record pages (ggml_cuda_lsa_page_body): master in pinned host RAM, some records on the card
        const auto * map = reinterpret_cast<const ggml_cuda_qsa_clock_map *>(reinterpret_cast<uintptr_t>(body) & ~uintptr_t(3));
        body         = map->host;
        c.page_card  = map->card + (size_t) z_KV * rec_bytes;
        c.page_table = map->table;
        c.page_stage = map->stage ? map->stage + (size_t) z_KV * rec_bytes : nullptr;
        if (GGML_CUDA_LSA_STAGE_STRIPS_KERNEL && map->stage_stride) {
            c.page_map = map;
            c.page_head = z_KV;
            c.page_stage = map->stage + size_t(z_KV)*(map->stage_stride/map->heads);
        }
        if (map->stage_all && n_q > 0 && n_q <= 8) {
            c.flags |= GGML_SJKVARN_FLAG_TILE_SKIP | GGML_SJKVARN_FLAG_STAGE_ALL;
        }
    }
    c.body       = body + (size_t) z_KV * rec_bytes;
    const int k_row = D*c.bits_k/8;
    const int v_row = D*bits_v/8;
    c.v_payload = k_row*G;
    c.k_scale   = c.v_payload + v_row*G;
    c.k_zero    = c.k_scale + 2*D;
    c.k_tok     = c.k_zero  + 2*D;
    c.v_ch      = c.k_tok   + 2*G;
    c.v_scale   = c.v_ch    + 2*D;
    c.v_zero    = c.v_scale + 2*G;
    return c;
}

static __device__ __forceinline__ const char * fattn_sj_kvarn_lowbits_sink_row(
        const char * head, const fattn_sj_kvarn_lowbits_ctx & kv, const size_t row_stride, const int row, const bool is_v) {
    return head + (size_t) (kv.S + kv.cap)*row_stride +
        (is_v ? kv.sink_head_delta_v : kv.sink_head_delta_k) + (size_t) row*kv.sink_stride;
}

// Packed ring storage is decoded into registers or shared tiles. f16 and q8_0 only: the one caller
// (lowbits-stream ring fill) decodes tq6_0 rows itself with the warp-shuffle centroid table.
static __device__ __forceinline__ half2 fattn_sj_kvarn_lowbits_ring_pair(const char * row, const int pair, const int type) {
    if (type == GGML_TYPE_F16) {
        return ((const half2 *) row)[pair];
    }
    const block_q8_0 & b = ((const block_q8_0 *) row)[pair/(QK8_0/2)];
    const int i = 2*(pair%(QK8_0/2));
    return __hmul2(__half2half2(b.d), __floats2half2_rn((float) b.qs[i], (float) b.qs[i+1]));
}

typedef float (*vec_dot_KQ_t)(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8 , const void * __restrict__ Q_ds);

struct ggml_cuda_flash_attn_ext_f16_extra_data {
    uintptr_t K;
    uintptr_t V;
    uintptr_t end;
};

static inline ggml_cuda_flash_attn_ext_f16_extra_data ggml_cuda_flash_attn_ext_get_f16_extra_data(
        const ggml_tensor * dst, const bool need_f16_K, const bool need_f16_V) {
    GGML_ASSERT(dst->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    GGML_ASSERT(K != nullptr);
    GGML_ASSERT(V != nullptr);

    const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));

    ggml_cuda_flash_attn_ext_f16_extra_data data = {};
    data.end = (uintptr_t) dst->data + ggml_nbytes(dst);

    if (need_f16_K && K->type != GGML_TYPE_F16) {
        data.end = GGML_PAD(data.end, 128);
        data.K   = data.end;
        data.end += ggml_nelements(K)*ggml_type_size(GGML_TYPE_F16);
    }

    if (need_f16_V && V->type != GGML_TYPE_F16) {
        if (V_is_K_view) {
            data.V = data.K;
        } else {
            data.end = GGML_PAD(data.end, 128);
            data.V   = data.end;
            data.end += ggml_nelements(V)*ggml_type_size(GGML_TYPE_F16);
        }
    }

    return data;
}

template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_f16(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8 , const void * __restrict__ Q_ds_v) {

    const half2 * K_h2 = (const half2 *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D/2; k_KQ_0 += nthreads*cpy_ne) {
        __align__(16) half2 tmp[cpy_ne];
        ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, K_h2 + k_KQ_0 + (threadIdx.x % nthreads)*cpy_ne);
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < cpy_ne; ++k_KQ_1) {
#ifdef V_DOT2_F32_F16_AVAILABLE
            ggml_cuda_mad(sum,                tmp[k_KQ_1] , ((const half2  *) Q_v)[k_KQ_0/nthreads + k_KQ_1]);
#else
            ggml_cuda_mad(sum, __half22float2(tmp[k_KQ_1]), ((const float2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1]);
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }

    return sum;
}

template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_bf16(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8 , const void * __restrict__ Q_ds_v) {

    const nv_bfloat162 * K_bf16 = (const nv_bfloat162 *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D/2; k_KQ_0 += nthreads*cpy_ne) {
        __align__(16) nv_bfloat162 tmp[cpy_ne];
        ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, K_bf16 + k_KQ_0 + (threadIdx.x % nthreads)*cpy_ne);
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < cpy_ne; ++k_KQ_1) {
#ifdef V_DOT2_F32_F16_AVAILABLE
            // FIXME replace macros in vector FA kernel with templating and use FP32 for BF16
            ggml_cuda_mad(sum, ggml_cuda_cast<float2>(tmp[k_KQ_1]), __half22float2(((const half2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1]));
#else
            ggml_cuda_mad(sum, ggml_cuda_cast<float2>(tmp[k_KQ_1]), ((const float2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1]);
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }

    return sum;
}

template<int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q4_0(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_q4_0 * K_q4_0 = (const block_q4_0 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib    = k_KQ /  QI8_1;
        const int iqs4  = k_KQ %  QI4_0;
        const int shift = k_KQ & (QI8_1/2);

        int v;
        ggml_cuda_memcpy_1<sizeof(int), 2>(&v, K_q4_0[ib].qs + sizeof(int)*iqs4);
        v = (v >> shift) & 0x0F0F0F0F;
        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(v, u, 0);

        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];
        sum += __half2float(K_q4_0[ib].d) * (sumi*Q_ds.x - (8/QI8_1)*Q_ds.y);
    }

    return sum;
}

template<int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q4_1(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_q4_1 * K_q4_1 = (const block_q4_1 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib    = k_KQ /  QI8_1;
        const int iqs4  = k_KQ %  QI4_1;
        const int shift = k_KQ & (QI8_1/2);

        int v;
        ggml_cuda_memcpy_1<sizeof(int)>(&v, K_q4_1[ib].qs + sizeof(int)*iqs4);
        v = (v >> shift) & 0x0F0F0F0F;
        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(v, u, 0);

        const float2 K_dm = __half22float2(K_q4_1[ib].dm);
        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];

        sum += K_dm.x*Q_ds.x*sumi + K_dm.y*Q_ds.y/QI8_1;
    }

    return sum;
}

template<int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q5_0(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_q5_0 * K_q5_0 = (const block_q5_0 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib    = k_KQ /  QI8_1;
        const int iqs4  = k_KQ %  QI5_0;
        const int iqs8  = k_KQ %  QI8_1;
        const int shift = k_KQ & (QI8_1/2);

        int v;
        ggml_cuda_memcpy_1<sizeof(int), 2>(&v, K_q5_0[ib].qs + sizeof(int)*iqs4);
        v = (v >> shift) & 0x0F0F0F0F;

        {
            int vh;
            ggml_cuda_memcpy_1<sizeof(int), 2>(&vh, K_q5_0[ib].qh);
            vh >>= iqs8 * QI5_0;

            v |= (vh <<  4) & 0x00000010; // 0 ->  4
            v |= (vh << 11) & 0x00001000; // 1 -> 12
            v |= (vh << 18) & 0x00100000; // 2 -> 20
            v |= (vh << 25) & 0x10000000; // 3 -> 28
        }

        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(v, u, 0);

        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];

        sum += __half2float(K_q5_0[ib].d) * (sumi*Q_ds.x - (16/QI8_1)*Q_ds.y);
    }

    return sum;
}

template<int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q5_1(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_q5_1 * K_q5_1 = (const block_q5_1 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib    = k_KQ /  QI8_1;
        const int iqs4  = k_KQ %  QI5_1;
        const int iqs8  = k_KQ %  QI8_1;
        const int shift = k_KQ & (QI8_1/2);

        int v;
        ggml_cuda_memcpy_1<sizeof(int)>(&v, K_q5_1[ib].qs + sizeof(int)*iqs4);
        v = (v >> shift) & 0x0F0F0F0F;

        {
            int vh;
            ggml_cuda_memcpy_1<sizeof(int)>(&vh, K_q5_1[ib].qh);
            vh >>= iqs8 * QI5_0;

            v |= (vh <<  4) & 0x00000010; // 0 ->  4
            v |= (vh << 11) & 0x00001000; // 1 -> 12
            v |= (vh << 18) & 0x00100000; // 2 -> 20
            v |= (vh << 25) & 0x10000000; // 3 -> 28
        }

        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(v, u, 0);

        const float2 K_dm = __half22float2(K_q5_1[ib].dm);
        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];

        sum += K_dm.x*Q_ds.x*sumi + K_dm.y*Q_ds.y/QI8_1;
    }

    return sum;
}

template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q8_0(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_q8_0 * K_q8_0 = (const block_q8_0 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib  = k_KQ / QI8_0;
        const int iqs = k_KQ % QI8_0;

        int v;
        ggml_cuda_memcpy_1<sizeof(v), 2>(&v, K_q8_0[ib].qs + 4*iqs);

        const float2 * Q_ds = (const float2 *) Q_ds_v;
        const float Q_d = Q_ds[k_KQ_0/nthreads].x;

        sum += vec_dot_q8_0_q8_1_impl<float, 1>(&v, &Q_q8[k_KQ_0/nthreads], K_q8_0[ib].d, Q_d);
    }

    return sum;
}

// Turbo3 KQ dot product: dequantize K from turbo3 blocks, dot with Q (float2/half2)
// Uses float Q path (like f16), not q8_1 integer path.
// Q_v is half2[] or float2[] with D/2 pairs, partitioned nthreads-strided.
//
// Matches the f16 pattern: outer loop steps by nthreads*cpy_ne, inner loop
// processes cpy_ne pairs per thread per iteration so Q_v and K indices stay aligned.
// elem0 = 2*k_KQ is always even, so elem0 and elem0+1 always share the same
// turbo3 block (ib), qs byte, and signs byte — loaded once per pair.
template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_turbo3_0(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_turbo3_0 * K_turbo = (const block_turbo3_0 *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D/2; k_KQ_0 += nthreads*cpy_ne) {
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < cpy_ne; ++k_KQ_1) {
            const int k_KQ = k_KQ_0 + (threadIdx.x % nthreads)*cpy_ne + k_KQ_1;

            // elem0 is always even; elem0 and elem1 are always in the same block,
            // the same qs byte (j0%4 ∈ {0,2}), and the same signs byte (j0%8 ∈ {0,2,4,6}).
            const int elem0 = k_KQ * 2;                  // always even
            const int ib    = elem0 / QK_TURBO3;          // shared block index
            const int j0    = elem0 % QK_TURBO3;          // always even, 0..30

            // Single loads for the shared block fields
            const float     norm     = __half2float(K_turbo[ib].norm);
            const uint8_t   qs_byte  = K_turbo[ib].qs[j0 / 4];      // covers both j0 and j0+1
            const uint8_t   sgn_byte = K_turbo[ib].signs[j0 / 8];   // covers both j0 and j0+1

            // Extract 3-bit indices for elem0 and elem1 from shared bytes
            const int     shift  = (j0 % 4) * 2;                     // 0 or 4
            const uint8_t idx0   = ((qs_byte >> shift)     & 0x3) | (((sgn_byte >> (j0 % 8))     & 0x1) << 2);
            const uint8_t idx1   = ((qs_byte >> (shift+2)) & 0x3) | (((sgn_byte >> (j0 % 8 + 1)) & 0x1) << 2);

            float2 kv;
            kv.x = TURBO_CENTROIDS_3BIT[idx0] * norm;
            kv.y = TURBO_CENTROIDS_3BIT[idx1] * norm;

#ifdef V_DOT2_F32_F16_AVAILABLE
            const half2 qv = ((const half2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1];
            ggml_cuda_mad(sum, make_float2(kv.x, kv.y), __half22float2(qv));
#else
            const float2 qv = ((const float2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1];
            sum += kv.x * qv.x + kv.y * qv.y;
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }

    return sum;
}

// Turbo2 KQ dot product: dequantize K from turbo2 blocks, dot with Q (float2/half2)
// Same structure as turbo3 but reads 2-bit indices from qs only (no signs).
template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_turbo2_0(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_turbo2_0 * K_turbo = (const block_turbo2_0 *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D/2; k_KQ_0 += nthreads*cpy_ne) {
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < cpy_ne; ++k_KQ_1) {
            const int k_KQ = k_KQ_0 + (threadIdx.x % nthreads)*cpy_ne + k_KQ_1;

            const int elem0 = k_KQ * 2;
            const int ib    = elem0 / QK_TURBO2;
            const int j0    = elem0 % QK_TURBO2;

            const float     norm     = __half2float(K_turbo[ib].norm);
            const uint8_t   qs_byte  = K_turbo[ib].qs[j0 / 4];

            const int     shift  = (j0 % 4) * 2;
            const uint8_t idx0   = (qs_byte >> shift)     & 0x3;
            const uint8_t idx1   = (qs_byte >> (shift+2)) & 0x3;

            float2 kv;
            kv.x = TURBO_CENTROIDS_2BIT[idx0] * norm;
            kv.y = TURBO_CENTROIDS_2BIT[idx1] * norm;

#ifdef V_DOT2_F32_F16_AVAILABLE
            const half2 qv = ((const half2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1];
            ggml_cuda_mad(sum, make_float2(kv.x, kv.y), __half22float2(qv));
#else
            const float2 qv = ((const float2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1];
            sum += kv.x * qv.x + kv.y * qv.y;
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }

    return sum;
}

// Turbo4 KQ dot product: dequantize K from turbo4 blocks, dot with Q (float2/half2)
// 4-bit nibble packed: qs[j/2] >> ((j%2)*4) & 0xF
template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_turbo4_0(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_turbo4_0 * K_turbo = (const block_turbo4_0 *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D/2; k_KQ_0 += nthreads*cpy_ne) {
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < cpy_ne; ++k_KQ_1) {
            const int k_KQ = k_KQ_0 + (threadIdx.x % nthreads)*cpy_ne + k_KQ_1;

            const int elem0 = k_KQ * 2;                   // always even
            const int ib    = elem0 / QK_TURBO4;           // block index
            const int j0    = elem0 % QK_TURBO4;           // always even

            const float   norm    = __half2float(K_turbo[ib].norm);
            // Both j0 and j0+1 are adjacent nibbles: j0/2 == (j0+1)/2 when j0 is even
            const uint8_t qs_byte = K_turbo[ib].qs[j0 / 2];

            const uint8_t idx0 = (qs_byte >> 0) & 0xF;    // low nibble = j0
            const uint8_t idx1 = (qs_byte >> 4) & 0xF;    // high nibble = j0+1

            float2 kv;
            kv.x = TURBO_CENTROIDS_4BIT[idx0] * norm;
            kv.y = TURBO_CENTROIDS_4BIT[idx1] * norm;

#ifdef V_DOT2_F32_F16_AVAILABLE
            const half2 qv = ((const half2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1];
            ggml_cuda_mad(sum, make_float2(kv.x, kv.y), __half22float2(qv));
#else
            const float2 qv = ((const float2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1];
            sum += kv.x * qv.x + kv.y * qv.y;
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }

    return sum;
}

// TQ6 KQ dot product: dequantize K from tq6 blocks, dot with Q (float2/half2)
// 6-bit code = low nibble in qs[j/2] + high 2 bits in qh[j/4]. elem0 is even, so elem0
// and elem0+1 share one qs byte and one qh byte, same pair structure as turbo4.
template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_tq6_0(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_tq6_0 * K_tq6 = (const block_tq6_0 *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D/2; k_KQ_0 += nthreads*cpy_ne) {
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < cpy_ne; ++k_KQ_1) {
            const int k_KQ = k_KQ_0 + (threadIdx.x % nthreads)*cpy_ne + k_KQ_1;

            const int elem0 = k_KQ * 2;                   // always even
            const int ib    = elem0 / QK_TQ6;              // block index
            const int j0    = elem0 % QK_TQ6;              // always even

            const float   norm    = __half2float(K_tq6[ib].norm);
            const uint8_t qs_byte = K_tq6[ib].qs[j0 / 2];  // low nibbles of j0 and j0+1
            const uint8_t qh_byte = K_tq6[ib].qh[j0 / 4];  // high 2 bits of j0 .. j0+3

            const int     hshift = (j0 % 4) * 2;           // 0 or 4
            const uint8_t idx0 = ((qs_byte >> 0) & 0xF) | (((qh_byte >> hshift)       & 0x3) << 4);
            const uint8_t idx1 = ((qs_byte >> 4) & 0xF) | (((qh_byte >> (hshift + 2)) & 0x3) << 4);

            float2 kv;
            kv.x = TQ6_CENTROIDS[idx0] * norm;
            kv.y = TQ6_CENTROIDS[idx1] * norm;

#ifdef V_DOT2_F32_F16_AVAILABLE
            const half2 qv = ((const half2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1];
            ggml_cuda_mad(sum, make_float2(kv.x, kv.y), __half22float2(qv));
#else
            const float2 qv = ((const float2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1];
            sum += kv.x * qv.x + kv.y * qv.y;
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }

    return sum;
}

// TQ5 KQ dot product: dequantize K from tq5 blocks, dot with Q (float2/half2)
// 5-bit code = low nibble in qs[j/2] + high bit in qh[j/8] (bit j%8). elem0 is even, so
// elem0 and elem0+1 share one qs byte and one qh byte, same pair structure as tq6.
template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_tq5_0(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_tq5_0 * K_tq5 = (const block_tq5_0 *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D/2; k_KQ_0 += nthreads*cpy_ne) {
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < cpy_ne; ++k_KQ_1) {
            const int k_KQ = k_KQ_0 + (threadIdx.x % nthreads)*cpy_ne + k_KQ_1;

            const int elem0 = k_KQ * 2;                   // always even
            const int ib    = elem0 / QK_TQ5;              // block index
            const int j0    = elem0 % QK_TQ5;              // always even

            const float   norm    = __half2float(K_tq5[ib].norm);
            const uint8_t qs_byte = K_tq5[ib].qs[j0 / 2];  // magnitude nibbles of j0 and j0+1
            const uint8_t qh_byte = K_tq5[ib].qh[j0 / 8];  // sign bits of j0 .. j0+7

            const int     hshift = j0 % 8;                 // even, 0..6
            const uint8_t idx0 = tq5_sm_to_code((qs_byte >> 0) & 0xF, (qh_byte >> hshift)       & 0x1);
            const uint8_t idx1 = tq5_sm_to_code((qs_byte >> 4) & 0xF, (qh_byte >> (hshift + 1)) & 0x1);

            float2 kv;
            kv.x = TQ5_CENTROIDS[idx0] * norm;
            kv.y = TQ5_CENTROIDS[idx1] * norm;

#ifdef V_DOT2_F32_F16_AVAILABLE
            const half2 qv = ((const half2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1];
            ggml_cuda_mad(sum, make_float2(kv.x, kv.y), __half22float2(qv));
#else
            const float2 qv = ((const float2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1];
            sum += kv.x * qv.x + kv.y * qv.y;
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }

    return sum;
}

template <typename Tds, int ni>
static __device__ __forceinline__ void quantize_q8_1_to_shared(
    const float * __restrict__ x, const float scale, int * __restrict__ yq32, void * __restrict__ yds) {

    float vals[sizeof(int)] = {0.0f};
#pragma unroll
    for (int l = 0; l < int(sizeof(int)); ++l) {
        vals[l] = (ni == WARP_SIZE || threadIdx.x < ni) ? scale * x[4*threadIdx.x + l] : 0.0f;
    }

    float amax = fabsf(vals[0]);
    float sum  = vals[0];
#pragma unroll
    for (int l = 1; l < int(sizeof(int)); ++l) {
        amax = fmaxf(amax, fabsf(vals[l]));
        sum += vals[l];
    }
#pragma unroll
    for (int mask = QI8_1/2; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, mask, 32));
        sum +=             __shfl_xor_sync(0xFFFFFFFF, sum,  mask, 32);
    }

    const float d = amax / 127;
    int q32 = 0;
    int8_t * q8 = (int8_t *) &q32;

    if (d != 0.0f) {
#pragma unroll
        for (int l = 0; l < int(sizeof(int)); ++l) {
            q8[l] = roundf(vals[l] / d);
        }
    }

    yq32[threadIdx.x] = q32;
    if (threadIdx.x % QI8_1 == 0 && (ni == WARP_SIZE || threadIdx.x < ni)) {
        if (std::is_same<Tds, half2>::value) {
            ((half2  *) yds)[threadIdx.x/QI8_1] =  make_half2(d, sum);
        } else {
            ((float2 *) yds)[threadIdx.x/QI8_1] = make_float2(d, sum);
        }
    }
}

typedef void (*dequantize_V_t)(const void *, void *, const int64_t);

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_f16(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    if constexpr (std::is_same_v<T, half>) {
        ggml_cuda_memcpy_1<ne*sizeof(half)>(dst, (const half *) vx + i0);
    } else if constexpr (std::is_same_v<T, float>) {
        static_assert(ne % 2 == 0, "bad ne");
        __align__(16) half2 tmp[ne/2];
        ggml_cuda_memcpy_1<ne*sizeof(half)>(tmp, (const half *) vx + i0);
        float2 * dst_f2 = (float2 *) dst;
#pragma unroll
        for (int l = 0; l < ne/2; ++l) {
            dst_f2[l] = __half22float2(tmp[l]);
        }
    } else {
        static_assert(std::is_same_v<T, void>, "unsupported type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_bf16(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    static_assert(std::is_same_v<T, float>, "BF16 V dequantization only supports float output");
    static_assert(ne % 2 == 0, "bad ne");
    __align__(16) nv_bfloat162 tmp[ne/2];
    ggml_cuda_memcpy_1<ne*sizeof(nv_bfloat16)>(tmp, (const nv_bfloat16 *) vx + i0);
    float2 * dst_f2 = (float2 *) dst;
#pragma unroll
    for (int l = 0; l < ne/2; ++l) {
        dst_f2[l] = ggml_cuda_cast<float2>(tmp[l]);
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q4_0(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_q4_0 * x = (const block_q4_0 *) vx;

    const int64_t ib    =  i0          /  QK4_0;
    const int     iqs   =  i0          % (QK4_0/2);
    const int     shift = (i0 % QK4_0) / (QK4_0/2);

    int q;
    static_assert(ne == 2 || ne == 4, "bad ne");
    ggml_cuda_memcpy_1<ne, 2>(&q, x[ib].qs + iqs);
    q >>= 4*shift;
    q &= 0x0F0F0F0F;
    q = __vsubss4(q, 0x08080808);

    const int8_t * q8 = (const int8_t *) &q;

#ifdef FP16_AVAILABLE
    if constexpr (std::is_same_v<T, half>) {
        const half2 d = __half2half2(x[ib].d);

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]);
        }
    } else
#endif // FP16_AVAILABLE
    if constexpr (std::is_same_v<T, float>) {
        const float d = x[ib].d;

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = d * q8[l];
        }
    } else {
        static_assert(std::is_same_v<T, void>, "bad type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q4_1(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_q4_1 * x = (const block_q4_1 *) vx;

    const int64_t ib    =  i0          /  QK4_1;
    const int     iqs   =  i0          % (QK4_1/2);
    const int     shift = (i0 % QK4_1) / (QK4_1/2);

    int q;
    static_assert(ne == 2 || ne == 4, "bad ne");
    ggml_cuda_memcpy_1<ne>(&q, x[ib].qs + iqs);
    q >>= 4*shift;
    q &= 0x0F0F0F0F;

    const int8_t * q8 = (const int8_t *) &q;

#ifdef FP16_AVAILABLE
    if constexpr (std::is_same_v<T, half>) {
        const half2 dm = x[ib].dm;
        const half2 d  = __half2half2( __low2half(dm));
        const half2 m  = __half2half2(__high2half(dm));

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]) + m;
        }
    } else
#endif // FP16_AVAILABLE
    if constexpr (std::is_same_v<T, float>) {
        const float2 dm = __half22float2(x[ib].dm);

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = dm.x * q8[l] + dm.y;
        }
    } else {
        static_assert(std::is_same_v<T, void>, "bad type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q5_0(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_q5_0 * x = (const block_q5_0 *) vx;

    const int64_t ib    =  i0          /  QK5_0;
    const int     idq   =  i0          %  QK5_0;
    const int     iqs   =  i0          % (QK5_0/2);
    const int     shift = (i0 % QK5_0) / (QK5_0/2);

    int q;
    static_assert(ne == 2 || ne == 4, "bad ne");
    ggml_cuda_memcpy_1<ne, 2>(&q, x[ib].qs + iqs);
    q >>= 4*shift;
    q &= 0x0F0F0F0F;

    {
        int qh;
        ggml_cuda_memcpy_1<ne, 2>(&qh, x[ib].qh);
#pragma unroll
        for (int l = 0; l < ne; ++l) {
            q |= ((qh >> (idq + l)) & 0x00000001) << (8*l + 4);
        }
    }

    q = __vsubss4(q, 0x10101010);

    const int8_t * q8 = (const int8_t *) &q;

#ifdef FP16_AVAILABLE
    if constexpr (std::is_same_v<T, half>) {
        const half2 d = __half2half2(x[ib].d);

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]);
        }
    } else
#endif // FP16_AVAILABLE
    if constexpr (std::is_same_v<T, float>) {
        const float d = x[ib].d;

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = d * q8[l];
        }
    } else {
        static_assert(std::is_same_v<T, void>, "bad type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q5_1(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_q5_1 * x = (const block_q5_1 *) vx;

    const int64_t ib    =  i0          /  QK5_1;
    const int     idq   =  i0          %  QK5_1;
    const int     iqs   =  i0          % (QK5_1/2);
    const int     shift = (i0 % QK5_1) / (QK5_1/2);

    int q;
    static_assert(ne == 2 || ne == 4, "bad ne");
    ggml_cuda_memcpy_1<ne>(&q, x[ib].qs + iqs);
    q >>= 4*shift;
    q &= 0x0F0F0F0F;

    {
        int qh;
        ggml_cuda_memcpy_1<ne>(&qh, x[ib].qh);
#pragma unroll
        for (int l = 0; l < ne; ++l) {
            q |= ((qh >> (idq + l)) & 0x00000001) << (8*l + 4);
        }
    }

    const int8_t * q8 = (const int8_t *) &q;

#ifdef FP16_AVAILABLE
    if constexpr (std::is_same_v<T, half>) {
        const half2 dm = x[ib].dm;
        const half2 d  = __half2half2( __low2half(dm));
        const half2 m  = __half2half2(__high2half(dm));

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]) + m;
        }
    } else
#endif // FP16_AVAILABLE
    if constexpr (std::is_same_v<T, float>) {
        const float2 dm = __half22float2(x[ib].dm);

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = dm.x * q8[l] + dm.y;
        }
    } else {
        static_assert(std::is_same_v<T, void>, "bad type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q8_0(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_q8_0 * x = (const block_q8_0 *) vx;

    const int64_t ib  = i0 / QK8_0;
    const int     iqs = i0 % QK8_0;

    static_assert(ne % 2 == 0, "bad ne");
    int8_t qs[ne];
    ggml_cuda_memcpy_1<ne, 2>(qs, x[ib].qs + iqs);

#ifdef FP16_AVAILABLE
    if constexpr (std::is_same<T, half>::value) {
        const half2 d = __half2half2(x[ib].d);

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(qs[l0 + 0], qs[l0 + 1]);
        }
    } else
#endif // FP16_AVAILABLE
    if constexpr (std::is_same<T, float>::value) {
        const float d = x[ib].d;

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = d * qs[l];
        }
    } else {
        static_assert(std::is_same_v<T, void>, "unsupported type");
    }
}

// Turbo3 V dequantize: extract `ne` float/half values at position i0.
//
// Optimised for the ne==4 path (used by the VEC kernel with turbo3 V):
// i0 is always a multiple of 4 from the VEC kernel access pattern, so all 4
// elements share one qs byte and one signs byte — we load each once.
template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_turbo3_0(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_turbo3_0 * x = (const block_turbo3_0 *) vx;

    const int64_t ib   = i0 / QK_TURBO3;
    const int     j0   = i0 % QK_TURBO3;
    const float   norm = __half2float(x[ib].norm);

    static_assert(ne == 2 || ne == 4, "bad ne");

    if constexpr (ne == 4) {
        // When j0 % 4 == 0 (always true from VEC kernel), all 4 elements share one
        // qs byte (4 elements per byte) and one signs byte (8 elements per byte).
        const uint8_t qs_byte  = x[ib].qs[j0 / 4];
        const uint8_t sgn_byte = x[ib].signs[j0 / 8];
        const int     shift_s  = j0 % 8;   // 0 or 4

        const uint8_t idx0 = ((qs_byte >> 0) & 0x3) | (((sgn_byte >> (shift_s+0)) & 0x1) << 2);
        const uint8_t idx1 = ((qs_byte >> 2) & 0x3) | (((sgn_byte >> (shift_s+1)) & 0x1) << 2);
        const uint8_t idx2 = ((qs_byte >> 4) & 0x3) | (((sgn_byte >> (shift_s+2)) & 0x1) << 2);
        const uint8_t idx3 = ((qs_byte >> 6) & 0x3) | (((sgn_byte >> (shift_s+3)) & 0x1) << 2);

#ifdef FP16_AVAILABLE
        if constexpr (std::is_same_v<T, half>) {
            ((half2 *) dst)[0] = make_half2(
                __float2half(TURBO_CENTROIDS_3BIT[idx0] * norm),
                __float2half(TURBO_CENTROIDS_3BIT[idx1] * norm));
            ((half2 *) dst)[1] = make_half2(
                __float2half(TURBO_CENTROIDS_3BIT[idx2] * norm),
                __float2half(TURBO_CENTROIDS_3BIT[idx3] * norm));
        } else
#endif // FP16_AVAILABLE
        if constexpr (std::is_same_v<T, float>) {
            ((float2 *) dst)[0] = make_float2(
                TURBO_CENTROIDS_3BIT[idx0] * norm,
                TURBO_CENTROIDS_3BIT[idx1] * norm);
            ((float2 *) dst)[1] = make_float2(
                TURBO_CENTROIDS_3BIT[idx2] * norm,
                TURBO_CENTROIDS_3BIT[idx3] * norm);
        } else {
            static_assert(std::is_same_v<T, void>, "unsupported type");
        }
    } else { // ne == 2
#ifdef FP16_AVAILABLE
        if constexpr (std::is_same_v<T, half>) {
            float v0 = turbo3_dequant_element(&x[ib], j0,   norm);
            float v1 = turbo3_dequant_element(&x[ib], j0+1, norm);
            ((half2 *) dst)[0] = make_half2(__float2half(v0), __float2half(v1));
        } else
#endif // FP16_AVAILABLE
        if constexpr (std::is_same_v<T, float>) {
            ((float *) dst)[0] = turbo3_dequant_element(&x[ib], j0,   norm);
            ((float *) dst)[1] = turbo3_dequant_element(&x[ib], j0+1, norm);
        } else {
            static_assert(std::is_same_v<T, void>, "unsupported type");
        }
    }
}

// Turbo2 V dequantize: extract `ne` float/half values at position i0.
template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_turbo2_0(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_turbo2_0 * x = (const block_turbo2_0 *) vx;

    const int64_t ib   = i0 / QK_TURBO2;
    const int     j0   = i0 % QK_TURBO2;
    const float   norm = __half2float(x[ib].norm);

    static_assert(ne == 2 || ne == 4, "bad ne");

    if constexpr (ne == 4) {
        const uint8_t qs_byte = x[ib].qs[j0 / 4];

        const uint8_t idx0 = (qs_byte >> 0) & 0x3;
        const uint8_t idx1 = (qs_byte >> 2) & 0x3;
        const uint8_t idx2 = (qs_byte >> 4) & 0x3;
        const uint8_t idx3 = (qs_byte >> 6) & 0x3;

#ifdef FP16_AVAILABLE
        if constexpr (std::is_same_v<T, half>) {
            ((half2 *) dst)[0] = make_half2(
                __float2half(TURBO_CENTROIDS_2BIT[idx0] * norm),
                __float2half(TURBO_CENTROIDS_2BIT[idx1] * norm));
            ((half2 *) dst)[1] = make_half2(
                __float2half(TURBO_CENTROIDS_2BIT[idx2] * norm),
                __float2half(TURBO_CENTROIDS_2BIT[idx3] * norm));
        } else
#endif // FP16_AVAILABLE
        if constexpr (std::is_same_v<T, float>) {
            ((float2 *) dst)[0] = make_float2(
                TURBO_CENTROIDS_2BIT[idx0] * norm,
                TURBO_CENTROIDS_2BIT[idx1] * norm);
            ((float2 *) dst)[1] = make_float2(
                TURBO_CENTROIDS_2BIT[idx2] * norm,
                TURBO_CENTROIDS_2BIT[idx3] * norm);
        } else {
            static_assert(std::is_same_v<T, void>, "unsupported type");
        }
    } else { // ne == 2
#ifdef FP16_AVAILABLE
        if constexpr (std::is_same_v<T, half>) {
            float v0 = turbo2_dequant_element(&x[ib], j0,   norm);
            float v1 = turbo2_dequant_element(&x[ib], j0+1, norm);
            ((half2 *) dst)[0] = make_half2(__float2half(v0), __float2half(v1));
        } else
#endif // FP16_AVAILABLE
        if constexpr (std::is_same_v<T, float>) {
            ((float *) dst)[0] = turbo2_dequant_element(&x[ib], j0,   norm);
            ((float *) dst)[1] = turbo2_dequant_element(&x[ib], j0+1, norm);
        } else {
            static_assert(std::is_same_v<T, void>, "unsupported type");
        }
    }
}

// Turbo4 V dequantize: extract `ne` float/half values at position i0.
// 4-bit nibble packed, block size 128.
template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_turbo4_0(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_turbo4_0 * x = (const block_turbo4_0 *) vx;

    const int64_t ib   = i0 / QK_TURBO4;
    const int     j0   = i0 % QK_TURBO4;
    const float   norm = __half2float(x[ib].norm);

    static_assert(ne == 2 || ne == 4 || ne == 8, "bad ne");

    if constexpr (ne == 4) {
        // j0 is always a multiple of 4 from the VEC kernel access pattern.
        // 4 consecutive elements span 2 qs bytes: j0/2 and j0/2+1.
        const uint8_t qs_byte0 = x[ib].qs[j0 / 2];      // elements j0, j0+1
        const uint8_t qs_byte1 = x[ib].qs[j0 / 2 + 1];  // elements j0+2, j0+3

        const uint8_t idx0 = (qs_byte0 >> 0) & 0xF;
        const uint8_t idx1 = (qs_byte0 >> 4) & 0xF;
        const uint8_t idx2 = (qs_byte1 >> 0) & 0xF;
        const uint8_t idx3 = (qs_byte1 >> 4) & 0xF;

#ifdef FP16_AVAILABLE
        if constexpr (std::is_same_v<T, half>) {
            ((half2 *) dst)[0] = make_half2(
                __float2half(TURBO_CENTROIDS_4BIT[idx0] * norm),
                __float2half(TURBO_CENTROIDS_4BIT[idx1] * norm));
            ((half2 *) dst)[1] = make_half2(
                __float2half(TURBO_CENTROIDS_4BIT[idx2] * norm),
                __float2half(TURBO_CENTROIDS_4BIT[idx3] * norm));
        } else
#endif // FP16_AVAILABLE
        if constexpr (std::is_same_v<T, float>) {
            ((float2 *) dst)[0] = make_float2(
                TURBO_CENTROIDS_4BIT[idx0] * norm,
                TURBO_CENTROIDS_4BIT[idx1] * norm);
            ((float2 *) dst)[1] = make_float2(
                TURBO_CENTROIDS_4BIT[idx2] * norm,
                TURBO_CENTROIDS_4BIT[idx3] * norm);
        } else {
            static_assert(std::is_same_v<T, void>, "unsupported type");
        }
    } else if constexpr (ne == 8) {
        // j0 is always a multiple of 8 from the VEC kernel access pattern.
        // 8 consecutive elements span 4 qs bytes: j0/2 .. j0/2+3.
        const uint8_t qs_byte0 = x[ib].qs[j0 / 2];
        const uint8_t qs_byte1 = x[ib].qs[j0 / 2 + 1];
        const uint8_t qs_byte2 = x[ib].qs[j0 / 2 + 2];
        const uint8_t qs_byte3 = x[ib].qs[j0 / 2 + 3];

        const uint8_t idx0 = (qs_byte0 >> 0) & 0xF;
        const uint8_t idx1 = (qs_byte0 >> 4) & 0xF;
        const uint8_t idx2 = (qs_byte1 >> 0) & 0xF;
        const uint8_t idx3 = (qs_byte1 >> 4) & 0xF;
        const uint8_t idx4 = (qs_byte2 >> 0) & 0xF;
        const uint8_t idx5 = (qs_byte2 >> 4) & 0xF;
        const uint8_t idx6 = (qs_byte3 >> 0) & 0xF;
        const uint8_t idx7 = (qs_byte3 >> 4) & 0xF;

#ifdef FP16_AVAILABLE
        if constexpr (std::is_same_v<T, half>) {
            ((half2 *) dst)[0] = make_half2(
                __float2half(TURBO_CENTROIDS_4BIT[idx0] * norm),
                __float2half(TURBO_CENTROIDS_4BIT[idx1] * norm));
            ((half2 *) dst)[1] = make_half2(
                __float2half(TURBO_CENTROIDS_4BIT[idx2] * norm),
                __float2half(TURBO_CENTROIDS_4BIT[idx3] * norm));
            ((half2 *) dst)[2] = make_half2(
                __float2half(TURBO_CENTROIDS_4BIT[idx4] * norm),
                __float2half(TURBO_CENTROIDS_4BIT[idx5] * norm));
            ((half2 *) dst)[3] = make_half2(
                __float2half(TURBO_CENTROIDS_4BIT[idx6] * norm),
                __float2half(TURBO_CENTROIDS_4BIT[idx7] * norm));
        } else
#endif // FP16_AVAILABLE
        if constexpr (std::is_same_v<T, float>) {
            ((float2 *) dst)[0] = make_float2(
                TURBO_CENTROIDS_4BIT[idx0] * norm,
                TURBO_CENTROIDS_4BIT[idx1] * norm);
            ((float2 *) dst)[1] = make_float2(
                TURBO_CENTROIDS_4BIT[idx2] * norm,
                TURBO_CENTROIDS_4BIT[idx3] * norm);
            ((float2 *) dst)[2] = make_float2(
                TURBO_CENTROIDS_4BIT[idx4] * norm,
                TURBO_CENTROIDS_4BIT[idx5] * norm);
            ((float2 *) dst)[3] = make_float2(
                TURBO_CENTROIDS_4BIT[idx6] * norm,
                TURBO_CENTROIDS_4BIT[idx7] * norm);
        } else {
            static_assert(std::is_same_v<T, void>, "unsupported type");
        }
    } else { // ne == 2
#ifdef FP16_AVAILABLE
        if constexpr (std::is_same_v<T, half>) {
            float v0 = turbo4_dequant_element(&x[ib], j0,   norm);
            float v1 = turbo4_dequant_element(&x[ib], j0+1, norm);
            ((half2 *) dst)[0] = make_half2(__float2half(v0), __float2half(v1));
        } else
#endif // FP16_AVAILABLE
        if constexpr (std::is_same_v<T, float>) {
            ((float *) dst)[0] = turbo4_dequant_element(&x[ib], j0,   norm);
            ((float *) dst)[1] = turbo4_dequant_element(&x[ib], j0+1, norm);
        } else {
            static_assert(std::is_same_v<T, void>, "unsupported type");
        }
    }
}

// TQ6 V dequantize: extract `ne` float/half values at position i0.
// The centroid index is rebuilt per element; the 64-entry table is too big to
// materialise scaled in registers, so it is read from __constant__ and scaled inline.
template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_tq6_0(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_tq6_0 * x = (const block_tq6_0 *) vx;

    const int64_t ib   = i0 / QK_TQ6;
    const int     j0   = i0 % QK_TQ6;
    const float   norm = __half2float(x[ib].norm);

    static_assert(ne == 2 || ne == 4 || ne == 8, "bad ne");

    float vals[ne];
#pragma unroll
    for (int l = 0; l < ne; ++l) {
        vals[l] = tq6_dequant_element(&x[ib], j0 + l, norm);
    }

#ifdef FP16_AVAILABLE
    if constexpr (std::is_same_v<T, half>) {
#pragma unroll
        for (int l = 0; l < ne/2; ++l) {
            ((half2 *) dst)[l] = make_half2(__float2half(vals[2*l]), __float2half(vals[2*l + 1]));
        }
    } else
#endif // FP16_AVAILABLE
    if constexpr (std::is_same_v<T, float>) {
#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = vals[l];
        }
    } else {
        static_assert(std::is_same_v<T, void>, "unsupported type");
    }
}

// TQ5 V dequantize: extract `ne` float/half values at position i0.
// The centroid index is rebuilt per element; the 32-entry table is too big to
// materialise scaled in registers, so it is read from __constant__ and scaled inline.
template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_tq5_0(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_tq5_0 * x = (const block_tq5_0 *) vx;

    const int64_t ib   = i0 / QK_TQ5;
    const int     j0   = i0 % QK_TQ5;
    const float   norm = __half2float(x[ib].norm);

    static_assert(ne == 2 || ne == 4 || ne == 8, "bad ne");

    float vals[ne];
#pragma unroll
    for (int l = 0; l < ne; ++l) {
        vals[l] = tq5_dequant_element(&x[ib], j0 + l, norm);
    }

#ifdef FP16_AVAILABLE
    if constexpr (std::is_same_v<T, half>) {
#pragma unroll
        for (int l = 0; l < ne/2; ++l) {
            ((half2 *) dst)[l] = make_half2(__float2half(vals[2*l]), __float2half(vals[2*l + 1]));
        }
    } else
#endif // FP16_AVAILABLE
    if constexpr (std::is_same_v<T, float>) {
#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = vals[l];
        }
    } else {
        static_assert(std::is_same_v<T, void>, "unsupported type");
    }
}

template <ggml_type type_K, int D, int nthreads>
constexpr __device__ vec_dot_KQ_t get_vec_dot_KQ() {
    if constexpr (type_K == GGML_TYPE_F16) {
        return vec_dot_fattn_vec_KQ_f16<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q4_0) {
        return vec_dot_fattn_vec_KQ_q4_0<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q4_1) {
        return vec_dot_fattn_vec_KQ_q4_1<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q5_0) {
        return vec_dot_fattn_vec_KQ_q5_0<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q5_1) {
        return vec_dot_fattn_vec_KQ_q5_1<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q8_0) {
        return vec_dot_fattn_vec_KQ_q8_0<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_BF16) {
        return vec_dot_fattn_vec_KQ_bf16<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_TURBO3_0) {
        return vec_dot_fattn_vec_KQ_turbo3_0<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_TURBO2_0) {
        return vec_dot_fattn_vec_KQ_turbo2_0<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_TURBO4_0) {
        return vec_dot_fattn_vec_KQ_turbo4_0<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_TQ6_0) {
        return vec_dot_fattn_vec_KQ_tq6_0<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_TQ5_0) {
        return vec_dot_fattn_vec_KQ_tq5_0<D, nthreads>;
    } else {
        static_assert(type_K == -1, "bad type");
        return nullptr;
    }
}

template <ggml_type type_V, typename T, int ne>
constexpr __device__ dequantize_V_t get_dequantize_V() {
    if constexpr (type_V == GGML_TYPE_F16) {
        return dequantize_V_f16<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q4_0) {
        return dequantize_V_q4_0<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q4_1) {
        return dequantize_V_q4_1<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q5_0) {
        return dequantize_V_q5_0<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q5_1) {
        return dequantize_V_q5_1<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q8_0) {
        return dequantize_V_q8_0<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_BF16) {
        return dequantize_V_bf16<float, ne>;
    } else if constexpr (type_V == GGML_TYPE_TURBO3_0) {
        return dequantize_V_turbo3_0<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_TURBO2_0) {
        return dequantize_V_turbo2_0<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_TURBO4_0) {
        return dequantize_V_turbo4_0<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_TQ6_0) {
        return dequantize_V_tq6_0<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_TQ5_0) {
        return dequantize_V_tq5_0<T, ne>;
    } else {
        static_assert(type_V == -1, "bad type");
        return nullptr;
    }
}

template <int ncols1>
__launch_bounds__(FATTN_KQ_STRIDE/2, 1)
static __global__ void flash_attn_mask_to_KV_max(
        const half2 * mask_ptr, int * KV_max_ptr, const int ne30, const int64_t s31, const int64_t s33) {
    const half2 * GGML_CUDA_RESTRICT mask   = mask_ptr;
    int         * GGML_CUDA_RESTRICT KV_max = KV_max_ptr;

    const int ne31     = gridDim.x;
    const int tid      = threadIdx.x;
    const int sequence = blockIdx.y;
    const int jt       = blockIdx.x;

    mask += sequence*s33 + jt*ncols1*s31;

    __shared__ int buf_iw[WARP_SIZE];
    if (tid < WARP_SIZE) {
        buf_iw[tid] = 1;
    }
    __syncthreads();

    int KV_max_sj = (ne30 - 1) * FATTN_KQ_STRIDE;
    for (; KV_max_sj >= 0; KV_max_sj -= FATTN_KQ_STRIDE) {
        int all_inf = 1;

#pragma unroll
        for (int j = 0; j < ncols1; ++j) {
            const float2 tmp = __half22float2(mask[j*s31 + KV_max_sj/2 + tid]);
            all_inf = all_inf && int(isinf(tmp.x)) && int(isinf(tmp.y));
        }

        all_inf = warp_reduce_all(all_inf);
        if (tid % WARP_SIZE == 0) {
            buf_iw[tid / WARP_SIZE] = all_inf;
        }
        __syncthreads();
        all_inf = buf_iw[tid % WARP_SIZE];
        __syncthreads();
        all_inf = warp_reduce_all(all_inf);

        if (!all_inf) {
            break;
        }
    }

    // If the break in the loop was not triggered, KV_max_sj is now -FATTN_KQ_STRIDE.
    // If the break was triggered it's the lower edge of the tile with the first non-masked values.
    // In either case, walk back the decrementation by FATTN_KQ_STRIDE.
    KV_max_sj += FATTN_KQ_STRIDE;

    if (threadIdx.x != 0) {
        return;
    }

    KV_max[sequence*ne31 + jt] = KV_max_sj;
}

// ggml_cuda_flash_attn_ext_compact_mask: not declared here. The v0.4 upstream merge changed its signature and index
// layout (per-group counts, ncols1), and no instantiated SJ-KVaRN low-bit launch uses the sparse path (see launch_fattn).

// fork (A5, LLAMA_LSA_COMP_LB=1): lse_out = the fixup also writes the row log-sum-exp [H, T, S] (combine-kernel row
// order, as the generic fattn-common.cuh fixup); lse_out = false instances are the unchanged default code
template<int D, int ncols1, int ncols2, bool rot = false, bool lse_out = false> // D == head size
__launch_bounds__(D, 1)
static __global__ void flash_attn_stream_k_fixup_uniform(
        float * __restrict__ dst,
        const float2 * __restrict__ dst_fixup,
        const int ne01, const int ne02,
        const int ne12, const int nblocks_stream_k,
        const int gqa_ratio,
        const int blocks_per_tile,
        const uint3 fd_iter_j_z_ne12,
        const uint3 fd_iter_j_z,
        const uint3 fd_iter_j,
        float * __restrict__ lse = nullptr) {
    constexpr int ncols = ncols1*ncols2;

    const int tile_idx = blockIdx.x; // One block per output tile.
    const int j        = blockIdx.y;
    const int c        = blockIdx.z;
    const int jc       = j*ncols2 + c;
    const int tid      = threadIdx.x;

    // nblocks_stream_k is a multiple of ntiles_dst (== gridDim.x), so each tile gets the same number of blocks.
    const int b_first = tile_idx * blocks_per_tile;
    const int b_last  = b_first + blocks_per_tile - 1;

    const float * dst_fixup_data = ((const float *) dst_fixup) + nblocks_stream_k*(2*2*ncols);

    // z_KV == K/V head index, zt_gqa = Q head start index per K/V head, jt = token position start index
    const uint2 dm0 = fast_div_modulo(tile_idx, fd_iter_j_z_ne12);
    const uint2 dm1 = fast_div_modulo(dm0.y,    fd_iter_j_z);
    const uint2 dm2 = fast_div_modulo(dm1.y,    fd_iter_j);

    const int sequence = dm0.x;
    const int z_KV     = dm1.x;
    const int zt_gqa   = dm2.x;
    const int jt       = dm2.y;

    const int zt_Q = z_KV*gqa_ratio + zt_gqa*ncols2; // Global Q head start index.

    if (jt*ncols1 + j >= ne01 || zt_gqa*ncols2 + c >= gqa_ratio) {
        return;
    }

    dst += sequence*ne02*ne01*D + jt*ne02*(ncols1*D) + zt_Q*D + (j*ne02 + c)*D + tid;

    // Load the partial result that needs a fixup
    float dst_val = *dst;
    float max_val;
    float rowsum;
    {
        const float2 tmp = dst_fixup[b_last*ncols + jc];
        max_val = tmp.x;
        rowsum  = tmp.y;
    }

    // Combine with all previous blocks in this tile.
    for (int bidx = b_last - 1; bidx >= b_first; --bidx) {
        const float dst_add = dst_fixup_data[bidx*ncols*D + jc*D + tid];

        const float2 tmp = dst_fixup[(nblocks_stream_k + bidx)*ncols + jc];

        const float max_val_new = fmaxf(max_val, tmp.x);

        const float diff_val = max_val - max_val_new;
        const float diff_add = tmp.x   - max_val_new;

        const float scale_val = diff_val >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_val) : 0.0f;
        const float scale_add = diff_add >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_add) : 0.0f;

        dst_val = scale_val*dst_val + scale_add*dst_add;
        rowsum  = scale_val*rowsum  + scale_add*tmp.y;

        max_val = max_val_new;
    }

    if constexpr (lse_out) {
        // rotation-invariant (orthonormal): written before the rot branch; row = the dst row of this (token, head)
        if (tid == 0) {
            const int row = (sequence*ne01 + jt*ncols1 + j)*ne02 + zt_Q + c;
            lse[row] = rowsum > 0.0f ? max_val + logf(rowsum) : -INFINITY;
        }
    }

    // Write back final result:
    if constexpr (rot) {
        // #139: the early returns above are block-uniform, every thread of the block reaches this.
        static_assert(D == 256, "SJ-KVaRN fused rotation is D = 256");
        __shared__ float rot_buf[D];
        *dst = sj_kvarn_rot256_block(dst_val / rowsum, tid, rot_buf);
    } else {
        *dst = dst_val / rowsum;
    }
}

// General fixup kernel for the case where the number of blocks per tile is not uniform across tiles
// (blocks_num.x not a multiple of ntiles_dst)
template <int D, int ncols1, int ncols2, bool rot = false> // D == head size
__launch_bounds__(D, 1)
static __global__ void flash_attn_stream_k_fixup_general(
        float * __restrict__ dst,
        const float2 * __restrict__ dst_fixup,
        const int ne01, const int ne02,
        const int gqa_ratio,
        const int total_work,
        const uint3 fd_iter_k_j_z_ne12,
        const uint3 fd_iter_k_j_z,
        const uint3 fd_iter_k_j,
        const uint3 fd_iter_k) {
    constexpr int ncols = ncols1*ncols2;

    const int bidx0 = blockIdx.x;
    const int j     = blockIdx.y;
    const int c     = blockIdx.z;
    const int jc    = j*ncols2 + c;
    const int tid   = threadIdx.x;

    const float * dst_fixup_data = ((const float *) dst_fixup) + gridDim.x*(2*2*ncols);

    const int kbc0      = int64_t(bidx0 + 0)*total_work / gridDim.x;
    const int kbc0_stop = int64_t(bidx0 + 1)*total_work / gridDim.x;

    const bool did_not_have_any_data   = kbc0 == kbc0_stop;
    const bool wrote_beginning_of_tile = fastmodulo(kbc0, fd_iter_k) == 0;
    const bool did_not_write_last      = fastdiv(kbc0, fd_iter_k) == fastdiv(kbc0_stop, fd_iter_k) && fastmodulo(kbc0_stop, fd_iter_k) != 0;
    if (did_not_have_any_data || wrote_beginning_of_tile || did_not_write_last) {
        return;
    }

    // z_KV == K/V head index, zt_gqa = Q head start index per K/V head, jt = token position start index
    const uint2 dm0 = fast_div_modulo(kbc0, fd_iter_k_j_z_ne12);
    const uint2 dm1 = fast_div_modulo(dm0.y, fd_iter_k_j_z);
    const uint2 dm2 = fast_div_modulo(dm1.y, fd_iter_k_j);
    const uint2 dm3 = fast_div_modulo(dm2.y, fd_iter_k);

    const int sequence = dm0.x;
    const int z_KV     = dm1.x;
    const int zt_gqa   = dm2.x;
    const int jt       = dm3.x;

    const int zt_Q = z_KV*gqa_ratio + zt_gqa*ncols2; // Global Q head start index.

    if (jt*ncols1 + j >= ne01 || zt_gqa*ncols2 + c >= gqa_ratio) {
        return;
    }

    dst += sequence*ne02*ne01*D + jt*ne02*(ncols1*D) + zt_Q*D + (j*ne02 + c)*D + tid;

    // Load the partial result that needs a fixup:
    float dst_val = 0.0f;
    float max_val = 0.0f;
    float rowsum  = 0.0f;
    {
        dst_val = *dst;

        const float2 tmp = dst_fixup[bidx0*ncols + jc];
        max_val = tmp.x;
        rowsum  = tmp.y;
    }

    // Iterate over previous blocks and compute the combined results.
    // All CUDA blocks that get here must have a previous block that needs a fixup.
    const int tile_kbc0 = fastdiv(kbc0, fd_iter_k);
    int bidx = bidx0 - 1;
    int kbc_stop = kbc0;
    while(true) {
        const int kbc = int64_t(bidx)*total_work / gridDim.x;
        if (kbc == kbc_stop) { // Did not have any data.
            bidx--;
            kbc_stop = kbc;
            continue;
        }

        const float dst_add = dst_fixup_data[bidx*ncols*D + jc*D + tid];

        const float2 tmp = dst_fixup[(gridDim.x + bidx)*ncols + jc];

        // Scale the current and new value accumulators depending on the max. values.
        const float max_val_new = fmaxf(max_val, tmp.x);

        const float diff_val = max_val - max_val_new;
        const float diff_add = tmp.x   - max_val_new;

        const float scale_val = diff_val >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_val) : 0.0f;
        const float scale_add = diff_add >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_add) : 0.0f;

        dst_val = scale_val*dst_val + scale_add*dst_add;
        rowsum  = scale_val*rowsum  + scale_add*tmp.y;

        max_val = max_val_new;

        // If this block started in a previous tile we are done and don't need to combine additional partial results.
        if (fastmodulo(kbc, fd_iter_k) == 0 || fastdiv(kbc, fd_iter_k) < tile_kbc0) {
            break;
        }
        bidx--;
        kbc_stop = kbc;
    }

    // Write back final result:
    if constexpr (rot) {
        // #139: the early returns above are block-uniform, every thread of the block reaches this.
        static_assert(D == 256, "SJ-KVaRN fused rotation is D = 256");
        __shared__ float rot_buf[D];
        *dst = sj_kvarn_rot256_block(dst_val / rowsum, tid, rot_buf);
    } else {
        *dst = dst_val / rowsum;
    }
}

template<int D, bool rot = false, bool bounded = false> // D == head size; bounded: [FA-BMERGE], see fattn-common.cuh
__launch_bounds__(D, 1)
static __global__ void flash_attn_combine_results(
        const float  * __restrict__ VKQ_parts,
        const float2 * __restrict__ VKQ_meta,
        float * __restrict__ dst,
        const int parallel_blocks,
        float * __restrict__ lse = nullptr,  // [TRW-LSE] [H, T, S] row log-sum-exp, same row order as the fixup
        const bool l2_discard = false) {
    // Dimension 0: threadIdx.x
    // Dimension 1: blockIdx.x
    // Dimension 2: blockIdx.y
    // Dimension 3: blockIdx.z
    // Memory layout is permuted with [0, 2, 1, 3]

    const int ne01 = gridDim.x;
    const int ne02 = gridDim.y;

    const int col      = blockIdx.x;
    const int head     = blockIdx.y;
    const int sequence = blockIdx.z;

    const int j_dst_unrolled = (sequence*ne01 + col)*ne02 + head;

    VKQ_parts += j_dst_unrolled * parallel_blocks*D;
    VKQ_meta  += j_dst_unrolled * parallel_blocks;
    dst       += j_dst_unrolled *                 D;

    const int tid = threadIdx.x;
    __builtin_assume(tid < D);

    extern __shared__ float2 meta[];
    for (int i = tid; i < 2*parallel_blocks; i += D) {
        ((float *) meta)[i] = ((const float *)VKQ_meta) [i];
    }

    __syncthreads();

    float kqmax;
    if constexpr (bounded) { // [FA-BMERGE] the max over the blocks that saw a key (an empty block's max is a sentinel)
        kqmax = -INFINITY;
        for (int l = 0; l < parallel_blocks; ++l) {
            kqmax = meta[l].y == 0.0f ? kqmax : max(kqmax, meta[l].x);
        }
    } else {
        kqmax = meta[0].x;
        for (int l = 1; l < parallel_blocks; ++l) {
            kqmax = max(kqmax, meta[l].x);
        }
    }

    float VKQ_numerator   = 0.0f;
    float VKQ_denominator = 0.0f;
    for (int l = 0; l < parallel_blocks; ++l) {
        if constexpr (bounded) {
            if (meta[l].y == 0.0f) {
                continue; // [FA-BMERGE] empty block: adds exactly 0, its parts are not read
            }
        }
        const float KQ_max_scale = expf(meta[l].x - kqmax);

        VKQ_numerator   += KQ_max_scale * VKQ_parts[l*D + tid];
        VKQ_denominator += KQ_max_scale * meta[l].y;
    }

    if (l2_discard) { // [L2HINT] GGML_CUDA_L2_HINTS & 1: every read of this row's parts and meta is done; drop them from L2
        __syncthreads();
        ggml_cuda_l2_discard_range(VKQ_parts, (int64_t) parallel_blocks*D*sizeof(float), tid, D);
        ggml_cuda_l2_discard_range(VKQ_meta, (int64_t) parallel_blocks*sizeof(float2), tid, D);
    }
    if (lse != nullptr && tid == 0) { // rotation-invariant (orthonormal), as the uniform fixup
        lse[j_dst_unrolled] = VKQ_denominator > 0.0f ? kqmax + logf(VKQ_denominator) : -INFINITY;
    }

    if constexpr (bounded) {
        if (VKQ_denominator == 0.0f) {
            VKQ_numerator   = 0.0f; // [FA-BMERGE] no visible key: output 0 (after the LSE, which stays -inf; preserve NaN)
            VKQ_denominator = 1.0f;
        }
    }

    if constexpr (rot) {
        static_assert(D == 256, "SJ-KVaRN fused rotation is D = 256");
        __shared__ float rot_buf[D];
        dst[tid] = sj_kvarn_rot256_block(VKQ_numerator / VKQ_denominator, tid, rot_buf);
    } else {
        dst[tid] = VKQ_numerator / VKQ_denominator;
    }
}

// SJ-KVaRN live-tile list ([0] = count, then the live KV tile ids in order) for the stream-k tile kernel, passed in its
// KV_max slot; set around the launch by the opt-in tile walk (GGML_SJKVARN_LIVE_TILES=1, fattn-sjkvarn-lowbits.cu).
// The kernel splits the live tiles evenly, so the launch must give every output tile the same number of blocks.
inline thread_local const int * ggml_cuda_fattn_sj_live_tiles = nullptr;

#ifndef GGML_CUDA_FA_BMERGE_HELPER
#define GGML_CUDA_FA_BMERGE_HELPER
// [FA-BMERGE] GGML_CUDA_FA_BOUNDED_MERGE=1 (default off): the parallel-block combine takes its bounded build
inline bool ggml_cuda_fa_bounded_merge_init() {
    const char * e = getenv("GGML_CUDA_FA_BOUNDED_MERGE");
    const bool v = e && atoi(e) != 0;
    if (v) {
        GGML_LOG_INFO("GGML_CUDA_FA_BOUNDED_MERGE=1: bounded parallel-block FA combine engaged\n");
    }
    return v;
}
inline bool ggml_cuda_fa_bounded_merge() {
    static const bool on = ggml_cuda_fa_bounded_merge_init();
    return on;
}
#endif

template <int DV, int ncols1, int ncols2>
void launch_fattn(
    ggml_backend_cuda_context & ctx, ggml_tensor * dst, fattn_kernel_t fattn_kernel, const int nwarps, const size_t nbytes_shared,
    const int nbatch_fa, const bool need_f16_K, const bool need_f16_V, const bool stream_k, const bool use_sparse,
    const int warp_size = WARP_SIZE, const int parallel_blocks_override = 0,
    fattn_kernel_t occupancy_kernel = nullptr // #139: plan the grid from the plain build so a rot build launches identically
) {
    constexpr int ncols = ncols1 * ncols2;

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));

    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    ggml_tensor * KQV = dst;

    GGML_ASSERT(Q->type == GGML_TYPE_F32);
    GGML_ASSERT(KQV->type == GGML_TYPE_F32);

    GGML_ASSERT(Q->nb[0] == ggml_element_size(Q));
    GGML_ASSERT(K->nb[0] == ggml_element_size(K));
    GGML_ASSERT(V->nb[0] == ggml_element_size(V));

    GGML_ASSERT(!mask || mask->type == GGML_TYPE_F16 || mask->type == GGML_TYPE_I32); // I32: [#175] packed mask
    GGML_ASSERT(!mask || mask->type != GGML_TYPE_I32 || (!use_sparse && (mask->nb[1] & 3) == 0));

    // #139: the kernel rotates Q and its final outputs; the fixup / combine kernels rotate the values they finish.
    const bool rot = ggml_cuda_fattn_sj_kvarn_rot(KQV);
    GGML_ASSERT(!rot || DV == 256);

    ggml_cuda_pool & pool = ctx.pool();
    cudaStream_t main_stream = ctx.stream();
    const int id  = ggml_cuda_get_device();
    const int cc  = ggml_cuda_info().devices[id].cc;
    const int nsm = ggml_cuda_info().devices[id].nsm;

#ifdef GGML_USE_HIP
    // HIP/ROCm: allocate the f16 KV-dequant temp buffers in a CUDA-graph-capture-aware way.
    //
    // Default (no graph capture): bypass the memory pool and use raw cudaMalloc/cudaFree so the
    // temp buffer (up to ~2x the quantized KV size) is released the moment the kernel completes.
    // The legacy pool (ggml_cuda_pool_leg) retains peak-sized allocations permanently on HIP
    // without VMM support (RDNA 3/4) because free() stores buffers for reuse rather than releasing
    // them; pooling this temp would negate the KV compression and OOM at long context.
    // Ref: https://github.com/ggml-org/llama.cpp/issues/22107
    //
    // While a CUDA graph is being captured, cudaMalloc/cudaFree/cudaStreamSynchronize are all
    // illegal. When the current graph will be captured (ctx.fa_f16_use_pool, set for graph-enabled
    // and graph-compatible cgraphs), use the pool instead: capture only begins once the shape is
    // stable (see ggml_cuda_graph_update_required), so this temp is a single fixed-size buffer that
    // the pool allocates during the eager warmup passes and then reuses across every graph replay
    // — exactly the capture-safe path the non-HIP build always takes. Holding it is required anyway
    // for replay to reference a stable buffer address.
    const bool fa_f16_use_pool = ctx.fa_f16_use_pool;
    struct hip_f16_alloc {
        half * ptr = nullptr;
        cudaStream_t stream;
        bool use_pool;
        ggml_cuda_pool_alloc<half> pool_alloc;
        hip_f16_alloc(cudaStream_t s, ggml_cuda_pool & p, bool use_pool)
            : stream(s), use_pool(use_pool), pool_alloc(p) {}
        hip_f16_alloc(const hip_f16_alloc &) = delete;
        hip_f16_alloc & operator=(const hip_f16_alloc &) = delete;
        ~hip_f16_alloc() {
            if (use_pool || ptr == nullptr) {
                return;  // pool_alloc releases back to the pool; nothing to do if unused
            }
            // Destructor: cannot propagate errors, and under HIP both calls are
            // [[nodiscard]], which is fatal under -Werror. Discard explicitly.
            (void) cudaStreamSynchronize(stream);
            (void) cudaFree(ptr);
        }
        void alloc(size_t nelements) {
            if (use_pool) {
                ptr = pool_alloc.alloc(nelements);
            } else {
                CUDA_CHECK(cudaMalloc(&ptr, nelements * sizeof(half)));
            }
        }
    };
    hip_f16_alloc K_f16(main_stream, pool, fa_f16_use_pool);
    hip_f16_alloc V_f16(main_stream, pool, fa_f16_use_pool);
#else
    ggml_cuda_pool_alloc<half>   K_f16(pool);
    ggml_cuda_pool_alloc<half>   V_f16(pool);
#endif
    ggml_cuda_pool_alloc<int>    KV_max(pool);
    ggml_cuda_pool_alloc<float>  dst_tmp(pool);
    ggml_cuda_pool_alloc<float2> dst_tmp_meta(pool);

    const char * K_data = (const char *) K->data;
    size_t nb11 = K->nb[1];
    size_t nb12 = K->nb[2];
    size_t nb13 = K->nb[3];

    const char * V_data = (const char *) V->data;
    size_t nb21 = V->nb[1];
    size_t nb22 = V->nb[2];
    size_t nb23 = V->nb[3];

    // The buffer type reserves space for the f16 K/V copies behind dst
    // (ggml_cuda_flash_attn_ext_get_alloc_size). Use it when the allocation
    // covers it; otherwise fall back to the pool. Same kernels, same data.
    ggml_cuda_flash_attn_ext_f16_extra_data f16_extra = {};
    if ((need_f16_K || need_f16_V) && dst->buffer != nullptr && dst->view_src == nullptr) {
        const ggml_cuda_flash_attn_ext_f16_extra_data want =
            ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, need_f16_K, need_f16_V);
        if (want.end - (uintptr_t) dst->data <= ggml_backend_buffer_get_alloc_size(dst->buffer, dst)) {
            f16_extra = want;
        }
    }

    if (need_f16_K && K->type != GGML_TYPE_F16) {
        const size_t bs = ggml_blck_size(K->type);
        const size_t ts = ggml_type_size(K->type);

        half * K_f16_ptr = (half *) f16_extra.K;
        if (K_f16_ptr == nullptr) {
            K_f16.alloc(ggml_nelements(K));
            K_f16_ptr = K_f16.ptr;
        }
        if (ggml_is_contiguously_allocated(K)) {
            to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(K->type);
            to_fp16(K_data, K_f16_ptr, ggml_nelements(K), main_stream);

            nb11 = nb11*bs*sizeof(half)/ts;
            nb12 = nb12*bs*sizeof(half)/ts;
            nb13 = nb13*bs*sizeof(half)/ts;
        } else {
            GGML_ASSERT(K->nb[0] == ts);
            to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(K->type);
            const int64_t s01 = nb11 / ts;
            const int64_t s02 = nb12 / ts;
            const int64_t s03 = nb13 / ts;
            to_fp16(K_data, K_f16_ptr, K->ne[0], K->ne[1], K->ne[2], K->ne[3], s01, s02, s03, main_stream);

            nb11 = K->ne[0] * sizeof(half);
            nb12 = K->ne[1] * nb11;
            nb13 = K->ne[2] * nb12;
        }
        K_data = (char *) K_f16_ptr;
    }

    if (need_f16_V && V->type != GGML_TYPE_F16) {
        if (V_is_K_view) {
            V_data = K_data;
            nb21   = nb11;
            nb22   = nb12;
            nb23   = nb13;
        } else {
            const size_t bs = ggml_blck_size(V->type);
            const size_t ts = ggml_type_size(V->type);

            half * V_f16_ptr = (half *) f16_extra.V;
            if (V_f16_ptr == nullptr) {
                V_f16.alloc(ggml_nelements(V));
                V_f16_ptr = V_f16.ptr;
            }
            if (ggml_is_contiguously_allocated(V)) {
                to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(V->type);
                to_fp16(V_data, V_f16_ptr, ggml_nelements(V), main_stream);
                V_data = (char *) V_f16_ptr;

                nb21 = nb21*bs*sizeof(half)/ts;
                nb22 = nb22*bs*sizeof(half)/ts;
                nb23 = nb23*bs*sizeof(half)/ts;
            } else {
                GGML_ASSERT(V->nb[0] == ts);
                to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(V->type);
                const int64_t s01 = nb21 / ts;
                const int64_t s02 = nb22 / ts;
                const int64_t s03 = nb23 / ts;
                to_fp16(V_data, V_f16_ptr, V->ne[0], V->ne[1], V->ne[2], V->ne[3], s01, s02, s03, main_stream);

                nb21 = V->ne[0] * sizeof(half);
                nb22 = V->ne[1] * nb21;
                nb23 = V->ne[2] * nb22;
            }
            V_data = (char *) V_f16_ptr;
        }
    }

    const int ntiles_x     = ((Q->ne[1] + ncols1 - 1) / ncols1);
    const int gqa_ratio    = Q->ne[2] / K->ne[2];
    const int ntiles_z_gqa = ((gqa_ratio + ncols2 - 1) / ncols2);
    const int ntiles_dst   = ntiles_x * ntiles_z_gqa * K->ne[2] * Q->ne[3];

    const int32_t n_kv_max = use_sparse ? ggml_get_op_params_i32(KQV, 4) : 0;
    // SJ-KVaRN: K/V are the exact-row ring tensors; the attended range is the padded position count (op_params[6])
    const bool    is_sj_kvarn = KQV->src[6] != nullptr;
    if (use_sparse) {
        GGML_ASSERT(mask != nullptr);
        GGML_ASSERT(n_kv_max > 0);
        const size_t mask_rows = size_t(mask->ne[1]) * mask->ne[3];

        GGML_UNUSED(mask_rows);
        // every instantiated SJ-KVaRN low-bit launch passes use_sparse=false (prefill case and the stream path); the
        // sparse gather kernels in this private copy were written against the pre-merge index layout
        GGML_ABORT("SJ-KVaRN low-bit flash attention: sparse KV gather is not supported");
    }

    // Optional optimization where the mask is scanned to determine whether part of the calculation can be skipped.
    // Only worth the overhead if there is at lease one FATTN_KQ_STRIDE x FATTN_KQ_STRIDE square to be skipped or
    //     multiple sequences of possibly different lengths.
    if (!use_sparse && !is_sj_kvarn && mask && mask->type == GGML_TYPE_F16 && K->ne[1] % FATTN_KQ_STRIDE == 0 && (Q->ne[1] >= 1024 || Q->ne[3] > 1)) {
        const int64_t s31 = mask->nb[1] / sizeof(half2);
        const int64_t s33 = mask->nb[3] / sizeof(half2);

        const dim3 blocks_num_KV_max(ntiles_x, Q->ne[3], 1);
        const dim3 block_dim_KV_max(FATTN_KQ_STRIDE/2, 1, 1);

        const int ne_KV_max = blocks_num_KV_max.x*blocks_num_KV_max.y;
        const int iter_k = K->ne[1] / FATTN_KQ_STRIDE;
        KV_max.alloc(ne_KV_max);
        ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num_KV_max, block_dim_KV_max, 0, main_stream);
        ggml_cuda_kernel_launch(flash_attn_mask_to_KV_max<ncols1>, launch_params,
            (const half2 *) mask->data, KV_max.ptr, iter_k, s31, s33);
        CUDA_CHECK(cudaGetLastError());
    }

    const dim3 block_dim(warp_size, nwarps, 1);
    int max_blocks_per_sm = 1; // Max. number of active blocks limited by occupancy.
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, occupancy_kernel ? occupancy_kernel : fattn_kernel, block_dim.x * block_dim.y * block_dim.z, nbytes_shared));
    GGML_ASSERT(max_blocks_per_sm > 0);
    int parallel_blocks = max_blocks_per_sm;

    const int64_t n_kv = use_sparse ? n_kv_max : (is_sj_kvarn ? ggml_get_op_params_i32(KQV, 6) : K->ne[1]);
    const int ntiles_KV = (n_kv + nbatch_fa - 1) / nbatch_fa; // Max. number of parallel blocks limited by KV cache length.

    dim3 blocks_num;
    // fork (A5, LLAMA_LSA_COMP_LB=1): an LSE output is written by the uniform fixup only, so with one requested every
    // output tile is split into the same number (>= 2) of stream-k blocks; no LSE = the launch shape is unchanged
    const bool stream_k_lse = stream_k && ggml_flash_attn_ext_get_lse(KQV) != nullptr;
    // [TRW-LSE] the trellis width route (no stream-k, I16 trellis body; GGML_SJKVARN_TRELLIS_WIDTH_LSE=1) writes the LSE
    // through the parallel-block combine; every other non-stream-k low-bit launch (the scalar width kernel) still refuses it
    const bool combine_lse = !stream_k && ggml_flash_attn_ext_get_lse(KQV) != nullptr && ggml_get_op_params_i32(KQV, 7) == GGML_TYPE_I16;
    GGML_ASSERT((stream_k || combine_lse || ggml_flash_attn_ext_get_lse(KQV) == nullptr) && "SJ-KVaRN low-bit FA LSE output needs stream-k");
    GGML_ASSERT((!stream_k_lse || ntiles_KV >= 2) && "SJ-KVaRN low-bit FA LSE output: stream-k needs >= 2 KV tiles");
    if (stream_k) {
        auto should_use_stream_k = [](const int cc, const int ntiles_dst, const int max_blocks, const int DKQ) {
            const int tiles_nwaves             = (ntiles_dst + max_blocks - 1) / max_blocks;
            const int tiles_efficiency_percent = 100 * ntiles_dst / (max_blocks*tiles_nwaves);

            if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                return true;
            }
            if (amd_wmma_available(cc) && DKQ == 64) {
                return true; // TODO better configuration
            }
            return tiles_efficiency_percent < 75;
        };

        const int  max_blocks   = max_blocks_per_sm*nsm;
        const bool use_stream_k = stream_k_lse || should_use_stream_k(cc, ntiles_dst, max_blocks, Q->ne[0]);

        blocks_num.x = ntiles_dst;
        blocks_num.y = 1;
        blocks_num.z = 1;

        if(use_stream_k) {
            const int nblocks_stream_k_raw = std::min(max_blocks, ntiles_KV*ntiles_dst);
            // Round down to a multiple of ntiles_dst so that each output tile gets the same number of blocks (avoids fixup).
            // Only do this if the occupancy loss from rounding is acceptable.
            const int nblocks_stream_k_rounded = (nblocks_stream_k_raw / ntiles_dst) * ntiles_dst;
            const int max_efficiency_loss_percent = 5;
            const int efficiency_loss_percent = nblocks_stream_k_rounded > 0
                ? 100 * (nblocks_stream_k_raw - nblocks_stream_k_rounded) / nblocks_stream_k_raw
                : 100;
            const int nblocks_stream_k = efficiency_loss_percent <= max_efficiency_loss_percent
                ? nblocks_stream_k_rounded
                : nblocks_stream_k_raw;

            blocks_num.x = stream_k_lse ? std::max(2, nblocks_stream_k_raw / ntiles_dst) * ntiles_dst : nblocks_stream_k;
            if (ggml_cuda_fattn_sj_live_tiles != nullptr) {
                // live-tile walk: the kernel divides max(live count, blocks per tile) evenly, so whole multiples only
                blocks_num.x = std::max(stream_k_lse ? 2 : 1, nblocks_stream_k_raw / ntiles_dst) * ntiles_dst;
            }
        }

        if (ntiles_dst % blocks_num.x != 0) { // Fixup is only needed if the SMs work on fractional tiles.
            dst_tmp_meta.alloc((size_t(blocks_num.x) * ncols * (2 + DV/2)));
        }
    } else {
        // parallel_blocks must not be larger than what the tensor size allows:
        parallel_blocks = std::min(parallel_blocks, ntiles_KV);

        // If ntiles_total % blocks_per_wave != 0 then some efficiency is lost due to tail effects.
        // Test whether parallel_blocks can be set to a higher value for better efficiency.
        const int blocks_per_wave = nsm * max_blocks_per_sm;
        int nwaves_best = 0;
        int efficiency_percent_best = 0;
        for (int parallel_blocks_test = parallel_blocks; parallel_blocks_test <= ntiles_KV; ++parallel_blocks_test) {
            const int nblocks_total = ntiles_dst * parallel_blocks_test;
            const int nwaves = (nblocks_total + blocks_per_wave - 1) / blocks_per_wave;
            const int efficiency_percent = 100 * nblocks_total / (nwaves*blocks_per_wave);

            // Stop trying configurations with more waves if we already have good efficiency to avoid excessive overhead.
            if (efficiency_percent_best >= 95 && nwaves > nwaves_best) {
                break;
            }

            if (efficiency_percent > efficiency_percent_best) {
                nwaves_best = nwaves;
                efficiency_percent_best = efficiency_percent;
                parallel_blocks = parallel_blocks_test;
            }
        }

        if (parallel_blocks_override > 0) {
            parallel_blocks = std::min(parallel_blocks_override, ntiles_KV);
        }
        if (combine_lse) { // [TRW-LSE] the LSE is written by the combine only, so keep >= 2 blocks (as fattn-common.cuh)
            GGML_ASSERT(ntiles_KV >= 2 && "SJ-KVaRN trellis width LSE output needs the parallel-block combine");
            parallel_blocks = std::max(parallel_blocks, 2);
        }

        blocks_num.x = ntiles_x;
        blocks_num.y = parallel_blocks;
        blocks_num.z = ntiles_z_gqa*K->ne[2]*Q->ne[3];

        if (parallel_blocks > 1) {
            dst_tmp.alloc(parallel_blocks*ggml_nelements(KQV));
            dst_tmp_meta.alloc(parallel_blocks*ggml_nrows(KQV));
        }
    }

    float scale         = 1.0f;
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;

    memcpy(&scale,         (const float *) KQV->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (const float *) KQV->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    const uint32_t n_head      = Q->ne[2];
    const uint32_t n_head_log2 = 1u << uint32_t(floorf(log2f(float(n_head))));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    // TODO other tensor dimensions after removal of WMMA kernel:
    const uint3 ne01 = init_fastdiv_values(Q->ne[1]);

    GGML_ASSERT(block_dim.x % warp_size == 0);
    // the live-tile list replaces the KV bound, which an SJ-KVaRN launch never computes (no mask scan for SJ, no sparse path)
    GGML_ASSERT(ggml_cuda_fattn_sj_live_tiles == nullptr || (is_sj_kvarn && stream_k && !use_sparse && KV_max.ptr == nullptr));
    fattn_kernel<<<blocks_num, block_dim, nbytes_shared, main_stream>>>(
        (const char *) Q->data,
        K_data,
        V_data,
        mask ? ((const char *) mask->data) : nullptr,
        sinks ? ((const char *) sinks->data) : nullptr,
        ggml_cuda_fattn_sj_live_tiles != nullptr ? ggml_cuda_fattn_sj_live_tiles : KV_max.ptr,
        !stream_k && parallel_blocks > 1 ? dst_tmp.ptr : (float *) KQV->data, dst_tmp_meta.ptr,
        scale, max_bias, m0, m1, n_head_log2, logit_softcap,
        Q->ne[0], ne01,     Q->ne[2], Q->ne[3], Q->nb[1], Q->nb[2], Q->nb[3],
        K->ne[0], n_kv, K->ne[2], K->ne[3], nb11, nb12, nb13,
        nb21, nb22, nb23,
        mask ? mask->ne[1] : 0, mask ? mask->ne[2] : 0, mask ? mask->ne[3] : 0,
        mask ? (mask->type == GGML_TYPE_I32 ? mask->nb[1] | 1 : mask->nb[1]) : 0, mask ? mask->nb[2] : 0, mask ? mask->nb[3] : 0,
        is_sj_kvarn ? ggml_cuda_lsa_page_body(KQV->src[5]) : nullptr, // body->data unless LLAMA_LSA_RESIDENT record pages
        is_sj_kvarn ? (const int32_t *) KQV->src[6]->data : nullptr
    );
    CUDA_CHECK(cudaGetLastError());

    if (stream_k) {
        if ((int)blocks_num.x % ntiles_dst == 0 && (int)blocks_num.x > ntiles_dst) {
            // Optimized fixup: nblocks_stream_k is a multiple of ntiles_dst, launch one block per tile.
            const int nblocks_sk  = (int)blocks_num.x;
            const int bpt         = nblocks_sk / ntiles_dst;

            const uint3 fd0 = init_fastdiv_values(ntiles_x * ntiles_z_gqa * K->ne[2]);
            const uint3 fd1 = init_fastdiv_values(ntiles_x * ntiles_z_gqa);
            const uint3 fd2 = init_fastdiv_values(ntiles_x);

            const dim3 block_dim_combine(DV, 1, 1);
            const dim3 blocks_num_combine = {(unsigned)ntiles_dst, ncols1, ncols2};

            auto fixup_uniform = flash_attn_stream_k_fixup_uniform<DV, ncols1, ncols2>;
            if constexpr (DV == 256) {
                if (rot) {
                    fixup_uniform = flash_attn_stream_k_fixup_uniform<DV, ncols1, ncols2, true>;
                }
            }
            if (stream_k_lse) {
                fixup_uniform = flash_attn_stream_k_fixup_uniform<DV, ncols1, ncols2, false, true>;
                if constexpr (DV == 256) {
                    if (rot) {
                        fixup_uniform = flash_attn_stream_k_fixup_uniform<DV, ncols1, ncols2, true, true>;
                    }
                }
            }
            fixup_uniform
                <<<blocks_num_combine, block_dim_combine, 0, main_stream>>>
                ((float *) KQV->data, dst_tmp_meta.ptr,
                 Q->ne[1], Q->ne[2], K->ne[2], nblocks_sk,
                 gqa_ratio, bpt, fd0, fd1, fd2,
                 stream_k_lse ? (float *) ggml_flash_attn_ext_get_lse(KQV)->data : nullptr);
        } else if (ntiles_dst % blocks_num.x != 0) {
            GGML_ASSERT(!stream_k_lse && "SJ-KVaRN low-bit FA LSE output: general fixup reached");
            // General fixup for the cases where nblocks_stream_k < ntiles_dst.
            const int total_work = ntiles_KV * ntiles_dst;

            const uint3 fd_k_j_z_ne12 = init_fastdiv_values(ntiles_KV * ntiles_x * ntiles_z_gqa * K->ne[2]);
            const uint3 fd_k_j_z      = init_fastdiv_values(ntiles_KV * ntiles_x * ntiles_z_gqa);
            const uint3 fd_k_j        = init_fastdiv_values(ntiles_KV * ntiles_x);
            const uint3 fd_k          = init_fastdiv_values(ntiles_KV);

            const dim3 block_dim_combine(DV, 1, 1);
            const dim3 blocks_num_combine = {blocks_num.x, ncols1, ncols2};

            auto fixup_general = flash_attn_stream_k_fixup_general<DV, ncols1, ncols2>;
            if constexpr (DV == 256) {
                if (rot) {
                    fixup_general = flash_attn_stream_k_fixup_general<DV, ncols1, ncols2, true>;
                }
            }
            fixup_general
                <<<blocks_num_combine, block_dim_combine, 0, main_stream>>>
                ((float *) KQV->data, dst_tmp_meta.ptr,
                 Q->ne[1], Q->ne[2], gqa_ratio, total_work,
                 fd_k_j_z_ne12, fd_k_j_z, fd_k_j, fd_k);
        }
    } else if (parallel_blocks > 1) {
        const dim3 block_dim_combine(DV, 1, 1);
        const dim3 blocks_num_combine(Q->ne[1], Q->ne[2], Q->ne[3]);
        const size_t nbytes_shared_combine = parallel_blocks*sizeof(float2);

        const bool bmerge = ggml_cuda_fa_bounded_merge();
        auto combine = bmerge ? flash_attn_combine_results<DV, false, true> : flash_attn_combine_results<DV>;
        if constexpr (DV == 256) {
            if (rot) {
                combine = bmerge ? flash_attn_combine_results<DV, true, true> : flash_attn_combine_results<DV, true>;
            }
        }
        if (ggml_cuda_l2_discard_on()) {
            ggml_cuda_l2_count(GGML_CUDA_L2S_FA_COMBINE_SJ, Q->ne[1]);
        }
        combine
            <<<blocks_num_combine, block_dim_combine, nbytes_shared_combine, main_stream>>>
            (dst_tmp.ptr, dst_tmp_meta.ptr, (float *) KQV->data, parallel_blocks,
             combine_lse ? (float *) ggml_flash_attn_ext_get_lse(KQV)->data : nullptr, ggml_cuda_l2_discard_on());
    }
    CUDA_CHECK(cudaGetLastError());
}
