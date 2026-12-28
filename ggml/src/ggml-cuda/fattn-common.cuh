#pragma once

#include "common.cuh"
#include "topk-hist-direct.cuh"
#include "q4-fa-fixup-fast.cuh"
#include "q4-qsa-gate-fuse.cuh"
#include "l2-hints.cuh"
#include "qsa-resident.cuh"
#include "convert.cuh"
#include "vecdotq.cuh"
#include "turbo-quant.cuh"
#include "fattn-query-layout.cuh"
#include "fattn-sjkvarn-rot.cuh"
#include "fattn-tilerot.h"
#include "fattn-sjkvarn-fill.h"
#include "ggml-fa-mask.h"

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
        const int  * __restrict__ KV_rows,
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
// trellis-coded body (GGML_TYPE_I16): the fp16 codebooks of ggml-sjkvarn-cb.h (see ggml-sjkvarn.h, "sjkvarn4t")
#include "../ggml-sjkvarn-cb.h"
#define FATTN_SJKVARN_TR_L    SJKVARN_TRELLIS_CB_L
#define FATTN_SJKVARN_TR_NWIN (1 << FATTN_SJKVARN_TR_L)
static __device__ uint16_t fattn_sj_kvarn_cb_k[FATTN_SJKVARN_TR_NWIN] = SJKVARN_CB_K_INIT;
static __device__ uint16_t fattn_sj_kvarn_cb_v[FATTN_SJKVARN_TR_NWIN] = SJKVARN_CB_V_INIT;
void ggml_cuda_sj_kvarn_trellis_cb_register(const void * sym_k, const void * sym_v); // sjkvarn-seal.cu
struct fattn_sj_kvarn_cb_registrar {
    fattn_sj_kvarn_cb_registrar() { ggml_cuda_sj_kvarn_trellis_cb_register((const void *) fattn_sj_kvarn_cb_k, (const void *) fattn_sj_kvarn_cb_v); }
};
static fattn_sj_kvarn_cb_registrar fattn_sj_kvarn_cb_registrar_instance;

struct fattn_sj_kvarn_ctx {
    const char * body;   // first record of this KV head; group g sits at body + g*rec_stride
    int S, cap, B, G;
    int type_k, type_v;
    int sink_type, sink_stride;
    int64_t sink_head_delta_k, sink_head_delta_v;
    int body_type;
    const char * resident = nullptr;
    const int32_t * resident_tags = nullptr;
    const ggml_cuda_qsa_clock_map * resident_map = nullptr;
    const ggml_cuda_qsa_clock_map * strip_map = nullptr; // LLAMA_LSA_RESIDENT: 16-cell strip slots (stream kernel only)
    int resident_head = 0;
    uint32_t resident_slots = 0;
    int rec_stride;      // n_head_kv * rec_bytes
    const int32_t * table; // paged pool (multi-sequence cache): group g sits at record table[g]; nullptr = identity
    int k_scale, k_zero, k_tok, v_payload, v_ch, v_scale, v_zero;
};

static __device__ __forceinline__ const char * fattn_sj_kvarn_rec(const fattn_sj_kvarn_ctx & kv, const int g) {
    const int record = kv.table ? kv.table[g] : g;
    if (kv.resident_tags) {
        const uint32_t slot = record % kv.resident_slots;
        if (kv.resident_tags[slot] == record) {
            return kv.resident + (size_t) slot*kv.rec_stride;
        }
    }
    return kv.body + (size_t) record*kv.rec_stride;
}

// record of group g of this stream: g itself, or the paged-pool slot of a multi-sequence cache (desc[GGML_SJKVARN_DESC_TABLE])
#ifndef FATTN_SJKVARN_REC_DEFINED
#define FATTN_SJKVARN_REC_DEFINED
template <typename ctx_t>
static __device__ __forceinline__ const char * fattn_sj_kvarn_rec(const ctx_t & kv, const int g) {
    return kv.body + (size_t) (kv.table ? kv.table[g] : g)*kv.rec_stride;
}
#endif

static __device__ __forceinline__ fattn_sj_kvarn_ctx fattn_sj_kvarn_make_ctx(
        const char * body, const int32_t * desc, const int z_KV, const int D, const int bits_k, const int bits_v, const size_t k_head_stride, const size_t v_head_stride) {
    fattn_sj_kvarn_ctx c;
    const int G         = desc[GGML_SJKVARN_DESC_G];
    const int rec_bytes = desc[GGML_SJKVARN_DESC_RECBYTES];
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
    if ((reinterpret_cast<uintptr_t>(body) & 3) == 3) {
        const auto * map = reinterpret_cast<const ggml_cuda_qsa_clock_map *>(reinterpret_cast<uintptr_t>(body) & ~uintptr_t(3));
        c.resident_map = map;
        c.resident_head = z_KV;
        c.resident_slots = map->slots;
        body = map->host;
    } else if ((reinterpret_cast<uintptr_t>(body) & 3) == 2) {
        // LSA strip slots: the stream kernel reads resident strips through strip_map; every other read uses the master
        const auto * map = reinterpret_cast<const ggml_cuda_qsa_clock_map *>(reinterpret_cast<uintptr_t>(body) & ~uintptr_t(3));
        c.strip_map = map;
        c.resident_head = z_KV;
        body = map->host;
    } else if (reinterpret_cast<uintptr_t>(body) & 1) {
        const auto * map = reinterpret_cast<const ggml_cuda_qsa_resident_map *>(reinterpret_cast<uintptr_t>(body) & ~uintptr_t(1));
        c.resident = map->card + (size_t) z_KV*rec_bytes;
        c.resident_tags = map->tags;
        c.resident_slots = map->slots;
        body = map->host;
    }
    c.body       = body + (size_t) z_KV * rec_bytes;
    const int k_row = D*bits_k/8;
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

static __device__ __forceinline__ const char * fattn_sj_kvarn_sink_row(
        const char * head, const fattn_sj_kvarn_ctx & kv, const size_t row_stride, const int row, const bool is_v) {
    return head + (size_t) (kv.S + kv.cap)*row_stride +
        (is_v ? kv.sink_head_delta_v : kv.sink_head_delta_k) + (size_t) row*kv.sink_stride;
}

// Packed ring storage (f16, q8_0, tq6_0) decoded into registers or shared tiles; warp-collective for tq6_0 (#127).
// A per-lane tq6_dequant_element is a lane-divergent __constant__ read: 64 random 6-bit codes replay through the
// constant cache once per distinct address. The TQ6 table is exactly antisymmetric (TQ6_CENTROIDS[63-i] ==
// -TQ6_CENTROIDS[i], bitwise), so lane L holds tq6_mag = TQ6_CENTROIDS[32 + L] and a lookup is one __shfl_sync plus a
// sign flip; (-c)*norm == -(c*norm) in IEEE, so values are bit-identical to tq6_dequant_element.
// Every lane of the warp must reach the call with the same row type (full-mask shuffle).
static __device__ __forceinline__ float fattn_sj_kvarn_tq6_centroid_shfl(const float tq6_mag, const int idx) {
    const int neg = ((idx >> 5) & 1) - 1; // 0 for idx >= 32, -1 (all ones) for idx < 32
    const float v = __shfl_sync(0xFFFFFFFF, tq6_mag, (idx ^ neg) & 31, 32);
    return __uint_as_float(__float_as_uint(v) ^ ((uint32_t) neg & 0x80000000u));
}

static __device__ __forceinline__ half2 fattn_sj_kvarn_ring_pair_warp(const char * row, const int pair, const int type, const float tq6_mag) {
    if (type == GGML_TYPE_TQ6_0) {
        const block_tq6_0 * b = ((const block_tq6_0 *) row) + pair/(QK_TQ6/2);
        const int i = 2*(pair%(QK_TQ6/2)); // even: elements i, i+1 share qs[i/2] and qh[i/4]
        const float norm = __half2float(b->norm);
        const int qs = b->qs[i/2];
        const int qh = b->qh[i/4] >> ((i%4)*2);
        const int q0 = (qs & 0xF) | ((qh & 3) << 4);
        const int q1 = (qs >> 4)  | (((qh >> 2) & 3) << 4);
        return __floats2half2_rn(fattn_sj_kvarn_tq6_centroid_shfl(tq6_mag, q0) * norm, fattn_sj_kvarn_tq6_centroid_shfl(tq6_mag, q1) * norm);
    }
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

template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_f8_e4m3(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const uint8_t * K_f8 = (const uint8_t *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D; k_KQ_0 += nthreads*4) {
        uint8_t tmp[4];
        ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, K_f8 + k_KQ_0 + (threadIdx.x % nthreads)*4);
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < 4; ++k_KQ_1) {
            const float k = ggml_cuda_f8_e4m3_to_fp32(tmp[k_KQ_1]);
#ifdef V_DOT2_F32_F16_AVAILABLE
            sum += k * __half2float(((const half *) Q_v)[k_KQ_0/nthreads + k_KQ_1]);
#else
            sum += k * ((const float *) Q_v)[k_KQ_0/nthreads + k_KQ_1];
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
static __device__ __forceinline__ void dequantize_V_f8_e4m3(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    static_assert(ne == 2 || ne == 4, "bad ne");
    static_assert(std::is_same_v<T, half> || std::is_same_v<T, float>, "unsupported type");
    ggml_fp8_e4m3_t tmp[ne];
    ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, (const ggml_fp8_e4m3_t *) vx + i0);

#pragma unroll
    for (int l = 0; l < ne; ++l) {
        ((T *) dst)[l] = ggml_cuda_cast<T>(tmp[l]);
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
#if defined(GGML_USE_HIP)
    // Keep this VMEM read close to its packed-byte dequantization. Hoisting it too far
    // increases VGPR pressure substantially in some FlashAttention vector kernels.
    __builtin_amdgcn_sched_group_barrier(0x20, 1, 0);
#endif // defined(GGML_USE_HIP)
    q >>= 4*shift;
    q &= 0x0F0F0F0F;
    q = __vsub4(q, 0x08080808);

    const int8_t * q8 = (const int8_t *) &q;

    if constexpr (std::is_same_v<T, half>) {
#ifdef FP16_AVAILABLE
        const half2 d = __half2half2(x[ib].d);

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]);
        }
#else
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    } else if constexpr (std::is_same_v<T, float>) {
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

    if constexpr (std::is_same_v<T, half>) {
#ifdef FP16_AVAILABLE
        const half2 dm = x[ib].dm;
        const half2 d  = __half2half2( __low2half(dm));
        const half2 m  = __half2half2(__high2half(dm));

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]) + m;
        }
#else
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    } else if constexpr (std::is_same_v<T, float>) {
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

    q = __vsub4(q, 0x10101010);

    const int8_t * q8 = (const int8_t *) &q;

    if constexpr (std::is_same_v<T, half>) {
#ifdef FP16_AVAILABLE
        const half2 d = __half2half2(x[ib].d);

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]);
        }
#else
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    } else if constexpr (std::is_same_v<T, float>) {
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

    if constexpr (std::is_same_v<T, half>) {
#ifdef FP16_AVAILABLE
        const half2 dm = x[ib].dm;
        const half2 d  = __half2half2( __low2half(dm));
        const half2 m  = __half2half2(__high2half(dm));

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]) + m;
        }
#else
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    } else if constexpr (std::is_same_v<T, float>) {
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

    if constexpr (std::is_same<T, half>::value) {
#ifdef FP16_AVAILABLE
        const half2 d = __half2half2(x[ib].d);

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(qs[l0 + 0], qs[l0 + 1]);
        }
#else
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    } else if constexpr (std::is_same<T, float>::value) {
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
    } else if constexpr (type_K == GGML_TYPE_F8_E4M3) {
        return vec_dot_fattn_vec_KQ_f8_e4m3<D, nthreads>;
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
    } else if constexpr (type_V == GGML_TYPE_F8_E4M3) {
        return dequantize_V_f8_e4m3<T, ne>;
    } else {
        static_assert(type_V == -1, "bad type");
        return nullptr;
    }
}

template <int ncols1>
__launch_bounds__(FATTN_KQ_STRIDE/2, 1)
static __global__ void flash_attn_mask_to_KV_max(
        const half2 * mask_ptr, int * KV_max_ptr, const int ne30, const int n_queries, const int64_t s31, const uint3 ne33, const int64_t s33, const int mask_kind,
        const int n_mask_rows) {
    const half2 * GGML_CUDA_RESTRICT mask   = mask_ptr;
    int         * GGML_CUDA_RESTRICT KV_max = KV_max_ptr;

    const int ne31     = gridDim.x;
    const int tid      = threadIdx.x;
    const int sequence = blockIdx.y;
    const int jt       = blockIdx.x;

    mask += fastmodulo(sequence, ne33)*s33 + (mask_kind == 2 ? 0 : jt*ncols1*s31);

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
            if (mask_kind == 2) {
                const int row = jt*ncols1 + j;
                if (row < n_queries) {
                    const int64_t limit = *(const int64_t *) (mask + row*s31);
                    all_inf = all_inf && KV_max_sj + 2*tid >= limit;
                }
            } else if (jt*ncols1 + j >= n_mask_rows) {
                // QWEN4DAY0: rows past the mask's allocation are not read. Masks here are not padded to whole ncols1 tiles
                // (ne[1] = tokens per stream), so the stock scan read past the end on every scanned ubatch whose length is not
                // a multiple of ncols1 (garbage could lower or raise KV_max; on Qwen4's wide-row QSA mask it faulted).
            } else if (mask_kind == 1) {
                const uint32_t * row = (const uint32_t *) (mask + j*s31);
                const int k = KV_max_sj + 2*tid;
                all_inf = all_inf && ((row[k >> 5] >> (k & 31)) & 3u) == 0;
            } else {
                const float2 tmp = __half22float2(mask[j*s31 + KV_max_sj/2 + tid]);
                all_inf = all_inf && int(isinf(tmp.x)) && int(isinf(tmp.y));
            }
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

// [ROUNDFIX] one bit per KV tile of nbatch_fa keys: 1 if any mask row of the query tile sees a key in it.
// Grid (words, query tiles, mask sequences); one warp per tile, 32 warps per block = one 32-bit word.
// The rows mirror flash_attn_ext_f16_load_mask: row = (jt*token_step + r) mod n_queries.
static __global__ void flash_attn_mask_to_live_tiles(
        const half * __restrict__ mask, uint32_t * __restrict__ bits, const int n_kv, const int nbatch_fa,
        const int n_words, const int mask_rows, const int token_step, const int n_queries,
        const int64_t s31, const int64_t s33, const int mask_kind) {
    const int word = blockIdx.x;
    const int jt   = blockIdx.y;
    const int seq  = blockIdx.z;
    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int kb   = word*32 + warp;
    __shared__ uint32_t word_bits;
    if (threadIdx.x == 0) {
        word_bits = 0;
    }
    __syncthreads();
    bool live = false;
    if ((int64_t) kb*nbatch_fa < n_kv) {
        const half * m = mask + seq*s33;
        for (int r = 0; r < mask_rows; ++r) {
            const int row = (jt*token_step + r) % n_queries;
            for (int i = lane; i < nbatch_fa; i += WARP_SIZE) {
                const int k = kb*nbatch_fa + i;
                const half * mr = m + row*s31;
                if (k < n_kv && (mask_kind == 2 ? k < *(const int64_t *) mr :
                        mask_kind == 1 ? ((((const uint32_t *) mr)[k >> 5] >> (k & 31)) & 1u) != 0 :
                        __half2float(mr[k]) != -INFINITY)) {
                    live = true;
                }
            }
        }
    }
    live = __any_sync(0xFFFFFFFF, live);
    if (lane == 0 && live) {
        atomicOr(&word_bits, 1u << warp);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        bits[(int64_t(seq)*gridDim.y + jt)*n_words + word] = word_bits;
    }
}

static bool ggml_cuda_fattn_skip_dead_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_FA_SKIP_DEAD");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

void ggml_cuda_flash_attn_ext_compact_mask(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, int32_t n_queries, int32_t ncols1, int32_t n_kv_max, cudaStream_t stream);
void ggml_cuda_flash_attn_ext_set_rows_window(int64_t q0, int c0);
bool ggml_cuda_flash_attn_ext_lists_from_rows(
        ggml_backend_cuda_context & ctx, const ggml_tensor * rows, const ggml_tensor * mask, int32_t * indices, int32_t * counts,
        int32_t n_queries, int32_t ncols1, int32_t n_kv_max, int64_t n_lists);

template<int D, int ncols1, int ncols2, bool compact_q5g6 = false> // D == head size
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
        float * __restrict__ lse = nullptr) { // fork (LSA compensation): [H, T, S] row log-sum-exp, combine-kernel row order
    using query_layout = ggml_fattn_query_layout<ncols1, ncols2, compact_q5g6>;

    const int jc = blockIdx.y*ncols2 + blockIdx.z;
    const int j = query_layout::token(jc);
    const int c = query_layout::head(jc);

    constexpr int ncols = ncols1*ncols2;

    const int tile_idx = blockIdx.x; // One block per output tile.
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

    if (jt*query_layout::token_step + j >= ne01 || zt_gqa*ncols2 + c >= gqa_ratio) {
        return;
    }

    dst += sequence*ne02*ne01*D + jt*ne02*(query_layout::token_step*D) + zt_Q*D + (j*ne02 + c)*D + tid;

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

    if (lse != nullptr && tid == 0) {
        const int row = (sequence*ne01 + jt*query_layout::token_step + j)*ne02 + zt_Q + c;
        lse[row] = rowsum > 0.0f ? max_val + logf(rowsum) : -INFINITY;
    }

    // Write back final result (a row with no visible key is 0, as in the single-block path):
    *dst = rowsum == 0.0f ? 0.0f : dst_val / rowsum;
}

// General fixup kernel for the case where the number of blocks per tile is not uniform across tiles
// (blocks_num.x not a multiple of ntiles_dst)
template <int D, int ncols1, int ncols2, bool compact_q5g6 = false> // D == head size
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
    using query_layout = ggml_fattn_query_layout<ncols1, ncols2, compact_q5g6>;

    const int jc = blockIdx.y*ncols2 + blockIdx.z;
    const int j = query_layout::token(jc);
    const int c = query_layout::head(jc);

    constexpr int ncols = ncols1*ncols2;

    const int bidx0 = blockIdx.x;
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

    if (jt*query_layout::token_step + j >= ne01 || zt_gqa*ncols2 + c >= gqa_ratio) {
        return;
    }

    dst += sequence*ne02*ne01*D + jt*ne02*(query_layout::token_step*D) + zt_Q*D + (j*ne02 + c)*D + tid;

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

    // Write back final result (a row with no visible key is 0, as in the single-block path):
    *dst = rowsum == 0.0f ? 0.0f : dst_val / rowsum;
}

// bounded: [FA-BMERGE] GGML_CUDA_FA_BOUNDED_MERGE=1 (default off): skip parallel blocks with no visible key (l == 0, their
// parts are never read) and write 0 for a row with no visible key at all (instead of 0/0).
template<int D, bool rot = false, bool bounded = false> // D == head size; rot: [#139] SJ-KVaRN fused output rotation of the final row
__launch_bounds__(D, 1)
static __global__ void flash_attn_combine_results(
        const float  * __restrict__ VKQ_parts,
        const float2 * __restrict__ VKQ_meta,
        float * __restrict__ dst,
        const int parallel_blocks,
        float * __restrict__ lse = nullptr,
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

    __syncthreads();

    for (int l = tid; l < parallel_blocks; l += D) {
        if constexpr (bounded) {
            meta[l].x = meta[l].y == 0.0f ? 0.0f : expf(meta[l].x - kqmax);
        } else {
            meta[l].x = expf(meta[l].x - kqmax);
        }
    }

    __syncthreads();

    float VKQ_numerator   = 0.0f;
    float VKQ_denominator = 0.0f;
    for (int l = 0; l < parallel_blocks; ++l) {
        if constexpr (bounded) {
            if (meta[l].y == 0.0f) {
                continue; // [FA-BMERGE] empty block: adds exactly 0, its parts are not read
            }
        }
        const float KQ_max_scale = meta[l].x;

        VKQ_numerator   += KQ_max_scale * VKQ_parts[l*D + tid];
        VKQ_denominator += KQ_max_scale * meta[l].y;
    }
    if (l2_discard) { // [L2HINT] GGML_CUDA_L2_HINTS & 1: every read of this row's parts and meta is done; drop them from L2
        __syncthreads();
        ggml_cuda_l2_discard_range(VKQ_parts, (int64_t) parallel_blocks*D*sizeof(float), tid, D);
        ggml_cuda_l2_discard_range(VKQ_meta, (int64_t) parallel_blocks*sizeof(float2), tid, D);
    }
    if (lse != nullptr && tid == 0) { // fork: [H, T, S] row log-sum-exp, same row order as dst
        lse[j_dst_unrolled] = VKQ_denominator > 0.0f ? kqmax + logf(VKQ_denominator) : -INFINITY;
    }

    if constexpr (bounded) {
        if (VKQ_denominator == 0.0f) {
            VKQ_numerator   = 0.0f; // [FA-BMERGE] no visible key: output 0 (after the LSE, which stays -inf; preserve NaN)
            VKQ_denominator = 1.0f;
        }
    }

    if constexpr (rot) {
        static_assert(D == 256, "plain H256");
        __shared__ float rot_buf[D];
        dst[tid] = sj_kvarn_rot256_block(VKQ_numerator / VKQ_denominator, tid, rot_buf);
        return;
    }
    dst[tid] = VKQ_numerator / VKQ_denominator;
}

// Packed half-D (128 active channels per head) combine for basis128 GQA16H-F16V:
// halves VKQ_parts DRAM traffic and precomputes expf once per split.
template <bool bounded = false>
__launch_bounds__(128, 2)
static __global__ void flash_attn_combine_results_half128(
        const float  * __restrict__ VKQ_parts,
        const float2 * __restrict__ VKQ_meta,
        float * __restrict__ dst,
        const int parallel_blocks,
        float * __restrict__ lse = nullptr,
        const bool l2_discard = false) {
    constexpr int DH = 128;

    const int ne01 = gridDim.x;
    const int ne02 = gridDim.y;

    const int col      = blockIdx.x;
    const int head     = blockIdx.y;
    const int sequence = blockIdx.z;

    const int64_t j_dst_unrolled = ((int64_t) sequence * ne01 + col) * ne02 + head;

    VKQ_parts += (size_t) j_dst_unrolled * parallel_blocks * DH;
    VKQ_meta  += (size_t) j_dst_unrolled * parallel_blocks;
    dst       += (size_t) j_dst_unrolled * (2 * DH);

    const int tid = threadIdx.x;
    __builtin_assume(tid < DH);

    extern __shared__ float2 meta[];
    for (int i = tid; i < 2 * parallel_blocks; i += DH) {
        ((float *) meta)[i] = ((const float *) VKQ_meta)[i];
    }

    __syncthreads();

    float kqmax;
    if constexpr (bounded) {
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

    __syncthreads();

    for (int l = tid; l < parallel_blocks; l += DH) {
        if constexpr (bounded) {
            meta[l].x = meta[l].y == 0.0f ? 0.0f : expf(meta[l].x - kqmax);
        } else {
            meta[l].x = expf(meta[l].x - kqmax);
        }
    }

    __syncthreads();

    float VKQ_numerator   = 0.0f;
    float VKQ_denominator = 0.0f;
    for (int l = 0; l < parallel_blocks; ++l) {
        if constexpr (bounded) {
            if (meta[l].y == 0.0f) {
                continue;
            }
        }
        const float KQ_max_scale = meta[l].x;
        VKQ_numerator   += KQ_max_scale * VKQ_parts[(size_t) l * DH + tid];
        VKQ_denominator += KQ_max_scale * meta[l].y;
    }

    if (l2_discard) {
        __syncthreads();
        ggml_cuda_l2_discard_range(VKQ_parts, (int64_t) parallel_blocks * DH * sizeof(float), tid, DH);
        ggml_cuda_l2_discard_range(VKQ_meta, (int64_t) parallel_blocks * sizeof(float2), tid, DH);
    }

    if (lse != nullptr && tid == 0) {
        lse[j_dst_unrolled] = VKQ_denominator > 0.0f ? kqmax + logf(VKQ_denominator) : -INFINITY;
    }

    if constexpr (bounded) {
        if (VKQ_denominator == 0.0f) {
            VKQ_numerator   = 0.0f;
            VKQ_denominator = 1.0f;
        }
    }

    const int half_side = (head >> 4) & 1;
    dst[half_side * DH + tid]       = VKQ_numerator / VKQ_denominator;
    dst[(1 - half_side) * DH + tid] = 0.0f;
}

// fork: device pointer to one KV bound (multiple of FATTN_KQ_STRIDE) for a single-query-tile, single-sequence launch
// that neither scans its mask nor uses sparse indices; set by the SJ compact path around its f16 attention call.
inline thread_local const int * ggml_cuda_fattn_kv_max_override = nullptr;
// fork: when true, ggml_cuda_fattn_kv_max_override points to [Q->ne[3] * ntiles_x] padded KV bounds (multiple of FATTN_KQ_STRIDE).
inline thread_local bool ggml_cuda_fattn_kv_max_override_multi = false;
// fork: SJ-KVaRN live-record list ([0] = count, then the live body record ids in order) for the stream decode kernel,
// passed in its KV_max slot; set around the launch by the opt-in record skip (GGML_SJKVARN_LIVE_RECORDS=1).
inline thread_local const int * ggml_cuda_fattn_sj_live_records = nullptr;
// [POSTREV4] set around the per-user launches of GGML_SJKVARN_MU_SPLIT: the 4/4 stream launcher takes the live-record walk
inline thread_local bool ggml_cuda_fattn_sj_live_force = false;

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

// fork (ARG-3): GGML_CUDA_SJ_FILL=1 (default off) split cost policy for the SJ-KVaRN 4/4 scalar body on SM80/86. Callers opt in
// with sj_fill_kv_splits > 0 and name their route (sj_fill_route): the 4/4 stream decode kernel (route "stream", 1 query row),
// the 4/4 fast kernel (route "fast", 2..8 rows; KV split = parallel_blocks for both), the W8 kernel (route "w8") and the
// SJ-KVaRN MMA tile kernel (route "tile", stream-k blocks per output tile: per-head mask + sinks nodes).
// Inkling 24ink deep decode/verify: the far/near split's far node (broadcast far mask, no sinks, LSE, fused rotation) runs
// fattn.cu switch_ncols2 -> sj_kvarn_direct -> stream_impl -> fast_try (fattn-sjkvarn-fast.cu) at 2..8 rows, stream at 1.
enum ggml_cuda_sj_fill_route_id { SJ_FILL_ROUTE_STREAM = 0, SJ_FILL_ROUTE_TILE = 1, SJ_FILL_ROUTE_FAST = 2, SJ_FILL_ROUTE_W8 = 3, SJ_FILL_ROUTE_N = 4 };
// SJKV-FILL (GGML_SJKVARN_FAST_FILL=1, default off): finer KV split for the SJ-KVaRN 4/4 fast kernel at short depth (see launch_fattn).
static inline bool ggml_cuda_sjkvarn_fast_fill_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_SJKVARN_FAST_FILL"); return e && *e && atoi(e) != 0; }();
    return on;
}

static inline bool ggml_cuda_sj_fill_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_SJ_FILL"); return e && strcmp(e, "1") == 0; }();
    return on;
}

static inline bool ggml_cuda_sj_fill_eligible(const int cc, const ggml_tensor * KQV, const ggml_tensor * K, const ggml_tensor * V) {
    return (cc == 800 || cc == 860) && KQV->src[6] != nullptr && ggml_get_op_params_i32(KQV, 5) == ((4 << 8) | 4) &&
        ggml_get_op_params_i32(KQV, 7) == GGML_TYPE_F32 && K->type == GGML_TYPE_TQ6_0 && V->type == GGML_TYPE_TQ6_0;
}

// engage proof for gates (opt-in path only), printed by a real attention launch, per route r: [0] the first call, [1] the first
// decode-sized call (<= 16 query rows) at 64K+ positions, [2] the first such call where the policy picked another split than
// the default rule (no [2] line in a run = no effect on deep decode). A short prompt tail (<= 16 rows at 64K+) looks the same
// as decode at the op level, so a call counts as decode only once the K buffer of the first such call is seen again (the next
// forward of that layer): a prompt tail visits each layer once, the decode that follows visits it again.
// WARN level: llama-server's log callback maps GGML INFO to trace verbosity (common/log.cpp common_log_get_verbosity), so an
// INFO line never reaches a default server log (the W-REC-4b gate saw 0 lines in every f cell for that reason).
static inline void ggml_cuda_sj_fill_log(const int r, const char * fn, const void * k_data, const int64_t n_kv, const int64_t n_q,
        const int split, const int split_default, const bool differs) {
    static const char * names[SJ_FILL_ROUTE_N] = { "stream", "tile", "fast", "w8" };
    static bool logged[SJ_FILL_ROUTE_N][3] = {};
    static const void * first_k[SJ_FILL_ROUTE_N] = {};
    static bool second_pass[SJ_FILL_ROUTE_N] = {};
    const bool small = n_kv >= 65536 && n_q <= 16;
    if (small && !second_pass[r]) {
        if (first_k[r] == nullptr) {
            first_k[r] = k_data;
        } else if (first_k[r] == k_data) {
            second_pass[r] = true;
        }
    }
    const bool deep = small && second_pass[r];
    const bool diff = deep && differs;
    if (!logged[r][0] || (deep && !logged[r][1]) || (diff && !logged[r][2])) {
        logged[r][0] = true;
        logged[r][1] = logged[r][1] || deep;
        logged[r][2] = logged[r][2] || diff;
        GGML_LOG_WARN("%s: SJ fill split ENGAGED: route %s, n_kv %d, n_q %d, split %d (default rule %d)%s\n", fn, names[r],
                (int) n_kv, (int) n_q, split, split_default, diff ? " [deep decode, split differs]" : deep ? " [deep decode]" : "");
    }
}

// fork: [TILEROT] KV_max trims visits after the stream-K partition is fixed.
inline bool ggml_cuda_fa_tilerot_should_rotate(const int blocks, const int tiles, const int kv_tiles) {
    static std::atomic<int> n_rot{0};
    static std::atomic<bool> noted_whole{false};
    if (ggml_fa_tilerot_changes_order(blocks, tiles, kv_tiles)) {
        const int n = n_rot.fetch_add(1);
        if (n < 8) {
            GGML_LOG_WARN("[TILEROT] ENGAGED rotated launch %d: blocks=%d output_tiles=%d kv_tiles=%d\n", n + 1, blocks, tiles, kv_tiles);
        }
        return true;
    } else if (!noted_whole.exchange(true)) {
        GGML_LOG_WARN("[TILEROT] armed, but this grid keeps the K/V order (blocks=%d output_tiles=%d): default kernel instance\n", blocks, tiles);
    }
    return false;
}

template <int DV, int ncols1, int ncols2, bool compact_q5g6 = false>
void launch_fattn(
    ggml_backend_cuda_context & ctx, ggml_tensor * dst, fattn_kernel_t fattn_kernel, const int nwarps, const size_t nbytes_shared,
    const int nbatch_fa, const bool need_f16_K, const bool need_f16_V, const bool stream_k, const bool use_sparse,
    const int warp_size = WARP_SIZE,
    float * partial_dst = nullptr, float2 * partial_meta = nullptr,
    const int parallel_blocks_override = 0, const bool async_kv_preload = false, const int sj_fill_kv_splits = 0,
    const bool skip_dead_tiles = false, const int sj_fill_route = SJ_FILL_ROUTE_STREAM,
    const char * sj_kernel_name = nullptr, fattn_kernel_t tilerot_kernel = nullptr,
    const bool half128_parts = false
) {
    if constexpr (compact_q5g6) {
        GGML_ASSERT(stream_k && !use_sparse && dst->src[0]->ne[1] == 5 && dst->src[0]->ne[3] == 1);
        GGML_ASSERT(dst->src[0]->ne[2] == 6 * dst->src[1]->ne[2]);
    }

    using query_layout = ggml_fattn_query_layout<ncols1, ncols2, compact_q5g6>;

    constexpr int ncols = ncols1 * ncols2;

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));

    const ggml_tensor * mask    = dst->src[3];
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (use_sparse && ncols1 == 1) {
        if (const ggml_tensor * eff_mask = ggml_cuda_topk_hist_direct_effective_mask(ctx, dst, ncols1)) {
            mask = eff_mask;
        }
    }
#endif
    const ggml_tensor * sinks   = dst->src[4];
    const ggml_tensor * kv_rows = ggml_flash_attn_ext_get_kv_rows(dst); // kv_rows: src[9] here (upstream uses src[5], taken by SJ-KVaRN)

    // with kv_rows the kernel iterates over the mask columns and reads K/V rows through kv_rows
    const int64_t n_kv_cols = kv_rows ? kv_rows->ne[0] : K->ne[1];
    GGML_ASSERT(!kv_rows || !use_sparse);

    ggml_tensor * KQV = dst;
    const bool output_partial = partial_dst != nullptr;
    GGML_ASSERT(output_partial == (partial_meta != nullptr));
    GGML_ASSERT(!output_partial || !stream_k);
    GGML_ASSERT(!ggml_cuda_fattn_sj_kvarn_rot(KQV) || (!stream_k && !output_partial)); // [#139] combine_results rotates
    GGML_ASSERT(!half128_parts || (!stream_k && !output_partial && DV == 256 && !ggml_cuda_fattn_sj_kvarn_rot(KQV)));

    GGML_ASSERT(Q->type == GGML_TYPE_F32);
    GGML_ASSERT(KQV->type == GGML_TYPE_F32);

    GGML_ASSERT(Q->nb[0] == ggml_element_size(Q));
    GGML_ASSERT(K->nb[0] == ggml_element_size(K));
    GGML_ASSERT(V->nb[0] == ggml_element_size(V));

    GGML_ASSERT(!mask || mask->type == GGML_TYPE_F16 || mask->type == GGML_TYPE_I32 || mask->type == GGML_TYPE_I64);
    GGML_ASSERT(!mask || mask->type != GGML_TYPE_I64 || (!use_sparse && mask->nb[1] == sizeof(int64_t)));
    // [#175] packed I32 masks also feed the sparse gather: the list builders (lists_from_rows, compact_mask) and the
    // sparse branch of flash_attn_ext_f16_load_mask read one bit per cell (LLAMA_QSA_ROWS_MASK on a G16 prefill tile)
    GGML_ASSERT(!mask || mask->type != GGML_TYPE_I32 || (mask->nb[1] & 3) == 0);

    ggml_cuda_pool & pool = ctx.pool();
    cudaStream_t main_stream = ctx.stream();
    const int id  = ggml_cuda_get_device();
    const int cc  = ggml_cuda_info().devices[id].cc;
    const int nsm = ggml_cuda_info().devices[id].nsm;

    // Scratch f16 K/V copies. The buffer type reserves space for them behind dst
    // (ggml_cuda_flash_attn_ext_get_f16_extra_data, upstream's design); these pool
    // allocations are only touched when that reservation does not cover the op
    // (dst is a view or lives in a foreign buffer), see the fallback below.
    ggml_cuda_pool_alloc<half>   K_f16(pool);
    ggml_cuda_pool_alloc<half>   V_f16(pool);

    ggml_cuda_pool_alloc<int>    KV_max(pool);
    ggml_cuda_pool_alloc<uint32_t> live_bits(pool); // before dst_tmp: the pool frees in reverse order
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

    const int ntiles_x = query_layout::query_tiles(Q->ne[1]);
    const int gqa_ratio    = Q->ne[2] / K->ne[2];
    const int ntiles_z_gqa = ((gqa_ratio + ncols2 - 1) / ncols2);
    const int ntiles_dst   = ntiles_x * ntiles_z_gqa * K->ne[2] * Q->ne[3];

    // sparse: a query tile of ncols1 queries shares one index list, the union of the queries' visible columns
    int32_t n_kv_max = 0;
    // SJ-KVaRN: K/V are the exact-row ring tensors; the attended range is the padded position count (op_params[6])
    const bool    is_sj_kvarn = KQV->src[6] != nullptr;
    const ggml_tensor * kv_counts = kv_rows ? ggml_flash_attn_ext_get_kv_rows_counts(KQV) : nullptr;
    if (kv_rows && (is_sj_kvarn || (KQV->src[8] != nullptr && kv_counts == nullptr) || output_partial || compact_q5g6)) {
        GGML_ABORT("launch_fattn: kv_rows (src[9]) is not supported together with SJ-KVaRN, QSA rows, partial output or compact_q5g6");
    }
    GGML_ASSERT(!kv_rows || ggml_is_contiguous(kv_rows));
    GGML_ASSERT(!kv_counts || ggml_nelements(kv_counts) == Q->ne[3]);
    if (use_sparse) {
        GGML_ASSERT(mask != nullptr);
        const int32_t n_kv_max_query = ggml_get_op_params_i32(KQV, 4);
        GGML_ASSERT(n_kv_max_query > 0);
        n_kv_max = std::min<int64_t>(K->ne[1], int64_t(ncols1)*n_kv_max_query);

        const size_t n_lists = size_t(ntiles_x) * mask->ne[3];

        KV_max.alloc(size_t(n_kv_max)*n_lists + n_lists);
        if (!ggml_cuda_flash_attn_ext_lists_from_rows(ctx, KQV->src[8], mask, KV_max.ptr, KV_max.ptr + size_t(n_kv_max)*n_lists,
                Q->ne[1], ncols1, n_kv_max, int64_t(n_lists))
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            && !ggml_cuda_topk_hist_direct_sparse_indices(ctx, KQV, KV_max.ptr, KV_max.ptr + size_t(n_kv_max)*n_lists,
                Q->ne[1], ncols1, n_kv_max, int64_t(n_lists))
#endif
            ) {
            ggml_cuda_flash_attn_ext_compact_mask(mask, KV_max.ptr, KV_max.ptr + size_t(n_kv_max)*n_lists, Q->ne[1], ncols1, n_kv_max, main_stream);
        }
    }

    // Optional optimization where the mask is scanned to determine whether part of the calculation can be skipped.
    // Only worth the overhead if there is at lease one FATTN_KQ_STRIDE x FATTN_KQ_STRIDE square to be skipped or
    //     multiple sequences of possibly different lengths, or kv_rows lists that end with padding.
    // TREE1SEQ (N5): arbitrary masks disable scan_mask (KV_max truncation reads unpadded rows and assumes causal/prefix work splits).
    const bool scan_mask = !use_sparse && !is_sj_kvarn && !kv_counts && !ggml_cuda_fattn_kv_max_override && !ggml_flash_attn_ext_is_mask_arbitrary(KQV) && mask && mask->ne[2] == 1 && n_kv_cols % FATTN_KQ_STRIDE == 0 && (Q->ne[1] >= 1024 || Q->ne[3] > 1 || kv_rows);
    if (scan_mask) {
        const int64_t s31 = mask->nb[1] / sizeof(half2);
        const int64_t s33 = mask->nb[3] / sizeof(half2);

        const dim3 blocks_num_KV_max(ntiles_x, Q->ne[3], 1);
        const dim3 block_dim_KV_max(FATTN_KQ_STRIDE/2, 1, 1);

        const int ne_KV_max = blocks_num_KV_max.x*blocks_num_KV_max.y;
        const int iter_k = n_kv_cols / FATTN_KQ_STRIDE;
        KV_max.alloc(ne_KV_max);
        ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num_KV_max, block_dim_KV_max, 0, main_stream);
        ggml_cuda_kernel_launch(flash_attn_mask_to_KV_max<ncols1>, launch_params,
            (const half2 *) mask->data, KV_max.ptr, iter_k, (int) Q->ne[1], s31, init_fastdiv_values(mask->ne[3]), s33, mask->type == GGML_TYPE_I64 ? 2 : mask->type == GGML_TYPE_I32,
            (int) mask->ne[1]);
        GGML_ASSERT(mask->type == GGML_TYPE_I64 || mask->ne[1] >= Q->ne[1]);
        CUDA_CHECK(cudaGetLastError());
    }

    const int * kv_max_ptr = KV_max.ptr;
    if (ggml_cuda_fattn_kv_max_override != nullptr) {
        GGML_ASSERT(!use_sparse && !scan_mask && !is_sj_kvarn && !kv_rows);
        GGML_ASSERT(ggml_cuda_fattn_kv_max_override_multi || (ntiles_x == 1 && Q->ne[3] == 1 && mask && mask->ne[3] == 1));
        GGML_ASSERT(K->ne[1] % FATTN_KQ_STRIDE == 0 && FATTN_KQ_STRIDE % nbatch_fa == 0);
        kv_max_ptr = ggml_cuda_fattn_kv_max_override;
    }
    if (ggml_cuda_fattn_sj_live_records != nullptr) {
        GGML_ASSERT(is_sj_kvarn && !use_sparse && !scan_mask && ggml_cuda_fattn_kv_max_override == nullptr);
        kv_max_ptr = ggml_cuda_fattn_sj_live_records;
    }

    // [ROUNDFIX] dead-tile bits for the compressed-KV MMA kernel (passed in the SJ-KVaRN descriptor slot).
    if (skip_dead_tiles && mask && !use_sparse && !is_sj_kvarn && !kv_rows && stream_k && !need_f16_K && !need_f16_V &&
            K->type != GGML_TYPE_F16 && warp_size == 32) {
        const int n_kv_tiles = (int) ((K->ne[1] + nbatch_fa - 1) / nbatch_fa);
        const int n_words    = (n_kv_tiles + 31) / 32;
        live_bits.alloc(size_t(n_words) * ntiles_x * mask->ne[3]);
        const dim3 grid_bits(n_words, ntiles_x, mask->ne[3]);
        ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(grid_bits, dim3(32*WARP_SIZE, 1, 1), 0, main_stream);
        ggml_cuda_kernel_launch(flash_attn_mask_to_live_tiles, lp,
            (const half *) mask->data, live_bits.ptr, (int) K->ne[1], nbatch_fa, n_words,
            query_layout::mask_rows, query_layout::token_step, (int) Q->ne[1],
            (int64_t) (mask->nb[1] / sizeof(half)), (int64_t) (mask->nb[3] / sizeof(half)), mask->type == GGML_TYPE_I64 ? 2 : mask->type == GGML_TYPE_I32);
        CUDA_CHECK(cudaGetLastError());
    }

    // K/V are shared by all slices when read through kv_rows
    if (kv_rows) {
        nb13 = 0;
        nb23 = 0;
    }

    const bool sj_wavefill_active = is_sj_kvarn && !stream_k && !output_partial && parallel_blocks_override == 0 &&
        sj_fill_kv_splits > 0 && !ggml_cuda_sj_fill_enabled() && ggml_cuda_sj_wavefill_enabled();

    const dim3 block_dim(warp_size, nwarps, 1);
    int max_blocks_per_sm = 1; // Max. number of active blocks limited by occupancy.
    if (sj_wavefill_active) {
        max_blocks_per_sm = ggml_cuda_fattn_cached_occupancy(
            id, reinterpret_cast<const void *>(fattn_kernel),
            block_dim.x * block_dim.y * block_dim.z, nbytes_shared);
    } else {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, fattn_kernel, block_dim.x * block_dim.y * block_dim.z, nbytes_shared));
    }
    GGML_ASSERT(max_blocks_per_sm > 0);
    int parallel_blocks = max_blocks_per_sm;

    const int64_t n_kv = use_sparse ? n_kv_max : (is_sj_kvarn ? ggml_get_op_params_i32(KQV, 6) : n_kv_cols);
    const int ntiles_KV = (n_kv + nbatch_fa - 1) / nbatch_fa; // Max. number of parallel blocks limited by KV cache length.

    dim3 blocks_num;
    // fork (LSA compensation): a stream-k launch writes the LSE output in the uniform fixup, so every output tile must be split
    // into the same number (>= 2) of blocks; the launch below forces that shape only when an LSE output is requested.
    const bool stream_k_lse = stream_k && ggml_flash_attn_ext_get_lse(KQV) != nullptr;
    GGML_ASSERT((!stream_k_lse || ntiles_KV >= 2) && "FA LSE output: stream-k needs >= 2 KV tiles");
    if (stream_k) {
        // Stream-K splits the work before the mask scan is applied, so skipped KV tiles make the blocks uneven.
        const bool prefer_whole_tiles = GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_DGX_SPARK && async_kv_preload && scan_mask;

        auto should_use_stream_k = [prefer_whole_tiles](const int cc, const int ntiles_dst, const int max_blocks, const int DKQ) {
            const int tiles_nwaves             = (ntiles_dst + max_blocks - 1) / max_blocks;
            const int tiles_efficiency_percent = 100 * ntiles_dst / (max_blocks*tiles_nwaves);

            if (prefer_whole_tiles && tiles_efficiency_percent >= 75) {
                return false;
            }
            if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                return true;
            }
            if (amd_wmma_available(cc) && DKQ == 64) {
                return true; // TODO better configuration
            }
            return tiles_efficiency_percent < 75;
        };

        const int  max_blocks   = max_blocks_per_sm*nsm;
        // [UBKLD2] opt-in GGML_CUDA_FA_DET=1: no stream-k split chosen by tile efficiency. Whether a launch splits the KV
        // range depends on the number of query tiles (the ubatch size), and a split sums each row in a different order,
        // so -ub 512 and -ub 2048 then differ in the last bits. Off: the efficiency rule as before.
        static const bool fa_det = [] { const char * e = getenv("GGML_CUDA_FA_DET"); return e != nullptr && atoi(e) != 0; }();
        // [FA-PF-SPLITKV] GGML_CUDA_FA_PF_SPLITKV=1 (default off): Ampere takes stream-k only when the last wave of whole tiles
        // is under 75% full. With this switch a query batch of >= 256 rows over >= 16K KV columns always splits the KV range
        // across every resident block (a fixup pass combines the partial tiles), so long-context prefill has no tail wave.
        // Summation order changes, so results differ in the last bits (rounding only).
        // Measured 12-23 (Glimmer 30B, 95.6K, ub 4096, RTX 3090 300 W): 1,260 -> 1,193 tok/s prefill (-5.3%); at ub 4096 the
        // whole-tile grid already fills the card, so the fixup only adds work. Kept opt-in for small-ubatch / few-head shapes.
        static const bool pf_splitkv = [] { const char * e = getenv("GGML_CUDA_FA_PF_SPLITKV"); return e != nullptr && atoi(e) != 0; }();
        const bool pf_split = pf_splitkv && !fa_det && Q->ne[1] >= 256 && n_kv >= 16384;
        const bool use_stream_k = stream_k_lse || pf_split || (!fa_det && should_use_stream_k(cc, ntiles_dst, max_blocks, Q->ne[0]));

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
        }

        // fork (ARG-3, route "tile"): GGML_CUDA_SJ_FILL=1 also on the SJ-KVaRN MMA tile kernel (stream-k). The split cost policy
        // picks the blocks per output tile; the grid is a whole multiple of the tiles (uniform fixup, LSE-safe: >= 2 with an LSE).
        if (sj_fill_kv_splits > 0 && ggml_cuda_sj_fill_enabled() && !output_partial && parallel_blocks_override == 0 &&
            ggml_cuda_sj_fill_eligible(cc, KQV, K, V)) {
            const int sj_fill_default = (int) blocks_num.x / ntiles_dst;
            int split = ggml_cuda_sj_fill_split(nsm, max_blocks_per_sm, ntiles_dst, ntiles_KV,
                                               n_kv, sj_fill_kv_splits, ggml_nrows(KQV));
            if (stream_k_lse) {
                split = std::max(split, 2);
            }
            const bool differs = (int) blocks_num.x != split*ntiles_dst; // the default grid may not be a whole multiple
            blocks_num.x = split*ntiles_dst;
            ggml_cuda_sj_fill_log(SJ_FILL_ROUTE_TILE, __func__, K->data, n_kv, Q->ne[1], split, sj_fill_default, differs);
        }

        if (ntiles_dst % blocks_num.x != 0) { // Fixup is only needed if the SMs work on fractional tiles.
            dst_tmp_meta.alloc((size_t(blocks_num.x) * ncols * (2 + DV/2)));
        }
    } else {
        // parallel_blocks must not be larger than what the tensor size allows:
        parallel_blocks = output_partial ? 1 : std::min(parallel_blocks, ntiles_KV);

        // If ntiles_total % blocks_per_wave != 0 then some efficiency is lost due to tail effects.
        // Test whether parallel_blocks can be set to a higher value for better efficiency.
        const int blocks_per_wave = nsm * max_blocks_per_sm;
        int nwaves_best = 0;
        int efficiency_percent_best = 0;
        for (int parallel_blocks_test = parallel_blocks;
                !output_partial && parallel_blocks_test <= ntiles_KV; ++parallel_blocks_test) {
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
            // SJ-KVaRN stream kernels pick their own KV split (never together with output_partial)
            GGML_ASSERT(!output_partial);
            parallel_blocks = std::min(parallel_blocks_override, ntiles_KV);
        }

        // fork: the scalar 4/4 stream / fast / W8 launchers supply their intra-block KV split count (route sj_fill_route).
        if (sj_fill_kv_splits > 0 && ggml_cuda_sj_fill_enabled() && !output_partial && parallel_blocks_override == 0 &&
            ggml_cuda_sj_fill_eligible(cc, KQV, K, V)) {
            const int sj_fill_default = parallel_blocks;
            parallel_blocks = ggml_cuda_sj_fill_split(nsm, max_blocks_per_sm, ntiles_dst, ntiles_KV,
                                                     n_kv, sj_fill_kv_splits, ggml_nrows(KQV));
            ggml_cuda_sj_fill_log(sj_fill_route == SJ_FILL_ROUTE_TILE ? SJ_FILL_ROUTE_STREAM : sj_fill_route, __func__, K->data, n_kv,
                                  Q->ne[1], parallel_blocks, sj_fill_default,
                                  parallel_blocks != sj_fill_default);
        }

        // Wave-filling KV split count (GGML_CUDA_SJ_WAVEFILL=1, default off):
        // Smallest split count whose last wave is >= 97% full within KV-tile and combine-cost caps.
        int sj_wf_before = 0;
        if (sj_wavefill_active) {
            const bool has_lse = ggml_flash_attn_ext_get_lse(KQV) != nullptr;
            sj_wf_before = has_lse ? std::max(parallel_blocks, 2) : parallel_blocks;
            parallel_blocks = ggml_cuda_sj_wavefill_split(
                nsm, max_blocks_per_sm, ntiles_dst, n_kv, nbatch_fa,
                (int) K->ne[2], DV, ggml_nrows(KQV), ggml_cuda_info().devices[id].smpb,
                has_lse ? 2 : 1);
        }

        // SJKV-FILL (GGML_SJKVARN_FAST_FILL=1, default off): the 4/4 fast kernel (route "fast") splits the sealed body by
        // 16-position strips (s_lo/s_hi in fattn-sjkvarn-fast.cu), so it can split finer than the 128-position KV tiles that
        // cap parallel_blocks above. At short depth that cap leaves the only wave part empty (27B 2-card verify at ~3K: 44
        // splits x 2 KV heads = 88 blocks on 82 SMs x 2 slots). Raise the split count to fill one wave, keeping >= 2 strips
        // of positions per split. A split with no body strips and no exact rows writes a zero partial (kq_sum 0) that the
        // combine weights out. Changes only the summation order (rounding), not the arithmetic.
        if (sj_fill_route == SJ_FILL_ROUTE_FAST && sj_fill_kv_splits > 0 && is_sj_kvarn && !output_partial &&
                parallel_blocks_override == 0 && !sj_wavefill_active && !ggml_cuda_sj_fill_enabled() &&
                ggml_cuda_sjkvarn_fast_fill_enabled()) {
            const int pb_wave  = std::max(1, blocks_per_wave / std::max(1, ntiles_dst));
            const int pb_strip = (int) std::max<int64_t>(1, n_kv / (32 * (int64_t) sj_fill_kv_splits));
            const int pb_fill  = std::min(pb_wave, pb_strip);
            if (pb_fill > parallel_blocks) {
                static std::atomic_flag logged = ATOMIC_FLAG_INIT;
                if (!logged.test_and_set(std::memory_order_relaxed)) {
                    GGML_LOG_WARN("%s: ENGAGED GGML_SJKVARN_FAST_FILL: %s n_kv %d tiles %d splits %d -> %d (wave %d blocks)\n",
                        __func__, sj_kernel_name ? sj_kernel_name : "sj_kvarn_fast", (int) n_kv, ntiles_dst, parallel_blocks,
                        pb_fill, blocks_per_wave);
                }
                parallel_blocks = pb_fill;
            }
        }

        // fork (LSA compensation): an LSE output (src[9]) is written by the parallel-block combine, so keep >= 2 blocks
        if (ggml_flash_attn_ext_get_lse(KQV) != nullptr) {
            GGML_ASSERT(!output_partial && ntiles_KV >= 2 && "FA LSE output needs the parallel-block combine");
            parallel_blocks = std::max(parallel_blocks, 2);
        }

        if (sj_wavefill_active && parallel_blocks != sj_wf_before) {
            static const char * route_names[SJ_FILL_ROUTE_N] = {
                "sj_kvarn_stream", "sj_kvarn_tile", "sj_kvarn_fast", "sj_kvarn_w8"
            };
            const int r = (sj_fill_route >= 0 && sj_fill_route < SJ_FILL_ROUTE_N) ? sj_fill_route : 0;
            const char * kname = sj_kernel_name != nullptr ? sj_kernel_name : route_names[r];
            const double wave_cap = (double) blocks_per_wave;
            ggml_cuda_sj_wavefill_log_once(
                kname, ntiles_dst, sj_wf_before, parallel_blocks,
                (double) (int64_t(ntiles_dst) * sj_wf_before) / wave_cap,
                (double) (int64_t(ntiles_dst) * parallel_blocks) / wave_cap);
        }

        if (output_partial) {
            // MMA kernels flatten Q tiles, GQA groups, KV heads, and sequences
            // into blockIdx.x. A multidimensional grid would duplicate every
            // tile once per KV head. One block per complete tile also avoids
            // fixups while preserving exact partial numerator/meta output.
            blocks_num.x = ntiles_dst;
            blocks_num.y = 1;
            blocks_num.z = 1;
        } else {
            blocks_num.x = ntiles_x;
            blocks_num.y = parallel_blocks;
            blocks_num.z = ntiles_z_gqa*K->ne[2]*Q->ne[3];
        }

        if (parallel_blocks > 1) {
            dst_tmp.alloc(half128_parts ? (parallel_blocks * (ggml_nelements(KQV) / 2)) : (parallel_blocks*ggml_nelements(KQV)));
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

    // fork: [TILEROT] Plan occupancy and fixup storage with the default kernel since register usage can differ.
    if (tilerot_kernel && stream_k && ggml_cuda_fa_tilerot_should_rotate((int) blocks_num.x, ntiles_dst, ntiles_KV)) {
        fattn_kernel = tilerot_kernel;
    }

    ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num, block_dim, nbytes_shared, main_stream);
    ggml_cuda_kernel_launch(fattn_kernel, launch_params,
        (const char *) Q->data,
        K_data,
        V_data,
        mask ? ((const char *) mask->data) : nullptr,
        sinks ? ((const char *) sinks->data) : nullptr,
        kv_max_ptr,
        kv_rows ? (const int *) kv_rows->data : nullptr,
        output_partial ? partial_dst : (!stream_k && parallel_blocks > 1 ? dst_tmp.ptr : (float *) KQV->data),
        output_partial ? partial_meta : dst_tmp_meta.ptr,
        scale, max_bias, m0, m1, n_head_log2, logit_softcap,
        Q->ne[0], ne01,     Q->ne[2], Q->ne[3], Q->nb[1], Q->nb[2], Q->nb[3],
        K->ne[0], n_kv, K->ne[2], K->ne[3], nb11, nb12, nb13,
        nb21, nb22, nb23,
        mask ? mask->ne[1] : 0, mask ? mask->ne[2] : 0, mask ? mask->ne[3] : 0,
        mask ? (mask->type == GGML_TYPE_I64 ? INT_MIN : mask->type == GGML_TYPE_I32 ? mask->nb[1] | 1 : mask->nb[1]) : 0, mask ? mask->nb[2] : 0, mask ? mask->nb[3] : 0,
        is_sj_kvarn ? ggml_cuda_qsa_resident_body(KQV->src[5]) : nullptr,
        is_sj_kvarn ? (const int32_t *) KQV->src[6]->data : (kv_counts ? (const int32_t *) kv_counts->data : (const int32_t *) live_bits.ptr)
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
            float * lse_ptr = stream_k_lse ? (float *) ggml_flash_attn_ext_get_lse(KQV)->data : nullptr;

            bool fast_done = false;
            if constexpr (DV == 256 && !compact_q5g6) {
                const int fmode = ggml_cuda_q4_fa_fixup_fast_mode();
                ggml_cuda_q4_qsa_gate_fuse_active qgf_info;
                const bool qgf_try = !ggml_cuda_q4_fa_fixup_fast_explicit_off() &&
                    fmode != 2 && bpt >= 2 && bpt <= 256 &&
                    ggml_cuda_q4_qsa_gate_fuse_query_fa(KQV, Q, lse_ptr, qgf_info);
                if (qgf_try) {
                    ggml_cuda_pool_alloc<float> ref_fa(ctx.pool());
                    if (ggml_cuda_q4_qsa_gate_fuse_mode() == 2) {
                        const size_t n_kqv = (size_t) ggml_nelements(KQV);
                        ref_fa.alloc(n_kqv);
                        CUDA_CHECK(cudaMemcpyAsync(ref_fa.ptr, KQV->data, n_kqv * sizeof(float), cudaMemcpyDeviceToDevice, main_stream));
                        flash_attn_stream_k_fixup_uniform<DV, ncols1, ncols2, compact_q5g6>
                            <<<blocks_num_combine, block_dim_combine, 0, main_stream>>>
                            (ref_fa.ptr, dst_tmp_meta.ptr,
                             Q->ne[1], Q->ne[2], K->ne[2], nblocks_sk,
                             gqa_ratio, bpt, fd0, fd1, fd2, nullptr);
                        CUDA_CHECK(cudaGetLastError());
                    }
                    fast_done = ggml_cuda_q4_qsa_gate_fuse_fixup_uniform_256_try(
                        ctx, KQV, Q, dst_tmp_meta.ptr,
                        (int) Q->ne[1], (int) Q->ne[2], (int) K->ne[2], nblocks_sk,
                        gqa_ratio, bpt, ntiles_dst, ncols1, ncols2,
                        fd0, fd1, fd2, lse_ptr, ref_fa.ptr);
                }
                if (!fast_done && fmode > 0) {
                    ggml_cuda_pool_alloc<float> ref_dst(ctx.pool());
                    ggml_cuda_pool_alloc<float> ref_lse(ctx.pool());
                    const size_t n_kqv = (size_t) ggml_nelements(KQV);
                    const size_t n_lse = stream_k_lse ? (size_t) ggml_nelements(ggml_flash_attn_ext_get_lse(KQV)) : 0;
                    if (fmode == 2) {
                        ref_dst.alloc(n_kqv);
                        CUDA_CHECK(cudaMemcpyAsync(ref_dst.ptr, KQV->data, n_kqv * sizeof(float), cudaMemcpyDeviceToDevice, main_stream));
                        if (stream_k_lse) {
                            ref_lse.alloc(n_lse);
                            CUDA_CHECK(cudaMemcpyAsync(ref_lse.ptr, lse_ptr, n_lse * sizeof(float), cudaMemcpyDeviceToDevice, main_stream));
                        }
                        flash_attn_stream_k_fixup_uniform<DV, ncols1, ncols2, compact_q5g6>
                            <<<blocks_num_combine, block_dim_combine, 0, main_stream>>>
                            (ref_dst.ptr, dst_tmp_meta.ptr,
                             Q->ne[1], Q->ne[2], K->ne[2], nblocks_sk,
                             gqa_ratio, bpt, fd0, fd1, fd2,
                             stream_k_lse ? ref_lse.ptr : nullptr);
                    }
                    fast_done = ggml_cuda_q4_fa_fixup_uniform_256_try(
                        (float *) KQV->data, dst_tmp_meta.ptr,
                        (int) Q->ne[1], (int) Q->ne[2], (int) K->ne[2], nblocks_sk,
                        gqa_ratio, bpt, ntiles_dst, ncols1, ncols2,
                        fd0, fd1, fd2, lse_ptr, main_stream);
                    if (fast_done && fmode == 2) {
                        ggml_cuda_q4_fa_fixup_cmp_u32(KQV->data, ref_dst.ptr, n_kqv, 1, main_stream);
                        if (stream_k_lse) {
                            ggml_cuda_q4_fa_fixup_cmp_u32(lse_ptr, ref_lse.ptr, n_lse, 2, main_stream);
                        }
                    }
                }
            }
            if (!fast_done) {
                flash_attn_stream_k_fixup_uniform<DV, ncols1, ncols2, compact_q5g6>
                    <<<blocks_num_combine, block_dim_combine, 0, main_stream>>>
                    ((float *) KQV->data, dst_tmp_meta.ptr,
                     Q->ne[1], Q->ne[2], K->ne[2], nblocks_sk,
                     gqa_ratio, bpt, fd0, fd1, fd2, lse_ptr);
            }
        } else if (ntiles_dst % blocks_num.x != 0) {
            GGML_ASSERT(!stream_k_lse);
            // General fixup for the cases where nblocks_stream_k < ntiles_dst.
            const int total_work = ntiles_KV * ntiles_dst;

            const uint3 fd_k_j_z_ne12 = init_fastdiv_values(ntiles_KV * ntiles_x * ntiles_z_gqa * K->ne[2]);
            const uint3 fd_k_j_z      = init_fastdiv_values(ntiles_KV * ntiles_x * ntiles_z_gqa);
            const uint3 fd_k_j        = init_fastdiv_values(ntiles_KV * ntiles_x);
            const uint3 fd_k          = init_fastdiv_values(ntiles_KV);

            const dim3 block_dim_combine(DV, 1, 1);
            const dim3 blocks_num_combine = {blocks_num.x, ncols1, ncols2};

            flash_attn_stream_k_fixup_general<DV, ncols1, ncols2, compact_q5g6>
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
        if (ggml_cuda_l2_discard_on()) {
            ggml_cuda_l2_count(GGML_CUDA_L2S_FA_COMBINE, Q->ne[1]);
        }
        float * lse_ptr = ggml_flash_attn_ext_get_lse(KQV) ? (float *) ggml_flash_attn_ext_get_lse(KQV)->data : nullptr;
        bool qgf_done = false;
        if constexpr (DV == 256) {
            ggml_cuda_q4_qsa_gate_fuse_active qgf_info;
            if (!half128_parts && ggml_cuda_q4_qsa_gate_fuse_query_fa(KQV, Q, lse_ptr, qgf_info)) {
                ggml_cuda_pool_alloc<float> ref_fa(ctx.pool());
                if (ggml_cuda_q4_qsa_gate_fuse_mode() == 2) {
                    ref_fa.alloc((size_t) ggml_nelements(KQV));
                    if (ggml_cuda_fattn_sj_kvarn_rot(KQV)) {
                        auto combine_ref = bmerge ? flash_attn_combine_results<DV, true, true> : flash_attn_combine_results<DV, true>;
                        combine_ref
                            <<<blocks_num_combine, block_dim_combine, nbytes_shared_combine, main_stream>>>
                            (dst_tmp.ptr, dst_tmp_meta.ptr, ref_fa.ptr, parallel_blocks, nullptr, /*l2_discard=*/false);
                    } else {
                        auto combine_ref = bmerge ? flash_attn_combine_results<DV, false, true> : flash_attn_combine_results<DV>;
                        combine_ref
                            <<<blocks_num_combine, block_dim_combine, nbytes_shared_combine, main_stream>>>
                            (dst_tmp.ptr, dst_tmp_meta.ptr, ref_fa.ptr, parallel_blocks, nullptr, /*l2_discard=*/false);
                    }
                    CUDA_CHECK(cudaGetLastError());
                }
                qgf_done = ggml_cuda_q4_qsa_gate_fuse_combine_256_try(
                    ctx, KQV, Q, dst_tmp.ptr, dst_tmp_meta.ptr,
                    (int) Q->ne[1], (int) Q->ne[2], (int) Q->ne[3],
                    parallel_blocks, bmerge, lse_ptr, ggml_cuda_l2_discard_on(), ref_fa.ptr);
            }
        }
        if (!qgf_done) {
            if (half128_parts) {
                const dim3 block_dim_h128(128, 1, 1);
                auto combine_h128 = bmerge ? flash_attn_combine_results_half128<true> : flash_attn_combine_results_half128<false>;
                combine_h128
                    <<<blocks_num_combine, block_dim_h128, nbytes_shared_combine, main_stream>>>
                    (dst_tmp.ptr, dst_tmp_meta.ptr, (float *) KQV->data, parallel_blocks,
                     lse_ptr, ggml_cuda_l2_discard_on());
            } else if (ggml_cuda_fattn_sj_kvarn_rot(KQV)) { // [#139] the SJ-KVaRN stream kernel rotated Q; the combine rotates the output
                if constexpr (DV == 256) {
                    auto combine = bmerge ? flash_attn_combine_results<DV, true, true> : flash_attn_combine_results<DV, true>;
                    combine
                        <<<blocks_num_combine, block_dim_combine, nbytes_shared_combine, main_stream>>>
                        (dst_tmp.ptr, dst_tmp_meta.ptr, (float *) KQV->data, parallel_blocks,
                         lse_ptr, ggml_cuda_l2_discard_on());
                } else {
                    GGML_ABORT("SJ-KVaRN fused rotation needs DV == 256");
                }
            } else {
                auto combine = bmerge ? flash_attn_combine_results<DV, false, true> : flash_attn_combine_results<DV>;
                combine
                    <<<blocks_num_combine, block_dim_combine, nbytes_shared_combine, main_stream>>>
                    (dst_tmp.ptr, dst_tmp_meta.ptr, (float *) KQV->data, parallel_blocks,
                     lse_ptr, ggml_cuda_l2_discard_on());
            }
        }
    }
    CUDA_CHECK(cudaGetLastError());
}
