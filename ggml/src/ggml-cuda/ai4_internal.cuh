#pragma once

// Internal declarations shared between ai4.cu, ai4_moe_mixed.cu, and ai4_aif25.cu.
// Private to ggml-cuda: helpers in ai4_detail use hidden visibility on ELF targets
// so they are never exported from libggml-cuda.so.

#include "ai4-kern.cuh"
#include "ai4.cuh"
#include "common.cuh"

#include <cstdint>

#if defined(__GNUC__) || defined(__clang__)
#define AI4_INTERNAL __attribute__((visibility("hidden")))
#else
#define AI4_INTERNAL
#endif

enum ai4_prep_variant { AI4_PREP_PLAIN = 0, AI4_PREP_SWAP8 = 1, AI4_PREP_XPERM = 2, AI4_PREP_LINEAR = 3, AI4_PREP_M30 = 5 };

namespace ai4_detail {

AI4_INTERNAL int  env_int(const char * name, int def);
AI4_INTERNAL bool aikern();
AI4_INTERNAL int  lay_of(ggml_type t);
AI4_INTERNAL int  mmvr_cfg();
AI4_INTERNAL bool mmvr_kt();
AI4_INTERNAL bool mmvr_on_id();
AI4_INTERNAL bool spw_enabled(int M, int K, const ai4k::idmap & idm, int max_tiles);
AI4_INTERNAL void quantize_x(const float * X, int64_t N, int K, int xsh, int8_t * q, float * s, cudaStream_t stream);
AI4_INTERNAL void prep(ggml_backend_cuda_context & ctx, const ggml_tensor * key, const float * X,
                       int64_t N, int K, int xsh, int variant,
                       ggml_cuda_pool_alloc<int8_t> & qa, ggml_cuda_pool_alloc<float> & sa,
                       int8_t * & q, float * & s);
AI4_INTERNAL bool mmvr_try_id_dispatch(int lay, int xsh, const uint8_t * W, const int8_t * q, const float * s,
                                       float * Y, int M, int N, int K, cudaStream_t stream,
                                       const ai4k::idmap & idm, int max_tiles);

} // namespace ai4_detail

// Inline device helper shared by ai4_table_grouped (ai4.cu) and moe_mixed_mmv (ai4_moe_mixed.cu).
static __device__ __forceinline__ void moe_mixed_group(const ai4k::idmap & idm, int h, ai4k::mmvr_group & group) {
    if (gridDim.z == 1) {
        // Decode top-k IDs are normally unique; duplicates remain independent, as before.
        if (threadIdx.x == 0) {
            group.n = 1;
            group.rows[0] = blockIdx.y % idm.direct_ne11;
            group.cols[0] = blockIdx.y;
        }
        __syncthreads();
        return;
    }
    if (threadIdx.x < 32) {
        const int lane = threadIdx.x;
        const int own = (int) blockIdx.z*idm.direct_n_used + blockIdx.y;
        const int routes = (int) gridDim.z*idm.direct_n_used;
        const unsigned lower_lanes = (1u << lane) - 1u;
        int before = 0, count = 0;
        for (int first = 0; first < routes; first += 32) {
            const int route = first + lane;
            int slot = -1;
            if (route < routes) {
                const int u = route % idm.direct_n_used, t = route / idm.direct_n_used;
                const int native = *(const int *) (idm.direct_ids + u*idm.direct_nb0 + t*idm.direct_nb1);
                slot = idm.direct_map ?
                        (native >= 0 && native < idm.direct_map_size ? (int) idm.direct_map[native] : -1) : native;
            }
            const unsigned matches = __ballot_sync(0xffffffffu, slot == h);
            const unsigned prior = __ballot_sync(0xffffffffu, slot == h && route < own);
            before += __popc(prior);
            if (first + 32 <= own) {
                continue;
            }
            if (before % ai4k::MMV_ID_BN != 0) {
                break;
            }
            const unsigned following = matches & ~prior;
            const int index = count + __popc(following & lower_lanes);
            if ((following & (1u << lane)) && index < ai4k::MMV_ID_BN) {
                const int u = route % idm.direct_n_used, t = route / idm.direct_n_used;
                group.rows[index] = t*idm.direct_ne11 + u % idm.direct_ne11;
                group.cols[index] = route;
            }
            count += __popc(following);
            if (count >= ai4k::MMV_ID_BN) {
                break;
            }
        }
        if (lane == 0) {
            group.n = min(count, ai4k::MMV_ID_BN);
        }
    }
    __syncthreads();
}
