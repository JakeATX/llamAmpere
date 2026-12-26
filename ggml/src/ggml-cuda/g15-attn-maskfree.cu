// Mask-free attention (LLAMA_KQ_MASKFREE): see g15-attn-maskfree.cuh and ggml-fa-kqpos.h.
#include "g15-attn-maskfree.cuh"
#include "ggml-fa-kqpos.h"
#include "ggml-pos-mask.h"

#include <cstring>

void ggml_cuda_kqpos_table_node(const ggml_tensor * dst, bool packed, ggml_tensor & tab, ggml_tensor & node) {
    const ggml_tensor * desc = dst->src[3];
    const int64_t n_kv   = dst->src[1]->ne[1];
    const int64_t n_rows = dst->src[0]->ne[1];
    tab = *desc;
    tab.type  = packed ? GGML_TYPE_I32 : GGML_TYPE_F16;
    tab.ne[0] = packed ? (n_kv + 31)/32 : n_kv;
    tab.ne[1] = n_rows;
    tab.ne[2] = 1;
    tab.ne[3] = 1;
    tab.nb[0] = packed ? sizeof(uint32_t) : sizeof(half);
    tab.nb[1] = tab.nb[0]*tab.ne[0];
    tab.nb[2] = tab.nb[1]*tab.ne[1];
    tab.nb[3] = tab.nb[2];
    tab.op    = GGML_OP_NONE;
    tab.view_src  = nullptr;
    tab.view_offs = 0;
    tab.data      = nullptr;
    memset(tab.op_params, 0, sizeof(tab.op_params));
    tab.op_params[0] = (int32_t) n_kv; // the packed width (ggml_cuda_fattn_mask_packed_width)
    node = *dst;
    node.src[3] = &tab;
    ggml_flash_attn_ext_clear_kqpos(&node);
}

// one warp per 32-cell word: lane b tests cell 32*w + b, the ballot is the word
static __global__ void k_kqpos_to_bits(const int32_t * __restrict__ desc, uint32_t * __restrict__ out,
        const int n_kv, const int n_w) {
    const int row  = blockIdx.y;
    const int w    = blockIdx.x*(blockDim.x/WARP_SIZE) + threadIdx.x/WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    if (w >= n_w) {
        return;
    }
    const ggml_pos_mask_params p = *(const ggml_pos_mask_params *) desc;
    const int32_t * kv_pos = desc + GGML_KQPOS_HDR;
    const ggml_pos_mask_qrow q = ((const ggml_pos_mask_qrow *) (kv_pos + (int64_t) p.n_groups*n_kv))[row];
    const int cell = 32*w + lane;
    const bool vis = cell < n_kv && ggml_pos_mask_visible(p, kv_pos[(int64_t) q.group*n_kv + cell], q, cell);
    const uint32_t word = __ballot_sync(0xFFFFFFFF, vis);
    if (lane == 0) {
        out[(int64_t) row*n_w + w] = word;
    }
}

static __global__ void k_kqpos_to_f16(const int32_t * __restrict__ desc, half * __restrict__ out, const int n_kv) {
    const int row  = blockIdx.y;
    const int cell = blockIdx.x*blockDim.x + threadIdx.x;
    if (cell >= n_kv) {
        return;
    }
    const ggml_pos_mask_params p = *(const ggml_pos_mask_params *) desc;
    const int32_t * kv_pos = desc + GGML_KQPOS_HDR;
    const ggml_pos_mask_qrow q = ((const ggml_pos_mask_qrow *) (kv_pos + (int64_t) p.n_groups*n_kv))[row];
    const bool vis = ggml_pos_mask_visible(p, kv_pos[(int64_t) q.group*n_kv + cell], q, cell);
    out[(int64_t) row*n_kv + cell] = vis ? __float2half(0.0f) : __float2half(-INFINITY);
}

void ggml_cuda_kqpos_fill_table(cudaStream_t stream, const ggml_tensor * dst, const ggml_tensor & tab) {
    const int32_t * desc = (const int32_t *) dst->src[3]->data;
    const int n_kv   = (int) dst->src[1]->ne[1];
    const int n_rows = (int) tab.ne[1];
    GGML_ASSERT(n_rows <= 65535 && tab.data != nullptr);
    if (tab.type == GGML_TYPE_I32) {
        const int n_w = (int) tab.ne[0];
        const dim3 grid((n_w + 7)/8, n_rows, 1);
        k_kqpos_to_bits<<<grid, 8*WARP_SIZE, 0, stream>>>(desc, (uint32_t *) tab.data, n_kv, n_w);
    } else {
        const dim3 grid((n_kv + 255)/256, n_rows, 1);
        k_kqpos_to_f16<<<grid, 256, 0, stream>>>(desc, (half *) tab.data, n_kv);
    }
    CUDA_CHECK(cudaGetLastError());
}
