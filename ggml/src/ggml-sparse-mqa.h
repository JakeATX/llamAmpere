#pragma once

// GGML_OP_SPARSE_MQA: the one validity check of a node (shapes, types, strides, view offsets, real tensor spans, body storage),
// shared by ggml.c (exported as ggml_sparse_mqa_valid), the CPU and CUDA supports_op, the kernels and tests/sparse-mqa-host-emu.cpp.
// Header only, plain C, using only ggml_type_size / ggml_row_size / ggml_nbytes / ggml_is_contiguous / ggml_sj_kvarn_rec_bytes.
// vec = false: what the CPU reference needs (scalar loads, element alignment). vec = true: what the CUDA vector loads need
// (16-byte q, k, v rows and strides).

#include "ggml.h"

#include <stdbool.h>
#include <stdint.h>

static inline bool ggml_smqa_view_ok(const struct ggml_tensor * t, size_t align) {
    if (t == NULL || t->view_offs % align != 0) {
        return false;
    }
    if (t->data != NULL && ((uintptr_t) t->data) % align != 0) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (t->nb[i] % align != 0) {
            return false;
        }
    }
    return true;
}

// a K or V cache: rows of 256 at nb[1] >= the row size, one head, streams not overlapping; the span is the bytes of one
// stream that really belong to the tensor ((rows - 1)*nb[1] + one row: no trailing stride padding is assumed)
static inline bool ggml_smqa_rows_ok(const struct ggml_tensor * t, int64_t ns) {
    const int64_t rows = t->ne[1];
    const size_t  row  = ggml_row_size(t->type, 256);
    if (rows < 1 || t->nb[1] < row) {
        return false;
    }
    const size_t span = (size_t) (rows - 1)*t->nb[1] + row;
    return ns == 1 || t->nb[3] >= span;
}

// the size limits of the op, shared with the graph builder so it can fall back before it makes an invalid node:
// T and ns <= 65535, topk in [1, 4096], ns*T*P <= 2^28 (P = next power of two >= topk, at least 2)
static inline bool ggml_smqa_dims_ok_impl(int64_t topk, int64_t T, int64_t ns) {
    if (T < 1 || ns < 1 || T > 65535 || ns > 65535 || topk < 1 || topk > 4096) {
        return false;
    }
    int64_t P = 2;
    while (P < topk) {
        P <<= 1;
    }
    return ns*T <= (((int64_t) 1) << 28)/P;
}

static inline bool ggml_smqa_valid_impl(const struct ggml_tensor * op, bool vec) {
    if (op == NULL || op->op != GGML_OP_SPARSE_MQA) {
        return false;
    }
    const struct ggml_tensor * q    = op->src[0];
    const struct ggml_tensor * k    = op->src[1];
    const struct ggml_tensor * v    = op->src[2];
    const struct ggml_tensor * idx  = op->src[3];
    const struct ggml_tensor * desc = op->src[4];
    const struct ggml_tensor * body = op->src[5];
    if (q == NULL || k == NULL || v == NULL || idx == NULL || desc == NULL) {
        return false;
    }
    if (op->type != GGML_TYPE_F32 || q->type != GGML_TYPE_F32 || idx->type != GGML_TYPE_I32 || desc->type != GGML_TYPE_I32) {
        return false;
    }
    if (k->type != v->type || (k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_Q8_0 && k->type != GGML_TYPE_TQ6_0)) {
        return false;
    }
    // Nano: 16 heads of 256 over one K/V head
    if (q->ne[0] != 256 || q->ne[1] != 16 || k->ne[0] != 256 || v->ne[0] != 256 || k->ne[2] != 1 || v->ne[2] != 1) {
        return false;
    }
    const int64_t T = q->ne[2], ns = q->ne[3], topk = idx->ne[0];
    if (T < 1 || ns < 1 || T > 65535 || ns > 65535 || topk < 1 || topk > 4096) {
        return false;
    }
    if (k->ne[1] != v->ne[1] || k->ne[3] != ns || v->ne[3] != ns) {
        return false;
    }
    if (!ggml_smqa_rows_ok(k, ns) || !ggml_smqa_rows_ok(v, ns)) {
        return false;
    }
    if (idx->ne[1] != T || idx->ne[2] != 1 || idx->ne[3] != ns || desc->ne[1] != ns || desc->ne[0] < GGML_SJKVARN_DESC_N_ENTRIES) {
        return false;
    }
    if (op->ne[0] != 256 || op->ne[1] != 16 || op->ne[2] != T || op->ne[3] != ns || !ggml_is_contiguous(op)) {
        return false;
    }
    if (q->nb[0] != sizeof(float) || idx->nb[0] != sizeof(int32_t) || desc->nb[0] != sizeof(int32_t) ||
            k->nb[0] != ggml_type_size(k->type) || v->nb[0] != ggml_type_size(v->type)) {
        return false;
    }
    // alignment: scalar (CPU) or vector (CUDA) loads. TQ6_0 rows are 196 bytes: never 16-byte aligned, CPU only.
    const size_t a_q = vec ? 16 : 4, a_kv = vec ? 16 : 2;
    if (!ggml_smqa_view_ok(q, a_q) || !ggml_smqa_view_ok(k, a_kv) || !ggml_smqa_view_ok(v, a_kv) ||
            !ggml_smqa_view_ok(idx, 4) || !ggml_smqa_view_ok(desc, 4)) {
        return false;
    }
    // scratch: ns*T*P sorted picks (P = next power of two >= topk) in 64-bit
    int64_t P = 2;
    while (P < topk) {
        P <<= 1;
    }
    if (ns*T > (((int64_t) 1) << 28)/P) {
        return false;
    }
    if (body == NULL) {
        return op->op_params[1] == 0;
    }
    const int32_t bits = op->op_params[1];
    const int32_t fmt  = op->op_params[3];
    const int32_t G    = op->op_params[4];
    if (body->type != GGML_TYPE_I8 || !ggml_smqa_view_ok(body, 4) || (bits >> 8) < 2 || (bits >> 8) > 8 || (bits & 0xff) < 2 ||
            (bits & 0xff) > 8 || G <= 0 || G % 8 != 0) {
        return false;
    }
    if (fmt != 0 && fmt != GGML_TYPE_I16) { // scalar or trellis; Turbo bodies are not decoded
        return false;
    }
    // the pool is one contiguous run of whole records: a strided or padded body would put record r at the wrong byte
    const size_t rec = ggml_sj_kvarn_rec_bytes(256, G, bits >> 8, bits & 0xff);
    if (!ggml_is_contiguous(body) || rec == 0 || ggml_nbytes(body) == 0 || ggml_nbytes(body) % rec != 0) {
        return false;
    }
    return true;
}

// What the CUDA kernel takes on top: F16 / Q8_0 rows (not TQ6_0), vector alignment, scalar 4/4 bodies with G = 128.
static inline bool ggml_sparse_mqa_cuda_ok(const struct ggml_tensor * op) {
    if (!ggml_smqa_valid_impl(op, true)) {
        return false;
    }
    if (op->src[1]->type != GGML_TYPE_F16 && op->src[1]->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (op->src[5] != NULL) {
        if (op->op_params[3] != 0 || op->op_params[1] != ((4 << 8) | 4) || op->op_params[4] != 128) {
            return false;
        }
        if (((uintptr_t) op->src[5]->data) & 3) { // a tagged resident / strip map pointer is not a plain body
            return false;
        }
    }
    return true;
}
