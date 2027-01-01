#include "fitq.h"
#include "ggml-fitq.h"

#include <string.h>

// one thread's scratch for an (M = 1 or ne1) product; the same bound for every record of the tensor
static size_t per_thread(const struct ggml_tensor * node, int64_t M) {
    const struct ggml_fitq_hdr * h = ggml_fitq_record(node->src[0]->data, 0);
    struct ggml_fitq_hdr worst = *h;
    worst.rot_in   = 2;    // quantized activations
    worst.a8_block = 16;
    worst.rot_out  = 128;
    const uint32_t n = ggml_fitq_n_records(node->src[0]->data);
    for (uint32_t i = 0; i < n; i++) {
        const uint16_t r = ggml_fitq_record(node->src[0]->data, i)->rot_out;
        worst.rot_out = r > worst.rot_out ? r : worst.rot_out;
    }
    return GGML_PAD(ggml_fitq_mul_work_size(&worst, M), 64);
}

size_t ggml_cpu_fitq_work_size(const struct ggml_tensor * node, int n_tasks) {
    const int64_t M = node->op == GGML_OP_MUL_MAT_ID ? 1 : node->src[1]->ne[1];
    return per_thread(node, M)*(size_t) n_tasks;
}

void ggml_cpu_fitq_mul_mat(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));
    GGML_ASSERT(src0->ne[2] == 1);

    const struct ggml_fitq_hdr * h = ggml_fitq_record(src0->data, 0);
    GGML_ASSERT((int64_t) h->K == src0->ne[0] && (int64_t) h->N == src0->ne[1]);

    const uint32_t nb = ggml_fitq_mul_blocks(h);
    const uint32_t b0 = (uint32_t) ((uint64_t) nb*params->ith/params->nth);
    const uint32_t b1 = (uint32_t) ((uint64_t) nb*(params->ith + 1)/params->nth);
    if (b0 == b1) {
        return;
    }
    const int64_t M = src1->ne[1];
    void * work = (char *) params->wdata + per_thread(dst, M)*(size_t) params->ith;

    for (int64_t i3 = 0; i3 < src1->ne[3]; i3++) {
        for (int64_t i2 = 0; i2 < src1->ne[2]; i2++) {
            const float * x = (const float *) ((const char *) src1->data + i2*src1->nb[2] + i3*src1->nb[3]);
            float * y = (float *) ((char *) dst->data + i2*dst->nb[2] + i3*dst->nb[3]);
            ggml_fitq_record_mul(h, x, M, src1->nb[1]/sizeof(float), y, dst->nb[1]/sizeof(float), b0, b1, work);
        }
    }
}

void ggml_cpu_fitq_mul_mat_id(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const struct ggml_tensor * ids  = dst->src[2];
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));

    const uint32_t n_expert = ggml_fitq_n_records(src0->data);
    GGML_ASSERT((int64_t) n_expert == src0->ne[2]);

    const int64_t n_ids  = ids->ne[0];
    const int64_t n_rows = ids->ne[1];
    void * work = (char *) params->wdata + per_thread(dst, 1)*(size_t) params->ith;

    for (int64_t j = params->ith; j < n_ids*n_rows; j += params->nth) {
        const int64_t iid = j % n_ids;
        const int64_t row = j / n_ids;
        const int32_t e = *(const int32_t *) ((const char *) ids->data + row*ids->nb[1] + iid*ids->nb[0]);
        float * y = (float *) ((char *) dst->data + iid*dst->nb[1] + row*dst->nb[2]);
        GGML_ASSERT(e >= 0 && (uint32_t) e < n_expert);
        const struct ggml_fitq_hdr * h = ggml_fitq_record(src0->data, (uint32_t) e);
        const float * x = (const float *) ((const char *) src1->data + (iid % src1->ne[1])*src1->nb[1] + row*src1->nb[2]);
        ggml_fitq_record_mul(h, x, 1, (size_t) src1->ne[0], y, (size_t) dst->ne[0], 0, ggml_fitq_mul_blocks(h), work);
    }
}

void ggml_cpu_fitq_get_rows(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    GGML_ASSERT(src0->type == GGML_TYPE_FITQ_ROWS && dst->type == GGML_TYPE_F32 && dst->nb[0] == sizeof(float));

    const struct ggml_fitq_hdr * h = ggml_fitq_record(src0->data, 0);
    const int64_t n_ids = src1->ne[0];
    const int64_t n     = ggml_nelements(src1);

    for (int64_t j = params->ith; j < n; j += params->nth) {
        const int64_t i0 = j % n_ids, i1 = (j / n_ids) % src1->ne[1], i2 = j / (n_ids*src1->ne[1]);
        const int32_t r = *(const int32_t *) ((const char *) src1->data + i2*src1->nb[2] + i1*src1->nb[1] + i0*src1->nb[0]);
        GGML_ASSERT(r >= 0 && (uint32_t) r < h->N);
        ggml_fitq_record_row(h, r, (float *) ((char *) dst->data + i2*dst->nb[3] + i1*dst->nb[2] + i0*dst->nb[1]));
    }
}
