// GGML_OP_SPARSE_MQA, CPU reference (lane M5-ATTN, Mistral 5 Nano sparse attention).
//
// H query heads share one K/V head of D channels. Each query token attends to the positions listed in its row of
// `indices` and to nothing else. The picks are visited in ascending position order, so the result does not depend on
// the order the top-k returned them (ties at the k-th score included). Rows come from an SJ-KVaRN cache: sink and ring
// rows exactly (k / v tensors), sealed groups from the record body, decoded with the shared scalar codec
// (ggml-sjkvarn.h), the same one the CPU flash attention uses.
//
// UNCOMPILED when committed (no builds allowed for this lane): compile and run test-backend-ops -o SPARSE_MQA first.

#include "ops.h"

#include "ggml-impl.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "../ggml-sjkvarn.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

extern "C" void ggml_compute_forward_sparse_mqa(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const ggml_tensor * q    = dst->src[0];
    const ggml_tensor * k    = dst->src[1];
    const ggml_tensor * v    = dst->src[2];
    const ggml_tensor * idx  = dst->src[3];
    const ggml_tensor * desc = dst->src[4];
    const ggml_tensor * body = dst->src[5];

    GGML_ASSERT(ggml_sparse_mqa_valid(dst)); // shapes, types, strides, alignment: checked once, here and in the CUDA matcher

    const int64_t D    = q->ne[0];
    const int64_t H    = q->ne[1];
    const int64_t T    = q->ne[2];
    const int64_t ns   = q->ne[3];
    const int64_t topk = idx->ne[0];

    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));
    const int32_t bits   = ggml_get_op_params_i32(dst, 1);
    const int     bits_k = bits >> 8, bits_v = bits & 0xff;
    const int32_t body_format = ggml_get_op_params_i32(dst, 3); // 0 scalar, GGML_TYPE_I16 trellis; Turbo is not decoded here
    const int32_t op_G        = ggml_get_op_params_i32(dst, 4);
    GGML_ASSERT(body == nullptr || (body_format == 0 || body_format == GGML_TYPE_I16));
    const bool trellis_body = body_format == GGML_TYPE_I16;
    ggml_sj_kvarn::layout lay{};
    if (body != nullptr) {
        lay = ggml_sj_kvarn::make_layout((int) D, op_G, bits_k, bits_v);
    }

    ggml_to_float_t const to_float = ggml_get_type_traits(k->type)->to_float;
    GGML_ASSERT(to_float != nullptr);

    std::vector<float>   krow(D), vrow(D), acc(H*D), M(H), Ssum(H);
    std::vector<int32_t> picks;
    picks.reserve(topk);

    const int64_t n_rows = T*ns;
    for (int64_t row = params->ith; row < n_rows; row += params->nth) {
        const int64_t s = row / T;
        const int64_t t = row % T;

        const int32_t * dd = (const int32_t *) ((const char *) desc->data + s*desc->nb[1]);
        const int32_t S = dd[GGML_SJKVARN_DESC_S], cap = dd[GGML_SJKVARN_DESC_CAP], B = dd[GGML_SJKVARN_DESC_B];
        const int32_t N = dd[GGML_SJKVARN_DESC_N], qpos0 = dd[GGML_SJKVARN_DESC_QPOS0];
        const int32_t G = dd[GGML_SJKVARN_DESC_G];
        const size_t  rec_bytes = (size_t) dd[GGML_SJKVARN_DESC_RECBYTES];
        const bool    paged = dd[GGML_SJKVARN_DESC_TABLE] != 0;

        // Descriptor sanity, once per stream. A descriptor that disagrees with the op's static parameters or with the
        // real sizes of k, v, body and desc gives zeros: no row outside those tensors is ever read.
        const int64_t k_rows = k->ne[1];
        // N > B + cap: positions B..N-1 would not fit the ring and the oldest would read what a newer one overwrote
        bool ok = S >= 0 && cap >= 0 && B >= S && N >= 0 && (int64_t) S + cap <= k_rows && (int64_t) N <= (int64_t) B + cap;
        if (ok && S > 0 && dd[GGML_SJKVARN_DESC_SINK_TYPE] == GGML_TYPE_F16) { // F16 sink block appended after the ring
            // against the real span of the tensor, not rows * stride: the last row has no trailing stride padding
            const int64_t k_span = (k->ne[1] - 1)*(int64_t) k->nb[1] + (int64_t) ggml_row_size(k->type, D);
            const int64_t v_span = (v->ne[1] - 1)*(int64_t) v->nb[1] + (int64_t) ggml_row_size(v->type, D);
            ok = ((int64_t) S + cap)*(int64_t) k->nb[1] + (int64_t) S*D*(int64_t) sizeof(ggml_fp16_t) <= k_span &&
                 ((int64_t) S + cap)*(int64_t) v->nb[1] + (int64_t) S*D*(int64_t) sizeof(ggml_fp16_t) <= v_span;
        }
        int64_t n_rec = 0;
        if (ok && B > S) {
            ok = body != nullptr && G == op_G && dd[GGML_SJKVARN_DESC_D] == (int32_t) D && (B - S) % G == 0 &&
                 dd[GGML_SJKVARN_DESC_BODY_TYPE] == body_format && rec_bytes == lay.bytes;
            if (ok) {
                n_rec = (int64_t) ggml_nbytes(body) / (int64_t) rec_bytes;
                const int64_t n_groups = (B - S)/G;
                ok = paged ? n_groups <= (int64_t) desc->ne[0] - GGML_SJKVARN_DESC_N_ENTRIES : n_groups <= n_rec;
            }
        }
        if (!ok) {
            for (int64_t h = 0; h < H; ++h) {
                memset((char *) dst->data + h*dst->nb[1] + t*dst->nb[2] + s*dst->nb[3], 0, D*sizeof(float));
            }
            continue;
        }

        // causal bound of this query: the key at position p is visible iff p < QPOS0 + t + 1 (and p < N)
        // 64-bit: QPOS0 + t + 1 can pass INT32_MAX; the result is <= N, so it narrows safely
        const int32_t limit = (int32_t) std::min<int64_t>(N, (int64_t) qpos0 + t + 1);
        const int32_t * pi = (const int32_t *) ((const char *) idx->data + t*idx->nb[1] + s*idx->nb[3]);
        picks.clear();
        for (int64_t i = 0; i < topk; ++i) {
            if (pi[i] >= 0 && pi[i] < limit) {
                picks.push_back(pi[i]);
            }
        }
        std::sort(picks.begin(), picks.end());
        picks.erase(std::unique(picks.begin(), picks.end()), picks.end());

        std::fill(acc.begin(), acc.end(), 0.0f);
        std::fill(M.begin(), M.end(), -INFINITY);
        std::fill(Ssum.begin(), Ssum.end(), 0.0f);

        for (const int32_t p : picks) {
            if (p >= S && p < B) {
                const int32_t g = (p - S) / G, tk = (p - S) % G;
                const int32_t gr = paged ? dd[GGML_SJKVARN_DESC_N_ENTRIES + g] : g;
                if (gr < 0 || gr >= n_rec) { // a page-table entry past the pool: skip the pick, read nothing
                    continue;
                }
                const uint8_t * rec = (const uint8_t *) body->data + (size_t) gr*rec_bytes;
                ggml_sj_kvarn::decode_k_row(rec, lay, tk, krow.data(), trellis_body);
                ggml_sj_kvarn::decode_v_row(rec, lay, tk, vrow.data(), trellis_body);
            } else {
                const int32_t r = p < S ? p : S + (p - S) % cap;
                const char * kr = (const char *) k->data + r*k->nb[1] + s*k->nb[3];
                const char * vr = (const char *) v->data + r*v->nb[1] + s*v->nb[3];
                const bool f16_sink = p < S && dd[GGML_SJKVARN_DESC_SINK_TYPE] == GGML_TYPE_F16;
                if (f16_sink) { // the sink kept as F16 rows appended after the ring (one KV head)
                    kr = (const char *) k->data + (size_t) (S + cap)*k->nb[1] + s*k->nb[3] + (size_t) p*D*sizeof(ggml_fp16_t);
                    vr = (const char *) v->data + (size_t) (S + cap)*v->nb[1] + s*v->nb[3] + (size_t) p*D*sizeof(ggml_fp16_t);
                }
                ggml_to_float_t const cvt = f16_sink ? ggml_get_type_traits(GGML_TYPE_F16)->to_float : to_float;
                cvt(kr, krow.data(), D);
                cvt(vr, vrow.data(), D);
            }

            for (int64_t h = 0; h < H; ++h) {
                const float * qh = (const float *) ((const char *) q->data + h*q->nb[1] + t*q->nb[2] + s*q->nb[3]);
                float * a = acc.data() + h*D;
                float sc = 0.0f;
                for (int64_t d = 0; d < D; ++d) {
                    sc += qh[d] * krow[d];
                }
                sc *= scale;
                const float Mold = M[h];
                float ms = 1.0f, vs = 1.0f;
                if (sc > M[h]) {
                    M[h] = sc;
                    ms = expf(Mold - sc);      // exp(-inf) = 0 on the first pick
                    for (int64_t d = 0; d < D; ++d) a[d] *= ms;
                } else {
                    vs = expf(sc - M[h]);
                }
                for (int64_t d = 0; d < D; ++d) a[d] += vrow[d]*vs;
                Ssum[h] = Ssum[h]*ms + vs;
            }
        }

        for (int64_t h = 0; h < H; ++h) {
            float * out = (float *) ((char *) dst->data + h*dst->nb[1] + t*dst->nb[2] + s*dst->nb[3]);
            const float inv = Ssum[h] == 0.0f ? 0.0f : 1.0f/Ssum[h]; // no valid pick: zeros
            for (int64_t d = 0; d < D; ++d) {
                out[d] = acc[h*D + d]*inv;
            }
        }
    }
}
