#include "amp-fa8.cuh"
#include "amp-fa8-kernel.cuh"

using namespace amp_fa;

static size_t part(const size_t n) { return GGML_PAD(n, 128); }

size_t ggml_cuda_amp_fa8_rows::bytes(const int D, const int64_t n_kv, const int64_t n_q, const int hkv, const int gqa) {
    const size_t f = sizeof(float), nk = n_kv*hkv, nq = n_q*hkv*gqa;
    return part(nk*D) + part(nk*f) + part(nk*gqa*f) + part(nq*D) + part(nq*f) + part((size_t) hkv*(1 + gqa)*D*f);
}

ggml_cuda_amp_fa8_rows::ggml_cuda_amp_fa8_rows(char * p, const int D, const int64_t n_kv, const int64_t n_q, const int hkv, const int gqa) {
    const size_t f = sizeof(float), nk = n_kv*hkv, nq = n_q*hkv*gqa;
    k       = (int8_t *) p; p += part(nk*D);
    k_scale = (float  *) p; p += part(nk*f);
    k_bias  = (float  *) p; p += part(nk*gqa*f);
    q       = (int8_t *) p; p += part(nq*D);
    q_scale = (float  *) p; p += part(nq*f);
    mean    = (float  *) p;
}

template <int D>
static void prep(const amp_fa_args & a, const ggml_cuda_amp_fa8_rows & r, const int hkv, cudaStream_t stream) {
    const int     hq = hkv*a.gqa;
    const float   sc = a.scale*1.4426950408889634f; // log2(e)
    float * mk = r.mean, * mq = mk + (size_t) hkv*D;
    const dim3 t(32, 8, 1);
    amp_fa8_mean<D, half ><<<hkv, t, 8*D*sizeof(float), stream>>>(a.K, a.k_nb1, a.k_nb2, mk, a.n_kv);
    amp_fa8_mean<D, float><<<hq,  t, 8*D*sizeof(float), stream>>>(a.Q, a.q_nb1, a.q_nb2, mq, a.n_q);
    amp_fa8_rows<D, half ><<<(unsigned) (((int64_t) a.n_kv*hkv + 7)/8), t, 0, stream>>>(a.K, a.k_nb1, a.k_nb2, mk, 1.0f, r.k, r.k_scale, a.n_kv, hkv, mq, a.gqa, sc, r.k_bias);
    amp_fa8_rows<D, float><<<(unsigned) (((int64_t) a.n_q*hq + 7)/8),   t, 0, stream>>>(a.Q, a.q_nb1, a.q_nb2, mq, sc,   r.q, r.q_scale, a.n_q,  hq,  nullptr, 0, 0.0f, nullptr);
    CUDA_CHECK(cudaGetLastError());
}

amp_fa_args ggml_cuda_amp_fa8_prep(ggml_backend_cuda_context & ctx, const amp_fa_args & a, const ggml_cuda_amp_fa8_rows & r, const int D, const int hkv) {
    D == 64 ? prep<64>(a, r, hkv, ctx.stream()) : D == 128 ? prep<128>(a, r, hkv, ctx.stream()) : prep<256>(a, r, hkv, ctx.stream());
    amp_fa_args b = a;
    b.K       = (const char *) r.k;
    b.k_nb1   = D;
    b.k_nb2   = (int64_t) a.n_kv*D;
    b.Q       = (const char *) r.q;
    b.q_scale = r.q_scale;
    b.k_scale = r.k_scale;
    b.k_bias  = r.k_bias;
    return b;
}

template <int D, int SUMS>
static void launch(ggml_backend_cuda_context & ctx, const amp_fa_args & a, const dim3 grid) {
    static bool raised[GGML_CUDA_MAX_DEVICES] = {};
    if (!raised[ctx.device]) {
        CUDA_CHECK(cudaFuncSetAttribute(amp_fa8_prompt<D, SUMS>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem8<D>::bytes));
        raised[ctx.device] = true;
    }
    amp_fa8_prompt<D, SUMS><<<grid, NT, smem8<D>::bytes, ctx.stream()>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_amp_fa8_launch(ggml_backend_cuda_context & ctx, const amp_fa_args & a, const int D, const int sums, const dim3 grid) {
    switch (D + (sums != 0)) {
        case 64:  launch<64,  0>(ctx, a, grid); break;
        case 65:  launch<64,  1>(ctx, a, grid); break;
        case 128: launch<128, 0>(ctx, a, grid); break;
        case 129: launch<128, 1>(ctx, a, grid); break;
        case 256: launch<256, 0>(ctx, a, grid); break;
        case 257: launch<256, 1>(ctx, a, grid); break;
        default:  GGML_ABORT("amp-fa8: head size %d", D);
    }
}
