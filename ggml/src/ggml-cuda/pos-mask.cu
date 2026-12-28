#include "pos-mask.cuh"
#include "common.cuh"
#include "ctx-release.cuh"
#include "ggml-backend-impl.h"

#include <map>
#include <mutex>

template <typename T>
static __global__ void k_pos_mask_fill(T * __restrict__ dst, const int32_t * __restrict__ desc, const ggml_pos_mask_params p,
        const T keep, const T drop) {
    const int64_t row = blockIdx.y;
    const ggml_pos_mask_qrow q = ((const ggml_pos_mask_qrow *) (desc + (int64_t) p.n_groups*p.n_kv))[row];
    const int32_t * kp = desc + (int64_t) q.group*p.n_kv;
    T * r = dst + row*p.n_kv;
    for (int64_t j = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; j < p.n_kv; j += (int64_t) gridDim.x*blockDim.x) {
        r[j] = ggml_pos_mask_visible(p, __ldg(kp + j), q, j) ? keep : drop;
    }
}

// one warp per 64 cells: each lane tests two cells and two ballots give the two words
static __global__ void k_pos_mask_fill_packed(uint32_t * __restrict__ dst, const int32_t * __restrict__ desc,
        const ggml_pos_mask_params p, const int64_t n_w) {
    const int64_t row  = blockIdx.y;
    const int     lane = threadIdx.x % WARP_SIZE;
    const ggml_pos_mask_qrow q = ((const ggml_pos_mask_qrow *) (desc + (int64_t) p.n_groups*p.n_kv))[row];
    const int32_t * kp = desc + (int64_t) q.group*p.n_kv;
    uint32_t * r = dst + row*n_w;
    const int64_t n_chunks = (p.n_kv + 63)/64;
    const int64_t warps    = (int64_t) gridDim.x*(blockDim.x/WARP_SIZE);
    for (int64_t c = (int64_t) blockIdx.x*(blockDim.x/WARP_SIZE) + threadIdx.x/WARP_SIZE; c < n_chunks; c += warps) {
        const int64_t j0 = 64*c + lane;
        const int64_t j1 = j0 + 32;
        const bool v0 = j0 < p.n_kv && ggml_pos_mask_visible(p, __ldg(kp + j0), q, j0);
        const bool v1 = j1 < p.n_kv && ggml_pos_mask_visible(p, __ldg(kp + j1), q, j1);
        const uint32_t w0 = __ballot_sync(0xFFFFFFFF, v0);
        const uint32_t w1 = __ballot_sync(0xFFFFFFFF, v1);
        if (lane < 2 && 2*c + lane < n_w) {
            r[2*c + lane] = lane == 0 ? w0 : w1;
        }
    }
}

namespace {
// per stream: a pinned staging ring and one device copy of the descriptor. Fills on one stream are ordered, so the
// device copy is reused by the next fill; a staging slot is reused once the copy that read it has finished.
struct pos_mask_stage {
    static constexpr int N_SLOTS = 4;
    int32_t *   host[N_SLOTS] = {};
    size_t      host_cap[N_SLOTS] = {};
    cudaEvent_t ev[N_SLOTS] = {};
    int         next = 0;
    int32_t *   dev = nullptr;
    size_t      dev_cap = 0;
    bool        failed = false;
};

std::mutex                             g_pos_mask_mu;
std::map<cudaStream_t, pos_mask_stage> & g_pos_mask_stages = *new std::map<cudaStream_t, pos_mask_stage>; // never destroyed, see ctx-release.cuh

void pos_mask_stream_free(const void * stream) {
    std::lock_guard<std::mutex> lock(g_pos_mask_mu);
    for (auto it = g_pos_mask_stages.begin(); it != g_pos_mask_stages.end(); ++it) {
        if (it->first != stream) {
            continue;
        }
        for (int i = 0; i < pos_mask_stage::N_SLOTS; ++i) {
            if (it->second.ev[i]) {
                cudaEventDestroy(it->second.ev[i]);
            }
            if (it->second.host[i]) {
                cudaFreeHost(it->second.host[i]);
            }
        }
        cudaFree(it->second.dev);
        g_pos_mask_stages.erase(it);
        return;
    }
}
const ggml_cuda_ctx_release g_pos_mask_release(pos_mask_stream_free);
}

bool ggml_backend_cuda_pos_mask_fill(ggml_backend_t backend, ggml_tensor * dst, const ggml_pos_mask_params * p, const int32_t * desc) {
    if (!backend || !ggml_backend_is_cuda(backend) || !dst || !dst->data || !p || !desc || !ggml_is_contiguous(dst) ||
            p->n_kv <= 0 || p->n_rows <= 0 || p->n_rows > GGML_POS_MASK_MAX_ROWS ||
            p->n_groups <= 0 || p->n_groups > GGML_POS_MASK_MAX_GROUPS || p->n_rows != ggml_nrows(dst)) {
        return false;
    }
    const bool packed = dst->type == GGML_TYPE_I32;
    if (packed ? dst->ne[0] != (p->n_kv + 31)/32 : (dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_F32) || dst->ne[0] != p->n_kv) {
        return false;
    }
    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    if (ctx->scratch_borrowed) {
        return false;
    }
    ggml_cuda_set_device(ctx->device);
    cudaStream_t stream = ctx->stream();
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return false; // the staging below allocates and waits on events
    }

    std::lock_guard<std::mutex> lock(g_pos_mask_mu);
    pos_mask_stage & st = g_pos_mask_stages[stream];
    if (st.failed) {
        return false;
    }
    const size_t nbytes = (size_t) ggml_pos_mask_desc_ints(*p)*sizeof(int32_t);
    const int slot = st.next;
    if (!st.ev[slot]) {
        CUDA_CHECK(cudaEventCreateWithFlags(&st.ev[slot], cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventSynchronize(st.ev[slot]));
    if (st.host_cap[slot] < nbytes) {
        if (st.host[slot]) {
            CUDA_CHECK(cudaFreeHost(st.host[slot]));
            st.host[slot] = nullptr;
            st.host_cap[slot] = 0;
        }
        const size_t cap_bytes = std::max<size_t>(nbytes + nbytes/4, 64u << 10);
        if (cudaMallocHost((void **) &st.host[slot], cap_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            st.host[slot] = nullptr;
            st.failed = true;
            GGML_LOG_WARN("%s: no pinned staging buffer; the mask is filled on the host\n", __func__);
            return false;
        }
        st.host_cap[slot] = cap_bytes;
    }
    if (st.dev_cap < nbytes) {
        if (st.dev) {
            CUDA_CHECK(cudaStreamSynchronize(stream)); // earlier fills may still read it
            CUDA_CHECK(cudaFree(st.dev));
            st.dev = nullptr;
            st.dev_cap = 0;
        }
        const size_t cap_bytes = std::max<size_t>(nbytes + nbytes/4, 64u << 10);
        if (cudaMalloc((void **) &st.dev, cap_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            st.dev = nullptr;
            st.failed = true;
            GGML_LOG_WARN("%s: no device descriptor buffer; the mask is filled on the host\n", __func__);
            return false;
        }
        st.dev_cap = cap_bytes;
    }
    st.next = (slot + 1) % pos_mask_stage::N_SLOTS;

    memcpy(st.host[slot], desc, nbytes);
    CUDA_CHECK(cudaMemcpyAsync(st.dev, st.host[slot], nbytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaEventRecord(st.ev[slot], stream));

    constexpr int threads = 256;
    if (packed) {
        const int64_t n_w      = dst->ne[0];
        const int64_t n_chunks = (p->n_kv + 63)/64;
        const int64_t per_blk  = threads/WARP_SIZE;
        const unsigned bx = (unsigned) std::min<int64_t>(64, (n_chunks + per_blk - 1)/per_blk);
        k_pos_mask_fill_packed<<<dim3(bx, (unsigned) p->n_rows), threads, 0, stream>>>((uint32_t *) dst->data, st.dev, *p, n_w);
    } else if (dst->type == GGML_TYPE_F16) {
        const unsigned bx = (unsigned) std::min<int64_t>(64, (p->n_kv + threads - 1)/threads);
        const __half_raw keep = { 0x0000 }, drop = { 0xFC00 };
        k_pos_mask_fill<half><<<dim3(bx, (unsigned) p->n_rows), threads, 0, stream>>>((half *) dst->data, st.dev, *p, half(keep), half(drop));
    } else {
        const unsigned bx = (unsigned) std::min<int64_t>(64, (p->n_kv + threads - 1)/threads);
        k_pos_mask_fill<uint32_t><<<dim3(bx, (unsigned) p->n_rows), threads, 0, stream>>>((uint32_t *) dst->data, st.dev, *p,
                0x00000000u, 0xFF800000u);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
