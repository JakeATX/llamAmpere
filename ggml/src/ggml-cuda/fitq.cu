#include "fitq.cuh"

#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <vector>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "fitq-kern.cuh"

bool ggml_cuda_fitq_supported(const ggml_tensor * op, const int cc) {
    const ggml_tensor * a = op->src[0], * b = op->src[1];
    if (cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    if (op->op == GGML_OP_GET_ROWS) {
        return a->type == GGML_TYPE_FITQ_ROWS && a->ne[2] == 1 && b->type == GGML_TYPE_I32 && ggml_is_contiguous(b) &&
            op->type == GGML_TYPE_F32 && ggml_is_contiguous(op);
    }
    if (a->type != GGML_TYPE_FITQ || b->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || a->ne[0] % 16 || a->ne[1] % 16 ||
            b->nb[0] != sizeof(float) || b->nb[1] % sizeof(float) || b->nb[2] % sizeof(float) || b->nb[3] % sizeof(float) ||
            !ggml_is_contiguous(op)) {
        return false;
    }
    if (op->op == GGML_OP_MUL_MAT) {
        return a->ne[2] == 1;
    }
    if (op->op == GGML_OP_MUL_MAT_ID) {
        const ggml_tensor * ids = op->src[2];
        // src[3], src[4]: optional scale tables of other formats
        return ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t) && ids->nb[1] % sizeof(int32_t) == 0 &&
            (b->ne[1] == 1 || b->ne[1] == ids->ne[0]) && !op->src[3] && !op->src[4] && a->ne[2] <= FITQ_MAX_EXPERTS && ids->ne[0] <= FITQ_MAX_PAIRS;
    }
    return false;
}

namespace {
struct fitq_info {
    uint32_t codes;
    int kind, code, rot_in, rot_out, a8_block;
    bool a16;
};
std::mutex fitq_mutex;
std::map<const void *, fitq_info> fitq_infos; // by address of the blob on the card
}

void ggml_cuda_fitq_forget(const void * base, const size_t size) {
    std::lock_guard<std::mutex> lock(fitq_mutex);
    const auto first = fitq_infos.lower_bound(base);
    fitq_infos.erase(first, fitq_infos.lower_bound((const uint8_t *) base + size));
}

// The record headers, read back once. Not on the stream of the graph, which may be captured at this moment.
// A table in host memory is read in place. Of the others only weights keep their place: any other buffer is read again every
// time, after the work that may still write it.
static fitq_info fitq_get_info(const ggml_tensor * t, cudaStream_t graph) {
    const bool host = t->buffer && ggml_backend_buffer_is_host(t->buffer);
    const bool keep = !host && t->buffer && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    std::lock_guard<std::mutex> lock(fitq_mutex);
    if (keep) {
        const auto it = fitq_infos.find(t->data);
        if (it != fitq_infos.end()) {
            return it->second;
        }
    }
    cudaStream_t st = nullptr;
    if (!host) {
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(graph, &status));
        if (status == cudaStreamCaptureStatusNone) {
            CUDA_CHECK(cudaStreamSynchronize(graph)); // an asynchronous write of the blob may still be on its way
        } else if (!keep) {
            GGML_ABORT("%s: %s is not in a weight buffer, which a CUDA graph cannot use", __func__, t->name);
        }
        CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    }
    const auto read = [&](void * to, const uint8_t * from, const size_t size) {
        if (host) {
            memcpy(to, from, size);
        } else {
            CUDA_CHECK(cudaMemcpyAsync(to, from, size, cudaMemcpyDeviceToHost, st));
        }
    };
    const uint32_t n = uint32_t(t->ne[2]);
    const uint8_t * data = (const uint8_t *) t->data;
    std::vector<uint8_t> table(ggml_fitq_table_bytes(n));
    GGML_ASSERT(table.size() <= ggml_nbytes(t));
    read(table.data(), data, table.size());
    if (st) {
        CUDA_CHECK(cudaStreamSynchronize(st));
    }
    if (ggml_fitq_n_records(table.data()) != n) {
        GGML_ABORT("%s: %s is not a FITQ blob with %u records", __func__, t->name, n);
    }
    const uint64_t * off = (const uint64_t *) (table.data() + sizeof(ggml_fitq_table));
    std::vector<ggml_fitq_hdr> h(n);
    for (uint32_t i = 0; i < n; ++i) {
        GGML_ASSERT(off[i] % GGML_FITQ_ALIGN == 0 && off[i] + sizeof(ggml_fitq_hdr) <= ggml_nbytes(t));
        read(&h[i], data + off[i], sizeof(ggml_fitq_hdr));
    }
    if (st) {
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaStreamDestroy(st));
    }

    fitq_info r = {};
    r.kind = h[0].kind; r.code = h[0].code; r.rot_in = h[0].rot_in; r.rot_out = h[0].rot_out; r.a8_block = h[0].a8_block;
    for (const ggml_fitq_hdr & e : h) {
        if (e.magic != GGML_FITQ_MAGIC || e.K != t->ne[0] || e.N != t->ne[1] || off[&e - h.data()] + e.bytes > ggml_nbytes(t)) {
            GGML_ABORT("%s: damaged FITQ record in %s", __func__, t->name);
        }
        const bool bytes = e.kind == GGML_FITQ_PLAIN8 || e.kind == GGML_FITQ_INT8ROW;
        if (!bytes && e.code >= FITQ_N_PACKED) {
            GGML_ABORT("%s: unknown FITQ code %d in %s", __func__, e.code, t->name);
        }
        if (e.rot_in != r.rot_in || e.rot_out != r.rot_out || e.a8_block != r.a8_block) {
            GGML_ABORT("%s: experts of %s have different rotations or activation blocks", __func__, t->name);
        }
        r.codes |= bytes ? FITQ_BIT_BYTES : 1u << e.code;
        r.a16   |= bytes || e.rot_in <= 1;
    }
    if (keep) {
        fitq_infos[t->data] = r;
    }
    return r;
}

// Neither changes a value. Unset: each is used where it was measured to pay (fitq_use_ring, fitq_use_many). GGML_CUDA_FITQ_RING=0 / 1:
// never / always several tiles in flight per warp in the product. GGML_CUDA_FITQ_MANY=0 / 1: never / always 16 partial sums of the
// splits read at a time.
static const fitq_tune & fitq_env_tune() {
    static const fitq_tune tune = [] {
        const auto flag = [](const char * name) { const char * v = getenv(name); return v && *v ? atoi(v) : -1; };
        fitq_tune t;
        t.ring = flag("GGML_CUDA_FITQ_RING");
        t.many = flag("GGML_CUDA_FITQ_MANY");
        return t;
    }();
    return tune;
}

void ggml_cuda_fitq_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * a = dst->src[0], * b = dst->src[1], * ids = dst->op == GGML_OP_MUL_MAT_ID ? dst->src[2] : nullptr;
    GGML_ASSERT(ggml_cuda_fitq_supported(dst, ggml_cuda_info().devices[ctx.device].cc));
    const fitq_info i = fitq_get_info(a, ctx.stream());
    if (i.kind != GGML_FITQ_PACKED && i.kind != GGML_FITQ_PLAIN8) {
        GGML_ABORT("%s: %s is a row table, not a matrix", __func__, a->name);
    }
    fitq_op o = {};
    o.data     = (const uint8_t *) a->data;
    o.N        = int(a->ne[1]);
    o.K        = int(a->ne[0]);
    o.n_exp    = int(a->ne[2]);
    o.rot_in   = i.rot_in;
    o.rot_out  = i.rot_out;
    o.a8_block = i.a8_block;
    o.a16      = i.a16;
    o.codes    = i.codes;
    o.n_used   = 1;
    if (const char * why = fitq_op_check(o)) {
        GGML_ABORT("%s: %s: %s", __func__, a->name, why);
    }
    int64_t n2 = b->ne[2], n3 = b->ne[3];
    o.n_tok = int(b->ne[1]);
    o.x_tok = b->nb[1]/sizeof(float);
    if (ids) { // b [K, n_used or 1, tokens], result [N, n_used, tokens]
        o.ids     = (const int32_t *) ids->data;
        o.ids_tok = ids->nb[1]/sizeof(int32_t);
        o.n_used  = int(ids->ne[0]);
        o.n_tok   = int(ids->ne[1]);
        o.x_tok   = b->nb[2]/sizeof(float);
        o.x_used  = b->ne[1] == 1 ? 0 : b->nb[1]/sizeof(float);
        n2 = n3 = 1;
    } else if (ggml_is_contiguous(b)) {
        o.n_tok = int(b->ne[1]*n2*n3);
        o.x_tok = o.K; // nb[1] says nothing if ne[1] is 1, as in a permuted tensor
        n2 = n3 = 1;
    }
    if (o.n_tok == 0) {
        return;
    }
    const int n_sm = ggml_cuda_info().devices[ctx.device].nsm;
    ggml_cuda_pool_alloc<uint8_t> buf(ctx.pool(), fitq_scratch(o, n_sm, fitq_env_tune()) + 256);
    uint8_t * scratch = (uint8_t *) ((uintptr_t(buf.get()) + 255) & ~uintptr_t(255));
    for (int64_t i3 = 0; i3 < n3; ++i3) {
        for (int64_t i2 = 0; i2 < n2; ++i2) {
            o.x = (const float *) ((const char *) b->data + i2*b->nb[2] + i3*b->nb[3]);
            o.y = (float *) ((char *) dst->data + i2*dst->nb[2] + i3*dst->nb[3]);
            fitq_mul(o, scratch, n_sm, ctx.stream(), fitq_env_tune());
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_fitq_get_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * a = dst->src[0], * b = dst->src[1];
    GGML_ASSERT(ggml_cuda_fitq_supported(dst, ggml_cuda_info().devices[ctx.device].cc));
    const fitq_info i = fitq_get_info(a, ctx.stream());
    if (i.kind != GGML_FITQ_PACKEDROW && i.kind != GGML_FITQ_INT8ROW) {
        GGML_ABORT("%s: %s is a matrix, not a row table", __func__, a->name);
    }
    void * data = a->data;
    if (a->buffer && ggml_backend_buffer_is_host(a->buffer)) { // page-locked, see ggml_cuda_pinned_host_get_rows_ok
        CUDA_CHECK(cudaHostGetDevicePointer(&data, a->data, 0));
    }
    if (ggml_nelements(b) > 0) {
        GGML_ASSERT(fitq_get_rows((const uint8_t *) data, i.code, (const int32_t *) b->data, int(ggml_nelements(b)),
                    (float *) dst->data, ctx.stream()));
    }
    CUDA_CHECK(cudaGetLastError());
}

#else

bool ggml_cuda_fitq_supported(const ggml_tensor *, int) { return false; }
void ggml_cuda_fitq_forget(const void *, size_t) {}
void ggml_cuda_fitq_mul_mat(ggml_backend_cuda_context &, ggml_tensor *) { GGML_ABORT("FITQ needs an NVIDIA card"); }
void ggml_cuda_fitq_get_rows(ggml_backend_cuda_context &, ggml_tensor *) { GGML_ABORT("FITQ needs an NVIDIA card"); }

#endif
