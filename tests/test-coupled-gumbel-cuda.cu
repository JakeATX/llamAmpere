// Keyed Gumbel-max kernels (coupled-gumbel.cu) against the host rule of common/sampling-hash.h: same token on every row.
// Exact ties, non-finite logits, empty rows and a mix of temperatures are included. Exits 77 without a device.

#include "../common/sampling-hash.h"
#include "../ggml/src/ggml-cuda/coupled-gumbel.cuh"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); exit(1); } } while (0)

template <typename T>
static T * to_dev(const std::vector<T> & v) {
    T * p = nullptr;
    CHECK(cudaMalloc((void **) &p, v.size() * sizeof(T)) == cudaSuccess);
    CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess);
    return p;
}

// ids == nullptr: the id is the index
static int32_t host_pick(const int32_t * ids, const float * logits, int n, const ggml_cuda_coupled_gumbel_key & k) {
    double  best = 0.0;
    int32_t id   = -1;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(logits[i])) {
            continue;
        }
        const int32_t t = ids ? ids[i] : i;
        const float   l = logits[i] / k.temp;
        const double  v = (double) l + rtb::hash_gumbel(k.seed, k.pos, t);
        if (id < 0 || v > best || (v == best && t < id)) {
            best = v;
            id   = t;
        }
    }
    return id;
}

static void run(bool compact, int n, int rows, std::mt19937_64 & rng) {
    std::vector<ggml_cuda_coupled_gumbel_key> keys(rows);
    std::vector<int32_t> ids((size_t) rows * n), count(rows, n), out(rows, -2);
    std::vector<float>   logits((size_t) rows * n);
    std::normal_distribution<float> nd(0.0f, 4.0f);
    const float temps[] = { 0.3f, 0.7f, 1.0f, 1.5f, 2.0f };
    for (int r = 0; r < rows; ++r) {
        keys[r] = { rng(), rng() % 200000, temps[r % 5], 0 };
        for (int i = 0; i < n; ++i) {
            ids[(size_t) r * n + i]    = (int32_t) ((i * 7919LL + r) % 262144);
            logits[(size_t) r * n + i] = r % 7 == 6 ? 1e18f : i % 11 == 10 ? (i % 2 ? -INFINITY : NAN) : nd(rng);
        }
        if (compact) {
            count[r] = r % 9 == 8 ? 0 : 1 + (int) (rng() % n);
        }
    }
    auto * d_keys = to_dev(keys);
    auto * d_ids  = to_dev(ids);
    auto * d_cnt  = to_dev(count);
    auto * d_log  = to_dev(logits);
    auto * d_out  = to_dev(out);
    void * work   = nullptr;
    if (compact) {
        CHECK(ggml_cuda_coupled_gumbel_pick_compact(d_ids, d_log, d_cnt, n, d_keys, d_out, rows, nullptr) == cudaSuccess);
    } else {
        const size_t size = ggml_cuda_coupled_gumbel_vocab_work_size(n, rows);
        CHECK(cudaMalloc(&work, size) == cudaSuccess);
        CHECK(ggml_cuda_coupled_gumbel_pick_vocab(d_log, n, d_keys, work, size, d_out, rows, nullptr) == cudaSuccess);
    }
    CHECK(cudaMemcpy(out.data(), d_out, rows * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int r = 0; r < rows; ++r) {
        CHECK(out[r] == host_pick(compact ? &ids[(size_t) r * n] : nullptr, &logits[(size_t) r * n], count[r], keys[r]));
    }
    for (void * p : { (void *) d_keys, (void *) d_ids, (void *) d_cnt, (void *) d_log, (void *) d_out, work }) {
        cudaFree(p);
    }
    printf("%s n %d rows %d: OK\n", compact ? "compact" : "vocab", n, rows);
}

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        printf("no CUDA device, skipped\n");
        return 77;
    }
    std::mt19937_64 rng(11);
    for (const int rows : { 1, 8, 32, 100 }) {
        for (const int n : { 1, 20, 64, 256 }) {
            run(true, n, rows, rng);
        }
        for (const int n : { 31, 4097, 152064, 262144 }) {
            run(false, n, rows, rng);
        }
    }
    printf("test-coupled-gumbel-cuda: all OK\n");
    return 0;
}
