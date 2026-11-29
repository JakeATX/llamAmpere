// Opt-in (GGML_CUDA_NVFP4_PLANAR=1, default OFF) runtime planar 16B-aligned NVFP4 MoE decode.
// Device kernels live in nvfp4-planar-kern.cuh so ggml-cuda.cu only sees the slim host declarations.
#include "nvfp4-planar.cuh"
#include "ggml-impl.h"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "nvfp4-planar-kern.cuh"
#endif

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

bool ggml_cuda_nvfp4_planar_enabled() {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return false;
#else
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_NVFP4_PLANAR");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
#endif
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace {

struct nvfp4p_entry {
    void *                data;
    ggml_backend_buffer_t buffer;
    int                   device;
    int64_t               K;
    int64_t               R;
    int64_t               E;
};

std::mutex                                                      g_nvfp4p_mu;
std::unordered_map<const ggml_tensor *, nvfp4p_entry>           g_nvfp4p_planar;
std::unordered_map<const ggml_tensor *, ggml_backend_buffer_t>  g_nvfp4p_denied; // bases with live views
std::atomic<int64_t>                                            g_nvfp4p_active_count{0};
std::atomic<uint64_t>                                           g_nvfp4p_generation{0};
std::atomic<int64_t>                                            g_nvfp4p_launch_count{0};
std::atomic<int64_t>                                            g_nvfp4p_pack_count{0};
std::atomic<int64_t>                                            g_nvfp4p_unpack_count{0};

std::mutex                                                      g_nvfp4p_log_mu;
std::unordered_set<const ggml_backend_cuda_context *>           g_nvfp4p_logged_ctxs;

static const ggml_tensor * nvfp4p_root_base(const ggml_tensor * tensor) {
    const ggml_tensor * base = tensor;
    while (base != nullptr && base->view_src != nullptr) {
        base = base->view_src;
    }
    return base;
}

static void nvfp4p_unpack_cpu_fallback(const uint8_t * src, uint8_t * dst, const int64_t K, const int64_t R) {
    const int64_t nb_hb     = K / 32;
    const size_t  row_bytes = (size_t) (K / 64) * 36;
    for (int64_t r = 0; r < R; ++r) {
        const uint8_t * c_row = src + (size_t) r * (size_t) (K / 2);
        const uint8_t * s_row = src + (size_t) R * (size_t) (K / 2) + (size_t) r * (size_t) (K / 16);
        uint8_t * row_dst = dst + (size_t) r * row_bytes;
        for (int64_t hb = 0; hb < nb_hb; ++hb) {
            uint8_t * blk = row_dst + (size_t) (hb >> 1) * 36;
            const int hsel = (int) (hb & 1);
            uint4 v;
            std::memcpy(&v, c_row + (size_t) hb * 16, sizeof(v));
            nvfp4p_unpack_hb_bytes(v, blk + 4 + 16 * hsel);
            uint16_t sc16;
            std::memcpy(&sc16, s_row + (size_t) hb * 2, sizeof(sc16));
            blk[2 * hsel]     = (uint8_t) (sc16 & 0xFFu);
            blk[2 * hsel + 1] = (uint8_t) (sc16 >> 8);
        }
    }
}

// Caller holds g_nvfp4p_mu. Synchronizes device before mutating weight bytes in place.
static void nvfp4p_unpack_entry_locked(const nvfp4p_entry & ent, cudaStream_t stream) {
    const int prev_dev = ggml_cuda_get_device();
    if (prev_dev != ent.device) {
        ggml_cuda_set_device(ent.device);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    const size_t row_bytes = (size_t) (ent.K / 64) * 36;
    const size_t exp_bytes = (size_t) ent.R * row_bytes;

    void * tmp_exp = nullptr;
    if (cudaMalloc(&tmp_exp, exp_bytes) == cudaSuccess) {
        for (int64_t e = 0; e < ent.E; ++e) {
            char * exp_ptr = (char *) ent.data + (size_t) e * exp_bytes;
            ggml_cuda_nvfp4_unpack_planar(exp_ptr, tmp_exp, ent.K, ent.R, 1, stream);
            CUDA_CHECK(cudaMemcpyAsync(exp_ptr, tmp_exp, exp_bytes, cudaMemcpyDeviceToDevice, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFree(tmp_exp));
    } else {
        // OOM fallback: unpack one expert at a time via host staging (0 extra GPU VRAM).
        (void) cudaGetLastError();
        std::vector<uint8_t> h_src(exp_bytes);
        std::vector<uint8_t> h_dst(exp_bytes);
        for (int64_t e = 0; e < ent.E; ++e) {
            char * exp_ptr = (char *) ent.data + (size_t) e * exp_bytes;
            CUDA_CHECK(cudaMemcpyAsync(h_src.data(), exp_ptr, exp_bytes, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            nvfp4p_unpack_cpu_fallback(h_src.data(), h_dst.data(), ent.K, ent.R);
            CUDA_CHECK(cudaMemcpyAsync(exp_ptr, h_dst.data(), exp_bytes, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }

    if (prev_dev != ent.device) {
        ggml_cuda_set_device(prev_dev);
    }
}

} // namespace

uint64_t ggml_cuda_nvfp4_planar_generation() {
    return g_nvfp4p_generation.load(std::memory_order_acquire);
}

int64_t ggml_cuda_nvfp4_planar_launch_count() {
    return g_nvfp4p_launch_count.load(std::memory_order_relaxed);
}

bool ggml_cuda_nvfp4_planar_active() {
    return ggml_cuda_nvfp4_planar_enabled() && g_nvfp4p_active_count.load(std::memory_order_acquire) > 0;
}

bool ggml_cuda_nvfp4_planar_is(const ggml_tensor * tensor) {
    if (!ggml_cuda_nvfp4_planar_active() || tensor == nullptr ||
            tensor->type != GGML_TYPE_NVFP4 || tensor->view_src != nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_nvfp4p_mu);
    const auto it = g_nvfp4p_planar.find(tensor);
    return it != g_nvfp4p_planar.end() && it->second.data == tensor->data && it->second.buffer == tensor->buffer;
}

bool ggml_cuda_nvfp4_planar_any(const ggml_tensor * tensor) {
    if (!ggml_cuda_nvfp4_planar_active() || tensor == nullptr) {
        return false;
    }
    const ggml_tensor * base = nvfp4p_root_base(tensor);
    if (base == nullptr || base->type != GGML_TYPE_NVFP4) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_nvfp4p_mu);
    const auto it = g_nvfp4p_planar.find(base);
    return it != g_nvfp4p_planar.end() && it->second.data == base->data && it->second.buffer == base->buffer;
}

bool ggml_cuda_nvfp4_planar_shape_ok(const ggml_tensor * tensor) {
    if (!tensor || tensor->type != GGML_TYPE_NVFP4 || tensor->op != GGML_OP_NONE ||
            tensor->view_src != nullptr || tensor->data == nullptr) {
        return false;
    }
    if (((uintptr_t) tensor->data & 15u) != 0) {
        return false;
    }
    const int64_t K = tensor->ne[0];
    const int64_t R = tensor->ne[1];
    const int64_t E = tensor->ne[2];
    if (tensor->ne[3] != 1 || E <= 1) {
        return false;
    }
    const bool is_ink_gu = (K == 2304 && R == 2304);
    const bool is_ink_dn = (K == 1152 && R == 2304);
    if (!is_ink_gu && !is_ink_dn) {
        return false;
    }
    const size_t row_bytes = (size_t) (K / 64) * 36;
    const size_t exp_bytes = (size_t) R * row_bytes;
    if (tensor->nb[0] != ggml_type_size(GGML_TYPE_NVFP4) ||
            tensor->nb[1] != row_bytes ||
            tensor->nb[2] != exp_bytes ||
            (exp_bytes & 15u) != 0) {
        return false;
    }
    return true;
}

void ggml_cuda_nvfp4_planar_on_view(const ggml_tensor * view_tensor) {
    if (!ggml_cuda_nvfp4_planar_enabled() || view_tensor == nullptr || view_tensor->view_src == nullptr) {
        return;
    }
    const ggml_tensor * base = nvfp4p_root_base(view_tensor);
    if (base == nullptr || base->type != GGML_TYPE_NVFP4) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_nvfp4p_mu);
    g_nvfp4p_denied[base] = base->buffer;
    const auto it = g_nvfp4p_planar.find(base);
    if (it != g_nvfp4p_planar.end()) {
        if (it->second.data == base->data && it->second.buffer == base->buffer) {
            nvfp4p_unpack_entry_locked(it->second, cudaStreamPerThread);
        }
        g_nvfp4p_planar.erase(it);
        g_nvfp4p_active_count.fetch_sub(1, std::memory_order_release);
        g_nvfp4p_generation.fetch_add(1, std::memory_order_release);
    }
}

void ggml_cuda_nvfp4_planar_ensure_blocks(const ggml_tensor * tensor) {
    if (!ggml_cuda_nvfp4_planar_active() || tensor == nullptr) {
        return;
    }
    const ggml_tensor * base = nvfp4p_root_base(tensor);
    if (base == nullptr || base->type != GGML_TYPE_NVFP4) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_nvfp4p_mu);
    const auto it = g_nvfp4p_planar.find(base);
    if (it == g_nvfp4p_planar.end()) {
        return;
    }
    if (it->second.data == base->data && it->second.buffer == base->buffer) {
        nvfp4p_unpack_entry_locked(it->second, cudaStreamPerThread);
    }
    g_nvfp4p_planar.erase(it);
    g_nvfp4p_active_count.fetch_sub(1, std::memory_order_release);
    g_nvfp4p_generation.fetch_add(1, std::memory_order_release);
}

void ggml_cuda_nvfp4_planar_on_buffer_clear(ggml_backend_buffer_t buffer) {
    if (!ggml_cuda_nvfp4_planar_enabled() || buffer == nullptr ||
            g_nvfp4p_active_count.load(std::memory_order_acquire) == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_nvfp4p_mu);
    bool changed = false;
    for (auto it = g_nvfp4p_planar.begin(); it != g_nvfp4p_planar.end(); ) {
        if (it->second.buffer == buffer) {
            it = g_nvfp4p_planar.erase(it);
            g_nvfp4p_active_count.fetch_sub(1, std::memory_order_release);
            changed = true;
        } else {
            ++it;
        }
    }
    if (changed) {
        g_nvfp4p_generation.fetch_add(1, std::memory_order_release);
    }
}

void ggml_cuda_nvfp4_planar_on_buffer_free(ggml_backend_buffer_t buffer) {
    if (!ggml_cuda_nvfp4_planar_enabled() || buffer == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_nvfp4p_mu);
    bool changed = false;
    for (auto it = g_nvfp4p_planar.begin(); it != g_nvfp4p_planar.end(); ) {
        if (it->second.buffer == buffer) {
            it = g_nvfp4p_planar.erase(it);
            g_nvfp4p_active_count.fetch_sub(1, std::memory_order_release);
            changed = true;
        } else {
            ++it;
        }
    }
    for (auto it = g_nvfp4p_denied.begin(); it != g_nvfp4p_denied.end(); ) {
        if (it->second == buffer) {
            it = g_nvfp4p_denied.erase(it);
        } else {
            ++it;
        }
    }
    if (changed) {
        g_nvfp4p_generation.fetch_add(1, std::memory_order_release);
    }
}

void ggml_cuda_nvfp4_planar_on_ctx_free(const ggml_backend_cuda_context * ctx) {
    if (!ggml_cuda_nvfp4_planar_enabled() || ctx == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_nvfp4p_log_mu);
    g_nvfp4p_logged_ctxs.erase(ctx);
}

bool ggml_cuda_nvfp4_planar_pack_inplace(const ggml_tensor * tensor, const int device, cudaStream_t stream) {
    if (!ggml_cuda_nvfp4_planar_enabled() || !ggml_cuda_nvfp4_planar_shape_ok(tensor)) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE || cc >= GGML_CUDA_CC_HOPPER) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_nvfp4p_mu);
    if (g_nvfp4p_denied.count(tensor) != 0) {
        return false;
    }
    const auto it = g_nvfp4p_planar.find(tensor);
    if (it != g_nvfp4p_planar.end()) {
        if (it->second.data == tensor->data && it->second.buffer == tensor->buffer && it->second.device == device) {
            return true;
        }
        g_nvfp4p_planar.erase(it);
        g_nvfp4p_active_count.fetch_sub(1, std::memory_order_release);
    }

    const int prev_dev = ggml_cuda_get_device();
    if (prev_dev != device) {
        ggml_cuda_set_device(device);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    const int64_t K = tensor->ne[0];
    const int64_t R = tensor->ne[1];
    const int64_t E = tensor->ne[2];
    const size_t  exp_bytes = (size_t) R * (size_t) (K / 64) * 36;

    void * tmp_exp = nullptr;
    if (cudaMalloc(&tmp_exp, exp_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        if (prev_dev != device) {
            ggml_cuda_set_device(prev_dev);
        }
        static std::atomic<bool> oom_warned{false};
        if (!oom_warned.exchange(true, std::memory_order_relaxed)) {
            GGML_LOG_WARN("NVFP4_PLANAR: transient %zu B scratch allocation failed; keeping native block_nvfp4\n", exp_bytes);
        }
        return false;
    }

    for (int64_t e = 0; e < E; ++e) {
        char * exp_ptr = (char *) tensor->data + (size_t) e * exp_bytes;
        ggml_cuda_nvfp4_repack_planar(exp_ptr, tmp_exp, K, R, 1, stream);
        CUDA_CHECK(cudaMemcpyAsync(exp_ptr, tmp_exp, exp_bytes, cudaMemcpyDeviceToDevice, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(tmp_exp));

    if (prev_dev != device) {
        ggml_cuda_set_device(prev_dev);
    }

    g_nvfp4p_pack_count.fetch_add(1, std::memory_order_relaxed);
    g_nvfp4p_planar[tensor] = { tensor->data, tensor->buffer, device, K, R, E };
    g_nvfp4p_active_count.fetch_add(1, std::memory_order_release);
    g_nvfp4p_generation.fetch_add(1, std::memory_order_release);
    return true;
}

void ggml_cuda_nvfp4_planar_unpack_inplace(const ggml_tensor * tensor, cudaStream_t stream) {
    if (!ggml_cuda_nvfp4_planar_active() || tensor == nullptr) {
        return;
    }
    const ggml_tensor * base = nvfp4p_root_base(tensor);
    if (base == nullptr || base->type != GGML_TYPE_NVFP4) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_nvfp4p_mu);
    const auto it = g_nvfp4p_planar.find(base);
    if (it == g_nvfp4p_planar.end()) {
        return;
    }
    if (it->second.data == base->data && it->second.buffer == base->buffer) {
        nvfp4p_unpack_entry_locked(it->second, stream);
        // pack/unpack churn (a graph with an unhooked NVFP4 consumer, e.g. prefill) costs a full in-place pass per tensor
        const int64_t n_un = g_nvfp4p_unpack_count.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n_un <= 4 || (n_un % 400) == 0) {
            GGML_LOG_WARN("NVFP4_PLANAR_UNPACK: #%lld %s (packs %lld): graph has a non-planar NVFP4 consumer\n",
                    (long long) n_un, base->name, (long long) g_nvfp4p_pack_count.load(std::memory_order_relaxed));
        }
    }
    g_nvfp4p_planar.erase(it);
    g_nvfp4p_active_count.fetch_sub(1, std::memory_order_release);
    g_nvfp4p_generation.fetch_add(1, std::memory_order_release);
}

void ggml_cuda_nvfp4_repack_planar(
        const void * src, void * dst, const int64_t K, const int64_t R, const int64_t E, cudaStream_t stream) {
    GGML_ASSERT(K % 64 == 0 && R > 0 && E > 0);
    const int64_t total_hb = E * R * (K / 32);
    const int64_t grid = (total_hb + 255) / 256;
    k_nvfp4_repack_planar<<<(unsigned int) grid, 256, 0, stream>>>(
        (const char *) src, (char *) dst, K, R, E);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_nvfp4_unpack_planar(
        const void * src, void * dst, const int64_t K, const int64_t R, const int64_t E, cudaStream_t stream) {
    GGML_ASSERT(K % 64 == 0 && R > 0 && E > 0);
    const int64_t total_hb = E * R * (K / 32);
    const int64_t grid = (total_hb + 255) / 256;
    k_nvfp4_unpack_planar<<<(unsigned int) grid, 256, 0, stream>>>(
        (const char *) src, (char *) dst, K, R, E);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_nvfp4_planar_moe_launch(
        ggml_backend_cuda_context & ctx,
        const nvfp4moe_params & P) {
    GGML_ASSERT(P.T >= 1 && P.n_used == 8 && P.K == 2304 && P.F == 1152 && P.actf != nullptr);
    cudaStream_t stream = ctx.stream();

    // Engage proof: emitted per new CUDA context (freed contexts are removed in ggml_backend_cuda_free so a muted
    // memory-fit pass cannot swallow the real context's proof line) plus sparse launch milestones.
    const int64_t launches = g_nvfp4p_launch_count.fetch_add(1, std::memory_order_relaxed) + 1;
    bool first_for_ctx = false;
    {
        std::lock_guard<std::mutex> lock(g_nvfp4p_log_mu);
        if (g_nvfp4p_logged_ctxs.size() < 64 && g_nvfp4p_logged_ctxs.insert(&ctx).second) {
            first_for_ctx = true;
        }
    }
    if (first_for_ctx || launches == 1 || (launches <= 400 && (launches % 40) == 1) ||
            launches == 1024 || (launches % 4096) == 0) {
        const char * kern = (P.T == 1) ? "hfma2_m1" : (P.T <= 8 ? "hmma_bn8" : (P.T <= 16 ? "hmma_bn16" : "hmma_bn32"));
        // WARN, not INFO: llama-server drops ggml INFO lines, so an INFO engage line never reaches server.log (HOLDFIX 11-29)
        GGML_LOG_WARN("NVFP4_PLANAR_ENGAGED: ctx=%p launches=%lld T=%d kernel=%s repacked=%lld\n",
                (const void *) &ctx, (long long) launches, P.T, kern,
                (long long) g_nvfp4p_active_count.load(std::memory_order_relaxed));
    }

    for (int t0 = 0; t0 < P.T; t0 += NVFP4P_MAX_TOK) {
        const int Tc = (P.T - t0 < NVFP4P_MAX_TOK) ? (P.T - t0) : NVFP4P_MAX_TOK;
        nvfp4moe_params Pc = P;
        Pc.T         = Tc;
        Pc.write_sum = (P.T == 1) ? P.write_sum : 0;
        Pc.x         = P.x + (int64_t) t0 * P.x_s2;
        Pc.ids       = P.ids + (int64_t) t0 * P.ids_s1;
        Pc.actf      = P.actf + (int64_t) t0 * P.n_used * P.F;
        Pc.acth      = P.acth ? (P.acth + (int64_t) t0 * P.n_used * (P.F / 2)) : nullptr;
        Pc.e_out     = P.e_out ? (P.e_out + (int64_t) t0 * P.n_used * P.K) : nullptr;
        Pc.out       = P.out ? (P.out + (int64_t) t0 * P.K) : nullptr;

        const int n_act_rows = Tc * Pc.n_used;
        ggml_cuda_pool_alloc<__half2> xh(ctx.pool(), (size_t) Tc * (Pc.K / 2));
        ggml_cuda_pool_alloc<float>   inv_sx(ctx.pool(), (size_t) Tc);
        ggml_cuda_pool_alloc<__half2> ah(ctx.pool(), (size_t) n_act_rows * (Pc.F / 2));
        ggml_cuda_pool_alloc<float>   inv_sa(ctx.pool(), (size_t) n_act_rows);

        k_nvfp4p_f32_to_f16_scaled<<<Tc, 256, 0, stream>>>(
            Pc.x, Pc.x_s2, xh.get(), inv_sx.get(), Pc.K, Tc);
        CUDA_CHECK(cudaGetLastError());

        if (Tc == 1) {
            k_nvfp4p_moe_gu_hfma2<1, 4><<<dim3(Pc.F / 32, Pc.n_used), 256, 0, stream>>>(Pc, xh.get(), inv_sx.get());
            CUDA_CHECK(cudaGetLastError());
            k_nvfp4p_f32_to_f16_scaled<<<n_act_rows, 256, 0, stream>>>(
                Pc.actf, Pc.F, ah.get(), inv_sa.get(), Pc.F, n_act_rows);
            CUDA_CHECK(cudaGetLastError());
            k_nvfp4p_moe_dn1_hfma2<<<Pc.K / 8, 256, 0, stream>>>(Pc, ah.get(), inv_sa.get());
            CUDA_CHECK(cudaGetLastError());
        } else if (Tc <= 8) {
            k_nvfp4p_moe_gu_hmma<8, 4><<<dim3(Pc.F / 16, n_act_rows), 128, 0, stream>>>(Pc, xh.get(), inv_sx.get());
            CUDA_CHECK(cudaGetLastError());
            k_nvfp4p_f32_to_f16_scaled<<<n_act_rows, 256, 0, stream>>>(
                Pc.actf, Pc.F, ah.get(), inv_sa.get(), Pc.F, n_act_rows);
            CUDA_CHECK(cudaGetLastError());
            k_nvfp4p_moe_dn_hmma<8, 4><<<dim3(Pc.K / 16, n_act_rows), 128, 0, stream>>>(Pc, ah.get(), inv_sa.get());
            CUDA_CHECK(cudaGetLastError());
        } else if (Tc <= 16) {
            k_nvfp4p_moe_gu_hmma<16, 4><<<dim3(Pc.F / 16, n_act_rows), 128, 0, stream>>>(Pc, xh.get(), inv_sx.get());
            CUDA_CHECK(cudaGetLastError());
            k_nvfp4p_f32_to_f16_scaled<<<n_act_rows, 256, 0, stream>>>(
                Pc.actf, Pc.F, ah.get(), inv_sa.get(), Pc.F, n_act_rows);
            CUDA_CHECK(cudaGetLastError());
            k_nvfp4p_moe_dn_hmma<16, 4><<<dim3(Pc.K / 16, n_act_rows), 128, 0, stream>>>(Pc, ah.get(), inv_sa.get());
            CUDA_CHECK(cudaGetLastError());
        } else {
            k_nvfp4p_moe_gu_hmma<32, 4><<<dim3(Pc.F / 16, n_act_rows), 128, 0, stream>>>(Pc, xh.get(), inv_sx.get());
            CUDA_CHECK(cudaGetLastError());
            k_nvfp4p_f32_to_f16_scaled<<<n_act_rows, 256, 0, stream>>>(
                Pc.actf, Pc.F, ah.get(), inv_sa.get(), Pc.F, n_act_rows);
            CUDA_CHECK(cudaGetLastError());
            k_nvfp4p_moe_dn_hmma<32, 4><<<dim3(Pc.K / 16, n_act_rows), 128, 0, stream>>>(Pc, ah.get(), inv_sa.get());
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

#else

uint64_t ggml_cuda_nvfp4_planar_generation() { return 0; }
int64_t  ggml_cuda_nvfp4_planar_launch_count() { return 0; }
bool     ggml_cuda_nvfp4_planar_active() { return false; }
bool     ggml_cuda_nvfp4_planar_is(const ggml_tensor *) { return false; }
bool     ggml_cuda_nvfp4_planar_any(const ggml_tensor *) { return false; }
bool     ggml_cuda_nvfp4_planar_shape_ok(const ggml_tensor *) { return false; }
void     ggml_cuda_nvfp4_planar_on_view(const ggml_tensor *) {}
void     ggml_cuda_nvfp4_planar_ensure_blocks(const ggml_tensor *) {}
void     ggml_cuda_nvfp4_planar_on_buffer_clear(ggml_backend_buffer_t) {}
void     ggml_cuda_nvfp4_planar_on_buffer_free(ggml_backend_buffer_t) {}
void     ggml_cuda_nvfp4_planar_on_ctx_free(const ggml_backend_cuda_context *) {}
bool     ggml_cuda_nvfp4_planar_pack_inplace(const ggml_tensor *, int, cudaStream_t) { return false; }
void     ggml_cuda_nvfp4_planar_unpack_inplace(const ggml_tensor *, cudaStream_t) {}
void     ggml_cuda_nvfp4_repack_planar(const void *, void *, int64_t, int64_t, int64_t, cudaStream_t) {
    GGML_ABORT("NVFP4 planar: NVIDIA only");
}
void     ggml_cuda_nvfp4_unpack_planar(const void *, void *, int64_t, int64_t, int64_t, cudaStream_t) {
    GGML_ABORT("NVFP4 planar: NVIDIA only");
}
void     ggml_cuda_nvfp4_planar_moe_launch(ggml_backend_cuda_context &, const nvfp4moe_params &) {
    GGML_ABORT("NVFP4 planar: NVIDIA only");
}

#endif
