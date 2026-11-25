// Option 2: Load-Time Planar 16B-Aligned NVFP4 Repack + Zero-LUT Subnormal-Scale FP16x2 Decode & SpecDecode Kernels
#include "nvfp4-planar.cuh"

#include <cstdlib>

bool ggml_cuda_nvfp4_planar_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_NVFP4_PLANAR");
        return e && atoi(e) != 0;
    }();
    return on;
}

bool ggml_cuda_nvfp4_planar_can_repack(const ggml_tensor * tensor) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(tensor);
    return false;
#else
    if (!tensor || tensor->type != GGML_TYPE_NVFP4 || tensor->view_src != nullptr) {
        return false;
    }
    const int64_t K = tensor->ne[0];
    const int64_t R = tensor->ne[1];
    const int64_t E = tensor->ne[2];
    if (tensor->ne[3] != 1 || K <= 0 || R <= 0 || E <= 0) {
        return false;
    }
    if (K % 64 != 0 || R % 16 != 0) {
        return false;
    }
    const size_t row_bytes = (size_t) (K / 64) * 36;
    const size_t exp_bytes = (size_t) R * row_bytes;
    if (tensor->nb[0] != ggml_type_size(GGML_TYPE_NVFP4) ||
            tensor->nb[1] != row_bytes ||
            (E > 1 && (tensor->nb[2] != exp_bytes || exp_bytes % 16 != 0))) {
        return false;
    }
    // 3D MoE tensors are repacked only for shapes consumed by the fused planar MoE path
    if (E > 1) {
        if (!ggml_cuda_nvfp4moe_enabled()) {
            return false;
        }
        const bool is_ink_gu = (K == 2304 && R == 2304);
        const bool is_ink_dn = (K == 1152 && R == 2304);
        if (!is_ink_gu && !is_ink_dn) {
            return false;
        }
    }
    return true;
#endif
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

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

void ggml_cuda_nvfp4_planar_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * scale,
        ggml_tensor * dst) {
    GGML_ASSERT(src0->type == GGML_TYPE_NVFP4 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1);

    const int K = (int) src0->ne[0];
    const int R = (int) src0->ne[1];
    const int M = (int) src1->ne[1];
    const int64_t x_s1 = src1->nb[1] / sizeof(float);
    const int64_t ldy  = dst->nb[1] / sizeof(float);
    const float * ws   = scale ? (const float *) scale->data : nullptr;
    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<__half2> xh(ctx.pool(), (size_t) M * (K / 2));
    ggml_cuda_pool_alloc<float>   inv_sx(ctx.pool(), (size_t) M);

    k_nvfp4p_f32_to_f16_scaled<<<M, 256, 0, stream>>>(
        (const float *) src1->data, x_s1, xh.get(), inv_sx.get(), K, M);
    CUDA_CHECK(cudaGetLastError());

    const char * wp = (const char *) src0->data;
    float * y = (float *) dst->data;

    if (M == 1) {
        k_nvfp4p_dense_hfma2<1><<<(R + 7) / 8, 256, 0, stream>>>(wp, xh.get(), inv_sx.get(), ws, y, ldy, R, K, M);
    } else if (M <= 2) {
        k_nvfp4p_dense_hfma2<2><<<(R + 7) / 8, 256, 0, stream>>>(wp, xh.get(), inv_sx.get(), ws, y, ldy, R, K, M);
    } else if (M <= 4) {
        k_nvfp4p_dense_hfma2<4><<<(R + 7) / 8, 256, 0, stream>>>(wp, xh.get(), inv_sx.get(), ws, y, ldy, R, K, M);
    } else if (M <= 8) {
        k_nvfp4p_dense_hmma<8, 4><<<dim3(R / 16, 1), 128, 0, stream>>>(wp, xh.get(), inv_sx.get(), ws, y, ldy, R, K, M);
    } else if (M <= 16) {
        k_nvfp4p_dense_hmma<16, 4><<<dim3(R / 16, 1), 128, 0, stream>>>(wp, xh.get(), inv_sx.get(), ws, y, ldy, R, K, M);
    } else {
        k_nvfp4p_dense_hmma<32, 4><<<dim3(R / 16, (M + 31) / 32), 128, 0, stream>>>(wp, xh.get(), inv_sx.get(), ws, y, ldy, R, K, M);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_nvfp4_planar_moe_launch(
        ggml_backend_cuda_context & ctx,
        const nvfp4moe_params & P) {
    GGML_ASSERT(P.T >= 1 && P.n_used == 8 && P.K == 2304 && P.F == 1152);
    cudaStream_t stream = ctx.stream();

    // Tile arbitrary T (including prefill T > 32) in chunks of up to NVFP4P_MAX_TOK = 32 tokens
    for (int t0 = 0; t0 < P.T; t0 += NVFP4P_MAX_TOK) {
        const int Tc = (P.T - t0 < NVFP4P_MAX_TOK) ? (P.T - t0) : NVFP4P_MAX_TOK;
        nvfp4moe_params Pc = P;
        Pc.T         = Tc;
        Pc.write_sum = (P.T == 1) ? P.write_sum : 0;
        Pc.x         = P.x + (int64_t) t0 * P.x_s2;
        Pc.ids   = P.ids + (int64_t) t0 * P.ids_s1;
        Pc.actf  = P.actf ? (P.actf + (int64_t) t0 * P.n_used * P.F) : nullptr;
        Pc.acth  = P.acth ? (P.acth + (int64_t) t0 * P.n_used * (P.F / 2)) : nullptr;
        Pc.e_out = P.e_out ? (P.e_out + (int64_t) t0 * P.n_used * P.K) : nullptr;
        Pc.out   = P.out ? (P.out + (int64_t) t0 * P.K) : nullptr;

        ggml_cuda_pool_alloc<__half2> xh(ctx.pool(), (size_t) Tc * (Pc.K / 2));
        ggml_cuda_pool_alloc<float>   inv_sx(ctx.pool(), (size_t) Tc);

        k_nvfp4p_f32_to_f16_scaled<<<Tc, 256, 0, stream>>>(
            Pc.x, Pc.x_s2, xh.get(), inv_sx.get(), Pc.K, Tc);
        CUDA_CHECK(cudaGetLastError());

        if (Tc == 1) {
            // Single-token decode: HFMA2 fused gate_up+SITU + fused down+wsum
            k_nvfp4p_moe_gu_hfma2<1, 4><<<dim3(Pc.F / 32, Pc.n_used), 256, 0, stream>>>(Pc, xh.get(), inv_sx.get());
            CUDA_CHECK(cudaGetLastError());
            k_nvfp4p_moe_dn1_hfma2<<<Pc.K / 8, 256, 0, stream>>>(Pc);
            CUDA_CHECK(cudaGetLastError());
        } else if (Tc <= 8) {
            // SpecDecode T = 2..8: unlocked HMMA.16816.F32.F16 (BN = 8, 1 HMMA per sub-block!)
            k_nvfp4p_moe_gu_hmma<8, 4><<<dim3(Pc.F / 16, Tc * Pc.n_used), 128, 0, stream>>>(Pc, xh.get(), inv_sx.get());
            CUDA_CHECK(cudaGetLastError());
            k_nvfp4p_moe_dn_hmma<8, 4><<<dim3(Pc.K / 16, Tc * Pc.n_used), 128, 0, stream>>>(Pc);
            CUDA_CHECK(cudaGetLastError());
        } else if (Tc <= 16) {
            // SpecDecode T = 9..16: unlocked HMMA.16816.F32.F16 (BN = 16, 1..2 HMMA per sub-block)
            k_nvfp4p_moe_gu_hmma<16, 4><<<dim3(Pc.F / 16, Tc * Pc.n_used), 128, 0, stream>>>(Pc, xh.get(), inv_sx.get());
            CUDA_CHECK(cudaGetLastError());
            k_nvfp4p_moe_dn_hmma<16, 4><<<dim3(Pc.K / 16, Tc * Pc.n_used), 128, 0, stream>>>(Pc);
            CUDA_CHECK(cudaGetLastError());
        } else {
            // SpecDecode T = 17..32 (and tiled prefill chunks): unlocked HMMA.16816.F32.F16 (BN = 32, 1..4 HMMA)
            k_nvfp4p_moe_gu_hmma<32, 4><<<dim3(Pc.F / 16, Tc * Pc.n_used), 128, 0, stream>>>(Pc, xh.get(), inv_sx.get());
            CUDA_CHECK(cudaGetLastError());
            k_nvfp4p_moe_dn_hmma<32, 4><<<dim3(Pc.K / 16, Tc * Pc.n_used), 128, 0, stream>>>(Pc);
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

#else

void ggml_cuda_nvfp4_repack_planar(const void *, void *, int64_t, int64_t, int64_t, cudaStream_t) {
    GGML_ABORT("NVFP4 planar: NVIDIA only");
}
void ggml_cuda_nvfp4_unpack_planar(const void *, void *, int64_t, int64_t, int64_t, cudaStream_t) {
    GGML_ABORT("NVFP4 planar: NVIDIA only");
}
void ggml_cuda_nvfp4_planar_mul_mat(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {
    GGML_ABORT("NVFP4 planar: NVIDIA only");
}
void ggml_cuda_nvfp4_planar_moe_launch(ggml_backend_cuda_context &, const nvfp4moe_params &) {
    GGML_ABORT("NVFP4 planar: NVIDIA only");
}

#endif
