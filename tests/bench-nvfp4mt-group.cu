// NVMOEGRP harness: NVFP4 MoE 9..32 rows, one-launch group kernels (nvfp4mt-group-kern.cuh) vs MTSPLIT (<= 8-row
// NVFP4MT chunks, the RC default), Inkling 2 Mini shapes (K 2304, F 1152, 128 experts, 8 used).
//   1. bit-exact: act (q8_1 SITU rows) and e_out of every slot, memcmp, per T / routing / NCAP / CK
//   2. timing: cudaEvent per call (xq + gu + dn), 16 routing sets cycled, weights 573 MB (well past L2)
// Build (sm_86):  nvcc -O3 -std=c++17 -arch=sm_86 -Xptxas -v -Iggml/include -Iggml/src -Iggml/src/ggml-cuda \
//                   tests/bench-nvfp4mt-group.cu -o bench-nvfp4mt-group
// Run:            bench-nvfp4mt-group [iters=200]     prints EXACT/MISMATCH lines, then TIME lines; exit 1 on mismatch

#include "nvfp4mt-group-kern.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <set>
#include <vector>

#define CK_(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

static constexpr int K = 2304, F = 1152, E = 128, NU = 8, TMAX = 32, NSETS = 16;

// --- MTSPLIT reference: the RC's nvfp4mt_launch table (T -> D) per chunk, chunks as nvfp4mt_split_launch
template <int T, int DG, int DD, bool CKS>
static void mt_chunk(const nvfp4moe_params & P, cudaStream_t s) {
    constexpr size_t sg = nvfp4mt_gu_smem<T, 4, 8, DG, CKS>(), sd = nvfp4mt_dn_smem<T, 4, 8, DD, CKS>();
    static bool init = false;
    if (!init) {
        CK_(cudaFuncSetAttribute(k_nvfp4mt_gu<T, 4, 8, DG, CKS>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sg));
        CK_(cudaFuncSetAttribute(k_nvfp4mt_dn<T, 4, 8, DD, CKS>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sd));
        init = true;
    }
    k_nvfp4moe_xq<<<(T*(K/QK8_1) + 7)/8, 256, 0, s>>>(P);
    k_nvfp4mt_gu<T, 4, 8, DG, CKS><<<dim3(F/32, T*NU), 128, sg, s>>>(P);
    k_nvfp4mt_dn<T, 4, 8, DD, CKS><<<dim3(K/128, T*NU), 128, sd, s>>>(P);
}
template <bool CKS>
static void mt_launch(const nvfp4moe_params & P, cudaStream_t s) {
    switch (P.T) {
        case 2: mt_chunk<2, 3, 3, CKS>(P, s); break;
        case 3: mt_chunk<3, 3, 3, CKS>(P, s); break;
        case 4: mt_chunk<4, 3, 3, CKS>(P, s); break;
        case 5: mt_chunk<5, 3, 3, CKS>(P, s); break;
        case 6: mt_chunk<6, 2, 3, CKS>(P, s); break;
        case 7: mt_chunk<7, 2, 3, CKS>(P, s); break;
        default: mt_chunk<8, 2, 3, CKS>(P, s); break;
    }
}
static nvfp4moe_params chunk(const nvfp4moe_params & P, int t0, int tc) {
    nvfp4moe_params C = P;
    C.T = tc;
    C.x = P.x + (int64_t) t0*P.x_s2;
    C.ids = P.ids + (int64_t) t0*P.ids_s1;
    C.act = P.act + (int64_t) t0*NU*(F/QK8_1);
    C.xq = P.xq + (int64_t) t0*(K/QK8_1);
    C.e_out = P.e_out + (int64_t) t0*NU*K;
    return C;
}
template <bool CKS>
static void split_launch(const nvfp4moe_params & P, cudaStream_t s) {
    const int nc = (P.T + 7)/8;
    for (int c = 0, t0 = 0; c < nc; ++c) {
        const int tc = (P.T - t0)/(nc - c);
        mt_launch<CKS>(chunk(P, t0, tc), s);
        t0 += tc;
    }
}

// --- group kernels: the nvfp4mt-group.cu launch (NW 4, FPW 8, DG 2, SPW 8, DD 3)
template <int NCAP, bool CKS>
static void group_launch(const nvfp4moe_params & P, cudaStream_t s) {
    constexpr size_t sg = nvfp4mg_gu_smem<NCAP, 4, 8, 2, CKS>(), sd = nvfp4mg_dn_smem<NCAP, 4, 8, 3, CKS>();
    static bool init = false;
    if (!init) {
        CK_(cudaFuncSetAttribute(k_nvfp4mg_gu<NCAP, 4, 8, 2, CKS>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sg));
        CK_(cudaFuncSetAttribute(k_nvfp4mg_dn<NCAP, 4, 8, 3, CKS>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sd));
        int ng = 0, nd = 0;
        CK_(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ng, k_nvfp4mg_gu<NCAP, 4, 8, 2, CKS>, 128, sg));
        CK_(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nd, k_nvfp4mg_dn<NCAP, 4, 8, 3, CKS>, 128, sd));
        printf("OCC group NCAP=%d CK=%d: gu smem %zu B %d CTA/SM, dn smem %zu B %d CTA/SM\n", NCAP, (int) CKS, sg, ng, sd, nd);
        init = true;
    }
    k_nvfp4moe_xq<<<(P.T*(K/QK8_1) + 7)/8, 256, 0, s>>>(P);
    k_nvfp4mg_gu<NCAP, 4, 8, 2, CKS><<<dim3(F/32, P.T*NU), 128, sg, s>>>(P);
    k_nvfp4mg_dn<NCAP, 4, 8, 3, CKS><<<dim3(K/128, P.T*NU), 128, sd, s>>>(P);
}

// routing: 0 random distinct, 2 all rows the same 8 experts, 3 multi-user (users of 5 rows, per-user pool 24), 1 correlated
static void make_ids(std::vector<int32_t> & ids, int T, int mode, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<int32_t> pool, perm;
    for (int t = 0; t < T; ++t) {
        if (mode == 2) {
            for (int k = 0; k < NU; ++k) ids[t*NU + k] = (k*37 + 5) % E;
            continue;
        }
        if (mode == 3) {
            if (t % 5 == 0) {
                pool.resize(E); std::iota(pool.begin(), pool.end(), 0); std::shuffle(pool.begin(), pool.end(), rng); pool.resize(24);
            }
            perm = pool;
        } else if (mode == 1) {
            perm.resize(32); std::iota(perm.begin(), perm.end(), 0); std::shuffle(perm.begin() + 3, perm.end(), rng);
        } else {
            perm.resize(E); std::iota(perm.begin(), perm.end(), 0);
        }
        if (mode != 1) std::shuffle(perm.begin(), perm.end(), rng);
        for (int k = 0; k < NU; ++k) ids[t*NU + k] = perm[k];
    }
}

int main(int argc, char ** argv) {
    const int iters = argc > 1 ? atoi(argv[1]) : 200;
    const int64_t gu_nb2 = (int64_t) 2*F*NVFP4MT_ROW_GU, dn_nb2 = (int64_t) K*NVFP4MT_ROW_DN;
    std::mt19937 rng(7);
    std::vector<uint8_t> hw((size_t) E*(gu_nb2 + dn_nb2));
    for (size_t b = 0; b < hw.size(); b += 36) {  // 36-byte blocks: 4 UE4M3 scales (0.25 .. 2) + 32 code bytes
        for (int i = 0; i < 4; ++i) hw[b + i] = (uint8_t) (0x28 + rng() % 25);
        for (int i = 4; i < 36; ++i) hw[b + i] = (uint8_t) rng();
    }
    std::vector<float> hx((size_t) TMAX*K), hs(2*E);
    for (auto & v : hx) v = (float) ((int) (rng() % 2001) - 1000)*0.0005f;
    for (auto & v : hs) v = 0.5f + (float) (rng() % 1000)*0.001f;

    char * dw; float * dx, * ds, * de_a, * de_b; int32_t * did; block_q8_1 * dact_a, * dact_b, * dxq;
    CK_(cudaMalloc(&dw, hw.size()));
    CK_(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    CK_(cudaMalloc(&dx, hx.size()*4)); CK_(cudaMemcpy(dx, hx.data(), hx.size()*4, cudaMemcpyHostToDevice));
    CK_(cudaMalloc(&ds, hs.size()*4)); CK_(cudaMemcpy(ds, hs.data(), hs.size()*4, cudaMemcpyHostToDevice));
    CK_(cudaMalloc(&did, (size_t) NSETS*TMAX*NU*4));
    const size_t act_b = (size_t) TMAX*NU*(F/QK8_1)*sizeof(block_q8_1), eo_b = (size_t) TMAX*NU*K*4;
    CK_(cudaMalloc(&dact_a, act_b)); CK_(cudaMalloc(&dact_b, act_b));
    CK_(cudaMalloc(&dxq, (size_t) TMAX*(K/QK8_1)*sizeof(block_q8_1)));
    CK_(cudaMalloc(&de_a, eo_b)); CK_(cudaMalloc(&de_b, eo_b));

    nvfp4moe_params P{};
    P.w_gu = dw; P.gu_nb1 = NVFP4MT_ROW_GU; P.gu_nb2 = gu_nb2;
    P.w_dn = dw + E*gu_nb2; P.dn_nb1 = NVFP4MT_ROW_DN; P.dn_nb2 = dn_nb2;
    P.s_gu = ds; P.s_dn = ds + E;
    P.x = dx; P.x_s2 = K; P.ids_s1 = NU; P.xq = dxq;
    P.situ = {0.1f, 0.0f, 10.0f, 0.0f, 0.1f, 0.0f, 10.0f, 0.0f, 0, 1};
    P.K = K; P.F = F; P.n_used = NU; P.write_sum = 0;
    cudaStream_t s; CK_(cudaStreamCreate(&s));

    int bad = 0;
    std::vector<uint8_t> a1(act_b), a2(act_b), e1(eo_b), e2(eo_b);
    std::vector<int32_t> hid((size_t) NSETS*TMAX*NU);
    // ---- 1. bit-exact
    for (int mode : {0, 1, 2, 3}) {
        for (int T : {9, 10, 15, 16, 20, 25, 32}) {
            std::vector<int32_t> ids(T*NU);
            make_ids(ids, T, mode, 1000u + T*7u + mode);
            CK_(cudaMemcpy(did, ids.data(), ids.size()*4, cudaMemcpyHostToDevice));
            P.ids = did; P.T = T;
            for (int v = 0; v < 6; ++v) {  // NCAP 8 / 10 / 16 x CK true (cand default) / false (LOWBIT_INK=1)
                const int ncap = v % 3 == 0 ? 8 : v % 3 == 1 ? 10 : 16;
                const bool ck = v < 3;
                CK_(cudaMemset(dact_a, 0x7f, act_b)); CK_(cudaMemset(dact_b, 0x3c, act_b));
                CK_(cudaMemset(de_a, 0x7f, eo_b));    CK_(cudaMemset(de_b, 0x3c, eo_b));
                nvfp4moe_params A = P, B = P;
                A.act = dact_a; A.e_out = de_a; B.act = dact_b; B.e_out = de_b;
                if (ck) split_launch<true>(A, s); else split_launch<false>(A, s);
                if (ck) {
                    if (ncap == 8) group_launch<8, true>(B, s); else if (ncap == 10) group_launch<10, true>(B, s); else group_launch<16, true>(B, s);
                } else {
                    if (ncap == 8) group_launch<8, false>(B, s); else if (ncap == 10) group_launch<10, false>(B, s); else group_launch<16, false>(B, s);
                }
                CK_(cudaStreamSynchronize(s));
                const size_t na = (size_t) T*NU*(F/QK8_1)*sizeof(block_q8_1), ne = (size_t) T*NU*K*4;
                CK_(cudaMemcpy(a1.data(), dact_a, na, cudaMemcpyDeviceToHost)); CK_(cudaMemcpy(a2.data(), dact_b, na, cudaMemcpyDeviceToHost));
                CK_(cudaMemcpy(e1.data(), de_a, ne, cudaMemcpyDeviceToHost));   CK_(cudaMemcpy(e2.data(), de_b, ne, cudaMemcpyDeviceToHost));
                const bool ok = memcmp(a1.data(), a2.data(), na) == 0 && memcmp(e1.data(), e2.data(), ne) == 0;
                std::set<int> u(ids.begin(), ids.end());
                int maxn = 0;
                for (int ex : u) maxn = std::max(maxn, (int) std::count(ids.begin(), ids.end(), ex));
                printf("%s T=%d mode=%d NCAP=%d CK=%d distinct=%zu max_rows=%d\n", ok ? "EXACT" : "MISMATCH", T, mode, ncap, (int) ck,
                    u.size(), maxn);
                bad += !ok;
            }
        }
    }
    // ---- 2. timing (CK true = default cand path), modes 3 (multi-user) and 1 (correlated)
    cudaEvent_t t0, t1; CK_(cudaEventCreate(&t0)); CK_(cudaEventCreate(&t1));
    for (int mode : {3, 1}) {
        for (int T : {10, 15, 20, 32}) {
            double dsum = 0;
            for (int k = 0; k < NSETS; ++k) {
                std::vector<int32_t> ids(T*NU);
                make_ids(ids, T, mode, 5000u + k*131u + T);
                std::copy(ids.begin(), ids.end(), hid.begin() + (size_t) k*TMAX*NU);
                dsum += std::set<int>(ids.begin(), ids.end()).size();
            }
            CK_(cudaMemcpy(did, hid.data(), hid.size()*4, cudaMemcpyHostToDevice));
            const double touched = dsum/NSETS*(gu_nb2 + dn_nb2);  // weight bytes the group path reads once
            for (int arm = 0; arm < 4; ++arm) {
                nvfp4moe_params A = P; A.T = T; A.act = dact_a; A.e_out = de_a;
                auto run = [&](int k) {
                    A.ids = did + (size_t) k*TMAX*NU;
                    if (arm == 0) split_launch<true>(A, s);
                    else if (arm == 1) group_launch<8, true>(A, s);
                    else if (arm == 2) group_launch<10, true>(A, s);
                    else group_launch<16, true>(A, s);
                };
                for (int i = 0; i < 20; ++i) run(i % NSETS);
                CK_(cudaEventRecord(t0, s));
                for (int i = 0; i < iters; ++i) run(i % NSETS);
                CK_(cudaEventRecord(t1, s));
                CK_(cudaEventSynchronize(t1));
                float ms; CK_(cudaEventElapsedTime(&ms, t0, t1));
                const double us = 1000.0*ms/iters;
                printf("TIME mode=%d T=%d arm=%s us=%.2f distinct=%.1f eff_GBps=%.0f\n", mode, T,
                    arm == 0 ? "MTSPLIT" : arm == 1 ? "GROUP8" : arm == 2 ? "GROUP10" : "GROUP16", us, dsum/NSETS, touched/(us*1e3));
            }
        }
    }
    printf("RESULT %s (%d mismatches)\n", bad ? "FAIL" : "PASS", bad);
    return bad ? 1 : 0;
}
