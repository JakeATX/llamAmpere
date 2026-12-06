#pragma once
// fork NVMOEGRP: NVFP4 MoE multi-user verify (9..32 tokens) in ONE NVFP4MT-style launch pair, each touched expert's
// weights streamed from memory once per launch across all its rows (MTSPLIT runs <= 8-token chunks, so an expert two
// chunks share is read once per chunk). Grid y = T*8 slots; the CTA of an expert's first slot serves every row routed to
// it (up to 32 rows: 256-slot ballot). Its rows' activations sit in shared memory in passes of NCAP rows (one pass unless
// an expert has more than NCAP rows); each weight ring step is used by every row group of <= 8 rows before the next.
// Per row the math is the <= 8-token kernel's (nvfp4mt-kern.cuh) expression for expression: same half-block decode, same
// dp4a order, same in-lane folds, same transposed xor butterfly (each value is own + partner at every step, the tree does
// not depend on how many rows share the warp), same scale, SITU and q8_1 quantization. So every row gets the bits it gets
// under MTSPLIT or a <= 8-token batch.
#include "nvfp4mt-kern.cuh"

#define NVFP4MG_MAX_TOK 32  // = NVFP4MT_SPLIT_MAX_TOK; 256 slots = 8 ballot words

// warp-uniform: e = expert of slot blockIdx.y; returns 0 if an earlier slot routes to e (the CTA exits), else the number
// n of rows (slots) routed to e (traps if n > T: a token routed twice). Warp 0 writes their slot indices in ascending order to sl[0..n). The caller syncs
// before reading sl.
static __device__ __forceinline__ int nvfp4mg_members(const nvfp4moe_params & P, int & e, uint8_t * sl) {
    const int lane = threadIdx.x & 31, ns = P.T*8, s0 = blockIdx.y;
    e = P.ids[(s0 >> 3)*P.ids_s1 + (s0 & 7)];
    uint32_t m[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int s = 32*k + lane;
        int es = -1;
        if (32*k < ns && s < ns) {
            es = P.ids[(s >> 3)*P.ids_s1 + (s & 7)];
        }
        m[k] = 32*k < ns ? __ballot_sync(0xffffffff, es == e) : 0u;  // 32*k < ns is warp-uniform
    }
    const int w0 = s0 >> 5;  // s0 < 256: w0 < 8
    bool earlier = false;
#pragma unroll
    for (int k = 0; k < 8; ++k) {  // no dynamic register index (would go to local memory)
        const uint32_t below = k < w0 ? 0xffffffffu : k == w0 ? (1u << (s0 & 31)) - 1u : 0u;
        earlier = earlier || (m[k] & below) != 0;
    }
    if (earlier) {
        return 0;
    }
    int n = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        n += __popc(m[k]);
    }
    if (n > P.T) {
        __trap();  // a token routed twice to one expert (checked before sl[NVFP4MG_MAX_TOK] is written)
    }
    const bool w0r = (threadIdx.x >> 5) == 0;
    int base = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (w0r && (m[k] >> lane & 1u)) {
            sl[base + __popc(m[k] & ((1u << lane) - 1u))] = (uint8_t) (32*k + lane);
        }
        base += __popc(m[k]);
    }
    return n;
}

// one gate_up ring step for NT (1..8) rows: the per-step math of nvfp4mt_gu_body (row = the gate or up row of this
// half-warp in the ring slot); xlo / xhi / xd / act_s already point at the group's first row
template <int FC, int NT, bool CK>
static __device__ __forceinline__ void nvfp4mg_gu_step(const nvfp4moe_params & P, const char * row, const int4 * xlo,
        const int4 * xhi, const float * xd, float * act_s, const float scale, const int col, const float * ue) {
    constexpr int NBK = 72;
    const int lane = threadIdx.x & 31, h = lane >> 4, j = lane & 15;
    float acc[NT][2];
#pragma unroll
    for (int q = 0; q < 5; ++q) {
        const int hb = j + 16*q;
        if (q < 4 || j < 8) {
            const nvfp4moe_hbd w = nvfp4mt_hb<CK>(row, hb, ue);
#pragma unroll
            for (int m = 0; m < NT; ++m) {
                const float p = nvfp4mt_dot(w, xlo[m*NBK + hb], xhi[m*NBK + hb], xd[m*NBK + hb]);
                if (q < 2) {
                    acc[m][q] = 0.0f + p;
                } else {
                    acc[m][q & 1] += p;
                }
            }
        }
    }
    float v[NT];
    int id[NT];
#pragma unroll
    for (int m = 0; m < NT; ++m) {
        v[m]  = acc[m][0] + acc[m][1];  // xor 16 (generic lanes j and j + 16)
        id[m] = m;
    }
    nvfp4mt_red<NT, 8>::run(v, id, lane);
    constexpr int NF = nvfp4mt_nf(NT, 8);
#pragma unroll
    for (int q = 0; q < NF; ++q) {
        const float mine  = P.s_gu ? v[q]*scale : v[q];
        const float other = __shfl_xor_sync(0xffffffff, mine, 16, 32);  // same row in the other half
        if (h == 0) {
            act_s[id[q]*FC + col] = nvfp4moe_situ(mine, other, P.situ);
        }
    }
}

// one down ring step for NT (1..8) rows: the per-step math of nvfp4mt_dn_body; alo / ahi / ad / sl at the group's first row
template <int NT, bool CK>
static __device__ __forceinline__ void nvfp4mg_dn_step(const nvfp4moe_params & P, const char * row, const int4 * alo,
        const int4 * ahi, const float * ad, const uint8_t * sl, const float scale, const int r, const float * ue) {
    constexpr int NBF = 36;
    const int lane = threadIdx.x & 31, j = lane & 7;
    float acc[NT][4];
#pragma unroll
    for (int q = 0; q < 5; ++q) {
        const int hb = q < 4 ? j + 8*q : j + 32;
        if (q < 4 || j < 4) {
            const nvfp4moe_hbd w = nvfp4mt_hb<CK>(row, hb, ue);
#pragma unroll
            for (int m = 0; m < NT; ++m) {
                const float p = nvfp4mt_dot(w, alo[m*NBF + hb], ahi[m*NBF + hb], ad[m*NBF + hb]);
                if (q < 4) {
                    acc[m][q] = 0.0f + p;
                } else {
                    acc[m][0] += p;
                }
            }
        }
    }
    float v[NT];
    int id[NT];
#pragma unroll
    for (int m = 0; m < NT; ++m) {
        v[m]  = (acc[m][0] + acc[m][2]) + (acc[m][1] + acc[m][3]);  // xor 16, xor 8
        id[m] = m;
    }
    nvfp4mt_red<NT, 4>::run(v, id, lane);
    constexpr int NF = nvfp4mt_nf(NT, 4);
#pragma unroll
    for (int q = 0; q < NF; ++q) {
        const int s = sl[id[q]];
        P.e_out[(int64_t) ((s >> 3)*P.n_used + (s & 7))*P.K + r] = P.s_dn ? v[q]*scale : v[q];
    }
}

// grid (F/(NW*FPW), T*8), NW*32 threads. Dynamic shared: xlo, xhi [NCAP][72] int4, ring [NW][D][2592], xd [NCAP][72],
// act_s [NCAP][NW*FPW] (+ UE4M3 table with CK). Reads P.xq, writes P.act (q8_1 SITU rows of every member slot).
template <int NCAP, int NW, int FPW, int D, bool CK>
static __global__ void __launch_bounds__(NW*32) k_nvfp4mg_gu(const nvfp4moe_params P) {
    constexpr int NBK = 72, FC = NW*FPW;
    static_assert(FC % 32 == 0 && D >= 2 && NCAP >= 8, "NVFP4MG gu tile");
    extern __shared__ __align__(16) char smem_mg[];
    __shared__ uint8_t sl[NVFP4MG_MAX_TOK];
    int4  * xlo   = (int4 *) smem_mg;
    int4  * xhi   = xlo + NCAP*NBK;
    char  * ring  = (char *) (xhi + NCAP*NBK);
    float * xd    = (float *) (ring + NW*D*NVFP4MT_STEP);
    float * act_s = xd + NCAP*NBK;
    float * ue    = CK ? act_s + NCAP*FC : nullptr;

    int e;
    const int n = nvfp4mg_members(P, e, sl);
    if (!n) {
        return;  // CTA-uniform, before any barrier
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, h = lane >> 4;
    const int fl0 = warp*FPW, fb = blockIdx.x*FC + fl0;
    const char * wg = P.w_gu + e*P.gu_nb2;
    char * myring = ring + warp*D*NVFP4MT_STEP;
    const float scale = P.s_gu ? P.s_gu[e] : 1.0f;
    if constexpr (CK) {
        nvfp4moe_fill_ue4m3(ue);
    }
    const int nb_f = P.F / QK8_1;
    for (int p0 = 0; p0 < n; p0 += NCAP) {
        const int np = min(NCAP, n - p0);
#pragma unroll
        for (int s = 0; s < D - 1; ++s) {
            if (s < FPW) {
                const char * rg = wg + (int64_t) (fb + s)*P.gu_nb1;
                const char * ru = rg + (int64_t) P.F*P.gu_nb1;
                char * dst = myring + s*NVFP4MT_STEP;
                for (int c = lane; c < 2*NVFP4MT_ROW_GU/16; c += 32) {
                    const int u = c >= NVFP4MT_ROW_GU/16, cc = c - u*(NVFP4MT_ROW_GU/16);
                    nvfp4mt_cp16(dst + u*NVFP4MT_ROW_GU + cc*16, (u ? ru : rg) + cc*16);
                }
            }
            nvfp4mt_commit();
        }
        __syncthreads();  // sl written (first pass); the previous pass is done with xlo / act_s
        nvfp4mt_load_q8(xlo, xhi, xd, np, NBK, [&](const int r) { return P.xq + (sl[p0 + r] >> 3)*NBK; });
        __syncthreads();
        for (int i = 0; i < FPW; ++i) {
            nvfp4mt_wait<D - 2>();
            __syncwarp();
            {   // refill the slot of step i - 1 with step i + D - 1
                const int nn = i + D - 1;
                if (nn < FPW) {
                    const char * rg = wg + (int64_t) (fb + nn)*P.gu_nb1;
                    const char * ru = rg + (int64_t) P.F*P.gu_nb1;
                    char * dst = myring + (nn % D)*NVFP4MT_STEP;
                    for (int c = lane; c < 2*NVFP4MT_ROW_GU/16; c += 32) {
                        const int u = c >= NVFP4MT_ROW_GU/16, cc = c - u*(NVFP4MT_ROW_GU/16);
                        nvfp4mt_cp16(dst + u*NVFP4MT_ROW_GU + cc*16, (u ? ru : rg) + cc*16);
                    }
                }
                nvfp4mt_commit();
            }
            const char * row = myring + (i % D)*NVFP4MT_STEP + h*NVFP4MT_ROW_GU;
            for (int g0 = 0; g0 < np; g0 += 8) {
                const int4 * gl = xlo + g0*NBK, * gh = xhi + g0*NBK;
                const float * gd = xd + g0*NBK;
                float * ga = act_s + g0*FC;
                switch (min(8, np - g0)) {
                    case 1:  nvfp4mg_gu_step<FC, 1, CK>(P, row, gl, gh, gd, ga, scale, fl0 + i, ue); break;
                    case 2:  nvfp4mg_gu_step<FC, 2, CK>(P, row, gl, gh, gd, ga, scale, fl0 + i, ue); break;
                    case 3:  nvfp4mg_gu_step<FC, 3, CK>(P, row, gl, gh, gd, ga, scale, fl0 + i, ue); break;
                    case 4:  nvfp4mg_gu_step<FC, 4, CK>(P, row, gl, gh, gd, ga, scale, fl0 + i, ue); break;
                    case 5:  nvfp4mg_gu_step<FC, 5, CK>(P, row, gl, gh, gd, ga, scale, fl0 + i, ue); break;
                    case 6:  nvfp4mg_gu_step<FC, 6, CK>(P, row, gl, gh, gd, ga, scale, fl0 + i, ue); break;
                    case 7:  nvfp4mg_gu_step<FC, 7, CK>(P, row, gl, gh, gd, ga, scale, fl0 + i, ue); break;
                    default: nvfp4mg_gu_step<FC, 8, CK>(P, row, gl, gh, gd, ga, scale, fl0 + i, ue); break;
                }
            }
        }
        nvfp4mt_wait<0>();
        __syncthreads();
        // SITU of feature blockIdx.x*FC + f of pass row m sits at act_s[m][f]: q8_1 block c of the tile = f 32c .. 32c + 31
        for (int b = warp; b < np*(FC/32); b += NW) {
            const int m = b / (FC/32), c = b - m*(FC/32);
            const int s = sl[p0 + m];
            nvfp4moe_quant_block(act_s[m*FC + 32*c + lane], P.act + (int64_t) ((s >> 3)*P.n_used + (s & 7))*nb_f + blockIdx.x*(FC/32) + c, lane);
        }
    }
}

// grid (K/(NW*SPW*4), T*8), NW*32 threads. Dynamic shared: alo, ahi [NCAP][36] int4, ring [NW][D][2592], ad [NCAP][36]
// (+ UE4M3 table with CK). Reads P.act of the member slots, writes P.e_out.
template <int NCAP, int NW, int SPW, int D, bool CK>
static __global__ void __launch_bounds__(NW*32) k_nvfp4mg_dn(const nvfp4moe_params P) {
    constexpr int NBF = 36;
    static_assert(D >= 2 && NCAP >= 8, "NVFP4MG dn ring");
    extern __shared__ __align__(16) char smem_mg[];
    __shared__ uint8_t sl[NVFP4MG_MAX_TOK];
    int4  * alo  = (int4 *) smem_mg;
    int4  * ahi  = alo + NCAP*NBF;
    char  * ring = (char *) (ahi + NCAP*NBF);
    float * ad   = (float *) (ring + NW*D*NVFP4MT_STEP);
    float * ue   = CK ? ad + NCAP*NBF : nullptr;

    int e;
    const int n = nvfp4mg_members(P, e, sl);
    if (!n) {
        return;
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, rq = lane >> 3;
    const int r0 = (blockIdx.x*NW + warp)*SPW*4;
    const char * wd = P.w_dn + e*P.dn_nb2;
    char * myring = ring + warp*D*NVFP4MT_STEP;
    const float scale = P.s_dn ? P.s_dn[e] : 1.0f;
    if constexpr (CK) {
        nvfp4moe_fill_ue4m3(ue);
    }
    for (int p0 = 0; p0 < n; p0 += NCAP) {
        const int np = min(NCAP, n - p0);
#pragma unroll
        for (int s = 0; s < D - 1; ++s) {
            if (s < SPW) {
                const char * src = wd + (int64_t) (r0 + 4*s)*P.dn_nb1;
                char * dst = myring + s*NVFP4MT_STEP;
                for (int c = lane; c < NVFP4MT_STEP/16; c += 32) {
                    nvfp4mt_cp16(dst + c*16, src + c*16);
                }
            }
            nvfp4mt_commit();
        }
        __syncthreads();  // sl written (first pass); the previous pass is done with alo
        nvfp4mt_load_q8(alo, ahi, ad, np, NBF, [&](const int r) {
            const int s = sl[p0 + r];
            return P.act + (int64_t) ((s >> 3)*P.n_used + (s & 7))*NBF;
        });
        __syncthreads();
        for (int i = 0; i < SPW; ++i) {
            nvfp4mt_wait<D - 2>();
            __syncwarp();
            {
                const int nn = i + D - 1;
                if (nn < SPW) {
                    const char * src = wd + (int64_t) (r0 + 4*nn)*P.dn_nb1;
                    char * dst = myring + (nn % D)*NVFP4MT_STEP;
                    for (int c = lane; c < NVFP4MT_STEP/16; c += 32) {
                        nvfp4mt_cp16(dst + c*16, src + c*16);
                    }
                }
                nvfp4mt_commit();
            }
            const char * row = myring + (i % D)*NVFP4MT_STEP + rq*NVFP4MT_ROW_DN;
            const int r = r0 + 4*i + rq;
            for (int g0 = 0; g0 < np; g0 += 8) {
                const int4 * gl = alo + g0*NBF, * gh = ahi + g0*NBF;
                const float * gd = ad + g0*NBF;
                const uint8_t * gs = sl + p0 + g0;
                switch (min(8, np - g0)) {
                    case 1:  nvfp4mg_dn_step<1, CK>(P, row, gl, gh, gd, gs, scale, r, ue); break;
                    case 2:  nvfp4mg_dn_step<2, CK>(P, row, gl, gh, gd, gs, scale, r, ue); break;
                    case 3:  nvfp4mg_dn_step<3, CK>(P, row, gl, gh, gd, gs, scale, r, ue); break;
                    case 4:  nvfp4mg_dn_step<4, CK>(P, row, gl, gh, gd, gs, scale, r, ue); break;
                    case 5:  nvfp4mg_dn_step<5, CK>(P, row, gl, gh, gd, gs, scale, r, ue); break;
                    case 6:  nvfp4mg_dn_step<6, CK>(P, row, gl, gh, gd, gs, scale, r, ue); break;
                    case 7:  nvfp4mg_dn_step<7, CK>(P, row, gl, gh, gd, gs, scale, r, ue); break;
                    default: nvfp4mg_dn_step<8, CK>(P, row, gl, gh, gd, gs, scale, r, ue); break;
                }
            }
        }
        nvfp4mt_wait<0>();
        __syncthreads();  // every warp done with alo before the next pass reloads it
    }
}

template <int NCAP, int NW, int FPW, int D, bool CK>
static constexpr size_t nvfp4mg_gu_smem() {
    return (size_t) NCAP*72*32 + (size_t) NW*D*NVFP4MT_STEP + (size_t) NCAP*72*4 + (size_t) NCAP*NW*FPW*4 + (CK ? 256*4 : 0);
}
template <int NCAP, int NW, int SPW, int D, bool CK>
static constexpr size_t nvfp4mg_dn_smem() {
    return (size_t) NCAP*36*32 + (size_t) NW*D*NVFP4MT_STEP + (size_t) NCAP*36*4 + (CK ? 256*4 : 0);
}
