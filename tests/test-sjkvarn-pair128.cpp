// SJKV128 CPU gate: 128-channel K/V heads in an SJ-KVaRN 4/4 cache, stored as head pairs (KV heads 2i and 2i+1 in
// lanes [0, 128) and [128, 256) of one 256-channel head; llama_kv_cache / llm_graph_context::build_attn).
//
// 1. codec round trip: pairs of 128-wide heads (per-head scales spread 16x, a few outlier channels) are rotated per
//    half (128-point Hadamard on each head, see rot_pair) and sealed by the ggml SJKVARN_SEAL op on the CPU backend; the records must be
//    byte-identical to the scalar codec reference (ggml_sj_kvarn::seal_group) on the same rows, and the decoded,
//    un-rotated halves are each head's reconstruction. The per-head relative error is printed next to native
//    128-channel records (seal_group at D 128 on 128-point-rotated rows); gate: relative RMSE < 0.15 and at most 1.25x
//    the native record's error on every head (a 256-point rotation across the pair fails this: it mixes the heads).
// 2. attention: an SJ-KVaRN FLASH_ATTN_EXT node (CPU) over the pair cache (exact sink and ring rows around sealed
//    records) with every q head padded to its half of the pair ([q, 0] or [0, q], rotated per half; output rotated back),
//    compared on the real halves with (a) a float64 attention per 128-wide head on the dequantized rows and (b) plain
//    ggml_flash_attn_ext on the dequantized 128-wide rows; the other half of each output row must be zero-attention
//    of the other head's V and is not compared. Gates as test-sjkvarn-attn: nmse < 1e-4, max abs < 5e-2.
//
//   test-sjkvarn-pair128        runs the built-in cases
//   test-sjkvarn-pair128 --study  per-head error of the 256-point vs per-half rotation vs native records

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-sjkvarn-fp32.h"
#include "ggml-quants.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int DH = 128;  // head width
constexpr int DP = 256;  // pair width
constexpr int G  = 128;  // tokens per record
constexpr int S  = 128;  // sink

// the pair basis: each 128-wide half rotated on its own (block-diagonal 128-point Hadamard; the graph uses the signed
// 128-point ggml_turbo_wht, any orthonormal per-half transform gives the same attention and the same codec behaviour)
void rot_pair(float * row) {
    ggml_sj_kvarn::hadamard(row, DH);
    ggml_sj_kvarn::hadamard(row + DH, DH);
}

struct kv_data {
    int hkv, N;
    std::vector<float> K, V; // [N][hkv][DH], un-rotated
};

kv_data make_kv(int hkv, int N, uint32_t seed, float spread = 16.0f) {
    kv_data d { hkv, N, {}, {} };
    d.K.resize((size_t) N*hkv*DH);
    d.V.resize(d.K.size());
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int h = 0; h < hkv; ++h) {
        // per-head scale spread 16x across the heads (small heads next to large ones inside a pair), two outlier
        // K channels per head (as rope'd K usually has)
        const float lk = std::log2(spread), lv = 0.5f*std::log2(spread);
        const float sk = std::pow(2.0f, -0.5f*lk + lk*(float) ((h*5) % hkv)/(float) std::max(1, hkv - 1));
        const float sv = std::pow(2.0f, -0.5f*lv + lv*(float) ((h*3) % hkv)/(float) std::max(1, hkv - 1));
        const int o1 = (7*h + 3) % DH, o2 = (13*h + 64) % DH;
        for (int p = 0; p < N; ++p) {
            float * k = d.K.data() + ((size_t) p*hkv + h)*DH;
            float * v = d.V.data() + ((size_t) p*hkv + h)*DH;
            for (int c = 0; c < DH; ++c) {
                k[c] = sk*nd(rng)*(c == o1 || c == o2 ? 8.0f : 1.0f);
                v[c] = sv*nd(rng);
            }
        }
    }
    return d;
}

// pair row of position p, pair head i, rotated per half (rot_pair) and rounded to fp16 (the cache's stored form)
void pair_row_rot(const std::vector<float> & X, int hkv, int p, int i, ggml_fp16_t * out) {
    float row[DP];
    memcpy(row,      X.data() + ((size_t) p*hkv + 2*i    )*DH, DH*sizeof(float));
    memcpy(row + DH, X.data() + ((size_t) p*hkv + 2*i + 1)*DH, DH*sizeof(float));
    rot_pair(row);
    for (int c = 0; c < DP; ++c) {
        out[c] = ggml_fp32_to_fp16(row[c]);
    }
}

double rel_rmse(const float * a, const float * b, size_t n, size_t stride_a, size_t stride_b, int rows) {
    double se = 0.0, sb = 0.0;
    for (int r = 0; r < rows; ++r) {
        for (size_t c = 0; c < n; ++c) {
            const double x = a[r*stride_a + c], y = b[r*stride_b + c];
            se += (x - y)*(x - y);
            sb += y*y;
        }
    }
    return sb > 0 ? std::sqrt(se/sb) : std::sqrt(se);
}

// 1. codec round trip
int run_codec(int hkv, int n_groups, uint32_t seed) {
    const int P = hkv/2;
    const int N = n_groups*G;
    const kv_data d = make_kv(hkv, N, seed);
    const ggml_sj_kvarn::layout lp = ggml_sj_kvarn::make_layout(DP, G, 4, 4);
    const ggml_sj_kvarn::layout ln = ggml_sj_kvarn::make_layout(DH, G, 4, 4);

    // rotated pair rows [N][P][DP] fp16, the SJKVARN_SEAL input layout (row = token, all heads concatenated)
    std::vector<ggml_fp16_t> Kp((size_t) N*P*DP), Vp(Kp.size());
    for (int p = 0; p < N; ++p) {
        for (int i = 0; i < P; ++i) {
            pair_row_rot(d.K, hkv, p, i, Kp.data() + ((size_t) p*P + i)*DP);
            pair_row_rot(d.V, hkv, p, i, Vp.data() + ((size_t) p*P + i)*DP);
        }
    }
    // reference records, ordered (group, head)
    std::vector<uint8_t> ref((size_t) lp.bytes*P*n_groups);
    for (int g = 0; g < n_groups; ++g) {
        for (int i = 0; i < P; ++i) {
            const size_t base = ((size_t) g*G*P + i)*DP;
            ggml_sj_kvarn::seal_group_op(Kp.data() + base, Vp.data() + base, (size_t) P*DP, lp, 16, ref.data() + ((size_t) g*P + i)*lp.bytes);
        }
    }
    // the ggml op on the CPU backend
    const size_t mem = 8*ggml_tensor_overhead() + ggml_graph_overhead() + 2*Kp.size()*2 + ref.size() + 16*1024*1024;
    ggml_init_params ip = { mem, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * k = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, (int64_t) P*DP, N);
    ggml_tensor * v = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, (int64_t) P*DP, N);
    memcpy(k->data, Kp.data(), ggml_nbytes(k));
    memcpy(v->data, Vp.data(), ggml_nbytes(v));
    ggml_tensor * dst = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) ref.size());
    memset(dst->data, 0, ggml_nbytes(dst));
    ggml_tensor * sealed = ggml_sj_kvarn_seal(ctx, dst, k, v, DP, G, 4, 4, 16);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, sealed);
    ggml_graph_compute_with_ctx(ctx, gf, 4);
    const bool bytes_ok = memcmp(dst->data, ref.data(), ref.size()) == 0;
    ggml_free(ctx);

    // decode the pair records, rotate back, split into heads; native 128 records for comparison
    std::vector<float> Kr((size_t) N*hkv*DH), Vr(Kr.size()), Kn(Kr.size()), Vn(Kr.size());
    float row[DP];
    for (int g = 0; g < n_groups; ++g) {
        for (int i = 0; i < P; ++i) {
            const uint8_t * rec = ref.data() + ((size_t) g*P + i)*lp.bytes;
            for (int t = 0; t < G; ++t) {
                const int p = g*G + t;
                ggml_sj_kvarn::decode_k_row(rec, lp, t, row);
                rot_pair(row);
                memcpy(Kr.data() + ((size_t) p*hkv + 2*i)*DH, row, DP*sizeof(float)); // heads 2i, 2i+1 adjacent
                ggml_sj_kvarn::decode_v_row(rec, lp, t, row);
                rot_pair(row);
                memcpy(Vr.data() + ((size_t) p*hkv + 2*i)*DH, row, DP*sizeof(float));
            }
        }
        for (int h = 0; h < hkv; ++h) {
            std::vector<ggml_fp16_t> kh((size_t) G*DH), vh((size_t) G*DH);
            for (int t = 0; t < G; ++t) {
                float a[DH], b[DH];
                memcpy(a, d.K.data() + ((size_t) (g*G + t)*hkv + h)*DH, sizeof(a));
                memcpy(b, d.V.data() + ((size_t) (g*G + t)*hkv + h)*DH, sizeof(b));
                ggml_sj_kvarn::hadamard(a, DH);
                ggml_sj_kvarn::hadamard(b, DH);
                for (int c = 0; c < DH; ++c) {
                    kh[(size_t) t*DH + c] = ggml_fp32_to_fp16(a[c]);
                    vh[(size_t) t*DH + c] = ggml_fp32_to_fp16(b[c]);
                }
            }
            std::vector<uint8_t> rec(ln.bytes);
            ggml_sj_kvarn::seal_group_op(kh.data(), vh.data(), DH, ln, 16, rec.data());
            for (int t = 0; t < G; ++t) {
                const int p = g*G + t;
                ggml_sj_kvarn::decode_k_row(rec.data(), ln, t, row);
                ggml_sj_kvarn::hadamard(row, DH);
                memcpy(Kn.data() + ((size_t) p*hkv + h)*DH, row, DH*sizeof(float));
                ggml_sj_kvarn::decode_v_row(rec.data(), ln, t, row);
                ggml_sj_kvarn::hadamard(row, DH);
                memcpy(Vn.data() + ((size_t) p*hkv + h)*DH, row, DH*sizeof(float));
            }
        }
    }
    double worst = 0.0, worst_ratio = 0.0;
    printf("  codec hkv=%d groups=%d: records %s (pair %zu B vs 2 x native %zu B)\n", hkv, n_groups,
           bytes_ok ? "byte-identical OK" : "DIFFER FAIL", lp.bytes, ln.bytes);
    for (int h = 0; h < hkv; ++h) {
        const size_t off = (size_t) h*DH, st = (size_t) hkv*DH;
        const double kp = rel_rmse(Kr.data() + off, d.K.data() + off, DH, st, st, N);
        const double vp = rel_rmse(Vr.data() + off, d.V.data() + off, DH, st, st, N);
        const double kn = rel_rmse(Kn.data() + off, d.K.data() + off, DH, st, st, N);
        const double vn = rel_rmse(Vn.data() + off, d.V.data() + off, DH, st, st, N);
        worst = std::max(worst, std::max(kp, vp));
        worst_ratio = std::max(worst_ratio, std::max(kp/std::max(kn, 1e-12), vp/std::max(vn, 1e-12)));
        printf("    head %2d: K rel RMSE pair %.4f native %.4f (x%.2f) | V pair %.4f native %.4f (x%.2f)\n",
               h, kp, kn, kp/std::max(kn, 1e-12), vp, vn, vp/std::max(vn, 1e-12));
    }
    const bool ok = bytes_ok && worst < 0.15 && worst_ratio < 1.25;
    printf("  codec hkv=%d: worst pair rel RMSE %.4f, worst pair/native %.2fx %s\n", hkv, worst, worst_ratio, ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}

// 2. attention over the pair cache
int run_attn(int nh, int hkv, int n_q, int n_groups, int cap, ggml_type staging, uint32_t seed) {
    GGML_ASSERT(hkv % 2 == 0 && nh % hkv == 0 && cap % 128 == 0);
    const int P = hkv/2, g = nh/hkv;
    const int B = S + n_groups*G;
    const int N = B + std::min(cap, 100 + n_q);
    const int qpos0 = N - n_q;
    const int n_kv_pad = (N + 255)/256*256;
    const int n_q_pad = (n_q + 63)/64*64;
    const kv_data d = make_kv(hkv, N, seed);
    const ggml_sj_kvarn::layout l = ggml_sj_kvarn::make_layout(DP, G, 4, 4);

    // stored rows (rotated pair rows; the sealed span replaced by its decoded values; ring rows through the staging type)
    std::vector<float> Ks((size_t) N*P*DP), Vs(Ks.size()); // rotated basis, what attention sees
    std::vector<ggml_fp16_t> rk(DP), rv(DP);
    std::vector<uint8_t> body((size_t) l.bytes*P*n_groups);
    {
        std::vector<ggml_fp16_t> Kp((size_t) N*P*DP), Vp(Kp.size());
        for (int p = 0; p < N; ++p) {
            for (int i = 0; i < P; ++i) {
                pair_row_rot(d.K, hkv, p, i, Kp.data() + ((size_t) p*P + i)*DP);
                pair_row_rot(d.V, hkv, p, i, Vp.data() + ((size_t) p*P + i)*DP);
            }
        }
        for (int gi = 0; gi < n_groups; ++gi) {
            for (int i = 0; i < P; ++i) {
                const size_t base = ((size_t) (S + gi*G)*P + i)*DP;
                ggml_sj_kvarn::seal_group_op(Kp.data() + base, Vp.data() + base, (size_t) P*DP, l, 16,
                        body.data() + ((size_t) gi*P + i)*l.bytes);
            }
        }
        float tmp[DP];
        for (int p = 0; p < N; ++p) {
            for (int i = 0; i < P; ++i) {
                float * ks = Ks.data() + ((size_t) p*P + i)*DP;
                float * vs = Vs.data() + ((size_t) p*P + i)*DP;
                if (p >= S && p < B) {
                    const uint8_t * rec = body.data() + ((size_t) ((p - S)/G)*P + i)*l.bytes;
                    ggml_sj_kvarn::decode_k_row(rec, l, (p - S) % G, ks);
                    ggml_sj_kvarn::decode_v_row(rec, l, (p - S) % G, vs);
                    continue;
                }
                const ggml_fp16_t * kp = Kp.data() + ((size_t) p*P + i)*DP;
                const ggml_fp16_t * vp = Vp.data() + ((size_t) p*P + i)*DP;
                if (staging == GGML_TYPE_TQ6_0) {
                    std::vector<block_tq6_0> blk(DP/QK_TQ6 + 1);
                    ggml_fp16_to_fp32_row(kp, tmp, DP);
                    quantize_row_tq6_0_rotated_ref(tmp, blk.data(), DP);
                    dequantize_row_tq6_0(blk.data(), ks, DP);
                    ggml_fp16_to_fp32_row(vp, tmp, DP);
                    quantize_row_tq6_0_rotated_ref(tmp, blk.data(), DP);
                    dequantize_row_tq6_0(blk.data(), vs, DP);
                } else {
                    ggml_fp16_to_fp32_row(kp, ks, DP);
                    ggml_fp16_to_fp32_row(vp, vs, DP);
                }
            }
        }
    }

    const size_t mem = 64*ggml_tensor_overhead() + ggml_graph_overhead() + (size_t) 4*DP*n_q*nh*4 +
            (size_t) 4*DP*(S + cap + 64)*P*4 + (size_t) 4*DH*n_kv_pad*hkv*4 + (size_t) n_kv_pad*n_q_pad*2 + body.size() + 64*1024*1024;
    ggml_init_params ip = { mem, nullptr, false };
    ggml_context * ctx = ggml_init(ip);

    // Q: 128-wide heads, then the packed + rotated form the SJ node takes
    std::mt19937 rng(seed + 17);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> Q((size_t) n_q*nh*DH);
    for (auto & x : Q) x = nd(rng);
    ggml_tensor * qp = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, DP, n_q, nh, 1);
    for (int j = 0; j < n_q; ++j) {
        for (int h = 0; h < nh; ++h) {
            float * dst = (float *) ((char *) qp->data + j*qp->nb[1] + h*qp->nb[2]);
            memset(dst, 0, DP*sizeof(float));
            const int half = (h % (2*g)) >= g ? 1 : 0; // ggml_inksj_half(h, 2g)
            memcpy(dst + half*DH, Q.data() + ((size_t) j*nh + h)*DH, DH*sizeof(float));
            rot_pair(dst);
        }
    }
    // SJ cache: ring [DP, S+cap, P] of the staging type, body records, descriptor
    ggml_tensor * kr = ggml_new_tensor_4d(ctx, staging, DP, S + cap, P, 1);
    ggml_tensor * vr = ggml_new_tensor_4d(ctx, staging, DP, S + cap, P, 1);
    {
        std::vector<float> sentinel((size_t) DP*(S + cap)*P, 7.0f);
        ggml_quantize_chunk(staging, sentinel.data(), kr->data, 0, (int64_t) (S + cap)*P, DP, nullptr);
        memcpy(vr->data, kr->data, ggml_nbytes(kr));
    }
    for (int p = 0; p < N; ++p) {
        if (p >= S && p < B) continue;
        const int row = p < S ? p : S + (p - S) % cap;
        for (int i = 0; i < P; ++i) {
            for (int side = 0; side < 2; ++side) {
                const std::vector<float> & X = side ? d.V : d.K;
                ggml_tensor * ring = side ? vr : kr;
                pair_row_rot(X, hkv, p, i, rk.data());
                void * dstp = (char *) ring->data + row*ring->nb[1] + i*ring->nb[2];
                if (staging == GGML_TYPE_TQ6_0) {
                    float tmp[DP];
                    ggml_fp16_to_fp32_row(rk.data(), tmp, DP);
                    quantize_row_tq6_0_rotated_ref(tmp, (block_tq6_0 *) dstp, DP);
                } else {
                    memcpy(dstp, rk.data(), DP*2);
                }
            }
        }
    }
    ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv_pad, n_q_pad, 1, 1);
    for (int j = 0; j < n_q_pad; ++j) for (int p = 0; p < n_kv_pad; ++p) {
        const bool vis = j < n_q ? (p <= qpos0 + j && p < N) : (p < N);
        ((ggml_fp16_t *) m->data)[(size_t) j*n_kv_pad + p] = ggml_fp32_to_fp16(vis ? 0.0f : -INFINITY);
    }
    ggml_tensor * bt = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) std::max<size_t>(body.size(), 1));
    memcpy(bt->data, body.data(), body.size());
    ggml_tensor * desc = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, GGML_SJKVARN_DESC_N_ENTRIES);
    {
        int32_t * dd = (int32_t *) desc->data;
        memset(dd, 0, GGML_SJKVARN_DESC_N_ENTRIES*4);
        dd[GGML_SJKVARN_DESC_S] = S; dd[GGML_SJKVARN_DESC_CAP] = cap; dd[GGML_SJKVARN_DESC_B] = B; dd[GGML_SJKVARN_DESC_N] = N;
        dd[GGML_SJKVARN_DESC_QPOS0] = qpos0; dd[GGML_SJKVARN_DESC_G] = G; dd[GGML_SJKVARN_DESC_D] = DP;
        dd[GGML_SJKVARN_DESC_RECBYTES] = (int32_t) l.bytes; dd[GGML_SJKVARN_DESC_HKV] = P; dd[GGML_SJKVARN_DESC_B_OLD] = B;
        dd[GGML_SJKVARN_DESC_TYPE_K] = staging; dd[GGML_SJKVARN_DESC_TYPE_V] = staging;
    }
    const float scale = 1.0f/sqrtf((float) DH); // the model's 128-wide scale
    ggml_tensor * out = ggml_flash_attn_ext(ctx, qp, kr, vr, m, scale, 0.0f, 0.0f);
    ggml_flash_attn_ext_set_sj_kvarn(out, bt, desc, 4, 4, n_kv_pad);
    ggml_prec_set_acc(out, GGML_PREC_F32);

    // (b) plain FA on the dequantized 128-wide rows (un-rotated), 128-wide Q
    ggml_tensor * q1 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, DH, n_q, nh, 1);
    ggml_tensor * k1 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, DH, n_kv_pad, hkv, 1);
    ggml_tensor * v1 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, DH, n_kv_pad, hkv, 1);
    memset(k1->data, 0, ggml_nbytes(k1));
    memset(v1->data, 0, ggml_nbytes(v1));
    std::vector<double> Ku((size_t) N*hkv*DH), Vu(Ku.size()); // un-rotated stored values
    for (int p = 0; p < N; ++p) {
        for (int i = 0; i < P; ++i) {
            float a[DP], b[DP];
            memcpy(a, Ks.data() + ((size_t) p*P + i)*DP, sizeof(a));
            memcpy(b, Vs.data() + ((size_t) p*P + i)*DP, sizeof(b));
            rot_pair(a);
            rot_pair(b);
            for (int half = 0; half < 2; ++half) {
                const int h = 2*i + half;
                float * kd = (float *) ((char *) k1->data + p*k1->nb[1] + h*k1->nb[2]);
                float * vd = (float *) ((char *) v1->data + p*v1->nb[1] + h*v1->nb[2]);
                for (int c = 0; c < DH; ++c) {
                    kd[c] = a[half*DH + c];
                    vd[c] = b[half*DH + c];
                    Ku[((size_t) p*hkv + h)*DH + c] = a[half*DH + c];
                    Vu[((size_t) p*hkv + h)*DH + c] = b[half*DH + c];
                }
            }
        }
    }
    for (int j = 0; j < n_q; ++j) for (int h = 0; h < nh; ++h) {
        memcpy((char *) q1->data + j*q1->nb[1] + h*q1->nb[2], Q.data() + ((size_t) j*nh + h)*DH, DH*sizeof(float));
    }
    ggml_tensor * ref1 = ggml_flash_attn_ext(ctx, q1, k1, v1, m, scale, 0.0f, 0.0f);
    ggml_prec_set_acc(ref1, GGML_PREC_F32);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_build_forward_expand(gf, ref1);
    ggml_graph_compute_with_ctx(ctx, gf, 4);

    // out is [DP, nh, n_q] in the rotated basis: rotate back, take the real half
    double se_a = 0, sb_a = 0, max_a = 0, se_b = 0, sb_b = 0, max_b = 0;
    for (int j = 0; j < n_q; ++j) {
        for (int h = 0; h < nh; ++h) {
            float o[DP];
            memcpy(o, (const float *) out->data + ((size_t) j*nh + h)*DP, sizeof(o));
            rot_pair(o);
            const int half = (h % (2*g)) >= g ? 1 : 0;
            const int hk = h/g;
            // (a) float64 attention of the 128-wide head
            std::vector<double> sc(N);
            double mx = -INFINITY;
            const float * q = Q.data() + ((size_t) j*nh + h)*DH;
            for (int p = 0; p <= qpos0 + j; ++p) {
                double s = 0;
                for (int c = 0; c < DH; ++c) s += (double) q[c]*Ku[((size_t) p*hkv + hk)*DH + c];
                sc[p] = s*scale;
                mx = std::max(mx, sc[p]);
            }
            double den = 0;
            for (int p = 0; p <= qpos0 + j; ++p) { sc[p] = std::exp(sc[p] - mx); den += sc[p]; }
            const float * r1 = (const float *) ref1->data + ((size_t) j*nh + h)*DH;
            for (int c = 0; c < DH; ++c) {
                double y = 0;
                for (int p = 0; p <= qpos0 + j; ++p) y += sc[p]*Vu[((size_t) p*hkv + hk)*DH + c];
                y /= den;
                const double x = o[half*DH + c];
                se_a += (x - y)*(x - y); sb_a += y*y; max_a = std::max(max_a, std::fabs(x - y));
                se_b += (x - r1[c])*(x - r1[c]); sb_b += (double) r1[c]*r1[c]; max_b = std::max(max_b, std::fabs(x - (double) r1[c]));
            }
        }
    }
    const double nmse_a = sb_a > 0 ? se_a/sb_a : se_a, nmse_b = sb_b > 0 ? se_b/sb_b : se_b;
    const bool ok = nmse_a < 1e-4 && max_a < 5e-2 && nmse_b < 1e-4 && max_b < 5e-2;
    printf("  attn %s nh=%d hkv=%d (pairs %d, packed GQA %d) n_q=%d N=%d B=%d: vs float64 nmse=%.3e maxabs=%.3e | vs plain FA 128 nmse=%.3e maxabs=%.3e %s\n",
           ggml_type_name(staging), nh, hkv, P, 2*g, n_q, N, B, nmse_a, max_a, nmse_b, max_b, ok ? "OK" : "FAIL");
    ggml_free(ctx);
    return ok ? 0 : 1;
}

// study mode (--study): per-head K/V relative error of three layouts on the same data, for several per-head scale
// spreads: pair rows rotated with H_256 (mixes the two heads), pair rows rotated per half with H_128 (block-diagonal:
// each rotated channel stays in one head), and native 128-channel records
void study(int hkv, float spread, uint32_t seed) {
    const int P = hkv/2, n_groups = 4, N = n_groups*G;
    const kv_data d = make_kv(hkv, N, seed, spread);
    const ggml_sj_kvarn::layout lp = ggml_sj_kvarn::make_layout(DP, G, 4, 4);
    const ggml_sj_kvarn::layout ln = ggml_sj_kvarn::make_layout(DH, G, 4, 4);
    double sum[3][2] = {}, worst[3][2] = {};
    for (int g = 0; g < n_groups; ++g) {
        for (int i = 0; i < P; ++i) {
            for (int mode = 0; mode < 2; ++mode) { // 0 = H_256, 1 = block-diagonal H_128
                std::vector<ggml_fp16_t> kh((size_t) G*DP), vh((size_t) G*DP);
                for (int t = 0; t < G; ++t) {
                    for (int side = 0; side < 2; ++side) {
                        const std::vector<float> & X = side ? d.V : d.K;
                        float row[DP];
                        memcpy(row,      X.data() + ((size_t) (g*G + t)*hkv + 2*i    )*DH, DH*sizeof(float));
                        memcpy(row + DH, X.data() + ((size_t) (g*G + t)*hkv + 2*i + 1)*DH, DH*sizeof(float));
                        if (mode == 0) { ggml_sj_kvarn::hadamard(row, DP); } else { ggml_sj_kvarn::hadamard(row, DH); ggml_sj_kvarn::hadamard(row + DH, DH); }
                        for (int c = 0; c < DP; ++c) { (side ? vh : kh)[(size_t) t*DP + c] = ggml_fp32_to_fp16(row[c]); }
                    }
                }
                std::vector<uint8_t> rec(lp.bytes);
                ggml_sj_kvarn::seal_group_op(kh.data(), vh.data(), DP, lp, 16, rec.data());
                for (int side = 0; side < 2; ++side) {
                    for (int half = 0; half < 2; ++half) {
                        const int h = 2*i + half;
                        double se = 0, sb = 0;
                        for (int t = 0; t < G; ++t) {
                            float row[DP];
                            if (side) { ggml_sj_kvarn::decode_v_row(rec.data(), lp, t, row); } else { ggml_sj_kvarn::decode_k_row(rec.data(), lp, t, row); }
                            if (mode == 0) { ggml_sj_kvarn::hadamard(row, DP); } else { ggml_sj_kvarn::hadamard(row, DH); ggml_sj_kvarn::hadamard(row + DH, DH); }
                            const float * x = (side ? d.V : d.K).data() + ((size_t) (g*G + t)*hkv + h)*DH;
                            for (int c = 0; c < DH; ++c) { const double e = row[half*DH + c] - x[c]; se += e*e; sb += (double) x[c]*x[c]; }
                        }
                        const double r = std::sqrt(se/sb);
                        sum[mode][side] += r; worst[mode][side] = std::max(worst[mode][side], r);
                    }
                }
            }
        }
        for (int h = 0; h < hkv; ++h) {
            std::vector<ggml_fp16_t> kh((size_t) G*DH), vh((size_t) G*DH);
            for (int t = 0; t < G; ++t) {
                float a[DH], b[DH];
                memcpy(a, d.K.data() + ((size_t) (g*G + t)*hkv + h)*DH, sizeof(a));
                memcpy(b, d.V.data() + ((size_t) (g*G + t)*hkv + h)*DH, sizeof(b));
                ggml_sj_kvarn::hadamard(a, DH); ggml_sj_kvarn::hadamard(b, DH);
                for (int c = 0; c < DH; ++c) { kh[(size_t) t*DH + c] = ggml_fp32_to_fp16(a[c]); vh[(size_t) t*DH + c] = ggml_fp32_to_fp16(b[c]); }
            }
            std::vector<uint8_t> rec(ln.bytes);
            ggml_sj_kvarn::seal_group_op(kh.data(), vh.data(), DH, ln, 16, rec.data());
            for (int side = 0; side < 2; ++side) {
                double se = 0, sb = 0;
                for (int t = 0; t < G; ++t) {
                    float row[DH];
                    if (side) { ggml_sj_kvarn::decode_v_row(rec.data(), ln, t, row); } else { ggml_sj_kvarn::decode_k_row(rec.data(), ln, t, row); }
                    ggml_sj_kvarn::hadamard(row, DH);
                    const float * x = (side ? d.V : d.K).data() + ((size_t) (g*G + t)*hkv + h)*DH;
                    for (int c = 0; c < DH; ++c) { const double e = row[c] - x[c]; se += e*e; sb += (double) x[c]*x[c]; }
                }
                const double r = std::sqrt(se/sb);
                sum[2][side] += r; worst[2][side] = std::max(worst[2][side], r);
            }
        }
    }
    const double n = (double) n_groups*hkv;
    printf("  study hkv=%d spread=%5.1fx | K rel RMSE mean/worst: H256 pair %.4f/%.4f  blockdiag pair %.4f/%.4f  native %.4f/%.4f"
           " | V: H256 %.4f/%.4f  blockdiag %.4f/%.4f  native %.4f/%.4f\n", hkv, spread,
           sum[0][0]/n, worst[0][0], sum[1][0]/n, worst[1][0], sum[2][0]/n, worst[2][0],
           sum[0][1]/n, worst[0][1], sum[1][1]/n, worst[1][1], sum[2][1]/n, worst[2][1]);
}

} // namespace

int main(int argc, char ** argv) {
    ggml_cpu_init();
    if (argc > 1 && strcmp(argv[1], "--study") == 0) {
        for (float spread : { 1.0f, 2.0f, 4.0f, 8.0f, 16.0f }) {
            study(8, spread, 7);
        }
        return 0;
    }
    int fails = 0;
    printf("SJKV128 codec round trip (pair records vs scalar codec reference):\n");
    fails += run_codec(8, 2, 1);
    fails += run_codec(4, 2, 2);
    printf("SJKV128 attention over head pairs (CPU SJ-KVaRN node vs dequantized 128-wide reference):\n");
    struct c { int nh, hkv; } shapes[] = { { 48, 8 }, { 32, 4 }, { 32, 2 }, { 24, 8 }, { 16, 2 } }; // GQA 6 (Nanbeige), 8 (Mellum), 16 (Muse Glimmer 1.5), 3, 8
    for (const auto & s : shapes) {
        for (int n_q : { 1, 7, 64 }) {
            fails += run_attn(s.nh, s.hkv, n_q, 2, 256, GGML_TYPE_F16, 100 + n_q);
        }
        fails += run_attn(s.nh, s.hkv, 4, 2, 256, GGML_TYPE_TQ6_0, 300);
    }
    printf("%s (%d failures)\n", fails == 0 ? "PASS" : "FAIL", fails);
    return fails == 0 ? 0 : 1;
}
