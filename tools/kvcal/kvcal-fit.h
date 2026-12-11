#pragma once

// fork (KVCAL): offline fitter for SJ-KVaRN K/V transform files (SJWU, read by --sjkvarn-transform).
//
// Per layer and KV head the runtime applies dense D x D matrices in place of the SJ-KVaRN Hadamard H:
//   q' = AQ q, k' = AK k, v' = AV v (these are cached and quantized), o = AO o', with AQ^T AK = I and AO AV = I.
// Error model (matches the codec: per-channel scales on both K and V tiles after variance balancing, so each
// transformed channel's quantization error scales with that channel's spread, and a channel-constant K error is a
// per-query constant score shift that softmax ignores):
//   score error   E_K = sum_i (AK C AK^T)_ii (AQ Sq AQ^T)_ii   C = centred K covariance, Sq = E[q q^T]
//   output error  E_V = sum_i (AV Sv AV^T)_ii (AO^T AO)_ii      Sv = E[v v^T] (uncentred: the V tile has no channel zero)
// Minimiser: with P = C^1/2 Sq C^1/2, AK = H P^1/4 C^-1/2 makes both transformed matrices equal to H P^1/2 H, whose
// diagonal the Hadamard flattens, giving E_K = tr(P^1/2)^2 / D (the Cauchy-Schwarz floor). Hadamard alone gives
// sum_i (H C H)_ii (H Sq H)_ii. V is the same with Sq = I: AV = H Sv^-1/4. Identity statistics give back exactly H,
// i.e. the built-in transform. A ridge (fraction of the mean eigenvalue) on every matrix keeps A well conditioned.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace kvcal {

// running sums for one (layer, KV head)
struct head_stats {
    double n_k = 0, n_q = 0, n_v = 0;   // vectors accumulated
    std::vector<double> sk, skk, sqq, svv; // sum k [D], sum k k^T, sum q q^T, sum v v^T [D*D]
    void init(int D) { sk.assign(D, 0.0); skk.assign((size_t) D*D, 0.0); sqq = skk; svv = skk; }
};

// S[i][j] += sum_r x_r[i] x_r[j] for rows r of X (n rows, row stride ld floats, D columns); upper triangle only,
// rows i with i % nth == ith (so threads can split one matrix). Call sym_fill() once after the last accumulation.
inline void accum_xxt(double * S, const float * X, int64_t n, int64_t ld, int D, int ith = 0, int nth = 1) {
    std::vector<float> acc(D);
    for (int i = ith; i < D; i += nth) {
        std::fill(acc.begin() + i, acc.end(), 0.0f);
        for (int64_t r = 0; r < n; ++r) {
            const float * x = X + r*ld;
            const float xi = x[i];
            for (int j = i; j < D; ++j) { acc[j] += xi*x[j]; }
        }
        for (int j = i; j < D; ++j) { S[(size_t) i*D + j] += acc[j]; }
    }
}

inline void sym_fill(std::vector<double> & S, int D) {
    for (int i = 0; i < D; ++i) for (int j = 0; j < i; ++j) { S[(size_t) i*D + j] = S[(size_t) j*D + i]; }
}

// cyclic Jacobi eigen decomposition of a symmetric D x D matrix (A is destroyed): A = V diag(w) V^T, V columns
inline void eig_sym(std::vector<double> A, int D, std::vector<double> & V, std::vector<double> & w) {
    V.assign((size_t) D*D, 0.0);
    for (int i = 0; i < D; ++i) { V[(size_t) i*D + i] = 1.0; }
    for (int sweep = 0; sweep < 60; ++sweep) {
        double off = 0.0, tot = 0.0;
        for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) {
            const double a = A[(size_t) i*D + j]*A[(size_t) i*D + j];
            tot += a; if (i != j) { off += a; }
        }
        if (off <= 1e-26*tot) { break; }
        for (int p = 0; p < D - 1; ++p) for (int q = p + 1; q < D; ++q) {
            const double apq = A[(size_t) p*D + q];
            if (apq == 0.0) { continue; }
            const double app = A[(size_t) p*D + p], aqq = A[(size_t) q*D + q];
            const double th = (aqq - app)/(2.0*apq);
            const double t  = (th >= 0 ? 1.0 : -1.0)/(std::fabs(th) + std::sqrt(th*th + 1.0));
            const double c = 1.0/std::sqrt(t*t + 1.0), s = t*c;
            for (int k = 0; k < D; ++k) { // A <- A J (columns p, q)
                const double akp = A[(size_t) k*D + p], akq = A[(size_t) k*D + q];
                A[(size_t) k*D + p] = c*akp - s*akq;
                A[(size_t) k*D + q] = s*akp + c*akq;
            }
            for (int k = 0; k < D; ++k) { // A <- J^T A (rows p, q)
                const double apk = A[(size_t) p*D + k], aqk = A[(size_t) q*D + k];
                A[(size_t) p*D + k] = c*apk - s*aqk;
                A[(size_t) q*D + k] = s*apk + c*aqk;
            }
            for (int k = 0; k < D; ++k) {
                const double vkp = V[(size_t) k*D + p], vkq = V[(size_t) k*D + q];
                V[(size_t) k*D + p] = c*vkp - s*vkq;
                V[(size_t) k*D + q] = s*vkp + c*vkq;
            }
        }
    }
    w.resize(D);
    for (int i = 0; i < D; ++i) { w[i] = A[(size_t) i*D + i]; }
}

// M^p for symmetric positive semi-definite M (eigenvalues floored at 1e-10 of the largest)
inline std::vector<double> sym_pow(const std::vector<double> & V, const std::vector<double> & w, int D, double p) {
    const double wmax = std::max(*std::max_element(w.begin(), w.end()), 1e-300);
    std::vector<double> f(D), R((size_t) D*D, 0.0);
    for (int k = 0; k < D; ++k) { f[k] = std::pow(std::max(w[k], 1e-10*wmax), p); }
    for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) {
        double s = 0.0;
        for (int k = 0; k < D; ++k) { s += V[(size_t) i*D + k]*f[k]*V[(size_t) j*D + k]; }
        R[(size_t) i*D + j] = s;
    }
    return R;
}

inline std::vector<double> matmul(const std::vector<double> & A, const std::vector<double> & B, int D) {
    std::vector<double> C((size_t) D*D, 0.0);
    for (int i = 0; i < D; ++i) for (int k = 0; k < D; ++k) {
        const double a = A[(size_t) i*D + k];
        for (int j = 0; j < D; ++j) { C[(size_t) i*D + j] += a*B[(size_t) k*D + j]; }
    }
    return C;
}

inline std::vector<double> transpose(const std::vector<double> & A, int D) {
    std::vector<double> T((size_t) D*D);
    for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) { T[(size_t) j*D + i] = A[(size_t) i*D + j]; }
    return T;
}

// orthonormal Sylvester Hadamard (the SJ-KVaRN group-256 rotation: no sign vectors), symmetric and its own inverse
inline std::vector<double> hadamard(int D) {
    std::vector<double> H((size_t) D*D);
    const double s = 1.0/std::sqrt((double) D);
    for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) {
        int par = 0; for (unsigned b = (unsigned) (i & j); b; b &= b - 1) { par ^= 1; } // parity of i & j (portable)
        H[(size_t) i*D + j] = par ? -s : s;
    }
    return H;
}

inline double trace(const std::vector<double> & A, int D) { double t = 0; for (int i = 0; i < D; ++i) t += A[(size_t) i*D + i]; return t; }

// M + ridge * tr(M)/D * I
inline std::vector<double> ridged(std::vector<double> M, int D, double ridge) {
    const double add = ridge*std::max(trace(M, D), 0.0)/D + 1e-30;
    for (int i = 0; i < D; ++i) { M[(size_t) i*D + i] += add; }
    return M;
}

// sum_i (A X A^T)_ii (B Y B^T)_ii: the model error of a transform pair
inline double model_error(const std::vector<double> & A, const std::vector<double> & X, const std::vector<double> & B, const std::vector<double> & Y, int D) {
    const auto AX = matmul(A, X, D), BY = matmul(B, Y, D);
    double e = 0.0;
    for (int i = 0; i < D; ++i) {
        double a = 0.0, b = 0.0;
        for (int k = 0; k < D; ++k) { a += AX[(size_t) i*D + k]*A[(size_t) i*D + k]; b += BY[(size_t) i*D + k]*B[(size_t) i*D + k]; }
        e += a*b;
    }
    return e;
}

constexpr double min_ridge = 1e-4; // below this rounding leaves C indefinite and A blows up (review 12-11)

struct fit_opts {
    double ridge = 0.05;  // fraction of the mean eigenvalue added to every matrix (at least min_ridge)
    bool   fit_k = true;  // false: AK = AQ = H
    bool   fit_v = true;  // false: AV = AO = H
};

struct head_fit {
    std::vector<double> aq, ak, av, ao; // D*D row-major, y = A x
    double ek_had = 0, ek_fit = 0, ev_had = 0, ev_fit = 0; // model errors on the statistics (min_ridge only)
};

inline head_fit fit_head(const head_stats & st, int D, const fit_opts & o) {
    const auto H = hadamard(D);
    std::vector<double> I((size_t) D*D, 0.0);
    for (int i = 0; i < D; ++i) { I[(size_t) i*D + i] = 1.0; }
    head_fit r;
    r.aq = r.ak = r.av = r.ao = H;
    const double ridge = std::max(o.ridge, min_ridge);

    // statistics: centred K covariance, E[q q^T], E[v v^T]
    std::vector<double> C((size_t) D*D), Sq((size_t) D*D), Sv((size_t) D*D);
    const double nk = std::max(st.n_k, 1.0), nq = std::max(st.n_q, 1.0), nv = std::max(st.n_v, 1.0);
    for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) {
        const size_t ij = (size_t) i*D + j;
        C[ij]  = st.skk[ij]/nk - (st.sk[i]/nk)*(st.sk[j]/nk);
        Sq[ij] = st.sqq[ij]/nq;
        Sv[ij] = st.svv[ij]/nv;
    }

    std::vector<double> V, w;
    if (o.fit_k && st.n_k > 0 && st.n_q > 0) {
        const auto Cr = ridged(C, D, ridge);
        eig_sym(Cr, D, V, w);
        const auto Ch = sym_pow(V, w, D, 0.5), Cmh = sym_pow(V, w, D, -0.5);
        const auto P = matmul(matmul(Ch, ridged(Sq, D, ridge), D), Ch, D);
        eig_sym(P, D, V, w);
        auto ak = matmul(matmul(H, sym_pow(V, w, D, 0.25), D), Cmh, D);
        auto aq = matmul(matmul(H, sym_pow(V, w, D, -0.25), D), Ch, D);
        // keep the transformed K energy equal to the Hadamard's (fp16 range of the cache input)
        const double c = std::sqrt(trace(Cr, D)/trace(matmul(matmul(ak, Cr, D), transpose(ak, D), D), D)); // Cr: positive definite
        for (auto & x : ak) { x *= c; }
        for (auto & x : aq) { x /= c; }
        r.ak = ak; r.aq = aq;
    }
    if (o.fit_v && st.n_v > 0) {
        const auto Svr = ridged(Sv, D, ridge);
        eig_sym(Svr, D, V, w);
        auto av = matmul(H, sym_pow(V, w, D, -0.25), D);
        auto ao = matmul(sym_pow(V, w, D, 0.25), H, D);
        const double c = std::sqrt(trace(Svr, D)/trace(matmul(matmul(av, Svr, D), transpose(av, D), D), D));
        for (auto & x : av) { x *= c; }
        for (auto & x : ao) { x /= c; }
        r.av = av; r.ao = ao;
    }
    // model errors on the statistics made positive semi-definite (rounding can leave C slightly indefinite)
    C = ridged(C, D, min_ridge); Sq = ridged(Sq, D, min_ridge); Sv = ridged(Sv, D, min_ridge);
    r.ek_had = model_error(H, C, H, Sq, D);
    r.ek_fit = model_error(r.ak, C, r.aq, Sq, D);
    const auto aoT = transpose(r.ao, D);
    r.ev_had = model_error(H, Sv, H, I, D);
    r.ev_fit = model_error(r.av, Sv, aoT, I, D); // (AO^T AO)_ii = (AO^T I AO)_ii
    return r;
}

// every matrix entry finite and representable in f32, model errors non-negative: refuse to write otherwise
inline bool fit_ok(const head_fit & r) {
    for (const auto * m : { &r.aq, &r.ak, &r.av, &r.ao }) {
        for (double x : *m) { if (!std::isfinite(x) || std::fabs(x) > 1e30) { return false; } }
    }
    return r.ek_fit >= 0 && r.ev_fit >= 0 && std::isfinite(r.ek_fit) && std::isfinite(r.ev_fit);
}

// ---- files ----
// statistics (KVCS v1, LE): char[4] "KVCS", u32 1, u32 D, u32 n_head_kv, u32 n_layers, then per layer i32 il and per
// head f64 n_k, n_q, n_v, sk[D], skk[D*D], sqq[D*D], svv[D*D]
struct layer_stats { int32_t il; std::vector<head_stats> heads; };

inline bool write_stats(const std::string & path, int D, int H, const std::vector<layer_stats> & L) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) { return false; }
    const uint32_t hdr[4] = { 1, (uint32_t) D, (uint32_t) H, (uint32_t) L.size() };
    bool ok = fwrite("KVCS", 1, 4, f) == 4 && fwrite(hdr, 4, 4, f) == 4;
    for (const auto & l : L) {
        ok = ok && fwrite(&l.il, 4, 1, f) == 1;
        for (const auto & h : l.heads) {
            const double n[3] = { h.n_k, h.n_q, h.n_v };
            ok = ok && fwrite(n, 8, 3, f) == 3 && fwrite(h.sk.data(), 8, D, f) == (size_t) D;
            for (const auto * m : { &h.skk, &h.sqq, &h.svv }) { ok = ok && fwrite(m->data(), 8, m->size(), f) == m->size(); }
        }
    }
    return fclose(f) == 0 && ok;
}

inline bool read_stats(const std::string & path, int & D, int & H, std::vector<layer_stats> & L) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) { return false; }
    char mg[4]; uint32_t hdr[4];
    bool ok = fread(mg, 1, 4, f) == 4 && memcmp(mg, "KVCS", 4) == 0 && fread(hdr, 4, 4, f) == 4 && hdr[0] == 1 &&
              hdr[1] > 0 && hdr[1] <= 1024 && hdr[2] > 0 && hdr[2] <= 256;
    if (ok) {
        D = (int) hdr[1]; H = (int) hdr[2];
        L.assign(hdr[3], {});
        for (auto & l : L) {
            ok = ok && fread(&l.il, 4, 1, f) == 1;
            l.heads.assign(H, {});
            for (auto & h : l.heads) {
                h.init(D);
                double n[3];
                ok = ok && fread(n, 8, 3, f) == 3 && fread(h.sk.data(), 8, D, f) == (size_t) D;
                h.n_k = n[0]; h.n_q = n[1]; h.n_v = n[2];
                for (auto * m : { &h.skk, &h.sqq, &h.svv }) { ok = ok && fread(m->data(), 8, m->size(), f) == m->size(); }
            }
        }
        ok = ok && fgetc(f) == EOF;
    }
    fclose(f);
    return ok;
}

// SJWU v1 (the layout src/llama-kv-cache.cpp loads): char[4] "SJWU", u32 1, u32 D, u32 n_head_kv, u32 n_layers, then per
// layer i32 il and f32 AQ|AK|AV|AO, each [n_head_kv][D][D] row-major (y = A x)
inline bool write_sjwu(const std::string & path, int D, int H, const std::vector<int32_t> & il,
                       const std::vector<std::vector<head_fit>> & fits) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) { return false; }
    const uint32_t hdr[4] = { 1, (uint32_t) D, (uint32_t) H, (uint32_t) il.size() };
    bool ok = fwrite("SJWU", 1, 4, f) == 4 && fwrite(hdr, 4, 4, f) == 4;
    std::vector<float> buf((size_t) D*D);
    for (size_t l = 0; l < il.size(); ++l) {
        ok = ok && fwrite(&il[l], 4, 1, f) == 1;
        for (int m = 0; m < 4; ++m) {
            for (int h = 0; h < H; ++h) {
                const head_fit & r = fits[l][h];
                const std::vector<double> & A = m == 0 ? r.aq : m == 1 ? r.ak : m == 2 ? r.av : r.ao;
                for (size_t i = 0; i < buf.size(); ++i) { buf[i] = (float) A[i]; }
                ok = ok && fwrite(buf.data(), 4, buf.size(), f) == buf.size();
            }
        }
    }
    return fclose(f) == 0 && ok;
}

} // namespace kvcal
