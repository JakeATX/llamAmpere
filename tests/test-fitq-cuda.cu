// FITQ products of the CUDA backend against a separate CPU implementation of the format, all codes.
// Built with the CUDA tests (target test-fitq-cuda), or alone: nvcc -O3 -use_fast_math -std=c++17 -arch=sm_86 -I ggml/src/ggml-cuda tests/test-fitq-cuda.cu ggml-fitq.o -o test-fitq-cuda
//   test-fitq-cuda                 all checks (exit code 1 on a failure, 77 without a CUDA device)
//   test-fitq-cuda --plant         flips one stream bit on the card only: must report failures
//   test-fitq-cuda --vec FILE      published 256x512 end-to-end vectors, written by tests/fitq-vectors.py
//   test-fitq-cuda --time [N K [names]]  speed of every code, or of those in a list like fq3,fq3p5, and number of tokens
#include "fitq-kern.cuh"

#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); exit(2); } } while (0)

// ---- CPU side: written from the text of the specification, bit by bit; shares nothing with fitq-dec.cuh
struct ref_code { const char * name; int V, L, kS, fb, sc, delta, fam; double centre; };
enum { R_LIN, R_TERN, R_U4, R_Q2, R_Q3, R_Q4, R_T };
static const ref_code REF[FITQ_N_PACKED] = {
    {"fq0p5", 16, 32, 8, 0, 1, 0, R_LIN, 1.5},  {"fq0p75", 16, 32, 12, 0, 1, 0, R_TERN, 1},   {"fq1", 8, 32, 8, 0, 1, 0, R_U4, 7.5},
    {"fq1p25", 8, 32, 10, 0, 1, 0, R_Q2, 15},   {"fq1p5", 8, 32, 12, 0, 1, 0, R_Q2, 15},      {"fq1p75", 4, 32, 7, 0, 1, 0, R_Q2, 15},
    {"fq2", 4, 32, 8, 0, 1, 0, R_Q3, 22.5},     {"fq2p5", 4, 32, 10, 0, 1, 0, R_Q3, 22.5},    {"fq3", 4, 32, 8, 1, 1, 8, R_Q2, 19},
    {"fq3p5", 4, 24, 6, 2, 1, 4, R_Q2, 21},     {"fq4", 4, 32, 8, 2, 1, 4, R_Q3, 28.5},       {"fq4p5", 4, 32, 10, 2, 1, 4, R_Q3, 28.5},
    {"fq5", 4, 32, 8, 3, 4, 7, R_Q3, 114.5},    {"fq5p5", 4, 24, 6, 4, 3, 4, R_Q3, 97.5},     {"fq6", 4, 32, 8, 4, 3, 4, R_Q4, 120},
    {"t2", 4, 32, 8, 0, 1, 0, R_T, 32347.0/256}, {"t2p5", 4, 32, 10, 0, 1, 0, R_T, 32347.0/256}, {"t3", 4, 32, 12, 0, 1, 0, R_T, 32347.0/256},
    {"t6", 4, 32, 8, 4, 4, 3, R_Q3, 112.5},
};

static int ref_words(const ref_code & c, const int nv) {
    const int n = nv/c.V, wc = (n*c.kS + 31)/32;
    return wc + (c.fb == 0 ? 0 : c.fb == 1 ? (n + 7)/8 : c.fb == 2 ? n/4 : c.fb == 3 ? (3*n + 7)/8 : n/2);
}

static void ref_ring(const ref_code & c, const uint32_t * w, const int nv, uint8_t * q) {
    static const uint32_t K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u}, K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
    static const uint32_t KT[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
    const int n = nv/c.V, bits = n*c.kS;
    const uint32_t * wf = w + (bits + 31)/32;
    for (int t = 0; t < n; ++t) {
        uint32_t st = 0;
        for (int i = 0; i < c.L; ++i) {
            const int p = (((t + 1)*c.kS - c.L + i) % bits + bits) % bits;
            st = st << 1 | ((w[p/32] >> (31 - p%32)) & 1u);
        }
        const uint32_t A = st*K0[t%4], B = st*K1[t%4];
        for (int v = 0; v < c.V; ++v) {
            const int sh = 8*(v%4), k = v/4;
            const auto lo = [&](const uint32_t x) { return (x >> sh) & 15u; };
            const auto hi = [&](const uint32_t x) { return (x >> (sh + 4)) & 15u; };
            uint32_t cv = 0, f = 0;
            switch (c.fam) {
                case R_LIN:  cv = (A >> (sh + 2*k)) & 3u; break;
                case R_TERN: { const uint32_t x = (A >> (sh + 2*k)) & 3u; cv = x == 0 ? 0 : x == 3 ? 2 : 1; } break;
                case R_U4:   cv = k ? hi(A) : lo(A); break;
                case R_Q2:   cv = k ? lo(B) + hi(B) : lo(A) + hi(A); break;
                case R_Q3:   cv = lo(A) + hi(A) + lo(B); break;
                case R_Q4:   cv = lo(A) + hi(A) + lo(B) + hi(B); break;
                case R_T:    { const uint32_t r = st*KT[t%4]; cv = (((r & 0x87878787u)*0x11u + r) >> sh) & 255u; } break;
            }
            const int s = t%8, g = 3*(t/8);
            switch (c.fb) {
                case 1: f = (wf[t/8] >> (sh + s)) & 1u; break;
                case 2: f = (wf[t/4] >> (sh + 2*(t%4))) & 3u; break;
                case 3:
                    if      (s < 6)  f = (wf[g + s/2] >> (sh + 3*(s%2))) & 7u;
                    else if (s == 6) f = ((wf[g] >> (sh + 6)) & 3u) | (((wf[g + 1] >> (sh + 6)) & 1u) << 2);
                    else             f = ((wf[g + 1] >> (sh + 7)) & 1u) | (((wf[g + 2] >> (sh + 6)) & 3u) << 1);
                    break;
                case 4: f = (wf[t/2] >> (sh + 4*(t%2))) & 15u; break;
            }
            q[t*c.V + v] = uint8_t(c.sc*cv + c.delta*f);
        }
    }
}

static void ref_had(std::vector<double> & v, const int rot) {
    for (int h = 1; h < rot; h *= 2) {
        for (size_t i = 0; i < v.size(); i += 2*h) {
            for (int j = 0; j < h; ++j) {
                const double a = v[i + j], b = v[i + j + h];
                v[i + j] = a + b;
                v[i + j + h] = a - b;
            }
        }
    }
    for (double & x : v) x /= std::sqrt(double(rot));
}

struct ref_mat { // one expert
    int code, N, K, rot_in, rot_out;
    float unit;
    double centre;
    std::vector<uint8_t> q; // [N][K]
    std::vector<float> srow;
    std::vector<uint32_t> si, so;
};
static bool bit(const std::vector<uint32_t> & s, const int i) { return !s.empty() && ((s[i/32] >> (i%32)) & 1u); }

// the reference product. acc: also the integer sums, with the card's own rounded activations card_a (off by at most one step
// at a rounding tie), so that they must agree exactly
// an input that single precision may round to its other neighbour: what the output changes by if it does
struct tie_t { int k; double dist; std::vector<double> d; };

static void ref_mul(const ref_mat & m, const float * x, const int a8_block, const bool a16, std::vector<double> & y,
                    std::vector<int64_t> * acc, const int * card_a, std::vector<tie_t> * ties = nullptr) {
    std::vector<double> v(m.K);
    for (int k = 0; k < m.K; ++k) v[k] = bit(m.si, k) ? -double(x[k]) : double(x[k]);
    ref_had(v, m.rot_in);
    const int low = m.K & -m.K, bs = a16 ? std::min(128, low) : a8_block == 0 ? m.K : std::min(a8_block, low), nb = m.K/bs;
    const double qmax = a16 ? 32512 : 127;
    std::vector<int> a(m.K);
    std::vector<double> sc(nb);
    std::vector<std::pair<int, int>> tie; // input, step to its other neighbour
    std::vector<double> dist;             // and how far from the tie it is, in steps
    // t = v*(qmax/max) is two roundings in single precision on the card, qmax*2^-23 steps: 0.0039 for 16 bit; 8 bit keeps 2e-4
    const double win = std::max(2e-4, qmax/8388608.0);
    for (int b = 0; b < nb; ++b) {
        double mx = 1e-8;
        for (int i = 0; i < bs; ++i) mx = std::max(mx, std::fabs(v[b*bs + i]));
        for (int i = 0; i < bs; ++i) a[b*bs + i] = int(std::max(-qmax, std::min(qmax, std::nearbyint(v[b*bs + i]*(qmax/mx)))));
        sc[b] = mx/qmax;
        for (int i = 0; ties && i < bs; ++i) { // so close to a tie that single precision may round it the other way
            const double t = v[b*bs + i]*(qmax/mx), d = t - a[b*bs + i];
            if (0.5 - std::fabs(d) < win) { tie.push_back({b*bs + i, d > 0 ? 1 : -1}); dist.push_back(0.5 - std::fabs(d)); }
        }
    }
    y.assign(m.N, 0.0);
    if (acc) acc->assign(size_t(m.N)*nb, 0);
    for (int k = 0; card_a && k < m.K; ++k) {
        if (std::abs(card_a[k] - a[k]) > 1) a[k] = 1 << 20; // makes every sum wrong
        else a[k] = card_a[k];
    }
    for (int r = 0; r < m.N; ++r) {
        double s = 0;
        for (int b = 0; b < nb; ++b) {
            int64_t d = 0, sa = 0;
            for (int i = b*bs; i < (b + 1)*bs; ++i) {
                d  += int64_t(m.q[size_t(r)*m.K + i])*a[i];
                sa += a[i];
            }
            if (acc) (*acc)[size_t(r)*nb + b] = d;
            s += sc[b]*(double(d) - m.centre*double(sa));
        }
        y[r] = s*double(m.unit)*double(m.srow[r]);
    }
    ref_had(y, m.rot_out);
    for (int r = 0; r < m.N; ++r) if (bit(m.so, r)) y[r] = -y[r];
    if (ties) ties->clear();
    for (size_t j = 0; j < tie.size(); ++j) { // what the output changes by if this one input takes the other step
        const auto & t = tie[j];
        std::vector<double> d(m.N);
        for (int r = 0; r < m.N; ++r) d[r] = t.second*sc[t.first/bs]*(double(m.q[size_t(r)*m.K + t.first]) - m.centre)*double(m.unit)*double(m.srow[r]);
        ref_had(d, m.rot_out);
        for (int r = 0; r < m.N; ++r) if (bit(m.so, r)) d[r] = -d[r];
        ties->push_back({t.first, dist[j], std::move(d)});
    }
}

// ---- matrices
struct blob { std::vector<uint8_t> host; std::vector<ref_mat> ref; uint8_t * dev = nullptr; uint32_t codes = 0; };

static std::mt19937 rng(1234);

static void fill_record(uint8_t * rec, const int kind, const int code, const int N, const int K, const int rot_in, const int rot_out, ref_mat * m) {
    ggml_fitq_hdr * h = (ggml_fitq_hdr *) rec;
    std::uniform_real_distribution<float> us(0.005f, 0.02f);
    const bool pk = kind == GGML_FITQ_PACKED;
    h->unit = pk ? 0.1171875f + 0.001f*code : 1.0f;
    if (pk) h->centre = float(REF[code].centre);
    uint32_t * st = (uint32_t *) (rec + h->off_streams);
    const size_t nw = pk ? size_t(N/16)*(K/16)*h->W : size_t(N)*K/4;
    for (size_t i = 0; i < nw; ++i) st[i] = rng();
    float * sr = (float *) (rec + h->off_srow);
    for (int r = 0; r < N; ++r) sr[r] = us(rng)*(rng() & 1 ? 1 : -1);
    if (rot_in  > 1) for (int i = 0; i < (K + 31)/32; ++i) ((uint32_t *) (rec + h->off_sign_in))[i]   = rng() & (K%32 && i == K/32 ? 0xFFFFu : ~0u);
    if (rot_out > 1) for (int i = 0; i < (N + 31)/32; ++i) ((uint32_t *) (rec + h->off_out_signs))[i] = rng() & (N%32 && i == N/32 ? 0xFFFFu : ~0u);
    if (!m) return;
    m->code = code; m->N = N; m->K = K; m->rot_in = rot_in; m->rot_out = rot_out; m->unit = h->unit;
    m->centre = pk ? REF[code].centre : 128.0;
    m->srow.assign(sr, sr + N);
    if (rot_in  > 1) m->si.assign((uint32_t *) (rec + h->off_sign_in),   (uint32_t *) (rec + h->off_sign_in)   + (K + 31)/32);
    if (rot_out > 1) m->so.assign((uint32_t *) (rec + h->off_out_signs), (uint32_t *) (rec + h->off_out_signs) + (N + 31)/32);
    m->q.resize(size_t(N)*K);
    if (pk) {
        uint8_t t[256];
        for (int k = 0; k < K/16; ++k) for (int n = 0; n < N/16; ++n) {
            ref_ring(REF[code], st + (size_t(k)*(N/16) + n)*h->W, 256, t);
            for (int r = 0; r < 16; ++r) memcpy(&m->q[size_t(16*n + r)*K + 16*k], t + 16*r, 16);
        }
    } else {
        memcpy(m->q.data(), st, m->q.size());
    }
}

// the 1.0 codes are not in the table of ggml-fitq.c: their records borrow the sizes of a 2.0 code with the same W
static int layout_code(const int code) {
    switch (code) {
        case FITQ_T2:   return FITQ_FQ2;
        case FITQ_T2P5: return FITQ_FQ2P5;
        case FITQ_T3:   return FITQ_FQ3;
        case FITQ_T6:   return FITQ_FQ6;
        default:        return code;
    }
}

static blob make_blob(const std::vector<int> & codes, const int N, const int K, const int rot_in, const int rot_out, const int a8, const bool ref) {
    blob b;
    size_t off = ggml_fitq_table_bytes(uint32_t(codes.size()));
    std::vector<size_t> offs;
    for (const int c : codes) {
        const bool by = c == FITQ_BYTES;
        const size_t n = ggml_fitq_record_init(nullptr, by ? GGML_FITQ_PLAIN8 : GGML_FITQ_PACKED, by ? c : layout_code(c), N, K, 1.0f, rot_in, rot_out, a8);
        if (!n) { fprintf(stderr, "record_init refused code %d %dx%d rot %d/%d a8 %d\n", c, N, K, rot_in, rot_out, a8); exit(2); }
        offs.push_back(off);
        off += n;
    }
    b.host.resize(off);
    ggml_fitq_table_init(b.host.data(), uint32_t(codes.size()));
    if (ref) b.ref.resize(codes.size());
    for (size_t i = 0; i < codes.size(); ++i) {
        const int c = codes[i];
        const bool by = c == FITQ_BYTES;
        uint8_t * rec = b.host.data() + offs[i];
        ggml_fitq_record_init(rec, by ? GGML_FITQ_PLAIN8 : GGML_FITQ_PACKED, by ? c : layout_code(c), N, K, 1.0f, rot_in, rot_out, a8);
        ((ggml_fitq_hdr *) rec)->code = uint8_t(c);
        ggml_fitq_table_set(b.host.data(), uint32_t(i), offs[i]);
        fill_record(rec, by ? GGML_FITQ_PLAIN8 : GGML_FITQ_PACKED, c, N, K, rot_in, rot_out, ref ? &b.ref[i] : nullptr);
        b.codes |= by ? FITQ_BIT_BYTES : 1u << c;
    }
    CK(cudaMalloc(&b.dev, off));
    CK(cudaMemcpy(b.dev, b.host.data(), off, cudaMemcpyHostToDevice));
    return b;
}

static int  n_sm = 0, n_fail = 0, n_ok = 0;
static bool plant = false;

static void verdict(const bool ok, const std::string & what) {
    ok ? ++n_ok : ++n_fail;
    if (!ok) printf("FAIL %s\n", what.c_str());
}

template <typename T> static T * to_dev(const std::vector<T> & v) {
    T * p;
    CK(cudaMalloc(&p, std::max<size_t>(1, v.size())*sizeof(T)));
    CK(cudaMemcpy(p, v.data(), v.size()*sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

static double worst_err = 0;

static int64_t all_ties = 0, all_flips = 0;
static int n_same = 0;

// the faster kernels also where they are off by default
static fitq_tune forced_on(fitq_tune t) {
    if (t.ring < 0) t.ring = 1;
    if (t.many < 0) t.many = 1;
    return t;
}

// ids empty: dense
static void check_mul(const std::vector<int> & codes, const int N, const int K, const int rot_in, const int rot_out, const int a8,
                      const int n_tok, const int n_used, const bool shared_x, const fitq_tune tune, const bool exact) {
    blob b = make_blob(codes, N, K, rot_in, rot_out, a8, true);
    if (plant) { // one stream bit in the first tile
        const ggml_fitq_hdr * h = ggml_fitq_record(b.host.data(), 0);
        const size_t at = size_t((const uint8_t *) h - b.host.data()) + h->off_streams + 1;
        const uint8_t v = b.host[at] ^ 0x10;
        CK(cudaMemcpy(b.dev + at, &v, 1, cudaMemcpyHostToDevice));
    }
    const bool moe = n_used > 0;
    const int  nu = moe ? n_used : 1, P = n_tok*nu, nx = moe && !shared_x ? P : n_tok;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(size_t(nx)*K);
    for (size_t i = 0; i < x.size(); ++i) x[i] = nd(rng)*(i % 97 == 0 ? 20.0f : 1.0f);
    std::vector<int32_t> ids;
    for (int t = 0; moe && t < n_tok; ++t) {
        const int e0 = rng() % codes.size();
        for (int u = 0; u < nu; ++u) ids.push_back((e0 + u) % int(codes.size()));
    }
    float * dx = to_dev(x), * dy = to_dev(std::vector<float>(size_t(P)*N, NAN));
    int32_t * di = moe ? to_dev(ids) : nullptr;
    fitq_op o = {};
    o.data = b.dev; o.N = N; o.K = K; o.n_exp = int(codes.size()); o.rot_in = rot_in; o.rot_out = rot_out; o.a8_block = a8;
    o.a16 = rot_in == 1 || (b.codes & FITQ_BIT_BYTES);
    o.codes = b.codes; o.x = dx; o.x_tok = size_t(K)*(moe && !shared_x ? nu : 1); o.x_used = moe && !shared_x ? K : 0;
    o.y = dy; o.n_tok = n_tok; o.n_used = nu; o.ids = di; o.ids_tok = nu;
    char what[384];
    snprintf(what, sizeof(what), "%s%s N %d K %d rot %d/%d a8 %d tokens %d experts %zu used %d ks %d nb %d ahead %d",
             codes[0] == FITQ_BYTES ? "bytes" : REF[codes[0]].name, codes.size() > 1 ? "+" : "", N, K, rot_in, rot_out, a8, n_tok, codes.size(), n_used,
             tune.ks, tune.nb, tune.ahead);
    if (const char * e = fitq_op_check(o)) { verdict(false, std::string(what) + ": " + e); return; }
    uint8_t * scratch;
    const size_t ns = fitq_scratch(o, n_sm, tune);
    CK(cudaMalloc(&scratch, ns + 256));
    std::vector<uint8_t> guard(256, 0xA5), g2(256);
    CK(cudaMemset(scratch, 0x7F, ns));
    CK(cudaMemcpy(scratch + ns, guard.data(), 256, cudaMemcpyHostToDevice));
    const fitq_tune on = forced_on(tune);
    fitq_mul(o, scratch, n_sm, 0, on);
    CK(cudaDeviceSynchronize());
    CK(cudaGetLastError());
    CK(cudaMemcpy(g2.data(), scratch + ns, 256, cudaMemcpyDeviceToHost));
    verdict(g2 == guard, std::string(what) + ": wrote past the scratch");
    std::vector<float> y(size_t(P)*N);
    CK(cudaMemcpy(y.data(), dy, y.size()*sizeof(float), cudaMemcpyDeviceToHost));

    if (tune.ring < 0 && tune.many < 0) { // the kernels before the faster ones: same bits
        fitq_tune old = tune;
        old.ring = old.many = 0;
        std::vector<float> y2(y.size());
        CK(cudaMemset(dy, 0xFF, y.size()*sizeof(float)));
        fitq_mul(o, scratch, n_sm, 0, old);
        CK(cudaDeviceSynchronize());
        CK(cudaGetLastError());
        CK(cudaMemcpy(y2.data(), dy, y2.size()*sizeof(float), cudaMemcpyDeviceToHost));
        size_t diff = 0;
        for (size_t i = 0; i < y.size(); ++i) diff += memcmp(&y[i], &y2[i], sizeof(float)) != 0;
        verdict(diff == 0, std::string(what) + ": " + std::to_string(diff) + " outputs are not those of the old kernels");
        n_same += diff == 0;
        fitq_mul(o, scratch, n_sm, 0, on); // the scratch is read below
        CK(cudaDeviceSynchronize());
    }

    double err = 0;
    std::string why;
    int64_t bad = 0, n_int = 0, n_tie = 0, n_flip = 0;
    std::vector<tie_t> ties;
    std::vector<double> ry;
    std::vector<uint32_t> xq;
    std::vector<int> ca(K);
    std::vector<int64_t> acc;
    fitq_run a;
    fitq_plan(o, n_tok, n_sm, tune, scratch, a);
    std::vector<float> part, gsc;
    const bool wide = a.cw == 4; // 16-bit activations: two bytes and two scales per column, one partial
    std::vector<int> hi(K);
    std::vector<double> dhi(exact ? size_t(N)*a.nblk : 0);
    if (exact) { // ks = blocks: every partial is one integer sum times its scale
        part.resize(size_t(a.ks)*a.n_slots*N);
        gsc.resize(size_t(a.n_groups)*a.nblk*8);
        xq.resize(size_t(a.n_groups)*K*2);
        CK(cudaMemcpy(xq.data(), a.xq, xq.size()*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(part.data(), a.part, part.size()*sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(gsc.data(), a.sc, gsc.size()*sizeof(float), cudaMemcpyDeviceToHost));
        if (a.ks != a.nblk) { verdict(false, std::string(what) + ": exact check needs one split per block"); }
    }
    for (int p = 0; p < P; ++p) {
        const ref_mat & m = b.ref[moe ? ids[p] : 0];
        for (int k = 0; exact && k < K; ++k) {
            const int8_t * at = (const int8_t *) xq.data() + (size_t(p/a.cw)*(K/16) + k/16)*128 + k%16;
            hi[k] = wide ? at[(p%4)*32] : 0;
            ca[k] = wide ? 256*hi[k] + at[(p%4)*32 + 16] : at[(p%8)*16];
        }
        for (int r = 0; exact && wide && r < N; ++r) for (int z = 0; z < a.nblk; ++z) { // the share of the high bytes
            int64_t d = 0;
            for (int i = z*a.bs; i < (z + 1)*a.bs; ++i) d += int64_t(m.q[size_t(r)*K + i])*hi[i];
            dhi[size_t(r)*a.nblk + z] = 256.0*double(d);
        }
        ref_mul(m, x.data() + size_t(moe && !shared_x ? p : p/nu)*K, a8, o.a16, ry, exact ? &acc : nullptr, exact ? ca.data() : nullptr,
                exact ? nullptr : &ties);
        // Inputs on a tie may have taken the other step. Their effects overlap, so one pass over them can pick a wrong one:
        // take or undo, one at a time, the step that lowers the squared difference most, until none lowers it. It only goes down.
        std::vector<char> flip(ties.size(), 0);
        for (;;) {
            size_t best = 0;
            double gain = 0;
            for (size_t j = 0; j < ties.size(); ++j) {
                double dd = 0, de = 0;
                for (int r = 0; r < N; ++r) { dd += ties[j].d[r]*ties[j].d[r]; de += ties[j].d[r]*(double(y[size_t(p)*N + r]) - ry[r]); }
                const double g = (flip[j] ? -2*de : 2*de) - dd;
                if (g > gain) { gain = g; best = j; }
            }
            if (!(gain > 0)) break;
            const double sg = flip[best] ? -1 : 1;
            for (int r = 0; r < N; ++r) ry[r] += sg*ties[best].d[r];
            flip[best] ^= 1;
        }
        n_tie += int64_t(ties.size());
        for (const char f : flip) n_flip += f;
        double e2 = 0, r2 = 0;
        for (int r = 0; r < N; ++r) {
            const double d = double(y[size_t(p)*N + r]) - ry[r];
            e2 += d*d;
            r2 += ry[r]*ry[r];
        }
        const double e = std::sqrt(e2/r2);
        if (!(e <= err) && err < 1e30) { // the worst token so far: keep what a failure needs for a decision
            int wr = 0;
            for (int r = 1; r < N; ++r) if (!(std::fabs(double(y[size_t(p)*N + r]) - ry[r]) <= std::fabs(double(y[size_t(p)*N + wr]) - ry[wr]))) wr = r;
            const double rms = std::sqrt(r2/N);
            char line[256];
            snprintf(line, sizeof(line), "  token %d expert %d: worst row %d card %.9g ref %.9g, difference %.3g of the rms %.3g; %zu inputs on a tie\n",
                     p, moe ? ids[p] : 0, wr, double(y[size_t(p)*N + wr]), ry[wr], std::fabs(double(y[size_t(p)*N + wr]) - ry[wr])/rms, rms, ties.size());
            why = line;
            for (size_t j = 0; j < ties.size() && j < 24; ++j) {
                double dd = 0;
                for (int r = 0; r < N; ++r) dd += ties[j].d[r]*ties[j].d[r];
                snprintf(line, sizeof(line), "    input %d, %.2g steps from the tie, moves the output by %.3g, %s\n", ties[j].k, ties[j].dist,
                         std::sqrt(dd/r2), flip[j] ? "taken the other way" : "kept");
                why += line;
            }
        }
        err = e == e ? std::max(err, e) : 1e30;
        if (exact) for (int r = 0; r < N; ++r) for (int z = 0; z < a.nblk; ++z) {
            const float s = gsc[(size_t(p/a.cw)*a.nblk + z)*8 + (wide ? 2*(p%4) + 1 : p%8)];
            const double got = double(part[(size_t(z)*a.n_slots + p)*N + r])/double(s), sum = double(acc[size_t(r)*a.nblk + z]);
            ++n_int;
            if (wide) { // single precision cannot hold these sums: equal within the rounding of the two shares and their sum
                const double h = dhi[size_t(r)*a.nblk + z];
                bad += !(std::fabs(got - sum) <= 0.5 + 2.5e-7*(std::fabs(h) + std::fabs(sum - h)));
            } else {
                bad += std::llround(got) != acc[size_t(r)*a.nblk + z];
            }
        }
    }
    snprintf(what + strlen(what), sizeof(what) - strlen(what), ": error %.3g, %" PRId64 " of %" PRId64 " integer sums differ, %" PRId64 " of %" PRId64 " ties the other way",
             err, bad, n_int, n_flip, n_tie);
    all_ties += n_tie; all_flips += n_flip;
    verdict(err < 3e-5 && bad == 0, what);
    if (!(err < 3e-5 && bad == 0)) fputs(why.c_str(), stdout);
    if (err < 1e29) worst_err = std::max(worst_err, err);
    if (exact) printf("%s\n", what);
    cudaFree(b.dev); cudaFree(dx); cudaFree(dy); cudaFree(scratch);
    if (di) cudaFree(di);
}

// A NaN or Inf input has to make its token NaN, as on the CPU, and leave the others as they are, to the bit. Zeros give zeros.
static void check_special(const int code, const int rot_in, const int a8, const int ks) {
    const int N = 144, K = 512, M = 12, n_nan = 3, n_inf = 5, n_zero = 7;
    blob b = make_blob({code}, N, K, rot_in, 16, a8, false);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(size_t(M)*K), y[2];
    size_t other = 0; // outputs whose bits are not those of the old kernels
    for (float & v : x) v = nd(rng);
    for (const int bad : {0, 1}) {
        if (bad) {
            x[size_t(n_nan)*K + 77]  = NAN;
            x[size_t(n_inf)*K + 300] = -INFINITY;
            std::fill_n(x.begin() + size_t(n_zero)*K, K, 0.0f);
        }
        y[bad].assign(size_t(M)*N, -1.0f);
        float * dx = to_dev(x), * dy = to_dev(y[bad]);
        fitq_op o = {};
        o.data = b.dev; o.N = N; o.K = K; o.n_exp = 1; o.rot_in = rot_in; o.rot_out = 16; o.a8_block = a8;
        o.a16 = rot_in == 1 || code == FITQ_BYTES;
        o.codes = b.codes; o.x = dx; o.x_tok = K; o.y = dy; o.n_tok = M; o.n_used = 1;
        uint8_t * scratch;
        fitq_tune tune;
        tune.ks = ks;
        fitq_tune old = tune;
        old.ring = old.many = 0;
        CK(cudaMalloc(&scratch, fitq_scratch(o, n_sm, tune)));
        std::vector<float> y_old(y[bad].size());
        fitq_mul(o, scratch, n_sm, 0, old);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(y_old.data(), dy, y_old.size()*sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemset(dy, 0x55, y_old.size()*sizeof(float)));
        fitq_mul(o, scratch, n_sm, 0, forced_on(tune));
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(y[bad].data(), dy, y[bad].size()*sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < y_old.size(); ++i) other += memcmp(&y_old[i], &y[bad][i], sizeof(float)) != 0;
        cudaFree(dx); cudaFree(dy); cudaFree(scratch);
    }
    int64_t wrong[4] = {};
    for (int m = 0; m < M; ++m) for (int r = 0; r < N; ++r) {
        const float v = y[1][size_t(m)*N + r], was = y[0][size_t(m)*N + r];
        if      (m == n_nan)  wrong[0] += !std::isnan(v);
        else if (m == n_inf)  wrong[1] += !std::isnan(v);
        else if (m == n_zero) wrong[2] += v != 0.0f;
        else                  wrong[3] += memcmp(&v, &was, sizeof(float)) != 0;
    }
    char what[256];
    snprintf(what, sizeof(what), "special values, %s rot %d a8 %d ks %d: %zu outputs not those of the old kernels, %d of %d outputs not NaN after a NaN, %d after an Inf, %d not 0 after zeros, %d of other tokens changed",
             code == FITQ_BYTES ? "bytes" : REF[code].name, rot_in, a8, ks, other, int(wrong[0]), N, int(wrong[1]), int(wrong[2]), int(wrong[3]));
    verdict(!other && !wrong[0] && !wrong[1] && !wrong[2] && !wrong[3], what);
    cudaFree(b.dev);
}

// scratch of a product with many rows and tokens: an output head must not take hundreds of MiB
static void check_scratch() {
    fitq_op o = {};
    o.K = 2048; o.n_exp = 1; o.rot_in = o.rot_out = o.a8_block = 128; o.n_used = 1; o.n_tok = 1024; o.x_tok = o.K;
    o.N = 151936;
    const size_t head = fitq_scratch(o, n_sm);
    verdict(head < size_t(80) << 20, "scratch of 151936 rows, 1024 tokens: " + std::to_string(head >> 20) + " MiB");
    o.N = 16384;
    verdict(fitq_pass_tokens(o) == 1024, "16384 rows no longer take 1024 tokens in one pass");
}

static void check_rows() {
    for (int code = 0; code <= FITQ_FQ6 + 1; ++code) {
        const bool by = code > FITQ_FQ6;
        for (const int d : by ? std::vector<int>{160, 100} : std::vector<int>{256, 64, 192, 448, 512, 128, 160, 288}) {
            const int R = 37;
            if (!by && !ggml_fitq_row_words(code, d)) continue; // a ring this code cannot hold
            const size_t t = ggml_fitq_table_bytes(1), n = ggml_fitq_record_init(nullptr, by ? GGML_FITQ_INT8ROW : GGML_FITQ_PACKEDROW, by ? FITQ_BYTES : code, R, d, 0.125f, 1, 1, 0);
            if (!n) { if (!by || d % 16 == 0) verdict(false, "rows: record_init refused d " + std::to_string(d)); continue; }
            std::vector<uint8_t> h(t + n);
            ggml_fitq_table_init(h.data(), 1);
            ggml_fitq_table_set(h.data(), 0, t);
            ggml_fitq_record_init(h.data() + t, by ? GGML_FITQ_INT8ROW : GGML_FITQ_PACKEDROW, by ? FITQ_BYTES : code, R, d, 0.125f, 1, 1, 0);
            ggml_fitq_hdr * r = (ggml_fitq_hdr *) (h.data() + t);
            uint8_t * st = h.data() + t + r->off_streams;
            uint16_t * s = (uint16_t *) (h.data() + t + r->off_srow);
            const size_t nb = by ? size_t(R)*d : size_t(R)*r->W*4;
            for (size_t i = 0; i < nb; ++i) st[i] = uint8_t(rng());
            for (int i = 0; i < R; ++i) s[i] = uint16_t(0x2C00 + rng() % 0x1000);
            std::vector<int32_t> ids;
            for (int i = 0; i < 50; ++i) ids.push_back(rng() % R);
            std::vector<float> y(ids.size()*d);
            uint8_t * dd = to_dev(h); int32_t * di = to_dev(ids); float * dy = to_dev(y);
            verdict(fitq_get_rows(dd, by ? FITQ_BYTES : code, di, int(ids.size()), dy, 0), "rows: unknown code");
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(y.data(), dy, y.size()*sizeof(float), cudaMemcpyDeviceToHost));
            int64_t bad = 0;
            std::vector<uint8_t> q(d);
            for (size_t i = 0; i < ids.size(); ++i) {
                const float sf = ggml_fitq_f16(s[ids[i]]);
                if (by) memcpy(q.data(), st + size_t(ids[i])*d, d);
                else for (int k = 0; k < d; k += 256) ref_ring(REF[code], (const uint32_t *) st + size_t(ids[i])*r->W + size_t(k/256)*ref_words(REF[code], 256), std::min(256, d - k), q.data() + k);
                for (int k = 0; k < d; ++k) {
                    const double w = by ? double(sf)*(q[k] - 128) : (double(q[k]) - REF[code].centre)*0.125*sf;
                    bad += std::fabs(double(y[i*d + k]) - w) > 1e-6*std::fabs(w);
                }
            }
            verdict(bad == 0, std::string("rows ") + (by ? "bytes" : REF[code].name) + " d " + std::to_string(d) + ": " + std::to_string(bad) + " values differ");
            cudaFree(dd); cudaFree(di); cudaFree(dy);
        }
    }
}

// file of tests/fitq-vectors.py: i32 n_codes, M, N, K; X f32 [M][K]; per code: i32 code, i32 bytes, blob, y f32 [M][N], sums i32 [M][N][K/128]
static void check_vectors(const char * path) {
    FILE * f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(2); }
    const auto rd = [&](void * p, const size_t n) { if (fread(p, 1, n, f) != n) { fprintf(stderr, "short file\n"); exit(2); } };
    int32_t hd[4];
    rd(hd, sizeof(hd));
    const int M = hd[1], N = hd[2], K = hd[3];
    std::vector<float> x(size_t(M)*K);
    rd(x.data(), x.size()*4);
    float * dx = to_dev(x);
    for (int i = 0; i < hd[0]; ++i) {
        int32_t c[2];
        rd(c, sizeof(c));
        std::vector<uint8_t> bl(c[1]);
        std::vector<float> want(size_t(M)*N), y(want.size());
        std::vector<int32_t> sums(size_t(M)*N*(K/128));
        rd(bl.data(), bl.size()); rd(want.data(), want.size()*4); rd(sums.data(), sums.size()*4);
        const ggml_fitq_hdr * h = ggml_fitq_record(bl.data(), 0);
        uint8_t * dd = to_dev(bl);
        float * dy = to_dev(y);
        fitq_op o = {};
        o.data = dd; o.N = N; o.K = K; o.n_exp = 1; o.rot_in = h->rot_in; o.rot_out = h->rot_out; o.a8_block = h->a8_block;
        o.codes = 1u << c[0]; o.x = dx; o.x_tok = K; o.y = dy; o.n_tok = M; o.n_used = 1;
        fitq_tune tune;
        tune.ks = K/128;
        tune = forced_on(tune);
        uint8_t * scratch;
        CK(cudaMalloc(&scratch, fitq_scratch(o, n_sm, tune)));
        fitq_mul(o, scratch, n_sm, 0, tune);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(y.data(), dy, y.size()*4, cudaMemcpyDeviceToHost));
        fitq_run a;
        fitq_plan(o, M, n_sm, tune, scratch, a);
        std::vector<float> part(size_t(a.ks)*a.n_slots*N), sc(size_t(a.n_groups)*a.nblk*8);
        CK(cudaMemcpy(part.data(), a.part, part.size()*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sc.data(), a.sc, sc.size()*4, cudaMemcpyDeviceToHost));
        int64_t bad = 0;
        double e2 = 0, r2 = 0;
        for (int m = 0; m < M; ++m) for (int r = 0; r < N; ++r) {
            for (int z = 0; z < a.nblk; ++z) {
                bad += std::llround(double(part[(size_t(z)*a.n_slots + m)*N + r])/double(sc[(size_t(m/8)*a.nblk + z)*8 + m%8])) != sums[(size_t(m)*N + r)*a.nblk + z];
            }
            const double d = double(y[size_t(m)*N + r]) - want[size_t(m)*N + r];
            e2 += d*d;
            r2 += double(want[size_t(m)*N + r])*want[size_t(m)*N + r];
        }
        const double err = std::sqrt(e2/r2);
        printf("vector %-7s error %.3g, %" PRId64 " of %zu integer sums differ\n", REF[c[0]].name, err, bad, sums.size());
        verdict(bad == 0 && err < 1e-5, std::string("vector ") + REF[c[0]].name);
        cudaFree(dd); cudaFree(dy); cudaFree(scratch);
    }
    fclose(f);
    cudaFree(dx);
}

// ---- speed
struct stamps { cudaEvent_t e[2]; };
static void time_all(const int N, const int K, const char * names) {
    std::vector<int> codes;
    const std::string list = names ? "," + std::string(names) + "," : "";
    const auto wanted = [&](const char * n) { return !names || list.find("," + std::string(n) + ",") != std::string::npos; };
    for (int c = 0; c < FITQ_N_PACKED; ++c) if (wanted(REF[c].name)) codes.push_back(c);
    if (wanted("bytes")) codes.push_back(FITQ_BYTES);
    if (codes.empty()) { fprintf(stderr, "no code is called %s\n", names); exit(2); }
    constexpr int NW = 4; // different matrices in turn, so that nothing stays in the cache
    stamps s;
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&s.e[0])); CK(cudaEventCreate(&s.e[1])); CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    printf("N %d K %d, rotations 128, medians of 41; %% of 936 GB/s for the product alone and for all steps, T ops/s = 2 N K tokens / time\n", N, K);
    for (const int c : codes) {
        blob b[NW];
        for (int i = 0; i < NW; ++i) b[i] = make_blob({c}, N, K, 128, 128, 128, false);
        const double wb = double(c == FITQ_BYTES ? size_t(N)*K : size_t(N/16)*(K/16)*ggml_fitq_record(b[0].host.data(), 0)->W*4) + 4.0*N;
        std::vector<float> x(size_t(512)*K);
        for (float & v : x) v = float(int(rng() % 2001) - 1000)*0.001f;
        float * dx = to_dev(x), * dy;
        CK(cudaMalloc(&dy, size_t(512)*N*4));
        const auto op = [&](const int M) {
            fitq_op o = {};
            o.data = b[0].dev;
            o.N = N; o.K = K; o.n_exp = 1; o.rot_in = o.rot_out = 128; o.a8_block = 128; o.a16 = c == FITQ_BYTES;
            o.codes = b[0].codes; o.x = dx; o.x_tok = K; o.y = dy; o.n_tok = M; o.n_used = 1;
            return o;
        };
        { // clocks up: 3 s of products before the first line, and again a little after every pause in which the CPU made matrices
            fitq_op o = op(64);
            uint8_t * scratch;
            CK(cudaMalloc(&scratch, fitq_scratch(o, n_sm)));
            const auto t0 = std::chrono::steady_clock::now();
            const double want = c == codes[0] ? 3.0 : 0.5;
            for (int i = 0; std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < want; ++i) {
                o.data = b[i % NW].dev;
                for (int k = 0; k < 8; ++k) fitq_mul(o, scratch, n_sm, 0);
                CK(cudaDeviceSynchronize());
            }
            cudaFree(scratch);
        }
        for (const int M : {1, 4, 8, 16, 32, 64, 512}) {
            // the default, neither switch, both: "product" shows the ring, the rest of "all" the sums
            std::vector<fitq_tune> tunes(3);
            tunes[1].ring = tunes[1].many = 0;
            tunes[2].ring = tunes[2].many = 1;
            if (M <= 8) {
                for (const int ks : {4, 8, 32}) { fitq_tune t; t.ks = ks; tunes.push_back(t); }
                fitq_tune t; t.ahead = 0; tunes.push_back(t);
            }
            fitq_op o = op(M);
            size_t ns = 0;
            for (const fitq_tune & t : tunes) ns = std::max(ns, fitq_scratch(o, n_sm, t));
            uint8_t * scratch;
            CK(cudaMalloc(&scratch, ns));
            fitq_timing_hook hk;
            hk.user = &s;
            hk.fn = [](void * u, int k) { cudaEventRecord(((stamps *) u)->e[k]); };
            std::vector<std::vector<float>> all(tunes.size()), mm(tunes.size());
            int n = 0;
            for (int i = 0; i < 49; ++i) for (size_t j = 0; j < tunes.size(); ++j) { // in turn, so that a drifting clock meets all of them
                o.data = b[n++ % NW].dev;
                CK(cudaEventRecord(e0));
                fitq_mul(o, scratch, n_sm, 0, tunes[j], hk);
                CK(cudaEventRecord(e1));
                CK(cudaEventSynchronize(e1));
                float ta, tm;
                CK(cudaEventElapsedTime(&ta, e0, e1));
                CK(cudaEventElapsedTime(&tm, s.e[0], s.e[1]));
                if (i >= 8) { all[j].push_back(ta); mm[j].push_back(tm); }
            }
            for (size_t j = 0; j < tunes.size(); ++j) {
                const fitq_tune & t = tunes[j];
                std::sort(all[j].begin(), all[j].end());
                std::sort(mm[j].begin(), mm[j].end());
                const double ta = all[j][all[j].size()/2]*1e-3, tm = mm[j][mm[j].size()/2]*1e-3, ops = 2.0*N*K*M*1e-12;
                fitq_run a;
                fitq_plan(o, M, n_sm, t, nullptr, a);
                printf("%-6s tokens %3d nb %d ks %2d ahead %2d ring %d%s many %d%s | product %8.1f us %5.1f %% %6.1f T | all %8.1f us %5.1f %% %6.1f T\n",
                       c == FITQ_BYTES ? "bytes" : REF[c].name, M, a.nb, a.ks, t.ahead, fitq_use_ring(a, t, c), t.ring < 0 ? " auto  " : " forced", fitq_use_many(a, t), t.many < 0 ? " auto  " : " forced", tm*1e6, wb/tm/936e9*100, ops/tm, ta*1e6, wb/ta/936e9*100, ops/ta);
            }
            fflush(stdout);
            cudaFree(scratch);
        }
        cudaFree(dx); cudaFree(dy);
        for (blob & v : b) cudaFree(v.dev);
    }
}

int main(int argc, char ** argv) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        printf("no CUDA device: skipped\n");
        return 77;
    }
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    n_sm = prop.multiProcessorCount;
    printf("%s, %d SM\n", prop.name, n_sm);
    if (argc > 1 && !strcmp(argv[1], "--time")) {
        time_all(argc > 3 ? atoi(argv[2]) : 4096, argc > 3 ? atoi(argv[3]) : 14336, argc > 4 ? argv[4] : nullptr);
        return 0;
    }
    if (argc > 2 && !strcmp(argv[1], "--vec")) {
        check_vectors(argv[2]);
        printf("%d ok, %d failed\n", n_ok, n_fail);
        return n_fail != 0;
    }
    plant = argc > 1 && !strcmp(argv[1], "--plant");

    std::vector<int> all;
    for (int c = 0; c < FITQ_N_PACKED; ++c) all.push_back(c);
    all.push_back(FITQ_BYTES);
    // integer sums of every code
    for (const int c : all) {
        fitq_tune t;
        t.ks = 6;
        check_mul({c}, 272, 768, 128, 16, 128, 11, 0, true, t, true);
    }
    // every kernel of every code: group sizes 1 to 8, with and without look-ahead, 8 and 16 bit activations
    for (const int c : all) {
        for (const int M : {1, 9, 25, 70}) {
            check_mul({c}, 272, 768, 128, 16, 128, M, 0, true, {}, false);
        }
        fitq_tune t;
        t.ahead = 0;
        check_mul({c}, 272, 768, 256, 1, 128, 3, 0, true, t, false);
        t.nb = 2;
        check_mul({c}, 272, 768, 1, 1, 128, 19, 0, true, t, false);
        check_mul({c}, 144, 512, 1, 16, 128, 5, 0, true, {}, false);
    }
    // 3 activation blocks per split, 1 to 8 groups per job, a full job and a partial one, 8 and 16 bit activations
    for (const int c : all) {
        for (const int rot_in : {128, 1}) { // bytes always take 16 bits
            for (const int nb : {1, 2, 4, 8}) {
                fitq_tune t;
                t.ks = 2;
                t.nb = nb;
                const int cw = rot_in == 1 || c == FITQ_BYTES ? 4 : 8;
                check_mul({c}, 144, 768, rot_in, 16, 128, nb*cw + 1, 0, true, t, false);
            }
        }
    }
    // a rotation in shared memory, more than 1024 rows of it per warp, and 7 or 15 splits
    for (const int c : {int(FITQ_FQ3), int(FITQ_BYTES)}) {
        for (const int ks : {7, 15}) {
            fitq_tune t;
            t.ks = ks;
            check_mul({c}, 2048, 128*ks, 128, 2048, 128, 3, 0, true, t, false);
            check_mul({c}, 512, 128*ks, 128, 256, 128, 3, 0, true, t, false);
        }
    }
    // shapes, rotations and activation blocks
    for (const int c : {int(FITQ_FQ3), int(FITQ_FQ0P5), int(FITQ_FQ5), int(FITQ_BYTES)}) {
        for (const int K : {16, 48, 208, 1056, 2112}) for (const int M : {1, 10}) check_mul({c}, 32, K, 16, 32, 128, M, 0, true, {}, false);
        for (const int rot : {2, 32, 64, 256, 512, 1024, 2048, 4096, 8192, 16384}) check_mul({c}, 48, 16384, rot, 1, 128, 3, 0, true, {}, false);
        for (const int rot : {2, 32, 64, 256, 512, 1024, 2048, 4096, 8192, 16384}) check_mul({c}, 16384, 64, 64, rot, 128, 3, 0, true, {}, false);
        for (const int a8 : {0, 16, 32, 64, 256, 4096}) for (const int K : {4096, 768}) check_mul({c}, 32, K, 128, 16, a8, 3, 0, true, {}, false);
        check_mul({c}, 64, 256, 128, 64, 128, 1030, 0, true, {}, false); // more than one pass
    }
    // experts: one code, mixed codes, own and shared activations
    for (const bool shared : {false, true}) {
        for (const int M : {1, 5, 64, 700}) {
            check_mul({8, 8, 8, 8, 8, 8, 8, 8, 8}, 144, 512, 128, 16, 128, M, 4, shared, {}, false);
            check_mul({6, 8, 9, 10, 0, 14, 8, 8, 6, 6, 12, 2, 3}, 256, 512, 128, 128, 128, M, 8, shared, {}, false);
            check_mul({8, FITQ_BYTES, 10}, 144, 512, 128, 1, 128, M, 2, shared, {}, false);
            check_mul({8, 9}, 144, 512, 1, 1, 128, M, 1, shared, {}, false);
        }
    }
    if (!plant) {
        check_mul({FITQ_FQ3}, 32768, 64, 64, 128, 128, 520, 0, true, {}, false); // passes of 512 tokens
        check_scratch();
        for (const int c : {int(FITQ_FQ3), int(FITQ_FQ0P5), int(FITQ_BYTES)}) {
            for (const int ks : {0, 3}) {
                for (const int a8 : {0, 16, 64, 128, 256}) check_special(c, 128, a8, ks);
                check_special(c, 1, 128, ks);
                check_special(c, 256, 128, ks);
            }
        }
        check_rows();
    }
    printf("%" PRId64 " inputs on a tie, %" PRId64 " rounded the other way\n", all_ties, all_flips);
    printf("%d products with the same bits as the old kernels\n", n_same);
    printf("%d ok, %d failed, largest relative error of a passing or failing product %.3g\n", n_ok, n_fail, worst_err);
    return n_fail != 0;
}
