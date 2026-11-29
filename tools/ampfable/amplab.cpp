// AMPFABLE offline quality lab (CPU, OpenMP). Per-tensor reconstruction error of candidate weight formats on real
// tensor cuts, in the same harness as the shipped encoders (linked from libggml-base).
//   amplab <cut.f32> <M> <K> <variant> [variant ...]
// All trellis variants share the shipped container: 16-row slabs, 128-weight tiles (16 rows x 8 cols, row-major),
// circular MSB-first bit streams, sign + Hadamard rotation per 256 (or 128) columns, fp16 row scales.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <omp.h>

#include "ggml.h"
#include "ggml-ai4-decode.h"
extern "C" {
#include "ggml-aif175.h"
}

static uint16_t f2h(float f) { return ggml_fp32_to_fp16(f); }
static float h2f(uint16_t h) { return ai4_fp16_to_fp32(h); }
static float fp16r(float f) { return h2f(f2h(f)); }

// ------------------------------------------------------------------ rotation
static void rotate_rows(const float * w, float * out, int M, int K) {
    const int rb = ai4u_rot_size(K);
    const float norm = ai4_rot_norm(rb);
#pragma omp parallel for
    for (int r = 0; r < M; ++r) {
        for (int b = 0; b < K; b += rb) {
            float * o = out + (size_t) r * K + b;
            const float * x = w + (size_t) r * K + b;
            for (int i = 0; i < rb; ++i) o[i] = ai4_sign_neg(i) ? -x[i] : x[i];
            ai4_fwht_n(o, rb);
            for (int i = 0; i < rb; ++i) o[i] *= norm;
        }
    }
}

static double sqnr_db(const float * a, const float * b, size_t n) {
    double s = 0, e = 0;
    for (size_t i = 0; i < n; ++i) { s += (double) a[i] * a[i]; const double d = (double) a[i] - b[i]; e += d * d; }
    return 10.0 * log10(s / (e > 0 ? e : 1e-300));
}

// ------------------------------------------------------------------ scale-chunk rule (any K % 128 == 0)
// n = K/128 chunks are split into nb = ceil(n/5) scale blocks; the first n % nb blocks get one extra chunk
// (blocks of 4 or 5 chunks for every n >= 12; 640 -> one block of 5, 1152 -> 5+4, 2304 -> 5+5+4+4).
static std::vector<int> chunk_rule(int K, int fixed) {
    std::vector<int> v;
    const int n = K / 128;
    if (fixed > 0) {
        if (K % fixed) return v;
        for (int i = 0; i < K / fixed; ++i) v.push_back(fixed / 128);
        return v;
    }
    const int nb = (n + 4) / 5, base = n / nb, extra = n % nb;
    for (int i = 0; i < nb; ++i) v.push_back(base + (i < extra ? 1 : 0));
    return v;
}

// ------------------------------------------------------------------ trellis codes
struct Code {
    std::string name;
    int L = 16, V = 2;
    std::vector<int> widths;     // bits per step, cyclic over the step position in the tile
    std::vector<uint8_t> lev;    // [s*V + j] = level + 128
    double rms = 0;
    double bits_per_weight() const {
        double b = 0; for (int w : widths) b += w;
        return b / widths.size() / V;
    }
};

static const uint32_t MUL_A = 0x87D8D12Du;                       // shipped AIF multiplier
static const uint32_t MUL_B = 0xC3CCD12Du, MUL_C = 0xAA73876Bu;  // shipped AIT multipliers, reused as 2nd / 3rd hash
static uint32_t rot16(uint32_t v) { return (v >> 16) | (v << 16); }

static Code make_code(const std::string & kind, int L, std::vector<int> widths) {
    Code c; c.name = kind; c.L = L; c.widths = widths;
    const size_t S = (size_t) 1 << L;
    const uint32_t A2 = (uint32_t) ((uint64_t) MUL_A * MUL_A);
    if (kind == "ih4p") {            // shipped pair map: two Irwin-Hall-4 levels per state (2 imul + 2 dp4a + pack)
        c.V = 2; c.lev.resize(S * 2);
        for (size_t s = 0; s < S; ++s) {
            c.lev[2 * s]     = (uint8_t) (aik_level_c((uint32_t) s, MUL_A) + 128);
            c.lev[2 * s + 1] = (uint8_t) (aik_level_c((uint32_t) s, A2) + 128);
        }
    } else if (kind == "tri2p") {    // pair map from ONE product: level = (b0 + b1)/2, (b2 + b3)/2 (triangular)
        c.V = 2; c.lev.resize(S * 2);
        for (size_t s = 0; s < S; ++s) {
            const uint32_t v = (uint32_t) s * MUL_A;
            const uint32_t t = (v & 0x00ff00ffu) + ((v >> 8) & 0x00ff00ffu);
            c.lev[2 * s]     = (uint8_t) ((t & 0x1ffu) >> 1);
            c.lev[2 * s + 1] = (uint8_t) (((t >> 16) & 0x1ffu) >> 1);
        }
    } else {                         // quad maps: four levels per state, one register = one IMMA fragment word
        c.V = 4; c.lev.resize(S * 4);
        for (size_t s = 0; s < S; ++s) {
            const uint32_t v1 = (uint32_t) s * MUL_A, v2 = (uint32_t) s * MUL_B, v3 = (uint32_t) s * MUL_C;
            uint32_t q;
            if (kind == "uniq") {               // 1 imul
                q = v1;
            } else if (kind == "tri2q") {       // 2 imul + rot + 2 and + add: byte = u7 + u7
                q = (v1 & 0x7f7f7f7fu) + (rot16(v2) & 0x7f7f7f7fu);
            } else if (kind == "tri2qn") {      // same without the rotate
                q = (v1 & 0x7f7f7f7fu) + (v2 & 0x7f7f7f7fu);
            } else if (kind == "ih3q") {        // 3 imul: byte = u7 + u6 + u6
                q = (v1 & 0x7f7f7f7fu) + (rot16(v2) & 0x3f3f3f3fu) + (__builtin_bswap32(v3) & 0x3f3f3f3fu);
            } else if (kind == "ih4q") {        // 4 imul: byte = 4 x u6 (near-Gaussian reference)
                const uint32_t v4 = (uint32_t) s * A2;
                q = (v1 & 0x3f3f3f3fu) + (rot16(v2) & 0x3f3f3f3fu) + (__builtin_bswap32(v3) & 0x3f3f3f3fu) +
                    (((v4 >> 8) | (v4 << 24)) & 0x3f3f3f3fu);
            } else {
                fprintf(stderr, "unknown code %s\n", kind.c_str()); exit(2);
            }
            // The decoder flips bit 7 of every byte (level = byte - 128); the bias is a codebook property the encoder sees.
            for (int j = 0; j < 4; ++j) c.lev[4 * s + j] = (uint8_t) (q >> (8 * j));
        }
    }
    // centre: a constant offset is folded into the level definition per map so the codebook mean is ~0
    double mean = 0; for (uint8_t v : c.lev) mean += v;
    mean /= c.lev.size();
    const int shift = (int) lround(128.0 - mean);
    for (uint8_t & v : c.lev) v = (uint8_t) std::min(255, std::max(0, (int) v + shift));
    double sq = 0; for (uint8_t v : c.lev) sq += ((double) v - 128) * ((double) v - 128);
    c.rms = sqrt(sq / c.lev.size());
    return c;
}

struct Work {
    std::vector<float> costs, best, err;
    std::vector<uint16_t> trace;
    std::vector<uint32_t> path, path2;
};

// One Viterbi pass over a circular tile. offset rotates the start; boundary < 0 = free ends, else the fixed state of
// the step before the start (= the state the last step must return to).
static double viterbi(const Code & c, const float * target, const float * metric, int offset, int64_t boundary,
                      Work & wk, uint32_t * path, int nwt = 128) {
    const int V = c.V, steps = nwt / V, L = c.L;
    const size_t S = (size_t) 1 << L;
    const int nw = (int) c.widths.size();
    wk.costs.resize(S); wk.err.resize((size_t) V * 256);
    size_t tr_total = 0;
    for (int i = 0; i < steps; ++i) tr_total += (size_t) 1 << (L - c.widths[((i + offset) % steps) % nw]);
    wk.trace.resize(tr_total);
    float * costs = wk.costs.data();
    size_t tpos = 0;
    std::vector<size_t> toff(steps);
    for (int i = 0; i < steps; ++i) {
        const int p = (i + offset) % steps, w = c.widths[p % nw];
        const size_t T = (size_t) 1 << (L - w);
        wk.best.resize(std::max(wk.best.size(), T));
        float * best = wk.best.data();
        uint16_t * tr = wk.trace.data() + tpos; toff[i] = tpos; tpos += T;
        if (i == 0) {
            if (boundary < 0) {
                for (size_t t = 0; t < T; ++t) best[t] = 0.0f;
            } else {
                for (size_t t = 0; t < T; ++t) best[t] = INFINITY;
                best[(size_t) boundary & (T - 1)] = 0.0f;
            }
        } else {
            memcpy(best, costs, T * sizeof(float));
            memset(tr, 0, T * sizeof(uint16_t));
            for (size_t h = 1; h < ((size_t) 1 << w); ++h) {
                const float * cand = costs + h * T;
                for (size_t t = 0; t < T; ++t) {
                    if (cand[t] < best[t]) { best[t] = cand[t]; tr[t] = (uint16_t) h; }
                }
            }
        }
        float * e = wk.err.data();
        for (int j = 0; j < V; ++j) {
            const float tg = target[p * V + j], m = metric[p * V + j];
            for (int l = 0; l < 256; ++l) { const float d = (float) (l - 128) - tg; e[j * 256 + l] = d * d * m; }
        }
        const uint8_t * lev = c.lev.data();
        const size_t G = (size_t) 1 << w;
        if (V == 2) {
            for (size_t t = 0; t < T; ++t) {
                const float prior = best[t];
                const size_t s0 = t << w;
                for (size_t s = s0; s < s0 + G; ++s) costs[s] = prior + e[lev[2 * s]] + e[256 + lev[2 * s + 1]];
            }
        } else {
            for (size_t t = 0; t < T; ++t) {
                const float prior = best[t];
                const size_t s0 = t << w;
                for (size_t s = s0; s < s0 + G; ++s) {
                    costs[s] = prior + (e[lev[4 * s]] + e[256 + lev[4 * s + 1]]) + (e[512 + lev[4 * s + 2]] + e[768 + lev[4 * s + 3]]);
                }
            }
        }
    }
    size_t state;
    if (boundary >= 0) {
        state = (size_t) boundary;
    } else {
        state = 0;
        for (size_t s = 1; s < S; ++s) if (costs[s] < costs[state]) state = s;
    }
    const double total = costs[state];
    for (int i = steps - 1; i >= 0; --i) {
        const int p = (i + offset) % steps, w = c.widths[p % nw];
        path[p] = (uint32_t) state;
        if (i) {
            const size_t t = state >> w;
            state = t | ((size_t) wk.trace[toff[i] + t] << (L - w));
        }
    }
    return total;
}

struct TrellisOpt {
    float stretch = 1.0f;
    int iters = 0;        // scale refit + re-encode rounds
    bool refit = false;   // closed-form scale refit after the last encode
    int fixed_block = 0;  // 0 = chunk rule, else columns per scale block (512 / 640)
    int chain = 1;        // tiles per circular bit stream (1 = shipped; 16 = one stream per 128-column chunk)
};

// Encode a rotated [M x K] matrix; writes the reconstruction (rotated domain). Returns bits used, or 0 if not encodable.
static double trellis_encode(const Code & c, const TrellisOpt & o, const float * rot, float * rec, int M, int K) {
    const std::vector<int> chunks = chunk_rule(K, o.fixed_block);
    if (chunks.empty() || M % 16) return 0;
    struct Blk { int col, cols; };
    std::vector<Blk> blks;
    { int col = 0; for (int n : chunks) { blks.push_back({col, n * 128}); col += n * 128; } }
    const int V = c.V, G = o.chain, steps = G * 128 / V;
    const int nslab = M / 16, nblk = (int) blks.size();
#pragma omp parallel
    {
        Work wk; wk.path.resize(steps); wk.path2.resize(steps);
#pragma omp for schedule(dynamic, 1) collapse(2)
        for (int sl = 0; sl < nslab; ++sl) {
            for (int bi = 0; bi < nblk; ++bi) {
                const Blk b = blks[bi];
                float scales[16]; float top = 0;
                for (int r = 0; r < 16; ++r) {
                    const float * row = rot + (size_t) (sl * 16 + r) * K + b.col;
                    double sum = 0; for (int k = 0; k < b.cols; ++k) sum += (double) row[k] * row[k];
                    scales[r] = fp16r((float) (sqrt(sum / b.cols) / c.rms) * o.stretch);
                }
                std::vector<int8_t> q((size_t) 16 * b.cols);
                for (int it = 0; it <= o.iters; ++it) {
                    top = 0; for (int r = 0; r < 16; ++r) top = std::max(top, scales[r]);
                    if (top == 0) { std::fill(q.begin(), q.end(), 0); break; }
                    std::vector<float> metric((size_t) G * 128), target((size_t) G * 128);
                    for (int t = 0; t < G; ++t) for (int r = 0; r < 16; ++r) { const float ratio = scales[r] / top; for (int k = 0; k < 8; ++k) metric[t * 128 + 8 * r + k] = ratio * ratio; }
                    for (int grp = 0; grp < b.cols / 8 / G; ++grp) {
                        for (int t = 0; t < G; ++t) for (int r = 0; r < 16; ++r) {
                            const float * row = rot + (size_t) (sl * 16 + r) * K + b.col + (grp * G + t) * 8;
                            for (int k = 0; k < 8; ++k) target[t * 128 + 8 * r + k] = scales[r] ? row[k] / scales[r] : 0;
                        }
                        viterbi(c, target.data(), metric.data(), steps / 2 - 1, -1, wk, wk.path.data(), G * 128);
                        viterbi(c, target.data(), metric.data(), 0, wk.path[steps - 1], wk, wk.path2.data(), G * 128);
                        for (int p = 0; p < steps; ++p) {
                            for (int j = 0; j < V; ++j) {
                                const int idx = p * V + j, t = idx / 128, r = (idx % 128) / 8, k = idx % 8;
                                q[(size_t) r * b.cols + (grp * G + t) * 8 + k] = (int8_t) ((int) c.lev[(size_t) wk.path2[p] * V + j] - 128);
                            }
                        }
                    }
                    if (o.refit || it < o.iters) {
                        for (int r = 0; r < 16; ++r) {
                            const float * row = rot + (size_t) (sl * 16 + r) * K + b.col;
                            double num = 0, den = 0;
                            for (int k = 0; k < b.cols; ++k) { const double v = q[(size_t) r * b.cols + k]; num += v * row[k]; den += v * v; }
                            if (den > 0) scales[r] = fp16r((float) (num / den));
                        }
                    }
                }
                for (int r = 0; r < 16; ++r) {
                    float * out = rec + (size_t) (sl * 16 + r) * K + b.col;
                    for (int k = 0; k < b.cols; ++k) out[k] = scales[r] * q[(size_t) r * b.cols + k];
                }
            }
        }
    }
    double bits = 0;
    for (const Blk & b : blks) bits += (double) nslab * 16 * (16 + c.bits_per_weight() * b.cols);
    return bits;
}

// ------------------------------------------------------------------ scalar int8-fragment family (6..8 bpw tiers)
// w = s_row * d_blk * (2*q + 1) (mid-rise) or s_row * d_blk * q (mid-tread), q an integer of `levels` values,
// d_blk an integer sub-scale per (row, 32 columns) from a small table, s_row one fp16 per row and scale block.
struct ScalarOpt {
    int levels = 256;
    int sub_bits = 0;        // 0 = no sub-scale
    int sub_cols = 32;
    double sub_range = 2.0;  // d table spans d0 .. d0*range geometrically
    bool midrise = true;
    bool d4 = false;         // D4* coset code: per 4 weights one shared half-step bit (u = 2m + c)
    int fixed_block = 0;
    double bits_per_weight_payload = 8;
};

static double scalar_encode(const ScalarOpt & o, const float * rot, float * rec, int M, int K) {
    const std::vector<int> chunks = chunk_rule(K, o.fixed_block);
    if (chunks.empty()) return 0;
    const int nd = o.sub_bits ? (1 << o.sub_bits) : 1;
    std::vector<int> dtab(nd);
    for (int i = 0; i < nd; ++i) dtab[i] = nd == 1 ? 1 : (int) lround(32.0 * pow(o.sub_range, (double) i / (nd - 1)));
    const int half = o.levels / 2;
    // quantize one value to the integer grid; returns reconstruction in units of the step
    auto qv = [&](float x) -> float {
        if (o.midrise) {
            float f = floorf(x);
            f = std::min((float) (half - 1), std::max((float) -half, f));
            return f + 0.5f;
        }
        float f = nearbyintf(x);
        return std::min((float) (half - 1), std::max((float) -(half - 1), f));
    };
    // quantize `cnt` values with step `step`; writes reconstruction, returns squared error
    auto qblock = [&](const float * x, float step, int cnt, float * out) -> double {
        const float inv = 1.0f / step; double e = 0;
        if (!o.d4) {
            for (int k = 0; k < cnt; ++k) { const float r = step * qv(x[k] * inv); const float d = x[k] - r; e += (double) d * d; if (out) out[k] = r; }
            return e;
        }
        // value = step * (m - half + 0.25 + c/2), m in [0, levels), one c per 4 weights
        for (int k = 0; k < cnt; k += 4) {
            float r[2][4]; double ec[2] = {0, 0};
            for (int c = 0; c < 2; ++c) {
                const float off = (float) -half + 0.25f + 0.5f * c;
                for (int j = 0; j < 4; ++j) {
                    float m = nearbyintf(x[k + j] * inv - off);
                    m = std::min((float) (o.levels - 1), std::max(0.0f, m));
                    r[c][j] = step * (m + off); const float d = x[k + j] - r[c][j]; ec[c] += (double) d * d;
                }
            }
            const int c = ec[1] < ec[0];
            e += ec[c];
            if (out) for (int j = 0; j < 4; ++j) out[k + j] = r[c][j];
        }
        return e;
    };
    double bits = 0;
    int col0 = 0;
    for (int n : chunks) {
        const int cols = n * 128, nsb = cols / o.sub_cols;
#pragma omp parallel for schedule(dynamic, 4)
        for (int r = 0; r < M; ++r) {
            const float * row = rot + (size_t) r * K + col0;
            float * out = rec + (size_t) r * K + col0;
            float amax = 0; for (int k = 0; k < cols; ++k) amax = std::max(amax, fabsf(row[k]));
            if (amax == 0) { for (int k = 0; k < cols; ++k) out[k] = 0; continue; }
            double best_err = 1e300; float best_s = 0; std::vector<int> best_d(nsb), cur_d(nsb);
            // candidate row scales: the step that just covers the row max with the largest d, shrunk over a grid
            const float step_cover = amax / (half * (float) dtab[nd - 1]);
            for (int g = 0; g < 48; ++g) {
                const float s = fp16r(step_cover * powf(0.96f, (float) g));
                double tot = 0;
                for (int b = 0; b < nsb; ++b) {
                    const float * x = row + b * o.sub_cols;
                    double be = 1e300; int bd = 0;
                    for (int di = 0; di < nd; ++di) {
                        const double e = qblock(x, s * dtab[di], o.sub_cols, nullptr);
                        if (e < be) { be = e; bd = di; }
                    }
                    tot += be; cur_d[b] = bd;
                }
                if (tot < best_err) { best_err = tot; best_s = s; best_d = cur_d; }
            }
            for (int b = 0; b < nsb; ++b) {
                qblock(row + b * o.sub_cols, best_s * dtab[best_d[b]], o.sub_cols, out + b * o.sub_cols);
            }
        }
        bits += (double) M * (16 + cols * o.bits_per_weight_payload + (o.sub_bits ? (double) nsb * o.sub_bits : 0));
        col0 += cols;
    }
    return bits;
}

// ------------------------------------------------------------------ shipped references through libggml-base
static double ggml_ref(ggml_type type, const float * w, float * rec, int M, int K) {
    const size_t bs = ggml_blck_size(type);
    if (K % bs) return 0;
    const size_t rowb = ggml_row_size(type, K);
    std::vector<uint8_t> buf(rowb * M);
    ggml_quantize_init(type);
    ggml_quantize_chunk(type, w, buf.data(), 0, M, K, nullptr);
    const ggml_type_traits * tt = ggml_get_type_traits(type);
    for (int r = 0; r < M; ++r) tt->to_float(buf.data() + rowb * r, rec + (size_t) r * K, K);
    return 8.0 * rowb * M;
}

// Real shipped AIF175_U2 CPU writer + reader (original-domain reconstruction).
static double aif175_ref(const float * w, float * rec, int M, int K) {
    if (K % 512 || M % 16) return 0;
    const size_t sb = (size_t) (K / 512) * AIF175_BLOCK_BYTES;
    bool ok = true;
#pragma omp parallel for schedule(dynamic, 1)
    for (int sl = 0; sl < M / 16; ++sl) {
        std::vector<uint8_t> buf(sb);
        if (!ggml_aif175_quantize_slab(w + (size_t) sl * 16 * K, K, buf.data(), sb)) { ok = false; continue; }
        aif175_dequantize_slab(buf.data(), rec + (size_t) sl * 16 * K, K);
    }
    return ok ? 8.0 * sb * (M / 16) : 0;
}

// ------------------------------------------------------------------ driver
// Variant grammar:
//   ref:q8_0 | ref:q6_k | ref:aif175            shipped code paths
//   t:<code>:L<bits>:w<widths, e.g. 5 or 3.4 or 10>[:s<stretch>][:i<iters>][:r][:b<512|640>]
//   s:<levels>:<payload bpw>[:sub<bits>[:c<cols>][:g<range>]][:mt][:b<cols>]
int main(int argc, char ** argv) {
    const char * rec_path = nullptr;   // --rec out.f32: write the original-domain reconstruction of the last variant
    if (argc > 2 && !strcmp(argv[1], "--rec")) { rec_path = argv[2]; argv += 2; argc -= 2; }
    if (argc < 5) { fprintf(stderr, "usage: amplab [--rec out.f32] cut.f32 M K variant...\n"); return 2; }
    const int M = atoi(argv[2]), K = atoi(argv[3]);
    std::vector<float> w((size_t) M * K), rot(w.size()), rec(w.size());
    FILE * f = fopen(argv[1], "rb");
    if (!f || fread(w.data(), 4, w.size(), f) != w.size()) { fprintf(stderr, "read %s failed\n", argv[1]); return 2; }
    fclose(f);
    rotate_rows(w.data(), rot.data(), M, K);
    const char * tag = strrchr(argv[1], '/'); tag = tag ? tag + 1 : argv[1];
    for (int a = 4; a < argc; ++a) {
        const std::string v = argv[a];
        std::vector<std::string> tok;
        { size_t p = 0; while (true) { size_t q = v.find(':', p); tok.push_back(v.substr(p, q - p)); if (q == std::string::npos) break; p = q + 1; } }
        double bits = 0, db = 0;
        const double t0 = omp_get_wtime();
        if (tok[0] == "ref") {
            if (tok[1] == "aif175") bits = aif175_ref(w.data(), rec.data(), M, K);
            else bits = ggml_ref(tok[1] == "q8_0" ? GGML_TYPE_Q8_0 : GGML_TYPE_Q6_K, w.data(), rec.data(), M, K);
            if (bits) db = sqnr_db(w.data(), rec.data(), w.size());
        } else if (tok[0] == "t") {
            int L = 16; std::vector<int> widths; TrellisOpt o;
            for (size_t i = 2; i < tok.size(); ++i) {
                const std::string & t = tok[i];
                if (t[0] == 'L') L = atoi(t.c_str() + 1);
                else if (t[0] == 'w') { size_t p = 1; while (p < t.size()) { widths.push_back(atoi(t.c_str() + p)); p = t.find('.', p); if (p == std::string::npos) break; ++p; } }
                else if (t[0] == 's') o.stretch = (float) atof(t.c_str() + 1);
                else if (t[0] == 'i') o.iters = atoi(t.c_str() + 1);
                else if (t[0] == 'r') o.refit = true;
                else if (t[0] == 'b') o.fixed_block = atoi(t.c_str() + 1);
                else if (t[0] == 'g') o.chain = atoi(t.c_str() + 1);
            }
            const Code c = make_code(tok[1], L, widths);
            bits = trellis_encode(c, o, rot.data(), rec.data(), M, K);
            if (bits) db = sqnr_db(rot.data(), rec.data(), w.size());
        } else if (tok[0] == "s") {
            ScalarOpt o; o.levels = atoi(tok[1].c_str()); o.bits_per_weight_payload = atof(tok[2].c_str());
            for (size_t i = 3; i < tok.size(); ++i) {
                const std::string & t = tok[i];
                if (t.rfind("sub", 0) == 0) o.sub_bits = atoi(t.c_str() + 3);
                else if (t[0] == 'c') o.sub_cols = atoi(t.c_str() + 1);
                else if (t[0] == 'g') o.sub_range = atof(t.c_str() + 1);
                else if (t == "mt") o.midrise = false;
                else if (t == "d4") o.d4 = true;
                else if (t[0] == 'b') o.fixed_block = atoi(t.c_str() + 1);
            }
            bits = scalar_encode(o, rot.data(), rec.data(), M, K);
            if (bits) db = sqnr_db(rot.data(), rec.data(), w.size());
        }
        if (bits == 0) printf("ROW %s %s NA NA 0\n", tag, v.c_str());
        else printf("ROW %s %s %.5f %.4f %.1f\n", tag, v.c_str(), bits / ((double) M * K), db, omp_get_wtime() - t0);
        fflush(stdout);
        if (rec_path && bits != 0 && a == argc - 1) {
            if (tok[0] != "ref") {
                const int rb = ai4u_rot_size(K);
#pragma omp parallel for
                for (int r = 0; r < M; ++r) for (int b = 0; b < K; b += rb) ai4_unrotate_n(rec.data() + (size_t) r * K + b, rb);
                printf("RECDB %.4f\n", sqnr_db(w.data(), rec.data(), w.size()));
            }
            FILE * o = fopen(rec_path, "wb");
            if (!o || fwrite(rec.data(), 4, rec.size(), o) != rec.size()) { fprintf(stderr, "write %s failed\n", rec_path); return 2; }
            fclose(o);
        }
    }
    return 0;
}
