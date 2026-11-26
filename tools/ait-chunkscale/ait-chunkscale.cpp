// ait-chunkscale: offline (CPU) lab encoder + evaluator for chunk-rule row scales on AITk_U trellis tiles.
//
// The shipped AITk_U unit (ggml.h, types 116/117) stores one fp16 scale per row per 128 K (k + 0.125 bpw). The chunk
// rule groups the n = K/128 units of a row into nb = ceil(n/5) scale blocks of 4 or 5 units (the first n % nb blocks
// get one more): 1152 -> 5+4, 2304 -> 5+5+4+4, 640 -> 5. One fp16 scale per row per block, k + 16 nb / K bpw
// (+0.0278 at K = 1152 / 2304). Tiles, bit streams, level rule and rotation are the AITk_U ones, unchanged; a block is
// laid out like an AITk_U2 block ([16 fp16 row scales][units x 16 tiles]) with a per-block unit count.
//
// This is NOT a ggml type and writes no GGUF. Outputs are lab files only: a TSV of per-cut numbers, and with --sidecar
// the packed slab bytes (both rules) that the evaluator decodes back with the ggml-ai4.h reference decoders.
//
// Encoder: plain MSE Viterbi over the 16-bit trellis in the rotated domain, tail-biting (two passes), per-tile circular
// streams (the shipped container), closed-form scale refit after the encode. The same encoder runs both rules, so the
// difference between the two arms is the scale rule alone. The shipped file's own decode (imatrix-weighted encoder) is
// reported next to them as an anchor.
//
// usage: llama-ait-chunkscale <pack_dir> [--threads N] [--only TAGREGEX-free substring] [--sidecar DIR] [--self-test]
//   pack_dir/manifest.tsv lines: tag k K rows truth.f32 ship.bin   (from ait_chunkscale_pack.py)
#include "ggml.h"
#include "ggml-ai4.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

enum scale_rule { RULE_UNIT = 0, RULE_CHUNK = 1 };

static uint32_t rate_mul(int k) { return k == 2 ? 0xC3CCD12Du : k == 3 ? 0x87D8D12Du : 0xAA73876Bu; }
static float fp16r(float f) { return ai4_fp16_to_fp32(ggml_fp32_to_fp16(f)); }

// units per scale block, left to right
static std::vector<int> scale_blocks(int K, scale_rule rule) {
    const int n = K / 128;
    std::vector<int> v;
    if (rule == RULE_UNIT) {
        v.assign(n, 1);
        return v;
    }
    const int nb = (n + 4) / 5, base = n / nb, extra = n % nb;
    for (int i = 0; i < nb; ++i) {
        v.push_back(base + (i < extra ? 1 : 0));
    }
    return v;
}

static size_t slab_bytes(int K, int k, scale_rule rule) {
    return scale_blocks(K, rule).size() * AI4U_SCALE_BYTES + (size_t) (K / 128) * 16 * AI4U_TILE_BYTES(k);
}

struct code_map {
    int k = 3;
    std::vector<int8_t> lev;   // level per 16-bit state
    double rms = 0;
    explicit code_map(int k_) : k(k_), lev(65536) {
        double sq = 0;
        for (uint32_t s = 0; s < 65536; ++s) {
            lev[s] = (int8_t) aik_level_c(s, rate_mul(k));
            sq += (double) lev[s] * lev[s];
        }
        rms = sqrt(sq / 65536.0);
    }
};

struct vit_work {
    std::vector<float> costs = std::vector<float>(65536), best, err = std::vector<float>(256);
    std::vector<uint16_t> trace;
    uint32_t path[128], path2[128];
};

// one Viterbi pass over a circular 128-weight tile; boundary < 0 = free ends, else the state before the start
static void viterbi(const code_map & c, const float * target, const float * metric, int offset, int64_t boundary,
                    vit_work & wk, uint32_t * path) {
    const int w = c.k, steps = 128;
    const size_t T = (size_t) 1 << (16 - w), G = (size_t) 1 << w;
    wk.trace.resize((size_t) steps * T);
    wk.best.resize(T);
    float * costs = wk.costs.data();
    float * best  = wk.best.data();
    for (int i = 0; i < steps; ++i) {
        const int p = (i + offset) % steps;
        uint16_t * tr = wk.trace.data() + (size_t) i * T;
        if (i == 0) {
            std::fill(best, best + T, boundary < 0 ? 0.0f : INFINITY);
            if (boundary >= 0) {
                best[(size_t) boundary & (T - 1)] = 0.0f;
            }
        } else {
            memcpy(best, costs, T * sizeof(float));
            memset(tr, 0, T * sizeof(uint16_t));
            for (size_t h = 1; h < G; ++h) {
                const float * cand = costs + h * T;
                for (size_t t = 0; t < T; ++t) {
                    if (cand[t] < best[t]) { best[t] = cand[t]; tr[t] = (uint16_t) h; }
                }
            }
        }
        float * e = wk.err.data();
        for (int l = 0; l < 256; ++l) { const float d = (float) (l - 128) - target[p]; e[l] = d * d * metric[p]; }
        const int8_t * lev = c.lev.data();
        for (size_t t = 0; t < T; ++t) {
            const float prior = best[t];
            for (size_t s = t << w; s < (t << w) + G; ++s) { costs[s] = prior + e[lev[s] + 128]; }
        }
    }
    size_t state = boundary >= 0 ? (size_t) boundary : 0;
    if (boundary < 0) {
        for (size_t s = 1; s < 65536; ++s) { if (costs[s] < costs[state]) { state = s; } }
    }
    for (int i = steps - 1; i >= 0; --i) {
        const int p = (i + offset) % steps;
        path[p] = (uint32_t) state;
        if (i) { const size_t t = state >> w; state = t | ((size_t) wk.trace[(size_t) i * T + t] << (16 - w)); }
    }
}

// tile stream: weight n adds the low k bits of its state at stream bits [k n, k n + k), MSB-first per 32-bit word
static void pack_tile(const uint32_t * path, int k, uint32_t * wd) {
    memset(wd, 0, AIK_TILE_WORDS(k) * sizeof(uint32_t));
    for (int n = 0; n < 128; ++n) {
        for (int b = 0; b < k; ++b) {
            if ((path[n] >> (k - 1 - b)) & 1u) {
                const int pos = k * n + b;
                wd[pos >> 5] |= 1u << (31 - (pos & 31));
            }
        }
    }
}

// Encode one rotated 16 x K slab (rows stride K) with the given rule. Writes the packed slab (scale blocks in order, each
// [16 fp16][units x 16 tiles]) and the rotated-domain reconstruction.
static void encode_slab(const code_map & c, scale_rule rule, const float * rot, int K, uint8_t * out, float * rec,
                        vit_work & wk) {
    const std::vector<int> blocks = scale_blocks(K, rule);
    const int k = c.k, tb = AI4U_TILE_BYTES(k);
    std::vector<int8_t> q;
    uint8_t * dst = out;
    int col0 = 0;
    for (int units : blocks) {
        const int cols = units * 128;
        float scales[16], top = 0;
        for (int r = 0; r < 16; ++r) {
            double sum = 0;
            for (int j = 0; j < cols; ++j) { const double v = rot[(size_t) r * K + col0 + j]; sum += v * v; }
            scales[r] = fp16r((float) (sqrt(sum / cols) / c.rms));
            top = std::max(top, scales[r]);
        }
        q.assign((size_t) 16 * cols, 0);
        uint8_t * tiles = dst + AI4U_SCALE_BYTES;
        memset(tiles, 0, (size_t) units * 16 * tb);
        if (top > 0) {
            float metric[128], target[128];
            for (int n = 0; n < 128; ++n) { const float rt = scales[n / 8] / top; metric[n] = rt * rt; }
            for (int ct = 0; ct < cols / 8; ++ct) {
                for (int n = 0; n < 128; ++n) {
                    const int r = n / 8, j = ct * 8 + n % 8;
                    target[n] = scales[r] ? rot[(size_t) r * K + col0 + j] / scales[r] : 0.0f;
                }
                viterbi(c, target, metric, 63, -1, wk, wk.path);
                viterbi(c, target, metric, 0, wk.path[127], wk, wk.path2);
                for (int n = 0; n < 128; ++n) { q[(size_t) (n / 8) * cols + ct * 8 + n % 8] = c.lev[wk.path2[n]]; }
                pack_tile(wk.path2, k, (uint32_t *) (tiles + (size_t) ct * tb));
            }
            for (int r = 0; r < 16; ++r) {   // closed-form refit
                double num = 0, den = 0;
                for (int j = 0; j < cols; ++j) {
                    const double v = q[(size_t) r * cols + j];
                    num += v * rot[(size_t) r * K + col0 + j];
                    den += v * v;
                }
                if (den > 0) { scales[r] = fp16r((float) (num / den)); }
            }
        }
        uint16_t * dh = (uint16_t *) dst;
        for (int r = 0; r < 16; ++r) {
            dh[r] = ggml_fp32_to_fp16(top > 0 ? scales[r] : 0.0f);
            for (int j = 0; j < cols; ++j) {
                rec[(size_t) r * K + col0 + j] = ai4_fp16_to_fp32(dh[r]) * q[(size_t) r * cols + j];
            }
        }
        dst += AI4U_SCALE_BYTES + (size_t) units * 16 * tb;
        col0 += cols;
    }
}

// reference decode of a packed slab (either rule) to the rotated domain, through the ggml-ai4.h decoders
static void decode_slab_rotated(int k, scale_rule rule, const uint8_t * src, int K, float * dst) {
    if (rule == RULE_UNIT) {
        aik_dequantize_slab_rotated_c(k, rate_mul(k), src, dst, K);
        return;
    }
    int col0 = 0;
    for (int units : scale_blocks(K, rule)) {
        aik_dequantize_block_v2_rotated(k, rate_mul(k), src, dst + col0, K, units);
        src += AI4V2_BLOCK_BYTES_N(k, units);
        col0 += units * 128;
    }
}

static void rotate_rows(const float * w, float * out, int rows, int K) {
    const int rb = ai4u_rot_size(K);
    const float norm = ai4_rot_norm(rb);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < K; b += rb) {
            float * o = out + (size_t) r * K + b;
            for (int i = 0; i < rb; ++i) { o[i] = ai4_sign_neg(i) ? -w[(size_t) r * K + b + i] : w[(size_t) r * K + b + i]; }
            ai4_fwht_n(o, rb);
            for (int i = 0; i < rb; ++i) { o[i] *= norm; }
        }
    }
}

static void unrotate_rows(float * x, int rows, int K) {
    const int rb = ai4u_rot_size(K);
    for (int r = 0; r < rows; ++r) { for (int b = 0; b < K; b += rb) { ai4_unrotate_n(x + (size_t) r * K + b, rb); } }
}

struct err_acc { double sig = 0, err = 0; };
static void acc(err_acc & a, const float * ref, const float * x, size_t n) {
    for (size_t i = 0; i < n; ++i) { const double d = (double) ref[i] - x[i]; a.sig += (double) ref[i] * ref[i]; a.err += d * d; }
}
static double db(const err_acc & a) { return 10.0 * log10(a.sig / (a.err > 0 ? a.err : 1e-300)); }

struct cut {
    std::string tag, truth, ship;
    int k = 0, K = 0, rows = 0;
};

struct cut_result {
    err_acc ship, unit, chunk;
    bool pack_ok = true;
};

static bool read_file(const std::string & p, std::vector<uint8_t> & b, size_t want) {
    std::ifstream f(p, std::ios::binary);
    b.assign(want, 0);
    return f && f.read((char *) b.data(), (std::streamsize) want) && (size_t) f.gcount() == want;
}

static bool run_cut(const cut & ct, int n_threads, const std::string & sidecar, cut_result & res) {
    std::vector<uint8_t> tb, sb;
    const size_t n = (size_t) ct.rows * ct.K, ub = slab_bytes(ct.K, ct.k, RULE_UNIT), cb = slab_bytes(ct.K, ct.k, RULE_CHUNK);
    const int nslab = ct.rows / 16;
    if (!read_file(ct.truth, tb, n * sizeof(float)) || !read_file(ct.ship, sb, (size_t) nslab * ub)) {
        fprintf(stderr, "%s: cannot read %s / %s\n", ct.tag.c_str(), ct.truth.c_str(), ct.ship.c_str());
        return false;
    }
    const float * truth = (const float *) tb.data();
    std::vector<float> rot(n), rec_u(n), rec_c(n), dec(n), ship(n);
    std::vector<uint8_t> pu((size_t) nslab * ub), pc((size_t) nslab * cb);
    rotate_rows(truth, rot.data(), ct.rows, ct.K);
    const code_map c(ct.k);
    // jobs: (slab, rule)
    std::atomic<int> next{0};
    auto worker = [&]() {
        vit_work wk;
        for (int j; (j = next.fetch_add(1)) < 2 * nslab; ) {
            const int sl = j / 2;
            const scale_rule rule = (j & 1) ? RULE_CHUNK : RULE_UNIT;
            const size_t off = (size_t) sl * 16 * ct.K;
            encode_slab(c, rule, rot.data() + off, ct.K, (rule ? pc.data() + sl * cb : pu.data() + sl * ub),
                        (rule ? rec_c.data() : rec_u.data()) + off, wk);
        }
    };
    std::vector<std::thread> th;
    for (int t = 0; t < n_threads; ++t) { th.emplace_back(worker); }
    for (auto & t : th) { t.join(); }
    // the packed bytes must decode to exactly the encoder's reconstruction (both rules)
    for (int rule = 0; rule < 2; ++rule) {
        for (int sl = 0; sl < nslab; ++sl) {
            const size_t off = (size_t) sl * 16 * ct.K;
            decode_slab_rotated(ct.k, (scale_rule) rule, rule ? pc.data() + sl * cb : pu.data() + sl * ub, ct.K, dec.data() + off);
        }
        const float * rec = rule ? rec_c.data() : rec_u.data();
        for (size_t i = 0; i < n; ++i) { if (!(dec[i] == rec[i])) { res.pack_ok = false; break; } }   // == : 0 * level may be -0
    }
    for (int sl = 0; sl < nslab; ++sl) {
        aik_dequantize_slab_c(ct.k, rate_mul(ct.k), sb.data() + (size_t) sl * ub, ship.data() + (size_t) sl * 16 * ct.K, ct.K);
    }
    unrotate_rows(rec_u.data(), ct.rows, ct.K);
    unrotate_rows(rec_c.data(), ct.rows, ct.K);
    acc(res.ship, truth, ship.data(), n);
    acc(res.unit, truth, rec_u.data(), n);
    acc(res.chunk, truth, rec_c.data(), n);
    if (!sidecar.empty()) {
        for (int rule = 0; rule < 2; ++rule) {
            const std::string p = sidecar + "/" + ct.tag + (rule ? ".chunk.bin" : ".unit.bin");
            std::ofstream f(p, std::ios::binary);
            const std::vector<uint8_t> & b = rule ? pc : pu;
            f.write((const char *) b.data(), (std::streamsize) b.size());
        }
    }
    return true;
}

// synthetic check: a Gaussian 32 x K slab pair, packed bytes decode back bit-exactly under both rules
static int self_test() {
    int bad = 0;
    for (int k : { 3, 4 }) {
        for (int K : { 1152, 2304 }) {
            uint64_t x = 0x9E3779B97F4A7C15ull ^ (uint64_t) (k * 7919 + K);
            std::vector<float> w((size_t) 16 * K), rot(w.size()), rec(w.size()), dec(w.size());
            for (float & v : w) {
                x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                v = (float) (((x >> 11) * (1.0 / 9007199254740992.0)) - 0.5) * 0.04f;
            }
            rotate_rows(w.data(), rot.data(), 16, K);
            const code_map c(k);
            vit_work wk;
            for (int rule = 0; rule < 2; ++rule) {
                std::vector<uint8_t> pk(slab_bytes(K, k, (scale_rule) rule));
                encode_slab(c, (scale_rule) rule, rot.data(), K, pk.data(), rec.data(), wk);
                decode_slab_rotated(k, (scale_rule) rule, pk.data(), K, dec.data());
                err_acc a; acc(a, rot.data(), rec.data(), rec.size());
                const bool ok = memcmp(dec.data(), rec.data(), rec.size() * sizeof(float)) == 0 && db(a) > 3.0 * k;
                printf("SELFTEST k=%d K=%d rule=%s bytes=%zu sqnr=%.3f dB pack=%s\n", k, K, rule ? "chunk" : "unit",
                       pk.size(), db(a), ok ? "OK" : "FAIL");
                bad += !ok;
            }
        }
    }
    return bad;
}

int main(int argc, char ** argv) {
    std::string pack, only, sidecar;
    int n_threads = (int) std::max(1u, std::thread::hardware_concurrency());
    bool st = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) { n_threads = atoi(argv[++i]); }
        else if (a == "--only" && i + 1 < argc) { only = argv[++i]; }
        else if (a == "--sidecar" && i + 1 < argc) { sidecar = argv[++i]; }
        else if (a == "--self-test") { st = true; }
        else if (pack.empty()) { pack = a; }
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (st) {
        const int bad = self_test();
        printf("SELFTEST %s\n", bad ? "FAIL" : "PASS");
        if (pack.empty()) { return bad ? 1 : 0; }
        if (bad) { return 1; }
    }
    if (pack.empty()) {
        fprintf(stderr, "usage: %s <pack_dir> [--threads N] [--only SUBSTR] [--sidecar DIR] [--self-test]\n", argv[0]);
        return 2;
    }
    std::ifstream mf(pack + "/manifest.tsv");
    if (!mf) { fprintf(stderr, "no %s/manifest.tsv\n", pack.c_str()); return 2; }
    std::vector<cut> cuts;
    for (std::string line; std::getline(mf, line); ) {
        if (line.empty() || line[0] == '#') { continue; }
        std::istringstream ss(line);
        cut ct;
        ss >> ct.tag >> ct.k >> ct.K >> ct.rows >> ct.truth >> ct.ship;
        if (!ss || ct.K % 128 || ct.rows % 16 || (ct.k != 3 && ct.k != 4)) { fprintf(stderr, "bad line: %s\n", line.c_str()); return 2; }
        ct.truth = pack + "/" + ct.truth; ct.ship = pack + "/" + ct.ship;
        if (only.empty() || ct.tag.find(only) != std::string::npos) { cuts.push_back(ct); }
    }
    printf("#ROW tag k K rows bpw_unit bpw_chunk dB_ship dB_unit dB_chunk dB_chunk-unit mse_chunk/unit pack\n");
    struct grp { err_acc u, c; int n = 0; double wts = 0; };
    std::vector<std::pair<std::string, grp>> groups;
    int bad = 0;
    for (const cut & ct : cuts) {
        cut_result r;
        if (!run_cut(ct, n_threads, sidecar, r)) { ++bad; continue; }
        const double bu = 8.0 * slab_bytes(ct.K, ct.k, RULE_UNIT) / (16.0 * ct.K), bc = 8.0 * slab_bytes(ct.K, ct.k, RULE_CHUNK) / (16.0 * ct.K);
        printf("ROW %s %d %d %d %.5f %.5f %.4f %.4f %.4f %+.4f %.5f %s\n", ct.tag.c_str(), ct.k, ct.K, ct.rows, bu, bc,
               db(r.ship), db(r.unit), db(r.chunk), db(r.chunk) - db(r.unit), r.chunk.err / r.unit.err, r.pack_ok ? "OK" : "FAIL");
        fflush(stdout);
        bad += !r.pack_ok;
        const std::string key = "k" + std::to_string(ct.k) + "_K" + std::to_string(ct.K);
        auto it = std::find_if(groups.begin(), groups.end(), [&](const auto & g) { return g.first == key; });
        if (it == groups.end()) { groups.push_back({key, grp()}); it = groups.end() - 1; }
        // per-cut relative errors so tensors of different magnitude weigh equally
        it->second.u.err += r.unit.err / r.unit.sig; it->second.c.err += r.chunk.err / r.chunk.sig; it->second.n++;
    }
    for (const auto & g : groups) {
        printf("SUM %s cuts %d mean_rel_mse unit %.6e chunk %.6e ratio %.5f (%+.4f dB)\n", g.first.c_str(), g.second.n,
               g.second.u.err / g.second.n, g.second.c.err / g.second.n, g.second.c.err / g.second.u.err,
               10.0 * log10(g.second.u.err / g.second.c.err));
    }
    printf("DONE cuts %zu bad %d\n", cuts.size(), bad);
    return bad ? 1 : 0;
}
