// FITQ conformance: decodes the format's published vector folders and compares with their
// expected digests. Usage: test-fitq <vectors_dir>
//   <vectors_dir> holds EXPECTED.json, single/, sharded/, block_float/, e2e_256x512/
// e2e_256x512/x.f32 (the 4x512 input, raw float32) is needed for the product check:
//   python3 -c "import zipfile,sys;d=zipfile.ZipFile('e2e_reference.npz').read('X.npy');open('x.f32','wb').write(d[10+int.from_bytes(d[8:10],'little'):])"
#include "llama-fitq-reader.h"
#include "llama-safetensors.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include "llama-sha256.h"
#include "ggml-fitq.h"

#include <cmath>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using json = nlohmann::json;

static int n_fail = 0;
static int n_ok   = 0;

static void check(bool ok, const std::string & what) {
    if (ok) {
        n_ok++;
    } else {
        n_fail++;
        printf("FAIL %s\n", what.c_str());
    }
}

static std::string sha(const void * p, size_t n) {
    static const char * x = "0123456789abcdef";
    std::string s;
    for (uint8_t b : llama_sha256_digest(p, n)) {
        s += x[b >> 4];
        s += x[b & 15];
    }
    return s;
}

static json load(const std::string & p) {
    std::ifstream f(p);
    return json::parse(f);
}

static bool same_first(const json & want, const std::vector<float> & v) {
    for (size_t i = 0; i < want.size(); i++) {
        if (!want[i].is_number() || i >= v.size() || (float) want[i].get<double>() != v[i]) {
            return false;
        }
    }
    return true;
}

static std::vector<float> from_b64(const std::string & s) {
    std::vector<uint8_t> out;
    uint32_t acc = 0;
    int bits = 0;
    for (char c : s) {
        const char * a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        const char * p = c ? strchr(a, c) : nullptr;
        if (!p) {
            continue;
        }
        acc = (acc << 6) | (uint32_t) (p - a);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back((uint8_t) (acc >> bits));
        }
    }
    std::vector<float> f(out.size()/4);
    memcpy(f.data(), out.data(), f.size()*4);
    return f;
}

// whole blocks of a matrix record moved around: the decode must move exactly the same way
static void check_select(const std::vector<uint8_t> & blob, const std::string & id) {
    const ggml_fitq_hdr * h = ggml_fitq_record(blob.data(), 0);
    if (h->kind != GGML_FITQ_PACKED && h->kind != GGML_FITQ_PLAIN8) {
        return;
    }
    const uint32_t gr = std::max<uint32_t>(16, h->rot_out), gc = std::max<uint32_t>(16, h->rot_in);
    if (h->N % gr || h->K % gc) {
        return;
    }
    std::vector<uint32_t> rows, cols;
    for (uint32_t i = 0; i < h->N; i++) {
        rows.push_back((h->N/gr - 1 - i/gr)*gr + i%gr); // row blocks in reverse order
    }
    rows.resize(h->N > gr ? h->N - gr : h->N);          // and one of them dropped
    for (uint32_t i = 0; i < h->K; i++) {
        cols.push_back((h->K/gc - 1 - i/gc)*gc + i%gc);
    }
    const auto moved = llama_fitq_reader::select(blob, rows, cols);
    const ggml_fitq_hdr * m = ggml_fitq_record(moved.data(), 0);
    std::vector<float> a((size_t) h->N*h->K), b((size_t) m->N*m->K);
    ggml_fitq_record_to_float(h, a.data(), 0);
    ggml_fitq_record_to_float(m, b.data(), 0);
    bool ok = m->N == rows.size() && m->K == h->K;
    for (size_t n = 0; ok && n < rows.size(); n++) {
        for (size_t k = 0; k < cols.size(); k++) {
            ok = ok && std::memcmp(&b[n*h->K + k], &a[(size_t) rows[n]*h->K + cols[k]], 4) == 0;
        }
    }
    check(ok, id + " select");
}

// GET_ROWS on the CPU: every id of a list has to give its own row, for any number of threads
static void check_lookup(std::vector<uint8_t> & blob, const std::vector<float> & w, const std::string & id) {
    const ggml_fitq_hdr * h = ggml_fitq_record(blob.data(), 0);
    const int32_t rows[6] = { 0, (int32_t) h->N - 1, 1, 2, (int32_t) h->N/2, 1 };
    for (int n_threads : { 1, 4 }) {
        ggml_context * ctx = ggml_init({ 1u << 20, nullptr, true });
        ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_FITQ_ROWS, h->K, h->N, 1, (int64_t) blob.size());
        ggml_tensor * i = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 3);
        ggml_tensor * j = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 6);
        ggml_tensor * y[2] = { ggml_get_rows(ctx, a, i), ggml_get_rows(ctx, a, j) };
        std::vector<float> out[2] = { std::vector<float>((size_t) 3*h->K, NAN), std::vector<float>((size_t) 6*h->K, NAN) };
        a->data = blob.data();
        i->data = j->data = (void *) rows;
        ggml_cgraph * gf = ggml_new_graph(ctx);
        for (int k = 0; k < 2; k++) {
            y[k]->data = out[k].data();
            ggml_build_forward_expand(gf, y[k]);
        }
        ggml_cplan plan = ggml_graph_plan(gf, n_threads, nullptr);
        std::vector<uint8_t> work(plan.work_size + 64);
        plan.work_data = work.data();
        bool ok = ggml_graph_compute(gf, &plan) == GGML_STATUS_SUCCESS;
        for (const auto & o : out) {
            for (size_t r = 0; ok && r < o.size()/h->K; r++) {
                ok = memcmp(&o[r*h->K], &w[(size_t) rows[r]*h->K], h->K*sizeof(float)) == 0;
            }
        }
        check(ok, id + " lookup of several rows, threads " + std::to_string(n_threads));
        ggml_free(ctx);
    }
}

static void check_folder(const std::string & dir, const json & want) {
    llama_fitq_reader r;
    r.open(dir);
    check(r.manifest.at("meta").at("weights_sha256") == want.at("weights_sha256"), dir + " weights_sha256");
    check(r.tensors().size() == want.at("tensors").size(), dir + " tensor count");

    for (const auto & item : want.at("tensors").items()) {
        const std::string name = item.key();
        const json & e = item.value();
        const std::string id = dir + " " + name;
        const json & rec = r.record(name);
        const std::string kind = rec.at("kind");

        if (kind == "signs") {
            const auto bits = r.parts(name).at("bits");
            const size_t n = rec.at("n");
            std::vector<uint8_t> neg(n);
            for (size_t i = 0; i < n; i++) {
                neg[i] = (bits[i/8] >> (i % 8)) & 1;
            }
            check(sha(neg.data(), n) == e.at("neg_sha256"), id + " signs");
        } else if (kind == "exact") {
            const auto data = r.parts(name).at("data");
            check(sha(data.data(), data.size()) == e.at("raw_sha256"), id + " raw");
            if (rec.contains("block_float")) {
                int64_t N, K;
                const auto v = r.block_float(name, N, K);
                check(sha(v.data(), v.size()*4) == e.at("values_f32_sha256"), id + " block_float values");
                check(same_first(e.at("first16"), v), id + " block_float first16");
            }
        } else {
            const auto blob = r.blob(name);
            check_select(blob, name);
            const auto shape = rec.at("shape").get<std::vector<uint32_t>>();
            check(ggml_fitq_check(blob.data(), blob.size(), shape[1], shape[0], 1, kind == "packedrow" || kind == "int8row") == nullptr, id + " blob check");
            const ggml_fitq_hdr * h = ggml_fitq_record(blob.data(), 0);
            std::vector<float> w((size_t) h->N*h->K);
            if (kind == "packedrow" || kind == "int8row") {
                for (uint32_t i = 0; i < h->N; i++) {
                    ggml_fitq_record_row(h, i, w.data() + (size_t) i*h->K);
                }
                check(sha(w.data(), w.size()*4) == e.at("values_f32_sha256"), id + " values");
                check(same_first(e.at("first16"), w), id + " first16");
                auto copy = blob;
                check_lookup(copy, w, id);
            } else {
                ggml_fitq_record_to_float(h, w.data(), 1);
                check(sha(w.data(), w.size()*4) == e.at("rotated_f32_sha256"), id + " rotated");
                check(same_first(e.at("first16_rotated"), w), id + " first16_rotated");
                ggml_fitq_record_to_float(h, w.data(), 0);
                if (sha(w.data(), w.size()*4) == e.at("orig_f32_sha256")) {
                    check(true, id);
                } else {
                    // the format allows a row-wise rounding difference of 2^-22 in the original basis
                    const auto ref = from_b64(e.at("orig_f32_b64"));
                    bool ok = ref.size() == w.size();
                    for (uint32_t n = 0; ok && n < h->N; n++) {
                        float d = 0, m = 0;
                        for (uint32_t k = 0; k < h->K; k++) {
                            d = std::fmax(d, std::fabs(w[(size_t) n*h->K + k] - ref[(size_t) n*h->K + k]));
                            m = std::fmax(m, std::fabs(ref[(size_t) n*h->K + k]));
                        }
                        ok = d <= std::ldexp(m, -22);
                    }
                    check(ok, id + " orig");
                }
            }
        }
    }
}

// the folder as the model loader opens it: index, all shards, every tensor readable
static void check_registry(const std::string & dir) {
    const auto reg = llama_safetensors_registry::load(std::filesystem::path(dir));
    llama_fitq_reader r;
    r.open(dir);
    for (const auto & item : r.tensors().items()) {
        const std::string & name = item.key();
        const std::string kind = item.value().at("kind").get<std::string>();
        if (kind == "signs") {
            continue;
        }
        const auto * t = reg.find(name);
        check(t != nullptr && !reg.read(*t).empty(), dir + " " + name + " through the registry");
    }
    check(reg.find("__fitq_shard_pad") == nullptr, dir + " padding stays out of the registry");
}

static void check_e2e(const std::string & dir) {
    llama_fitq_reader r;
    r.open(dir);
    const json e = load(dir + "/e2e_expected.json");
    const int M = e.at("batch"), N = e.at("shape")[0], K = e.at("shape")[1];
    std::vector<float> x((size_t) M*K);
    std::ifstream f(dir + "/x.f32", std::ios::binary);
    f.read((char *) x.data(), x.size()*4);
    check((bool) f, "e2e: x.f32 missing (see the head of this file)");
    if (!f) {
        return;
    }
    int codes = 0;
    for (const auto & item : e.at("codes").items()) {
        const auto blob = r.blob(item.value().at("tensor").get<std::string>());
        const ggml_fitq_hdr * h = ggml_fitq_record(blob.data(), 0);
        std::vector<char> work(ggml_fitq_mul_work_size(h, M));
        std::vector<float> y((size_t) M*N);
        const uint32_t nb = ggml_fitq_mul_blocks(h);
        // two shares, as two threads would take them
        ggml_fitq_record_mul(h, x.data(), M, K, y.data(), N, 0, nb/2, work.data());
        ggml_fitq_record_mul(h, x.data(), M, K, y.data(), N, nb/2, nb, work.data());
        check(sha(y.data(), y.size()*4) == item.value().at("y_a8_sha256"), "e2e product " + item.key());
        codes++;
    }
    check(codes == GGML_FITQ_N_CODES_20, "e2e code count");
}

// planted control: one flipped weight bit must be caught by the digest and must change the decode
static void check_control(const std::string & dir, const std::string & tmp) {
    namespace fs = std::filesystem;
    fs::remove_all(tmp);
    fs::copy(dir, tmp, fs::copy_options::recursive);
    llama_fitq_reader r;
    r.open(tmp);
    std::string name;
    for (const auto & item : r.tensors().items()) {
        if (item.value().at("kind") == "packed") {
            name = item.key();
            break;
        }
    }
    auto blob = r.blob(name);
    const ggml_fitq_hdr * h = ggml_fitq_record(blob.data(), 0);
    std::vector<float> w0((size_t) h->N*h->K), w1(w0.size());
    ggml_fitq_record_to_float(h, w0.data(), 1);
    blob[(size_t) ((const uint8_t *) h - blob.data()) + h->off_streams] ^= 1;
    ggml_fitq_record_to_float(h, w1.data(), 1);
    check(sha(w0.data(), w0.size()*4) != sha(w1.data(), w1.size()*4), "control: flipped bit does not change the decode");

    const auto & rec = r.record(name);
    const auto & part = r.shard_parts.at(rec.at("shard").get<size_t>()).at(rec.at("parts").at("streams").get<std::string>());
    {
        std::fstream f(r.shard_files.at(part.shard), std::ios::binary | std::ios::in | std::ios::out);
        char c = 0;
        f.seekg((std::streamoff) part.offset);
        f.get(c);
        f.seekp((std::streamoff) part.offset);
        f.put((char) (c ^ 1));
    }
    bool caught = false;
    try {
        r.blob(name);
    } catch (const std::exception &) {
        caught = true;
    }
    check(caught, "control: flipped bit in the file is accepted");
    fs::remove_all(tmp);
}

static bool open_throws(const std::string & dir) {
    try {
        llama_fitq_reader r;
        r.open(dir);
    } catch (const std::exception &) {
        return true;
    }
    return false;
}

// damaged files and damaged blobs must all be refused
static void check_damage(const std::string & dir, const std::string & tmp) {
    namespace fs = std::filesystem;
    auto fresh = [&]() {
        fs::remove_all(tmp);
        fs::copy(dir, tmp, fs::copy_options::recursive);
    };
    fresh();
    llama_fitq_reader r;
    r.open(tmp);
    std::string name;
    for (const auto & item : r.tensors().items()) {
        if (item.value().at("kind") == "packed") {
            name = item.key();
            break;
        }
    }
    const auto good  = r.blob(name);
    const auto shard = r.shard_files.at(r.record(name).at("shard").get<size_t>());
    const auto shape = r.record(name).at("shape").get<std::vector<uint32_t>>();
    const uint32_t N = shape[0], K = shape[1];

    fs::resize_file(shard, fs::file_size(shard) - 1);
    check(open_throws(tmp), "damage: truncated file is accepted");

    // the last data offset of the header made larger than the file, without changing any length
    fresh();
    {
        std::fstream f(shard, std::ios::binary | std::ios::in | std::ios::out);
        uint64_t len = 0;
        f.read((char *) &len, 8);
        std::string h(len, ' ');
        f.read(&h[0], (std::streamsize) len);
        const size_t end = h.find(']', h.rfind("\"data_offsets\""));
        for (size_t i = end; i-- > 0 && h[i] >= '0' && h[i] <= '9';) {
            h[i] = '9';
        }
        f.seekp(8);
        f.write(h.data(), (std::streamsize) len);
    }
    check(open_throws(tmp), "damage: data offsets past the end are accepted");
    fresh();
    {
        std::ofstream f(tmp + "/fitq_manifest.json", std::ios::binary | std::ios::trunc);
        f << "{\"a\":" << std::string(100000, '[') << std::string(100000, ']') << "}";
    }
    check(open_throws(tmp), "damage: deeply nested manifest is accepted");
    fs::remove_all(tmp);

    const size_t table = ggml_fitq_table_bytes(1);
    auto refused = [&](const std::vector<uint8_t> & b, uint32_t k, uint32_t n, uint32_t n_exp) {
        return ggml_fitq_check(b.data(), b.size(), k, n, n_exp, 0) != nullptr;
    };
    check(!refused(good, K, N, 1), "damage: the undamaged blob is refused");
    auto with_hdr = [&](void (* edit)(ggml_fitq_hdr &)) {
        auto b = good;
        ggml_fitq_hdr h;
        memcpy(&h, b.data() + table, sizeof(h));
        edit(h);
        memcpy(b.data() + table, &h, sizeof(h));
        return b;
    };

    auto b = good;
    ggml_fitq_table_set(b.data(), 0, 0x7fffffff0000ull);
    check(refused(b, K, N, 1), "damage: record offset past the end");
    ggml_fitq_table_set(b.data(), 0, 0);
    check(refused(b, K, N, 1), "damage: record offset inside the table");
    check(refused(good, K, N, 2) && refused(good, K, N, 0), "damage: wrong record count");
    b = good;
    ((ggml_fitq_table *) b.data())->n_records = 0x40000000u;
    check(refused(b, K, N, 0x40000000u), "damage: huge record count");
    b = good;
    b.resize(b.size() - GGML_FITQ_ALIGN);
    check(refused(b, K, N, 1), "damage: short blob");
    check(refused(with_hdr([](ggml_fitq_hdr & h) { h.code = 200; }), K, N, 1), "damage: unknown code");
    check(refused(with_hdr([](ggml_fitq_hdr & h) { h.off_streams = 0xFFFFFF00u; }), K, N, 1), "damage: stream offset");
    check(refused(with_hdr([](ggml_fitq_hdr & h) { h.off_srow += 256; }), K, N, 1), "damage: s_row offset");
    check(refused(with_hdr([](ggml_fitq_hdr & h) { h.off_sign_in = 0xFFFFFF00u; }), K, N, 1), "damage: sign offset");
    check(refused(with_hdr([](ggml_fitq_hdr & h) { h.W = 1000000; }), K, N, 1), "damage: words per tile");
    check(refused(with_hdr([](ggml_fitq_hdr & h) { h.bytes = 0xFFFFFF00u; }), K, N, 1), "damage: record size");
    check(refused(with_hdr([](ggml_fitq_hdr & h) { h.K = h.N = 0x7FFFFFF0u; }), 0x7FFFFFF0u, 0x7FFFFFF0u, 1), "damage: overflowing sizes");
    check(ggml_fitq_record_init(nullptr, GGML_FITQ_PLAIN8, -1, 0xFFFFFFF0u, 0xFFFFFFF0u, 1.0f, 1, 1, 128) == 0 &&
          ggml_fitq_record_init(nullptr, GGML_FITQ_PACKED, 0, 0x7FFFFFF0u, 0x7FFFFFF0u, 1.0f, 1, 1, 128) == 0,
          "damage: overflowing shape has a size");
    for (int rot : { 2, 4, 8 }) {
        const size_t size = ggml_fitq_record_init(nullptr, GGML_FITQ_PACKED, 0, 32, 32, 1.0f, 1, rot, 128);
        std::vector<uint8_t> v(table + size);
        ggml_fitq_table_init(v.data(), 1);
        ggml_fitq_table_set(v.data(), 0, table);
        ggml_fitq_record_init(v.data() + table, GGML_FITQ_PACKED, 0, 32, 32, 1.0f, 1, rot, 128);
        check(size != 0 && refused(v, 32, 32, 1), "damage: output rotation " + std::to_string(rot));
    }
    {
        const auto * h = ggml_fitq_record(good.data(), 0);
        std::vector<float> x(K, 1.0f), y(N);
        std::vector<char> work(ggml_fitq_mul_work_size(h, 1));
        x[0] = NAN;
        if (h->rot_in > 1) {
            ggml_fitq_record_mul(h, x.data(), 1, K, y.data(), N, 0, ggml_fitq_mul_blocks(h), work.data());
            check(std::isnan(y[0]), "damage: a NaN activation is hidden");
        }
    }
    check(ggml_fitq_check(good.data(), good.size(), K, N, 1, 1) != nullptr, "damage: matrix accepted as a row table");
}

// ---- FITQ 1.0 files and GGUF forms, on made-up files with known content ----

struct ref10 { const char * name; int L, kS, fb, sc, delta, fam; float centre; int W; }; // fam: 0 byte hash, 1 two, 2 three nibbles
static const ref10 REF10[7] = {
    {"t2",   32,  8, 0, 1, 0, 0, 32347.0f/256, 16}, {"t2p5", 32, 10, 0, 1, 0, 0, 32347.0f/256, 20},
    {"t3",   32, 12, 0, 1, 0, 0, 32347.0f/256, 24}, {"t3p5", 24,  6, 2, 1, 4, 1, 21.0f, 28},
    {"t4",   32,  8, 2, 1, 4, 2, 28.5f, 32},        {"t5",   32,  8, 3, 4, 7, 2, 114.5f, 40},
    {"t6",   32,  8, 4, 4, 3, 2, 112.5f, 48},
};

// a ring of 256 values, bit by bit
static void ref10_tile(const ref10 & c, const uint32_t * w, uint8_t * q) {
    static const uint32_t KT[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
    static const uint32_t K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
    static const uint32_t K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
    const int bits = 64*c.kS;
    const uint32_t * wf = w + bits/32;
    for (int t = 0; t < 64; t++) {
        uint32_t st = 0;
        for (int i = 0; i < c.L; i++) {
            const int p = ((t + 1)*c.kS - c.L + i + bits) % bits;
            st = st << 1 | ((w[p/32] >> (31 - p%32)) & 1u);
        }
        for (int e = 0; e < 4; e++) {
            const int sh = 8*e;
            uint32_t v, f = 0;
            if (c.fam == 0) {
                const uint32_t r = st*KT[t%4];
                v = (((r & 0x87878787u)*0x11u + r) >> sh) & 255u;
            } else {
                const uint32_t a = (st*K0[t%4]) >> sh, b = (st*K1[t%4]) >> sh;
                v = (a & 15) + ((a >> 4) & 15) + (c.fam == 2 ? (b & 15) : 0);
            }
            const int m = t%8, g = 3*(t/8);
            if (c.fb == 2) f = (wf[t/4] >> (sh + 2*(t%4))) & 3;
            if (c.fb == 4) f = (wf[t/2] >> (sh + 4*(t%2))) & 15;
            if (c.fb == 3) {
                f = m < 6  ? (wf[g + m/2] >> (sh + 3*(m%2))) & 7 :
                    m == 6 ? ((wf[g] >> (sh + 6)) & 3) | (((wf[g + 1] >> (sh + 6)) & 1) << 2) :
                             ((wf[g + 1] >> (sh + 7)) & 1) | (((wf[g + 2] >> (sh + 6)) & 3) << 1);
            }
            q[4*t + e] = (uint8_t) (c.sc*v + c.delta*f);
        }
    }
}

struct made_v1 {
    json tensors = json::object();
    std::string data;
    json meta; // left out of the header when null
    void add(const std::string & name, json rec, const std::vector<std::pair<std::string, std::string>> & parts) {
        for (const auto & p : parts) {
            rec["parts"][p.first] = { data.size(), p.second.size() };
            data += p.second;
        }
        tensors[name] = rec;
    }
    void write(const std::string & path, uint32_t version = 1, const char * magic = "FITQ", size_t cut = 0) const {
        json root = { { "tensors", tensors } };
        if (!meta.is_null()) {
            root["meta"] = meta;
        }
        const std::string h = root.dump();
        const uint64_t n = h.size();
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write(magic, 4);
        f.write((const char *) &version, 4);
        f.write((const char *) &n, 8);
        f << h << data.substr(0, data.size() - cut);
    }
};

template <typename T> static std::string bytes(const std::vector<T> & v) {
    return std::string((const char *) v.data(), v.size()*sizeof(T));
}

static bool v1_throws(const std::string & path, const std::string & name) {
    try {
        llama_fitq_reader r;
        r.open(path);
        r.blob(name);
    } catch (const std::exception &) {
        return true;
    }
    return false;
}

static void check_v1(const std::string & tmp) {
    namespace fs = std::filesystem;
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    uint32_t rng = 12345;
    auto next = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };

    const int N = 48, K = 32; // 3 x 2 tiles: a wrong tile order cannot pass
    const std::vector<uint16_t> s16 = [&]() {
        std::vector<uint16_t> v(N);
        for (int i = 0; i < N; i++) v[i] = (uint16_t) (0x3400 + 37*i); // FP16 values from 0.25 up
        return v;
    }();
    made_v1 m;
    std::vector<std::vector<uint32_t>> streams;
    for (const ref10 & c : REF10) {
        std::vector<uint32_t> w((size_t) (N/16)*(K/16)*c.W);
        for (auto & x : w) x = next();
        streams.push_back(w);
        m.add(c.name, { { "kind", "packed" }, { "shape", { N, K } }, { "code", c.name }, { "unit", 0.125 } },
              { { "streams", bytes(w) }, { "s_row", bytes(s16) } });
    }
    std::vector<uint8_t> u8((size_t) N*K);
    for (auto & x : u8) x = (uint8_t) next();
    m.add("plain", { { "kind", "plain8" }, { "shape", { N, K } } }, { { "u8", bytes(u8) }, { "s_row", bytes(s16) } });
    m.add("rows", { { "kind", "int8row" }, { "shape", { N, K } } }, { { "u8", bytes(u8) }, { "scale", bytes(s16) } });
    std::vector<uint32_t> rw((size_t) N*ggml_fitq_row_words(ggml_fitq_code_by_name("t4"), 256));
    for (auto & x : rw) x = next();
    m.add("prow", { { "kind", "packedrow" }, { "shape", { N, 256 } }, { "code", "t4" }, { "unit", 0.25 } },
          { { "streams", bytes(rw) }, { "scale", bytes(s16) } });
    const std::vector<float> vec = { 1.0f, -2.0f, 3.5f };
    m.add("norm", { { "kind", "exact" }, { "shape", { 3 } }, { "dtype", "F32" } }, { { "data", bytes(vec) } });
    m.add("signs", { { "kind", "signs" }, { "shape", { K } } }, { { "bits", bytes(std::vector<uint32_t>{ 0x5A5A0F0Fu }) } });
    m.add("rot", { { "kind", "plain8" }, { "shape", { N, K } }, { "rot_in", 16 }, { "sign_in", "signs" } },
          { { "u8", bytes(u8) }, { "s_row", bytes(s16) } });
    const std::string file = tmp + "/model.fitq";
    m.write(file);

    llama_fitq_reader r;
    r.open(tmp); // the folder that holds one .fitq
    check(r.version == 1 && r.a8_block == 0, "v1: folder is read as a 1.0 file");
    std::vector<float> x(2*K);
    for (auto & v : x) v = (float) ((int) (next() % 200) - 100)/64.0f;
    for (size_t i = 0; i < 7; i++) {
        const ref10 & c = REF10[i];
        std::vector<float> want((size_t) N*K), got((size_t) N*K);
        for (int nt = 0; nt < N/16; nt++) {
            for (int kt = 0; kt < K/16; kt++) {
                uint8_t q[256];
                ref10_tile(c, streams[i].data() + (size_t) (nt*(K/16) + kt)*c.W, q); // 1.0: output-major tiles
                for (int a = 0; a < 256; a++) {
                    const int row = 16*nt + a/16;
                    want[(size_t) row*K + 16*kt + a%16] = ((float) q[a] - c.centre)*0.125f*ggml_fitq_f16(s16[row]);
                }
            }
        }
        const auto blob = r.blob(c.name);
        const auto * h = ggml_fitq_record(blob.data(), 0);
        check(blob.size() == r.blob_bytes(c.name), std::string("v1: size ") + c.name);
        ggml_fitq_record_to_float(h, got.data(), 0);
        check(got == want, std::string("v1: decode ") + c.name);
        std::vector<char> work(ggml_fitq_mul_work_size(h, 2));
        std::vector<float> y(2*N);
        ggml_fitq_record_mul(h, x.data(), 2, K, y.data(), N, 0, ggml_fitq_mul_blocks(h), work.data());
        double worst = 0;
        for (int mm = 0; mm < 2; mm++) {
            for (int row = 0; row < N; row++) {
                double d = 0, mag = 1e-9;
                for (int k = 0; k < K; k++) {
                    d   += (double) x[mm*K + k]*want[(size_t) row*K + k];
                    mag += std::fabs((double) x[mm*K + k]*want[(size_t) row*K + k]);
                }
                worst = std::max(worst, std::fabs(y[mm*N + row] - d)/mag);
            }
        }
        check(worst < 1e-5, std::string("v1: product ") + c.name + " error " + std::to_string(worst));
    }
    {
        const auto blob = r.blob("plain");
        std::vector<float> got((size_t) N*K);
        ggml_fitq_record_to_float(ggml_fitq_record(blob.data(), 0), got.data(), 0);
        bool ok = true;
        for (int i = 0; i < N*K; i++) ok &= got[i] == (float) (u8[i] - 128)*ggml_fitq_f16(s16[i/K]);
        check(ok, "v1: plain8");
        const auto rows = r.blob("rows");
        std::vector<float> one(K);
        ggml_fitq_record_row(ggml_fitq_record(rows.data(), 0), 5, one.data());
        check(one[3] == (float) (u8[5*K + 3] - 128)*ggml_fitq_f16(s16[5]), "v1: int8row");
        const auto prow = r.blob("prow");
        std::vector<float> long_row(256);
        ggml_fitq_record_row(ggml_fitq_record(prow.data(), 0), 2, long_row.data());
        uint8_t q[256];
        ref10_tile(REF10[4], rw.data() + 2*32, q);
        bool same = true;
        for (int i = 0; i < 256; i++) same &= long_row[i] == ((float) q[i] - 28.5f)*0.25f*ggml_fitq_f16(s16[2]);
        check(same, "v1: packedrow");
        r.blob("rot");
        const auto reg = llama_safetensors_registry::load(std::filesystem::path(file));
        const auto * t = reg.find("norm");
        check(t != nullptr && reg.read(*t) == std::vector<uint8_t>((const uint8_t *) vec.data(), (const uint8_t *) (vec.data() + 3)),
              "v1: exact tensor through the registry");
        const auto * p = reg.find("t4");
        check(p != nullptr && reg.read(*p) == r.blob("t4") && reg.find("signs") == nullptr, "v1: FITQ tensor through the registry");
    }

    // damaged files
    const std::string bad = tmp + "/bad.fitq";
    m.write(bad, 1, "FITX");
    check(v1_throws(bad, "t2"), "v1 damage: magic");
    m.write(bad, 3);
    check(v1_throws(bad, "t2"), "v1 damage: version");
    m.write(bad, 1, "FITQ", 1);
    check(v1_throws(bad, "t2"), "v1 damage: cut payload");
    auto edited = [&](const char * what, const std::string & name, void (* edit)(json &)) {
        made_v1 d = m;
        edit(d.tensors);
        d.write(bad);
        check(v1_throws(bad, name), std::string("v1 damage: ") + what);
    };
    edited("part offset", "t2", [](json & t) { t["t2"]["parts"]["streams"][0] = 1u << 30; });
    edited("part size", "t2", [](json & t) { t["t2"]["parts"]["streams"][1] = 64; });
    edited("s_row size", "t2", [](json & t) { t["t2"]["parts"]["s_row"][1] = 2; });
    edited("2.0 code name", "t4", [](json & t) { t["t4"]["code"] = "fq4"; });
    edited("unknown code", "t4", [](json & t) { t["t4"]["code"] = "t7"; });
    edited("huge shape", "t4", [](json & t) { t["t4"]["shape"] = { 1u << 30, 1u << 30 }; });
    edited("missing part", "t4", [](json & t) { t["t4"]["parts"].erase("s_row"); });
    edited("missing signs", "rot", [](json & t) { t.erase("signs"); });
    edited("short signs", "rot", [](json & t) { t["signs"]["shape"] = { 16 }; });
    {
        std::ofstream f(bad, std::ios::binary | std::ios::trunc);
        const uint32_t ver = 1;
        const uint64_t n = 1ull << 62;
        f.write("FITQ", 4).write((const char *) &ver, 4).write((const char *) &n, 8);
    }
    check(v1_throws(bad, "t2"), "v1 damage: header length");
    {
        bool threw = false;
        try { llama_fitq_reader::find_v1(tmp); } catch (const std::exception &) { threw = true; }
        check(threw, "v1: two .fitq files in one folder");
    }
    fs::remove_all(tmp);
}

// required features, layouts, parts and digests of the 1.0 header
static void check_v1_header(const std::string & tmp) {
    namespace fs = std::filesystem;
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    const std::string file = tmp + "/model.fitq";
    const std::vector<float> a = { 1.0f, -2.0f, 3.5f }, b = { 4.0f, 5.0f, 6.0f };
    const std::vector<uint8_t> u8(16*16, 130);
    const std::vector<uint16_t> s16(16, 0x3C00);
    std::vector<uint32_t> w(32, 0);

    made_v1 m;
    m.add("p", { { "kind", "packed" }, { "shape", { 16, 16 } }, { "code", "t4" }, { "unit", 0.5 }, { "L", 32 }, { "V", 4 },
                 { "kS", 16 }, { "centre", 28.5 } }, { { "streams", bytes(w) }, { "s_row", bytes(s16) } });
    m.add("u", { { "kind", "plain8" }, { "shape", { 16, 16 } } }, { { "u8", bytes(u8) }, { "s_row", bytes(s16) } });
    m.add("x", { { "kind", "exact" }, { "shape", { 3 } }, { "dtype", "F32" } }, { { "data", bytes(a) } });
    m.add("signs", { { "kind", "signs" }, { "shape", { 16 } } }, { { "bits", bytes(std::vector<uint32_t>{ 1u }) } });

    // message of the error that open() plus one blob gives, "" if none
    auto error = [&](const made_v1 & d, const std::string & name) {
        d.write(file);
        try {
            llama_fitq_reader r;
            r.open(file);
            r.blob(name);
        } catch (const std::exception & ex) {
            return std::string(ex.what());
        }
        return std::string();
    };
    check(error(m, "p").empty() && error(m, "u").empty(), "v1 header: the good file loads");
    auto refused = [&](const char * word, void (* edit)(made_v1 &), const char * name = "p") {
        made_v1 d = m;
        edit(d);
        const std::string e = error(d, name);
        check(e.find(word) != std::string::npos, std::string("v1 refusal: ") + word + " got: " + e);
    };
    // nesting: the whole header counts, brackets inside a text do not
    auto nested = [](int n) {
        json j = 1;
        for (int i = 0; i < n; i++) {
            j = json::array({ j });
        }
        return j;
    };
    {
        made_v1 d = m;
        d.meta["note"]   = std::string(100, '[') + "\\\"" + std::string(100, '{');
        d.meta["nested"] = nested(30); // + the header and meta = 32
        check(error(d, "p").empty(), "v1 header: 32 levels and brackets in a text load, got: " + error(d, "p"));
        d.meta["nested"] = nested(31);
        check(error(d, "p").find("nested too deeply") != std::string::npos, "v1 refusal: 33 levels, got: " + error(d, "p"));
    }
    refused("requires features",   [](made_v1 & d) { d.meta["required_features"] = { "fp32_scales" }; });
    refused("meta.partial",        [](made_v1 & d) { d.meta["partial"] = { { "ends", true } }; });
    refused("meta.trim",           [](made_v1 & d) { d.meta["trim"] = 1; });
    refused("tile order",          [](made_v1 & d) { d.meta["tile_order"] = "input_major"; });
    refused("tile order",          [](made_v1 & d) { d.tensors["p"]["tile_order"] = "input_major"; });
    refused("activation blocks",   [](made_v1 & d) { d.meta["a8_block_size"] = 128; });
    refused("activation route",    [](made_v1 & d) { d.meta["activation_route"] = "a16"; });
    refused("unsupported snapshot",[](made_v1 & d) { d.meta["snapshot"] = "1.1"; });
    refused("sharded",             [](made_v1 & d) { d.tensors["p"]["shard"] = 2; });
    refused("sharded",             [](made_v1 & d) { d.meta["shards"] = { 1, 2 }; });
    refused("block_float",         [](made_v1 & d) { d.tensors["x"]["block_float"] = { { "format", "fp8" } }; }, "p");
    refused("row scales of type",  [](made_v1 & d) { d.tensors["p"]["s_row_dtype"] = "fp32"; });
    refused("unsupported part",    [](made_v1 & d) { d.tensors["p"]["parts"]["bias"] = { 0, 4 }; });
    refused("without output rotation", [](made_v1 & d) { d.tensors["p"]["parts"]["out_signs"] = { 0, 4 }; });
    refused("sign_in without rotation", [](made_v1 & d) { d.tensors["u"]["sign_in"] = "signs"; }, "u");
    refused("rotation without sign_in", [](made_v1 & d) { d.tensors["u"]["rot_in"] = 16; }, "u");
    refused("with centre",         [](made_v1 & d) { d.tensors["p"]["centre"] = 28.0; });
    refused("with kS",             [](made_v1 & d) { d.tensors["p"]["kS"] = 8; });
    refused("with L",              [](made_v1 & d) { d.tensors["p"]["L"] = 24; });
    refused("wrong size of",       [](made_v1 & d) { d.tensors["u"]["shape"] = { 65536, 65520 }; }, "u");

    // digests: one per record over its parts in the order of their names
    made_v1 h = m;
    json digests = json::object();
    for (const auto & item : h.tensors.items()) {
        std::string all;
        for (const auto & part : item.value()["parts"].items()) {
            all += h.data.substr(part.value()[0].get<size_t>(), part.value()[1].get<size_t>());
        }
        digests[item.key()] = sha(all.data(), all.size());
    }
    h.meta["tensor_sha256"] = digests;
    check(error(h, "p").empty() && error(h, "u").empty(), "v1 digests: the good file loads");
    made_v1 flipped = h;
    flipped.data[flipped.tensors["p"]["parts"]["streams"][0].get<size_t>() + 5] ^= 1;
    check(error(flipped, "p").find("digest") != std::string::npos, "v1 digests: a flipped bit in the weights");
    flipped = h;
    flipped.data[flipped.tensors["x"]["parts"]["data"][0].get<size_t>()] ^= 1;
    flipped.write(file);
    bool threw = false;
    try {
        llama_safetensors_registry::load(std::filesystem::path(file));
    } catch (const std::exception &) {
        threw = true;
    }
    check(threw, "v1 digests: a flipped bit in an exact tensor");
    made_v1 missing = h;
    missing.meta["tensor_sha256"].erase("u");
    check(error(missing, "p").find("none for this tensor") != std::string::npos, "v1 digests: one digest missing");

    // weights_sha256: digest table and records, in the writers' canonical JSON
    made_v1 v;
    v.add("data", { { "kind", "exact" }, { "shape", { 3 } }, { "dtype", "F32" }, { "unit", 0.12019883841276169 } },
          { { "data", bytes(a) } });
    v.add("e", { { "kind", "exact" }, { "shape", { 3 } }, { "dtype", "F32" },
                 { "unit", { 1e-05, 28.5, 100.0, 1e16, 0.0001, -2.5e-07, 1234567.0 } } }, { { "data", bytes(b) } });
    const std::string da = sha(a.data(), 12), db = sha(b.data(), 12);
    const std::string pre = "{\"tensor_sha256\":{\"data\":\"" + da + "\",\"e\":\"" + db + "\"},\"tensors\":" +
        R"({"data":{"dtype":"F32","kind":"exact","parts":{"data":[0,12]},"shape":[3],"unit":0.12019883841276169},"e":{"dtype":"F32","kind":"exact","parts":{"data":[12,12]},"shape":[3],"unit":[1e-05,28.5,100.0,1e+16,0.0001,-2.5e-07,1234567.0]}})" + "}";
    v.meta = { { "tensor_sha256", { { "data", da }, { "e", db } } }, { "weights_sha256", sha(pre.data(), pre.size()) } };
    check(error(v, "data").find("not a matrix") != std::string::npos, "v1 weights_sha256: canonical form");
    made_v1 edited = v;
    edited.tensors["e"]["unit"][1] = 28.0;
    check(error(edited, "data").find("weights_sha256") != std::string::npos, "v1 weights_sha256: an edited record");
    // a vision record added later is not part of the digest
    made_v1 eyes = v;
    eyes.add("v", { { "kind", "exact" }, { "shape", { 3 } }, { "dtype", "F32" }, { "role", "vision" } }, { { "data", bytes(a) } });
    eyes.meta["tensor_sha256"]["v"] = da;
    check(error(eyes, "data").find("not a matrix") != std::string::npos, "v1 weights_sha256: added vision records");

    // the file the user names loads, whatever else is in its folder
    made_v1 other = m;
    other.data.replace(other.tensors["x"]["parts"]["data"][0].get<size_t>(), 12, bytes(b));
    other.write(tmp + "/other.fitq");
    m.write(file);
    std::ofstream(tmp + "/fitq_manifest.json") << "{}";
    std::ofstream(tmp + "/model.safetensors") << "";
    for (const auto & pick : { std::make_pair(std::string("model.fitq"), a), std::make_pair(std::string("other.fitq"), b) }) {
        const llama_fitq_named_file named(tmp + "/" + pick.first);
        const auto reg = llama_safetensors_registry::load(std::filesystem::path(tmp));
        const auto * t = reg.find("x");
        check(t != nullptr && reg.read(*t) == std::vector<uint8_t>((const uint8_t *) pick.second.data(),
              (const uint8_t *) (pick.second.data() + 3)), "v1: named file " + pick.first);
    }
    check(llama_fitq_reader::find_v1(tmp).empty(), "v1: the name does not outlive its scope");
    fs::remove_all(tmp);
}

// stand-ins of published files (real headers over sparse data): every record must pass the header rules
static void check_headers(const std::string & dir) {
    for (const auto & e : std::filesystem::directory_iterator(dir)) {
        if (e.path().extension() != ".fitq") {
            continue;
        }
        const std::string name = e.path().filename().string();
        try {
            llama_fitq_reader r;
            r.open(e.path().string());
            for (const auto & item : r.tensors().items()) {
                const std::string kind = item.value().at("kind").get<std::string>();
                if (kind != "exact" && kind != "signs") {
                    r.blob_bytes(item.key());
                }
            }
            check(true, name);
            printf("ok      %s\n", name.c_str());
        } catch (const std::exception & ex) {
            printf("refused %s: %s\n", name.c_str(), ex.what());
        }
    }
}

// a GGUF with string / uint32 keys and tensors given as (type, ne0, ne1, bytes)
static void write_gguf(const std::string & path, const std::vector<std::pair<std::string, std::string>> & kv,
                       const std::vector<std::array<int64_t, 4>> & tensors, const std::string & data = "", size_t cut = 0) {
    std::string o = "GGUF";
    auto put = [&](const auto v) { o.append((const char *) &v, sizeof(v)); };
    auto str = [&](const std::string & s) { put((uint64_t) s.size()); o += s; };
    put((uint32_t) 3);
    put((uint64_t) tensors.size());
    put((uint64_t) kv.size() + 1);
    str("tokens"); put((uint32_t) 9); put((uint32_t) 8); put((uint64_t) 2); str("a"); str("bb");
    for (const auto & p : kv) {
        str(p.first);
        put((uint32_t) 8);
        str(p.second);
    }
    uint64_t off = 0;
    for (size_t i = 0; i < tensors.size(); i++) {
        str("t" + std::to_string(i));
        put((uint32_t) 2);
        put(tensors[i][1]);
        put(tensors[i][2]);
        put((uint32_t) tensors[i][0]);
        put(off);
        off += (tensors[i][3] + 31)/32*32;
    }
    o.resize((o.size() + 31)/32*32);
    o += data;
    o.resize(o.size() + (data.size() < off ? off - data.size() : 0));
    std::ofstream(path, std::ios::binary | std::ios::trunc).write(o.data(), (std::streamsize) (o.size() - cut));
}

static void check_gguf(const std::string & path) {
    auto form = [&](const char * word) {
        const std::string f = llama_fitq_gguf_form(path.c_str());
        return *word ? f.find(word) != std::string::npos : f.empty();
    };
    write_gguf(path, { { "snap.fitq2.swizzle", "x" } }, { { 14, 256, 4, 128 } });
    check(form("snap.fitq2"), "gguf: container metadata");
    write_gguf(path, { { "abc.quant.format", "fitq2_v2_pad" } }, {});
    check(form("fitq2_v2_pad") && form(".fitq file"), "gguf: quant format");
    write_gguf(path, { { "vx.fitq.tier", "4" } }, { { 62, 64, 4, 4096 } });
    check(form("vx.fitq"), "gguf: publisher metadata");
    write_gguf(path, {}, { { GGML_TYPE_I8, 64, 1, 64 } }, "FTQG....");
    check(form("FTQG"), "gguf: record magic");
    write_gguf(path, {}, { { GGML_TYPE_I8, 64, 1, 64 } }, "abcdefgh");
    check(form(""), "gguf: ordinary I8 tensor");
    write_gguf(path, {}, { { 61, 5120, 16, 59392 }, { GGML_TYPE_F32, 4, 1, 16 } });
    check(form("type id 61"), "gguf: id 61 with another layout");
    const int64_t own = (int64_t) ggml_row_size((ggml_type) 61, 5120)*16;
    write_gguf(path, {}, { { 61, 5120, 16, own }, { GGML_TYPE_F32, 4, 1, 16 } });
    check(form(""), "gguf: this build's type 61");
    write_gguf(path, { { "vx.fitq.tier", "4" } }, { { 62, 64, 4, 4096 } });
    const size_t full = (size_t) std::filesystem::file_size(path);
    for (size_t cut = 1; cut < full; cut += 7) {
        write_gguf(path, { { "vx.fitq.tier", "4" } }, { { 62, 64, 4, 4096 } }, "", cut);
        llama_fitq_gguf_form(path.c_str());
    }
    check(true, "gguf: cut files");
    std::filesystem::remove(path);
}

int main(int argc, char ** argv) {
    if (argc == 3 && std::string(argv[1]) == "--headers") {
        check_headers(argv[2]);
        printf("test-fitq: %d files pass\n", n_ok);
        return 0;
    }
    if (argc != 2) {
        fprintf(stderr, "usage: %s <vectors_dir>   (skipped)\n", argv[0]);
        return 0;
    }
    const std::string root = argv[1];
    try {
        const json exp = load(root + "/EXPECTED.json");
        for (const auto & item : exp.at("files").items()) {
            check_folder(root + "/" + item.key(), item.value());
            check_registry(root + "/" + item.key());
        }
        check_e2e(root + "/e2e_256x512");
        check_control(root + "/single", root + "/control_tmp");
        check_damage(root + "/single", root + "/damage_tmp");
        check_v1(root + "/v1_tmp");
        check_v1_header(root + "/v1_head_tmp");
        check_gguf(root + "/form_tmp.gguf");
    } catch (const std::exception & ex) {
        printf("FAIL %s\n", ex.what());
        n_fail++;
    }
    printf("test-fitq: %d checks ok, %d failed\n", n_ok, n_fail);
    return n_fail || !n_ok;
}
