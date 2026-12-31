// FITQ conformance: decodes the format's published vector folders and compares with their
// expected digests. Usage: test-fitq <vectors_dir>
//   <vectors_dir> holds EXPECTED.json, single/, sharded/, block_float/, e2e_256x512/
// e2e_256x512/x.f32 (the 4x512 input, raw float32) is needed for the product check:
//   python3 -c "import zipfile,sys;d=zipfile.ZipFile('e2e_reference.npz').read('X.npy');open('x.f32','wb').write(d[10+int.from_bytes(d[8:10],'little'):])"
#include "llama-fitq-reader.h"
#include "llama-sha256.h"
#include "ggml-fitq.h"

#include <cmath>
#include <algorithm>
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
    check(codes == GGML_FITQ_N_CODES, "e2e code count");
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

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <vectors_dir>   (skipped)\n", argv[0]);
        return 0;
    }
    const std::string root = argv[1];
    try {
        const json exp = load(root + "/EXPECTED.json");
        for (const auto & item : exp.at("files").items()) {
            check_folder(root + "/" + item.key(), item.value());
        }
        check_e2e(root + "/e2e_256x512");
        check_control(root + "/single", root + "/control_tmp");
        check_damage(root + "/single", root + "/damage_tmp");
    } catch (const std::exception & ex) {
        printf("FAIL %s\n", ex.what());
        n_fail++;
    }
    printf("test-fitq: %d checks ok, %d failed\n", n_ok, n_fail);
    return n_fail || !n_ok;
}
