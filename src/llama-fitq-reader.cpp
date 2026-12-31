#include "llama-fitq-reader.h"

#include "llama-sha256.h"
#include "ggml-fitq.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <set>
#include <stdexcept>

using json = nlohmann::json;

namespace {

[[noreturn]] void fail(const std::string & msg) {
    throw std::runtime_error("FITQ: " + msg);
}

std::string hex(const std::array<uint8_t, 32> & d) {
    static const char * x = "0123456789abcdef";
    std::string s;
    for (uint8_t b : d) {
        s += x[b >> 4];
        s += x[b & 15];
    }
    return s;
}

std::string sha(const std::string & s) {
    return hex(llama_sha256_digest(s.data(), s.size()));
}

// plain file name inside the folder, no paths
void check_name(const std::string & f) {
    if (f.empty() || f == "." || f == ".." || f.find_first_of("/\\:") != std::string::npos) {
        fail("unsafe file name '" + f + "'");
    }
}

std::vector<uint8_t> read_at(const std::string & path, uint64_t off, uint64_t size) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        fail("cannot open " + path);
    }
    std::vector<uint8_t> out(size);
    f.seekg((std::streamoff) off);
    f.read((char *) out.data(), (std::streamsize) size);
    if (!f) {
        fail("short read from " + path);
    }
    return out;
}

uint64_t file_size(const std::string & path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        fail("cannot open " + path);
    }
    return (uint64_t) f.tellg();
}

size_t dtype_size(const std::string & t) {
    if (t == "BOOL" || t == "U8" || t == "I8" || t == "F8_E4M3" || t == "F8_E5M2" || t == "F8_E8M0") return 1;
    if (t == "U16" || t == "I16" || t == "F16" || t == "BF16") return 2;
    if (t == "U32" || t == "I32" || t == "F32") return 4;
    if (t == "U64" || t == "I64" || t == "F64") return 8;
    fail("unknown dtype " + t);
}

// the records are copied and written out again recursively, so deeply nested input must not get in
template <typename It> json parse_bounded(It first, It last) {
    return json::parse(first, last, [](int depth, json::parse_event_t, json &) {
        if (depth > 32) {
            fail("JSON is nested too deeply");
        }
        return true;
    });
}

bool pow2(int64_t x) {
    return x > 0 && (x & (x - 1)) == 0;
}

} // namespace

void llama_fitq_reader::open(const std::string & path) {
    dir = path;
    const uint64_t n = file_size(dir + "/fitq_manifest.json");
    if (n > (1u << 30)) {
        fail("manifest too large");
    }
    const auto raw_bytes = read_at(dir + "/fitq_manifest.json", 0, n);
    const std::string raw(raw_bytes.begin(), raw_bytes.end());
    manifest = parse_bounded(raw.begin(), raw.end());

    if (manifest.value("format", "") != "FITQ") {
        fail("fitq_manifest.json is not a FITQ manifest");
    }
    if (manifest.value("version", 0) != 2) {
        fail("unsupported container version (only version 2 folders)");
    }
    if (manifest.value("tile_order", "") != "input_major") {
        fail("unsupported tile_order");
    }
    const json & meta = manifest.at("meta");
    const std::string snapshot = meta.value("snapshot", "");
    if (snapshot != "2.0" && snapshot != "2.0-dev") {
        fail("unsupported snapshot '" + snapshot + "'");
    }
    if (meta.contains("required_features")) {
        for (const auto & f : meta.at("required_features")) {
            if (f.get<std::string>() != "exact_block_float") {
                fail("the model requires feature '" + f.get<std::string>() + "' which this build does not implement");
            }
        }
    }
    if (!meta.contains("partial") || !meta.at("partial").is_null()) {
        fail("partial checkpoints (meta.partial) are not supported");
    }
    if (meta.contains("trim") && !meta.at("trim").is_null()) {
        fail("trimmed checkpoints (meta.trim) are not complete models");
    }
    if (meta.contains("sizes") || meta.contains("stats")) {
        fail("forbidden meta key");
    }
    if (meta.contains("a8_block_size")) {
        const json & a = meta.at("a8_block_size");
        if (a.is_null()) {
            a8_block = 0;
        } else if (a.is_number_integer() && pow2(a.get<int64_t>()) && a.get<int64_t>() >= 16 && a.get<int64_t>() <= 32768) {
            a8_block = a.get<int>();
        } else {
            fail("malformed a8_block_size");
        }
    }

    // signature: SHA-256 of the manifest bytes with the signature's own 64 characters as '0'
    {
        const std::string sig = meta.at("signature").get<std::string>();
        const size_t at = raw.find("\"signature\":\"" + sig + "\"");
        if (sig.size() != 64 || at == std::string::npos) {
            fail("bad signature field");
        }
        std::string z = raw;
        z.replace(at + 13, 64, 64, '0');
        if (sha(z) != sig) {
            fail("manifest signature mismatch");
        }
    }
    // weights_sha256 over the records without their physical layout, units as FP32 bit patterns
    {
        json logical = manifest.at("tensors");
        for (auto & item : logical.items()) {
            json & r = item.value();
            r.erase("parts");
            r.erase("shard");
            if (r.contains("unit") && r.at("unit").is_number()) {
                const float u = r.at("unit").get<float>();
                uint32_t bits;
                std::memcpy(&bits, &u, 4);
                char buf[9];
                snprintf(buf, sizeof(buf), "%08x", bits);
                r["unit"] = buf;
            }
        }
        const json pre = { { "tensor_sha256", meta.at("tensor_sha256") }, { "tensors", logical } };
        if (sha(pre.dump(-1, ' ', true)) != meta.at("weights_sha256").get<std::string>()) {
            fail("weights_sha256 mismatch");
        }
    }
    if (meta.contains("source_files")) {
        for (const auto & item : meta.at("source_files").items()) {
            check_name(item.key());
            const uint64_t size = file_size(dir + "/" + item.key());
            if (size != item.value().at("bytes").get<uint64_t>()) {
                fail(item.key() + " has the wrong size");
            }
            const auto b = read_at(dir + "/" + item.key(), 0, size);
            if (hex(llama_sha256_digest(b.data(), b.size())) != item.value().at("sha256").get<std::string>()) {
                fail(item.key() + " does not match its digest");
            }
        }
    }

    for (const auto & s : meta.at("shards")) {
        const std::string file = s.at("file").get<std::string>();
        check_name(file);
        const std::string p = dir + "/" + file;
        const uint64_t size = file_size(p);
        if (size != s.at("bytes").get<uint64_t>()) {
            fail(file + " has the wrong size (incomplete download?)");
        }
        const auto len_b = read_at(p, 0, 8);
        uint64_t len = 0;
        for (int i = 0; i < 8; i++) {
            len |= (uint64_t) len_b[i] << (8*i);
        }
        if (len > size - 8 || len > (1u << 30)) {
            fail(file + ": bad safetensors header");
        }
        const auto h = read_at(p, 8, len);
        const json header = parse_bounded(h.begin(), h.end());
        std::map<std::string, llama_fitq_part> parts;
        for (const auto & item : header.items()) {
            if (item.key() == "__metadata__") {
                continue;
            }
            llama_fitq_part part;
            part.dtype = item.value().at("dtype").get<std::string>();
            part.shape = item.value().at("shape").get<std::vector<int64_t>>();
            const auto off = item.value().at("data_offsets").get<std::vector<uint64_t>>();
            if (off.size() != 2 || off[1] < off[0] || off[1] > size - 8 - len) {
                fail(file + ": bad offsets for " + item.key());
            }
            part.shard  = (uint32_t) shard_files.size();
            part.offset = 8 + len + off[0];
            part.size   = off[1] - off[0];
            parts.emplace(item.key(), std::move(part));
        }
        shard_files.push_back(p);
        shard_parts.push_back(std::move(parts));
    }

    static const std::set<std::string> kinds = { "packed", "plain8", "int8row", "packedrow", "exact", "signs" };
    for (const auto & item : tensors().items()) {
        const std::string kind = item.value().at("kind").get<std::string>();
        if (!kinds.count(kind)) {
            fail(item.key() + ": unknown storage kind '" + kind + "'");
        }
        if (kind == "packed" || kind == "packedrow") {
            const std::string code = item.value().at("code").get<std::string>();
            if (ggml_fitq_code_by_name(code.c_str()) < 0) {
                fail(item.key() + ": unsupported code '" + code + "'");
            }
        }
    }
}

const json & llama_fitq_reader::record(const std::string & name) const {
    const auto it = tensors().find(name);
    if (it == tensors().end()) {
        fail("missing tensor " + name);
    }
    return *it;
}

std::map<std::string, std::vector<uint8_t>> llama_fitq_reader::parts(const std::string & name) const {
    const json & r = record(name);
    const size_t shard = r.at("shard").get<size_t>();
    if (shard >= shard_files.size()) {
        fail(name + ": bad shard index");
    }
    std::map<std::string, std::vector<uint8_t>> out;
    llama_sha256 hash;
    // std::map order = sorted part names, which is the digest order
    for (const auto & item : r.at("parts").get<std::map<std::string, std::string>>()) {
        const auto it = shard_parts[shard].find(item.second);
        if (it == shard_parts[shard].end()) {
            fail(name + ": part " + item.second + " is not in its shard");
        }
        const llama_fitq_part & p = it->second;
        uint64_t numel = 1;
        for (int64_t d : p.shape) {
            if (d < 0 || (d && numel > p.size/(uint64_t) d)) {
                fail(name + ": bad shape");
            }
            numel *= (uint64_t) d;
        }
        if (numel*dtype_size(p.dtype) != p.size) {
            fail(name + ": part size does not match its shape");
        }
        auto data = read_at(shard_files[shard], p.offset, p.size);
        hash.update(data.data(), data.size());
        out.emplace(item.first, std::move(data));
    }
    if (hex(hash.finish()) != manifest.at("meta").at("tensor_sha256").at(name).get<std::string>()) {
        fail(name + ": data does not match its digest (corrupt file)");
    }
    return out;
}

namespace {

struct record_info {
    int k, code, rot_in, rot_out;
    bool linear;
    uint32_t N, K;
    float unit;
};

record_info read_info(const llama_fitq_reader & reader, const std::string & name) {
    const json & r = reader.record(name);
    const std::string kind = r.at("kind").get<std::string>();
    const auto shape = r.at("shape").get<std::vector<int64_t>>();
    if (shape.size() != 2 || shape[0] <= 0 || shape[1] <= 0 || shape[0] > INT32_MAX || shape[1] > INT32_MAX) {
        fail(name + ": not a matrix");
    }
    const uint32_t N = (uint32_t) shape[0], K = (uint32_t) shape[1];
    const int k = kind == "packed" ? GGML_FITQ_PACKED : kind == "plain8" ? GGML_FITQ_PLAIN8 :
                  kind == "packedrow" ? GGML_FITQ_PACKEDROW : kind == "int8row" ? GGML_FITQ_INT8ROW : 0;
    if (!k) {
        fail(name + ": kind " + kind + " has no blob form");
    }
    const bool linear = k == GGML_FITQ_PACKED || k == GGML_FITQ_PLAIN8;
    const int code    = k == GGML_FITQ_PACKED || k == GGML_FITQ_PACKEDROW ? ggml_fitq_code_by_name(r.at("code").get<std::string>().c_str()) : -1;
    const float unit  = code >= 0 ? r.at("unit").get<float>() : 1.0f;
    if (!std::isfinite(unit)) {
        fail(name + ": bad unit");
    }
    const int rot_in  = linear ? r.at("rot_in").get<int>()  : 1;
    const int rot_out = linear ? r.at("rot_out").get<int>() : 1;
    if (rot_in > 32768 || rot_out > 32768) {
        fail(name + ": rotation too large");
    }
    return { k, code, rot_in, rot_out, linear, N, K, unit };
}

size_t record_bytes(const record_info & i, const std::string & name, int a8_block) {
    if (i.rot_out == 2 || i.rot_out == 4 || i.rot_out == 8) {
        fail(name + ": output rotation of size " + std::to_string(i.rot_out) + " is not supported (1 and 16 or more are)");
    }
    const size_t size = ggml_fitq_record_init(nullptr, i.k, i.code, i.N, i.K, i.unit, i.rot_in, i.rot_out, a8_block);
    if (!size) {
        fail(name + ": unsupported shape, rotation or code, or a record of 4 GiB or more");
    }
    return size;
}

} // namespace

size_t llama_fitq_reader::blob_bytes(const std::string & name) const {
    return ggml_fitq_table_bytes(1) + record_bytes(read_info(*this, name), name, a8_block);
}

size_t llama_fitq_reader::blob_bytes(const std::string & name, uint32_t n_rows) const {
    record_info info = read_info(*this, name);
    info.N = n_rows;
    return ggml_fitq_table_bytes(1) + record_bytes(info, name, a8_block);
}

// every blob built here passes the same check before it can reach a tensor
static void check_blob(const std::vector<uint8_t> & blob, const std::string & what) {
    const uint32_t n = ggml_fitq_n_records(blob.data());
    const ggml_fitq_hdr * h = ggml_fitq_record(blob.data(), 0);
    const bool rows = h->kind == GGML_FITQ_PACKEDROW || h->kind == GGML_FITQ_INT8ROW;
    if (const char * why = ggml_fitq_check(blob.data(), blob.size(), h->K, h->N, n, rows)) {
        fail(what + ": " + why);
    }
}

std::vector<uint8_t> llama_fitq_reader::select(const std::vector<uint8_t> & blob,
        const std::vector<uint32_t> & rows, const std::vector<uint32_t> & cols) {
    if (ggml_fitq_n_records(blob.data()) != 1) {
        fail("select expects a single-record blob");
    }
    const size_t table = ggml_fitq_table_bytes(1);
    const uint8_t * src = blob.data() + table;
    ggml_fitq_hdr h;
    std::memcpy(&h, src, sizeof(h));
    if (h.kind != GGML_FITQ_PACKED && h.kind != GGML_FITQ_PLAIN8) {
        fail("select: not a matrix record");
    }
    const bool packed = h.kind == GGML_FITQ_PACKED;
    const uint32_t N = rows.empty() ? h.N : (uint32_t) rows.size();
    const uint32_t K = h.K;
    if (!cols.empty() && cols.size() != K) {
        fail("select: the column map must be a permutation");
    }
    // indices must move in groups that keep tiles and rotation blocks together
    auto check = [&](const std::vector<uint32_t> & map, uint32_t limit, uint32_t rot) {
        const uint32_t g = std::max(packed ? 16u : 1u, rot);
        if (map.size() % g) {
            fail("select: selection splits a rotation block or tile");
        }
        for (size_t i = 0; i < map.size(); i++) {
            const size_t first = i - i % g;
            if (map[i] >= limit || map[first] % g || map[i] != map[first] + (uint32_t) (i - first)) {
                fail("select: selection splits a rotation block or tile");
            }
        }
    };
    check(rows, h.N, h.rot_out);
    check(cols, K, h.rot_in);

    const size_t size = ggml_fitq_record_init(nullptr, h.kind, packed ? h.code : -1, N, K, h.unit, h.rot_in, h.rot_out, h.a8_block);
    if (!size) {
        fail("select: unsupported shape");
    }
    std::vector<uint8_t> out(table + size);
    ggml_fitq_table_init(out.data(), 1);
    ggml_fitq_table_set(out.data(), 0, table);
    uint8_t * dst = out.data() + table;
    ggml_fitq_record_init(dst, h.kind, packed ? h.code : -1, N, K, h.unit, h.rot_in, h.rot_out, h.a8_block);
    ggml_fitq_hdr d;
    std::memcpy(&d, dst, sizeof(d));

    auto row = [&](uint32_t i) { return rows.empty() ? i : rows[i]; };
    auto col = [&](uint32_t i) { return cols.empty() ? i : cols[i]; };
    if (packed) {
        const size_t tile = (size_t) h.W*4;
        for (uint32_t kt = 0; kt < K/16; kt++) {
            for (uint32_t nt = 0; nt < N/16; nt++) {
                std::memcpy(dst + d.off_streams + ((size_t) kt*(N/16) + nt)*tile,
                            src + h.off_streams + ((size_t) (col(kt*16)/16)*(h.N/16) + row(nt*16)/16)*tile, tile);
            }
        }
    } else {
        for (uint32_t n = 0; n < N; n++) {
            for (uint32_t k = 0; k < K; k++) {
                dst[d.off_streams + (size_t) n*K + k] = src[h.off_streams + (size_t) row(n)*K + col(k)];
            }
        }
    }
    for (uint32_t n = 0; n < N; n++) {
        std::memcpy(dst + d.off_srow + (size_t) n*4, src + h.off_srow + (size_t) row(n)*4, 4);
    }
    auto move_bits = [&](uint32_t from, uint32_t to, uint32_t n, auto && map) {
        for (uint32_t i = 0; i < n; i++) {
            const uint32_t j = map(i);
            uint32_t a, b;
            std::memcpy(&a, src + from + j/32*4, 4);
            std::memcpy(&b, dst + to + i/32*4, 4);
            b |= ((a >> (j % 32)) & 1u) << (i % 32);
            std::memcpy(dst + to + i/32*4, &b, 4);
        }
    };
    if (h.rot_in > 1) {
        move_bits(h.off_sign_in, d.off_sign_in, K, col);
    }
    if (h.rot_out > 1) {
        move_bits(h.off_out_signs, d.off_out_signs, N, row);
    }
    check_blob(out, "select");
    return out;
}

std::vector<uint8_t> llama_fitq_reader::blob(const std::string & name) const {
    const json & r = record(name);
    const auto [k, code, rot_in, rot_out, linear, N, K, unit] = read_info(*this, name);

    auto p = parts(name);
    std::vector<uint8_t> sign_in;
    if (linear && rot_in > 1) {
        const std::string s = r.at("sign_in").get<std::string>();
        const json & sr = record(s);
        if (sr.at("kind") != "signs" || sr.at("n").get<uint64_t>() != K) {
            fail(name + ": bad input sign vector " + s);
        }
        sign_in = parts(s).at("bits");
    } else if (linear && !r.at("sign_in").is_null()) {
        fail(name + ": sign_in without rotation");
    }

    const size_t size = record_bytes(read_info(*this, name), name, a8_block);
    const size_t table = ggml_fitq_table_bytes(1);
    std::vector<uint8_t> out(table + size);
    ggml_fitq_table_init(out.data(), 1);
    ggml_fitq_table_set(out.data(), 0, table);
    uint8_t * rec = out.data() + table;
    ggml_fitq_record_init(rec, k, code, N, K, unit, rot_in, rot_out, a8_block);
    ggml_fitq_hdr h;
    std::memcpy(&h, rec, sizeof(h));

    auto put = [&](const std::vector<uint8_t> & src, uint32_t off, size_t want, const char * what) {
        if (src.size() != want) {
            fail(name + ": wrong size of " + what);
        }
        std::memcpy(rec + off, src.data(), want);
    };
    auto put_bits = [&](const std::vector<uint8_t> & src, uint32_t off, uint32_t n, const char * what) {
        put(src, off, (size_t) (n + 31)/32*4, what);
        uint32_t last;
        std::memcpy(&last, rec + off + (n + 31)/32*4 - 4, 4);
        if (n % 32 && (last >> (n % 32))) {
            fail(name + ": unused sign bits are set");
        }
    };
    if (linear) {
        const size_t streams = k == GGML_FITQ_PACKED ? (size_t) (K/16)*(N/16)*h.W*4 : (size_t) N*K;
        put(p.at(k == GGML_FITQ_PACKED ? "streams" : "u8"), h.off_streams, streams, "weights");
        put(p.at("s_row"), h.off_srow, (size_t) N*4, "s_row");
        for (uint32_t i = 0; i < N; i++) {
            float s;
            std::memcpy(&s, rec + h.off_srow + (size_t) i*4, 4);
            if (!std::isnormal(s)) {
                fail(name + ": s_row is not finite and normal");
            }
        }
        if (rot_in > 1) {
            put_bits(sign_in, h.off_sign_in, K, "sign_in");
        }
        if (rot_out > 1) {
            put_bits(p.at("out_signs"), h.off_out_signs, N, "out_signs");
        }
    } else {
        const size_t streams = k == GGML_FITQ_PACKEDROW ? (size_t) N*h.W*4 : (size_t) N*K;
        put(p.at(k == GGML_FITQ_PACKEDROW ? "streams" : "u8"), h.off_streams, streams, "rows");
        put(p.at("scale"), h.off_srow, (size_t) N*2, "scales");
        for (uint32_t i = 0; i < N; i++) {
            uint16_t s;
            std::memcpy(&s, rec + h.off_srow + (size_t) i*2, 2);
            const float v = ggml_fitq_f16(s);
            if (!std::isfinite(v) || v == 0.0f) {
                fail(name + ": bad row scale");
            }
        }
        if (k == GGML_FITQ_PACKEDROW) {
            // every row must have zero unused bits
            for (uint32_t i = 0; i < N; i++) {
                const uint32_t * w = (const uint32_t *) (rec + h.off_streams) + (size_t) i*h.W;
                uint8_t q[256];
                for (uint32_t at = 0; at < K; at += 256) {
                    const int n = K - at >= 256 ? 256 : (int) (K - at);
                    if (n < 256 && ggml_fitq_decode_ring(code, w, n, q)) {
                        fail(name + ": unused stream bits are set");
                    }
                    w += ggml_fitq_ring_words(code, n);
                }
            }
        }
    }
    check_blob(out, name);
    return out;
}

std::vector<uint8_t> llama_fitq_reader::join(const std::vector<std::vector<uint8_t>> & blobs) {
    const size_t table = ggml_fitq_table_bytes((uint32_t) blobs.size());
    const size_t head  = ggml_fitq_table_bytes(1);
    size_t total = table;
    for (const auto & b : blobs) {
        if (ggml_fitq_n_records(b.data()) != 1) {
            fail("join expects single-record blobs");
        }
        total += b.size() - head;
    }
    std::vector<uint8_t> out(total);
    ggml_fitq_table_init(out.data(), (uint32_t) blobs.size());
    size_t at = table;
    for (size_t i = 0; i < blobs.size(); i++) {
        ggml_fitq_table_set(out.data(), (uint32_t) i, at);
        std::memcpy(out.data() + at, blobs[i].data() + head, blobs[i].size() - head);
        at += blobs[i].size() - head;
    }
    check_blob(out, "join");
    return out;
}

std::vector<float> llama_fitq_reader::block_float(const std::string & name, int64_t & N, int64_t & K) const {
    const json & r  = record(name);
    const json & bf = r.at("block_float");
    const std::string format = bf.at("format").get<std::string>();
    const bool fp4 = format == "fp4";
    const std::string dtype = r.at("dtype").get<std::string>();
    if ((format != "fp8" && !fp4) || (fp4 ? dtype != "I8" && dtype != "U8" : dtype != "F8_E4M3" && dtype != "F8_E5M2")) {
        fail(name + ": unsupported block_float record");
    }
    const auto shape = r.at("shape").get<std::vector<int64_t>>();
    const auto block = bf.at("block").get<std::vector<int64_t>>();
    if (shape.size() != 2 || block.size() != 2 || block[0] <= 0 || block[1] <= 0 ||
        shape[0] <= 0 || shape[1] <= 0 || shape[0] > INT32_MAX || shape[1] > INT32_MAX) {
        fail(name + ": bad block_float shape");
    }
    N = shape[0];
    K = fp4 ? 2*shape[1] : shape[1];
    const std::string sname = bf.at("scale").get<std::string>();
    const json & sr = record(sname);
    const std::string sdt = sr.at("dtype").get<std::string>();
    if (sr.at("kind") != "exact" || sr.contains("block_float")) {
        fail(name + ": bad scale record");
    }
    const auto data  = parts(name).at("data");
    const auto scale = parts(sname).at("data");
    const size_t sr_n = (size_t) ((N + block[0] - 1)/block[0]);
    const size_t sc_n = (size_t) ((K + block[1] - 1)/block[1]);
    if (data.size() != (size_t) N*shape[1] || scale.size() != sr_n*sc_n*dtype_size(sdt)) {
        fail(name + ": block_float part sizes do not match");
    }

    std::vector<float> s(sr_n*sc_n);
    for (size_t i = 0; i < s.size(); i++) {
        if (sdt == "F8_E8M0" || sdt == "U8") {
            s[i] = scale[i] == 255 ? NAN : std::ldexp(1.0f, (int) scale[i] - 127);
        } else if (sdt == "F32") {
            std::memcpy(&s[i], scale.data() + 4*i, 4);
        } else if (sdt == "F16" || sdt == "BF16") {
            uint16_t v;
            std::memcpy(&v, scale.data() + 2*i, 2);
            if (sdt == "F16") {
                s[i] = ggml_fitq_f16(v);
            } else {
                const uint32_t bits = (uint32_t) v << 16;
                std::memcpy(&s[i], &bits, 4);
            }
        } else {
            fail(name + ": unsupported scale dtype " + sdt);
        }
    }

    static const float e2m1[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    std::vector<float> out((size_t) N*K);
    for (int64_t row = 0; row < N; row++) {
        for (int64_t col = 0; col < K; col++) {
            float v;
            if (fp4) {
                const uint8_t b = data[row*shape[1] + col/2];
                const int nib = col & 1 ? b >> 4 : b & 15;
                v = nib & 8 ? -e2m1[nib & 7] : e2m1[nib & 7];
            } else {
                const uint8_t b = data[row*K + col];
                const bool e4 = dtype == "F8_E4M3";
                const int mb = e4 ? 3 : 2;
                const int bias = e4 ? 7 : 15;
                const int e = (b & 0x7F) >> mb, m = b & ((1 << mb) - 1);
                v = e ? std::ldexp(1.0f + (float) m/(1 << mb), e - bias) : std::ldexp((float) m, 1 - bias - mb);
                if (e4 ? (b & 0x7F) == 0x7F : e == 31) {
                    v = NAN;
                }
                if (b & 0x80) {
                    v = -v;
                }
            }
            const float w = v*s[(size_t) (row/block[0])*sc_n + col/block[1]];
            if (!std::isfinite(w)) {
                fail(name + ": non-finite block_float value");
            }
            out[row*K + col] = w;
        }
    }
    return out;
}
