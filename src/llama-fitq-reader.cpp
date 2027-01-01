#include "llama-fitq-reader.h"

#include "llama-sha256.h"
#include "ggml-fitq.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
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

// The records are copied and written out again recursively, so deeply nested input must not get in.
// The depth is counted here and not in a parser callback: with a callback the parser walks all earlier
// members of an object after each one, which takes seconds for a file with tens of thousands of records.
template <typename It> json parse_bounded(It first, It last) {
    int  depth  = 0;
    bool quoted = false;
    for (It it = first; it != last; ++it) {
        const char c = (char) *it;
        if (quoted) {
            if (c == '\\') {
                if (++it == last) {
                    break;
                }
            } else if (c == '"') {
                quoted = false;
            }
        } else if (c == '"') {
            quoted = true;
        } else if (c == '{' || c == '[') {
            if (++depth > 32) {
                fail("JSON is nested too deeply");
            }
        } else if (c == '}' || c == ']') {
            depth--;
        }
    }
    return json::parse(first, last);
}

bool pow2(int64_t x) {
    return x > 0 && (x & (x - 1)) == 0;
}

// a double as the writers of the digests print it: shortest digits that read back to the same value,
// fixed notation for exponents -4..15, at least one decimal
std::string canonical_float(double v) {
    char buf[40];
    for (int p = 0; p <= 16; p++) {
        snprintf(buf, sizeof(buf), "%.*e", p, v);
        if (std::strtod(buf, nullptr) == v) {
            break;
        }
    }
    std::string digits;
    const char * c = buf;
    for (; *c && *c != 'e'; c++) {
        if (*c >= '0' && *c <= '9') {
            digits += *c;
        }
    }
    const int e = *c ? std::atoi(c + 1) : 0;
    while (digits.size() > 1 && digits.back() == '0') {
        digits.pop_back();
    }
    std::string out = std::signbit(v) ? "-" : "";
    if (e >= 16 || e < -4) {
        out += digits.substr(0, 1) + (digits.size() > 1 ? "." + digits.substr(1) : std::string());
        snprintf(buf, sizeof(buf), "e%+03d", e);
        return out + buf;
    }
    if (e < 0) {
        return out + "0." + std::string((size_t) (-e - 1), '0') + digits;
    }
    if ((size_t) e + 1 >= digits.size()) {
        return out + digits + std::string((size_t) e + 1 - digits.size(), '0') + ".0";
    }
    return out + digits.substr(0, (size_t) e + 1) + "." + digits.substr((size_t) e + 1);
}

// canonical JSON: sorted keys, no spaces, ASCII only
void hash_canonical(const json & j, llama_sha256 & h) {
    auto put = [&](const std::string & s) { h.update(s.data(), s.size()); };
    if (j.is_object()) {
        const char * sep = "{";
        for (const auto & item : j.items()) {
            put(sep + json(item.key()).dump(-1, ' ', true) + ":");
            hash_canonical(item.value(), h);
            sep = ",";
        }
        put(j.empty() ? "{}" : "}");
    } else if (j.is_array()) {
        const char * sep = "[";
        for (const auto & v : j) {
            put(sep);
            hash_canonical(v, h);
            sep = ",";
        }
        put(j.empty() ? "[]" : "]");
    } else {
        put(j.is_number_float() ? canonical_float(j.get<double>()) : j.dump(-1, ' ', true));
    }
}

// the 1.0 meta.weights_sha256: the digest table and the records as the file holds them
std::string weights_digest_v1(const json & digests, const json & records, bool without_vision) {
    llama_sha256 h;
    auto put = [&](const std::string & s) { h.update(s.data(), s.size()); };
    auto table = [&](const json & t, const char * open) {
        const char * sep = "";
        put(open);
        for (const auto & item : t.items()) {
            const auto r = records.find(item.key());
            if (without_vision && r != records.end() && r->value("role", "") == "vision") {
                continue;
            }
            put(sep + json(item.key()).dump(-1, ' ', true) + ":");
            hash_canonical(item.value(), h);
            sep = ",";
        }
        put("}");
    };
    table(digests, "{\"tensor_sha256\":{");
    table(records, ",\"tensors\":{");
    put("}");
    return hex(h.finish());
}

// header entries that change how the data must be read; anything but the one supported value stops the load
void check_v1_layout(const json & j, const std::string & where) {
    auto set = [&](const char * key) { return j.contains(key) && !j.at(key).is_null(); };
    if (set("tile_order") && j.at("tile_order") != "output_major") {
        fail(where + ": tile order " + j.at("tile_order").dump() + " is not supported in a 1.0 file (only output_major)");
    }
    for (const char * key : { "a8_block_size", "a8_block", "activation_block" }) {
        if (set(key) && j.at(key) != 0) {
            fail(where + ": activation blocks (" + key + ") are not supported in a 1.0 file");
        }
    }
    if (set("shard") && j.at("shard") != 0) {
        fail(where + ": sharded FITQ 1.0 models are not supported");
    }
    if (set("shards") && (!j.at("shards").is_array() || j.at("shards").size() > 1)) {
        fail(where + ": sharded FITQ 1.0 models are not supported");
    }
}

void check_v1_meta(const json & meta) {
    check_v1_layout(meta, "meta");
    if (meta.contains("required_features") && !meta.at("required_features").is_null() && !meta.at("required_features").empty()) {
        fail("the model requires features which this build does not implement: " + meta.at("required_features").dump());
    }
    for (const char * key : { "partial", "trim" }) {
        if (meta.contains(key) && !meta.at(key).is_null()) {
            fail(std::string("partial or trimmed files (meta.") + key + ") are not complete models");
        }
    }
    if (meta.contains("snapshot") && meta.at("snapshot") != "1.0") {
        fail("unsupported snapshot " + meta.at("snapshot").dump() + " in a 1.0 file");
    }
    if (meta.contains("activation_route") && meta.at("activation_route") != "a8") {
        fail("unsupported activation route " + meta.at("activation_route").dump());
    }
}

// kind, code, parts and their sizes of one 1.0 record: everything that can be checked without the data
void check_v1_record(const std::string & name, const json & r) {
    check_v1_layout(r, name);
    const std::string kind = r.at("kind").get<std::string>();
    const bool linear = kind == "packed" || kind == "plain8";
    const bool coded  = kind == "packed" || kind == "packedrow";
    if (!linear && kind != "int8row" && kind != "packedrow" && kind != "exact" && kind != "signs") {
        fail(name + ": unknown storage kind '" + kind + "'");
    }
    if (r.contains("block_float")) {
        fail(name + ": block_float is not supported in a 1.0 file");
    }
    if (r.contains("s_row_dtype") && r.at("s_row_dtype") != "fp16") {
        fail(name + ": row scales of type " + r.at("s_row_dtype").dump() + " are not supported in a 1.0 file");
    }

    int code = -1;
    if (coded) {
        const std::string s = r.at("code").get<std::string>();
        code = s.empty() || s[0] != 't' ? -1 : ggml_fitq_code_by_name(s.c_str());
        if (code < 0) {
            fail(name + ": unsupported 1.0 code '" + s + "'");
        }
        // the record states the constants of its code; in 1.0 "kS" counts the fine bits too
        const ggml_fitq_code * c = ggml_fitq_code_get(code);
        const std::pair<const char *, double> own[] = {
            { "L", (double) c->L }, { "V", (double) c->V }, { "kS", (double) (c->kS + c->V*c->f_bits) }, { "centre", (double) c->centre } };
        for (const auto & [key, value] : own) {
            if (r.contains(key) && r.at(key) != value) {
                fail(name + ": code " + s + " with " + key + " = " + r.at(key).dump() +
                     " is not the code this build implements");
            }
        }
    }

    const auto shape = r.at("shape").get<std::vector<int64_t>>();
    uint64_t numel = 1;
    for (int64_t d : shape) {
        if (d < 0 || d > INT32_MAX || (d && numel > (1ull << 48)/(uint64_t) d)) {
            fail(name + ": bad shape");
        }
        numel *= (uint64_t) d;
    }

    const int rot_in  = linear ? r.value("rot_in", 1)  : 1;
    const int rot_out = linear ? r.value("rot_out", 1) : 1;
    if (linear) {
        const bool signs = r.contains("sign_in") && !r.at("sign_in").is_null();
        if (signs != (rot_in > 1)) {
            fail(name + (signs ? ": sign_in without rotation" : ": rotation without sign_in"));
        }
    } else if (r.value("rot_in", 1) != 1 || r.value("rot_out", 1) != 1 || (r.contains("sign_in") && !r.at("sign_in").is_null())) {
        fail(name + ": rotation is not supported for kind " + kind);
    }

    std::map<std::string, uint64_t> want;
    if (kind == "signs") {
        const int64_t n = r.contains("n") ? r.at("n").get<int64_t>() : shape.at(0);
        if (n <= 0 || n > INT32_MAX) {
            fail(name + ": bad sign count");
        }
        want["bits"] = (uint64_t) (n + 31)/32*4;
    } else if (kind == "exact") {
        want["data"] = numel*dtype_size(r.at("dtype").get<std::string>());
    } else {
        if (shape.size() != 2 || shape[0] == 0 || shape[1] == 0) {
            fail(name + ": not a matrix");
        }
        const uint64_t N = (uint64_t) shape[0], K = (uint64_t) shape[1];
        if (kind == "packed") {
            if (N % 16 || K % 16) {
                fail(name + ": shape is not a whole number of tiles");
            }
            want["streams"] = (N/16)*(K/16)*ggml_fitq_code_get(code)->W*4;
        } else if (kind == "packedrow") {
            const int words = ggml_fitq_row_words(code, (int) K);
            if (!words) {
                fail(name + ": unsupported row length for its code");
            }
            want["streams"] = N*(uint64_t) words*4;
        } else {
            want["u8"] = N*K;
        }
        want[linear ? "s_row" : "scale"] = N*2;
        if (rot_out > 1) {
            want["out_signs"] = (N + 31)/32*4;
        }
    }
    const json & parts = r.at("parts");
    for (const auto & p : parts.items()) {
        if (!want.count(p.key())) {
            fail(name + ": unsupported part '" + p.key() + "' for kind " + kind +
                 (p.key() == "out_signs" ? " without output rotation" : ""));
        }
    }
    for (const auto & [what, size] : want) {
        if (!parts.contains(what)) {
            fail(name + ": part " + what + " is missing");
        }
        if (parts.at(what).get<std::vector<uint64_t>>().at(1) != size) {
            fail(name + ": wrong size of " + what);
        }
    }
}

thread_local std::string named_file;

} // namespace

llama_fitq_named_file::llama_fitq_named_file(const std::string & path) : previous(named_file) {
    named_file = std::filesystem::u8path(path).extension() == ".fitq" ? path : std::string();
}

llama_fitq_named_file::~llama_fitq_named_file() {
    named_file = previous;
}

std::string llama_fitq_reader::find_v1(const std::string & path) {
    namespace fs = std::filesystem;
    const fs::path p = fs::u8path(path);
    std::error_code ec;
    if (fs::is_regular_file(p, ec)) {
        return p.extension() == ".fitq" ? path : std::string();
    }
    if (!fs::is_directory(p, ec)) {
        return {};
    }
    // the file the user named stands for itself, whatever else its folder holds
    if (!named_file.empty()) {
        fs::path parent = fs::u8path(named_file).parent_path();
        if (parent.empty()) {
            parent = ".";
        }
        if (fs::equivalent(parent, p, ec) && fs::is_regular_file(fs::u8path(named_file), ec)) {
            return named_file;
        }
    }
    if (fs::is_regular_file(p / "fitq_manifest.json", ec)) {
        return {};
    }
    std::vector<std::string> found;
    for (const auto & e : fs::directory_iterator(p, ec)) {
        const auto ext = e.path().extension();
        if (ext == ".safetensors") {
            return {};
        }
        if (ext == ".fitq" && e.is_regular_file(ec)) {
            found.push_back(e.path().u8string());
        }
    }
    if (found.size() > 1) {
        fail("the folder holds several .fitq files, give one of them as the model");
    }
    return found.empty() ? std::string() : found[0];
}

// 1.0 container: "FITQ", u32 1, u64 header bytes, JSON header, payload. The header is turned into the
// form of a 2.0 manifest so that one converter serves both.
void llama_fitq_reader::open_v1(const std::string & file) {
    const uint64_t size = file_size(file);
    if (size < 16) {
        fail(file + " is too short");
    }
    const auto head = read_at(file, 0, 16);
    uint32_t ver;
    uint64_t len;
    std::memcpy(&ver, head.data() + 4, 4);
    std::memcpy(&len, head.data() + 8, 8);
    if (std::memcmp(head.data(), "FITQ", 4) != 0 || ver != 1) {
        fail(file + " is not a FITQ 1.0 file");
    }
    if (len == 0 || len > size - 16 || len > (1u << 30)) {
        fail(file + ": bad header length");
    }
    const auto raw = read_at(file, 16, len);
    const json root = parse_bounded(raw.begin(), raw.end());
    const uint64_t begin = 16 + len, payload = size - begin;

    if (root.value("format", "FITQ") != "FITQ" || root.value("version", 1) != 1) {
        fail(file + ": the header is not that of a 1.0 file");
    }
    const json meta = root.value("meta", json::object());
    check_v1_layout(root, "header");
    check_v1_meta(meta);
    // digests, when the file has them: the table of the records here, the data when it is read
    const json digests = meta.value("tensor_sha256", json::object());
    if (!digests.empty()) {
        for (const auto & item : root.at("tensors").items()) {
            if (!digests.contains(item.key())) {
                fail(item.key() + ": the file has digests but none for this tensor");
            }
        }
    }
    if (meta.contains("weights_sha256")) {
        // vision records added to a finished file are not part of its digest
        const std::string want = meta.at("weights_sha256").get<std::string>();
        if (weights_digest_v1(digests, root.at("tensors"), false) != want &&
            weights_digest_v1(digests, root.at("tensors"), true) != want) {
            fail(file + ": the header does not match its weights_sha256 (corrupt or edited file)");
        }
    }

    version  = 1;
    a8_block = 0; // the whole vector shares one activation scale
    json records = json::object();
    std::map<std::string, llama_fitq_part> parts;
    for (const auto & item : root.at("tensors").items()) {
        const std::string & name = item.key();
        json r = item.value();
        check_v1_record(name, r);
        const std::string kind = r.at("kind").get<std::string>();
        if (kind == "packed" || kind == "plain8") {
            r["rot_in"]  = r.value("rot_in", 1);
            r["rot_out"] = r.value("rot_out", 1);
            if (!r.contains("sign_in")) {
                r["sign_in"] = nullptr;
            }
        }
        json names = json::object();
        for (const auto & pi : r.at("parts").items()) {
            const auto a = pi.value().get<std::vector<uint64_t>>();
            if (a.size() != 2 || a[0] > payload || a[1] > payload - a[0]) {
                fail(name + ": part " + pi.key() + " is outside the file (incomplete download?)");
            }
            llama_fitq_part part;
            const std::string & what = pi.key();
            part.dtype  = what == "streams" ? (kind == "exact" ? "U8" : "U32") :
                          what == "bits" || what == "out_signs" ? "U32" :
                          what == "s_row" || what == "scale" ? "F16" :
                          what == "data" ? r.at("dtype").get<std::string>() : "U8";
            const size_t ts = dtype_size(part.dtype);
            if (a[1] % ts) {
                fail(name + ": part " + what + " has a partial element");
            }
            part.shape  = { (int64_t) (a[1]/ts) };
            part.offset = begin + a[0];
            part.size   = a[1];
            const std::string key = name + "\n" + what;
            names[what] = key;
            parts.emplace(key, std::move(part));
        }
        if (kind == "signs" && !r.contains("n")) {
            r["n"] = r.at("shape").get<std::vector<int64_t>>().at(0);
        }
        r["parts"] = std::move(names);
        r["shard"] = 0;
        records[name] = std::move(r);
    }
    manifest = { { "format", "FITQ" }, { "version", 1 }, { "tensors", std::move(records) },
                 { "meta", { { "tensor_sha256", digests } } } };
    shard_files = { file };
    shard_parts = { std::move(parts) };
}

void llama_fitq_reader::open(const std::string & path) {
    const std::string v1 = find_v1(path);
    if (!v1.empty()) {
        dir = std::filesystem::u8path(v1).parent_path().u8string();
        open_v1(v1);
        return;
    }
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
            if (code.rfind("fq", 0) != 0 || ggml_fitq_code_by_name(code.c_str()) < 0) {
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
    const json & digests = manifest.at("meta").at("tensor_sha256");
    if ((version != 1 || !digests.empty()) && hex(hash.finish()) != digests.at(name).get<std::string>()) {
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
    if (version == 1 && linear) {
        // 1.0 keeps its tiles in [N/16][K/16] order and its row scales in FP16
        std::vector<uint8_t> & s = p.at("s_row");
        if (s.size() != (size_t) N*2) {
            fail(name + ": wrong size of s_row");
        }
        std::vector<uint8_t> f((size_t) N*4);
        for (uint32_t i = 0; i < N; i++) {
            uint16_t h16;
            std::memcpy(&h16, s.data() + (size_t) i*2, 2);
            const float v = ggml_fitq_f16(h16);
            std::memcpy(f.data() + (size_t) i*4, &v, 4);
        }
        s = std::move(f);
        if (k == GGML_FITQ_PACKED) {
            std::vector<uint8_t> & src = p.at("streams");
            const size_t tile = (size_t) ggml_fitq_code_get(code)->W*4;
            const size_t nt = N/16, kt = K/16;
            if (N % 16 || K % 16 || src.size() != nt*kt*tile) {
                fail(name + ": wrong size of weights");
            }
            std::vector<uint8_t> dst(src.size());
            for (size_t i = 0; i < nt; i++) {
                for (size_t j = 0; j < kt; j++) {
                    std::memcpy(dst.data() + (j*nt + i)*tile, src.data() + (i*kt + j)*tile, tile);
                }
            }
            src = std::move(dst);
        }
    }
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

std::string llama_fitq_gguf_form(const char * path) {
    FILE * f = path ? ggml_fopen(path, "rb") : nullptr;
    if (!f) {
        return {};
    }
    struct closer { FILE * f; ~closer() { fclose(f); } } close { f };
    std::error_code ec;
    const uint64_t size = std::filesystem::file_size(std::filesystem::u8path(path), ec);
    if (ec) {
        return {};
    }
    uint64_t pos = 0;
    auto rd = [&](void * dst, uint64_t n) {
        if (n > size - pos || fread(dst, 1, n, f) != n) {
            return false;
        }
        pos += n;
        return true;
    };
    auto skip = [&](uint64_t n) {
        if (n > size - pos) {
            return false;
        }
        pos += n;
        for (; n > 0; n -= n < (1u << 30) ? n : (1u << 30)) {
            if (fseek(f, (long) (n < (1u << 30) ? n : (1u << 30)), SEEK_CUR) != 0) {
                return false;
            }
        }
        return true;
    };
    auto str = [&](std::string & out) {
        uint64_t n = 0;
        if (!rd(&n, 8) || n > size - pos) {
            return false;
        }
        if (n > 256) { // nothing looked for here is longer
            out.clear();
            return skip(n);
        }
        out.resize((size_t) n);
        return n == 0 || rd(&out[0], n);
    };
    static const uint64_t scalar[13] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };

    char magic[4];
    uint32_t ver = 0;
    uint64_t n_tensors = 0, n_kv = 0, align = 32;
    if (!rd(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 || !rd(&ver, 4) || ver < 2 || ver > 3 ||
            !rd(&n_tensors, 8) || !rd(&n_kv, 8) || n_tensors > (1u << 24) || n_kv > (1u << 24)) {
        return {};
    }
    std::string mark;
    const std::string load = ". What loads: a FITQ 2.0 safetensors folder (with fitq_manifest.json) or a FITQ 1.0 .fitq file";
    for (uint64_t i = 0; i < n_kv; i++) {
        std::string key, val;
        uint32_t t = 0;
        if (!str(key) || !rd(&t, 4)) {
            return mark;
        }
        if (key.rfind("snap.fitq", 0) == 0) {
            mark = "this GGUF file holds a FITQ 2 container (snap.fitq2 metadata) under tensor type ids that mean other things here; it is not read" + load;
        } else if (key.rfind("vx.fitq.", 0) == 0) {
            mark = "this GGUF file holds FITQ 1.0 records under private tensor type ids (vx.fitq metadata). Its header does not give "
                   "the layout of the row scales, the weight unit, the rotation or the activation scale, so it is not read" + load;
        }
        if (t == 8) {
            if (!str(val)) {
                return mark;
            }
            if (key.size() > 13 && key.compare(key.size() - 13, 13, ".quant.format") == 0 && val.rfind("fitq", 0) == 0) {
                mark = "this GGUF file holds FITQ data in I8 tensors (format '" + val + "'); it is not read" + load;
            }
        } else if (t == 9) {
            uint32_t at = 0;
            uint64_t n = 0;
            if (!rd(&at, 4) || !rd(&n, 8)) {
                return mark;
            }
            if (at == 8) {
                for (uint64_t j = 0; j < n; j++) {
                    uint64_t l = 0;
                    if (!rd(&l, 8) || !skip(l)) {
                        return mark;
                    }
                }
            } else if (at > 12 || !scalar[at] || n > size || !skip(n*scalar[at])) {
                return mark;
            }
        } else if (key == "general.alignment" && t == 4) {
            uint32_t a = 0;
            if (!rd(&a, 4)) {
                return mark;
            }
            align = a ? a : 32;
        } else if (t > 12 || !scalar[t] || !skip(scalar[t])) {
            return mark;
        }
    }
    if (!mark.empty()) {
        return mark;
    }

    // no metadata mark: look at the tensors
    struct info { std::string name; int64_t ne[4]; uint32_t type; uint64_t off; };
    std::vector<info> list;
    for (uint64_t i = 0; i < n_tensors; i++) {
        info t = { {}, { 1, 1, 1, 1 }, 0, 0 };
        uint32_t nd = 0;
        if (!str(t.name) || !rd(&nd, 4) || nd > 4 || !rd(t.ne, 8*nd) || !rd(&t.type, 4) || !rd(&t.off, 8)) {
            return {};
        }
        list.push_back(std::move(t));
    }
    const uint64_t data = (pos + align - 1)/align*align;
    for (size_t i = 0; i < list.size(); i++) {
        const info & t = list[i];
        if (t.type == GGML_TYPE_I8 && t.ne[1] == 1 && t.ne[0] >= 4 && data < size && size - data >= 4 && t.off <= size - data - 4) {
            char m[4];
            if (fseek(f, 0, SEEK_SET) == 0) {
                pos = 0;
                if (skip(data + t.off) && rd(m, 4) && (std::memcmp(m, "FTQ2", 4) == 0 || std::memcmp(m, "FTQG", 4) == 0)) {
                    return "this GGUF file holds " + std::string(m, 4) + " (FITQ 2) records in I8 tensors; it is not read" + load;
                }
            }
        }
        // ids 61 and 62 with far more data than the types of this build have: another publisher's layout
        if ((t.type == 61 || t.type == 62) && i + 1 < list.size() && list[i + 1].off > t.off) {
            const int64_t blk = ggml_blck_size((ggml_type) t.type);
            const bool fits = t.ne[0] > 0 && t.ne[0] % blk == 0;
            const uint64_t ours = fits ? ggml_row_size((ggml_type) t.type, t.ne[0])*(uint64_t) (t.ne[1]*t.ne[2]*t.ne[3]) : 0;
            if (list[i + 1].off - t.off >= ours + align) {
                return "tensor '" + t.name + "' of this GGUF file has type id " + std::to_string(t.type) + " with " +
                       std::to_string(list[i + 1].off - t.off) + " bytes, which is not this build's type of that id (some publishers "
                       "use ids 61 and 62 for FITQ 1.0 records) and the header does not describe the layout; it is not read" + load;
            }
        }
    }
    return {};
}
