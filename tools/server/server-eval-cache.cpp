#include "server-eval-cache.h"
#include "server-prompt-cache-disk.h" // server_prompt_disk_hash
#include "log.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <system_error>

namespace fs = std::filesystem;
using json = nlohmann::ordered_json;

static const char     EVC_MAGIC[4]   = {'L', 'E', 'V', 'C'};
static constexpr uint64_t EVC_MAX_KEY_LEN  = 1u << 20;
static constexpr uint64_t EVC_MAX_N_TOKENS = 1u << 26;
static constexpr uint32_t EVC_MAX_N_CKPT   = 1u << 16;
static constexpr uint64_t EVC_MAX_BLOB     = 1ull << 36;

static const char * EVC_INDEX = "eval-cache.json";

namespace {

struct evc_reader {
    std::ifstream f;
    uint64_t      remaining = 0;
    uint64_t      h         = 0xcbf29ce484222325ull;
    bool          hash      = true;
    bool          ok        = true;

    // the checksum is a chain of per-read FNV-1a hashes: cheap to compute while streaming, order sensitive
    bool bytes(void * p, size_t n) {
        if (!ok || n > remaining) {
            ok = false;
            return false;
        }
        if (n > 0) {
            f.read((char *) p, (std::streamsize) n);
            if (!f) {
                ok = false;
                return false;
            }
        }
        remaining -= n;
        if (hash) {
            h = server_prompt_disk_hash(p, n, h);
        }
        return true;
    }
    template <typename T> bool val(T & v) { return bytes(&v, sizeof(T)); }
    bool blob(std::vector<uint8_t> & v) {
        uint64_t n = 0;
        if (!val(n) || n > remaining || n > EVC_MAX_BLOB || n > SIZE_MAX) {
            ok = false;
            return false;
        }
        v.resize(n);
        return bytes(v.data(), n);
    }
};

// same chaining as evc_reader, applied to a buffer written in the same pieces
struct evc_chain {
    uint64_t h = 0xcbf29ce484222325ull;
    void add(const void * p, size_t n) { h = server_prompt_disk_hash(p, n, h); }
};

} // namespace

std::string server_eval_cache::entry_id(const llama_tokens & tokens) {
    const uint64_t h = server_prompt_disk_hash(tokens.data(), tokens.size() * sizeof(llama_token));
    char buf[32];
    snprintf(buf, sizeof(buf), "%016" PRIx64, h);
    return buf;
}

std::string server_eval_cache::path_hdr(const std::string & id) const { return dir + "/entries/" + id + ".evh"; }
std::string server_eval_cache::path_tgt(const std::string & id) const { return dir + "/entries/" + id + ".tgt"; }
std::string server_eval_cache::path_dft(const std::string & id) const { return dir + "/entries/" + id + ".dft"; }

uint64_t server_eval_cache::total_bytes() const {
    uint64_t res = 0;
    for (const auto & e : entries) {
        res += e.bytes;
    }
    return res;
}

int server_eval_cache::find(const llama_tokens & tokens, size_t n_min) const {
    int    best   = -1;
    size_t best_n = n_min;
    const size_t n_text = tokens.size() - std::count(tokens.begin(), tokens.end(), LLAMA_TOKEN_NULL);
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto & et = entries[i].tokens;
        if (et.size() <= best_n || et.size() > n_text) {
            continue;
        }
        bool matches = true;
        if (n_text == tokens.size()) {
            matches = std::equal(et.begin(), et.end(), tokens.begin());
        } else {
            size_t pos = 0;
            for (llama_token token : et) {
                while (pos < tokens.size() && tokens[pos] == LLAMA_TOKEN_NULL) {
                    ++pos;
                }
                if (pos == tokens.size() || tokens[pos++] != token) {
                    matches = false;
                    break;
                }
            }
        }
        if (matches) {
            best   = (int) i;
            best_n = et.size();
        }
    }
    return best;
}

// parse the header up to the token list; `full` also reads checkpoints + speculative state and verifies the checksum
static bool evc_parse(const std::string & file, uint64_t key_hash, const std::string & key, bool full,
        server_eval_cache_record & out, std::string & err, uint64_t ram_bytes = UINT64_MAX) {
    evc_reader r;
    r.f.open(file, std::ios::binary);
    if (!r.f) {
        err = "cannot open " + file;
        return false;
    }
    std::error_code ec;
    r.remaining = fs::file_size(file, ec);
    if (ec) {
        err = "cannot stat " + file;
        return false;
    }
    // File bytes cover all blob payloads. Charge list nodes and allocator slack separately.
    const uint64_t fixed_bytes = sizeof(server_eval_cache_record) + sizeof(evc_reader) + 65536;
    const uint64_t file_bytes = r.remaining;
    if (fixed_bytes > ram_bytes || file_bytes > ram_bytes - fixed_bytes) {
        err = "eval cache record exceeds the RAM fit budget; using fresh prefill";
        return false;
    }
    const uint64_t extra_bytes = ram_bytes - fixed_bytes - file_bytes;

    char     magic[4];
    uint32_t version = 0;
    uint64_t khash   = 0;
    uint32_t klen    = 0;
    if (!r.bytes(magic, 4) || memcmp(magic, EVC_MAGIC, 4) != 0 || !r.val(version)) {
        err = file + " is not an eval-cache entry";
        return false;
    }
    if (version != EVAL_CACHE_FORMAT_VERSION) {
        err = file + string_format(" has format version %u, this server reads version %d", version, EVAL_CACHE_FORMAT_VERSION);
        return false;
    }
    if (!r.val(khash) || !r.val(klen) || klen > EVC_MAX_KEY_LEN || klen > r.remaining) {
        err = file + " has a truncated header";
        return false;
    }
    std::string k(klen, '\0');
    if (!r.bytes(k.data(), klen)) {
        err = file + " has a truncated header";
        return false;
    }
    if (khash != key_hash || k != key) {
        err = file + " was built for another model or KV configuration";
        return false;
    }

    uint64_t n_tokens = 0;
    const uint64_t token_tail = sizeof(uint32_t) + sizeof(uint64_t) + sizeof(uint8_t) + sizeof(uint64_t);
    if (!r.val(n_tokens) || n_tokens > EVC_MAX_N_TOKENS || n_tokens == 0 ||
            r.remaining < token_tail || n_tokens > SIZE_MAX / sizeof(llama_token) ||
            n_tokens > (r.remaining - token_tail) / sizeof(llama_token)) {
        err = file + " has a bad token count";
        return false;
    }
    out.tokens.resize(n_tokens);
    if (!r.bytes(out.tokens.data(), n_tokens * sizeof(llama_token))) {
        err = file + " is truncated";
        return false;
    }

    if (!full) {
        return true;
    }

    uint32_t n_ckpt = 0;
    if (!r.val(n_ckpt) || n_ckpt > EVC_MAX_N_CKPT) {
        err = file + " is truncated";
        return false;
    }
    const uint64_t checkpoint_bytes = sizeof(common_prompt_checkpoint) + 2 * sizeof(void *) + 3 * 64;
    if (n_ckpt > extra_bytes / checkpoint_bytes) {
        err = "eval cache checkpoints exceed the RAM fit budget; using fresh prefill";
        return false;
    }
    // Each checkpoint needs its fields and three blob lengths, even with no payload.
    const uint64_t checkpoint_min = sizeof(int64_t) + 2 * sizeof(int32_t) + 3 * sizeof(uint64_t);
    const uint64_t tail_min = sizeof(uint64_t) + sizeof(uint8_t) + sizeof(uint64_t);
    if (r.remaining < tail_min || n_ckpt > (r.remaining - tail_min) / checkpoint_min) {
        err = file + " has a bad checkpoint count";
        return false;
    }
    out.checkpoints.clear();
    for (uint32_t i = 0; i < n_ckpt; ++i) {
        common_prompt_checkpoint c;
        int64_t n = 0;
        int32_t pmin = 0;
        int32_t pmax = 0;
        if (!r.val(n) || !r.val(pmin) || !r.val(pmax) || !r.blob(c.data_tgt.overwrite()) || !r.blob(c.data_dft.overwrite()) || !r.blob(c.data_spec)) {
            err = file + " has a truncated checkpoint";
            return false;
        }
        c.n_tokens = n;
        c.pos_min  = pmin;
        c.pos_max  = pmax;
        out.checkpoints.push_back(std::move(c));
    }
    uint8_t has_dft = 0;
    if (!r.blob(out.spec) || !r.val(has_dft)) {
        err = file + " is truncated";
        return false;
    }
    out.has_dft = has_dft != 0;

    const uint64_t h = r.h;
    r.hash = false;
    uint64_t checksum = 0;
    if (!r.val(checksum) || checksum != h || r.remaining != 0) {
        err = file + " failed its checksum";
        return false;
    }
    return true;
}

bool server_eval_cache::read_header(const std::string & id, server_eval_cache_record & out, std::string & err,
        uint64_t ram_bytes) const {
    out = {};
    if (!evc_parse(path_hdr(id), key_hash, key, true, out, err, ram_bytes)) {
        out = {};
        return false;
    }
    return true;
}

bool server_eval_cache::write_index(std::string & err) const {
    const std::string tmp = dir + "/." + EVC_INDEX + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) {
            err = "cannot write " + tmp;
            return false;
        }
        // fork: stream each row without a second index tree or full text copy.
        f << "{\n \"format\": \"llamampere-eval-cache\",\n \"format_version\": "
          << json(EVAL_CACHE_FORMAT_VERSION)
          << ",\n \"key_hash\": " << json(string_format("%016" PRIx64, key_hash))
          << ",\n \"key\": " << json(key) << ",\n \"entries\": [";
        for (size_t i = 0; f && i < entries.size(); ++i) {
            const auto & e = entries[i];
            f << (i == 0 ? "\n" : ",\n")
              << "  {\n   \"id\": " << json(e.id)
              << ",\n   \"n_tokens\": " << json(e.tokens.size())
              << ",\n   \"bytes\": " << json(e.bytes)
              << ",\n   \"has_dft\": " << json(e.has_dft) << "\n  }";
        }
        f << (entries.empty() ? "]\n}\n" : "\n ]\n}\n");
        f.close();
        if (!f) {
            err = "cannot write " + tmp;
            return false;
        }
    }
    std::error_code ec;
    fs::rename(tmp, dir + "/" + EVC_INDEX, ec);
    if (ec) {
        err = "cannot rename " + tmp + ": " + ec.message();
        return false;
    }
    return true;
}

bool server_eval_cache::open(const std::string & dir_in, const std::string & key_in, bool writable_in, std::string & err,
        uint64_t ram_bytes) {
    dir      = dir_in;
    key      = key_in;
    key_hash = server_prompt_disk_hash(key.data(), key.size());
    writable = writable_in;
    ram_limit_bytes = ram_bytes;
    std::vector<server_eval_cache_entry>().swap(entries);
    n_skipped = 0;

    while (dir.size() > 1 && dir.back() == '/') {
        dir.pop_back();
    }

    std::error_code ec;
    const std::string index = dir + "/" + EVC_INDEX;
    auto ram_failure = [&]() {
        err = "eval cache index exceeds the RAM fit budget; using fresh prefill";
        dir.clear();
        std::vector<server_eval_cache_entry>().swap(entries);
        if (writable) {
            return false;
        }
        LOG_WRN("eval cache: %s\n", err.c_str());
        err.clear();
        return true;
    };
    const bool bounded = ram_bytes != UINT64_MAX;
    if (bounded && ram_bytes < 65536 + sizeof(server_eval_cache)) {
        return ram_failure();
    }
    uint64_t remaining = bounded ? ram_bytes - 65536 - sizeof(server_eval_cache) : UINT64_MAX;

    if (!fs::exists(index, ec)) {
        if (!writable) {
            err = "no " + std::string(EVC_INDEX) + " in " + dir + " (build the folder with tools/eval-cache/llama-eval-cache.py build)";
            dir.clear();
            return false;
        }
        fs::create_directories(dir + "/entries", ec);
        if (ec) {
            err = "cannot create " + dir + "/entries: " + ec.message();
            dir.clear();
            return false;
        }
        if (!write_index(err)) {
            dir.clear();
            return false;
        }
        return true;
    }

    json j;
    bool ram_limited = false;
    auto charge = [&](uint64_t bytes) {
        if (bounded && bytes > remaining) {
            ram_limited = true;
            throw std::length_error("eval cache RAM budget");
        }
        if (bounded) {
            remaining -= bytes;
        }
    };
    try {
        std::ifstream f(index, std::ios::binary);
        if (!bounded) {
            j = json::parse(f);
        } else {
            const uint64_t bytes = fs::file_size(index);
            if (bytes > remaining / 4 || bytes > SIZE_MAX || bytes > uint64_t(std::numeric_limits<std::streamsize>::max())) {
                return ram_failure();
            }
            // Keep a fixed snapshot; reserve lexer strings and transient copies before parsing.
            charge(4 * bytes);
            std::string text(size_t(bytes), '\0');
            if (!f.read(text.data(), std::streamsize(bytes)) || f.peek() != std::char_traits<char>::eof()) {
                throw std::runtime_error("index changed while reading");
            }
            j = json::parse(text, [&](int depth, json::parse_event_t event, json & value) {
                if (depth > 64) {
                    ram_limited = true;
                    throw std::length_error("eval cache index is too deep");
                }
                // Cover vector growth, object pairs, allocator headers and parser nodes.
                charge(256 + 4 * sizeof(json));
                if ((event == json::parse_event_t::key || event == json::parse_event_t::value) && value.is_string()) {
                    const size_t n = value.get_ref<const json::string_t &>().size();
                    charge(n);
                    charge(n);
                }
                return true;
            });
        }
    } catch (const std::exception & e) {
        if (ram_limited) {
            return ram_failure();
        }
        err = index + " does not parse: " + e.what();
        dir.clear();
        return false;
    }

    const int ver = j.value("format_version", -1);
    if (j.value("format", std::string()) != "llamampere-eval-cache" || ver != EVAL_CACHE_FORMAT_VERSION) {
        err = index + string_format(" has format version %d, this server reads version %d; rebuild the folder", ver, EVAL_CACHE_FORMAT_VERSION);
        dir.clear();
        if (!writable && j.value("format", std::string()) == "llamampere-eval-cache" && ver != EVAL_CACHE_FORMAT_VERSION) {
            LOG_WRN("eval cache: %s; skipping read-only cache, using fresh prefill\n", err.c_str());
            err.clear();
            return true;
        }
        return false;
    }

    const std::string key_dir = j.value("key", std::string());
    if (key_dir != key) {
        // name the first differing field so the user can see which flag differs
        std::string diff;
        size_t a = 0;
        size_t b = 0;
        while (a < key.size() || b < key_dir.size()) {
            const size_t ea = key.find(';', a);
            const size_t eb = key_dir.find(';', b);
            const std::string fa = key.substr(a, ea == std::string::npos ? std::string::npos : ea - a);
            const std::string fb = key_dir.substr(b, eb == std::string::npos ? std::string::npos : eb - b);
            if (fa != fb) {
                diff = "this server has '" + fa + "', the folder was built with '" + fb + "'";
                break;
            }
            if (ea == std::string::npos || eb == std::string::npos) {
                break;
            }
            a = ea + 1;
            b = eb + 1;
        }
        err = dir + " was built for another model or KV configuration (" + (diff.empty() ? std::string("keys differ") : diff) +
              "); start the server with the settings the folder was built with, or build a folder for these settings";
        dir.clear();
        return false;
    }

    if (j.contains("entries") && j["entries"].is_array()) {
        for (const auto & je : j["entries"]) {
            if (bounded && remaining < 512 + 4 * sizeof(server_eval_cache_entry)) {
                return ram_failure();
            }
            server_eval_cache_entry e;
            e.id      = je.value("id", std::string());
            e.has_dft = je.value("has_dft", false);
            if (e.id.empty()) {
                ++n_skipped;
                continue;
            }
            const uint64_t entry_bytes = 512 + 4 * sizeof(server_eval_cache_entry) + 2 * uint64_t(e.id.size());
            if (bounded) {
                if (entry_bytes > remaining) {
                    return ram_failure();
                }
                remaining -= entry_bytes;
            }

            server_eval_cache_record rec;
            std::string perr;
            if (!evc_parse(path_hdr(e.id), key_hash, key, false, rec, perr, remaining)) {
                if (bounded && perr.find("RAM fit budget") != std::string::npos) {
                    return ram_failure();
                }
                LOG_WRN("eval cache: skipping entry %s: %s\n", e.id.c_str(), perr.c_str());
                ++n_skipped;
                continue;
            }
            if (!fs::exists(path_tgt(e.id), ec) || (e.has_dft && !fs::exists(path_dft(e.id), ec))) {
                LOG_WRN("eval cache: skipping entry %s: state file missing\n", e.id.c_str());
                ++n_skipped;
                continue;
            }
            e.tokens = std::move(rec.tokens);
            if (bounded) {
                const uint64_t token_bytes = e.tokens.capacity() * sizeof(llama_token);
                if (token_bytes > remaining) {
                    return ram_failure();
                }
                remaining -= token_bytes;
            }
            e.bytes  = fs::file_size(path_hdr(e.id), ec) + fs::file_size(path_tgt(e.id), ec) +
                       (e.has_dft ? fs::file_size(path_dft(e.id), ec) : 0);
            entries.push_back(std::move(e));
        }
    }

    if (writable) {
        fs::create_directories(dir + "/entries", ec);
    }

    return true;
}

bool server_eval_cache::can_add(const llama_tokens & tokens, const std::list<common_prompt_checkpoint> & checkpoints,
        size_t spec_bytes, std::string & err, int64_t checkpoint_tokens, uint64_t ram_bytes) const {
    if (!writable) {
        err = "the eval cache is read-only (start the server with --eval-cache-build to add entries)";
        return false;
    }

    const uint64_t budget = std::min(ram_limit_bytes, ram_bytes);
    if (budget != UINT64_MAX) {
        const std::string id = entry_id(tokens);
        uint64_t remaining = budget;
        auto charge = [&](uint64_t count, uint64_t size) {
            if (count > remaining / size) {
                return false;
            }
            remaining -= count * size;
            return true;
        };
        // Include save scratch and an upper bound on write_index() text and open() parser events.
        bool fits = charge(1, 65536 + sizeof(*this)) && charge(dir.capacity(), 1) && charge(key.capacity(), 1) &&
                charge(entries.capacity(), 4 * sizeof(server_eval_cache_entry)) &&
                charge(tokens.size(), 2 * sizeof(llama_token)) && charge(id.capacity(), 2) &&
                charge(512, 4) && charge(key.size(), 24) && charge(32, 256 + 4 * sizeof(json)) &&
                charge(1, 512) && charge(key.size(), 2);
        auto charge_entry = [&](const std::string & entry_id, size_t id_capacity, size_t n_tokens) {
            return charge(256, 4) && charge(entry_id.size(), 24) && charge(16, 256 + 4 * sizeof(json)) &&
                    charge(1, 128) && charge(entry_id.size(), 2) &&
                    charge(1, 512 + 4 * sizeof(server_eval_cache_entry)) &&
                    charge(id_capacity, 2) && charge(n_tokens, sizeof(llama_token));
        };
        bool replaced = false;
        for (const auto & e : entries) {
            replaced |= e.id == id;
            const size_t n_tokens = e.id == id ? std::max(e.tokens.capacity(), tokens.size()) : e.tokens.capacity();
            fits = fits && charge_entry(e.id, e.id.capacity(), n_tokens);
            if (!fits) {
                break;
            }
        }
        fits = fits && (replaced || charge_entry(id, id.capacity(), tokens.size())) &&
                charge(1, sizeof(server_eval_cache_record) + sizeof(evc_reader) + 65536);
        const uint64_t record_room = remaining;
        // Startup reads one header at a time while all prior tokens and the JSON tree remain live.
        fits = fits && charge(1, 4 + 3 * sizeof(uint32_t) + 4 * sizeof(uint64_t) + sizeof(uint8_t)) &&
                charge(key.size(), 1) && charge(tokens.size(), sizeof(llama_token)) && charge(spec_bytes, 1);
        for (const auto & c : checkpoints) {
            if (c.n_tokens <= checkpoint_tokens) {
                fits = fits && charge(1, sizeof(int64_t) + 2 * sizeof(int32_t) + 3 * sizeof(uint64_t)) &&
                        charge(c.tgt_joined_size(), 1) && charge(c.data_dft.size(), 1) && charge(c.data_spec.size(), 1);
            }
            if (!fits) {
                break;
            }
        }
        for (const auto & e : entries) {
            if (!fits) {
                break;
            }
            if (e.id != id) {
                std::error_code ec;
                const uint64_t bytes = fs::file_size(path_hdr(e.id), ec);
                fits = !ec && bytes <= record_room;
            }
        }
        if (!fits) {
            err = "eval cache index growth exceeds the RAM fit budget; entry was not saved";
            return false;
        }
    }

    return true;
}

bool server_eval_cache::add(const llama_tokens & tokens, const std::list<common_prompt_checkpoint> & checkpoints,
        const std::vector<uint8_t> & spec, bool has_dft, std::string & id_out, std::string & err,
        int64_t checkpoint_tokens, uint64_t ram_bytes) {
    if (!can_add(tokens, checkpoints, spec.size(), err, checkpoint_tokens, ram_bytes)) {
        return false;
    }
    const std::string id = entry_id(tokens);
    id_out = id;

    const std::string file = path_hdr(id);
    const std::string tmp  = file + ".tmp";
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    if (!f) {
        err = "cannot write " + tmp;
        return false;
    }

    // fork: stream checkpoint payloads so a save does not duplicate the whole header in RAM.
    evc_chain hs;
    auto put = [&](const void * p, size_t n) {
        if (!f) {
            return;
        }
        if (n > 0) {
            f.write(static_cast<const char *>(p), (std::streamsize) n);
            if (!f) {
                return;
            }
        }
        hs.add(p, n);
    };
    auto put_blob = [&](const std::vector<uint8_t> & v) {
        const uint64_t n = v.size();
        put(&n, sizeof(n));
        put(v.data(), v.size());
    };

    const uint32_t version = EVAL_CACHE_FORMAT_VERSION;
    const uint32_t klen    = (uint32_t) key.size();
    const uint64_t ntok    = tokens.size();
    const uint32_t nckpt   = (uint32_t) std::count_if(checkpoints.begin(), checkpoints.end(),
            [checkpoint_tokens](const common_prompt_checkpoint & c) { return c.n_tokens <= checkpoint_tokens; });
    const uint8_t  hd      = has_dft ? 1 : 0;

    put(EVC_MAGIC, 4);
    put(&version, sizeof(version));
    put(&key_hash, sizeof(key_hash));
    put(&klen, sizeof(klen));
    put(key.data(), key.size());
    put(&ntok, sizeof(ntok));
    put(tokens.data(), tokens.size() * sizeof(llama_token));
    put(&nckpt, sizeof(nckpt));
    for (const auto & c : checkpoints) {
        if (c.n_tokens > checkpoint_tokens) {
            continue;
        }
        const int64_t n    = c.n_tokens;
        const int32_t pmin = c.pos_min;
        const int32_t pmax = c.pos_max;
        put(&n, sizeof(n));
        put(&pmin, sizeof(pmin));
        put(&pmax, sizeof(pmax));
        put_blob(c.tgt_joined().read());
        put_blob(c.data_dft.read());
        put_blob(c.data_spec);
    }
    put_blob(spec);
    put(&hd, sizeof(hd));
    f.write(reinterpret_cast<const char *>(&hs.h), sizeof(hs.h));
    f.close();
    if (!f) {
        err = "cannot write " + tmp;
        return false;
    }
    std::error_code ec;
    fs::rename(tmp, file, ec);
    if (ec) {
        err = "cannot rename " + tmp + ": " + ec.message();
        return false;
    }

    server_eval_cache_entry e;
    e.id      = id;
    e.tokens  = tokens;
    e.has_dft = has_dft;
    e.bytes   = fs::file_size(file, ec) + fs::file_size(path_tgt(id), ec) + (has_dft ? fs::file_size(path_dft(id), ec) : 0);

    bool replaced = false;
    for (auto & old : entries) {
        if (old.id == id) {
            old = e;
            replaced = true;
        }
    }
    if (!replaced) {
        entries.push_back(std::move(e));
    }

    return write_index(err);
}
