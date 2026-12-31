#include "server-prompt-cache-disk.h"
#include "server-common.h"
#include "ggml-nano-q8mv.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <system_error>
#include <stdexcept>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <process.h>
static int pc_getpid() { return _getpid(); }
#else
#include <unistd.h>
extern char ** environ;
static int pc_getpid() { return (int) getpid(); }
#endif

namespace fs = std::filesystem;

static fs::path pc_path(const std::string & s) {
#ifdef _WIN32
    return fs::u8path(s);
#else
    return fs::path(s);
#endif
}

static std::string pc_path_str(const fs::path & p) {
#ifdef _WIN32
    return p.u8string();
#else
    return p.string();
#endif
}

std::string server_prompt_cache_cvec_key(const common_params & params) {
    std::string key;
    if (params.control_vectors.empty()) {
        return key;
    }
    for (const auto & cv : params.control_vectors) {
        key += "cvec=" + server_prompt_cache_file_identity(cv.fname) + string_format("@%g", cv.strength) + ";";
    }
    if (params.control_vector_mode != LLAMA_CVEC_MODE_ADD) {
        key += "cvec_mode=" + std::to_string((int) params.control_vector_mode) + ";";
    }
    // always there with a vector: an eval cache of an older build has no range in its key and may hold any
    return key + string_format("cvec_layers=%d-%d;", params.control_vector_layer_start, params.control_vector_layer_end);
}

std::string server_prompt_cache_routing_key(
        const common_moe_cache_params & params) {
    std::string key = "moe_cache=" + std::to_string((int) params.mode) +
        // Explicit AUTO overrides the provider mode; implicit AUTO inherits it.
        ",explicit=" + std::to_string(params.mode_explicit) +
        ",budget_mib=" + std::to_string(params.budget_mib) +
        ",fit=" + std::to_string(params.fit_selected) + ";";
    // Backend knobs can change row placement or math; include future knobs too.
    std::vector<std::pair<std::string, std::string>> env;
    auto append = [&](const std::string & entry) {
        const size_t end = entry.find('=');
        if (end == std::string::npos) {
            return;
        }
        std::string name = entry.substr(0, end);
#ifdef _WIN32
        // Windows backend lookups ignore the case of environment names.
        for (char & c : name) {
            if (c >= 'a' && c <= 'z') {
                c = c - 'a' + 'A';
            }
        }
#endif
        if (name.compare(0, 5, "GGML_") == 0) {
            env.emplace_back(std::move(name), entry.substr(end + 1));
        }
    };
#ifdef _WIN32
    LPWCH block = GetEnvironmentStringsW();
    if (!block) {
        throw std::runtime_error("cannot read process environment for prompt cache key");
    }
    for (LPWCH e = block; *e; e += wcslen(e) + 1) {
        append(wstring_to_utf8(e));
    }
    FreeEnvironmentStringsW(block);
#else
    for (char ** e = environ; e && *e; ++e) {
        append(*e);
    }
#endif
    std::sort(env.begin(), env.end());
    for (const auto & entry : env) {
        key += std::to_string(entry.first.size()) + ":" + entry.first +
            std::to_string(entry.second.size()) + ":" + entry.second + ";";
    }
    return key;
}

static std::string server_prompt_cache_nano_q8mv_device_sig(const common_params & params, size_t * out_n_gpu_devs = nullptr) {
    if (out_n_gpu_devs) {
        *out_n_gpu_devs = 0;
    }
    if (params.n_gpu_layers == 0) {
        return "cpu_only";
    }
    ggml_backend_reg_t cuda_reg = ggml_backend_reg_by_name("CUDA");
    using dev_props_fn = bool (*)(int, int *, int *, int *, int *, bool *, bool *);
    auto dev_props = cuda_reg
        ? (dev_props_fn) ggml_backend_reg_get_proc_address(cuda_reg, "ggml_backend_cuda_q8dense_dev_props")
        : nullptr;

    std::vector<ggml_backend_dev_t> devs;
    if (!params.devices.empty()) {
        devs = params.devices;
    } else {
        const size_t n_all = ggml_backend_dev_count();
        for (size_t i = 0; i < n_all; ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            const enum ggml_backend_dev_type dt = ggml_backend_dev_type(d);
            if (dt == GGML_BACKEND_DEVICE_TYPE_GPU || dt == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                devs.push_back(d);
            }
        }
    }
    if (devs.empty()) {
        return "no_gpu";
    }
    if (out_n_gpu_devs) {
        *out_n_gpu_devs = devs.size();
    }

    // Map each CUDA device handle to its CUDA ordinal so explicit -dev selections query exact props.
    std::vector<ggml_backend_dev_t> all_cuda_devs;
    if (cuda_reg != nullptr) {
        const size_t n_all = ggml_backend_dev_count();
        for (size_t i = 0; i < n_all; ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            if (ggml_backend_dev_backend_reg(d) == cuda_reg) {
                all_cuda_devs.push_back(d);
            }
        }
    }

    std::string sig;
    for (size_t i = 0; i < devs.size(); ++i) {
        if (i > 0) {
            sig += ",";
        }
        ggml_backend_dev_t d = devs[i];
        const char * dname = d ? ggml_backend_dev_name(d) : "null";
        sig += dname ? dname : "null";
        if (d != nullptr && cuda_reg != nullptr && ggml_backend_dev_backend_reg(d) == cuda_reg && dev_props != nullptr) {
            int ord = -1;
            for (size_t j = 0; j < all_cuda_devs.size(); ++j) {
                if (all_cuda_devs[j] == d) {
                    ord = (int) j;
                    break;
                }
            }
            int cc = 0, compiled_cc = -1, nsm = 0, warp_size = 0;
            bool device_ok = false, graphs_compiled = false;
            if (ord >= 0 && dev_props(ord, &cc, &compiled_cc, &nsm, &warp_size, &device_ok, &graphs_compiled)) {
                char buf[128];
                snprintf(buf, sizeof(buf), "(cc=%d,comp=%d,sm=%d,ws=%d,ok=%d,cg=%d)",
                         cc, compiled_cc, nsm, warp_size, (int) device_ok, (int) graphs_compiled);
                sig += buf;
            }
        }
    }
    return sig;
}

static size_t server_prompt_cache_count_sig_devs(const std::string & sig) {
    if (sig.empty() || sig == "cpu_only" || sig == "no_gpu") {
        return 0;
    }
    size_t count = 1;
    int depth = 0;
    for (char c : sig) {
        if (c == '(') {
            ++depth;
        } else if (c == ')' && depth > 0) {
            --depth;
        } else if (c == ',' && depth == 0) {
            ++count;
        }
    }
    return count;
}

static std::string server_prompt_cache_unres_nonce(const char * tag) {
    static std::atomic<uint64_t> seq{0};
    const uint64_t n = seq.fetch_add(1, std::memory_order_relaxed) + 1;
    const long long ts = (long long) std::chrono::steady_clock::now().time_since_epoch().count();
    char buf[96];
    snprintf(buf, sizeof(buf), "%s:%d:%lld:%" PRIu64, tag, pc_getpid(), ts, n);
    return std::string(buf);
}

std::string server_prompt_cache_nano_q8mv_key(
        const common_params & params,
        int32_t n_ubatch_tgt,
        int32_t n_batch_tgt,
        int32_t n_ubatch_dft,
        const llama_model * model_tgt,
        const llama_model * model_dft,
        const std::string & device_sig_override,
        const std::string & placement_sig_override) {
    const ggml_nano_q8mv_env_inputs     q8mv_in = ggml_nano_q8mv_read_env_inputs();
    const ggml_nano_q8mv_effective_state q8mv_st = ggml_nano_q8mv_eval_env(&q8mv_in);
    if (!q8mv_st.active) {
        return {};
    }

    std::string k;
    auto add = [&](const char * name, const std::string & v) {
        k += name;
        k += '=';
        k += v;
        k += ';';
    };

    add("LLAMA_NANO_Q8MV", "1");
    if (q8mv_st.splitk) {
        add("LLAMA_NANO_Q8MV_SPLITK", "1");
    }
    char eff_buf[768];
    if (ggml_nano_q8mv_format_eff_key(&q8mv_st, eff_buf, sizeof(eff_buf)) > 0) {
        add("nano_q8mv_eff", eff_buf);
    }

    // Physical microbatch width & dynamic ub ladder: A is strictly width-1, so -ub 1 vs -ub 2
    // executes distinct activation arithmetic on the same prompt.
    const char * ubdef_env  = getenv("LLAMA_UBDEFAULT");
    const char * ladder_env = getenv("LLAMA_DEEPCTX_LADDER");
    const bool ubdef_on  = !(ubdef_env && ubdef_env[0] == '0');
    const bool ladder_on = ubdef_on
        ? (!ladder_env || !ladder_env[0] || strcmp(ladder_env, "0") != 0)
        : (ladder_env && strcmp(ladder_env, "1") == 0);
    {
        char ub_buf[128];
        snprintf(ub_buf, sizeof(ub_buf), "ub=%d,b=%d,dft_ub=%d,ubdef=%d,ladder=%d",
                 (int) n_ubatch_tgt, (int) n_batch_tgt, (int) n_ubatch_dft,
                 (int) ubdef_on, (int) (ladder_on && params.n_gpu_layers != 0));
        add("nano_q8mv_ub", ub_buf);
    }

    // Backend/device routing, lossless tensor_split, explicit tensor_buft_overrides,
    // and resolved model tensor/device placement digest.
    std::string dev_val = "ngl=" + std::to_string(params.n_gpu_layers) +
                          ",split=" + std::to_string((int) params.split_mode) +
                          ",main=" + std::to_string(params.main_gpu);
    int last_nz = -1;
    for (int i = 0; i < 128; ++i) {
        if (params.tensor_split[i] != 0.0f) {
            last_nz = i;
        }
    }
    if (last_nz >= 0) {
        dev_val += ",tsplit=";
        for (int i = 0; i <= last_nz; ++i) {
            if (i > 0) {
                dev_val += '/';
            }
            const float f = params.tensor_split[i] == 0.0f ? 0.0f : params.tensor_split[i];
            uint32_t bits = 0u;
            memcpy(&bits, &f, sizeof(bits));
            char fb[16];
            snprintf(fb, sizeof(fb), "%08x", bits);
            dev_val += fb;
        }
    }
    if (!params.tensor_buft_overrides.empty()) {
        std::string ot;
        for (const auto & o : params.tensor_buft_overrides) {
            if (o.pattern == nullptr) {
                break;
            }
            const char * bname = o.buft ? ggml_backend_buft_name(o.buft) : "null";
            const size_t plen = strlen(o.pattern);
            const size_t blen = strlen(bname);
            ot += std::to_string(plen) + ":" + o.pattern + "=" + std::to_string(blen) + ":" + bname + "|";
        }
        if (!ot.empty()) {
            dev_val += ",ot=" + ot;
        }
    }

    size_t n_gpu_devs = 0;
    const std::string dev_sig = device_sig_override.empty()
        ? server_prompt_cache_nano_q8mv_device_sig(params, &n_gpu_devs)
        : device_sig_override;
    if (!device_sig_override.empty()) {
        n_gpu_devs = server_prompt_cache_count_sig_devs(device_sig_override);
    }
    dev_val += ",devs=" + dev_sig;

    if (!placement_sig_override.empty()) {
        dev_val += ",place=" + placement_sig_override;
    } else if (model_tgt != nullptr) {
        char pbuf[128];
        if (llama_model_placement_digest(model_tgt, pbuf, sizeof(pbuf)) > 0) {
            dev_val += ",place=";
            dev_val += pbuf;
        } else {
            dev_val += ",place=" + server_prompt_cache_unres_nonce("unres_model");
        }
        if (model_dft != nullptr) {
            char dbuf[128];
            if (llama_model_placement_digest(model_dft, dbuf, sizeof(dbuf)) > 0) {
                dev_val += ",dplace=";
                dev_val += dbuf;
            } else {
                dev_val += ",dplace=" + server_prompt_cache_unres_nonce("unres_dft");
            }
        }
    } else if (params.n_gpu_layers != 0 && n_gpu_devs > 1 && last_nz < 0) {
        // Multi-GPU automatic free-memory placement cannot be determined reliably without
        // inspecting the loaded model; disable persistent cross-process reuse.
        dev_val += ",place=" + server_prompt_cache_unres_nonce("unres_auto");
    } else {
        dev_val += ",place=static";
    }
    add("nano_q8mv_dev", dev_val);

    return k;
}

static const char     PC_MAGIC[4] = {'L', 'C', 'P', 'C'};
static const uint32_t PC_VERSION  = 6;

static constexpr uint64_t PC_MAX_KEY_LEN  = 1u << 20;
static constexpr uint64_t PC_MAX_N_TOKENS = 1u << 26;
static constexpr uint32_t PC_MAX_N_CKPT   = 1u << 16;
static constexpr uint32_t PC_MAX_N_LORA   = 1u << 16;

// word-wise FNV-1a: 8 bytes per multiply, so hashing a multi-GiB entry costs a fraction of writing it
struct pc_hasher {
    uint64_t h = 0xcbf29ce484222325ull;
    uint8_t  buf[8];
    size_t   nb = 0;

    static constexpr uint64_t PRIME = 0x100000001b3ull;

    void word(const uint8_t * p) {
        uint64_t w;
        memcpy(&w, p, 8);
        h ^= w;
        h *= PRIME;
    }

    void update(const void * data, size_t n) {
        const uint8_t * p = (const uint8_t *) data;
        if (nb > 0) {
            while (nb < 8 && n > 0) {
                buf[nb++] = *p++;
                --n;
            }
            if (nb < 8) {
                return;
            }
            word(buf);
            nb = 0;
        }
        while (n >= 8) {
            word(p);
            p += 8;
            n -= 8;
        }
        while (n > 0) {
            buf[nb++] = *p++;
            --n;
        }
    }

    uint64_t final() const {
        uint64_t r = h;
        for (size_t i = 0; i < nb; ++i) {
            r ^= buf[i];
            r *= PRIME;
        }
        return r;
    }
};

uint64_t server_prompt_disk_hash(const void * data, size_t n, uint64_t seed) {
    pc_hasher hs;
    hs.h = seed;
    hs.update(data, n);
    return hs.final();
}

// identity of a model file: size plus a hash of its first and last MiB and 16 evenly spaced 64 KiB samples
std::string server_prompt_cache_file_identity(const std::string & path, int split_count) {
    if (split_count < 1 || split_count > UINT16_MAX) {
        throw std::runtime_error("prompt cache: invalid model split count");
    }
    if (split_count > 1) {
        std::vector<char> buf(path.size() + 1, 0);
        const int n = llama_split_prefix(buf.data(), buf.size(), path.c_str(), 0, split_count);
        if (n <= 0 || (size_t) n >= buf.size()) {
            throw std::runtime_error("prompt cache: invalid split model path: " + path);
        }
        const std::string prefix(buf.data(), n);
        std::string identity = "parts=" + std::to_string(split_count) + ":";
        for (int i = 0; i < split_count; ++i) {
            const int len = llama_split_path(buf.data(), buf.size(), prefix.c_str(), i, split_count);
            if (len <= 0 || (size_t) len >= buf.size()) {
                throw std::runtime_error("prompt cache: invalid split model path: " + path);
            }
            identity += server_prompt_cache_file_identity(std::string(buf.data(), len)) + ";";
        }
        return identity;
    }
    if (path.empty()) {
        return "none";
    }

    std::error_code ec;
    const uint64_t fsize = std::filesystem::file_size(pc_path(path), ec);
    if (ec) {
        throw std::runtime_error("prompt cache: cannot stat model file: " + path);
    }

    std::ifstream f(pc_path(path), std::ios::binary);
    if (!f) {
        throw std::runtime_error("prompt cache: cannot open model file: " + path);
    }
    uint64_t h = server_prompt_disk_hash(&fsize, sizeof(fsize));

    auto sample = [&](uint64_t off, uint64_t len) {
        if (off >= fsize) {
            return;
        }
        len = std::min(len, fsize - off);
        std::vector<char> buf(len);
        f.clear();
        f.seekg((std::streamoff) off);
        f.read(buf.data(), (std::streamsize) len);
        if (!f || (uint64_t) f.gcount() != len) {
            throw std::runtime_error("prompt cache: cannot read model file: " + path);
        }
        h = server_prompt_disk_hash(buf.data(), buf.size(), h);
    };

    const uint64_t MiB = 1024*1024;
    sample(0, MiB);
    for (int i = 1; i <= 16; ++i) {
        sample(fsize / 17 * i, 64*1024);
    }
    sample(fsize > MiB ? fsize - MiB : 0, MiB);

    return string_format("parts=1:%" PRIu64 ":%016" PRIx64, fsize, h);
}

struct pc_writer {
    FILE *    f  = nullptr;
    pc_hasher hs;
    bool      ok = true;
    // async layer only: write in chunks of at most 4 MiB, calling pace(n) after each (rate limit) and stopping
    // when aborting() turns true. Unset = one fwrite per call, as before.
    const std::function<void(size_t)> * pace     = nullptr;
    const std::function<bool()> *       aborting = nullptr;

    void bytes(const void * p, size_t n) {
        if (!ok || n == 0) {
            return;
        }
        if (!pace && !aborting) {
            if (fwrite(p, 1, n, f) != n) {
                ok = false;
                return;
            }
            hs.update(p, n);
            return;
        }
        const char * c = (const char *) p;
        while (n > 0) {
            if (aborting && *aborting && (*aborting)()) {
                ok = false;
                return;
            }
            const size_t k = std::min<size_t>(n, 4u << 20);
            if (fwrite(c, 1, k, f) != k) {
                ok = false;
                return;
            }
            hs.update(c, k);
            if (pace && *pace) {
                (*pace)(k);
            }
            c += k;
            n -= k;
        }
    }

    template <typename T> void val(const T & v) { bytes(&v, sizeof(T)); }

    void blob(const std::vector<uint8_t> & v) {
        val<uint64_t>(v.size());
        bytes(v.data(), v.size());
    }
};

struct pc_reader {
    FILE *    f  = nullptr;
    pc_hasher hs;
    uint64_t  remaining = 0; // bytes left in the file
    size_t    ram_remaining = SIZE_MAX;
    bool      ram_exceeded = false;
    bool      ok = true;

    bool claim(size_t n) {
        if (n > ram_remaining) {
            ram_exceeded = true;
            return false;
        }
        ram_remaining -= n;
        return true;
    }

    bool bytes(void * p, size_t n) {
        if (!ok) {
            return false;
        }
        if (n > remaining || (n > 0 && fread(p, 1, n, f) != n)) {
            ok = false;
            return false;
        }
        remaining -= n;
        hs.update(p, n);
        return true;
    }

    template <typename T> bool val(T & v) { return bytes(&v, sizeof(T)); }

    bool blob(std::vector<uint8_t> & v) {
        uint64_t n = 0;
        if (!val(n) || n > remaining || n > SIZE_MAX || !claim((size_t) n)) {
            ok = false;
            return false;
        }
        v.resize(n);
        return bytes(v.data(), n);
    }
};

static int64_t pc_mtime_ns(const std::string & file) {
    std::error_code ec;
    const auto t = fs::last_write_time(pc_path(file), ec);
    if (ec) {
        return 0;
    }
    return (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
}

static bool pc_starts_with(const std::string & s, const char * p) {
    return s.rfind(p, 0) == 0;
}

static bool pc_ends_with(const std::string & s, const char * p) {
    const size_t n = strlen(p);
    return s.size() >= n && s.compare(s.size() - n, n, p) == 0;
}

static size_t pc_common_prefix(const llama_tokens & a, const llama_tokens & b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) {
        ++i;
    }
    return i;
}

// stored tokens -> index cells; a serialized prompt with media also yields its placeholder chunks
static bool pc_unpack(llama_tokens stored, llama_tokens & cells, std::shared_ptr<const server_tokens> & media) {
    media.reset();
    if (stored.empty() || stored[0] != LLAMA_TOKEN_NULL) {
        cells = std::move(stored);
        return true;
    }
    try {
        auto st = std::make_shared<server_tokens>(server_tokens::deserialize(stored, true));
        cells.resize(st->size());
        for (size_t i = 0; i < cells.size(); ++i) {
            cells[i] = (*st)[i];
        }
        media = std::move(st);
        return true;
    } catch (const std::exception &) {
        return false;
    }
}

// a media cell (LLAMA_TOKEN_NULL) against a text token ends the prefix; two media prompts compare their chunks
static size_t pc_tokens_lcp(const llama_tokens & a_cells, const server_tokens * a_media,
                            const llama_tokens & b_cells, const server_tokens * b_media) {
    if (a_media && b_media) {
        return a_media->get_common_prefix(*b_media);
    }
    const bool one_media = (a_media != nullptr) != (b_media != nullptr);
    const size_t n = std::min(a_cells.size(), b_cells.size());
    size_t i = 0;
    while (i < n && a_cells[i] == b_cells[i] && (!one_media || a_cells[i] != LLAMA_TOKEN_NULL)) {
        ++i;
    }
    return i;
}

static size_t pc_entry_lcp(const server_prompt_disk_entry & e, const llama_tokens & cells, const server_tokens * media) {
    return pc_tokens_lcp(e.tokens, e.media.get(), cells, media);
}

size_t server_prompt_disk_lcp(const server_prompt_disk_entry & e, const server_tokens & tokens) {
    if (e.media && tokens.has_media()) {
        return e.media->get_common_prefix(tokens);
    }
    const bool one_media = (e.media != nullptr) != tokens.has_media();
    const size_t n = std::min(e.tokens.size(), tokens.size());
    size_t i = 0;
    while (i < n && e.tokens[i] == tokens[i] && (!one_media || e.tokens[i] != LLAMA_TOKEN_NULL)) {
        ++i;
    }
    return i;
}

size_t server_prompt_disk_plan_lcp(const llama_tokens & plan_idx, const server_tokens * plan_media, const llama_tokens & tokens) {
    return pc_tokens_lcp(plan_idx, plan_media, tokens, nullptr);
}

size_t server_prompt_disk_plan_lcp(const llama_tokens & plan_idx, const server_tokens * plan_media, const server_tokens & tokens) {
    if (plan_media && tokens.has_media()) {
        return plan_media->get_common_prefix(tokens);
    }
    const bool one_media = (plan_media != nullptr) != tokens.has_media();
    const size_t n = std::min(plan_idx.size(), tokens.size());
    size_t i = 0;
    while (i < n && plan_idx[i] == tokens[i] && (!one_media || plan_idx[i] != LLAMA_TOKEN_NULL)) {
        ++i;
    }
    return i;
}

size_t server_prompt_disk_tier::size() const {
    size_t res = 0;
    for (const auto & e : entries) {
        res += e.size;
    }
    return res;
}

size_t server_prompt_disk_tier::n_match() const {
    size_t res = 0;
    for (const auto & e : entries) {
        res += e.match ? 1 : 0;
    }
    return res;
}

bool server_prompt_disk_tier::open(const std::string & dir_in, const std::string & key_in, size_t limit_bytes, std::string & err) {
    dir.clear();
    entries.clear();
    inflight_bytes = 0;
    doomed.clear();

    if (dir_in.empty()) {
        err = "no directory";
        return false;
    }

    std::error_code ec;
    fs::create_directories(pc_path(dir_in), ec);
    if (ec || !fs::is_directory(pc_path(dir_in), ec)) {
        err = "cannot create directory " + dir_in + (ec ? ": " + ec.message() : "");
        return false;
    }

    // write probe: a directory that exists but cannot be written would fail on every spill
    {
        const std::string probe = pc_path_str(pc_path(dir_in) / (".pc-probe-" + std::to_string(pc_getpid()) + ".tmp"));
        FILE * f = ggml_fopen(probe.c_str(), "wb");
        bool ok = f != nullptr;
        if (f) {
            ok = fwrite("p", 1, 1, f) == 1;
            ok = (fclose(f) == 0) && ok;
        }
        fs::remove(pc_path(probe), ec);
        if (!ok) {
            err = "directory " + dir_in + " is not writable";
            return false;
        }
    }

    dir      = dir_in;
    key      = key_in;
    key_hash = server_prompt_disk_hash(key.data(), key.size());
    limit    = limit_bytes;

    if (!space_fn) {
        space_fn = [](const std::string & d, uint64_t & capacity, uint64_t & available) {
            std::error_code ec2;
            const auto si = fs::space(pc_path(d), ec2);
            if (ec2) {
                return false;
            }
            capacity  = si.capacity;
            available = si.available;
            return true;
        };
    }

    scan(true);

    if (limit > 0) {
        while (!entries.empty() && size() > limit) {
            remove(entries.begin());
        }
    }

    return true;
}

bool server_prompt_disk_tier::parse_header(const std::string & file, server_prompt_disk_entry & e, bool & bad) const {
    bad = false;

    std::error_code ec;
    const uint64_t fsize = fs::file_size(pc_path(file), ec);
    if (ec) {
        return false; // vanished or unreadable: not ours to delete
    }

    std::ifstream f(pc_path(file), std::ios::binary);
    if (!f) {
        return false;
    }

    char     magic[4];
    uint32_t version  = 0;
    uint64_t khash    = 0;
    uint32_t key_len  = 0;
    uint64_t n_tokens = 0;
    uint64_t payload  = 0;
    int32_t  lp       = 0;

    f.read(magic, 4);
    f.read((char *) &version, sizeof(version));
    if (!f || memcmp(magic, PC_MAGIC, 4) != 0 || version != PC_VERSION) {
        bad = true; // includes v1 files (no model/KV key), v2/v3 (no lora scales), v5 (no loop_passes)
        return false;
    }

    f.read((char *) &khash, sizeof(khash));
    f.read((char *) &key_len, sizeof(key_len));
    if (!f || key_len > PC_MAX_KEY_LEN) {
        bad = true;
        return false;
    }

    std::string fkey(key_len, '\0');
    f.read(fkey.data(), key_len);
    f.read((char *) &lp, sizeof(lp));
    f.read((char *) &n_tokens, sizeof(n_tokens));
    if (!f || n_tokens > PC_MAX_N_TOKENS) {
        bad = true;
        return false;
    }

    const bool match = khash == key_hash && fkey == key;

    llama_tokens tokens;
    if (match) {
        tokens.resize(n_tokens);
        f.read((char *) tokens.data(), n_tokens * sizeof(llama_token));
    } else {
        f.seekg((std::streamoff) (n_tokens * sizeof(llama_token)), std::ios::cur);
    }
    f.read((char *) &payload, sizeof(payload));
    if (!f) {
        bad = true;
        return false;
    }

    const uint64_t header = 4 + 4 + 8 + 4 + (uint64_t) key_len + 4 + 8 + n_tokens * sizeof(llama_token) + 8;
    if (header + payload + 8 != fsize) {
        bad = true; // truncated or trailing garbage
        return false;
    }

    if (match && !pc_unpack(std::move(tokens), e.tokens, e.media)) {
        bad = true; // media chunks that do not deserialize
        return false;
    }

    // Best-effort scan of saved checkpoint token positions inside the v5 payload (zero bulk reads;
    // any payload corruption is still left to read()'s full FNV-1a checksum verification).
    if (match) {
        uint64_t rem = payload;
        auto skip_blob = [&](uint64_t * len_out = nullptr) -> bool {
            uint64_t len = 0;
            if (rem < sizeof(len) || !f.read((char *) &len, sizeof(len))) {
                return false;
            }
            rem -= sizeof(len);
            if (len > rem) {
                return false;
            }
            if (len > 0) {
                f.seekg((std::streamoff) len, std::ios::cur);
                if (!f) {
                    return false;
                }
                rem -= len;
            }
            if (len_out) {
                *len_out = len;
            }
            return true;
        };
        std::vector<int64_t> ckpts;
        uint32_t n_ckpt = 0;
        bool ok_scan = skip_blob() && skip_blob() && skip_blob() &&
                       rem >= sizeof(n_ckpt) && bool(f.read((char *) &n_ckpt, sizeof(n_ckpt))) &&
                       n_ckpt <= PC_MAX_N_CKPT;
        if (ok_scan) {
            rem -= sizeof(n_ckpt);
            ckpts.reserve(n_ckpt);
            for (uint32_t i = 0; i < n_ckpt; ++i) {
                int64_t cp_n_tokens = 0;
                int32_t cp_meta[3]  = {};
                if (rem < sizeof(cp_n_tokens) + sizeof(cp_meta) ||
                    !f.read((char *) &cp_n_tokens, sizeof(cp_n_tokens)) ||
                    !f.read((char *) cp_meta, sizeof(cp_meta))) {
                    ok_scan = false;
                    break;
                }
                rem -= sizeof(cp_n_tokens) + sizeof(cp_meta);
                uint64_t len_tgt = 0, len_dft = 0, len_spec = 0;
                if (!skip_blob(&len_tgt) || !skip_blob(&len_dft) || !skip_blob(&len_spec)) {
                    ok_scan = false;
                    break;
                }
                if (cp_n_tokens > 0 && (len_tgt > 0 || len_dft > 0 || len_spec > 0)) {
                    ckpts.push_back(cp_n_tokens);
                }
            }
        }
        if (ok_scan) {
            e.checkpoint_n_tokens = std::move(ckpts);
        }
    }

    e.file        = file;
    e.size        = fsize;
    e.mtime       = pc_mtime_ns(file);
    e.loop_passes = lp;
    e.match       = match;

    return true;
}

void server_prompt_disk_tier::scan(bool initial) {
    std::error_code ec;

    if (!initial) {
        for (auto it = entries.begin(); it != entries.end();) {
            if (!fs::exists(pc_path(it->file), ec)) {
                it = entries.erase(it); // removed by another server sharing the directory
            } else {
                ++it;
            }
        }
    }

    const auto now = fs::file_time_type::clock::now();

    for (fs::directory_iterator di(pc_path(dir), ec), end; !ec && di != end; di.increment(ec)) {
        const auto & de = *di;
        std::error_code ec2;
        if (!de.is_regular_file(ec2)) {
            continue;
        }

        const std::string name = pc_path_str(de.path().filename());
        const std::string path = pc_path_str(de.path());

        if (pc_starts_with(name, ".pc-") && pc_ends_with(name, ".tmp")) {
            // a writer that crashed (or was killed) mid-write leaves its temp file behind
            const auto t = fs::last_write_time(de.path(), ec2);
            if (initial && !ec2 && now - t > std::chrono::seconds(tmp_stale_s)) {
                SRV_WRN("prompt cache disk tier: removing stale partial entry %s\n", path.c_str());
                fs::remove(de.path(), ec2);
                n_removed_bad++;
            }
            continue;
        }

        if (!pc_starts_with(name, "pc-") || !pc_ends_with(name, ".bin")) {
            continue;
        }

        if (!initial && std::any_of(entries.begin(), entries.end(), [&](const auto & e) { return e.file == path; })) {
            continue;
        }

        server_prompt_disk_entry e;
        bool bad = false;
        if (parse_header(path, e, bad)) {
            entries.push_back(std::move(e));
        } else if (bad) {
            SRV_WRN("prompt cache disk tier: removing corrupt or outdated entry %s\n", path.c_str());
            fs::remove(de.path(), ec2);
            n_removed_bad++;
        }
    }

    // eviction order = last write or restore, rebuilt from the file modification times
    entries.sort([](const server_prompt_disk_entry & a, const server_prompt_disk_entry & b) {
        return a.mtime != b.mtime ? a.mtime < b.mtime : a.file < b.file;
    });

    expire();
}

void server_prompt_disk_tier::expire() {
    if (max_age_s <= 0) {
        return;
    }
    const int64_t now = (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(fs::file_time_type::clock::now().time_since_epoch()).count();
    const int64_t max_age_ns = max_age_s * 1000000000LL;
    for (auto it = entries.begin(); it != entries.end();) {
        // mtime 0 = unknown; times since the file clock's epoch can be negative
        if (it->mtime != 0 && now - it->mtime > max_age_ns) {
            SRV_INF("prompt cache disk tier: removing entry unused for %.1f days (%.1f MiB%s)\n", (now - it->mtime) / 86400e9,
                    it->size / (1024.0 * 1024.0), it->match ? "" : ", other model/config");
            auto cur = it++;
            remove(cur);
        } else {
            ++it;
        }
    }
}

void server_prompt_disk_tier::remove(std::list<server_prompt_disk_entry>::iterator it) {
    dispose(it->file);
    entries.erase(it);
}

void server_prompt_disk_tier::dispose(const std::string & file) {
    std::error_code ec;
    if (unlink_later) {
        const fs::path p = pc_path(file);
        const std::string trash = pc_path_str(p.parent_path() / (".pc-del-" + pc_path_str(p.filename()) + ".tmp"));
        fs::rename(p, pc_path(trash), ec);
        if (!ec) {
            unlink_later(trash);
            return;
        }
    }
    fs::remove(pc_path(file), ec);
}

void server_prompt_disk_tier::touch(std::list<server_prompt_disk_entry>::iterator it) {
    doomed.erase(it->file); // used again: an in-flight async write no longer removes it
    std::error_code ec;
    fs::last_write_time(pc_path(it->file), fs::file_time_type::clock::now(), ec);
    if (!ec) {
        it->mtime = pc_mtime_ns(it->file);
    }
    entries.splice(entries.end(), entries, it);
}

void server_prompt_disk_tier::enforce_limit() {
    scan(false);

    if (limit == 0) {
        return;
    }

    while (!entries.empty() && size() > limit) {
        SRV_INF("prompt cache disk tier: limit %.1f MiB reached, removing least recently used entry (%.1f MiB%s)\n",
                limit / (1024.0 * 1024.0), entries.front().size / (1024.0 * 1024.0), entries.front().match ? "" : ", other model/config");
        remove(entries.begin());
    }
}

std::vector<const common_prompt_checkpoint *> server_prompt_keep_checkpoints(
        const std::list<common_prompt_checkpoint> & checkpoints, size_t n_tokens, size_t ckpt_keep) {
    std::vector<const common_prompt_checkpoint *> all;
    for (const auto & c : checkpoints) {
        all.push_back(&c);
    }
    if (ckpt_keep == 0 || all.size() <= ckpt_keep) {
        return all;
    }
    // newest first: the ckpt_keep newest, then one each time the distance from the end has doubled
    std::vector<size_t> idx(all.size());
    for (size_t i = 0; i < idx.size(); ++i) {
        idx[i] = i;
    }
    std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return all[a]->pos_max > all[b]->pos_max; });
    std::vector<bool> keep(all.size(), false);
    int64_t last_dist = 0;
    // [CKPTDYN] LLAMA_SERVER_CKPT_BRANCH: message-boundary checkpoints are kept on top of the doubling grid
    static const bool keep_branch = [] {
        const char * e = getenv("LLAMA_SERVER_CKPT_BRANCH");
        return e != nullptr && *e != '\0' && strcmp(e, "0") != 0;
    }();
    // [CKMSG] LLAMA_CKPT_MSG (default on; =0 disables): keep pinned system-prompt-end checkpoint and recent message starts
    static const bool keep_msg = [] {
        const char * e = getenv("LLAMA_CKPT_MSG");
        if (e != nullptr && *e != '\0') {
            return atoi(e) != 0;
        }
        const char * g = getenv("LLAMA_RTB_CKPTGAP");
        const bool rtb_gap = g != nullptr && *g != '\0' && strcmp(g, "0") != 0;
        return !keep_branch && !rtb_gap;
    }();
    size_t extra_branch_kept = 0;
    const size_t extra_branch_cap = std::max<size_t>(ckpt_keep, 8);
    for (size_t r = 0; r < idx.size(); ++r) {
        const int64_t dist = std::max<int64_t>(1, (int64_t) n_tokens - (int64_t) all[idx[r]]->pos_max);
        if (r < ckpt_keep || dist >= 2 * last_dist) {
            keep[idx[r]] = true;
            last_dist    = dist;
        } else if (keep_msg && all[idx[r]]->pinned) {
            keep[idx[r]] = true;
        } else if ((keep_branch && all[idx[r]]->branch) ||
                (keep_msg && all[idx[r]]->branch && extra_branch_kept < extra_branch_cap)) {
            keep[idx[r]] = true;
            ++extra_branch_kept;
        }
    }
    // Always preserve the earliest checkpoint so partial-prefix hits in the first half of a prompt
    // do not fall all the way back to token 0 once the doubling stride exceeds n_tokens / 2 (GH #143).
    if (!idx.empty()) {
        keep[idx.back()] = true;
    }
    std::vector<const common_prompt_checkpoint *> out;
    for (size_t i = 0; i < all.size(); ++i) {
        if (keep[i]) {
            out.push_back(all[i]);
        }
    }
    return out;
}

int64_t server_prompt_disk_tier::clock_us() const {
    return clock_us_fn ? clock_us_fn() : ggml_time_us();
}

uint64_t server_prompt_disk_tier::guard_floor(uint64_t capacity) const {
    uint64_t floor = (uint64_t) (guard_frac * (double) capacity);
    if (guard_cap > 0) {
        floor = std::min(floor, guard_cap);
    }
    return std::max(floor, guard_abs);
}

std::string server_prompt_disk_tier::guard_rule() const {
    constexpr double GiB = 1024.0*1024.0*1024.0;
    char buf[128];
    if (guard_cap > 0) {
        snprintf(buf, sizeof(buf), "%.3g%% of the filesystem in [%.1f GiB, %.1f GiB]", guard_frac * 100.0, guard_abs / GiB, guard_cap / GiB);
    } else {
        snprintf(buf, sizeof(buf), "max(%.3g%%, %.2f GiB)", guard_frac * 100.0, guard_abs / GiB);
    }
    return buf;
}

server_prompt_disk_tier::space_info server_prompt_disk_tier::space_check() const {
    space_info si;
    if (!space_fn || !space_fn(dir, si.capacity, si.available)) {
        return si;
    }

    si.reserve = guard_floor(si.capacity);
    si.want    = limit > 0 ? limit - std::min<uint64_t>(size(), limit) : guard_abs;

    if (si.available <= si.reserve) {
        si.state = SPACE_BELOW;
    } else if (si.available - si.reserve < si.want) {
        si.state = SPACE_NEAR;
    } else {
        si.state = SPACE_OK;
    }

    return si;
}

bool server_prompt_disk_tier::guard_allows(uint64_t need, uint64_t inflight) {
    uint64_t capacity = 0, available = 0;
    if (!space_fn || !space_fn(dir, capacity, available)) {
        return true; // cannot query: the write itself will fail cleanly if the disk is full
    }

    const uint64_t reserve = guard_floor(capacity);

    constexpr double GiB = 1024.0*1024.0*1024.0;

    if (available < need + inflight + reserve && unlink_wait) {
        // files handed to the delete thread still hold their space: let them go before giving up on this write
        unlink_wait();
        if (!space_fn(dir, capacity, available)) {
            return true;
        }
    }

    if (available < need + inflight + reserve) {
        n_guard_skips++;
        bytes_guard_skips += need;

        const int64_t t_now = clock_us();
        if (!guard_active) {
            SRV_WRN("prompt cache disk tier: skipping writes, %.1f GiB free of %.1f GiB (keeping at least %.1f GiB free: %s); "
                    "entries evicted from RAM are lost until space is freed\n",
                    available / GiB, capacity / GiB, reserve / GiB, guard_rule().c_str());
            SRV_WRN("%s", "prompt cache disk tier: --cache-disk-min-free N (MiB, NG for GiB, N% of the filesystem) sets the free space to keep\n");
            guard_active     = true;
            guard_t_warn     = t_now;
            guard_skips_warn = n_guard_skips;
            n_guard_warnings++;
        } else if ((double) (t_now - guard_t_warn) >= guard_warn_interval_s * 1e6) {
            SRV_WRN("prompt cache disk tier: still skipping writes (%zu skipped since the last warning, %zu in total, %.1f GiB not written); "
                    "%.1f GiB free, floor %.1f GiB\n",
                    n_guard_skips - guard_skips_warn, n_guard_skips, bytes_guard_skips / GiB, available / GiB, reserve / GiB);
            guard_t_warn     = t_now;
            guard_skips_warn = n_guard_skips;
            n_guard_warnings++;
        }
        return false;
    }

    if (guard_active) {
        SRV_INF("prompt cache disk tier: free space recovered (%.1f GiB free), resuming writes (%zu writes skipped in total)\n",
                available / GiB, n_guard_skips);
        guard_active = false;
    }

    return true;
}

bool server_prompt_disk_tier::write(const llama_tokens & tokens,
                                    const std::vector<uint8_t> & main,
                                    const std::vector<uint8_t> & drft,
                                    const std::list<common_prompt_checkpoint> & checkpoints,
                                    const std::vector<uint8_t> & spec,
                                    const std::vector<float> & lora_scales, size_t ram_budget,
                                    const server_tokens * prompt,
                                    int32_t loop_passes) {
    write_plan plan;
    switch (prepare_write(tokens, main, drft, checkpoints, spec, lora_scales, ram_budget, prompt, loop_passes, false, plan)) {
        case write_prep::DONE:   return true;
        case write_prep::FAILED: return false;
        case write_prep::READY:  break;
    }

    const int64_t t_start = ggml_time_us();
    const bool ok = write_file(plan, main, drft, checkpoints, spec, lora_scales);
    return commit_write(plan, ok, ggml_time_us() - t_start);
}

server_prompt_disk_tier::write_prep server_prompt_disk_tier::prepare_write(const llama_tokens & tokens,
                                    const std::vector<uint8_t> & main,
                                    const std::vector<uint8_t> & drft,
                                    const std::list<common_prompt_checkpoint> & checkpoints,
                                    const std::vector<uint8_t> & spec,
                                    const std::vector<float> & lora_scales, size_t ram_budget,
                                    const server_tokens * prompt, int32_t loop_passes,
                                    bool async, write_plan & plan) {
    const bool with_media = prompt != nullptr && prompt->has_media();
    const size_t n_cells = with_media ? prompt->size() : tokens.size();
    if (!enabled() || n_cells == 0 || main.empty()) {
        return write_prep::FAILED;
    }

    // fork: bound the I/O buffer and new token index before any bulk write allocation.
    const size_t overhead = (4u << 20) + 8192;
    if (ram_budget != SIZE_MAX && (ram_budget < overhead || n_cells > (ram_budget - overhead) / sizeof(llama_token))) {
        SRV_WRN("%s", "prompt cache disk write skipped to keep its RAM budget\n");
        return write_prep::FAILED;
    }

    // a prompt with media is stored serialized; the index keeps its cells and placeholder chunks
    llama_tokens packed;
    llama_tokens cells;
    std::shared_ptr<const server_tokens> media;
    if (with_media) {
        try {
            const std::vector<char> buf = prompt->serialize();
            packed.resize(buf.size() / sizeof(llama_token));
            memcpy(packed.data(), buf.data(), packed.size() * sizeof(llama_token));
        } catch (const std::exception & ex) {
            SRV_WRN("prompt cache disk tier: cannot serialize a prompt with media: %s\n", ex.what());
            return write_prep::FAILED;
        }
        if (packed.size() > PC_MAX_N_TOKENS || !pc_unpack(packed, cells, media)) {
            SRV_WRN("%s", "prompt cache disk tier: a prompt with media did not round-trip, not writing\n");
            return write_prep::FAILED;
        }
    }
    const llama_tokens & stored = with_media ? packed : tokens;
    const llama_tokens & idx    = with_media ? cells  : tokens;

    // already on disk (this prompt is a prefix of, or equal to, a stored one with matching loop_passes). An entry an in-flight
    // async write is about to remove does not count: the new prompt must be written, or it would be lost with it.
    for (const auto & e : entries) {
        if (e.match && !doomed.count(e.file) && e.loop_passes == loop_passes && pc_entry_lcp(e, idx, media.get()) == idx.size()) {
            SRV_TRC("prompt cache disk tier: prompt with %zu tokens is already on disk\n", idx.size());
            return write_prep::DONE;
        }
    }

    uint64_t payload = 8 + main.size() + 8 + drft.size() + 8 + spec.size() + 4;
    for (const auto & c : checkpoints) {
        payload += 8 + 4 + 4 + 4 + 8 + c.tgt_joined_size() + 8 + c.data_dft.size() + 8 + c.data_spec.size();
    }
    payload += 4 + lora_scales.size() * sizeof(float);
    const uint64_t header = 4 + 4 + 8 + 4 + key.size() + 4 + 8 + stored.size() * sizeof(llama_token) + 8;
    const uint64_t total  = header + payload + 8;

    if (limit > 0 && total > limit) {
        SRV_WRN("prompt cache disk tier: entry of %.1f MiB exceeds the disk limit of %.1f MiB, not writing\n",
                total / (1024.0 * 1024.0), limit / (1024.0 * 1024.0));
        return write_prep::FAILED;
    }

    if (!guard_allows(total, inflight_bytes)) {
        return write_prep::FAILED;
    }

    // make room first, so the directory never exceeds the limit (writes still in flight count: they land soon).
    // An async write picks the same victims (the least recently used, the same sums) but removes them only at its
    // commit: deleting committed entries now, while the new file is still being written (seconds), would leave lookups
    // with fewer entries than the synchronous path ever shows (it blocks the main loop for the whole write). Until then
    // the victims stay readable and no longer count as "already on disk".
    scan(false);
    if (limit > 0) {
        uint64_t doomed_bytes = 0;
        for (const auto & e : entries) {
            if (doomed.count(e.file)) {
                doomed_bytes += e.size;
            }
        }
        for (auto it = entries.begin(); it != entries.end() && size() - (async ? doomed_bytes : 0) + inflight_bytes + total > limit;) {
            if (async && doomed.count(it->file)) {
                ++it;
                continue;
            }
            SRV_INF("prompt cache disk tier: making room, removing least recently used entry (%.1f MiB%s)\n",
                    it->size / (1024.0 * 1024.0), it->match ? "" : ", other model/config");
            if (async) {
                doomed.insert(it->file);
                plan.doomed.push_back(it->file);
                doomed_bytes += it->size;
                ++it;
            } else {
                remove(entries.begin());
                it = entries.begin();
            }
        }
    }

    const int      pid  = pc_getpid();
    const uint64_t s    = seq++;
    const auto     t_us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch()).count();

    char name[96];
    snprintf(name, sizeof(name), "pc-%016" PRIx64 "-%d-%" PRIu64 ".bin", (uint64_t) t_us, pid, s);
    plan.file     = pc_path_str(pc_path(dir) / name);
    plan.tmp      = pc_path_str(pc_path(dir) / (std::string(".") + name + ".tmp"));
    plan.key      = key;
    plan.key_hash = key_hash;
    plan.total    = total;
    plan.stored   = stored;
    plan.idx      = idx;
    plan.media    = media;
    plan.loop_passes = loop_passes;
    plan.async    = async;
    plan.n_checkpoints = checkpoints.size();
    for (const auto & c : checkpoints) {
        if (!c.empty() && c.n_tokens > 0) {
            plan.ckpt_n_tokens.push_back(c.n_tokens);
        }
    }
    if (async) {
        inflight_bytes += total;
    }
    return write_prep::READY;
}

bool server_prompt_disk_tier::write_file(const write_plan & plan,
                                         const std::vector<uint8_t> & main,
                                         const std::vector<uint8_t> & drft,
                                         const std::list<common_prompt_checkpoint> & checkpoints,
                                         const std::vector<uint8_t> & spec,
                                         const std::vector<float> & lora_scales,
                                         const std::function<void(size_t)> & pace,
                                         const std::function<bool()> & aborting) {
    const llama_tokens & stored = plan.stored;
    const std::string  & tmp    = plan.tmp;
    const std::string  & file   = plan.file;
    const uint64_t payload = plan.total - (4 + 4 + 8 + 4 + plan.key.size() + 4 + 8 + stored.size() * sizeof(llama_token) + 8) - 8;

    FILE * f = ggml_fopen(tmp.c_str(), "wb");
    if (!f) {
        SRV_WRN("prompt cache disk tier: cannot open %s for writing\n", tmp.c_str());
        return false;
    }
    std::vector<char> iobuf(4u << 20);
    setvbuf(f, iobuf.data(), _IOFBF, iobuf.size());

    pc_writer w;
    w.f = f;
    w.pace     = pace ? &pace : nullptr;
    w.aborting = aborting ? &aborting : nullptr;
    w.bytes(PC_MAGIC, 4);
    w.val<uint32_t>(PC_VERSION);
    w.val<uint64_t>(plan.key_hash);
    w.val<uint32_t>((uint32_t) plan.key.size());
    w.bytes(plan.key.data(), plan.key.size());
    w.val<int32_t>(plan.loop_passes);
    w.val<uint64_t>(stored.size());
    w.bytes(stored.data(), stored.size() * sizeof(llama_token));
    w.val<uint64_t>(payload);
    w.blob(main);
    w.blob(drft);
    w.blob(spec);
    w.val<uint32_t>((uint32_t) checkpoints.size());
    for (const auto & c : checkpoints) {
        w.val<int64_t>(c.n_tokens);
        w.val<int32_t>(c.id_task);
        w.val<int32_t>(c.pos_min);
        w.val<int32_t>(c.pos_max);
        w.blob(c.tgt_joined().read());
        w.blob(c.data_dft.read());
        w.blob(c.data_spec);
    }
    w.val<uint32_t>((uint32_t) lora_scales.size());
    w.bytes(lora_scales.data(), lora_scales.size() * sizeof(float));
    const uint64_t checksum = w.hs.final();
    if (w.ok && fwrite(&checksum, 1, sizeof(checksum), f) != sizeof(checksum)) {
        w.ok = false;
    }
    const bool closed = fclose(f) == 0;

    std::error_code ec;
    if (!w.ok || !closed) {
        if (aborting && aborting()) {
            SRV_INF("prompt cache disk tier: write of %s abandoned at shutdown\n", tmp.c_str());
        } else {
            SRV_WRN("prompt cache disk tier: failed to write %s\n", tmp.c_str());
        }
        fs::remove(pc_path(tmp), ec);
        return false;
    }

    fs::rename(pc_path(tmp), pc_path(file), ec);
    if (ec) {
        SRV_WRN("prompt cache disk tier: failed to rename %s: %s\n", tmp.c_str(), ec.message().c_str());
        fs::remove(pc_path(tmp), ec);
        return false;
    }
    return true;
}

bool server_prompt_disk_tier::commit_write(const write_plan & plan, bool ok, int64_t elapsed_us) {
    if (plan.async) {
        inflight_bytes = inflight_bytes > plan.total ? inflight_bytes - plan.total : 0;
    }
    if (!ok) {
        for (const auto & f : plan.doomed) {
            doomed.erase(f); // the write failed: its victims were never needed
        }
        return false;
    }

    // the victims chosen when this write was queued go now that its file exists, unless a restore used one meanwhile
    // (touch() took its mark off: it is the most recently used entry now, the trim below picks by the order as it is)
    for (const auto & f : plan.doomed) {
        if (doomed.erase(f) == 0) {
            continue;
        }
        auto v = std::find_if(entries.begin(), entries.end(), [&](const server_prompt_disk_entry & e) { return e.file == f; });
        if (v != entries.end()) {
            remove(v);
        }
    }

    const std::string & file = plan.file;

    // scan() may have indexed the finished file already (it was renamed in before this commit): never supersede itself
    auto self = std::find_if(entries.begin(), entries.end(), [&](const server_prompt_disk_entry & e) { return e.file == file; });

    // a matching entry written meanwhile already holds this prompt (a longer write finished first): this file is redundant
    bool redundant = false;
    for (auto it = entries.begin(); it != entries.end() && !redundant; ++it) {
        redundant = it != self && it->match && it->loop_passes == plan.loop_passes && pc_entry_lcp(*it, plan.idx, plan.media.get()) == plan.idx.size();
    }
    if (redundant) {
        dispose(file);
        if (self != entries.end()) {
            entries.erase(self);
        }
        SRV_INF("prompt cache disk tier: dropped %s, a stored entry already holds this prompt\n", file.c_str());
        return true;
    }

    // superseded: stored prompts that are a prefix of this one with matching loop_passes
    for (auto it = entries.begin(); it != entries.end();) {
        if (it != self && it->match && it->loop_passes == plan.loop_passes && pc_entry_lcp(*it, plan.idx, plan.media.get()) == it->tokens.size()) {
            SRV_TRC("prompt cache disk tier: removing superseded entry with %zu tokens\n", it->tokens.size());
            auto cur = it++;
            remove(cur);
        } else {
            ++it;
        }
    }

    if (self == entries.end()) {
        server_prompt_disk_entry e;
        e.file   = file;
        e.tokens = plan.idx;
        e.media  = plan.media;
        e.checkpoint_n_tokens = plan.ckpt_n_tokens;
        e.size        = plan.total;
        e.mtime       = pc_mtime_ns(file);
        e.loop_passes = plan.loop_passes;
        e.match       = true;
        entries.push_back(std::move(e));
    } else {
        self->tokens = plan.idx;
        self->media  = plan.media;
        self->checkpoint_n_tokens = plan.ckpt_n_tokens;
        self->size   = plan.total;
        self->mtime  = pc_mtime_ns(file);
        self->loop_passes = plan.loop_passes;
        self->match  = true;
        entries.splice(entries.end(), entries, self); // a finished write is the most recently used
    }

    // async writes made no room at prepare time for entries touched since: trim to the limit now, least recently used
    // first, after the superseded prefixes above are gone. A no-op for a synchronous write, which made room.
    if (limit > 0) {
        for (auto it = entries.begin(); it != entries.end() && size() > limit;) {
            if (it->file == file || doomed.count(it->file)) {
                ++it;
                continue;
            }
            SRV_INF("prompt cache disk tier: limit %.1f MiB reached after a write, removing least recently used entry (%.1f MiB)\n",
                    limit / (1024.0 * 1024.0), it->size / (1024.0 * 1024.0));
            auto cur = it++;
            remove(cur);
        }
    }

    SRV_INF("prompt cache disk tier: wrote %zu tokens%s, %zu checkpoints, %.1f MiB in %.1f ms (%zu entries, %.1f MiB on disk)\n",
            plan.idx.size(), plan.media ? " with media" : "", plan.n_checkpoints, plan.total / (1024.0 * 1024.0), elapsed_us / 1000.0,
            entries.size(), size() / (1024.0 * 1024.0));

    return true;
}

bool server_prompt_disk_tier::read(std::list<server_prompt_disk_entry>::iterator it, server_prompt_disk_record & out, size_t ram_budget) {
    const std::string file = it->file;

    std::error_code ec;
    const uint64_t fsize = fs::file_size(pc_path(file), ec);

    FILE * f = ec ? nullptr : ggml_fopen(file.c_str(), "rb");
    if (!f) {
        SRV_WRN("prompt cache disk tier: cannot open %s\n", file.c_str());
        entries.erase(it); // gone (another server evicted it)
        return false;
    }
    out = server_prompt_disk_record();
    pc_reader r;
    r.ram_remaining = ram_budget;
    if (!r.claim(4u << 20)) {
        fclose(f);
        return false;
    }
    std::vector<char> iobuf(4u << 20);
    setvbuf(f, iobuf.data(), _IOFBF, iobuf.size());

    r.f = f;
    r.remaining = fsize;

    const char * why     = nullptr;
    bool         foreign = false;

    char        magic[4];
    uint32_t    version  = 0;
    uint64_t    khash    = 0;
    uint32_t    key_len  = 0;
    int32_t     lp       = 0;
    uint64_t    n_tokens = 0;
    uint64_t    payload  = 0;
    std::string fkey;

    if (!r.bytes(magic, 4) || memcmp(magic, PC_MAGIC, 4) != 0 || !r.val(version) || version != PC_VERSION) {
        why = "bad magic or version";
    } else if (!r.val(khash) || !r.val(key_len) || key_len > PC_MAX_KEY_LEN) {
        why = "bad key";
    } else {
        if (!r.claim(key_len + 1)) {
            why = "RAM budget";
        } else {
            fkey.resize(key_len);
        }
        if (why || !r.bytes(fkey.data(), key_len)) {
            why = "bad key";
        } else if (khash != key_hash || fkey != key) {
            why     = "key mismatch";
            foreign = true;
        } else if (!r.val(lp)) {
            why = "truncated";
        } else if (!r.val(n_tokens) || n_tokens > PC_MAX_N_TOKENS ||
                !r.claim(2 * n_tokens * sizeof(llama_token))) {
            why = "bad token count";
        } else {
            out.loop_passes = lp;
            out.tokens.resize(n_tokens);
            if (!r.bytes(out.tokens.data(), n_tokens * sizeof(llama_token)) || !r.val(payload) || payload + 8 != r.remaining) {
                why = "truncated";
            }
        }
    }

    uint32_t n_ckpt = 0;
    if (!why && (!r.blob(out.main) || !r.blob(out.drft) || !r.blob(out.spec) || !r.val(n_ckpt) || n_ckpt > PC_MAX_N_CKPT)) {
        why = "truncated state";
    }

    out.checkpoints.clear();
    for (uint32_t i = 0; !why && i < n_ckpt; ++i) {
        common_prompt_checkpoint c;
        if (!r.claim(sizeof(c) + 2 * sizeof(void *)) || !r.val(c.n_tokens) || !r.val(c.id_task) || !r.val(c.pos_min) || !r.val(c.pos_max) ||
            !r.blob(c.data_tgt.overwrite()) || !r.blob(c.data_dft.overwrite()) || !r.blob(c.data_spec)) {
            why = "truncated checkpoint";
            break;
        }
        out.checkpoints.push_back(std::move(c));
    }

    uint32_t n_lora = 0;
    if (!why && (!r.val(n_lora) || n_lora > PC_MAX_N_LORA || !r.claim(n_lora * sizeof(float)))) {
        why = "truncated lora scales";
    }
    if (!why) {
        out.lora_scales.resize(n_lora);
        if (!r.bytes(out.lora_scales.data(), n_lora * sizeof(float))) {
            why = "truncated lora scales";
        }
    }

    if (!why) {
        const uint64_t expected = r.hs.final();
        uint64_t stored = 0;
        if (r.remaining != 8 || fread(&stored, 1, 8, f) != 8) {
            why = "truncated checksum";
        } else if (stored != expected) {
            why = "checksum mismatch";
        }
    }

    fclose(f);

    if (foreign) {
        // replaced by another server's entry with the same name; never ours to restore or delete
        SRV_WRN("prompt cache disk tier: %s belongs to another model or KV configuration, not restoring\n", file.c_str());
        out = server_prompt_disk_record();
        it->match = false;
        it->tokens.clear();
        return false;
    }

    if (r.ram_exceeded) {
        SRV_WRN("%s", "prompt cache disk restore skipped to keep its RAM budget\n");
        out = server_prompt_disk_record();
        return false;
    }

    if (why) {
        SRV_WRN("prompt cache disk tier: removing unreadable entry %s (%s)\n", file.c_str(), why);
        out = server_prompt_disk_record();
        n_removed_bad++;
        remove(it);
        return false;
    }

    return true;
}

//
// async layer (LLAMA_CACHE_DISK_ASYNC)
//

server_prompt_disk_async::server_prompt_disk_async(server_prompt_disk_tier & t, const config & c) : cfg(c), tier(t) {
    writer = std::make_unique<writer_t>([this](spill_payload & p, const server_prompt_disk_tier::write_plan & plan, writer_t & w) {
        if (before_write) {
            before_write(plan);
        }
        const std::function<void(size_t)> pace = [&w](size_t n) { w.pace(n); };
        const std::function<bool()>       stop = [&w]() { return w.aborting(); };
        return server_prompt_disk_tier::write_file(plan, p.main, p.drft, p.checkpoints, p.spec, p.lora_scales, pace, stop);
    }, cfg.queue_bytes, cfg.bytes_per_s, cfg.single_max);
    // reads win the disk: the writer pauses between chunks while a synchronous restore runs
    writer->set_read_busy([this]() { return sync_reads.load() > 0; });
    writer->set_soft_overshoot(cfg.noblock);

    unlinker = std::make_unique<pc_async::background_unlinker>([this](const std::string & f) {
        if (before_unlink) {
            before_unlink(f);
        }
        std::error_code ec;
        fs::remove(pc_path(f), ec);
    });
    tier.unlink_later = [this](const std::string & f) { unlinker->push(f); };
    tier.unlink_wait  = [this]() { unlinker->wait(); };
}

bool server_prompt_disk_async::config_from_env(config & c, bool default_enabled) {
    const char * e = getenv("LLAMA_CACHE_DISK_ASYNC");
    c.timing = server_prompt_disk_timing();
    if (e && *e) {
        if (strcmp(e, "0") == 0 || strcmp(e, "off") == 0) {
            return false;
        }
        if (strcmp(e, "1") != 0 && strcmp(e, "on") != 0 && strcmp(e, "spill") != 0) {
            SRV_WRN("LLAMA_CACHE_DISK_ASYNC=%s is not off | 1 | spill, async disk tier stays off\n", e);
            return false;
        }
    } else if (!default_enabled) {
        return false;
    }
    if ((e = getenv("LLAMA_CACHE_DISK_ASYNC_MBPS")) && *e) {
        c.bytes_per_s = std::max(0.0, atof(e)) * 1024.0 * 1024.0;
    }
    if ((e = getenv("LLAMA_CACHE_DISK_ASYNC_QUEUE_MIB")) && *e) {
        c.queue_bytes = (uint64_t) std::max(0LL, atoll(e)) << 20;
        c.queue_explicit = true;
    }
    c.noblock = true;
    if ((e = getenv("LLAMA_CACHE_DISK_ASYNC_FULL")) && *e) {
        if (strcmp(e, "0") == 0 || strcmp(e, "off") == 0) {
            c.noblock = false;
        } else if (strcmp(e, "1") != 0 && strcmp(e, "on") != 0 && strcmp(e, "soft") != 0) {
            SRV_WRN("LLAMA_CACHE_DISK_ASYNC_FULL=%s is not off | soft, using soft\n", e);
        }
    }
    return true;
}

server_prompt_disk_async::~server_prompt_disk_async() {
    shutdown();
}

void server_prompt_disk_async::commit(writer_t::result & r) {
    const bool ok = r.ok && !r.abandoned;
    tier.commit_write(r.meta, ok, r.t_write_us);
    us_spill_write += r.t_write_us;
    if (ok) {
        n_spill_async++;
        bytes_spill_async += r.meta.total;
        if (cfg.timing) {
            SRV_INF("prompt cache disk tier TIMING: background write done, %.1f MiB in %.1f ms (%.0f MiB/s), off the main loop\n",
                    r.meta.total / (1024.0 * 1024.0), r.t_write_us / 1000.0,
                    r.t_write_us > 0 ? (r.meta.total / (1024.0 * 1024.0)) / (r.t_write_us / 1e6) : 0.0);
        }
    } else {
        n_spill_failed++;
    }
}

void server_prompt_disk_async::poll() {
    if (!writer) {
        return;
    }
    std::vector<writer_t::result> done;
    writer->poll(done);
    for (auto & r : done) {
        commit(r);
    }
}

bool server_prompt_disk_async::spill(llama_tokens && tokens, int32_t loop_passes, spill_payload && p, size_t ram_budget,
                                     const server_tokens * prompt) {
    const int64_t t0 = ggml_time_us();
    const auto log_blocked = [&](const char * how, uint64_t bytes) {
        const int64_t dt = ggml_time_us() - t0;
        us_spill_main += dt;
        if (cfg.timing) {
            SRV_INF("prompt cache disk tier TIMING: spill %s blocked the main loop %.1f ms (%.1f MiB)\n",
                    how, dt / 1000.0, bytes / (1024.0 * 1024.0));
        }
    };

    poll();

    const bool with_media = prompt != nullptr && prompt->has_media();
    const size_t n_cells  = with_media ? prompt->size() : tokens.size();

    // a queued write already holds this prompt (as a prefix of a longer one, or equal)
    bool dup = false;
    if (writer && n_cells > 0) {
        writer->for_each_pending([&](uint64_t, const server_prompt_disk_tier::write_plan & q, uint64_t) {
            if (dup || q.loop_passes != loop_passes || q.idx.size() < n_cells) {
                return;
            }
            const size_t lcp = with_media
                ? server_prompt_disk_plan_lcp(q.idx, q.media.get(), *prompt)
                : server_prompt_disk_plan_lcp(q.idx, q.media.get(), tokens);
            dup = (lcp == n_cells);
        });
    }
    if (dup) {
        SRV_TRC("prompt cache disk tier: prompt with %zu tokens is already queued for writing\n", n_cells);
        n_spill_dup++;
        return true;
    }

    server_prompt_disk_tier::write_plan plan;
    switch (tier.prepare_write(tokens, p.main, p.drft, p.checkpoints, p.spec, p.lora_scales, ram_budget, prompt, loop_passes,
                               writer != nullptr, plan)) {
        case server_prompt_disk_tier::write_prep::DONE:
            log_blocked("(already on disk)", 0);
            return true;
        case server_prompt_disk_tier::write_prep::FAILED:
            log_blocked("(skipped)", 0);
            return false;
        case server_prompt_disk_tier::write_prep::READY:
            break;
    }

    if (writer) {
        const uint64_t total = plan.total;
        // In fit-ram mode (ram_budget != SIZE_MAX), only queue when live_ram_budget() safely covers
        // already-queued bytes plus this entry's file/held bytes and writer I/O overhead; otherwise
        // fall back cleanly to synchronous write so the 5 GiB host-RAM floor stays protected.
        bool ram_ok = true;
        uint64_t pend_now = 0;
        uint64_t held     = total;
        if (ram_budget != SIZE_MAX) {
            auto add_sat = [](uint64_t a, uint64_t b) { return b > UINT64_MAX - a ? UINT64_MAX : a + b; };
            uint64_t cap_sum = 0;
            cap_sum = add_sat(cap_sum, p.main.capacity());
            cap_sum = add_sat(cap_sum, p.drft.capacity());
            cap_sum = add_sat(cap_sum, p.spec.capacity());
            for (const auto & cp : p.checkpoints) {
                cap_sum = add_sat(cap_sum, cp.data_tgt.capacity());
                cap_sum = add_sat(cap_sum, cp.data_dft.capacity());
                cap_sum = add_sat(cap_sum, cp.data_spec.capacity());
            }
            cap_sum = add_sat(cap_sum, p.lora_scales.capacity() * sizeof(float));
            cap_sum = add_sat(cap_sum, plan.stored.capacity() * sizeof(llama_token));
            cap_sum = add_sat(cap_sum, plan.idx.capacity() * sizeof(llama_token));
            if (plan.media) {
                cap_sum = add_sat(cap_sum, plan.media->media_placeholder_ram_bytes());
            }
            held = std::max(held, cap_sum);
            const uint64_t io_overhead = (4u << 20) + 8192;
            pend_now = writer->pending_bytes();
            ram_ok = ram_budget >= io_overhead &&
                     pend_now <= ram_budget - io_overhead &&
                     held <= (ram_budget - io_overhead) - pend_now;
        }
        uint64_t pending_after = 0;
        bool     overshoot = false;
        if (ram_ok && writer->submit(std::move(p), plan, total, nullptr, &pending_after, &overshoot)) {
            if (overshoot) {
                n_spill_overshoot++;
                if ((n_spill_overshoot & (n_spill_overshoot - 1)) == 0) { // 1st, 2nd, 4th ...
                    SRV_INF("prompt cache disk tier: async spill NOBLOCK ENGAGED: the queue was below its cap and took this %.1f MiB entry over it "
                            "(%.1f MiB pending after admission) instead of a synchronous write (%" PRIu64 " so far)\n",
                            total / (1024.0 * 1024.0), pending_after / (1024.0 * 1024.0), n_spill_overshoot);
                }
            }
            log_blocked("queued", total);
            return true;
        }
        // queue full or fit-ram budget too tight: write here, as without the layer; the 5 GiB floor and RAM cap stay bounded
        if (((n_spill_sync_fallback + 1) & n_spill_sync_fallback) == 0) { // 1st, 2nd, 4th, 8th ... fallback
            if (!ram_ok) {
                SRV_WRN("prompt cache disk tier: fit-ram live budget %.1f MiB cannot cover %.1f MiB pending + %.1f MiB entry + writer overhead, "
                        "writing %.1f MiB synchronously (fallback #%" PRIu64 ")\n",
                        ram_budget / (1024.0 * 1024.0), pend_now / (1024.0 * 1024.0), held / (1024.0 * 1024.0),
                        total / (1024.0 * 1024.0), n_spill_sync_fallback + 1);
            } else {
                SRV_WRN("prompt cache disk tier: async write queue full or entry above its cap (%.1f MiB pending), writing %.1f MiB synchronously "
                        "(fallback #%" PRIu64 "; each one stalls the main loop like the synchronous tier)\n",
                        writer->pending_bytes() / (1024.0 * 1024.0), total / (1024.0 * 1024.0), n_spill_sync_fallback + 1);
            }
        }
        tier.inflight_bytes = tier.inflight_bytes > total ? tier.inflight_bytes - total : 0;
        plan.async = false;
        // the victims were only marked: the synchronous commit removes them
    }

    n_spill_sync_fallback++;
    if (before_sync_write) {
        before_sync_write();
    }
    const int64_t t1 = ggml_time_us();
    const bool ok = server_prompt_disk_tier::write_file(plan, p.main, p.drft, p.checkpoints, p.spec, p.lora_scales);
    const bool res = tier.commit_write(plan, ok, ggml_time_us() - t1);
    log_blocked("synchronous", plan.total);
    return res;
}

void server_prompt_disk_async::drain() {
    if (!writer) {
        return;
    }
    writer->drain();
    poll();
}

void server_prompt_disk_async::shutdown() {
    if (stopped) {
        return;
    }
    stopped = true;
    if (writer) {
        writer->stop(false); // finish what is queued: those entries left RAM already
        poll();
    }
    tier.unlink_later = nullptr; // the tier outlives this layer and deletes by itself again
    tier.unlink_wait  = nullptr;
    unlinker.reset(); // deletes what is left, then joins
}

std::string server_prompt_disk_async::summary() const {
    return string_format("spill: %" PRIu64 " async (%.1f MiB, writer %.1f s), %" PRIu64 " sync fallback, %" PRIu64 " dup, %" PRIu64 " failed, main loop %.1f ms in spill(), "
                         "%" PRIu64 " waited for a pending write (%.1f ms)",
                         n_spill_async, bytes_spill_async / (1024.0 * 1024.0), us_spill_write / 1e6, n_spill_sync_fallback, n_spill_dup, n_spill_failed,
                         us_spill_main / 1000.0, n_spill_waited, us_wait_pending / 1000.0) +
           (cfg.noblock ? string_format(", %" PRIu64 " queued over the cap", n_spill_overshoot) : std::string());
}
