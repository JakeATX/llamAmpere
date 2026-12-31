// Layer-by-layer streaming GPU calibration engine (--stream-layers).
// Included inside namespace amp in amp_cal_engine.cpp so it reuses CalCallbackContext,
// cal_eval_callback, AmpCalCudaCtx, and all CPU/CUDA Hessian accumulation math verbatim
// with zero duplicated numerics.

namespace {

static constexpr char     AMPSTRM_MANIFEST_MAGIC[8] = { 'A', 'M', 'P', 'S', 'T', 'R', 'M', '1' };
static constexpr char     AMPSTRM_LAYER_MAGIC[8]    = { 'A', 'M', 'P', 'S', 'L', 'Y', 'R', '1' };
static constexpr uint32_t AMPSTRM_VERSION           = 2u; // 2: h_in_layer is -1 when the hidden states were in RAM

enum StreamDtype : uint32_t {
    STREAM_DTYPE_F32  = 0,
    STREAM_DTYPE_FP16 = 1,
    STREAM_DTYPE_BF16 = 2,
};

static StreamDtype parse_stream_dtype(const std::string & s, bool & ok) {
    ok = true;
    if (s.empty() || s == "f32") return STREAM_DTYPE_F32;
    if (s == "fp16") return STREAM_DTYPE_FP16;
    if (s == "bf16") return STREAM_DTYPE_BF16;
    ok = false;
    return STREAM_DTYPE_F32;
}

static size_t stream_dtype_bytes(StreamDtype dt) {
    return (dt == STREAM_DTYPE_F32) ? 4u : 2u;
}

static const char * stream_dtype_name(StreamDtype dt) {
    switch (dt) {
        case STREAM_DTYPE_F32:  return "f32";
        case STREAM_DTYPE_FP16: return "fp16";
        case STREAM_DTYPE_BF16: return "bf16";
        default:                return "f32";
    }
}

static bool stream_fsync_file(FILE * fp) {
    if (!fp) return false;
    if (std::fflush(fp) != 0) return false;
#if !defined(_WIN32)
    return ::fsync(fileno(fp)) == 0;
#else
    return true;
#endif
}

static void stream_fsync_dir(const std::filesystem::path & dir) {
#if !defined(_WIN32)
    const int fd = ::open(dir.c_str(), O_RDONLY);
    if (fd >= 0) {
        (void) ::fsync(fd);
        ::close(fd);
    }
#else
    (void) dir;
#endif
}

static FILE * stream_fopen(const std::filesystem::path & path, const char * mode) {
#if defined(_WIN32)
    return _wfopen(path.c_str(), (mode && mode[0] == 'r') ? L"rb" : L"wb");
#else
    return std::fopen(path.c_str(), mode);
#endif
}

static bool stream_write_raw_atomic(
        const std::filesystem::path & path,
        const void * data,
        size_t nbytes,
        std::string * err) {
    namespace fsx = std::filesystem;
    fsx::path tmp = path;
    tmp += ".tmp";
    std::error_code ec;
    fsx::create_directories(path.parent_path(), ec);
    if (ec) {
        if (err) *err = "cannot create directory '" + path.parent_path().string() + "': " + ec.message();
        return false;
    }
    FILE * fp = stream_fopen(tmp, "wb");
    if (!fp) {
        if (err) *err = "cannot open temp file '" + tmp.string() + "' for writing";
        return false;
    }
    const bool wok = (nbytes == 0) || (std::fwrite(data, 1, nbytes, fp) == nbytes);
    const bool fok = wok && stream_fsync_file(fp);
    const bool cok = (std::fclose(fp) == 0);
    if (!wok || !fok || !cok) {
        std::error_code ec2;
        fsx::remove(tmp, ec2);
        if (err) *err = "failed writing temp file '" + tmp.string() + "'";
        return false;
    }
    ec.clear();
    fsx::rename(tmp, path, ec);
    if (ec) {
        std::error_code ec2;
        fsx::remove(tmp, ec2);
        if (err) *err = "atomic rename failed for '" + path.string() + "': " + ec.message();
        return false;
    }
    stream_fsync_dir(path.parent_path());
    return true;
}

static bool stream_read_raw_all(const std::filesystem::path & path, std::vector<uint8_t> & out, std::string * err) {
    out.clear();
    std::error_code ec;
    const uintmax_t fsz = std::filesystem::file_size(path, ec);
    if (ec || fsz > (uintmax_t) std::numeric_limits<size_t>::max()) {
        if (err) *err = "cannot stat '" + path.string() + "'";
        return false;
    }
    FILE * fp = stream_fopen(path, "rb");
    if (!fp) {
        if (err) *err = "cannot open '" + path.string() + "'";
        return false;
    }
    const size_t sz = (size_t) fsz;
    out.resize(sz);
    const bool rok = (sz == 0) || (std::fread(out.data(), 1, sz, fp) == sz);
    std::fclose(fp);
    if (!rok) {
        out.clear();
        if (err) *err = "short read on '" + path.string() + "'";
        return false;
    }
    return true;
}

struct StreamBufWriter {
    std::vector<uint8_t> buf;
    void u8(uint8_t v)   { buf.push_back(v); }
    void u32(uint32_t v) { const size_t o = buf.size(); buf.resize(o + 4); std::memcpy(buf.data() + o, &v, 4); }
    void i32(int32_t v)  { const size_t o = buf.size(); buf.resize(o + 4); std::memcpy(buf.data() + o, &v, 4); }
    void u64(uint64_t v) { const size_t o = buf.size(); buf.resize(o + 8); std::memcpy(buf.data() + o, &v, 8); }
    void i64(int64_t v)  { const size_t o = buf.size(); buf.resize(o + 8); std::memcpy(buf.data() + o, &v, 8); }
    void f64(double v)   { const size_t o = buf.size(); buf.resize(o + 8); std::memcpy(buf.data() + o, &v, 8); }
    void raw(const void * p, size_t n) {
        if (n == 0) return;
        const size_t o = buf.size();
        buf.resize(o + n);
        std::memcpy(buf.data() + o, p, n);
    }
    void str(const std::string & s) {
        u32((uint32_t) s.size());
        raw(s.data(), s.size());
    }
    void finish_sha256() {
        Sha256 h;
        h.update(buf.data(), buf.size());
        const auto dig = h.finish();
        raw(dig.data(), dig.size());
    }
};

struct StreamBufReader {
    const uint8_t * p = nullptr;
    size_t n = 0;
    size_t o = 0;
    bool ok = true;
    StreamBufReader(const uint8_t * data, size_t sz) : p(data), n(sz) {}
    bool verify_and_strip_sha256() {
        if (n < 32) { ok = false; return false; }
        Sha256 h;
        h.update(p, n - 32);
        const auto dig = h.finish();
        if (std::memcmp(dig.data(), p + n - 32, 32) != 0) { ok = false; return false; }
        n -= 32;
        return true;
    }
    bool need(size_t k) { if (o + k > n) { ok = false; return false; } return true; }
    uint8_t  u8()  { uint8_t v = 0;  if (need(1)) { v = p[o]; o += 1; } return v; }
    uint32_t u32() { uint32_t v = 0; if (need(4)) { std::memcpy(&v, p + o, 4); o += 4; } return v; }
    int32_t  i32() { int32_t v = 0;  if (need(4)) { std::memcpy(&v, p + o, 4); o += 4; } return v; }
    uint64_t u64() { uint64_t v = 0; if (need(8)) { std::memcpy(&v, p + o, 8); o += 8; } return v; }
    int64_t  i64() { int64_t v = 0;  if (need(8)) { std::memcpy(&v, p + o, 8); o += 8; } return v; }
    double   f64() { double v = 0;   if (need(8)) { std::memcpy(&v, p + o, 8); o += 8; } return v; }
    void raw(void * dst, size_t k) { if (need(k) && k > 0) { std::memcpy(dst, p + o, k); o += k; } }
    std::string str() {
        const uint32_t len = u32();
        if (!ok || !need(len)) return {};
        std::string s((const char *) (p + o), len);
        o += len;
        return s;
    }
};

struct StreamChunkPlan {
    uint32_t                 seq_idx   = 0;
    int32_t                  pos0      = 0;
    int32_t                  n_tokens  = 0;
    int32_t                  n_outputs = 0;
    uint8_t                  doc_start = 0;
    uint8_t                  is_deep   = 0;
    std::vector<llama_token> tokens;
    std::vector<uint8_t>     want_out;
};

struct StreamManifest {
    std::array<uint8_t, 32> model_sha{};
    uint64_t                model_size = 0;
    std::array<uint8_t, 32> ple_sha{};
    uint64_t                ple_size   = 0;
    std::array<uint8_t, 32> corpus_sha{};
    std::string             cfg;
    std::string             arch;
    uint32_t                n_layers    = 0;
    uint32_t                n_embd      = 0;
    uint64_t                n_tokens    = 0;
    uint32_t                n_chunks    = 0;
    uint32_t                dtype       = 0;
    int32_t                 h_in_layer  = -1; // layer whose input stream is intact on disk (-1 = none)
    int32_t                 h_in_slot   = 0;  // 0 or 1 (h_buf_0.bin / h_buf_1.bin)
    uint64_t                h_in_bytes  = 0;
    uint8_t                 head_done   = 0;
    std::vector<uint8_t>    layer_done;
};

static bool save_stream_manifest(const std::filesystem::path & path, const StreamManifest & m, std::string * err) {
    StreamBufWriter w;
    w.raw(AMPSTRM_MANIFEST_MAGIC, 8);
    w.u32(AMPSTRM_VERSION);
    w.raw(m.model_sha.data(), 32);
    w.u64(m.model_size);
    w.raw(m.ple_sha.data(), 32);
    w.u64(m.ple_size);
    w.raw(m.corpus_sha.data(), 32);
    w.str(m.cfg);
    w.str(m.arch);
    w.u32(m.n_layers);
    w.u32(m.n_embd);
    w.u64(m.n_tokens);
    w.u32(m.n_chunks);
    w.u32(m.dtype);
    w.i32(m.h_in_layer);
    w.i32(m.h_in_slot);
    w.u64(m.h_in_bytes);
    w.u8(m.head_done);
    w.u32((uint32_t) m.layer_done.size());
    w.raw(m.layer_done.data(), m.layer_done.size());
    w.finish_sha256();
    return stream_write_raw_atomic(path, w.buf.data(), w.buf.size(), err);
}

static bool load_stream_manifest(const std::filesystem::path & path, StreamManifest & m, std::string * err) {
    std::vector<uint8_t> raw;
    if (!stream_read_raw_all(path, raw, err)) return false;
    StreamBufReader r(raw.data(), raw.size());
    if (!r.verify_and_strip_sha256()) {
        if (err) *err = "manifest SHA-256 mismatch";
        return false;
    }
    char magic[8] = {};
    r.raw(magic, 8);
    if (!r.ok || std::memcmp(magic, AMPSTRM_MANIFEST_MAGIC, 8) != 0) {
        if (err) *err = "invalid manifest magic";
        return false;
    }
    const uint32_t ver = r.u32();
    if (!r.ok || ver != AMPSTRM_VERSION) {
        if (err) *err = "unsupported manifest version";
        return false;
    }
    r.raw(m.model_sha.data(), 32);
    m.model_size = r.u64();
    r.raw(m.ple_sha.data(), 32);
    m.ple_size = r.u64();
    r.raw(m.corpus_sha.data(), 32);
    m.cfg        = r.str();
    m.arch       = r.str();
    m.n_layers   = r.u32();
    m.n_embd     = r.u32();
    m.n_tokens   = r.u64();
    m.n_chunks   = r.u32();
    m.dtype      = r.u32();
    m.h_in_layer = r.i32();
    m.h_in_slot  = r.i32();
    m.h_in_bytes = r.u64();
    m.head_done  = r.u8();
    const uint32_t n_ld = r.u32();
    if (!r.ok || n_ld > 4096u) {
        if (err) *err = "corrupt manifest layer_done size";
        return false;
    }
    m.layer_done.resize(n_ld);
    r.raw(m.layer_done.data(), n_ld);
    if (!r.ok || r.o != r.n) {
        if (err) *err = "corrupt manifest payload";
        return false;
    }
    return true;
}

static std::filesystem::path stream_layer_ckpt_path(const std::filesystem::path & dir, int32_t layer_idx, int32_t n_layers) {
    if (layer_idx == n_layers) return dir / "head.bin";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "layer_%04d.bin", (int) layer_idx);
    return dir / buf;
}

static bool save_stream_layer_ckpt(
        const std::filesystem::path & path,
        int32_t layer_idx,
        const std::vector<uint32_t> & gids,
        const CalCallbackContext & cb_ctx,
        const GateLayerAcc * gate_opt,
        std::string * err) {
    StreamBufWriter w;
    w.raw(AMPSTRM_LAYER_MAGIC, 8);
    w.u32(AMPSTRM_VERSION);
    w.i32(layer_idx);
    w.u32((uint32_t) gids.size());
    for (uint32_t gid : gids) {
        const auto & g = cb_ctx.groups[gid];
        w.u32(gid);
        w.u32((uint32_t) g.kind);
        w.i64(g.K);
        w.i64(g.n_experts);
        w.str(g.rep_name);
        w.f64(g.shared_ntok);
        w.u64((uint64_t) g.shared_triu_f64.size());
        w.raw(g.shared_triu_f64.data(), g.shared_triu_f64.size() * 8u);
        w.u64((uint64_t) g.diag_f64.size());
        w.raw(g.diag_f64.data(), g.diag_f64.size() * 8u);
        w.u64((uint64_t) g.expert_counts.size());
        w.raw(g.expert_counts.data(), g.expert_counts.size() * 8u);
        w.u64((uint64_t) g.expert_triu_f64.size());
        w.raw(g.expert_triu_f64.data(), g.expert_triu_f64.size() * 8u);
        const bool have_w = (cb_ctx.weighting_active && gid < cb_ctx.group_expert_w_sums.size() &&
                             gid < cb_ctx.group_expert_w2_sums.size());
        const uint64_t nw  = have_w ? (uint64_t) cb_ctx.group_expert_w_sums[gid].size() : 0u;
        const uint64_t nw2 = have_w ? (uint64_t) cb_ctx.group_expert_w2_sums[gid].size() : 0u;
        w.u64(nw);
        if (nw > 0) w.raw(cb_ctx.group_expert_w_sums[gid].data(), nw * 8u);
        w.u64(nw2);
        if (nw2 > 0) w.raw(cb_ctx.group_expert_w2_sums[gid].data(), nw2 * 8u);
    }
    if (gate_opt && gate_opt->n_expert > 0) {
        w.u8(1);
        w.i64(gate_opt->n_expert);
        w.u64(gate_opt->events);
        w.raw(gate_opt->hits.data(), gate_opt->hits.size() * 8u);
        w.raw(gate_opt->sum.data(),  gate_opt->sum.size()  * 8u);
        w.raw(gate_opt->sq.data(),   gate_opt->sq.size()   * 8u);
    } else {
        w.u8(0);
    }
    w.finish_sha256();
    return stream_write_raw_atomic(path, w.buf.data(), w.buf.size(), err);
}

struct LoadedStreamGroup {
    HessAccumState      state;
    std::vector<double> w_sum;
    std::vector<double> w2_sum;
};

static bool load_stream_layer_ckpt(
        const std::filesystem::path & path,
        int32_t expected_layer,
        std::vector<LoadedStreamGroup> & out_groups,
        GateLayerAcc & out_gate,
        bool & has_gate_out,
        std::string * err) {
    out_groups.clear();
    out_gate = {};
    has_gate_out = false;
    std::vector<uint8_t> raw;
    if (!stream_read_raw_all(path, raw, err)) return false;
    StreamBufReader r(raw.data(), raw.size());
    if (!r.verify_and_strip_sha256()) {
        if (err) *err = "layer checkpoint SHA-256 mismatch: " + path.string();
        return false;
    }
    char magic[8] = {};
    r.raw(magic, 8);
    if (!r.ok || std::memcmp(magic, AMPSTRM_LAYER_MAGIC, 8) != 0) {
        if (err) *err = "invalid layer checkpoint magic: " + path.string();
        return false;
    }
    const uint32_t ver = r.u32();
    const int32_t  il  = r.i32();
    if (!r.ok || ver != AMPSTRM_VERSION || il != expected_layer) {
        if (err) *err = "layer checkpoint header mismatch: " + path.string();
        return false;
    }
    const uint32_t ng = r.u32();
    if (!r.ok || ng > 4096u) {
        if (err) *err = "invalid group count in layer checkpoint: " + path.string();
        return false;
    }
    out_groups.resize(ng);
    for (uint32_t i = 0; i < ng; ++i) {
        auto & lg = out_groups[i];
        auto & g  = lg.state;
        g.group_id    = r.u32();
        g.kind        = (AmpHessKind) r.u32();
        g.K           = r.i64();
        g.n_experts   = r.i64();
        g.rep_name    = r.str();
        g.shared_ntok = r.f64();
        const uint64_t n_tri   = r.u64();
        g.shared_triu_f64.resize((size_t) n_tri);
        r.raw(g.shared_triu_f64.data(), (size_t) n_tri * 8u);
        const uint64_t n_diag  = r.u64();
        g.diag_f64.resize((size_t) n_diag);
        r.raw(g.diag_f64.data(), (size_t) n_diag * 8u);
        const uint64_t n_cnt   = r.u64();
        g.expert_counts.resize((size_t) n_cnt);
        r.raw(g.expert_counts.data(), (size_t) n_cnt * 8u);
        const uint64_t n_etri  = r.u64();
        g.expert_triu_f64.resize((size_t) n_etri);
        r.raw(g.expert_triu_f64.data(), (size_t) n_etri * 8u);
        const uint64_t n_w     = r.u64();
        lg.w_sum.resize((size_t) n_w);
        r.raw(lg.w_sum.data(), (size_t) n_w * 8u);
        const uint64_t n_w2    = r.u64();
        lg.w2_sum.resize((size_t) n_w2);
        r.raw(lg.w2_sum.data(), (size_t) n_w2 * 8u);
        if (!r.ok) {
            if (err) *err = "truncated group in layer checkpoint: " + path.string();
            return false;
        }
    }
    const uint8_t hg = r.u8();
    if (hg) {
        has_gate_out = true;
        out_gate.n_expert = r.i64();
        out_gate.events   = r.u64();
        if (!r.ok || out_gate.n_expert <= 0 || out_gate.n_expert > AMPCAL_MAX_EXPS) {
            if (err) *err = "invalid gate mass in layer checkpoint: " + path.string();
            return false;
        }
        out_gate.hits.resize((size_t) out_gate.n_expert);
        out_gate.sum.resize((size_t) out_gate.n_expert);
        out_gate.sq.resize((size_t) out_gate.n_expert);
        r.raw(out_gate.hits.data(), out_gate.hits.size() * 8u);
        r.raw(out_gate.sum.data(),  out_gate.sum.size()  * 8u);
        r.raw(out_gate.sq.data(),   out_gate.sq.size()   * 8u);
    }
    if (!r.ok || r.o != r.n) {
        if (err) *err = "corrupt trailing bytes in layer checkpoint: " + path.string();
        return false;
    }
    return true;
}

static bool verify_stream_layer_ckpt_sha(const std::filesystem::path & path) {
    std::vector<uint8_t> raw;
    if (!stream_read_raw_all(path, raw, nullptr)) return false;
    StreamBufReader r(raw.data(), raw.size());
    return r.verify_and_strip_sha256();
}

// Double-buffered hidden-state stream (auto RAM or NVMe ping-pong files).
struct StreamHiddenStore {
    bool                 use_ram = true;
    StreamDtype          dtype   = STREAM_DTYPE_F32;
    uint32_t             n_embd  = 0;
    int                  in_slot = 0;
    std::filesystem::path dir;
    std::vector<uint8_t> ram_buf[2];
    FILE *               fp_r    = nullptr;
    FILE *               fp_w    = nullptr;
    size_t               pos_r   = 0;
    uint64_t             bytes_written = 0;
    std::vector<uint8_t> tmp_conv;

    std::filesystem::path slot_path(int s) const {
        return dir / (s == 0 ? "h_buf_0.bin" : "h_buf_1.bin");
    }

    void close_files() {
        if (fp_r) { std::fclose(fp_r); fp_r = nullptr; }
        if (fp_w) { std::fclose(fp_w); fp_w = nullptr; }
    }

    ~StreamHiddenStore() { close_files(); }

    bool begin_write(bool to_in_slot, std::string * err) {
        close_files();
        const int ws = to_in_slot ? in_slot : (1 - in_slot);
        bytes_written = 0;
        if (use_ram) {
            ram_buf[ws].clear();
            return true;
        }
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        fp_w = stream_fopen(slot_path(ws), "wb");
        if (!fp_w) {
            if (err) *err = "cannot open stream cache file for write: " + slot_path(ws).string();
            return false;
        }
        return true;
    }

    bool begin_rw(std::string * err) {
        close_files();
        bytes_written = 0;
        pos_r = 0;
        if (use_ram) {
            ram_buf[1 - in_slot].clear();
            return true;
        }
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        fp_r = stream_fopen(slot_path(in_slot), "rb");
        if (!fp_r) {
            if (err) *err = "cannot open stream cache file for read: " + slot_path(in_slot).string();
            return false;
        }
        fp_w = stream_fopen(slot_path(1 - in_slot), "wb");
        if (!fp_w) {
            close_files();
            if (err) *err = "cannot open stream cache file for write: " + slot_path(1 - in_slot).string();
            return false;
        }
        return true;
    }

    bool begin_read(std::string * err) {
        close_files();
        pos_r = 0;
        if (use_ram) return true;
        fp_r = stream_fopen(slot_path(in_slot), "rb");
        if (!fp_r) {
            if (err) *err = "cannot open stream cache file for read: " + slot_path(in_slot).string();
            return false;
        }
        return true;
    }

    bool append_f32(bool to_in_slot, const float * src, size_t n_floats, std::string * err) {
        const size_t nb = n_floats * stream_dtype_bytes(dtype);
        const uint8_t * ptr = nullptr;
        if (dtype == STREAM_DTYPE_F32) {
            ptr = reinterpret_cast<const uint8_t *>(src);
        } else if (dtype == STREAM_DTYPE_FP16) {
            tmp_conv.resize(nb);
            auto * dst = reinterpret_cast<ggml_fp16_t *>(tmp_conv.data());
            for (size_t i = 0; i < n_floats; ++i) dst[i] = ggml_fp32_to_fp16(src[i]);
            ptr = tmp_conv.data();
        } else {
            tmp_conv.resize(nb);
            auto * dst = reinterpret_cast<ggml_bf16_t *>(tmp_conv.data());
            for (size_t i = 0; i < n_floats; ++i) dst[i] = ggml_fp32_to_bf16(src[i]);
            ptr = tmp_conv.data();
        }
        if (use_ram) {
            const int ws = to_in_slot ? in_slot : (1 - in_slot);
            const size_t o = ram_buf[ws].size();
            ram_buf[ws].resize(o + nb);
            std::memcpy(ram_buf[ws].data() + o, ptr, nb);
        } else {
            if (!fp_w || std::fwrite(ptr, 1, nb, fp_w) != nb) {
                if (err) *err = "stream cache write failed";
                return false;
            }
        }
        bytes_written += (uint64_t) nb;
        return true;
    }

    bool read_f32(float * dst, size_t n_floats, std::string * err) {
        const size_t nb = n_floats * stream_dtype_bytes(dtype);
        const uint8_t * ptr = nullptr;
        if (use_ram) {
            if (pos_r + nb > ram_buf[in_slot].size()) {
                if (err) *err = "stream RAM buffer underrun";
                return false;
            }
            ptr = ram_buf[in_slot].data() + pos_r;
            pos_r += nb;
        } else {
            tmp_conv.resize(nb);
            if (!fp_r || std::fread(tmp_conv.data(), 1, nb, fp_r) != nb) {
                if (err) *err = "stream cache read failed";
                return false;
            }
            ptr = tmp_conv.data();
        }
        if (dtype == STREAM_DTYPE_F32) {
            std::memcpy(dst, ptr, nb);
        } else if (dtype == STREAM_DTYPE_FP16) {
            const auto * s = reinterpret_cast<const ggml_fp16_t *>(ptr);
            for (size_t i = 0; i < n_floats; ++i) dst[i] = ggml_fp16_to_fp32(s[i]);
        } else {
            const auto * s = reinterpret_cast<const ggml_bf16_t *>(ptr);
            for (size_t i = 0; i < n_floats; ++i) dst[i] = ggml_bf16_to_fp32(s[i]);
        }
        return true;
    }

    bool flush_write(std::string * err) {
        if (!use_ram && fp_w) {
            if (std::fflush(fp_w) != 0) {
                if (err) *err = "stream cache fflush failed";
                return false;
            }
        }
        close_files();
        return true;
    }

    void swap() {
        close_files();
        in_slot = 1 - in_slot;
        pos_r = 0;
    }

    bool has_disk_slot(int slot, uint64_t expected_bytes) const {
        if (use_ram) return false;
        std::error_code ec;
        const auto p = slot_path(slot);
        return std::filesystem::exists(p, ec) && !ec && std::filesystem::file_size(p, ec) == expected_bytes && !ec;
    }

    void remove_disk_files() {
        close_files();
        if (use_ram) return;
        std::error_code ec;
        std::filesystem::remove(slot_path(0), ec);
        ec.clear();
        std::filesystem::remove(slot_path(1), ec);
        ec.clear();
        if (std::filesystem::exists(dir, ec) && std::filesystem::is_empty(dir, ec)) {
            std::filesystem::remove(dir, ec);
        }
    }
};

// Temporarily stages one layer's weight tensors onto GPU and restores host pointers in destructor.
struct StreamLayerGpuStager {
    struct SavedTensor {
        ggml_tensor *          t        = nullptr;
        ggml_backend_buffer_t  orig_buf = nullptr;
        void *                 orig_dat = nullptr;
    };
    ggml_backend_buffer_t    gpu_buf = nullptr;
    std::vector<SavedTensor> saved;
    uint64_t                 bytes_staged = 0;
    double                   h2d_sec      = 0.0;
    bool                     active       = false;

    ~StreamLayerGpuStager() { release(); }

    void release() {
        for (const auto & st : saved) {
            if (st.t) {
                st.t->buffer = st.orig_buf;
                st.t->data   = st.orig_dat;
            }
        }
        saved.clear();
        if (gpu_buf) {
            ggml_backend_buffer_free(gpu_buf);
            gpu_buf = nullptr;
        }
        active = false;
    }

    bool stage(llama_model * model, int32_t layer_idx, ggml_backend_dev_t gpu_dev, std::string * err) {
        release();
        if (!gpu_dev) return true; // CPU-only mode
        std::vector<ggml_tensor *> tensors;
        if (!llama_cal_get_layer_tensors(model, layer_idx, tensors)) {
            if (err) *err = "failed to enumerate tensors for layer " + std::to_string(layer_idx);
            return false;
        }
        ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(gpu_dev);
        if (!buft) return true;
        const size_t align = std::max<size_t>(64, ggml_backend_buft_get_alignment(buft));
        size_t total_sz = 0;
        std::vector<ggml_tensor *> host_tensors;
        std::vector<size_t> offs;
        for (ggml_tensor * t : tensors) {
            if (!t || !t->buffer || !t->data) continue;
            if (!ggml_backend_buffer_is_host(t->buffer)) continue;
            const size_t nb = ggml_nbytes(t);
            if (nb == 0) continue;
            const size_t pad = (nb + align - 1u) & ~(align - 1u);
            offs.push_back(total_sz);
            host_tensors.push_back(t);
            total_sz += pad;
        }
        if (host_tensors.empty() || total_sz == 0) return true;

        gpu_buf = ggml_backend_buft_alloc_buffer(buft, total_sz);
        if (!gpu_buf) {
            if (err) *err = "failed to allocate " + std::to_string(total_sz >> 20) + " MiB GPU buffer for layer " + std::to_string(layer_idx);
            return false;
        }
        const auto t_h2d0 = std::chrono::steady_clock::now();
        char * base = reinterpret_cast<char *>(ggml_backend_buffer_get_base(gpu_buf));
        saved.reserve(host_tensors.size());
        for (size_t i = 0; i < host_tensors.size(); ++i) {
            ggml_tensor * t = host_tensors[i];
            void * orig_data = t->data;
            ggml_backend_buffer_t orig_buf = t->buffer;
            const size_t nb = ggml_nbytes(t);
            saved.push_back({ t, orig_buf, orig_data });
            t->buffer = gpu_buf;
            t->data   = base + offs[i];
            ggml_backend_tensor_set(t, orig_data, 0, nb);
        }
        h2d_sec      = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_h2d0).count();
        bytes_staged = (uint64_t) total_sz;
        active       = true;
        return true;
    }
};

static bool stream_normalize_and_write_group(
        AmpCalWriter & writer,
        const LoadedStreamGroup & lg,
        bool weighting_active,
        const GateLayerAcc * gate_opt,
        std::string * err) {
    const auto & g = lg.state;
    AmpHessGroupData out_g;
    out_g.group_id  = g.group_id;
    out_g.rep_name  = g.rep_name;
    out_g.K         = g.K;
    out_g.n_experts = g.n_experts;
    out_g.kind      = g.kind;
    if (g.kind == AMP_HESS_NONE) {
        return writer.write_hess_group(out_g, err);
    }

    const bool have_w  = weighting_active && lg.w_sum.size() == (size_t) std::max<int64_t>(1, g.n_experts);
    const bool have_w2 = weighting_active && lg.w2_sum.size() == (size_t) std::max<int64_t>(1, g.n_experts);
    auto expert_denom = [&](int64_t e) -> double {
        if (have_w) return lg.w_sum[(size_t) e];
        return (double) g.expert_counts[(size_t) e];
    };

    const size_t n_tri = (size_t) g.K * (size_t) (g.K + 1) / 2u;
    if (g.kind == AMP_HESS_FULL_TRIU) {
        out_g.shared_ntok = g.shared_ntok;
        const double inv = (g.shared_ntok > 0.0) ? (1.0 / g.shared_ntok) : 0.0;
        out_g.shared_triu_f32.resize(g.shared_triu_f64.size());
        for (size_t i = 0; i < g.shared_triu_f64.size(); ++i) out_g.shared_triu_f32[i] = (float) (g.shared_triu_f64[i] * inv);
        out_g.diag_f64.resize(g.diag_f64.size());
        for (size_t i = 0; i < g.diag_f64.size(); ++i) out_g.diag_f64[i] = g.diag_f64[i] * inv;
    } else if (g.kind == AMP_HESS_MOE_SHARED_PLUS_DIAG) {
        out_g.shared_ntok = g.shared_ntok;
        const double inv_s = (g.shared_ntok > 0.0) ? (1.0 / g.shared_ntok) : 0.0;
        out_g.shared_triu_f32.resize(g.shared_triu_f64.size());
        for (size_t i = 0; i < g.shared_triu_f64.size(); ++i) out_g.shared_triu_f32[i] = (float) (g.shared_triu_f64[i] * inv_s);
        out_g.diag_f64 = g.diag_f64;
        for (int64_t e = 0; e < g.n_experts; ++e) {
            const double d = expert_denom(e);
            if (d <= 0.0) continue;
            const double inv = 1.0 / d;
            double * row = out_g.diag_f64.data() + (size_t) e * (size_t) g.K;
            for (int64_t c = 0; c < g.K; ++c) row[c] *= inv;
        }
        out_g.raw_expert_counts = g.expert_counts;
        out_g.expert_counts     = g.expert_counts;
    } else if (g.kind == AMP_HESS_MOE_PER_EXPERT_FULL) {
        out_g.shared_ntok = g.shared_ntok;
        const double inv_s = (g.shared_ntok > 0.0) ? (1.0 / g.shared_ntok) : 0.0;
        std::vector<double> pooled = g.shared_triu_f64;
        for (double & v : pooled) v *= inv_s;
        if (amp_is_unaligned_moe_name(g.rep_name) && pooled.size() == n_tri) {
            size_t pos = 0;
            for (int64_t r = 0; r < g.K; ++r) {
                for (int64_t d = 1; d < g.K - r; ++d) pooled[pos + (size_t) d] = 0.0;
                pos += (size_t) (g.K - r);
            }
        }
        out_g.shared_triu_f32.resize(pooled.size());
        for (size_t i = 0; i < pooled.size(); ++i) out_g.shared_triu_f32[i] = (float) pooled[i];
        out_g.expert_triu_f32.resize(g.expert_triu_f64.size(), 0.0f);
        for (int64_t e = 0; e < g.n_experts; ++e) {
            const double d = expert_denom(e);
            if (d <= 0.0) continue;
            const double inv = 1.0 / d;
            const double * sr = g.expert_triu_f64.data() + (size_t) e * n_tri;
            float * dr        = out_g.expert_triu_f32.data() + (size_t) e * n_tri;
            for (size_t i = 0; i < n_tri; ++i) dr[i] = (float) (sr[i] * inv);
        }
        out_g.raw_expert_counts = g.expert_counts;
        out_g.expert_counts     = g.expert_counts;
        out_g.diag_f64 = amp_expert_diag_from_packed_triu_f32(out_g.expert_triu_f32.data(), g.K, g.n_experts);
    } else if (g.kind == AMP_HESS_DIAG_ONLY) {
        out_g.diag_f64 = g.diag_f64;
        for (int64_t e = 0; e < g.n_experts; ++e) {
            const double d = expert_denom(e);
            if (d <= 0.0) continue;
            const double inv = 1.0 / d;
            double * row = out_g.diag_f64.data() + (size_t) e * (size_t) g.K;
            for (int64_t c = 0; c < g.K; ++c) row[c] *= inv;
        }
        out_g.raw_expert_counts = g.expert_counts;
        out_g.expert_counts     = g.expert_counts;
    }

    if (have_w && have_w2 && !out_g.expert_counts.empty()) {
        if (g.kind != AMP_HESS_FULL_TRIU) {
            out_g.has_weight_sums = 1;
            out_g.expert_w_sum    = lg.w_sum;
            out_g.expert_w2_sum   = lg.w2_sum;
        }
        for (size_t e = 0; e < out_g.expert_counts.size(); ++e) {
            if (out_g.expert_counts[e] == 0u) continue;
            const double w1 = lg.w_sum[e], w2 = lg.w2_sum[e];
            if (w1 > 0.0 && w2 > 0.0) {
                const double n_eff = (w1 * w1) / w2;
                if (std::isfinite(n_eff) && n_eff >= 1.0) out_g.expert_counts[e] = (uint64_t) std::llround(n_eff);
            }
        }
    }
    if (g.n_experts > 1 && gate_opt && gate_opt->n_expert == g.n_experts) {
        out_g.has_gate_mass = 1;
        out_g.gate_sum      = gate_opt->sum;
        out_g.gate_sq       = gate_opt->sq;
    }
    return writer.write_hess_group(out_g, err);
}

} // namespace

AmpCalSummary amp_run_streaming_calibration(const AmpCalOptions & opts) {
    AmpCalSummary sum;
    const auto t0 = std::chrono::steady_clock::now();

    if (opts.model_path.empty() || opts.out_path.empty()) {
        sum.error_msg = "model_path and out_path are required";
        return sum;
    }
    if (!opts.reuse_hess_path.empty()) {
        sum.error_msg = "--stream-layers cannot be combined with --reuse-hess";
        return sum;
    }
    if (opts.cal_layer_min >= 0 || opts.cal_layer_max >= 0) {
        sum.error_msg = "--stream-layers cannot be combined with --cal-layer-range (layer streaming already calibrates all layers in 1 pass)";
        return sum;
    }
    if (!opts.hessdown_select_path.empty()) {
        sum.error_msg = "--stream-layers cannot be combined with --hessdown-select";
        return sum;
    }
    if (opts.self_gen) {
        sum.error_msg = "--stream-layers cannot be combined with --self-gen (generate self-gen text first and pass via -f)";
        return sum;
    }
    if (opts.depth_sched.enabled) {
        sum.error_msg = "--stream-layers does not yet support --depth-sample";
        return sum;
    }
    if (!opts.ckpt_enable) {
        sum.error_msg = "--stream-layers requires atomic per-layer checkpointing (drop --no-ckpt)";
        return sum;
    }
    bool dt_ok = false;
    const StreamDtype sdtype = parse_stream_dtype(opts.stream_dtype, dt_ok);
    if (!dt_ok) {
        sum.error_msg = "invalid --stream-dtype '" + opts.stream_dtype + "' (expected f32|fp16|bf16)";
        return sum;
    }
    if (opts.run_probe) {
        printf("[llama-amp-cal] NOTE: --stream-layers skips full-model Pass-2 sensitivity probe (run separately with --reuse-hess %s if needed)\n",
               opts.out_path.c_str());
    }
    if (sdtype != STREAM_DTYPE_F32) {
        printf("[llama-amp-cal] NOTE: --stream-dtype %s trades inter-layer rounding precision for 2x smaller hidden-state cache (use f32 for exact parity)\n",
               stream_dtype_name(sdtype));
    }

    AmpCalMetadata meta;
    if (!compute_model_source_fingerprint(
            opts.model_path, opts.ple_path,
            meta.model_sha256, meta.model_file_size,
            meta.ple_sha256, meta.ple_file_size)) {
        sum.error_msg = "failed to fingerprint input GGUF/PLE '" + opts.model_path + "'";
        return sum;
    }

    FileLock out_lock;
    if (!out_lock.try_lock(std::filesystem::path(opts.out_path + ".lock"))) {
        sum.error_msg = "another process holds lock on '" + opts.out_path + ".lock'";
        return sum;
    }

    AmpModelSource model_src;
    {
        std::string serr;
        if (!amp_inspect_model_sources(opts.model_path, opts.ple_path, model_src, &serr)) {
            sum.error_msg = serr;
            return sum;
        }
    }
    std::vector<AmpRoutedExpected> routed_expected;
    int64_t routed_topk = 0;
    {
        std::string rerr;
        if (!amp_enumerate_routed_tensors(model_src.base_split_paths, routed_expected, &rerr, &routed_topk)) {
            sum.error_msg = rerr;
            return sum;
        }
    }

    AmpCalibMixRecipe recipe;
    recipe.legacy_uniform = opts.legacy_mix;
    recipe.frac_deep_100k = opts.legacy_mix ? 0.0 : std::clamp(opts.deep_frac, 0.0, 0.50);
    recipe.deep_ctx_len   = opts.deep_ctx_len;

    std::string calib_text;
    std::vector<AmpCalibSegment> calib_segments;
    if (!opts.calib_text_path.empty()) {
        std::string ferr;
        if (!read_text_file_bounded(opts.calib_text_path, 64ULL << 20, calib_text, &ferr)) {
            sum.error_msg = ferr;
            return sum;
        }
        if (calib_text.size() < 256) {
            sum.error_msg = "calibration text file is too small (< 256 bytes)";
            return sum;
        }
    } else {
        const size_t target_bytes = (size_t) std::max<int64_t>(512LL * 1024LL, (opts.n_tokens + opts.probe_tokens) * 6LL);
        calib_segments = build_calibration_segments(target_bytes, recipe);
    }

    llama_backend_init();

    // Load model with 0 GPU layers (mmap-backed, 0 GiB VRAM at rest).
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers    = 0;
    mparams.load_mode       = LLAMA_LOAD_MODE_MMAP;
    mparams.use_extra_bufts = false; // keep canonical readable bytes for single-layer GPU staging

    printf("[llama-amp-cal] STREAM-LAYERS: loading '%s' (%.2f GiB, mmap, 0 GiB initial VRAM, dtype=%s)...\n",
           opts.model_path.c_str(),
           (double) std::max<uint64_t>(meta.model_file_size, model_src.total_size_bytes) / 1073741824.0,
           stream_dtype_name(sdtype));
    fflush(stdout);

    llama_model * model = amp_load_model_with_sources(model_src, mparams);
    if (!model) {
        sum.error_msg = "llama_model_load failed for '" + opts.model_path + "'";
        return sum;
    }

    const llama_vocab * vocab   = llama_model_get_vocab(model);
    const int32_t       n_layer = llama_model_n_layer(model);
    const int32_t       n_embd  = llama_model_n_embd(model);
    {
        char abuf[128] = {0};
        if (llama_model_meta_val_str(model, "general.architecture", abuf, sizeof(abuf)) > 0) meta.arch = abuf;
        meta.n_layers = (uint32_t) n_layer;
        sum.arch = meta.arch;
    }
    const bool has_routed = amp_model_has_routed_experts(model);
    bool cal_all_out = opts.cal_all_outputs || has_routed;
    const std::filesystem::path ckpt_dir(opts.out_path + ".layerckpt");
    const std::filesystem::path manifest_path = ckpt_dir / "manifest.bin";
    bool prev_stream_all_out = false;
    bool has_prev_stream_manifest = false;
    if (opts.ckpt_enable && std::filesystem::exists(manifest_path)) {
        StreamManifest prev_peek;
        if (load_stream_manifest(manifest_path, prev_peek, nullptr)) {
            has_prev_stream_manifest = true;
            if (prev_peek.cfg.find(";all_outputs=1") != std::string::npos) prev_stream_all_out = true;
            else if (prev_peek.cfg.find(";all_outputs=0") != std::string::npos) prev_stream_all_out = false;
        }
    }

    // Find primary GPU device (if not --cpu-only).
    ggml_backend_dev_t gpu_dev = nullptr;
    if (!opts.cpu_only) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            const auto dt = ggml_backend_dev_type(d);
            if (dt == GGML_BACKEND_DEVICE_TYPE_GPU || dt == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                gpu_dev = d;
                break;
            }
        }
    }

    const int n_threads = (opts.n_threads > 0)
        ? opts.n_threads
        : std::max(1, (int) std::thread::hardware_concurrency() / 2);

    // Tokenize calibration corpus identically to amp_run_calibration.
    const llama_token bos_tok = llama_vocab_bos(vocab);
    const bool add_bos = (bos_tok >= 0) && llama_vocab_get_add_bos(vocab);
    const char * chat_tmpl = llama_model_chat_template(model, nullptr);
    std::vector<std::vector<llama_token>> raw_docs;
    std::vector<llama_token> tokens;
    if (!opts.calib_text_path.empty()) {
        const auto doc_splits = amp_split_calib_text_docs_with_delims(calib_text, /*split_paragraphs=*/true);
        amp_tokenize_calib_docs_preserving_controls(vocab, doc_splits, raw_docs, tokens);
    } else {
        for (const auto & seg : calib_segments) {
            std::vector<llama_token> st = amp_tokenize_calib_segment(vocab, chat_tmpl, seg, nullptr);
            if (st.empty()) continue;
            raw_docs.push_back(st);
            tokens.insert(tokens.end(), st.begin(), st.end());
        }
    }
    if (tokens.empty()) {
        llama_model_free(model);
        sum.error_msg = "tokenized calibration corpus is empty";
        return sum;
    }

    const auto apply_sink_if_needed = [&](int32_t pos_in_seq, llama_token tk) -> llama_token {
        if (pos_in_seq == 0 && add_bos && !llama_vocab_is_control(vocab, tk)) {
            return bos_tok;
        }
        return tk;
    };

    const int32_t chunk_sz = std::clamp<int32_t>(opts.chunk_size, 64, 4096);
    const int32_t model_ctx_train = llama_model_n_ctx_train(model);
    const int32_t raw_short_want  = opts.legacy_mix ? std::max<int32_t>(512, chunk_sz) : std::max<int32_t>(8192, chunk_sz);
    const int32_t short_ctx_cap   = (model_ctx_train > 0) ? std::min<int32_t>(raw_short_want, model_ctx_train) : raw_short_want;

    const double eff_struct_w = std::clamp(opts.structural_token_weight, 1.0, 16.0);
    const bool weighting_active = (eff_struct_w > 1.0 + 1e-6);

    // Pass 0: Fast 32-token Graph Topology Discovery + MoE crop probe (0 GiB VRAM).
    // Run BEFORE building `plan` / `corpus_sha` / `cfg_str` so uncropped MoE archs disable cal_all_out cleanly!
    CalCallbackContext cb_ctx;
    cb_ctx.n_threads        = n_threads;
    cb_ctx.weighting_active = weighting_active;
#ifdef GGML_USE_CUDA
    AmpCalCudaCtx cuda_ctx;
    if (!opts.cpu_only && gpu_dev) {
        std::string cerr;
        if (cuda_ctx.init(-1, &cerr)) {
            cb_ctx.use_cuda = true;
            cb_ctx.cuda_ctx = &cuda_ctx;
        } else {
            printf("[llama-amp-cal] WARNING: CUDA SYRK init failed (%s); using CPU FP64 accumulation\n", cerr.c_str());
        }
    }
#endif
    {
        llama_context_params dparams = llama_context_default_params();
        dparams.n_ctx             = 64;
        dparams.n_batch           = 64;
        dparams.n_ubatch          = 64;
        dparams.n_threads         = n_threads;
        dparams.n_threads_batch   = n_threads;
        dparams.op_offload        = false;
        dparams.moe_cache_size    = SIZE_MAX;
        dparams.cb_eval           = cal_eval_callback;
        dparams.cb_eval_user_data = &cb_ctx;

        llama_context * lctx_disc = llama_init_from_model(model, dparams);
        if (!lctx_disc) {
            llama_model_free(model);
            sum.error_msg = "llama_init_from_model failed for stream Pass 0 graph discovery";
            return sum;
        }
        common_batch disc_batch(lctx_disc);
        cb_ctx.phase = CalCallbackContext::PHASE_DISCOVER;
        cb_ctx.inspector.reset(/*require_weights_buffer=*/true);
        cb_ctx.inspector.set_allowed_weight_names(model_src.tensor_names);
        llama_memory_clear(llama_get_memory(lctx_disc), true);
        disc_batch.clear();
        const int32_t disc_n = std::min<int32_t>(32, (int32_t) tokens.size());
        for (int32_t k = 0; k < disc_n; ++k) {
            disc_batch.add(apply_sink_if_needed(k, tokens[(size_t) k]), k, 0, true);
        }
        if (llama_process(lctx_disc, LLAMA_PROCESS_TYPE_DECODE, disc_batch.get()) != 0) {
            llama_free(lctx_disc);
            llama_model_free(model);
            sum.error_msg = "stream Pass 0 graph discovery forward pass failed";
            return sum;
        }
        llama_synchronize(lctx_disc);
        meta.topology = cb_ctx.inspector.finalize();

        if (has_routed && !opts.cal_all_outputs && has_prev_stream_manifest) {
            cal_all_out = prev_stream_all_out;
        } else if (has_routed && !opts.cal_all_outputs && disc_n >= 8) {
            cb_ctx.probe_moe_min_ntok.clear();
            cb_ctx.phase = CalCallbackContext::PHASE_PROBE_CROP;
            llama_memory_clear(llama_get_memory(lctx_disc), true);
            disc_batch.clear();
            for (int32_t k = 0; k < disc_n; ++k) {
                disc_batch.add(apply_sink_if_needed(k, tokens[(size_t) k]), k, 0, /*output=*/(k == 0 || k + 1 == disc_n));
            }
            if (llama_process(lctx_disc, LLAMA_PROCESS_TYPE_DECODE, disc_batch.get()) == 0 && !cb_ctx.probe_moe_min_ntok.empty()) {
                llama_synchronize(lctx_disc);
                bool all_uncropped = true;
                int worst_layer = -1;
                int64_t worst_ntok = disc_n;
                for (const auto & kv : cb_ctx.probe_moe_min_ntok) {
                    if (kv.second < disc_n) {
                        all_uncropped = false;
                        if (kv.second < worst_ntok || worst_layer < 0) {
                            worst_layer = kv.first;
                            worst_ntok  = kv.second;
                        }
                    }
                }
                if (all_uncropped) {
                    cal_all_out = false;
                    printf("[llama-amp-cal] STREAM Pass 0 crop probe: all %zu MoE layer(s) see all %d/%d tokens even with 2 outputs -> disabling cal_all_out (lm_head strided to <=256/ubatch)\n",
                           cb_ctx.probe_moe_min_ntok.size(), (int) disc_n, (int) disc_n);
                } else {
                    printf("[llama-amp-cal] STREAM Pass 0 crop probe: MoE layer blk.%d cropped to %lld/%d tokens -> keeping cal_all_out=1\n",
                           worst_layer, (long long) worst_ntok, (int) disc_n);
                }
            }
            cb_ctx.phase = CalCallbackContext::PHASE_OFF;
        }
        llama_free(lctx_disc);
    }

    const bool want_deep = (!opts.legacy_mix && recipe.frac_deep_100k > 0.0 && opts.n_tokens >= 32768);
    const int32_t deep_ctx_cap = want_deep
        ? std::min<int32_t>({ opts.deep_ctx_len, model_ctx_train > 0 ? model_ctx_train : opts.deep_ctx_len, 131072 })
        : 0;

    std::vector<std::vector<llama_token>> short_docs;
    std::vector<std::vector<llama_token>> deep_docs;
    if (!raw_docs.empty()) {
        for (const auto & d : raw_docs) {
            if (!d.empty()) short_docs.push_back(d);
        }
        if (want_deep && deep_ctx_cap > 0) {
            const llama_token eos_sep = llama_vocab_eos(vocab);
            auto is_ctrl = [&](llama_token tk) { return llama_vocab_is_control(vocab, tk); };
            deep_docs = amp_pack_deep_context_sequences(raw_docs, (size_t) deep_ctx_cap, eos_sep, is_ctrl, 0);
        }
    }
    if (short_docs.empty()) short_docs.push_back(tokens);

    const int64_t deep_target = (want_deep && !deep_docs.empty())
        ? (int64_t) std::llround((double) opts.n_tokens * recipe.frac_deep_100k)
        : 0LL;
    const int64_t short_target = std::max<int64_t>(0, opts.n_tokens - deep_target);

    // Build exact deterministic chunk plan reused identically across EMBED, layers 0..L-1, and HEAD.
    std::vector<StreamChunkPlan> plan;
    uint64_t total_toks = 0;
    uint64_t deep_toks  = 0;
    int32_t  max_ctx_needed = chunk_sz;
    uint32_t next_seq_idx = 0;
    const bool multi_docs = (short_docs.size() > 1);
    std::vector<size_t> short_doc_offs(short_docs.size(), 0u);
    size_t short_doc_idx = 0;

    auto append_short_until = [&](int64_t stop_total) {
        while ((int64_t) total_toks < stop_total && !short_docs.empty()) {
            const size_t cur_d = short_doc_idx % short_docs.size();
            const auto & doc   = short_docs[cur_d];
            if (doc.empty()) { ++short_doc_idx; continue; }
            const int32_t doc_cap = (multi_docs && doc.size() <= (size_t) short_ctx_cap) ? (int32_t) doc.size() : short_ctx_cap;
            const int32_t max_doc_ctx = std::min<int32_t>(doc_cap, (int32_t) std::min<int64_t>(stop_total - (int64_t) total_toks, (int64_t) doc_cap));
            const size_t seq_start_off = (multi_docs && doc.size() <= (size_t) short_ctx_cap) ? 0u : short_doc_offs[cur_d];
            const uint32_t sid = next_seq_idx++;
            int32_t pos = 0;
            while (pos < max_doc_ctx && (int64_t) total_toks < stop_total) {
                const int32_t step_n = std::min<int32_t>({
                    chunk_sz,
                    max_doc_ctx - pos,
                    (int32_t) std::min<int64_t>((int64_t) chunk_sz, stop_total - (int64_t) total_toks)
                });
                if (step_n <= 0) break;
                const int32_t out_stride = cal_all_out ? 1 : std::max<int32_t>(1, step_n / 256);
                StreamChunkPlan cp;
                cp.seq_idx   = sid;
                cp.pos0      = pos;
                cp.n_tokens  = step_n;
                cp.doc_start = (pos == 0) ? 1u : 0u;
                cp.is_deep   = 0u;
                cp.tokens.resize((size_t) step_n);
                cp.want_out.resize((size_t) step_n, 0u);
                for (int32_t k = 0; k < step_n; ++k) {
                    const size_t ti = (seq_start_off + (size_t) pos + (size_t) k) % doc.size();
                    cp.tokens[(size_t) k] = (pos == 0) ? apply_sink_if_needed(k, doc[ti]) : doc[ti];
                    const bool wo = ((k % out_stride) == 0 || k + 1 == step_n);
                    cp.want_out[(size_t) k] = wo ? 1u : 0u;
                    if (wo) ++cp.n_outputs;
                }
                max_ctx_needed = std::max<int32_t>(max_ctx_needed, pos + step_n);
                plan.push_back(std::move(cp));
                pos += step_n;
                if (!multi_docs || doc.size() > (size_t) short_ctx_cap) {
                    short_doc_offs[cur_d] = (seq_start_off + (size_t) pos) % doc.size();
                }
                total_toks += (uint64_t) step_n;
            }
            ++short_doc_idx;
        }
    };

    append_short_until(short_target);
    if (deep_target > 0 && !deep_docs.empty()) {
        const int32_t deep_ub = std::min<int32_t>(chunk_sz, (!opts.cpu_only && deep_ctx_cap >= 16384) ? 1024 : chunk_sz);
        for (size_t si = 0; si < deep_docs.size() && (int64_t) deep_toks < deep_target && (int64_t) total_toks < opts.n_tokens; ++si) {
            const auto & seq = deep_docs[si];
            if (seq.empty()) continue;
            const uint32_t sid = next_seq_idx++;
            int32_t pos = 0;
            const int32_t seq_lim = (int32_t) std::min<size_t>(seq.size(), (size_t) deep_ctx_cap);
            while (pos < seq_lim && (int64_t) deep_toks < deep_target && (int64_t) total_toks < opts.n_tokens) {
                const int32_t step_n = std::min<int32_t>({
                    deep_ub,
                    seq_lim - pos,
                    (int32_t) (deep_target - (int64_t) deep_toks),
                    (int32_t) (opts.n_tokens - (int64_t) total_toks)
                });
                if (step_n <= 0) break;
                const int32_t out_stride = cal_all_out ? 1 : std::max<int32_t>(1, step_n / 256);
                StreamChunkPlan cp;
                cp.seq_idx   = sid;
                cp.pos0      = pos;
                cp.n_tokens  = step_n;
                cp.doc_start = (pos == 0) ? 1u : 0u;
                cp.is_deep   = 1u;
                cp.tokens.resize((size_t) step_n);
                cp.want_out.resize((size_t) step_n, 0u);
                for (int32_t k = 0; k < step_n; ++k) {
                    cp.tokens[(size_t) k] = (pos == 0) ? apply_sink_if_needed(k, seq[(size_t) (pos + k)]) : seq[(size_t) (pos + k)];
                    const bool wo = ((k % out_stride) == 0 || k + 1 == step_n);
                    cp.want_out[(size_t) k] = wo ? 1u : 0u;
                    if (wo) ++cp.n_outputs;
                }
                max_ctx_needed = std::max<int32_t>(max_ctx_needed, pos + step_n);
                plan.push_back(std::move(cp));
                pos += step_n;
                deep_toks  += (uint64_t) step_n;
                total_toks += (uint64_t) step_n;
                sum.deep_ctx_achieved = std::max(sum.deep_ctx_achieved, pos);
            }
        }
        if ((int64_t) total_toks < opts.n_tokens) append_short_until(opts.n_tokens);
    }

    // Compute exact plan SHA-256 for safe per-layer checkpoint resume.
    std::array<uint8_t, 32> corpus_sha{};
    {
        Sha256 ch;
        for (const auto & cp : plan) {
            ch.update(&cp.seq_idx, sizeof(cp.seq_idx));
            ch.update(&cp.pos0, sizeof(cp.pos0));
            ch.update(&cp.n_tokens, sizeof(cp.n_tokens));
            ch.update(&cp.doc_start, sizeof(cp.doc_start));
            ch.update(cp.tokens.data(), cp.tokens.size() * sizeof(llama_token));
            ch.update(cp.want_out.data(), cp.want_out.size());
        }
        corpus_sha = ch.finish();
    }

    char cfg_buf[640];
    std::snprintf(cfg_buf, sizeof(cfg_buf),
                  "stream=1;n_tokens=%lld;chunk=%d;legacy_mix=%d;deep_frac=%.17g;deep_ctx=%d;compact=%d;"
                  "moe_pool=%d;max_full_k=%lld;moe_small_k=%lld;struct_w=%.17g;all_outputs=%d;dtype=%s;cpu_only=%d",
                  (long long) opts.n_tokens, (int) chunk_sz, (int) opts.legacy_mix, opts.deep_frac,
                  (int) opts.deep_ctx_len, (int) opts.compact_cal, (int) opts.moe_pool_aligned,
                  (long long) opts.max_full_k, (long long) opts.moe_small_k_cap, eff_struct_w,
                  (int) cal_all_out, stream_dtype_name(sdtype), (int) opts.cpu_only);
    const std::string cfg_str(cfg_buf);

    // Plan Hessian group kinds (NO full-model RAM downgrade needed — only 1 layer is live at a time!).
    uint32_t max_gid = 0;
    for (const auto & tr : meta.topology.tensors) {
        if (tr.hess_group_id != UINT32_MAX && tr.hess_group_id >= max_gid) max_gid = tr.hess_group_id + 1u;
    }
    cb_ctx.groups.resize(max_gid);
    std::vector<uint8_t> group_inited(max_gid, 0);
    std::vector<uint8_t> group_is_moe_id(max_gid, 0);
    for (const auto & site : cb_ctx.inspector.matmul_sites()) {
        if (site.is_moe_id && site.hess_group_id < max_gid) group_is_moe_id[site.hess_group_id] = 1u;
    }
    std::vector<int32_t> group_layer_idx(max_gid, -1);
    for (const auto & tr : meta.topology.tensors) {
        const uint32_t gid = tr.hess_group_id;
        if (gid == UINT32_MAX || gid >= max_gid) continue;
        if (tr.layer_idx >= 0 && (group_layer_idx[gid] < 0 || tr.layer_idx < group_layer_idx[gid])) {
            group_layer_idx[gid] = tr.layer_idx;
        }
    }

    // Bucket group IDs by owning pass: [0..n_layer-1] for blocks, [n_layer] for head/output/non-layer tensors.
    std::vector<std::vector<uint32_t>> layer_gids((size_t) n_layer + 1u);
    std::vector<int32_t> gid_owner_bucket(max_gid, n_layer);
    const int64_t eff_moe_small_k = std::min<int64_t>(opts.moe_small_k_cap, AMP_CAL_MAX_CUDA_TILE);
    size_t full_model_est_bytes = 0;
    size_t peak_layer_bytes = 0;
    for (const auto & tr : meta.topology.tensors) {
        const uint32_t gid = tr.hess_group_id;
        if (gid == UINT32_MAX || group_inited[gid]) continue;
        group_inited[gid] = 1;
        auto & g = cb_ctx.groups[gid];
        g.group_id  = gid;
        g.rep_name  = tr.name;
        g.K         = tr.ne[0];
        const bool is_moe_group = (group_is_moe_id[gid] != 0u) || (tr.is_moe_3d != 0u);
        g.n_experts = is_moe_group ? std::max<int64_t>(1, tr.ne[2]) : 1;
        const bool is_unaligned = (g.n_experts > 1) && amp_is_unaligned_moe_name(g.rep_name);
        if (opts.moe_pool_aligned && is_moe_group && g.n_experts > 1) {
            g.kind = (is_unaligned || g.K > opts.max_full_k) ? AMP_HESS_DIAG_ONLY : AMP_HESS_MOE_SHARED_PLUS_DIAG;
        } else if (opts.compact_cal || g.K > opts.max_full_k) {
            g.kind = AMP_HESS_DIAG_ONLY;
        } else if (!is_moe_group) {
            g.kind = AMP_HESS_FULL_TRIU;
        } else if (g.n_experts > 1 && g.K <= eff_moe_small_k) {
            g.kind = AMP_HESS_MOE_PER_EXPERT_FULL;
        } else if (is_unaligned) {
            g.kind = AMP_HESS_DIAG_ONLY;
        } else {
            g.kind = AMP_HESS_MOE_SHARED_PLUS_DIAG;
        }
        const int32_t gl = group_layer_idx[gid];
        const int32_t bucket = (gl >= 0 && gl < n_layer) ? gl : n_layer;
        layer_gids[(size_t) bucket].push_back(gid);
        gid_owner_bucket[gid] = bucket;
        full_model_est_bytes += group_acc_bytes(g);
        if (is_moe_group && g.n_experts > 1 && gl >= 0) {
            cb_ctx.layer_n_expert[gl] = g.n_experts;
        }
    }
    for (int32_t b = 0; b <= n_layer; ++b) {
        size_t lb = 0;
        for (uint32_t gid : layer_gids[(size_t) b]) lb += group_acc_bytes(cb_ctx.groups[gid]);
        peak_layer_bytes = std::max(peak_layer_bytes, lb);
    }

    // Decide RAM vs NVMe ping-pong hidden-state cache.
    const uint64_t total_h_bytes = total_toks * (uint64_t) n_embd * (uint64_t) stream_dtype_bytes(sdtype);
    const uint64_t avail_ram = get_available_host_ram_bytes();
    const bool use_ram = opts.stream_cache_dir.empty() &&
                         (avail_ram == 0 || (2ULL * total_h_bytes <= (avail_ram / 2u)));
    StreamHiddenStore hstore;
    hstore.use_ram = use_ram;
    hstore.dtype   = sdtype;
    hstore.n_embd  = (uint32_t) n_embd;
    hstore.dir     = opts.stream_cache_dir.empty()
        ? std::filesystem::path(opts.out_path + ".streamcache")
        : std::filesystem::path(opts.stream_cache_dir);

    printf("[llama-amp-cal] STREAM-LAYERS plan: layers=%d n_embd=%d tokens=%llu chunks=%zu max_ctx=%d | "
           "FP64 Hessians: %.2f GiB full-model -> %.2f GiB peak single-layer (0 demotions) | "
           "H cache: %.2f GiB/buf (%s)\n",
           (int) n_layer, (int) n_embd, (unsigned long long) total_toks, plan.size(), (int) max_ctx_needed,
           (double) full_model_est_bytes / 1073741824.0, (double) peak_layer_bytes / 1073741824.0,
           (double) total_h_bytes / 1073741824.0,
           use_ram ? "host RAM" : ("NVMe " + hstore.dir.string()).c_str());
    fflush(stdout);

    // Check / initialize atomic per-layer checkpoint directory.
    const bool ckpt_on = opts.ckpt_enable;
    StreamManifest man;
    man.model_sha  = meta.model_sha256;
    man.model_size = meta.model_file_size;
    man.ple_sha    = meta.ple_sha256;
    man.ple_size   = meta.ple_file_size;
    man.corpus_sha = corpus_sha;
    man.cfg        = cfg_str;
    man.arch       = meta.arch;
    man.n_layers   = (uint32_t) n_layer;
    man.n_embd     = (uint32_t) n_embd;
    man.n_tokens   = total_toks;
    man.n_chunks   = (uint32_t) plan.size();
    man.dtype      = (uint32_t) sdtype;
    man.layer_done.assign((size_t) n_layer, 0u);

    int32_t start_layer = 0;
    std::error_code manifest_ec;
    if (ckpt_on && std::filesystem::exists(manifest_path, manifest_ec) && !manifest_ec) {
        StreamManifest prev;
        std::string merr;
        if (!load_stream_manifest(manifest_path, prev, &merr)) {
            llama_model_free(model);
            sum.error_msg = "failed loading stream checkpoint manifest '" + manifest_path.string() + "': " + merr;
            return sum;
        }
        if (prev.model_sha != man.model_sha || prev.model_size != man.model_size ||
            prev.ple_sha != man.ple_sha || prev.ple_size != man.ple_size ||
            prev.corpus_sha != man.corpus_sha || prev.cfg != man.cfg ||
            prev.n_layers != man.n_layers || prev.n_embd != man.n_embd ||
            prev.layer_done.size() != (size_t) n_layer) {
            llama_model_free(model);
            sum.error_msg = "existing stream checkpoint '" + ckpt_dir.string() + "' belongs to a different model/corpus/options; move it aside to start fresh";
            return sum;
        }
        man = prev;
        while (start_layer < n_layer && man.layer_done[(size_t) start_layer]) {
            const auto lp = stream_layer_ckpt_path(ckpt_dir, start_layer, n_layer);
            if (!verify_stream_layer_ckpt_sha(lp)) {
                llama_model_free(model);
                sum.error_msg = "stream checkpoint file corrupt: " + lp.string();
                return sum;
            }
            ++start_layer;
        }
        sum.resumed = (start_layer > 0 || man.head_done != 0);
        printf("[llama-amp-cal] STREAM-RESUME: %d/%d layer(s) verified in '%s' (head_done=%u); continuing from %s\n",
               (int) start_layer, (int) n_layer, ckpt_dir.string().c_str(), (unsigned) man.head_done,
               start_layer < n_layer ? ("layer " + std::to_string(start_layer)).c_str() : "head/assemble");
        fflush(stdout);
    }

    // Helper: run Pass 0 (EMBED) -> fills H_in for layer 0.
    std::vector<float> chunk_h_in;
    std::vector<float> chunk_h_out;
    std::vector<llama_pos> pos_buf;
    std::vector<int32_t> n_seq_id_buf;
    std::vector<llama_seq_id> seq_id_vals;
    std::vector<llama_seq_id *> seq_id_ptrs;
    std::vector<int8_t> logits_buf;

    auto run_embed_pass = [&]() -> bool {
        const auto t_e0 = std::chrono::steady_clock::now();
        std::string err;
        if (!hstore.begin_write(/*to_in_slot=*/true, &err)) { sum.error_msg = err; return false; }
        llama_context_params eparams = llama_context_default_params();
        eparams.n_ctx           = chunk_sz;
        eparams.n_batch         = chunk_sz;
        eparams.n_ubatch        = chunk_sz;
        eparams.n_threads       = n_threads;
        eparams.n_threads_batch = n_threads;
        eparams.op_offload      = false;
        eparams.moe_cache_size  = SIZE_MAX;
        llama_context * lctx_e = llama_cal_init_layer_context(model, eparams, /*kv_layer_idx=*/-1);
        if (!lctx_e) { sum.error_msg = "failed creating EMBED context for --stream-layers"; return false; }
        chunk_h_out.resize((size_t) chunk_sz * (size_t) n_embd);
        int32_t rows_written = 0;
        llama_cal_set_layer_slice(lctx_e, LLAMA_CAL_SLICE_EMBED, 0, chunk_h_out.data(), chunk_h_out.size(), &rows_written);
        common_batch ebatch(lctx_e);
        for (const auto & cp : plan) {
            llama_memory_clear(llama_get_memory(lctx_e), true);
            rows_written = 0;
            ebatch.clear();
            for (int32_t k = 0; k < cp.n_tokens; ++k) ebatch.add(cp.tokens[(size_t) k], cp.pos0 + k, 0, true);
            if (llama_process(lctx_e, LLAMA_PROCESS_TYPE_DECODE, ebatch.get()) != 0 || rows_written != cp.n_tokens) {
                llama_free(lctx_e);
                sum.error_msg = "EMBED slice failed (rows=" + std::to_string(rows_written) + " expected=" + std::to_string(cp.n_tokens) + ")";
                return false;
            }
            if (!hstore.append_f32(/*to_in_slot=*/true, chunk_h_out.data(), (size_t) cp.n_tokens * (size_t) n_embd, &err)) {
                llama_free(lctx_e);
                sum.error_msg = err;
                return false;
            }
        }
        llama_free(lctx_e);
        if (!hstore.flush_write(&err)) { sum.error_msg = err; return false; }
        man.h_in_layer = hstore.use_ram ? -1 : 0; // -1: nothing on disk to resume from
        man.h_in_slot  = hstore.in_slot;
        man.h_in_bytes = hstore.bytes_written;
        printf("[llama-amp-cal] STREAM Pass 0 (EMBED) done in %.2f s (%.2f GiB)\n",
               std::chrono::duration<double>(std::chrono::steady_clock::now() - t_e0).count(),
               (double) hstore.bytes_written / 1073741824.0);
        fflush(stdout);
        return true;
    };

    auto alloc_layer_accum = [&](int32_t bucket) {
        cb_ctx.rep_name_to_group.clear();
        cb_ctx.moe_layers_active.clear();
        cb_ctx.gate_layers.clear();
        cb_ctx.id_stash.clear();
        if (weighting_active) {
            cb_ctx.group_expert_w_sums.assign(cb_ctx.groups.size(), {});
            cb_ctx.group_expert_w2_sums.assign(cb_ctx.groups.size(), {});
        }
        for (uint32_t gid : layer_gids[(size_t) bucket]) {
            auto & g = cb_ctx.groups[gid];
            g.shared_ntok = 0.0;
            g.shared_triu_f64.clear();
            g.diag_f64.clear();
            g.expert_counts.clear();
            g.expert_triu_f64.clear();
            if (g.kind == AMP_HESS_NONE) continue;
            cb_ctx.rep_name_to_group[g.rep_name] = gid;
            if (g.n_experts > 1 && bucket >= 0 && bucket < n_layer) cb_ctx.moe_layers_active.insert(bucket);
            if (weighting_active) {
                cb_ctx.group_expert_w_sums[gid].assign((size_t) std::max<int64_t>(1, g.n_experts), 0.0);
                cb_ctx.group_expert_w2_sums[gid].assign((size_t) std::max<int64_t>(1, g.n_experts), 0.0);
            }
            const size_t n_tri = (size_t) g.K * (size_t) (g.K + 1) / 2u;
            if (g.kind == AMP_HESS_DIAG_ONLY) {
                g.diag_f64.assign((size_t) g.n_experts * (size_t) g.K, 0.0);
                g.expert_counts.assign((size_t) g.n_experts, 0u);
            } else if (g.kind == AMP_HESS_FULL_TRIU) {
                g.shared_triu_f64.assign(n_tri, 0.0);
                g.diag_f64.assign((size_t) g.K, 0.0);
            } else if (g.kind == AMP_HESS_MOE_PER_EXPERT_FULL) {
                g.shared_triu_f64.assign(n_tri, 0.0);
                g.expert_triu_f64.assign((size_t) g.n_experts * n_tri, 0.0);
                g.expert_counts.assign((size_t) g.n_experts, 0u);
            } else if (g.kind == AMP_HESS_MOE_SHARED_PLUS_DIAG) {
                g.shared_triu_f64.assign(n_tri, 0.0);
                g.diag_f64.assign((size_t) g.n_experts * (size_t) g.K, 0.0);
                g.expert_counts.assign((size_t) g.n_experts, 0u);
            }
        }
    };

    auto free_layer_accum = [&](int32_t bucket) {
        for (uint32_t gid : layer_gids[(size_t) bucket]) {
            auto & g = cb_ctx.groups[gid];
            std::vector<double>().swap(g.shared_triu_f64);
            std::vector<double>().swap(g.diag_f64);
            std::vector<uint64_t>().swap(g.expert_counts);
            std::vector<double>().swap(g.expert_triu_f64);
            if (weighting_active && gid < cb_ctx.group_expert_w_sums.size()) {
                std::vector<double>().swap(cb_ctx.group_expert_w_sums[gid]);
                std::vector<double>().swap(cb_ctx.group_expert_w2_sums[gid]);
            }
        }
    };

    // Check if we can jump straight to start_layer using an intact on-disk H_in file!
    const bool need_work = (start_layer < n_layer) || (man.head_done == 0);
    int32_t run_from_layer = 0;
    if (need_work) {
        const bool have_h_in_disk = !hstore.use_ram && man.h_in_layer == start_layer &&
                                    hstore.has_disk_slot(man.h_in_slot, man.h_in_bytes);
        if (have_h_in_disk) {
            hstore.in_slot = man.h_in_slot;
            run_from_layer = start_layer;
            printf("[llama-amp-cal] STREAM-RESUME: reusing intact hidden-state cache for layer %d (0 wasted replay!)\n", (int) start_layer);
        } else {
            if (ckpt_on && man.h_in_layer >= 0) {
                // the replay writes over the hidden states on disk: a kill during it must not find the old entry
                std::string merr;
                man.h_in_layer = -1;
                if (!save_stream_manifest(manifest_path, man, &merr)) {
                    llama_model_free(model);
                    sum.error_msg = merr;
                    return sum;
                }
            }
            if (!run_embed_pass()) { llama_model_free(model); return sum; }
            run_from_layer = 0;
        }
    }

    // Main loop over layers 0 .. n_layer - 1 (replaying forward-only without writing ckpt if run_from_layer < start_layer).
    const auto t_cal0 = std::chrono::steady_clock::now();
    for (int32_t il = run_from_layer; il < n_layer; ++il) {
        const bool collect_this = (il >= start_layer);
        const auto t_l0 = std::chrono::steady_clock::now();
        StreamLayerGpuStager stager;
        std::string err;
        if (gpu_dev && !stager.stage(model, il, gpu_dev, &err)) {
            stager.release();
            llama_model_free(model);
            sum.error_msg = err;
            return sum;
        }

        if (collect_this) alloc_layer_accum(il);

        llama_context_params lparams = llama_context_default_params();
        lparams.n_ctx             = max_ctx_needed;
        lparams.n_batch           = chunk_sz;
        lparams.n_ubatch          = chunk_sz;
        lparams.n_threads         = n_threads;
        lparams.n_threads_batch   = n_threads;
        lparams.op_offload        = false;
        lparams.moe_cache_size    = SIZE_MAX;
        lparams.cb_eval           = collect_this ? cal_eval_callback : nullptr;
        lparams.cb_eval_user_data = collect_this ? &cb_ctx : nullptr;
        llama_context * lctx = llama_cal_init_layer_context(model, lparams, /*kv_layer_idx=*/il);
        if (!lctx) {
            stager.release();
            llama_model_free(model);
            sum.error_msg = "failed creating single-layer context for layer " + std::to_string(il);
            return sum;
        }

        chunk_h_in.resize((size_t) chunk_sz * (size_t) n_embd);
        chunk_h_out.resize((size_t) chunk_sz * (size_t) n_embd);
        pos_buf.resize((size_t) chunk_sz);
        n_seq_id_buf.assign((size_t) chunk_sz, 1);
        seq_id_vals.assign((size_t) chunk_sz, 0);
        seq_id_ptrs.resize((size_t) chunk_sz);
        for (int32_t k = 0; k < chunk_sz; ++k) seq_id_ptrs[(size_t) k] = &seq_id_vals[(size_t) k];
        logits_buf.resize((size_t) chunk_sz);

        int32_t rows_written = 0;
        llama_cal_set_layer_slice(lctx, LLAMA_CAL_SLICE_LAYER, il, chunk_h_out.data(), chunk_h_out.size(), &rows_written);
        if (!hstore.begin_rw(&err)) {
            llama_free(lctx);
            stager.release();
            llama_model_free(model);
            sum.error_msg = err;
            return sum;
        }

        cb_ctx.phase = collect_this ? CalCallbackContext::PHASE_COLLECT : CalCallbackContext::PHASE_OFF;
        uint32_t last_seq = UINT32_MAX;
        for (const auto & cp : plan) {
            if (cp.doc_start || cp.seq_idx != last_seq) {
                llama_memory_clear(llama_get_memory(lctx), true);
                last_seq = cp.seq_idx;
            }
            const size_t n_in_floats = (size_t) cp.n_tokens * (size_t) n_embd;
            if (!hstore.read_f32(chunk_h_in.data(), n_in_floats, &err)) {
                llama_free(lctx);
                stager.release();
                llama_model_free(model);
                sum.error_msg = err;
                return sum;
            }
            const bool is_last_layer = (il == n_layer - 1);
            for (int32_t k = 0; k < cp.n_tokens; ++k) {
                pos_buf[(size_t) k]    = cp.pos0 + k;
                logits_buf[(size_t) k] = is_last_layer ? (int8_t) cp.want_out[(size_t) k] : 1;
            }
            std::vector<float> batch_sqrt_w, batch_out_sqrt_w;
            double w_sum = 0.0, out_w_sum = 0.0;
            bool has_w = false, out_has_w = false;
            if (collect_this && weighting_active) {
                std::vector<std::string> pieces((size_t) cp.n_tokens);
                for (int32_t k = 0; k < cp.n_tokens; ++k) {
                    char pbuf[128];
                    const int pn = llama_token_to_piece(vocab, cp.tokens[(size_t) k], pbuf, sizeof(pbuf), 0, true);
                    if (pn > 0) pieces[(size_t) k].assign(pbuf, (size_t) std::min<int>(pn, (int) sizeof(pbuf)));
                }
                const auto swv = amp_compute_token_weights(pieces, eff_struct_w);
                batch_sqrt_w.resize((size_t) cp.n_tokens);
                for (int32_t k = 0; k < cp.n_tokens; ++k) {
                    const float wt = swv[(size_t) k];
                    const float sw = std::sqrt(wt);
                    batch_sqrt_w[(size_t) k] = sw;
                    w_sum += (double) wt;
                    if (wt > 1.0f + 1e-6f) has_w = true;
                    if (cp.want_out[(size_t) k]) {
                        batch_out_sqrt_w.push_back(sw);
                        out_w_sum += (double) wt;
                        if (wt > 1.0f + 1e-6f) out_has_w = true;
                    }
                }
                cb_ctx.cur_batch_sqrt_w     = &batch_sqrt_w;
                cb_ctx.cur_batch_w_sum      = w_sum;
                cb_ctx.cur_batch_has_w      = has_w;
                cb_ctx.cur_batch_out_sqrt_w = &batch_out_sqrt_w;
                cb_ctx.cur_batch_out_w_sum  = out_w_sum;
                cb_ctx.cur_batch_out_has_w  = out_has_w;
            }
            llama_batch batch = {};
            batch.n_tokens = cp.n_tokens;
            batch.token    = nullptr;
            batch.embd     = chunk_h_in.data();
            batch.pos      = pos_buf.data();
            batch.n_seq_id = n_seq_id_buf.data();
            batch.seq_id   = seq_id_ptrs.data();
            batch.logits   = logits_buf.data();

            rows_written = 0;
            if (llama_decode(lctx, batch) != 0 || cb_ctx.had_error) {
                cb_ctx.cur_batch_sqrt_w = nullptr;
                cb_ctx.cur_batch_out_sqrt_w = nullptr;
                const std::string msg = cb_ctx.had_error ? cb_ctx.error_msg : ("layer " + std::to_string(il) + " decode failed");
                llama_free(lctx);
                stager.release();
                llama_model_free(model);
                sum.error_msg = msg;
                return sum;
            }
            cb_ctx.cur_batch_sqrt_w = nullptr;
            cb_ctx.cur_batch_out_sqrt_w = nullptr;
            const int32_t exp_rows = is_last_layer ? cp.n_outputs : cp.n_tokens;
            if (rows_written != exp_rows) {
                llama_free(lctx);
                stager.release();
                llama_model_free(model);
                sum.error_msg = "layer " + std::to_string(il) + " row mismatch: got " + std::to_string(rows_written) + " expected " + std::to_string(exp_rows);
                return sum;
            }
            if (!hstore.append_f32(/*to_in_slot=*/false, chunk_h_out.data(), (size_t) exp_rows * (size_t) n_embd, &err)) {
                llama_free(lctx);
                stager.release();
                llama_model_free(model);
                sum.error_msg = err;
                return sum;
            }
        }
        cb_ctx.phase = CalCallbackContext::PHASE_OFF;
#ifdef GGML_USE_CUDA
        if (cb_ctx.use_cuda && cb_ctx.cuda_ctx && cb_ctx.cuda_ctx->is_ready()) {
            bool nonfinite = false;
            uint64_t gate_nf = 0, diag_bad = 0;
            if (!cb_ctx.cuda_ctx->flush_gpu_acc(/*release=*/true, &nonfinite, &gate_nf, &diag_bad) || nonfinite) {
                llama_free(lctx);
                stager.release();
                llama_model_free(model);
                sum.error_msg = nonfinite
                    ? ("non-finite Hessian value detected on GPU in stream layer " + std::to_string(il))
                    : ("GPU accumulator flush failed in stream layer " + std::to_string(il));
                return sum;
            }
            if (diag_bad > 0) {
                fprintf(stderr, "[llama-amp-cal] WARN: skipped %llu non-finite activation row(s) on GPU in stream layer %d\n",
                        (unsigned long long) diag_bad, (int) il);
                const uint64_t bad_limit = std::max<uint64_t>(64u, total_toks / 100u);
                if (diag_bad > bad_limit) {
                    llama_free(lctx);
                    stager.release();
                    llama_model_free(model);
                    sum.error_msg = "non-finite activation rows on GPU exceeded threshold in stream layer " + std::to_string(il);
                    return sum;
                }
            }
            for (uint32_t gid : layer_gids[(size_t) il]) {
                const auto & g = cb_ctx.groups[gid];
                bool bad = false;
                for (double dv : g.diag_f64) { if (!std::isfinite(dv)) { bad = true; break; } }
                if (!bad && !g.shared_triu_f64.empty()) {
                    size_t pos = 0;
                    for (int64_t r = 0; r < g.K; ++r) {
                        if (!std::isfinite(g.shared_triu_f64[pos])) { bad = true; break; }
                        pos += (size_t) (g.K - r);
                    }
                }
                if (bad) {
                    llama_free(lctx);
                    stager.release();
                    llama_model_free(model);
                    sum.error_msg = "non-finite Hessian diagonal detected after GPU flush on '" + g.rep_name + "'";
                    return sum;
                }
            }
            cb_ctx.gpu_acc_dirty_groups = false;
        }
#endif
        if (!hstore.flush_write(&err)) {
            llama_free(lctx);
            stager.release();
            llama_model_free(model);
            sum.error_msg = err;
            return sum;
        }
        llama_free(lctx);
        const uint64_t next_h_bytes = hstore.bytes_written;
        hstore.swap();
        man.h_in_layer = hstore.use_ram ? -1 : il + 1;
        man.h_in_slot  = hstore.in_slot;
        man.h_in_bytes = next_h_bytes;

        if (collect_this && ckpt_on) {
            const auto lp = stream_layer_ckpt_path(ckpt_dir, il, n_layer);
            const auto git = cb_ctx.gate_layers.find(il);
            const GateLayerAcc * gp = (git != cb_ctx.gate_layers.end()) ? &git->second : nullptr;
            if (!save_stream_layer_ckpt(lp, il, layer_gids[(size_t) il], cb_ctx, gp, &err)) {
                stager.release();
                llama_model_free(model);
                sum.error_msg = err;
                return sum;
            }
            man.layer_done[(size_t) il] = 1u;
            if (!save_stream_manifest(manifest_path, man, &err)) {
                stager.release();
                llama_model_free(model);
                sum.error_msg = err;
                return sum;
            }
            ++sum.n_ckpts_written;
        }
        if (collect_this) free_layer_accum(il);
        const double ldt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_l0).count();
        printf("[llama-amp-cal] STREAM layer %2d/%d %s in %.2f s (%.0f tok/s | gpu_w=%.2f GiB h2d=%.2f s | groups=%zu)\n",
               (int) il + 1, (int) n_layer, collect_this ? "calibrated" : "replayed",
               ldt, ldt > 0.0 ? (double) total_toks / ldt : 0.0,
               (double) stager.bytes_staged / 1073741824.0, stager.h2d_sec,
               layer_gids[(size_t) il].size());
        fflush(stdout);

        if (collect_this && opts.stream_test_stop_after_layer >= 0 && il >= opts.stream_test_stop_after_layer) {
            stager.release();
            llama_model_free(model);
            sum.error_msg = "stopped cleanly after layer " + std::to_string(il) + " (test hook)";
            return sum;
        }
    }

    // Final HEAD pass (output_norm + output / lm_head).
    if (man.head_done == 0 && !layer_gids[(size_t) n_layer].empty()) {
        const auto t_h0 = std::chrono::steady_clock::now();
        StreamLayerGpuStager stager;
        std::string err;
        if (gpu_dev && !stager.stage(model, n_layer, gpu_dev, &err)) {
            stager.release();
            llama_model_free(model);
            sum.error_msg = err;
            return sum;
        }
        alloc_layer_accum(n_layer);
        llama_context_params hparams = llama_context_default_params();
        hparams.n_ctx             = chunk_sz;
        hparams.n_batch           = chunk_sz;
        hparams.n_ubatch          = chunk_sz;
        hparams.n_threads         = n_threads;
        hparams.n_threads_batch   = n_threads;
        hparams.op_offload        = false;
        hparams.moe_cache_size    = SIZE_MAX;
        hparams.cb_eval           = cal_eval_callback;
        hparams.cb_eval_user_data = &cb_ctx;
        llama_context * lctx_h = llama_cal_init_layer_context(model, hparams, /*kv_layer_idx=*/-1);
        if (!lctx_h) {
            stager.release();
            llama_model_free(model);
            sum.error_msg = "failed creating HEAD context for --stream-layers";
            return sum;
        }
        llama_cal_set_layer_slice(lctx_h, LLAMA_CAL_SLICE_HEAD, n_layer, nullptr, 0, nullptr);
        if (!hstore.begin_read(&err)) {
            llama_free(lctx_h);
            stager.release();
            llama_model_free(model);
            sum.error_msg = err;
            return sum;
        }
        chunk_h_in.resize((size_t) chunk_sz * (size_t) n_embd);
        pos_buf.resize((size_t) chunk_sz);
        n_seq_id_buf.assign((size_t) chunk_sz, 1);
        seq_id_vals.assign((size_t) chunk_sz, 0);
        seq_id_ptrs.resize((size_t) chunk_sz);
        for (int32_t k = 0; k < chunk_sz; ++k) seq_id_ptrs[(size_t) k] = &seq_id_vals[(size_t) k];
        logits_buf.assign((size_t) chunk_sz, 1);

        cb_ctx.phase = CalCallbackContext::PHASE_COLLECT;
        for (const auto & cp : plan) {
            const size_t n_in_floats = (size_t) cp.n_outputs * (size_t) n_embd;
            if (cp.n_outputs <= 0) continue;
            llama_memory_clear(llama_get_memory(lctx_h), true);
            if (!hstore.read_f32(chunk_h_in.data(), n_in_floats, &err)) {
                llama_free(lctx_h);
                stager.release();
                llama_model_free(model);
                sum.error_msg = err;
                return sum;
            }
            for (int32_t k = 0; k < cp.n_outputs; ++k) pos_buf[(size_t) k] = k;
            std::vector<float> batch_out_sqrt_w;
            double out_w_sum = 0.0;
            bool out_has_w = false;
            if (weighting_active) {
                std::vector<std::string> pieces((size_t) cp.n_tokens);
                for (int32_t k = 0; k < cp.n_tokens; ++k) {
                    char pbuf[128];
                    const int pn = llama_token_to_piece(vocab, cp.tokens[(size_t) k], pbuf, sizeof(pbuf), 0, true);
                    if (pn > 0) pieces[(size_t) k].assign(pbuf, (size_t) std::min<int>(pn, (int) sizeof(pbuf)));
                }
                const auto swv = amp_compute_token_weights(pieces, eff_struct_w);
                for (int32_t k = 0; k < cp.n_tokens; ++k) {
                    if (!cp.want_out[(size_t) k]) continue;
                    const float wt = swv[(size_t) k];
                    batch_out_sqrt_w.push_back(std::sqrt(wt));
                    out_w_sum += (double) wt;
                    if (wt > 1.0f + 1e-6f) out_has_w = true;
                }
                cb_ctx.cur_batch_sqrt_w     = &batch_out_sqrt_w;
                cb_ctx.cur_batch_w_sum      = out_w_sum;
                cb_ctx.cur_batch_has_w      = out_has_w;
                cb_ctx.cur_batch_out_sqrt_w = &batch_out_sqrt_w;
                cb_ctx.cur_batch_out_w_sum  = out_w_sum;
                cb_ctx.cur_batch_out_has_w  = out_has_w;
            }
            llama_batch batch = {};
            batch.n_tokens = cp.n_outputs;
            batch.token    = nullptr;
            batch.embd     = chunk_h_in.data();
            batch.pos      = pos_buf.data();
            batch.n_seq_id = n_seq_id_buf.data();
            batch.seq_id   = seq_id_ptrs.data();
            batch.logits   = logits_buf.data();
            if (llama_decode(lctx_h, batch) != 0 || cb_ctx.had_error) {
                cb_ctx.cur_batch_sqrt_w = nullptr;
                cb_ctx.cur_batch_out_sqrt_w = nullptr;
                const std::string msg = cb_ctx.had_error ? cb_ctx.error_msg : "HEAD slice decode failed";
                llama_free(lctx_h);
                stager.release();
                llama_model_free(model);
                sum.error_msg = msg;
                return sum;
            }
            cb_ctx.cur_batch_sqrt_w = nullptr;
            cb_ctx.cur_batch_out_sqrt_w = nullptr;
        }
        cb_ctx.phase = CalCallbackContext::PHASE_OFF;
#ifdef GGML_USE_CUDA
        if (cb_ctx.use_cuda && cb_ctx.cuda_ctx && cb_ctx.cuda_ctx->is_ready()) {
            bool nonfinite = false;
            uint64_t gate_nf = 0, diag_bad = 0;
            if (!cb_ctx.cuda_ctx->flush_gpu_acc(/*release=*/true, &nonfinite, &gate_nf, &diag_bad) || nonfinite) {
                hstore.close_files();
                llama_free(lctx_h);
                stager.release();
                llama_model_free(model);
                sum.error_msg = nonfinite
                    ? "non-finite Hessian value detected on GPU in stream HEAD pass"
                    : "GPU accumulator flush failed in stream HEAD pass";
                return sum;
            }
            if (diag_bad > 0) {
                fprintf(stderr, "[llama-amp-cal] WARN: skipped %llu non-finite dense diag-only row(s) on GPU in stream HEAD pass\n",
                        (unsigned long long) diag_bad);
            }
            cb_ctx.gpu_acc_dirty_groups = false;
        }
#endif
        hstore.close_files();
        llama_free(lctx_h);
        if (ckpt_on) {
            const auto hp = stream_layer_ckpt_path(ckpt_dir, n_layer, n_layer);
            if (!save_stream_layer_ckpt(hp, n_layer, layer_gids[(size_t) n_layer], cb_ctx, nullptr, &err)) {
                stager.release();
                llama_model_free(model);
                sum.error_msg = err;
                return sum;
            }
            man.head_done = 1u;
            if (!save_stream_manifest(manifest_path, man, &err)) {
                stager.release();
                llama_model_free(model);
                sum.error_msg = err;
                return sum;
            }
            ++sum.n_ckpts_written;
        }
        printf("[llama-amp-cal] STREAM HEAD (output_norm+output) done in %.2f s (gpu_w=%.2f GiB h2d=%.2f s)\n",
               std::chrono::duration<double>(std::chrono::steady_clock::now() - t_h0).count(),
               (double) stager.bytes_staged / 1073741824.0, stager.h2d_sec);
        fflush(stdout);
    }

    // Done with model and hidden-state temp buffers before assembly!
    hstore.remove_disk_files();
    llama_model_free(model);
    model = nullptr;

    // Assemble final .ampcal by loading one layer checkpoint at a time (keeps peak RAM < 1 layer!).
    meta.n_tokens_cal = total_toks;
    meta.n_chunks     = (uint32_t) plan.size();
    AmpCalWriter writer;
    std::string io_err;
    if (!writer.open(opts.out_path, meta, &io_err)) {
        sum.error_msg = "failed opening output .ampcal: " + io_err;
        return sum;
    }

    std::unordered_map<std::string, AmpRoutedStat> routed_stats;
    int32_t cached_bucket = -2;
    std::vector<LoadedStreamGroup> cached_groups;
    GateLayerAcc cached_gate;
    bool cached_has_gate = false;
    uint32_t n_groups_written = 0;

    for (uint32_t gid = 0; gid < max_gid; ++gid) {
        if (cb_ctx.groups[gid].kind == AMP_HESS_NONE) continue;
        const int32_t bucket = gid_owner_bucket[gid];
        if (bucket != cached_bucket) {
            if (ckpt_on) {
                const auto p = stream_layer_ckpt_path(ckpt_dir, bucket, n_layer);
                if (!load_stream_layer_ckpt(p, bucket, cached_groups, cached_gate, cached_has_gate, &io_err)) {
                    sum.error_msg = "assembly failed loading checkpoint: " + io_err;
                    return sum;
                }
            } else {
                // --no-ckpt mode only keeps head in memory; streaming always writes layer ckpt unless explicitly disabled.
                sum.error_msg = "--stream-layers requires checkpointing enabled (drop --no-ckpt)";
                return sum;
            }
            cached_bucket = bucket;
        }
        bool found = false;
        for (const auto & lg : cached_groups) {
            if (lg.state.group_id != gid) continue;
            found = true;
            if (!stream_normalize_and_write_group(writer, lg, weighting_active, cached_has_gate ? &cached_gate : nullptr, &io_err)) {
                sum.error_msg = "failed writing group " + std::to_string(gid) + ": " + io_err;
                return sum;
            }
            ++n_groups_written;
            if (lg.state.n_experts > 1) {
                AmpRoutedStat st;
                st.has_group = true;
                st.n_experts = lg.state.n_experts;
                for (uint64_t c : lg.state.expert_counts) st.raw_total += c;
                st.expected_events = (routed_topk > 0) ? (double) routed_topk * (double) total_toks : 0.0;
                if (cached_has_gate) {
                    st.has_gate    = true;
                    st.gate_events = cached_gate.events;
                    for (double v : cached_gate.sum) st.gate_sum += v;
                }
                for (const auto & tr : meta.topology.tensors) {
                    if (tr.hess_group_id == gid && tr.name.find("_exps") != std::string::npos && tr.ne[2] > 1) {
                        routed_stats[tr.name] = st;
                    }
                }
            }
            break;
        }
        if (!found) {
            sum.error_msg = "missing group " + std::to_string(gid) + " in layer checkpoint " + std::to_string(bucket);
            return sum;
        }
    }

    // Check routed-expert coverage before finalizing.
    {
        std::string cerr;
        size_t n_mtp = 0;
        if (!amp_check_routed_coverage(routed_expected, routed_stats, -1, -1, true, &cerr, &n_mtp)) {
            if (!opts.allow_incomplete_routed_cal) {
                sum.error_msg = "stream routed-expert coverage check failed:\n" + cerr;
                return sum;
            }
            meta.degraded = true;
        }
    }

    if (!writer.finalize(meta, &io_err)) {
        sum.error_msg = "failed finalizing output .ampcal: " + io_err;
        return sum;
    }

    if (!opts.ckpt_keep) {
        std::error_code ec;
        std::filesystem::remove_all(ckpt_dir, ec);
    }

    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double cal_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_cal0).count();
    sum.ok                    = true;
    sum.tokens_processed      = total_toks;
    sum.deep_tokens_processed = deep_toks;
    sum.ub_used               = chunk_sz;
    sum.ngl_used              = gpu_dev ? n_layer : 0;
    sum.cal_tokens_per_sec    = cal_sec > 0.0 ? (double) total_toks / cal_sec : 0.0;
    sum.n_tensors             = (uint32_t) meta.topology.tensors.size();
    sum.n_hess_groups         = n_groups_written;
    sum.n_pis_groups          = (uint32_t) meta.topology.pis_groups.size();
    sum.n_swiglu_trips        = (uint32_t) meta.topology.swiglu_triplets.size();
    sum.n_head_folds          = (uint32_t) meta.topology.head_norm_folds.size();
    sum.elapsed_sec           = elapsed;
    return sum;
}
