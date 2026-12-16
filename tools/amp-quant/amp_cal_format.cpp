#include "amp_cal_format.h"
#include "amp_portability.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace fs = std::filesystem;

namespace amp {

namespace {

static constexpr uint64_t AMPCAL_HEADER_SIZE = 96u;

struct FileHeaderRaw {
    char     magic[8];
    uint32_t version;
    uint32_t endian_magic; // AMPCAL_ENDIAN_LE (little-endian contract)
    uint64_t meta_off;
    uint64_t meta_size;
    uint64_t toc_off;
    uint64_t toc_size;
    uint64_t toc_count;
    uint8_t  meta_toc_sha256[32]; // SHA-256 over [meta_off .. meta_off+meta_size) || [toc_off .. toc_off+toc_size)
    uint64_t reserved;
};
static_assert(sizeof(FileHeaderRaw) == AMPCAL_HEADER_SIZE, "FileHeaderRaw size mismatch");

template <typename T>
static bool write_pod(std::ostream & os, const T & v) {
    os.write(reinterpret_cast<const char *>(&v), (std::streamsize) sizeof(T));
    return os.good();
}

template <typename T>
static bool read_pod(std::istream & is, T & v) {
    is.read(reinterpret_cast<char *>(&v), (std::streamsize) sizeof(T));
    return (size_t) is.gcount() == sizeof(T);
}

static bool write_str(std::ostream & os, const std::string & s) {
    const uint32_t len = (uint32_t) s.size();
    if (!write_pod(os, len)) return false;
    if (len > 0) {
        os.write(s.data(), (std::streamsize) len);
    }
    return os.good();
}

static bool read_str(std::istream & is, std::string & s, uint32_t max_len = 65536u) {
    uint32_t len = 0;
    if (!read_pod(is, len) || len > max_len) return false;
    s.resize(len);
    if (len > 0) {
        is.read(s.data(), (std::streamsize) len);
        if ((size_t) is.gcount() != len) return false;
    }
    return true;
}

static bool compute_triu_len_checked(int64_t K, size_t & n_tri_out) {
    if (K <= 0 || K > AMPCAL_MAX_K) return false;
    const uint64_t ku = (uint64_t) K;
    const uint64_t tri = (ku % 2u == 0u) ? ((ku / 2u) * (ku + 1u)) : (ku * ((ku + 1u) / 2u));
    if (tri > (uint64_t) std::numeric_limits<size_t>::max()) return false;
    n_tri_out = (size_t) tri;
    return true;
}

static bool write_metadata_blob(std::ostream & os, const AmpCalMetadata & m) {
    os.write(reinterpret_cast<const char *>(m.model_sha256.data()), 32);
    if (!write_pod(os, m.model_file_size)) return false;
    if (!write_str(os, m.arch)) return false;
    if (!write_pod(os, m.n_tokens_cal)) return false;
    if (!write_pod(os, m.n_chunks)) return false;
    if (!write_pod(os, m.n_layers)) return false;

    const uint32_t n_tensors = (uint32_t) m.topology.tensors.size();
    if (!write_pod(os, n_tensors)) return false;
    for (const auto & t : m.topology.tensors) {
        if (!write_str(os, t.name)) return false;
        for (int d = 0; d < 4; ++d) {
            if (!write_pod(os, t.ne[d])) return false;
        }
        if (!write_pod(os, t.ggml_type)) return false;
        if (!write_pod(os, t.layer_idx)) return false;
        if (!write_pod(os, t.hess_group_id)) return false;
        if (!write_pod(os, t.role_flags)) return false;
        if (!write_pod(os, t.is_moe_3d)) return false;
    }

    const uint32_t n_pis = (uint32_t) m.topology.pis_groups.size();
    if (!write_pod(os, n_pis)) return false;
    for (const auto & g : m.topology.pis_groups) {
        if (!write_str(os, g.norm_name)) return false;
        if (!write_pod(os, g.K)) return false;
        const uint32_t nc = (uint32_t) g.consumer_names.size();
        if (!write_pod(os, nc)) return false;
        for (const auto & cn : g.consumer_names) {
            if (!write_str(os, cn)) return false;
        }
    }

    const uint32_t n_sw = (uint32_t) m.topology.swiglu_triplets.size();
    if (!write_pod(os, n_sw)) return false;
    for (const auto & s : m.topology.swiglu_triplets) {
        if (!write_str(os, s.gate_name)) return false;
        if (!write_str(os, s.up_name)) return false;
        if (!write_str(os, s.down_name)) return false;
        if (!write_pod(os, s.up_has_bias)) return false;
        if (!write_pod(os, s.is_moe_3d)) return false;
    }

    const uint32_t n_hn = (uint32_t) m.topology.head_norm_folds.size();
    if (!write_pod(os, n_hn)) return false;
    for (const auto & h : m.topology.head_norm_folds) {
        if (!write_str(os, h.norm_name)) return false;
        if (!write_str(os, h.consumer_name)) return false;
        if (!write_pod(os, h.head_dim)) return false;
    }

    const uint32_t n_pr = (uint32_t) m.probes.size();
    if (!write_pod(os, n_pr)) return false;
    for (const auto & p : m.probes) {
        if (!write_str(os, p.tensor_name)) return false;
        if (!write_pod(os, p.probe_rel_mse)) return false;
        if (!write_pod(os, p.delta_kld)) return false;
        if (!write_pod(os, p.probe_tokens)) return false;
        if (!write_pod(os, p.layer_idx)) return false;
        if (!write_pod(os, p.is_measured)) return false;
    }

    return os.good();
}

static bool read_metadata_blob(std::istream & is, AmpCalMetadata & m) {
    is.read(reinterpret_cast<char *>(m.model_sha256.data()), 32);
    if (is.gcount() != 32) return false;
    if (!read_pod(is, m.model_file_size)) return false;
    if (!read_str(is, m.arch)) return false;
    if (!read_pod(is, m.n_tokens_cal)) return false;
    if (!read_pod(is, m.n_chunks)) return false;
    if (!read_pod(is, m.n_layers)) return false;

    uint32_t n_tensors = 0;
    if (!read_pod(is, n_tensors) || n_tensors > 1000000u) return false;
    m.topology.tensors.resize(n_tensors);
    for (auto & t : m.topology.tensors) {
        if (!read_str(is, t.name)) return false;
        for (int d = 0; d < 4; ++d) {
            if (!read_pod(is, t.ne[d])) return false;
        }
        if (!read_pod(is, t.ggml_type)) return false;
        if (!read_pod(is, t.layer_idx)) return false;
        if (!read_pod(is, t.hess_group_id)) return false;
        if (!read_pod(is, t.role_flags)) return false;
        if (!read_pod(is, t.is_moe_3d)) return false;
    }

    uint32_t n_pis = 0;
    if (!read_pod(is, n_pis) || n_pis > 100000u) return false;
    m.topology.pis_groups.resize(n_pis);
    for (auto & g : m.topology.pis_groups) {
        if (!read_str(is, g.norm_name)) return false;
        if (!read_pod(is, g.K)) return false;
        uint32_t nc = 0;
        if (!read_pod(is, nc) || nc > 1000u) return false;
        g.consumer_names.resize(nc);
        for (auto & cn : g.consumer_names) {
            if (!read_str(is, cn)) return false;
        }
    }

    uint32_t n_sw = 0;
    if (!read_pod(is, n_sw) || n_sw > 100000u) return false;
    m.topology.swiglu_triplets.resize(n_sw);
    for (auto & s : m.topology.swiglu_triplets) {
        if (!read_str(is, s.gate_name)) return false;
        if (!read_str(is, s.up_name)) return false;
        if (!read_str(is, s.down_name)) return false;
        if (!read_pod(is, s.up_has_bias)) return false;
        if (!read_pod(is, s.is_moe_3d)) return false;
    }

    uint32_t n_hn = 0;
    if (!read_pod(is, n_hn) || n_hn > 100000u) return false;
    m.topology.head_norm_folds.resize(n_hn);
    for (auto & h : m.topology.head_norm_folds) {
        if (!read_str(is, h.norm_name)) return false;
        if (!read_str(is, h.consumer_name)) return false;
        if (!read_pod(is, h.head_dim)) return false;
    }

    uint32_t n_pr = 0;
    if (!read_pod(is, n_pr) || n_pr > 1000000u) return false;
    m.probes.resize(n_pr);
    for (auto & p : m.probes) {
        if (!read_str(is, p.tensor_name)) return false;
        if (!read_pod(is, p.probe_rel_mse)) return false;
        if (!read_pod(is, p.delta_kld)) return false;
        if (!read_pod(is, p.probe_tokens)) return false;
        if (!read_pod(is, p.layer_idx)) return false;
        if (!read_pod(is, p.is_measured)) return false;
    }

    return true;
}

static bool has_substr(const std::string & s, const char * sub) {
    return s.find(sub) != std::string::npos;
}

static bool has_suffix(const std::string & s, const char * suf) {
    const size_t sl = std::strlen(suf);
    return s.size() >= sl && s.compare(s.size() - sl, sl, suf) == 0;
}

} // namespace

int32_t amp_parse_layer_idx(const std::string & name) {
    if (name.rfind("blk.", 0) != 0) return -1;
    size_t pos = 4;
    int32_t val = 0;
    bool any = false;
    while (pos < name.size() && std::isdigit((unsigned char) name[pos])) {
        val = val * 10 + (name[pos] - '0');
        any = true;
        ++pos;
    }
    if (!any || pos >= name.size() || name[pos] != '.') return -1;
    return val;
}

uint32_t amp_classify_tensor_role(const std::string & name, int64_t ne0, int64_t ne1, int64_t ne2) {
    uint32_t r = AMP_ROLE_NONE;
    if (name == "output.weight" || has_substr(name, "shared_head_head.weight") || has_substr(name, "lm_head")) {
        r |= AMP_ROLE_OUTPUT;
    }
    if (name == "token_embd.weight" || has_suffix(name, "embd.weight") || has_substr(name, "per_layer_tok_embd")) {
        r |= AMP_ROLE_EMBED;
    }
    if (has_substr(name, "nextn.") || has_substr(name, ".mtp.")) {
        r |= AMP_ROLE_MTP;
    }
    if (ne2 > 1 && has_substr(name, "_exps")) {
        r |= AMP_ROLE_MOE_EXPERT;
    }
    if (has_substr(name, "ffn_gate_inp") || has_substr(name, "router")) {
        r |= AMP_ROLE_MOE_ROUTER | AMP_ROLE_STRUCTURAL;
    }
    if (has_substr(name, "_shexp")) {
        r |= AMP_ROLE_SHARED_EXP;
    }
    if (has_substr(name, "hc_") || has_substr(name, "index_") || has_substr(name, "indexer_") ||
        has_substr(name, "ple_") || has_substr(name, "ssm_beta") || has_substr(name, "ssm_alpha") ||
        has_substr(name, "ssm_ba") || has_substr(name, "ssm_conv") || has_substr(name, "conv_proj") ||
        has_substr(name, "attn_sink") || has_substr(name, "attn_rel") || has_substr(name, "res_query") ||
        has_substr(name, "loop_msg")) {
        r |= AMP_ROLE_STRUCTURAL;
    }
    if (has_substr(name, "attn_")) {
        r |= AMP_ROLE_ATTN;
    }
    if (has_substr(name, "ffn_")) {
        r |= AMP_ROLE_FFN;
    }
    if (has_substr(name, "ssm_")) {
        r |= AMP_ROLE_SSM_GDN;
    }
    const int64_t total_elems = ne0 * std::max<int64_t>(1, ne1) * std::max<int64_t>(1, ne2);
    if (total_elems > 0 && total_elems < 2000000LL && !(r & AMP_ROLE_OUTPUT) && !(r & AMP_ROLE_EMBED)) {
        r |= AMP_ROLE_STRUCTURAL;
    }
    return r;
}

AmpCalWriter::~AmpCalWriter() {
    if (fp_) {
        auto * ofs = reinterpret_cast<std::ofstream *>(fp_);
        ofs->close();
        delete ofs;
        fp_ = nullptr;
        if (!finalized_ && !tmp_path_.empty()) {
            std::error_code ec;
            fs::remove(tmp_path_, ec);
        }
    }
}

bool AmpCalWriter::open(const std::string & out_path, const AmpCalMetadata & meta_init, std::string * err) {
    (void) meta_init;
    final_path_ = out_path;
    tmp_path_   = make_unique_tmp_path(fs::path(out_path)).string();
    toc_.clear();
    finalized_ = false;

    std::error_code ec;
    const fs::path p(tmp_path_);
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path(), ec);
    }

    auto * ofs = new std::ofstream(p, std::ios::binary | std::ios::trunc);
    if (!ofs->is_open()) {
        delete ofs;
        if (err) *err = "failed to open '" + tmp_path_ + "' for writing";
        return false;
    }

    FileHeaderRaw hdr{};
    std::memcpy(hdr.magic, AMPCAL_MAGIC, 8);
    hdr.version      = AMPCAL_VERSION;
    hdr.endian_magic = AMPCAL_ENDIAN_LE;
    if (!write_pod(*ofs, hdr)) {
        ofs->close();
        delete ofs;
        fs::remove(p, ec);
        if (err) *err = "failed to write AMPCAL header placeholder";
        return false;
    }
    fp_ = ofs;
    return true;
}

bool AmpCalWriter::write_hess_group(const AmpHessGroupData & g, std::string * err) {
    if (!fp_) {
        if (err) *err = "AmpCalWriter not open";
        return false;
    }
    auto * ofs = reinterpret_cast<std::ofstream *>(fp_);
    const uint64_t start_off = (uint64_t) ofs->tellp();

    size_t n_tri = 0;
    if (!compute_triu_len_checked(g.K, n_tri) || g.n_experts <= 0 || g.n_experts > AMPCAL_MAX_EXPS) {
        if (err) *err = "invalid Hessian group dimensions for '" + g.rep_name + "'";
        return false;
    }

    // Hash the exact serialized group bytes incrementally into group_sha256.
    Sha256 sha;
    auto write_and_hash = [&](const void * ptr, size_t nbytes) -> bool {
        if (nbytes == 0) return true;
        sha.update(ptr, nbytes);
        ofs->write(reinterpret_cast<const char *>(ptr), (std::streamsize) nbytes);
        return ofs->good();
    };
    auto write_pod_h = [&](const auto & v) -> bool {
        return write_and_hash(&v, sizeof(v));
    };
    auto write_str_h = [&](const std::string & s) -> bool {
        const uint32_t len = (uint32_t) s.size();
        if (!write_pod_h(len)) return false;
        return write_and_hash(s.data(), len);
    };

    const uint32_t kind_u32 = (uint32_t) g.kind;
    if (!write_pod_h(g.group_id) ||
        !write_str_h(g.rep_name) ||
        !write_pod_h(g.K) ||
        !write_pod_h(g.n_experts) ||
        !write_pod_h(kind_u32) ||
        !write_pod_h(g.shared_ntok)) {
        if (err) *err = "failed writing Hessian group header";
        return false;
    }

    if (g.kind == AMP_HESS_FULL_TRIU) {
        if (g.shared_triu_f32.size() != n_tri || g.diag_f64.size() != (size_t) g.K) {
            if (err) *err = "size mismatch in FULL_TRIU group '" + g.rep_name + "'";
            return false;
        }
        if (!write_and_hash(g.shared_triu_f32.data(), n_tri * sizeof(float)) ||
            !write_and_hash(g.diag_f64.data(), (size_t) g.K * sizeof(double))) {
            if (err) *err = "I/O error writing FULL_TRIU group '" + g.rep_name + "'";
            return false;
        }
    } else if (g.kind == AMP_HESS_MOE_SHARED_PLUS_DIAG) {
        size_t n_ed = 0;
        if (!safe_mul_size((size_t) g.n_experts, (size_t) g.K, n_ed) ||
            g.shared_triu_f32.size() != n_tri || g.diag_f64.size() != n_ed || g.expert_counts.size() != (size_t) g.n_experts) {
            if (err) *err = "size mismatch in MOE_SHARED_PLUS_DIAG group '" + g.rep_name + "'";
            return false;
        }
        if (!write_and_hash(g.shared_triu_f32.data(), n_tri * sizeof(float)) ||
            !write_and_hash(g.diag_f64.data(), n_ed * sizeof(double)) ||
            !write_and_hash(g.expert_counts.data(), (size_t) g.n_experts * sizeof(uint64_t))) {
            if (err) *err = "I/O error writing MOE_SHARED_PLUS_DIAG group '" + g.rep_name + "'";
            return false;
        }
    } else if (g.kind == AMP_HESS_MOE_PER_EXPERT_FULL) {
        size_t n_et = 0;
        if (!safe_mul_size((size_t) g.n_experts, n_tri, n_et) ||
            g.shared_triu_f32.size() != n_tri || g.expert_triu_f32.size() != n_et || g.expert_counts.size() != (size_t) g.n_experts) {
            if (err) *err = "size mismatch in MOE_PER_EXPERT_FULL group '" + g.rep_name + "'";
            return false;
        }
        if (!write_and_hash(g.shared_triu_f32.data(), n_tri * sizeof(float)) ||
            !write_and_hash(g.expert_triu_f32.data(), n_et * sizeof(float)) ||
            !write_and_hash(g.expert_counts.data(), (size_t) g.n_experts * sizeof(uint64_t))) {
            if (err) *err = "I/O error writing MOE_PER_EXPERT_FULL group '" + g.rep_name + "'";
            return false;
        }
    } else if (g.kind == AMP_HESS_DIAG_ONLY) {
        size_t n_ed = 0;
        if (!safe_mul_size((size_t) g.n_experts, (size_t) g.K, n_ed) ||
            g.diag_f64.size() != n_ed || g.expert_counts.size() != (size_t) g.n_experts) {
            if (err) *err = "size mismatch in DIAG_ONLY group '" + g.rep_name + "'";
            return false;
        }
        if (!write_and_hash(g.diag_f64.data(), n_ed * sizeof(double)) ||
            !write_and_hash(g.expert_counts.data(), (size_t) g.n_experts * sizeof(uint64_t))) {
            if (err) *err = "I/O error writing DIAG_ONLY group '" + g.rep_name + "'";
            return false;
        }
    } else {
        if (err) *err = "unsupported AmpHessKind in write_hess_group";
        return false;
    }

    const uint64_t end_off = (uint64_t) ofs->tellp();
    AmpHessTocEntry te;
    te.group_id     = g.group_id;
    te.rep_name     = g.rep_name;
    te.K            = g.K;
    te.n_experts    = g.n_experts;
    te.kind         = g.kind;
    te.file_off     = start_off;
    te.byte_size    = end_off - start_off;
    te.group_sha256 = sha.finish();
    toc_.push_back(std::move(te));
    return true;
}

bool AmpCalWriter::finalize(const AmpCalMetadata & meta_final, std::string * err) {
    if (!fp_) {
        if (err) *err = "AmpCalWriter not open";
        return false;
    }
    auto * ofs = reinterpret_cast<std::ofstream *>(fp_);

    std::ostringstream meta_ss(std::ios::binary);
    if (!write_metadata_blob(meta_ss, meta_final)) {
        if (err) *err = "failed serializing metadata section";
        return false;
    }
    const std::string meta_bytes = meta_ss.str();

    std::ostringstream toc_ss(std::ios::binary);
    for (const auto & te : toc_) {
        if (!write_pod(toc_ss, te.group_id) ||
            !write_str(toc_ss, te.rep_name) ||
            !write_pod(toc_ss, te.K) ||
            !write_pod(toc_ss, te.n_experts) ||
            !write_pod(toc_ss, (uint32_t) te.kind) ||
            !write_pod(toc_ss, te.file_off) ||
            !write_pod(toc_ss, te.byte_size)) {
            if (err) *err = "failed serializing TOC section";
            return false;
        }
        toc_ss.write(reinterpret_cast<const char *>(te.group_sha256.data()), 32);
    }
    const std::string toc_bytes = toc_ss.str();

    Sha256 mt_sha;
    mt_sha.update(meta_bytes.data(), meta_bytes.size());
    mt_sha.update(toc_bytes.data(), toc_bytes.size());
    const auto mt_digest = mt_sha.finish();

    const uint64_t meta_off = (uint64_t) ofs->tellp();
    ofs->write(meta_bytes.data(), (std::streamsize) meta_bytes.size());
    const uint64_t toc_off = (uint64_t) ofs->tellp();
    ofs->write(toc_bytes.data(), (std::streamsize) toc_bytes.size());
    if (!ofs->good()) {
        if (err) *err = "failed writing metadata/TOC sections";
        return false;
    }

    FileHeaderRaw hdr{};
    std::memcpy(hdr.magic, AMPCAL_MAGIC, 8);
    hdr.version      = AMPCAL_VERSION;
    hdr.endian_magic = AMPCAL_ENDIAN_LE;
    hdr.meta_off     = meta_off;
    hdr.meta_size    = (uint64_t) meta_bytes.size();
    hdr.toc_off      = toc_off;
    hdr.toc_size     = (uint64_t) toc_bytes.size();
    hdr.toc_count    = (uint64_t) toc_.size();
    std::memcpy(hdr.meta_toc_sha256, mt_digest.data(), 32);

    ofs->seekp(0, std::ios::beg);
    if (!write_pod(*ofs, hdr)) {
        if (err) *err = "failed backpatching AMPCAL header";
        return false;
    }
    ofs->flush();
    const bool ok = ofs->good();
    ofs->close();
    delete ofs;
    fp_ = nullptr;

    if (!ok) {
        std::error_code ec;
        fs::remove(tmp_path_, ec);
        if (err) *err = "flush failed on '" + tmp_path_ + "'";
        return false;
    }

    if (!atomic_replace_file(fs::path(tmp_path_), fs::path(final_path_), err)) {
        std::error_code ec;
        fs::remove(tmp_path_, ec);
        return false;
    }
    finalized_ = true;
    return true;
}

AmpCalReader::~AmpCalReader() {
    close();
}

void AmpCalReader::close() {
    path_.clear();
    file_size_ = 0;
    meta_ = AmpCalMetadata{};
    tensor_to_group_.clear();
    group_to_toc_idx_.clear();
}

bool AmpCalReader::open(const std::string & path, std::string * err) {
    close();
    std::error_code ec;
    const uint64_t fsz = (uint64_t) fs::file_size(fs::path(path), ec);
    if (ec || fsz < AMPCAL_HEADER_SIZE) {
        if (err) *err = "cannot stat or truncated AMPCAL file '" + path + "'";
        return false;
    }

    std::ifstream ifs(fs::path(path), std::ios::binary);
    if (!ifs) {
        if (err) *err = "cannot open AMPCAL file '" + path + "'";
        return false;
    }

    FileHeaderRaw hdr{};
    if (!read_pod(ifs, hdr)) {
        if (err) *err = "truncated AMPCAL header in '" + path + "'";
        return false;
    }
    if (std::memcmp(hdr.magic, AMPCAL_MAGIC, 8) != 0) {
        if (err) *err = "invalid AMPCAL magic in '" + path + "'";
        return false;
    }
    if (hdr.version != AMPCAL_VERSION) {
        if (err) *err = "unsupported AMPCAL version " + std::to_string(hdr.version);
        return false;
    }
    if (hdr.endian_magic != AMPCAL_ENDIAN_LE) {
        if (err) *err = "incompatible AMPCAL byte order";
        return false;
    }
    // Strict file-bounds validation before allocating a single byte!
    if (hdr.meta_off < AMPCAL_HEADER_SIZE || hdr.meta_off > fsz ||
        hdr.meta_size > fsz - hdr.meta_off || hdr.meta_size > (512ULL << 20) ||
        hdr.toc_off < AMPCAL_HEADER_SIZE || hdr.toc_off > fsz ||
        hdr.toc_size > fsz - hdr.toc_off || hdr.toc_size > (512ULL << 20) ||
        hdr.toc_count > AMPCAL_MAX_GROUPS) {
        if (err) *err = "corrupt AMPCAL header bounds or excessive section sizes";
        return false;
    }

    // Read meta & TOC blobs and verify cryptographic SHA-256 before parsing!
    std::string meta_bytes((size_t) hdr.meta_size, '\0');
    ifs.seekg((std::streamoff) hdr.meta_off, std::ios::beg);
    ifs.read(meta_bytes.data(), (std::streamsize) hdr.meta_size);
    if ((uint64_t) ifs.gcount() != hdr.meta_size) {
        if (err) *err = "short read on AMPCAL metadata";
        return false;
    }

    std::string toc_bytes((size_t) hdr.toc_size, '\0');
    ifs.seekg((std::streamoff) hdr.toc_off, std::ios::beg);
    ifs.read(toc_bytes.data(), (std::streamsize) hdr.toc_size);
    if ((uint64_t) ifs.gcount() != hdr.toc_size) {
        if (err) *err = "short read on AMPCAL TOC";
        return false;
    }

    Sha256 mt_sha;
    mt_sha.update(meta_bytes.data(), meta_bytes.size());
    mt_sha.update(toc_bytes.data(), toc_bytes.size());
    const auto got_mt = mt_sha.finish();
    if (std::memcmp(got_mt.data(), hdr.meta_toc_sha256, 32) != 0) {
        if (err) *err = "AMPCAL metadata/TOC SHA-256 checksum mismatch (file corrupted)";
        return false;
    }
    meta_toc_sha256_ = got_mt;

    std::istringstream meta_is(meta_bytes, std::ios::binary);
    if (!read_metadata_blob(meta_is, meta_) || meta_is.peek() != std::char_traits<char>::eof()) {
        if (err) *err = "failed parsing AMPCAL metadata blob (or trailing bytes)";
        return false;
    }

    std::istringstream toc_is(toc_bytes, std::ios::binary);
    meta_.hess_toc.resize((size_t) hdr.toc_count);
    for (uint64_t i = 0; i < hdr.toc_count; ++i) {
        auto & te = meta_.hess_toc[(size_t) i];
        uint32_t kind_u32 = 0;
        if (!read_pod(toc_is, te.group_id) ||
            !read_str(toc_is, te.rep_name) ||
            !read_pod(toc_is, te.K) ||
            !read_pod(toc_is, te.n_experts) ||
            !read_pod(toc_is, kind_u32) ||
            !read_pod(toc_is, te.file_off) ||
            !read_pod(toc_is, te.byte_size)) {
            if (err) *err = "failed parsing AMPCAL TOC entry " + std::to_string(i);
            return false;
        }
        toc_is.read(reinterpret_cast<char *>(te.group_sha256.data()), 32);
        if (toc_is.gcount() != 32) {
            if (err) *err = "truncated SHA-256 in AMPCAL TOC entry " + std::to_string(i);
            return false;
        }
        te.kind = (AmpHessKind) kind_u32;
        if (te.K <= 0 || te.K > AMPCAL_MAX_K || te.n_experts <= 0 || te.n_experts > AMPCAL_MAX_EXPS ||
            te.file_off < AMPCAL_HEADER_SIZE || te.file_off > fsz || te.byte_size > fsz - te.file_off) {
            if (err) *err = "invalid bounds in AMPCAL TOC entry " + std::to_string(i);
            return false;
        }
        if (group_to_toc_idx_.count(te.group_id)) {
            if (err) *err = "duplicate group_id " + std::to_string(te.group_id) + " in AMPCAL TOC";
            return false;
        }
        group_to_toc_idx_[te.group_id] = (size_t) i;
    }
    if (toc_is.peek() != std::char_traits<char>::eof()) {
        if (err) *err = "unexpected trailing bytes in AMPCAL TOC";
        return false;
    }

    for (const auto & tr : meta_.topology.tensors) {
        if (tr.hess_group_id != UINT32_MAX) {
            tensor_to_group_[tr.name] = tr.hess_group_id;
        }
    }

    path_      = path;
    file_size_ = fsz;
    return true;
}

uint32_t AmpCalReader::find_group_for_tensor(const std::string & tensor_name) const {
    auto it = tensor_to_group_.find(tensor_name);
    if (it != tensor_to_group_.end()) return it->second;
    return UINT32_MAX;
}

bool AmpCalReader::load_hess_group(uint32_t group_id, AmpHessGroupData & out, std::string * err) const {
    auto it = group_to_toc_idx_.find(group_id);
    if (it == group_to_toc_idx_.end()) {
        if (err) *err = "Hessian group_id " + std::to_string(group_id) + " not found in TOC";
        return false;
    }
    const auto & te = meta_.hess_toc[it->second];
    if (te.file_off > file_size_ || te.byte_size > file_size_ - te.file_off) {
        if (err) *err = "Hessian group TOC range exceeds file size";
        return false;
    }

    std::ifstream ifs(fs::path(path_), std::ios::binary);
    if (!ifs) {
        if (err) *err = "cannot open '" + path_ + "' to read Hessian group";
        return false;
    }
    ifs.seekg((std::streamoff) te.file_off, std::ios::beg);
    if (!ifs) {
        if (err) *err = "seek failed reading Hessian group " + std::to_string(group_id);
        return false;
    }

    // Stream-read and hash the group payload so we catch any bitflip or truncation before trusting a single float.
    Sha256 sha;
    uint64_t bytes_read = 0;
    auto read_and_hash = [&](void * dst, size_t nbytes) -> bool {
        if (nbytes == 0) return true;
        if (bytes_read > te.byte_size || (uint64_t) nbytes > te.byte_size - bytes_read) return false;
        ifs.read(reinterpret_cast<char *>(dst), (std::streamsize) nbytes);
        if ((size_t) ifs.gcount() != nbytes) return false;
        sha.update(dst, nbytes);
        bytes_read += (uint64_t) nbytes;
        return true;
    };
    auto read_pod_h = [&](auto & v) -> bool {
        return read_and_hash(&v, sizeof(v));
    };
    auto read_str_h = [&](std::string & s, uint32_t max_len = 65536u) -> bool {
        uint32_t len = 0;
        if (!read_pod_h(len) || len > max_len) return false;
        s.resize(len);
        return read_and_hash(s.data(), len);
    };

    out = AmpHessGroupData{};
    uint32_t kind_u32 = 0;
    if (!read_pod_h(out.group_id) ||
        !read_str_h(out.rep_name) ||
        !read_pod_h(out.K) ||
        !read_pod_h(out.n_experts) ||
        !read_pod_h(kind_u32) ||
        !read_pod_h(out.shared_ntok)) {
        if (err) *err = "failed reading Hessian group header";
        return false;
    }
    out.kind = (AmpHessKind) kind_u32;

    // Cross-check group header against verified TOC entry!
    if (out.group_id != te.group_id || out.K != te.K || out.n_experts != te.n_experts || out.kind != te.kind) {
        if (err) *err = "Hessian group header disagrees with TOC metadata";
        return false;
    }

    size_t n_tri = 0;
    if (!compute_triu_len_checked(out.K, n_tri)) {
        if (err) *err = "invalid K in Hessian group";
        return false;
    }

    const uint64_t rem_bytes = (te.byte_size >= bytes_read) ? (te.byte_size - bytes_read) : 0u;

    if (out.kind == AMP_HESS_FULL_TRIU) {
        size_t tri_b = 0, d_b = 0;
        if (!safe_mul_size(n_tri, sizeof(float), tri_b) || !safe_mul_size((size_t) out.K, sizeof(double), d_b) ||
            (uint64_t) tri_b > rem_bytes || (uint64_t) d_b != rem_bytes - (uint64_t) tri_b) {
            if (err) *err = "size mismatch/overflow sizing FULL_TRIU group vs TOC";
            return false;
        }
        out.shared_triu_f32.resize(n_tri);
        out.diag_f64.resize((size_t) out.K);
        if (!read_and_hash(out.shared_triu_f32.data(), tri_b) || !read_and_hash(out.diag_f64.data(), d_b)) {
            if (err) *err = "short read on FULL_TRIU group";
            return false;
        }
    } else if (out.kind == AMP_HESS_MOE_SHARED_PLUS_DIAG) {
        size_t n_ed = 0, tri_b = 0, d_b = 0, c_b = 0;
        if (!safe_mul_size((size_t) out.n_experts, (size_t) out.K, n_ed) ||
            !safe_mul_size(n_tri, sizeof(float), tri_b) ||
            !safe_mul_size(n_ed, sizeof(double), d_b) ||
            !safe_mul_size((size_t) out.n_experts, sizeof(uint64_t), c_b) ||
            (uint64_t) tri_b > rem_bytes ||
            (uint64_t) d_b > rem_bytes - (uint64_t) tri_b ||
            (uint64_t) c_b != rem_bytes - (uint64_t) tri_b - (uint64_t) d_b) {
            if (err) *err = "size mismatch/overflow sizing MOE_SHARED_PLUS_DIAG group vs TOC";
            return false;
        }
        out.shared_triu_f32.resize(n_tri);
        out.diag_f64.resize(n_ed);
        out.expert_counts.resize((size_t) out.n_experts);
        if (!read_and_hash(out.shared_triu_f32.data(), tri_b) ||
            !read_and_hash(out.diag_f64.data(), d_b) ||
            !read_and_hash(out.expert_counts.data(), c_b)) {
            if (err) *err = "short read on MOE_SHARED_PLUS_DIAG group";
            return false;
        }
    } else if (out.kind == AMP_HESS_MOE_PER_EXPERT_FULL) {
        size_t n_et = 0, tri_b = 0, et_b = 0, c_b = 0;
        if (!safe_mul_size((size_t) out.n_experts, n_tri, n_et) ||
            !safe_mul_size(n_tri, sizeof(float), tri_b) ||
            !safe_mul_size(n_et, sizeof(float), et_b) ||
            !safe_mul_size((size_t) out.n_experts, sizeof(uint64_t), c_b) ||
            (uint64_t) tri_b > rem_bytes ||
            (uint64_t) et_b > rem_bytes - (uint64_t) tri_b ||
            (uint64_t) c_b != rem_bytes - (uint64_t) tri_b - (uint64_t) et_b) {
            if (err) *err = "size mismatch/overflow sizing MOE_PER_EXPERT_FULL group vs TOC";
            return false;
        }
        out.shared_triu_f32.resize(n_tri);
        out.expert_triu_f32.resize(n_et);
        out.expert_counts.resize((size_t) out.n_experts);
        if (!read_and_hash(out.shared_triu_f32.data(), tri_b) ||
            !read_and_hash(out.expert_triu_f32.data(), et_b) ||
            !read_and_hash(out.expert_counts.data(), c_b)) {
            if (err) *err = "short read on MOE_PER_EXPERT_FULL group";
            return false;
        }
    } else if (out.kind == AMP_HESS_DIAG_ONLY) {
        size_t n_ed = 0, d_b = 0, c_b = 0;
        if (!safe_mul_size((size_t) out.n_experts, (size_t) out.K, n_ed) ||
            !safe_mul_size(n_ed, sizeof(double), d_b) ||
            !safe_mul_size((size_t) out.n_experts, sizeof(uint64_t), c_b) ||
            (uint64_t) d_b > rem_bytes ||
            (uint64_t) c_b != rem_bytes - (uint64_t) d_b) {
            if (err) *err = "size mismatch/overflow sizing DIAG_ONLY group vs TOC";
            return false;
        }
        out.diag_f64.resize(n_ed);
        out.expert_counts.resize((size_t) out.n_experts);
        if (!read_and_hash(out.diag_f64.data(), d_b) || !read_and_hash(out.expert_counts.data(), c_b)) {
            if (err) *err = "short read on DIAG_ONLY group";
            return false;
        }
    } else {
        if (err) *err = "unknown AmpHessKind in file";
        return false;
    }

    if (bytes_read != te.byte_size) {
        if (err) *err = "Hessian group byte length mismatch vs TOC";
        return false;
    }
    const auto got_sha = sha.finish();
    if (std::memcmp(got_sha.data(), te.group_sha256.data(), 32) != 0) {
        if (err) *err = "Hessian group SHA-256 checksum mismatch for '" + out.rep_name + "'";
        return false;
    }
    return true;
}

bool AmpCalReader::unpack_triu_to_f64(const float * triu, int64_t K, std::vector<double> & H_full_out) {
    if (!triu || K <= 0 || K > AMPCAL_MAX_K) return false;
    size_t kk = 0;
    if (!safe_mul_size((size_t) K, (size_t) K, kk)) return false;
    H_full_out.assign(kk, 0.0);
    size_t pos = 0;
    for (int64_t r = 0; r < K; ++r) {
        const size_t len = (size_t) (K - r);
        for (size_t d = 0; d < len; ++d) {
            const double v = (double) triu[pos + d];
            if (!std::isfinite(v)) {
                H_full_out.clear();
                return false;
            }
            H_full_out[(size_t) r * (size_t) K + (size_t) (r + (int64_t) d)] = v;
            H_full_out[(size_t) (r + (int64_t) d) * (size_t) K + (size_t) r] = v;
        }
        pos += len;
    }
    return true;
}

bool AmpCalReader::reconstruct_slice_hess(
        const AmpHessGroupData & g,
        int64_t expert_idx,
        std::vector<double> & H_full_out,
        std::vector<double> & h_diag_out) {
    H_full_out.clear();
    h_diag_out.clear();
    const int64_t K = g.K;
    if (K <= 0 || K > AMPCAL_MAX_K || g.n_experts <= 0 || g.n_experts > AMPCAL_MAX_EXPS) return false;

    auto validate_diag_slice = [](const double * d, int64_t n) -> bool {
        double sum = 0.0;
        for (int64_t c = 0; c < n; ++c) {
            const double v = d[(size_t) c];
            if (!std::isfinite(v) || v < 0.0) return false;
            sum += v;
        }
        return std::isfinite(sum) && sum > 0.0;
    };

    if (g.kind == AMP_HESS_FULL_TRIU) {
        if (!unpack_triu_to_f64(g.shared_triu_f32.data(), K, H_full_out)) return false;
        h_diag_out.resize((size_t) K);
        for (int64_t c = 0; c < K; ++c) h_diag_out[(size_t) c] = H_full_out[(size_t) c * (size_t) K + (size_t) c];
        if (!validate_diag_slice(h_diag_out.data(), K)) {
            H_full_out.clear();
            h_diag_out.clear();
            return false;
        }
        return true;
    }

    if (g.kind == AMP_HESS_DIAG_ONLY) {
        int64_t e = 0;
        if (g.n_experts > 1) {
            if (expert_idx < 0 || expert_idx >= g.n_experts) return false;
            e = expert_idx;
        } else {
            if (expert_idx != -1 && expert_idx != 0) return false;
            e = 0;
        }
        if ((size_t) (e + 1) * (size_t) K > g.diag_f64.size()) return false;
        const bool have_counts = ((int64_t) g.expert_counts.size() == g.n_experts);
        const bool observed    = !have_counts || (g.expert_counts[(size_t) e] > 0);
        const double * de      = g.diag_f64.data() + (size_t) e * (size_t) K;
        if (observed && validate_diag_slice(de, K)) {
            h_diag_out.assign(de, de + K);
            return true;
        }
        // Unobserved expert (zero count or zero diagonal energy) in a multi-expert group:
        // fall back to the pooled layer diagonal over all valid observed experts if one exists!
        if (g.n_experts > 1 && (size_t) g.n_experts * (size_t) K <= g.diag_f64.size()) {
            // Reject corrupted (NaN/Inf/negative) target slice rather than silently masking corruption.
            for (int64_t c = 0; c < K; ++c) {
                if (!std::isfinite(de[(size_t) c]) || de[(size_t) c] < 0.0) return false;
            }
            std::vector<double> pooled((size_t) K, 0.0);
            int64_t n_valid = 0;
            for (int64_t oe = 0; oe < g.n_experts; ++oe) {
                if (have_counts && g.expert_counts[(size_t) oe] == 0) continue;
                const double * doe = g.diag_f64.data() + (size_t) oe * (size_t) K;
                if (!validate_diag_slice(doe, K)) continue;
                for (int64_t c = 0; c < K; ++c) pooled[(size_t) c] += doe[(size_t) c];
                ++n_valid;
            }
            if (n_valid > 0 && validate_diag_slice(pooled.data(), K)) {
                const double inv_n = 1.0 / (double) n_valid;
                for (int64_t c = 0; c < K; ++c) pooled[(size_t) c] *= inv_n;
                h_diag_out = std::move(pooled);
                return true;
            }
        }
        return false;
    }

    if (g.kind == AMP_HESS_MOE_SHARED_PLUS_DIAG) {
        if (!unpack_triu_to_f64(g.shared_triu_f32.data(), K, H_full_out)) return false;
        if (g.n_experts > 1 && expert_idx >= g.n_experts) {
            H_full_out.clear();
            return false;
        }
        {
            std::vector<double> sh_d((size_t) K);
            for (int64_t c = 0; c < K; ++c) sh_d[(size_t) c] = H_full_out[(size_t) c * (size_t) K + (size_t) c];
            if (!validate_diag_slice(sh_d.data(), K)) {
                H_full_out.clear();
                return false;
            }
        }
        if (expert_idx >= 0 && expert_idx < g.n_experts &&
            (size_t) expert_idx < g.expert_counts.size() && g.expert_counts[(size_t) expert_idx] > 0 &&
            (size_t) (expert_idx + 1) * (size_t) K <= g.diag_f64.size() &&
            validate_diag_slice(g.diag_f64.data() + (size_t) expert_idx * (size_t) K, K)) {
            const double cnt = (double) g.expert_counts[(size_t) expert_idx];
            const double lam = 64.0 / (cnt + 64.0);
            const double * de = g.diag_f64.data() + (size_t) expert_idx * (size_t) K;

            double mean_sh = 0.0;
            for (int64_t c = 0; c < K; ++c) mean_sh += std::max(0.0, H_full_out[(size_t) c * (size_t) K + (size_t) c]);
            mean_sh /= (double) K;
            const double eps = std::max(1e-12, 1e-6 * mean_sh);

            std::vector<double> scale((size_t) K, 1.0);
            h_diag_out.resize((size_t) K);
            for (int64_t c = 0; c < K; ++c) {
                const double ds = std::max(0.0, H_full_out[(size_t) c * (size_t) K + (size_t) c]);
                const double d_eff = (1.0 - lam) * std::max(0.0, de[(size_t) c]) + lam * ds;
                h_diag_out[(size_t) c] = d_eff;
                scale[(size_t) c] = std::clamp(std::sqrt((d_eff + eps) / (ds + eps)), 0.25, 4.0);
            }
            for (int64_t r = 0; r < K; ++r) {
                const double sr = scale[(size_t) r];
                double * row = H_full_out.data() + (size_t) r * (size_t) K;
                for (int64_t c = 0; c < K; ++c) {
                    row[(size_t) c] *= sr * scale[(size_t) c];
                }
            }
        } else {
            h_diag_out.resize((size_t) K);
            for (int64_t c = 0; c < K; ++c) h_diag_out[(size_t) c] = std::max(0.0, H_full_out[(size_t) c * (size_t) K + (size_t) c]);
        }
        return true;
    }

    if (g.kind == AMP_HESS_MOE_PER_EXPERT_FULL) {
        if (g.n_experts > 1 && expert_idx >= g.n_experts) return false;
        std::vector<double> H_pool;
        if (!unpack_triu_to_f64(g.shared_triu_f32.data(), K, H_pool)) return false;
        size_t n_tri = 0;
        if (!compute_triu_len_checked(K, n_tri)) return false;
        if (expert_idx < 0 || expert_idx >= g.n_experts ||
            (size_t) expert_idx >= g.expert_counts.size() || g.expert_counts[(size_t) expert_idx] == 0) {
            H_full_out = std::move(H_pool);
        } else {
            if ((size_t) (expert_idx + 1) * n_tri > g.expert_triu_f32.size()) return false;
            std::vector<double> H_e;
            if (!unpack_triu_to_f64(g.expert_triu_f32.data() + (size_t) expert_idx * n_tri, K, H_e)) {
                return false;
            }
            const double cnt = (double) g.expert_counts[(size_t) expert_idx];
            const double lam = (double) K / (cnt + (double) K);
            const double w_e = 1.0 - lam;
            H_full_out.resize(H_pool.size());
            for (size_t i = 0; i < H_full_out.size(); ++i) {
                H_full_out[i] = w_e * H_e[i] + lam * H_pool[i];
            }
        }
        h_diag_out.resize((size_t) K);
        for (int64_t c = 0; c < K; ++c) h_diag_out[(size_t) c] = H_full_out[(size_t) c * (size_t) K + (size_t) c];
        if (!validate_diag_slice(h_diag_out.data(), K)) {
            H_full_out.clear();
            h_diag_out.clear();
            return false;
        }
        return true;
    }

    return false;
}

} // namespace amp
