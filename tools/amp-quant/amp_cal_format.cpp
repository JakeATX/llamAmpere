#include "amp_cal_format.h"
#include "amp_portability.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;

namespace amp {

namespace {

static constexpr uint64_t AMPCAL_HEADER_SIZE = 64u;

struct FileHeaderRaw {
    char     magic[8];
    uint32_t version;
    uint32_t flags;
    uint64_t meta_off;
    uint64_t meta_size;
    uint64_t toc_off;
    uint64_t toc_count;
    uint64_t reserved[2];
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

static bool write_metadata_blob(std::ostream & os, const AmpCalMetadata & m) {
    os.write(reinterpret_cast<const char *>(m.model_sha256.data()), 32);
    if (!write_pod(os, m.model_file_size)) return false;
    if (!write_str(os, m.arch)) return false;
    if (!write_pod(os, m.n_tokens_cal)) return false;
    if (!write_pod(os, m.n_chunks)) return false;
    if (!write_pod(os, m.n_layers)) return false;

    // Topology: tensors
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

    // Topology: PIS groups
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

    // Topology: SwiGLU triplets
    const uint32_t n_sw = (uint32_t) m.topology.swiglu_triplets.size();
    if (!write_pod(os, n_sw)) return false;
    for (const auto & s : m.topology.swiglu_triplets) {
        if (!write_str(os, s.gate_name)) return false;
        if (!write_str(os, s.up_name)) return false;
        if (!write_str(os, s.down_name)) return false;
        if (!write_pod(os, s.up_has_bias)) return false;
        if (!write_pod(os, s.is_moe_3d)) return false;
    }

    // Topology: head-norm folds
    const uint32_t n_hn = (uint32_t) m.topology.head_norm_folds.size();
    if (!write_pod(os, n_hn)) return false;
    for (const auto & h : m.topology.head_norm_folds) {
        if (!write_str(os, h.norm_name)) return false;
        if (!write_str(os, h.consumer_name)) return false;
        if (!write_pod(os, h.head_dim)) return false;
    }

    // Probes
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
    // Tiny matrices (< 2M params across all slices) are structurally cheap to keep in Q8_0.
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
    tmp_path_   = out_path + ".tmp";
    toc_.clear();
    finalized_ = false;

    std::error_code ec;
    const fs::path p(tmp_path_);
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path(), ec);
    }

    auto * ofs = new std::ofstream(tmp_path_, std::ios::binary | std::ios::trunc);
    if (!ofs->is_open()) {
        delete ofs;
        if (err) *err = "failed to open '" + tmp_path_ + "' for writing";
        return false;
    }

    FileHeaderRaw hdr{};
    std::memcpy(hdr.magic, AMPCAL_MAGIC, 8);
    hdr.version = AMPCAL_VERSION;
    if (!write_pod(*ofs, hdr)) {
        delete ofs;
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

    if (g.K <= 0 || g.n_experts <= 0) {
        if (err) *err = "invalid Hessian group dimensions for '" + g.rep_name + "'";
        return false;
    }
    const size_t n_tri = (size_t) g.K * (size_t) (g.K + 1) / 2u;

    if (!write_pod(*ofs, g.group_id) ||
        !write_str(*ofs, g.rep_name) ||
        !write_pod(*ofs, g.K) ||
        !write_pod(*ofs, g.n_experts) ||
        !write_pod(*ofs, (uint32_t) g.kind) ||
        !write_pod(*ofs, g.shared_ntok)) {
        if (err) *err = "failed writing Hessian group header";
        return false;
    }

    if (g.kind == AMP_HESS_FULL_TRIU) {
        if (g.shared_triu_f32.size() != n_tri || g.diag_f64.size() != (size_t) g.K) {
            if (err) *err = "size mismatch in FULL_TRIU group '" + g.rep_name + "'";
            return false;
        }
        ofs->write(reinterpret_cast<const char *>(g.shared_triu_f32.data()), (std::streamsize) (n_tri * sizeof(float)));
        ofs->write(reinterpret_cast<const char *>(g.diag_f64.data()), (std::streamsize) ((size_t) g.K * sizeof(double)));
    } else if (g.kind == AMP_HESS_MOE_SHARED_PLUS_DIAG) {
        const size_t n_ed = (size_t) g.n_experts * (size_t) g.K;
        if (g.shared_triu_f32.size() != n_tri || g.diag_f64.size() != n_ed || g.expert_counts.size() != (size_t) g.n_experts) {
            if (err) *err = "size mismatch in MOE_SHARED_PLUS_DIAG group '" + g.rep_name + "'";
            return false;
        }
        ofs->write(reinterpret_cast<const char *>(g.shared_triu_f32.data()), (std::streamsize) (n_tri * sizeof(float)));
        ofs->write(reinterpret_cast<const char *>(g.diag_f64.data()), (std::streamsize) (n_ed * sizeof(double)));
        ofs->write(reinterpret_cast<const char *>(g.expert_counts.data()), (std::streamsize) ((size_t) g.n_experts * sizeof(uint64_t)));
    } else if (g.kind == AMP_HESS_MOE_PER_EXPERT_FULL) {
        const size_t n_et = (size_t) g.n_experts * n_tri;
        if (g.shared_triu_f32.size() != n_tri || g.expert_triu_f32.size() != n_et || g.expert_counts.size() != (size_t) g.n_experts) {
            if (err) *err = "size mismatch in MOE_PER_EXPERT_FULL group '" + g.rep_name + "'";
            return false;
        }
        ofs->write(reinterpret_cast<const char *>(g.shared_triu_f32.data()), (std::streamsize) (n_tri * sizeof(float)));
        ofs->write(reinterpret_cast<const char *>(g.expert_triu_f32.data()), (std::streamsize) (n_et * sizeof(float)));
        ofs->write(reinterpret_cast<const char *>(g.expert_counts.data()), (std::streamsize) ((size_t) g.n_experts * sizeof(uint64_t)));
    } else if (g.kind == AMP_HESS_DIAG_ONLY) {
        const size_t n_ed = (size_t) g.n_experts * (size_t) g.K;
        if (g.diag_f64.size() != n_ed || g.expert_counts.size() != (size_t) g.n_experts) {
            if (err) *err = "size mismatch in DIAG_ONLY group '" + g.rep_name + "'";
            return false;
        }
        ofs->write(reinterpret_cast<const char *>(g.diag_f64.data()), (std::streamsize) (n_ed * sizeof(double)));
        ofs->write(reinterpret_cast<const char *>(g.expert_counts.data()), (std::streamsize) ((size_t) g.n_experts * sizeof(uint64_t)));
    } else {
        if (err) *err = "unsupported AmpHessKind in write_hess_group";
        return false;
    }

    if (!ofs->good()) {
        if (err) *err = "I/O error writing Hessian group '" + g.rep_name + "'";
        return false;
    }

    const uint64_t end_off = (uint64_t) ofs->tellp();
    AmpHessTocEntry te;
    te.group_id  = g.group_id;
    te.rep_name  = g.rep_name;
    te.K         = g.K;
    te.n_experts = g.n_experts;
    te.kind      = g.kind;
    te.file_off  = start_off;
    te.byte_size = end_off - start_off;
    toc_.push_back(std::move(te));
    return true;
}

bool AmpCalWriter::finalize(const AmpCalMetadata & meta_final, std::string * err) {
    if (!fp_) {
        if (err) *err = "AmpCalWriter not open";
        return false;
    }
    auto * ofs = reinterpret_cast<std::ofstream *>(fp_);

    const uint64_t meta_off = (uint64_t) ofs->tellp();
    if (!write_metadata_blob(*ofs, meta_final)) {
        if (err) *err = "failed writing metadata section";
        return false;
    }
    const uint64_t meta_end = (uint64_t) ofs->tellp();

    const uint64_t toc_off = meta_end;
    for (const auto & te : toc_) {
        if (!write_pod(*ofs, te.group_id) ||
            !write_str(*ofs, te.rep_name) ||
            !write_pod(*ofs, te.K) ||
            !write_pod(*ofs, te.n_experts) ||
            !write_pod(*ofs, (uint32_t) te.kind) ||
            !write_pod(*ofs, te.file_off) ||
            !write_pod(*ofs, te.byte_size)) {
            if (err) *err = "failed writing TOC section";
            return false;
        }
    }

    FileHeaderRaw hdr{};
    std::memcpy(hdr.magic, AMPCAL_MAGIC, 8);
    hdr.version   = AMPCAL_VERSION;
    hdr.flags     = 0u;
    hdr.meta_off  = meta_off;
    hdr.meta_size = meta_end - meta_off;
    hdr.toc_off   = toc_off;
    hdr.toc_count = (uint64_t) toc_.size();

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

    if (!atomic_replace_file(tmp_path_, final_path_, err)) {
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
    meta_ = AmpCalMetadata{};
    tensor_to_group_.clear();
    group_to_toc_idx_.clear();
}

bool AmpCalReader::open(const std::string & path, std::string * err) {
    close();
    std::ifstream ifs(path, std::ios::binary);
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

    ifs.seekg((std::streamoff) hdr.meta_off, std::ios::beg);
    if (!ifs || !read_metadata_blob(ifs, meta_)) {
        if (err) *err = "failed reading AMPCAL metadata section in '" + path + "'";
        return false;
    }

    ifs.seekg((std::streamoff) hdr.toc_off, std::ios::beg);
    if (!ifs) {
        if (err) *err = "failed seeking to AMPCAL TOC in '" + path + "'";
        return false;
    }
    meta_.hess_toc.resize((size_t) hdr.toc_count);
    for (uint64_t i = 0; i < hdr.toc_count; ++i) {
        auto & te = meta_.hess_toc[(size_t) i];
        uint32_t kind_u32 = 0;
        if (!read_pod(ifs, te.group_id) ||
            !read_str(ifs, te.rep_name) ||
            !read_pod(ifs, te.K) ||
            !read_pod(ifs, te.n_experts) ||
            !read_pod(ifs, kind_u32) ||
            !read_pod(ifs, te.file_off) ||
            !read_pod(ifs, te.byte_size)) {
            if (err) *err = "failed reading AMPCAL TOC entry " + std::to_string(i);
            return false;
        }
        te.kind = (AmpHessKind) kind_u32;
        group_to_toc_idx_[te.group_id] = (size_t) i;
    }

    for (const auto & tr : meta_.topology.tensors) {
        if (tr.hess_group_id != UINT32_MAX) {
            tensor_to_group_[tr.name] = tr.hess_group_id;
        }
    }

    path_ = path;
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
    std::ifstream ifs(path_, std::ios::binary);
    if (!ifs) {
        if (err) *err = "cannot open '" + path_ + "' to read Hessian group";
        return false;
    }
    ifs.seekg((std::streamoff) te.file_off, std::ios::beg);
    if (!ifs) {
        if (err) *err = "seek failed reading Hessian group " + std::to_string(group_id);
        return false;
    }

    out = AmpHessGroupData{};
    uint32_t kind_u32 = 0;
    if (!read_pod(ifs, out.group_id) ||
        !read_str(ifs, out.rep_name) ||
        !read_pod(ifs, out.K) ||
        !read_pod(ifs, out.n_experts) ||
        !read_pod(ifs, kind_u32) ||
        !read_pod(ifs, out.shared_ntok)) {
        if (err) *err = "failed reading Hessian group header";
        return false;
    }
    out.kind = (AmpHessKind) kind_u32;
    if (out.group_id != group_id || out.K <= 0 || out.n_experts <= 0) {
        if (err) *err = "corrupt Hessian group header";
        return false;
    }

    const size_t n_tri = (size_t) out.K * (size_t) (out.K + 1) / 2u;
    if (out.kind == AMP_HESS_FULL_TRIU) {
        out.shared_triu_f32.resize(n_tri);
        out.diag_f64.resize((size_t) out.K);
        ifs.read(reinterpret_cast<char *>(out.shared_triu_f32.data()), (std::streamsize) (n_tri * sizeof(float)));
        ifs.read(reinterpret_cast<char *>(out.diag_f64.data()), (std::streamsize) ((size_t) out.K * sizeof(double)));
    } else if (out.kind == AMP_HESS_MOE_SHARED_PLUS_DIAG) {
        const size_t n_ed = (size_t) out.n_experts * (size_t) out.K;
        out.shared_triu_f32.resize(n_tri);
        out.diag_f64.resize(n_ed);
        out.expert_counts.resize((size_t) out.n_experts);
        ifs.read(reinterpret_cast<char *>(out.shared_triu_f32.data()), (std::streamsize) (n_tri * sizeof(float)));
        ifs.read(reinterpret_cast<char *>(out.diag_f64.data()), (std::streamsize) (n_ed * sizeof(double)));
        ifs.read(reinterpret_cast<char *>(out.expert_counts.data()), (std::streamsize) ((size_t) out.n_experts * sizeof(uint64_t)));
    } else if (out.kind == AMP_HESS_MOE_PER_EXPERT_FULL) {
        const size_t n_et = (size_t) out.n_experts * n_tri;
        out.shared_triu_f32.resize(n_tri);
        out.expert_triu_f32.resize(n_et);
        out.expert_counts.resize((size_t) out.n_experts);
        ifs.read(reinterpret_cast<char *>(out.shared_triu_f32.data()), (std::streamsize) (n_tri * sizeof(float)));
        ifs.read(reinterpret_cast<char *>(out.expert_triu_f32.data()), (std::streamsize) (n_et * sizeof(float)));
        ifs.read(reinterpret_cast<char *>(out.expert_counts.data()), (std::streamsize) ((size_t) out.n_experts * sizeof(uint64_t)));
    } else if (out.kind == AMP_HESS_DIAG_ONLY) {
        const size_t n_ed = (size_t) out.n_experts * (size_t) out.K;
        out.diag_f64.resize(n_ed);
        out.expert_counts.resize((size_t) out.n_experts);
        ifs.read(reinterpret_cast<char *>(out.diag_f64.data()), (std::streamsize) (n_ed * sizeof(double)));
        ifs.read(reinterpret_cast<char *>(out.expert_counts.data()), (std::streamsize) ((size_t) out.n_experts * sizeof(uint64_t)));
    } else {
        if (err) *err = "unknown AmpHessKind in file";
        return false;
    }

    if (!ifs.good()) {
        if (err) *err = "short read loading Hessian group " + std::to_string(group_id);
        return false;
    }
    return true;
}

bool AmpCalReader::unpack_triu_to_f64(const float * triu, int64_t K, std::vector<double> & H_full_out) {
    if (!triu || K <= 0) return false;
    H_full_out.assign((size_t) K * (size_t) K, 0.0);
    size_t pos = 0;
    for (int64_t r = 0; r < K; ++r) {
        const size_t len = (size_t) (K - r);
        for (size_t d = 0; d < len; ++d) {
            const double v = (double) triu[pos + d];
            if (!std::isfinite(v)) return false;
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
    if (K <= 0) return false;

    if (g.kind == AMP_HESS_FULL_TRIU) {
        if (!unpack_triu_to_f64(g.shared_triu_f32.data(), K, H_full_out)) return false;
        h_diag_out = g.diag_f64;
        return true;
    }

    if (g.kind == AMP_HESS_DIAG_ONLY) {
        const int64_t e = (expert_idx >= 0 && expert_idx < g.n_experts) ? expert_idx : 0;
        h_diag_out.assign(g.diag_f64.begin() + (size_t) e * (size_t) K,
                          g.diag_f64.begin() + (size_t) (e + 1) * (size_t) K);
        return true;
    }

    if (g.kind == AMP_HESS_MOE_SHARED_PLUS_DIAG) {
        if (!unpack_triu_to_f64(g.shared_triu_f32.data(), K, H_full_out)) return false;
        if (expert_idx >= 0 && expert_idx < g.n_experts && g.expert_counts[(size_t) expert_idx] > 0) {
            // Empirical Bayes shrinkage of per-expert diagonal toward shared diagonal, then rescale correlation matrix:
            //   d_eff[c] = (1 - lam) * d_e[c] + lam * d_shared[c], lam = 64 / (n_tok[e] + 64)
            //   H_e[i, j] = sqrt(d_eff[i] / d_shared[i]) * H_shared[i, j] * sqrt(d_eff[j] / d_shared[j])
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
        std::vector<double> H_pool;
        if (!unpack_triu_to_f64(g.shared_triu_f32.data(), K, H_pool)) return false;
        if (expert_idx < 0 || expert_idx >= g.n_experts || g.expert_counts[(size_t) expert_idx] == 0) {
            H_full_out = std::move(H_pool);
        } else {
            const size_t n_tri = (size_t) K * (size_t) (K + 1) / 2u;
            std::vector<double> H_e;
            if (!unpack_triu_to_f64(g.expert_triu_f32.data() + (size_t) expert_idx * n_tri, K, H_e)) {
                return false;
            }
            // Empirical Bayes shrinkage: prevents rank deficiency on cold experts (n_tok < K).
            const double cnt = (double) g.expert_counts[(size_t) expert_idx];
            const double lam = (double) K / (cnt + (double) K);
            const double w_e = 1.0 - lam;
            H_full_out.resize((size_t) K * (size_t) K);
            for (size_t i = 0; i < H_full_out.size(); ++i) {
                H_full_out[i] = w_e * H_e[i] + lam * H_pool[i];
            }
        }
        h_diag_out.resize((size_t) K);
        for (int64_t c = 0; c < K; ++c) h_diag_out[(size_t) c] = std::max(0.0, H_full_out[(size_t) c * (size_t) K + (size_t) c]);
        return true;
    }

    return false;
}

} // namespace amp
