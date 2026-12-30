#pragma once

// Basis file of the low-rank draft head screen (LLAMA_DRAFT_HEAD_PCA=1), written by tools/draft-basis/draft-basis.py.
//
//   header (64 bytes, little endian) | metadata (UTF-8 JSON, zero-padded to 64 bytes) | P [rank][width], F16 or F32, row-major
//
// P has orthonormal rows spanning the space the drafter's final hidden states lie in, so it belongs to one drafter
// checkpoint. The checkpoint is identified by FNV-1a 64 over the F32 bytes of output_norm.weight and of the attn_norm.weight
// and ffn_norm.weight of the last block: these stay F32 in every quantization of the drafter.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static constexpr char     LLAMA_DRAFT_HEAD_PCA_MAGIC[8] = { 'L', 'D', 'H', 'P', 'C', 'A', '0', '1' };
static constexpr uint32_t LLAMA_DRAFT_HEAD_PCA_VERSION  = 1;
static constexpr uint32_t LLAMA_DRAFT_HEAD_PCA_F32      = 0; // values of ggml_type
static constexpr uint32_t LLAMA_DRAFT_HEAD_PCA_F16      = 1;
static constexpr int32_t  LLAMA_DRAFT_HEAD_PCA_MAX_PICK = 512;

struct llama_draft_head_pca_header {
    char     magic[8];
    uint32_t version;
    uint32_t rank;
    uint32_t width;
    uint32_t dtype;
    uint64_t ckpt_hash;    // see above
    uint64_t payload_hash; // FNV-1a 64 over P as stored
    uint32_t meta_bytes;   // without padding
    float    energy;       // share of the fitted rows' squared norm inside the basis
    float    ortho_err;    // max |P P^T - I|
    uint8_t  reserved[12];
};
static_assert(sizeof(llama_draft_head_pca_header) == 64, "file format");

static constexpr uint64_t LLAMA_DRAFT_HEAD_PCA_HASH_INIT = 0xcbf29ce484222325ull;

static inline uint64_t llama_draft_head_pca_hash(uint64_t h, const void * data, size_t n) {
    const uint8_t * p = (const uint8_t *) data;
    for (size_t i = 0; i < n; ++i) {
        h = (h ^ p[i])*0x100000001b3ull;
    }
    return h;
}

struct llama_draft_head_pca_basis {
    llama_draft_head_pca_header hdr;
    std::string                 meta;
    std::vector<uint8_t>        data; // P as stored
};

// returns nullptr on success, otherwise the reason
static inline const char * llama_draft_head_pca_read(const char * path, llama_draft_head_pca_basis & out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        return "cannot open the file";
    }
    const uint64_t n_file = (uint64_t) f.tellg();
    f.seekg(0);
    auto & h = out.hdr;
    if (n_file < sizeof(h) || !f.read((char *) &h, sizeof(h)) || std::memcmp(h.magic, LLAMA_DRAFT_HEAD_PCA_MAGIC, sizeof(h.magic)) != 0) {
        return "not a draft head basis file";
    }
    if (h.version != LLAMA_DRAFT_HEAD_PCA_VERSION) {
        return "unsupported version";
    }
    if (h.rank < 32 || h.rank > 4096 || h.rank % 32 != 0 || h.width < h.rank || h.width > (1u << 20) || h.meta_bytes > (1u << 20) ||
            (h.dtype != LLAMA_DRAFT_HEAD_PCA_F32 && h.dtype != LLAMA_DRAFT_HEAD_PCA_F16)) {
        return "invalid header";
    }
    const uint64_t n_meta = ((uint64_t) h.meta_bytes + 63)/64*64;
    const uint64_t n_data = (uint64_t) h.rank*h.width*(h.dtype == LLAMA_DRAFT_HEAD_PCA_F16 ? 2 : 4);
    if (n_file != sizeof(h) + n_meta + n_data) {
        return "wrong file size";
    }
    out.meta.resize(n_meta);
    out.data.resize(n_data);
    if (!f.read(&out.meta[0], n_meta) || !f.read((char *) out.data.data(), n_data)) {
        return "read error";
    }
    out.meta.resize(h.meta_bytes);
    if (llama_draft_head_pca_hash(LLAMA_DRAFT_HEAD_PCA_HASH_INIT, out.data.data(), n_data) != h.payload_hash) {
        return "corrupt basis (payload hash mismatch)";
    }
    if (!(h.ortho_err >= 0.0f && h.ortho_err < 1e-2f)) {
        return "the basis is not orthonormal";
    }
    return nullptr;
}
