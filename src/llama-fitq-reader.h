// Reader of FITQ 2.0 folders (safetensors + fitq_manifest.json) and of FITQ 1.0 single files
// (*.fitq): validates the manifest and the digests it carries and turns tensor records into the FITQ
// blobs of ggml/src/ggml-fitq.h.
// All functions throw std::runtime_error with a message that names the problem.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"

struct llama_fitq_part {
    std::string dtype;
    std::vector<int64_t> shape;
    uint32_t shard = 0;
    uint64_t offset = 0; // in the shard file
    uint64_t size   = 0;
};

// "" when the GGUF file at path holds no FITQ data in a form this build knows about, else a message
// that names the form and says which forms load. Reads the header only (and four bytes of a tensor).
std::string llama_fitq_gguf_form(const char * path);

// While an object lives, the folder of `path` (a .fitq file) stands for that file on this thread: the
// importers take a folder for config and tokenizer, and the file the user named must be the one that loads.
// Any other path has no effect.
struct llama_fitq_named_file {
    explicit llama_fitq_named_file(const std::string & path);
    ~llama_fitq_named_file();
    llama_fitq_named_file(const llama_fitq_named_file &) = delete;
    llama_fitq_named_file & operator=(const llama_fitq_named_file &) = delete;

  private:
    std::string previous;
};

struct llama_fitq_reader {
    std::string dir;
    nlohmann::json manifest;
    int version  = 2;   // 1 = a single .fitq file
    int a8_block = 128; // 0 = whole vector
    std::vector<std::string> shard_files;
    std::vector<std::map<std::string, llama_fitq_part>> shard_parts;

    // a 2.0 folder, a .fitq file, or a folder that holds exactly one .fitq file and no manifest
    void open(const std::string & path);
    // the .fitq file that open(path) would read, "" when path is not a 1.0 model
    static std::string find_v1(const std::string & path);

    const nlohmann::json & tensors() const { return manifest.at("tensors"); }
    const nlohmann::json & record(const std::string & name) const;

  private:
    void open_v1(const std::string & file);
  public:

    // bytes of every part of a record; the record's digest is checked
    std::map<std::string, std::vector<uint8_t>> parts(const std::string & name) const;

    // FITQ blob with one record (packed, plain8, int8row, packedrow)
    std::vector<uint8_t> blob(const std::string & name) const;
    // size of blob(name), from the manifest alone
    size_t blob_bytes(const std::string & name) const;
    // size of the blob of a record when only n_rows of its rows are kept
    size_t blob_bytes(const std::string & name, uint32_t n_rows) const;
    // Reorder or slice a single-record PACKED / PLAIN8 blob: rows[i] is the source row of row i
    // (empty = all), cols likewise (empty = all, else a permutation). Exact: only whole tiles and
    // whole rotation blocks may move, anything else throws.
    static std::vector<uint8_t> select(const std::vector<uint8_t> & blob,
                                       const std::vector<uint32_t> & rows, const std::vector<uint32_t> & cols);
    // one blob with one record per expert from single-record blobs
    static std::vector<uint8_t> join(const std::vector<std::vector<uint8_t>> & blobs);

    // an exact record with block_float as FP32 values [N][K]
    std::vector<float> block_float(const std::string & name, int64_t & N, int64_t & K) const;
};
