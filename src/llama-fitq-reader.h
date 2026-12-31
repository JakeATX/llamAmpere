// Reader of FITQ 2.0 folders (safetensors + fitq_manifest.json): validates the manifest and its
// digests and turns tensor records into the FITQ blobs of ggml/src/ggml-fitq.h.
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

struct llama_fitq_reader {
    std::string dir;
    nlohmann::json manifest;
    int a8_block = 128; // 0 = whole vector
    std::vector<std::string> shard_files;
    std::vector<std::map<std::string, llama_fitq_part>> shard_parts;

    void open(const std::string & path);

    const nlohmann::json & tensors() const { return manifest.at("tensors"); }
    const nlohmann::json & record(const std::string & name) const;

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
