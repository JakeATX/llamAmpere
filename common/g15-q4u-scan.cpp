#include "g15-q4u-scan.h"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

// Q4_K block: d (f16), dmin (f16), 12 bytes of packed 6-bit (scale, min) pairs for 8 sub-blocks, 128 bytes of nibbles.
static constexpr size_t Q4K_BLOCK = 144;
static constexpr size_t Q4K_SC    = 4;

// The packed tile stores half(d * s0): the block is only taken if that product is exact in f16, so the packed weights equal
// the Q4_K weights bit for bit (s0 == 1 on the Meta INT4 file; other s0 pass when d * s0 needs no extra mantissa bits).
static bool q4k_block_uniform(const uint8_t * blk) {
    const uint8_t * sc = blk + Q4K_SC;
    uint8_t s[8];
    uint8_t m[8];
    for (int j = 0; j < 4; ++j) {
        s[j] = sc[j] & 63;
        m[j] = sc[j + 4] & 63;
        s[j + 4] = (sc[j + 8] & 0x0F) | ((sc[j] >> 6) << 4);
        m[j + 4] = (sc[j + 8] >> 4) | ((sc[j + 4] >> 6) << 4);
    }
    for (int j = 1; j < 8; ++j) {
        if (s[j] != s[0] || m[j] != m[0]) {
            return false;
        }
    }
    uint16_t dh;
    memcpy(&dh, blk, sizeof(dh));
    const float dsc = ggml_fp16_to_fp32(dh) * float(s[0]);
    return ggml_fp16_to_fp32(ggml_fp32_to_fp16(dsc)) == dsc;
}

static int file_seek(FILE * f, uint64_t off) {
#ifdef _WIN32
    return _fseeki64(f, (__int64) off, SEEK_SET);
#else
    return fseeko(f, (off_t) off, SEEK_SET);
#endif
}

struct q4k_span {
    uint64_t    off;
    uint64_t    n_blocks;
    std::string name;
};

int common_g15_q4k_uniform_scan(const std::string & path, int n_threads, std::string * detail) {
    auto say = [&](const std::string & s) {
        if (detail) {
            *detail = s;
        }
    };
    ggml_context * meta = nullptr;
    gguf_init_params ip = { /*.no_alloc =*/ true, /*.ctx =*/ &meta };
    gguf_context * g = gguf_init_from_file(path.c_str(), ip);
    if (g == nullptr) {
        say("cannot read " + path);
        return -1;
    }
    const int64_t kid = gguf_find_key(g, "split.count");
    if (kid >= 0 && gguf_get_kv_type(g, kid) == GGUF_TYPE_UINT16 && gguf_get_val_u16(g, kid) > 1) {
        gguf_free(g);
        ggml_free(meta);
        say("split file");
        return -1;
    }
    std::vector<q4k_span> spans;
    const size_t data0 = gguf_get_data_offset(g);
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
        if (gguf_get_tensor_type(g, i) != GGML_TYPE_Q4_K) {
            continue;
        }
        const char * name = gguf_get_tensor_name(g, i);
        const ggml_tensor * t = ggml_get_tensor(meta, name);
        const bool blk  = strncmp(name, "blk.", 4) == 0;
        const bool head = strcmp(name, "output.weight") == 0;
        if (t == nullptr || (!blk && !head) || strstr(name, ".lora") != nullptr || t->ne[2] != 1 || t->ne[3] != 1 ||
                (t->ne[0] % 256) != 0 || (t->ne[1] % 16) != 0) {
            continue;
        }
        spans.push_back({ data0 + gguf_get_tensor_offset(g, i), (uint64_t) (t->ne[0] / 256) * (uint64_t) t->ne[1], name });
    }
    gguf_free(g);
    ggml_free(meta);
    if (spans.empty()) {
        say("no Q4_K weights");
        return 2;
    }

    std::atomic<bool>   failed{false};
    std::atomic<bool>   io_err{false};
    std::atomic<size_t> next{0};
    std::string         bad_name;
    std::atomic_flag    bad_set = ATOMIC_FLAG_INIT;
    auto worker = [&]() {
        FILE * f = fopen(path.c_str(), "rb");
        if (f == nullptr) {
            io_err = true;
            return;
        }
        constexpr size_t CHUNK = 65536; // blocks per read (9 MiB)
        std::vector<uint8_t> buf(CHUNK * Q4K_BLOCK);
        for (size_t s = next++; s < spans.size() && !failed && !io_err; s = next++) {
            const q4k_span & sp = spans[s];
            if (file_seek(f, sp.off) != 0) {
                io_err = true;
                break;
            }
            for (uint64_t b = 0; b < sp.n_blocks && !failed; b += CHUNK) {
                const size_t n = (size_t) std::min<uint64_t>(CHUNK, sp.n_blocks - b);
                if (fread(buf.data(), Q4K_BLOCK, n, f) != n) {
                    io_err = true;
                    break;
                }
                for (size_t k = 0; k < n; ++k) {
                    if (!q4k_block_uniform(buf.data() + k * Q4K_BLOCK)) {
                        if (!bad_set.test_and_set()) {
                            bad_name = sp.name;
                        }
                        failed = true;
                        break;
                    }
                }
            }
        }
        fclose(f);
    };
    const int nt = std::max(1, std::min<int>(n_threads, (int) spans.size()));
    std::vector<std::thread> th;
    for (int i = 0; i < nt; ++i) {
        th.emplace_back(worker);
    }
    for (auto & t : th) {
        t.join();
    }
    if (io_err) {
        say("read error in " + path);
        return -1;
    }
    if (failed) {
        say(bad_name + " has a 256 block with differing sub-block scales (or d * s0 not exact in f16)");
        return 0;
    }
    say(std::to_string(spans.size()) + " Q4_K weights uniform per 256");
    return 1;
}
