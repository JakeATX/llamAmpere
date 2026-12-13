// Per-device CUDA host buffer types (QSA raw history, INKLSA host) must have a distinct name per device.
// llama's KV caches and model loader key their buffer-type -> context maps by name
// (ggml_backend_buft_comparator), so two devices sharing a name merge into one context: the second
// GPU's tensors were allocated as first-GPU mapped memory, which broke -sm layer at >= 1M context
// (GGML_ASSERT "LLAMA_QSA_POOL_Q8_ROT requires fused GGML_OP_QSA_POOL_UPDATE").
// Exits 77 (skip) without a CUDA device.

#include "ggml-backend.h"

#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <string>

struct buft_name_less {
    bool operator()(ggml_backend_buffer_type_t a, ggml_backend_buffer_type_t b) const {
        return std::strcmp(ggml_backend_buft_name(a), ggml_backend_buft_name(b)) < 0;
    }
};

int main() {
    ggml_backend_load_all();
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
    if (reg == nullptr || ggml_backend_reg_dev_count(reg) == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    using get_type_fn = ggml_backend_buffer_type_t (*)(ggml_backend_dev_t);
    int failures = 0;
    for (const char * fn_name : { "ggml_backend_cuda_qsa_raw_host_buffer_type", "ggml_backend_cuda_inklsa_host_buffer_type" }) {
        auto * get_type = reinterpret_cast<get_type_fn>(ggml_backend_reg_get_proc_address(reg, fn_name));
        if (get_type == nullptr) {
            std::printf("%s: not exported, skipped\n", fn_name);
            continue;
        }
        std::set<std::string> names;
        std::map<ggml_backend_buffer_type_t, int, buft_name_less> by_name;  // same ordering as the KV cache map
        const size_t n_dev = ggml_backend_reg_dev_count(reg);
        for (size_t i = 0; i < n_dev; ++i) {
            ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, i);
            ggml_backend_buffer_type_t buft = get_type(dev);
            if (buft == nullptr) {
                std::printf("FAIL %s: no buffer type for %s\n", fn_name, ggml_backend_dev_name(dev));
                ++failures;
                continue;
            }
            if (ggml_backend_buft_get_device(buft) != dev) {
                std::printf("FAIL %s: buffer type for %s reports device %s\n", fn_name, ggml_backend_dev_name(dev),
                            ggml_backend_dev_name(ggml_backend_buft_get_device(buft)));
                ++failures;
            }
            names.insert(ggml_backend_buft_name(buft));
            by_name.emplace(buft, (int) i);
            std::printf("%s: %s -> %s\n", fn_name, ggml_backend_dev_name(dev), ggml_backend_buft_name(buft));
        }
        if (names.size() != n_dev || by_name.size() != n_dev) {
            std::printf("FAIL %s: %zu devices but %zu distinct names (%zu name-keyed map entries)\n",
                        fn_name, n_dev, names.size(), by_name.size());
            ++failures;
        }
    }
    std::printf(failures ? "FAILED\n" : "OK\n");
    return failures ? 1 : 0;
}
