#include "../src/llama-model-loader.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>

// A part of the file given back twice: what was put into the gap in between must stay
static void test_unmap_twice() {
    const size_t page = sysconf(_SC_PAGESIZE);
    FILE * file = tmpfile();
    if (!file) { throw std::runtime_error("no temporary file"); }
    const std::vector<unsigned char> bytes(8 * page + 100, 0x5a);
    const bool written = fwrite(bytes.data(), 1, bytes.size(), file) == bytes.size() && fflush(file) == 0;
    rewind(file);
    const auto is_mapped = [&](void * p) { unsigned char v; return mincore(p, 1, &v) == 0; };
    std::string err = written ? "" : "write";
    void * other = MAP_FAILED;
    if (err.empty()) {
        llama_file f(file);
        llama_mmap map(&f, 0);
        auto * base = (unsigned char *) map.addr();
        map.unmap_fragment(2 * page, 4 * page);
        other = mmap(base + 2 * page, 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
        if (other == MAP_FAILED) {
            err = "gap not usable";
        } else {
            memset(other, 0x77, 2 * page);
            map.unmap_fragment(0, 6 * page); // the whole front, as after the last tensor
            if (is_mapped(base) || is_mapped(base + 5 * page)) { err = "the front is still mapped"; }
            else if (!is_mapped(base + 2 * page) || !is_mapped(base + 3 * page)) { err = "memory of another owner was unmapped"; }
            else if (base[2 * page] != 0x77 || base[4 * page - 1] != 0x77) { err = "memory of another owner has changed"; }
            else if (!is_mapped(base + 6 * page) || base[8 * page + 99] != 0x5a) { err = "the tail is gone"; }
            map.unmap_fragment(0, map.size());
        }
    }
    if (err.empty() && !is_mapped(other)) { err = "memory of another owner went with the mapping"; }
    if (other != MAP_FAILED) { munmap(other, 2 * page); }
    fclose(file);
    if (!err.empty()) { throw std::runtime_error("a part unmapped twice: " + err); }
    puts("file mapping: a part unmapped twice leaves the memory put there in between PASS");
}
#endif

int main() {
    FILE * file = tmpfile();
    if (!file) { return 1; }
    try {
#ifdef __linux__
        test_unmap_twice();
#endif
        ggml_backend_cpu_reg();
        ggml_context_ptr ctx(ggml_init({ 1u << 20, nullptr, false }));
        gguf_context_ptr meta(gguf_init_empty());
        gguf_set_val_str(meta.get(), "general.architecture", "llama");
        for (const char * name : { "token_embd.weight", "output.weight" }) {
            auto * t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 64, 16);
            ggml_set_name(t, name);
            memset(t->data, 0x5a, ggml_nbytes(t));
            gguf_add_tensor(meta.get(), t);
        }
        auto * ai3 = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_AIT3_U2, 640, 16);
        if (GGML_TYPE_AIT3_U2 != 123 || strcmp(ggml_type_name(ai3->type), "ait3_u2") || ggml_type_size(ai3->type) != 242) {
            throw std::runtime_error("type 123 traits");
        }
        ggml_set_name(ai3, "blk.0.ffn_up_exps.weight");
        memset(ai3->data, 0x39, ggml_nbytes(ai3));
        gguf_add_tensor(meta.get(), ai3);
        if (!gguf_write_to_file_ptr(meta.get(), file, false)) { throw std::runtime_error("write fixture"); }
        fflush(file);
        fseek(file, 0, SEEK_END);
        std::vector<unsigned char> before(ftell(file)), after(before.size());
        rewind(file);
        if (fread(before.data(), 1, before.size(), file) != before.size()) { throw std::runtime_error("read fixture"); }
        for (bool private_dense : { false, true }) {
            rewind(file);
            std::vector<std::string> splits;
            llama_model_loader loader(nullptr, nullptr, nullptr, nullptr, "", splits, file, LLAMA_LOAD_MODE_MMAP, false, false, false, nullptr, nullptr);
            loader.init_mappings(false, nullptr, private_dense);
            for (const auto & entry : loader.weights_map) {
                const auto & w = entry.second;
                auto * expected = ggml_get_tensor(ctx.get(), entry.first.c_str());
                auto * mapped = (unsigned char *) loader.mappings.at(w.idx)->addr() + w.offs;
                if (w.tensor->type != expected->type || memcmp(mapped, expected->data, ggml_nbytes(expected))) {
                    throw std::runtime_error("mapped weight bytes or type differ");
                }
#ifdef __linux__
                if (private_dense && entry.first == "token_embd.weight") { mapped[0] ^= 0xff; }
#endif
            }
        }
        rewind(file);
        if (fread(after.data(), 1, after.size(), file) != after.size() || before != after) { throw std::runtime_error("fixture changed"); }
        ggml_moe_bank_onepath_set_live(true);
        if (!ggml_moe_bank_onepath_live()) { throw std::runtime_error("live flag set"); }
        ggml_moe_bank_onepath_set_live(false);
        if (ggml_moe_bank_onepath_live()) { throw std::runtime_error("live flag clear"); }
        puts("GGUF model mappings: plain/private request, F32 and type 123 bytes, unchanged file, atomic flag PASS");
    } catch (const std::exception & error) {
        fprintf(stderr, "%s\n", error.what());
        fclose(file);
        return 1;
    }
    fclose(file);
    return 0;
}
