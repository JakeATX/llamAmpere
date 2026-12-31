// Offline name and shape check of the safetensors importers: no weights needed.
// usage: test-fitq-names MODEL_DIR WANTED   (run through tests/fitq-names.py)
// WANTED lines: target type ne0 ne1 ne2 (type: fitq, rows, plain or absent)
// Output: one "used NAME" line for every checkpoint name the importer looked up, "bad ..." lines
// for every difference.
#include "../src/llama-safetensors-muse-glimmer.h"
#include "../src/llama-safetensors-qwen4exp.h"
#include "../src/llama-safetensors-metadata.h"

#include <cstdio>
#include <fstream>
#include <memory>
#include <set>
#include <string>

int main(int argc, char ** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s MODEL_DIR WANTED\n", argv[0]);
        return 2;
    }
    try {
        const auto config = llama_safetensors_read_model_config(argv[1]);
        std::set<std::string> used;
        llama_safetensors_find_trace = &used;
        std::unique_ptr<llama_safetensors_importer> importer;
        if (llama_safetensors_muse_glimmer_importer::probe(config)) {
            importer = std::make_unique<llama_safetensors_muse_glimmer_importer>(argv[1], config);
        } else {
            importer = std::make_unique<llama_safetensors_qwen4exp_importer>(argv[1], config);
        }
        gguf_free(importer->build_metadata());

        std::ifstream wanted(argv[2]);
        std::string target, kind;
        int64_t e0, e1, e2;
        int n = 0, bad = 0;
        while (wanted >> target >> kind >> e0 >> e1 >> e2) {
            ggml_type type = GGML_TYPE_COUNT;
            std::array<int64_t, GGML_MAX_DIMS> ne = { 0, 0, 0, 0 };
            const bool found = importer->describe(target, type, ne);
            n++;
            bool ok = found == (kind != "absent");
            if (ok && found) {
                const bool fitq = kind == "fitq" || kind == "rows";
                const ggml_type want = kind == "fitq" ? GGML_TYPE_FITQ : GGML_TYPE_FITQ_ROWS;
                ok = fitq ? type == want && ne[0] == e0 && ne[1] == e1 && ne[2] == e2 && ne[3] > 0 :
                            !ggml_type_is_fitq(type) && ne[0]*ne[1]*ne[2]*ne[3] == e0*e1*e2;
            }
            if (!ok) {
                bad++;
                printf("bad %s: wanted %s %lld %lld %lld, got %s %lld %lld %lld %lld\n", target.c_str(), kind.c_str(),
                       (long long) e0, (long long) e1, (long long) e2, found ? ggml_type_name(type) : "nothing",
                       (long long) ne[0], (long long) ne[1], (long long) ne[2], (long long) ne[3]);
            } else if (found && ggml_type_is_fitq(type)) {
                printf("bytes %s %lld\n", target.c_str(), (long long) ne[3]*256);
            }
        }
        for (const auto & name : used) {
            printf("used %s\n", name.c_str());
        }
        printf("checked %d bad %d\n", n, bad);
        return bad || !n ? 1 : 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
