#pragma once

// fork (KVCAL): which graph node carries the attention input the SJ-KVaRN transform sees. Qwen 3.5/3.6 dense and MoE
// (and models using build_qkv) name the post-RoPE Q/K "Qcur-N"/"Kcur-N" (op ROPE; the pre-norm projections carry the
// same name) and name V "Vcur-N" on the projection and again on its [D, n_head_kv, T] reshape(s). Other naming schemes
// (e.g. Gemma 4: Qcur_pos/Kcur_pos/Vcur_normed) are not recognised and collect stops with an error.

#include "ggml.h"

#include <cstdlib>
#include <cstring>

namespace kvcal {

// 0 = Q, 1 = K, 2 = V, -1 = not a capture node; il = layer
inline int classify(const ggml_tensor * t, int & il) {
    const char * nm = t->name;
    const char * dash = strrchr(nm, '-');
    if (dash == nullptr || dash[1] == '\0') { return -1; }
    char * end = nullptr;
    il = (int) strtol(dash + 1, &end, 10);
    if (*end != '\0') { return -1; }
    const size_t len = (size_t) (dash - nm);
    if (len != 4 || (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16) || ggml_n_dims(t) != 3 || t->ne[3] != 1) { return -1; }
    if (memcmp(nm, "Qcur", 4) == 0 && t->op == GGML_OP_ROPE) { return 0; }
    if (memcmp(nm, "Kcur", 4) == 0 && t->op == GGML_OP_ROPE) { return 1; }
    // V: the first 3-D node named Vcur-N; a reshape of an already 3-D Vcur-N is the same data and is skipped
    if (memcmp(nm, "Vcur", 4) == 0) {
        const ggml_tensor * s = t->src[0];
        const bool dup = s != nullptr && strcmp(s->name, nm) == 0 && ggml_n_dims(s) == 3;
        return dup ? -1 : 2;
    }
    return -1;
}

} // namespace kvcal
