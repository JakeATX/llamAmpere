// CUDA crash flight recorder: ring wrap, labels, slot reuse and dump text (pure, no GPU)
#include "flight-recorder.h"

#include <string>

static int n_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++n_fail; } } while (0)

static ggml_cuda_flight_recorder rec;

static std::string dump() {
    std::string out;
    const char * path = "test-cuda-flight-recorder.tmp";
    FILE * f = fopen(path, "w+b");
    if (f == nullptr) {
        fprintf(stderr, "FAIL: cannot create %s\n", path);
        ++n_fail;
        return out;
    }
    rec.dump(f);
    rewind(f);
    for (int c; (c = fgetc(f)) != EOF;) {
        out += (char) c;
    }
    fclose(f);
    remove(path);
    return out;
}

static bool has(const std::string & s, const char * what) {
    return s.find(what) != std::string::npos;
}

int main() {
    ggml_tensor src = {};
    src.type  = GGML_TYPE_Q8_0;
    src.ne[0] = 4096;
    src.ne[1] = 256;
    ggml_tensor t = {};
    t.type  = GGML_TYPE_F32;
    t.op    = GGML_OP_MUL_MAT;
    t.ne[0] = 256;
    t.ne[1] = t.ne[2] = t.ne[3] = 1;
    t.src[0] = &src;

    int a = 0, b = 0;
    CHECK(rec.find(&a) == nullptr);
    rec.claim(&a, 1);
    rec.claim(&b, 0);
    CHECK(dump().empty()); // nothing dispatched yet

    ggml_cuda_flight_ring * ra = rec.find(&a);
    ggml_cuda_flight_ring * rb = rec.find(&b);
    CHECK(ra != nullptr && rb != nullptr && ra != rb);
    if (ra == nullptr || rb == nullptr) {
        return 1;
    }

    ra->set_label("mtp,stream_priority=high", strcspn("mtp,stream_priority=high", ","));
    for (int i = 0; i < GGML_CUDA_FLIGHT_NODES + 5; ++i) {
        snprintf(t.name, sizeof(t.name), "n%d.", i);
        ra->record(&t, GGML_CUDA_FLIGHT_EAGER, i, 100, 3);
    }
    ra->fused(4);

    const std::string s = dump();
    CHECK(has(s, "device 1") && has(s, "(mtp)") && has(s, "last 32 of 37"));
    CHECK(!has(s, "'n4.'") && has(s, "'n5.'") && has(s, "'n36.'"));
    CHECK(s.find("'n5.'") < s.find("'n36.'"));
    CHECK(has(s, "[  0] eager   node 36/100 rows 3 fused 4: MUL_MAT 'n36.' f32 [256,1,1,1] src0 q8_0 [4096,256]"));
    CHECK(!has(s, "device 0"));

    // no src0, a full-length name and an unlabeled context
    t.src[0] = nullptr;
    memset(t.name, 'x', sizeof(t.name));
    rb->record(&t, GGML_CUDA_FLIGHT_REPLAY, 99, 100, -1);
    const std::string s2 = dump();
    CHECK(has(s2, "device 0") && has(s2, "(unlabeled)") && has(s2, "replay"));
    CHECK(has(s2, (std::string(sizeof(t.name), 'x') + "' f32 [256,1,1,1]\n").c_str()));

    // a freed context is not printed, and its slot comes back empty
    rec.release(&a);
    CHECK(rec.find(&a) == nullptr && !has(dump(), "device 1"));
    int c = 0;
    rec.claim(&c, 2);
    CHECK(rec.find(&c) == ra && ra->label[0] == '\0' && !has(dump(), "device 2"));

    // more contexts than rings: the extra one is not recorded
    static char many[GGML_CUDA_FLIGHT_RINGS];
    for (char & m : many) {
        rec.claim(&m, 3);
    }
    CHECK(rec.find(&many[GGML_CUDA_FLIGHT_RINGS - 1]) == nullptr);

    if (n_fail) {
        fprintf(stderr, "%d check(s) FAILED\n", n_fail);
        return 1;
    }
    printf("OK\n");
    return 0;
}
