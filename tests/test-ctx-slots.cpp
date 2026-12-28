// slots of static per-context device counters: a slot belongs to one living key and goes back when the key is released (pure, no model)
#include "../ggml/src/ggml-cuda/ctx-slots.cuh"

#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s failed\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

int main() {
    static char keys[64];
    ggml_cuda_slot_table a("a", 16);
    ggml_cuda_slot_table b("b", 2);

    for (int i = 0; i < 16; ++i) {
        CHECK(a.get(&keys[i]) == i);
    }
    CHECK(a.get(&keys[3]) == 3);   // the same key keeps its slot
    CHECK(a.get(&keys[16]) == -1); // all in use
    CHECK(!ggml_cuda_slot_table::holds(&keys[16]));

    CHECK(b.get(&keys[3]) == 0);
    ggml_cuda_slot_table::release(&keys[3]); // from every table
    CHECK(!ggml_cuda_slot_table::holds(&keys[3]));
    CHECK(a.get(&keys[16]) == 3);  // a key that was refused before gets the free slot
    CHECK(b.get(&keys[5]) == 0);
    CHECK(ggml_cuda_slot_table::holds(&keys[5]));
    ggml_cuda_slot_table::release(&keys[40]); // never had one
    CHECK(a.get(&keys[41]) == -1);

    // many short-lived contexts, never the same address twice, beside one that lives on
    ggml_cuda_slot_table c("c", 16);
    static char many[1000];
    CHECK(c.get(&keys[0]) == 0);
    for (int i = 0; i + 1 < 1000; i += 2) {
        CHECK(c.get(&many[i]) == 1);
        CHECK(c.get(&many[i + 1]) == 2);
        ggml_cuda_slot_table::release(&many[i]);
        ggml_cuda_slot_table::release(&many[i + 1]);
    }
    CHECK(c.get(&keys[0]) == 0);
    printf("test-ctx-slots: OK\n");
    return 0;
}
