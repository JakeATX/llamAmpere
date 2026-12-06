// HOSTKV08-INK: the shared host-to-device byte budget (ggml-h2d-budget.h). Pure host test, no model, no GPU.

#include "ggml-h2d-budget.h"

#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

int main() {
    const size_t MiB = 1024u * 1024u;
    const ggml_h2d_class LSA = GGML_H2D_CLASS_LSA_AHEAD;
    const ggml_h2d_class EXP = GGML_H2D_CLASS_EXPERT_PREFETCH;

    // off: everything is granted, nothing is counted
    ggml_h2d_budget_configure(0, 50);
    CHECK(!ggml_h2d_budget_on());
    ggml_h2d_budget_round();
    CHECK(ggml_h2d_budget_take(LSA, 123456789, 1000) == 123456789);
    CHECK(ggml_h2d_budget_take(EXP, 7, 0) == 7);
    ggml_h2d_budget_demand(5 * MiB);
    ggml_h2d_budget_stats s;
    ggml_h2d_budget_get_stats(&s);
    CHECK(s.rounds == 0 && s.demand_bytes == 0 && s.granted_bytes[0] == 0 && s.granted_bytes[1] == 0);

    // 16 MiB per round, 25% LSA: first round has no lending
    ggml_h2d_budget_configure(16 * MiB, 25);
    CHECK(ggml_h2d_budget_on());
    ggml_h2d_budget_round();
    CHECK(ggml_h2d_budget_take(LSA, 3 * MiB, MiB) == 3 * MiB);
    CHECK(ggml_h2d_budget_take(LSA, 3 * MiB, MiB) == 1 * MiB);        // 4 MiB share
    CHECK(ggml_h2d_budget_take(LSA, 1, 1) == 0);
    CHECK(ggml_h2d_budget_take(EXP, 5 * MiB + 17, 2 * MiB) == 4 * MiB); // whole units only
    CHECK(ggml_h2d_budget_take(EXP, 100 * MiB, MiB) == 8 * MiB);      // 12 MiB share
    CHECK(ggml_h2d_budget_take(EXP, MiB, MiB) == 0);

    // round 2: both classes used their whole share in round 1, so nothing is lent
    ggml_h2d_budget_round();
    CHECK(ggml_h2d_budget_take(LSA, 8 * MiB, MiB) == 4 * MiB);
    ggml_h2d_budget_demand(6 * MiB);                                  // never refused; comes off the next round
    CHECK(ggml_h2d_budget_take(EXP, 2 * MiB, MiB) == 2 * MiB);        // the expert class uses 2 of its 12

    // round 3: remainder 16 - 6 = 10 MiB -> LSA 2.5, EXP 7.5; the expert class used 2 last round, so LSA may also use
    // 7.5 - 2 = 5.5 MiB: 8 MiB in all
    ggml_h2d_budget_round();
    CHECK(ggml_h2d_budget_take(LSA, 100 * MiB, MiB / 2) == 8 * MiB);
    // the classes together never pass the remainder: 10 - 8 = 2 MiB left although the expert share is 7.5
    CHECK(ggml_h2d_budget_take(EXP, 100 * MiB, MiB / 2) == 2 * MiB);
    CHECK(ggml_h2d_budget_take(EXP, MiB, 1) == 0);

    // round 4: no demand in round 3 -> full 16 again; demand larger than the budget leaves nothing the round after
    ggml_h2d_budget_round();
    ggml_h2d_budget_demand(40 * MiB);
    ggml_h2d_budget_round();
    CHECK(ggml_h2d_budget_take(LSA, MiB, MiB) == 0);
    CHECK(ggml_h2d_budget_take(EXP, MiB, MiB) == 0);

    // 0% and 100% shares
    ggml_h2d_budget_configure(8 * MiB, 0);
    ggml_h2d_budget_round();
    CHECK(ggml_h2d_budget_take(LSA, MiB, MiB) == 0);
    CHECK(ggml_h2d_budget_take(EXP, 9 * MiB, MiB) == 8 * MiB);
    ggml_h2d_budget_configure(8 * MiB, 100);
    ggml_h2d_budget_round();
    CHECK(ggml_h2d_budget_take(EXP, MiB, MiB) == 0);
    CHECK(ggml_h2d_budget_take(LSA, 9 * MiB, MiB) == 8 * MiB);
    // an idle LSA class (Inkling presets without LSA) hands its share to the expert class from the second round on
    ggml_h2d_budget_configure(8 * MiB, 50);
    ggml_h2d_budget_round();
    CHECK(ggml_h2d_budget_take(EXP, 9 * MiB, MiB) == 4 * MiB);
    ggml_h2d_budget_round();
    CHECK(ggml_h2d_budget_take(EXP, 9 * MiB, MiB) == 8 * MiB);

    ggml_h2d_budget_get_stats(&s);
    CHECK(s.rounds == 2 && s.granted_bytes[1] == 12 * MiB && s.refused_bytes[1] == 6 * MiB && s.granted_bytes[0] == 0);
    ggml_h2d_budget_log();

    ggml_h2d_budget_configure(0, 50);
    printf("test-h2d-budget: OK\n");
    return 0;
}
