#include "llama.h"

int llama_perplexity(int argc, char ** argv);

int main(int argc, char ** argv) {
    llama_moe_routelog_allow();   // the only tool allowed to honour LLAMA_MOE_ROUTE_LOG (offline calibration runner)
    return llama_perplexity(argc, argv);
}
