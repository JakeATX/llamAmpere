#include "../fattn-mma-vacc32.cuh"

DECL_VACC32_ALL(256);

// the two partial (stream chunk) cases the host code launches
template fattn_kernel_t ggml_cuda_fattn_vacc32_kernel<256, 256,  8, 8, true>(bool, bool);
template fattn_kernel_t ggml_cuda_fattn_vacc32_kernel<256, 256, 16, 4, true>(bool, bool);
