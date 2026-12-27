#pragma once

// GGML_CUDA_AMP_MOE_ROWS=<n>: a graph with experts and more than n tokens keeps the launches from before 1.0 for its prompt rows
// (AMP_FA_FEW, AMP_FA_REC, AMP_SJP_ROWS, AMP_SJP_FUSE, AMP_MTN, AMP_MM_PAIR, AMP_SUM_NORM, MMQ_ID_JAVG); 0 (default) = no limit.
// Set for the graph that this thread orders or computes (ggml-cuda.cu)
extern thread_local bool g_cuda_amp_held;
