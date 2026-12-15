#pragma once
// [KLM-TYPECOV] the two log line formats, in one place so tests/test-typecov.cpp (the parser) and path-log.cuh (the printer) cannot drift.
#define GGML_CUDA_PATHLOG_FMT "PATHLOG sink=%s type=%s n=%s tensor=%s ne=%lld,%lld\n"
#define GGML_CUDA_PATHFAM_FMT "PATHFAM fam=%s op=%s type=%s n=%s nx=%lld tensor=%s ne=%lld,%lld,%lld\n"
