// Small POSIX shims for the tests that build on Windows (MSVC has no setenv, unsetenv or __builtin_popcount).
// A no-op on Linux and macOS.
#pragma once

#include <cstdlib>

#if defined(_WIN32) && !defined(__MINGW32__)
static inline int setenv(const char * name, const char * value, int) { return _putenv_s(name, value); }
static inline int unsetenv(const char * name) { return _putenv_s(name, ""); }
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#define __builtin_popcount(x) ((int) __popcnt((unsigned int) (x)))
#endif
