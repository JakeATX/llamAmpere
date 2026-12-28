#pragma once

// Memory a file keeps per backend context, or per stream of one, in a table of its own. The destructor of the context calls every
// registered function for each of its streams and then for itself, after their launches are done and while no context captures a
// graph. Without that a server that sleeps and wakes leaves these buffers behind at every wake, and a new context at the address of
// an old one finds the state of the old one.
//
// The list and the tables behind it are never destroyed: a context can outlive the static objects of this library at process exit.

#include <mutex>
#include <vector>

class ggml_cuda_ctx_release {
public:
    typedef void (*fn_t)(const void * key); // frees what belongs to this key, if anything

    explicit ggml_cuda_ctx_release(const fn_t fn) {
        std::lock_guard<std::mutex> lock(mtx());
        fns().push_back(fn);
    }

    static void run(const void * key) {
        std::lock_guard<std::mutex> lock(mtx());
        for (const fn_t fn : fns()) {
            fn(key);
        }
    }

private:
    static std::mutex & mtx() {
        static std::mutex * m = new std::mutex;
        return *m;
    }
    static std::vector<fn_t> & fns() {
        static std::vector<fn_t> * v = new std::vector<fn_t>;
        return *v;
    }
};
