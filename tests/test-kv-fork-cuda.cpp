#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstdio>
#include <vector>

int main() {
    ggml_backend_load_all();
    auto * reg = ggml_backend_reg_by_name("CUDA");
    if (!reg || !ggml_backend_reg_dev_count(reg)) {
        return 77;
    }

    using type_fn = ggml_backend_buffer_type_t (*)(ggml_backend_dev_t);
    using page_fn = size_t (*)(ggml_backend_buffer_t);
    using alias_fn = bool (*)(ggml_backend_buffer_t, size_t, size_t, size_t);
    auto * type = reinterpret_cast<type_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_elastic_buffer_type"));
    auto * page_size = reinterpret_cast<page_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_elastic_page"));
    auto * alias = reinterpret_cast<alias_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_elastic_alias"));
    auto * buft = type ? type(ggml_backend_reg_dev_get(reg, 0)) : nullptr;
    if (!buft) {
        return 77;
    }
    GGML_ASSERT(page_size && alias);

    ggml_backend_buffer_ptr probe(ggml_backend_buft_alloc_buffer(buft, 1));
    GGML_ASSERT(probe);
    const size_t page = page_size(probe.get());
    GGML_ASSERT(page > 0);
    probe.reset();

    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer(buft, 3*page));
    GGML_ASSERT(buffer);
    ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead(), nullptr, true}));
    auto * tensor = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, 3*page);
    GGML_ASSERT(ggml_backend_tensor_alloc(buffer.get(), tensor, ggml_backend_buffer_get_base(buffer.get())) == GGML_STATUS_SUCCESS);

    std::vector<uint8_t> initial(page, 42);
    for (size_t writer : {size_t(0), page}) {
        ggml_backend_tensor_set(tensor, initial.data(), 0, page);
        GGML_ASSERT(alias(buffer.get(), 0, page, page));
        GGML_ASSERT(alias(buffer.get(), 0, 2*page, page));
        GGML_ASSERT(!alias(buffer.get(), 0, page, 2*page)); // overlapping virtual ranges

        // Exercise the same batched write entry point as host checkpoint restore.
        const uint8_t next = 99;
        const size_t size = sizeof(next);
        const size_t zero = 0;
        ggml_backend_tensor_set_n(&tensor, &next, &writer, &size, &zero, 1);
        for (size_t offset : {size_t(0), page, 2*page}) {
            uint8_t bytes[2] = {};
            ggml_backend_tensor_get(tensor, bytes, offset, sizeof(bytes));
            GGML_ASSERT(bytes[0] == (offset == writer ? next : initial[0]) && bytes[1] == initial[1]);
        }
    }
    std::printf("CUDA KV CoW: %zu-byte pages, parent and child writes preserve sibling data\n", page);
}
