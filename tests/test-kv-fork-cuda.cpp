#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstdio>
#include <stdexcept>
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
    using fail_fn = void (*)(ggml_backend_buffer_t, int, bool);
    auto * type = reinterpret_cast<type_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_cow_buffer_type"));
    auto * page_size = reinterpret_cast<page_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_elastic_page"));
    auto * alias = reinterpret_cast<alias_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_elastic_alias"));
    auto * fail = reinterpret_cast<fail_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_elastic_fail_next"));
    auto * buft = type ? type(ggml_backend_reg_dev_get(reg, 0)) : nullptr;
    if (!buft) {
        return 77;
    }
    GGML_ASSERT(page_size && alias && fail);

    ggml_backend_buffer_ptr probe(ggml_backend_buft_alloc_buffer(buft, 1));
    GGML_ASSERT(probe);
    const size_t page = page_size(probe.get());
    GGML_ASSERT(page > 0);
    GGML_ASSERT(ggml_backend_buft_get_alignment(buft) == page);
    probe.reset();

    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer(buft, 4*page));
    GGML_ASSERT(buffer);
    ggml_backend_ptr backend(ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr));
    GGML_ASSERT(backend);
    ggml_context_ptr ctx(ggml_init({3*ggml_tensor_overhead(), nullptr, true}));
    auto * tensor = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, 4*page);
    GGML_ASSERT(ggml_backend_tensor_alloc(buffer.get(), tensor, ggml_backend_buffer_get_base(buffer.get())) == GGML_STATUS_SUCCESS);
    auto * copy_src = ggml_view_1d(ctx.get(), tensor, 1, 2*page);
    auto * copy_dst = ggml_view_1d(ctx.get(), tensor, 1, page);
    GGML_ASSERT(ggml_backend_view_init(copy_src) == GGML_STATUS_SUCCESS);
    GGML_ASSERT(ggml_backend_view_init(copy_dst) == GGML_STATUS_SUCCESS);

    std::vector<uint8_t> initial(page, 42);
    const auto reset_aliases = [&] {
        ggml_backend_tensor_set(tensor, initial.data(), 0, page);
        GGML_ASSERT(alias(buffer.get(), 0, page, page));
        GGML_ASSERT(alias(buffer.get(), 0, 2*page, page));
        GGML_ASSERT(!alias(buffer.get(), 0, page, 2*page)); // overlapping virtual ranges
    };
    const auto check_byte = [&](size_t offset, uint8_t expected) {
        uint8_t actual = 0;
        ggml_backend_tensor_get(tensor, &actual, offset, sizeof(actual));
        GGML_ASSERT(actual == expected);
    };
    for (size_t writer : {size_t(0), page}) {
        reset_aliases();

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

    const uint8_t next[] = {99, 100};
    reset_aliases();
    ggml_backend_tensor_set_async(backend.get(), tensor, next, page, 1);
    ggml_backend_synchronize(backend.get());
    check_byte(0, 42);
    check_byte(page, 99);

    for (bool async : {false, true}) {
        reset_aliases();
        if (async) {
            ggml_backend_tensor_set_2d_async(backend.get(), tensor, next, 0, 1, 2, 2*page, 1);
            ggml_backend_synchronize(backend.get());
        } else {
            ggml_backend_tensor_set_2d(tensor, next, 0, 1, 2, 2*page, 1);
        }
        check_byte(0, 99);
        check_byte(page, 42);
        check_byte(2*page, 100);
    }

    reset_aliases();
    ggml_backend_tensor_set(tensor, next, 2*page, 1);
    ggml_backend_tensor_copy_async(backend.get(), backend.get(), copy_src, copy_dst);
    ggml_backend_synchronize(backend.get());
    check_byte(0, 42);
    check_byte(page, 99);
    check_byte(2*page, 99);

    reset_aliases();
    fail(buffer.get(), -1, true);
    bool refused = false;
    try {
        ggml_backend_tensor_set(tensor, next, page, 1);
    } catch (const std::runtime_error &) {
        refused = true;
    }
    GGML_ASSERT(refused);
    check_byte(0, 42);
    check_byte(page, 42);
    ggml_backend_tensor_set(tensor, next, page, 1);
    check_byte(0, 42);
    check_byte(page, 99);

    ggml_backend_tensor_set(tensor, next, 2*page, 1);
    ggml_backend_tensor_set(tensor, next + 1, 3*page, 1);
    fail(buffer.get(), 1, false);
    GGML_ASSERT(!alias(buffer.get(), 0, 2*page, 2*page));
    check_byte(2*page, 99);
    check_byte(3*page, 100);
    GGML_ASSERT(alias(buffer.get(), 0, 2*page, 2*page));
    check_byte(2*page, 42);
    check_byte(3*page, 99);

    reset_aliases();
    uint8_t queued_read = 0;
    ggml_backend_tensor_get_async(backend.get(), tensor, &queued_read, page, 1);
    GGML_ASSERT(alias(buffer.get(), page, 2*page, page));
    ggml_backend_tensor_set(tensor, next, page, 1);
    ggml_backend_synchronize(backend.get());
    GGML_ASSERT(queued_read == 42);
    check_byte(0, 42);
    check_byte(page, 99);
    check_byte(2*page, 42);
    std::printf("CUDA KV CoW: %zu-byte pages, parent and child writes preserve sibling data\n", page);
}
