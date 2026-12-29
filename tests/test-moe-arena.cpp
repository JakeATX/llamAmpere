#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "../src/llama-moe-arena.h"
#include <stdexcept>
#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <cstring>
#include <vector>

static bool test_reclaimable_output(bool cuda = false) {
#ifndef _WIN32
    const char * temporary = std::getenv("TMPDIR");
    std::string name = std::string(temporary ? temporary : ".") + "/llama-moe-output-test-XXXXXX";
    std::vector<char> path(name.begin(), name.end());
    path.push_back(0);
    const char * directory = path.data();
    if (!mkdtemp(path.data())) { return false; }
    bool ok = true;
    {
        constexpr size_t bytes = 16ull << 20;
        llama_moe_output output(bytes, directory);
        auto * data = static_cast<uint32_t *>(output.data);
        for (size_t i = 0; i < bytes / sizeof(*data); ++i) { ok &= data[i] == 0; }
        // Cover arbitrary float bit patterns, including NaNs, without arithmetic.
        for (size_t i = 0; i < bytes / sizeof(*data); ++i) { data[i] = uint32_t(i * 2654435761u); }
        if (cuda) {
            ggml_backend_load_all();
            ggml_backend_t backend = ggml_backend_init_by_name("CUDA0", nullptr);
            if (!backend) { return false; }
            ggml_init_params params = { ggml_tensor_overhead(), nullptr, true };
            ggml_context * ctx = ggml_init(params);
            ggml_tensor * tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, bytes / sizeof(float));
            ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
            if (!buffer) { ggml_free(ctx); ggml_backend_free(backend); return false; }
            ggml_backend_tensor_set(tensor, data, 0, bytes);
            memset(data, 0, bytes);
            // Match the context's pageable D2H output copy and completion boundary.
            ggml_backend_tensor_get_async(backend, tensor, data, 0, bytes);
            ggml_backend_synchronize(backend);
            ggml_backend_buffer_free(buffer);
            ggml_free(ctx);
            ggml_backend_free(backend);
        }
        output.flush();
        ok &= !output.dirty;
        const size_t page_size = (size_t) sysconf(_SC_PAGESIZE);
        std::vector<unsigned char> resident(bytes / page_size);
        // Neighboring live rows must not refault when a completed range shares their page.
        output.release(page_size + 17, 3 * page_size);
        ok &= mincore(data, bytes, resident.data()) == 0;
        ok &= (resident[1] & 1) != 0 && (resident[4] & 1) != 0;
        ok &= (resident[2] & 1) == 0 && (resident[3] & 1) == 0;
        const bool boundary_resident = (resident[1] & 1) != 0 && (resident[4] & 1) != 0;
        printf("shared MTP boundary pages remain resident: %s\n", boundary_resident ? "OK" : "FAIL");
        output.release(6 * page_size + 17, 1);
        ok &= mincore(data, bytes, resident.data()) == 0;
        ok &= (resident[6] & 1) != 0;
        // A partial allocation tail remains resident, too.
        output.release(bytes - page_size + 17, page_size - 17);
        ok &= mincore(data, bytes, resident.data()) == 0;
        ok &= (resident.back() & 1) != 0;
        // Unaligned completed ranges may share pages. All bytes must survive refault.
        output.release(17, bytes / 2);
        output.release(bytes / 2, bytes - bytes / 2);
        output.release(0, bytes);
        output.release(bytes, 0);
        for (const auto & range : std::vector<std::pair<size_t, size_t>>{{bytes + 1, 0}, {bytes, 1}, {1, SIZE_MAX}}) {
            bool rejected_range = false;
            try { output.release(range.first, range.second); }
            catch (const std::out_of_range &) { rejected_range = true; }
            ok &= rejected_range;
        }
        ok &= mincore(data, bytes, resident.data()) == 0;
        for (unsigned char page : resident) { ok &= (page & 1) == 0; }
        ok &= madvise(data, bytes, MADV_DONTNEED) == 0;
        constexpr size_t chunk = 1ull << 20;
        for (size_t begin = 0; begin < bytes; begin += chunk) {
            for (size_t i = begin / 4; i < (begin + chunk) / 4; ++i) { ok &= data[i] == uint32_t(i * 2654435761u); }
            output.release(begin, chunk);
        }
        ok &= mincore(data, bytes, resident.data()) == 0;
        for (unsigned char page : resident) { ok &= (page & 1) == 0; }
        // A later verification row remains exact after the helper consumed its chunk.
        ok &= data[12345] == uint32_t(12345u * 2654435761u);
        data[0] = 0x7fc12345;
        output.dirty = true;
        output.release(0, sizeof(*data));
        output.flush();
        ok &= madvise(data, bytes, MADV_DONTNEED) == 0;
        ok &= data[0] == 0x7fc12345;
    }
    // The mapped file was unlinked immediately; destruction leaves no artifact.
    ok &= rmdir(directory) == 0;
    bool rejected = false;
    try { llama_moe_output invalid(4096, "/directory-that-does-not-exist/fnarena"); }
    catch (const std::runtime_error &) { rejected = true; }
    ok &= rejected;
    printf("reclaimable MTP original float bytes%s: %s\n", cuda ? " CUDA D2H" : "", ok ? "OK" : "FAIL");
    return ok;
#else
    return !cuda;
#endif
}

static bool test_sparse_arena() {
#ifndef _WIN32
    ggml_backend_load_all();
    ggml_backend_t backend = ggml_backend_init_by_name("CUDA0", nullptr);
    if (!backend) { return false; }
    const size_t page = (size_t) sysconf(_SC_PAGESIZE), bytes = 32 * page;
    llama_moe_arena arena(bytes);
    auto * data = static_cast<uint32_t *>(arena.data);
    for (size_t i = 0; i < bytes / sizeof(*data); ++i) { data[i] = uint32_t(i * 2654435761u); }
    arena.pin();
    ggml_init_params params = { ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, bytes / sizeof(float));
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) { ggml_free(ctx); ggml_backend_free(backend); return false; }
    ggml_backend_tensor_set(tensor, data, 0, bytes);
    bool ok = true;
    for (const auto & range : std::vector<std::pair<size_t, size_t>>{{bytes + 1, 0}, {bytes, 1}, {1, SIZE_MAX}}) {
        bool rejected = false;
        try { arena.discard({range}); } catch (const std::out_of_range &) { rejected = true; }
        ok &= rejected;
    }
    // The first two adjacent ranges jointly cover full pages; tiny tails do not.
    const size_t dropped = arena.discard({{10 * page + 1, 4 * page}, {page + 1, page},
                                         {2 * page + 1, 2 * page - 1}, {20 * page + 1, 1}});
    ok &= dropped == 5 * page;
    std::vector<unsigned char> resident(bytes / page);
    ok &= mincore(data, bytes, resident.data()) == 0;
    for (size_t p = 0; p < resident.size(); ++p) {
        const bool hole = (p >= 2 && p < 4) || (p >= 11 && p < 14);
        ok &= bool(resident[p] & 1) == !hole;
        if (!hole) {
            for (size_t i = p * page / 4; i < (p + 1) * page / 4; ++i) { ok &= data[i] == uint32_t(i * 2654435761u); }
        }
    }
    // CUDA rejects destinations that cross registered and unregistered pages.
    std::vector<uint32_t> staging(bytes / sizeof(*data));
    ggml_backend_tensor_get(tensor, staging.data(), 0, bytes);
    memcpy(data, staging.data(), bytes);
    arena.pin_restored();
    for (size_t i = 0; i < bytes / sizeof(*data); ++i) { ok &= data[i] == uint32_t(i * 2654435761u); }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
    printf("sparse expert arena exact cold pages and GPU restore: %s\n", ok ? "OK" : "FAIL");
    return ok;
#else
    return false;
#endif
}

// LLAMA_MOE_ARENA_THP=2: the arena must start on a 2 MiB boundary, hold written data, and unmap cleanly.
static bool test_thp_arena() {
#ifdef __linux__
    setenv("LLAMA_MOE_ARENA_THP", "2", 1);
    const size_t bytes = 64ull << 20;
    bool ok = true;
    {
        llama_moe_arena arena(bytes);
        ok &= ((uintptr_t) arena.data & ((2ull << 20) - 1)) == 0;
        auto * p = static_cast<uint8_t *>(arena.data);
        for (size_t i = 0; i < bytes; i += 4096) { p[i] = (uint8_t) (i >> 12); }
        for (size_t i = 0; i < bytes; i += 4096) { ok &= p[i] == (uint8_t) (i >> 12); }
        arena.report_thp();
    }
    unsetenv("LLAMA_MOE_ARENA_THP");
    {
        llama_moe_arena plain(bytes);
        static_cast<uint8_t *>(plain.data)[bytes - 1] = 1;
    }
    printf("THP arena alignment and data: %s\n", ok ? "OK" : "FAIL");
    return ok;
#else
    return true;
#endif
}

#ifdef __linux__
static void ram_write(const std::string & path, const std::string & text) {
    FILE * f = fopen(path.c_str(), "w");
    if (f) { fputs(text.c_str(), f); fclose(f); }
}
#endif

// The usable-RAM reader against fake /proc/meminfo and /sys/fs/cgroup trees.
static bool test_ram_view() {
#ifdef __linux__
    const char * temporary = std::getenv("TMPDIR");
    std::string name = std::string(temporary && *temporary ? temporary : "/tmp") + "/test-moe-arena-ram-XXXXXX";
    std::vector<char> tmpl(name.begin(), name.end());
    tmpl.push_back(0);
    const char * made = mkdtemp(tmpl.data());
    if (!made) { return false; }
    const std::string root = made;
    const uint64_t GiB = 1ull << 30;
    const std::string meminfo = root + "/meminfo";
    ram_write(meminfo, "MemTotal:       48000000 kB\nMemAvailable:   41943040 kB\n");
    const std::string mk = "mkdir -p '" + root + "/cg/a/b'";
    if (system(mk.c_str()) != 0) { return false; }
    bool ok = true;
    auto check = [&](bool cond, const char * what) {
        if (!cond) { printf("usable RAM reader: FAIL: %s\n", what); }
        ok &= cond;
    };
    // no group path, and a tree with no limit at any level: MemAvailable, as before
    check(llama_moe_arena::read_ram_view(meminfo, root + "/cg", "").available == 40 * GiB, "no group path");
    check(llama_moe_arena::read_ram_view(meminfo, root + "/cg", "").total == 48000000ull * 1024, "total = MemTotal, no group path");
    ram_write(root + "/cg/a/memory.max", "max\n");
    ram_write(root + "/cg/a/b/memory.max", "max\n");
    ram_write(root + "/cg/a/b/memory.current", "1073741824\n");
    auto view = llama_moe_arena::read_ram_view(meminfo, root + "/cg", "/a/b");
    check(view.available == 40 * GiB && view.group.empty() && view.cgroup == UINT64_MAX, "no limit at any level");
    // a limit on our own group: max - current + inactive_file + active_file (the group's page cache)
    ram_write(root + "/cg/a/b/memory.max", std::to_string(36 * GiB) + "\n");
    ram_write(root + "/cg/a/b/memory.current", std::to_string(10 * GiB) + "\n");
    ram_write(root + "/cg/a/b/memory.stat", "anon 1\ninactive_file " + std::to_string(4 * GiB) + "\nactive_file " +
            std::to_string(1 * GiB) + "\nshmem 7\n");
    view = llama_moe_arena::read_ram_view(meminfo, root + "/cg", "/a/b");
    check(view.available == 31 * GiB && view.cgroup == 31 * GiB && view.group == root + "/cg/a/b", "own group limit");
    // a group without memory.stat credits no page cache
    ram_write(root + "/cg/a/b/memory.stat", "");
    view = llama_moe_arena::read_ram_view(meminfo, root + "/cg", "/a/b");
    check(view.available == 26 * GiB, "own group limit, empty memory.stat");
    ram_write(root + "/cg/a/b/memory.stat", "inactive_file " + std::to_string(4 * GiB) + "\nactive_file " +
            std::to_string(1 * GiB) + "\n");
    // a looser limit than MemAvailable changes nothing
    ram_write(root + "/cg/a/b/memory.max", std::to_string(64 * GiB) + "\n");
    view = llama_moe_arena::read_ram_view(meminfo, root + "/cg", "/a/b");
    check(view.available == 40 * GiB && view.group.empty(), "looser limit");
    // a tighter parent wins, and memory.high counts as a limit
    ram_write(root + "/cg/a/memory.high", std::to_string(20 * GiB) + "\n");
    ram_write(root + "/cg/a/memory.current", std::to_string(12 * GiB) + "\n");
    view = llama_moe_arena::read_ram_view(meminfo, root + "/cg", "/a/b");
    check(view.available == 8 * GiB && view.group == root + "/cg/a", "tighter parent memory.high");
    check(view.limit == 20 * GiB && view.total == 20 * GiB, "RAMSAFE: the tightest group limit caps total");
    // usage over the limit gives 0 here, not a wrapped number (available_memory() then reports 1, "exhausted")
    ram_write(root + "/cg/a/memory.current", std::to_string(25 * GiB) + "\n");
    check(llama_moe_arena::read_ram_view(meminfo, root + "/cg", "/a/b").available == 0, "over the limit");
    // cgroup v1: other file names under <root>/memory, "no limit" is a huge number, and a parent limit binds too
    const std::string mk1 = "mkdir -p '" + root + "/v1/memory/docker/c'";
    if (system(mk1.c_str()) != 0) { return false; }
    const std::string own = root + "/v1/memory/docker/c", all = root + "/v1/memory";
    ram_write(own + "/memory.limit_in_bytes", "9223372036854771712\n");
    ram_write(own + "/memory.usage_in_bytes", std::to_string(10 * GiB) + "\n");
    view = llama_moe_arena::read_ram_view(meminfo, root + "/v1", "", "/docker/c");
    check(view.available == 40 * GiB && view.limit == UINT64_MAX && view.group.empty(), "v1: no limit");
    ram_write(own + "/memory.limit_in_bytes", std::to_string(16 * GiB) + "\n");
    ram_write(own + "/memory.stat", "inactive_file 1\nactive_file 1\ntotal_inactive_file " + std::to_string(3 * GiB) +
            "\ntotal_active_file " + std::to_string(1 * GiB) + "\n");
    view = llama_moe_arena::read_ram_view(meminfo, root + "/v1", "", "/docker/c");
    check(view.available == 10 * GiB && view.total == 16 * GiB && view.group == own, "v1: own group limit");
    // a mixed layout: the v2 path is there but has no memory files, the limit is in v1
    view = llama_moe_arena::read_ram_view(meminfo, root + "/v1", "/x/y", "/docker/c");
    check(view.available == 10 * GiB, "v1: mixed layout");
    // in a container the reported path is that of the host and does not exist: the mount itself is the own group
    ram_write(all + "/memory.limit_in_bytes", std::to_string(8 * GiB) + "\n");
    ram_write(all + "/memory.usage_in_bytes", std::to_string(2 * GiB) + "\n");
    view = llama_moe_arena::read_ram_view(meminfo, root + "/v1", "", "/docker/not-there");
    check(view.available == 6 * GiB && view.total == 8 * GiB && view.group == all, "v1: path of the host");
    std::string v2, v1;
    llama_moe_arena::parse_cgroup_paths("12:cpu,cpuacct:/a\n9:memory:/docker/c\n1:name=systemd:/b\n0::/u/v.scope (deleted)\n", v2, v1);
    check(v2 == "/u/v.scope" && v1 == "/docker/c", "group paths, mixed layout");
    llama_moe_arena::parse_cgroup_paths("4:hugetlb,memory:/m:n\n3:memory_x:/no", v2, v1);
    check(v2.empty() && v1 == "/m:n", "group paths, v1 only, last line without an end");
    llama_moe_arena::parse_cgroup_paths("0::/\n", v2, v1);
    check(v2 == "/" && v1.empty(), "group paths, v2 only");
    // no meminfo: unknown
    check(llama_moe_arena::read_ram_view(root + "/none", root + "/cg", "/a/b").available == 0, "no meminfo");
    const std::string rm = "rm -rf '" + root + "'";
    if (system(rm.c_str()) != 0) { ok = false; }
    printf("usable RAM reader: %s\n", ok ? "OK" : "FAIL");
    return ok;
#else
    return true;
#endif
}

// The live figures of this process (diagnostic for the capped-run gate, not a ctest case).
static int print_ram_now() {
#ifdef __linux__
    std::string rel;
    {
        FILE * f = fopen("/proc/self/cgroup", "r");
        char line[4096];
        while (f && fgets(line, sizeof(line), f)) {
            if (strncmp(line, "0::", 3) == 0) { rel = line + 3; while (!rel.empty() && rel.back() == '\n') { rel.pop_back(); } }
        }
        if (f) { fclose(f); }
        // same group as available_memory(): " (deleted)" stripped, none under LLAMA_RAM_AVAIL_SOURCE=meminfo
        const std::string deleted = " (deleted)";
        if (rel.size() > deleted.size() && rel.compare(rel.size() - deleted.size(), deleted.size(), deleted) == 0) {
            rel.resize(rel.size() - deleted.size());
        }
        const char * source = getenv("LLAMA_RAM_AVAIL_SOURCE");
        if (source && strcmp(source, "meminfo") == 0) { rel.clear(); }
    }
    const auto view = llama_moe_arena::read_ram_view("/proc/meminfo", "/sys/fs/cgroup", rel);
    printf("RAMNOW available_memory=%zu meminfo=%llu cgroup=%llu group=%s\n", llama_moe_arena::available_memory(),
            (unsigned long long) view.meminfo, (unsigned long long) view.cgroup, view.group.empty() ? "-" : view.group.c_str());
    return 0;
#else
    return 0;
#endif
}

// Exercise the original mixed IQ blocks with the arena's gate/up/down stride.
int main(int argc, char ** argv) {
    if (argc == 2 && strcmp(argv[1], "--ram") == 0) { return test_ram_view() ? 0 : 1; }
    if (argc == 2 && strcmp(argv[1], "--ram-now") == 0) { return print_ram_now(); }
    if (argc == 2 && strcmp(argv[1], "--cuda-output") == 0) { return test_reclaimable_output(true) ? 0 : 1; }
    if (argc == 2 && strcmp(argv[1], "--cuda-arena") == 0) { return test_sparse_arena() ? 0 : 1; }
    if (argc == 2 && strcmp(argv[1], "--thp") == 0) { return test_thp_arena() ? 0 : 1; }
    if (argc != 1) { return 2; }
    constexpr int64_t n_in = 256, n_out = 32, n_experts = 3;
    const ggml_type types[] = { GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ4_NL };
    size_t bytes[3], stride = 0;
    for (int role = 0; role < 3; ++role) {
        bytes[role] = ggml_row_size(types[role], n_in) * n_out;
        stride += bytes[role];
    }
    std::vector<float> values(n_in * n_out * n_experts), importance(n_in, 1.0f);
    ggml_init_params params = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 2);
    auto * packed_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), stride * n_experts);
    auto * arena_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), stride * n_experts);
    auto * packed = static_cast<uint8_t *>(ggml_backend_buffer_get_base(packed_buf));
    auto * arena = static_cast<uint8_t *>(ggml_backend_buffer_get_base(arena_buf));
    ggml_tensor * weights[2][3], * outputs[2][3];
    size_t bank_offset = 0, role_offset = 0;
    bool ok = test_reclaimable_output();
    // without a card nothing can be pinned, and a model with experts must load without the arena
    ggml_backend_reg_t cuda = ggml_backend_reg_by_name("CUDA");
    if (!cuda || ggml_backend_reg_dev_count(cuda) == 0) {
        const bool refused = !llama_moe_arena::pin_supported();
        printf("no card, no pinned memory: %s\n", refused ? "OK" : "FAIL");
        ok = ok && refused;
    }
    // Loading MTP layers is allowed for a trunk model. MTP-only expert banks
    // must not enter the trunk arena or make --moe-arena on reject the draft.
    ok &= llama_moe_arena::is_trunk_expert("blk.0.ffn_gate_exps.weight", 48);
    ok &= llama_moe_arena::is_trunk_expert("blk.47.ffn_down_exps.weight", 48);
    ok &= !llama_moe_arena::is_trunk_expert("blk.48.ffn_up_exps.weight", 48);
    ok &= llama_moe_arena::is_trunk_expert("blk.47.ffn_gate_up_exps.weight", 48);
    ok &= !llama_moe_arena::is_trunk_expert("blk.48.ffn_gate_up_exps.weight", 48);
    ok &= !llama_moe_arena::is_trunk_expert("blk.0.ffn_gate.weight", 48);
    ok &= !llama_moe_arena::is_trunk_expert("blk.-1.ffn_gate_exps.weight", 48);
    // The shared draft admits its layer as well as any trunk layers in the file.
    ok &= llama_moe_arena::is_trunk_expert("blk.48.ffn_up_exps.weight", 49);
    ok &= llama_moe_arena::is_trunk_expert("blk.47.ffn_up_exps.weight", 49);
    ok &= !llama_moe_arena::is_trunk_expert("blk.49.ffn_up_exps.weight", 49);
    ok &= !llama_moe_arena::is_trunk_expert("blk.-1.ffn_up_exps.weight", 49);
    ok &= !llama_moe_arena::is_trunk_expert("blk.48.ffn_up.weight", 49);
    for (int role = 0; role < 3; ++role) {
        for (size_t i = 0; i < values.size(); ++i) { values[i] = 0.2f * sinf(float(i + role * 17) * 0.013f); }
        const size_t written = ggml_quantize_chunk(types[role], values.data(), packed + bank_offset,
                0, n_out * n_experts, n_in, importance.data());
        ok &= written == bytes[role] * n_experts;
        for (int64_t expert = 0; expert < n_experts; ++expert) {
            memcpy(arena + expert * stride + role_offset, packed + bank_offset + expert * bytes[role], bytes[role]);
        }
        for (int layout = 0; layout < 2; ++layout) {
            auto * t = ggml_new_tensor_3d(ctx, types[role], n_in, n_out, n_experts);
            weights[layout][role] = t;
            if (layout) {
                t->nb[2] = stride;
                t->nb[3] = stride * n_experts;
            }
            ok &= ggml_backend_tensor_alloc(layout ? arena_buf : packed_buf, t,
                    layout ? arena + role_offset : packed + bank_offset) == GGML_STATUS_SUCCESS;
        }
        bank_offset += bytes[role] * n_experts;
        role_offset += bytes[role];
    }
    auto * acts = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_in, 1, 1);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 1);
    auto * graph = ggml_new_graph(ctx);
    for (int layout = 0; layout < 2; ++layout) {
        for (int role = 0; role < 3; ++role) {
            outputs[layout][role] = ggml_mul_mat_id(ctx, weights[layout][role], acts, ids);
            ggml_build_forward_expand(graph, outputs[layout][role]);
        }
    }
    auto * compute_buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    std::vector<float> activation(n_in);
    for (int64_t i = 0; i < n_in; ++i) { activation[i] = cosf(float(i) * 0.017f); }
    const int32_t selected[] = { 2, 0 };
    ggml_backend_tensor_set(acts, activation.data(), 0, activation.size() * sizeof(float));
    ggml_backend_tensor_set(ids, selected, 0, sizeof(selected));
    ok &= ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS;
    for (int role = 0; role < 3; ++role) {
        std::vector<float> reference(n_out * 2), actual(reference.size());
        ggml_backend_tensor_get(outputs[0][role], reference.data(), 0, reference.size() * sizeof(float));
        ggml_backend_tensor_get(outputs[1][role], actual.data(), 0, actual.size() * sizeof(float));
        ok &= reference == actual;
        for (float value : actual) { ok &= std::isfinite(value); }
    }
    ggml_backend_buffer_free(compute_buf);
    ggml_backend_buffer_free(arena_buf);
    ggml_backend_buffer_free(packed_buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
    ggml_quantize_free();
    printf("mixed-IQ expert arena CPU outputs: %s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
