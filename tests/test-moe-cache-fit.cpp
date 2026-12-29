#include "fit.h"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

static int failures = 0;

static void expect(bool condition, const char * message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        failures++;
    }
}

static common_moe_cache_fit_shape_input shape(
        enum ggml_type type,
        size_t expert_size,
        size_t tensor_bytes,
        size_t scratch_bytes,
        size_t pool_bytes,
        bool cacheable = true) {
    return {type, expert_size, tensor_bytes, scratch_bytes, pool_bytes, cacheable};
}

int main() {
    constexpr size_t MiB = 1024*1024;

    const std::vector<common_moe_cache_fit_shape_input> one_pool = {
        shape(GGML_TYPE_Q4_0, MiB, 128*MiB, MiB/4, MiB),
    };

    {
        const std::vector<common_moe_cache_fit_device_input> devices = {
            {0, 860, 10*(int64_t)MiB, 2*MiB},
            {1, 860, 10*(int64_t)MiB, 2*MiB},
        };
        const common_moe_cache_fit_result result = common_moe_cache_plan_fit(
                devices, one_pool, MiB, 4*MiB, 2);
        expect(result.feasible, "two devices should satisfy the pool floor");
        expect(result.devices.size() == 2, "two physical devices should remain distinct");
        expect(result.minimum_device_bytes == 5*MiB/4, "scratch and pool bytes should be combined");
        expect(result.cache_bytes == 8*MiB, "fixed budget should cap each device");
    }

    {
        const size_t minimum = 5*MiB/4;
        const std::vector<common_moe_cache_fit_device_input> exact = {
            {0, 860, (int64_t)(2*MiB + MiB + minimum), 2*MiB},
        };
        const common_moe_cache_fit_result at_boundary = common_moe_cache_plan_fit(
                exact, one_pool, MiB, 0, 1);
        expect(at_boundary.feasible, "a cache equal to the complete pool floor should be usable");
        expect(at_boundary.cache_bytes == minimum, "the pool boundary should preserve all available bytes");

        std::vector<common_moe_cache_fit_device_input> below = exact;
        below[0].free_bytes--;
        expect(!common_moe_cache_plan_fit(below, one_pool, MiB, 0, 1).feasible,
                "one byte below the pool floor should be rejected");
    }

    {
        const std::vector<common_moe_cache_fit_device_input> devices = {
            {0, 860, 12*(int64_t)MiB, 0},
        };
        const common_moe_cache_fit_result result = common_moe_cache_plan_fit(
                devices, one_pool, 0, 0, 1, 8*MiB);
        expect(result.feasible, "an automatic slab floor should be usable at its boundary");
        expect(result.minimum_device_bytes == 8*MiB + MiB/4,
                "the automatic slab floor should replace a smaller pool inventory");

        std::vector<common_moe_cache_fit_device_input> below = devices;
        below[0].free_bytes = (int64_t)result.minimum_device_bytes - 1;
        expect(!common_moe_cache_plan_fit(below, one_pool, 0, 0, 1, 8*MiB).feasible,
                "one byte below the automatic slab floor should be rejected");
    }

    {
        const std::vector<common_moe_cache_fit_device_input> aliases = {
            {7, 860, 10*(int64_t)MiB, 2*MiB},
            {7, 750, 10*(int64_t)MiB, 3*MiB},
        };
        const common_moe_cache_fit_result result = common_moe_cache_plan_fit(
                aliases, one_pool, MiB, 0, 1);
        expect(result.feasible, "one physical device represented by aliases should be usable once");
        expect(result.devices.size() == 1, "logical aliases should be deduplicated");
        expect(result.devices[0].cache_bytes == 4*MiB, "aliases must not duplicate physical free memory");
        expect(result.devices[0].compute_capability == 750, "alias policy should use the conservative capability");
        expect(!common_moe_cache_plan_fit(aliases, one_pool, MiB, 0, 2).feasible,
                "aliases must not satisfy a two-device hardware policy");
    }

    {
        constexpr size_t GiB = 1024*MiB;
        for (size_t margin : {300*MiB, 800*MiB, 3*GiB, 5*GiB}) {
            const std::vector<common_moe_cache_fit_device_input> devices = {
                {0, 860, 8*(int64_t)GiB, 2*GiB, margin},
            };
            const size_t reserve = margin > 3*GiB ? margin : 3*GiB;
            const auto result = common_moe_cache_plan_fit(devices, one_pool, 3*GiB, 0, 1);
            expect(result.feasible && result.devices.size() == 1, "fit and cache headroom should leave a usable pool");
            if (result.devices.size() == 1) {
                expect(result.devices[0].reserve_bytes == reserve, "larger fit or provider reserve should win");
                expect(result.cache_bytes == 6*GiB - reserve, "fit must charge shared free-memory headroom only once");
            }
            const auto capped = common_moe_cache_plan_fit(devices, one_pool, 3*GiB, 64*MiB, 1);
            expect(capped.feasible && capped.cache_bytes == 64*MiB, "explicit pool budget still wins after headroom");
        }

        const size_t minimum = 5*MiB/4;
        std::vector<common_moe_cache_fit_device_input> boundary = {
            {0, 860, (int64_t)(2*GiB + 3*GiB + minimum), 2*GiB, 800*MiB},
        };
        const auto exact = common_moe_cache_plan_fit(boundary, one_pool, 3*GiB, 0, 1);
        expect(exact.feasible && exact.cache_bytes == minimum, "overlapping headroom must not reject a complete pool at its exact boundary");
        boundary[0].free_bytes--;
        expect(!common_moe_cache_plan_fit(boundary, one_pool, 3*GiB, 0, 1).feasible, "one byte below the shared-headroom pool floor must fail");
        for (size_t margin : {6*GiB, std::numeric_limits<size_t>::max()}) {
            boundary[0] = {0, 860, 8*(int64_t)GiB, 2*GiB, margin};
            expect(!common_moe_cache_plan_fit(boundary, one_pool, 3*GiB, 0, 1).feasible, "exhausted or hostile fit margin must fail without unsigned wrap");
        }
    }

    {
        const std::vector<common_moe_cache_fit_device_input> aliases = {
            {7, 860, 11*(int64_t)MiB, 2*MiB, 2*MiB},
            {7, 750, 10*(int64_t)MiB, 3*MiB, 3*MiB},
        };
        for (const auto & devices : {aliases, std::vector<common_moe_cache_fit_device_input>{aliases[1], aliases[0]}}) {
            const auto result = common_moe_cache_plan_fit(devices, one_pool, MiB, 0, 1);
            expect(result.feasible && result.devices.size() == 1 && result.cache_bytes == 2*MiB,
                    "aliases must combine used bytes, keep minimum free bytes and charge the largest margin once in either order");
        }
        const std::vector<common_moe_cache_fit_device_input> distinct = {
            {0, 860, 10*(int64_t)MiB, 2*MiB, 2*MiB},
            {1, 860, 10*(int64_t)MiB, 2*MiB, 3*MiB},
        };
        const auto result = common_moe_cache_plan_fit(distinct, one_pool, MiB, 0, 2);
        expect(result.feasible && result.devices.size() == 2 && result.cache_bytes == 11*MiB, "distinct cards keep independent fit floors");
    }

    {
        const std::vector<common_moe_cache_fit_shape_input> mixed = {
            shape(GGML_TYPE_Q4_0, MiB, 100*MiB, MiB, 2*MiB),
            shape(GGML_TYPE_Q4_0, MiB, 100*MiB, MiB/2, 3*MiB),
            shape(GGML_TYPE_Q8_0, 2*MiB, 100*MiB, MiB/2, 4*MiB),
        };
        const std::vector<common_moe_cache_fit_device_input> devices = {
            {0, 860, 10*(int64_t)MiB, MiB},
        };
        const common_moe_cache_fit_result result = common_moe_cache_plan_fit(devices, mixed, MiB, 0, 1);
        expect(result.feasible, "mixed complete pool shapes should be usable");
        expect(result.minimum_device_bytes == 8*MiB,
                "duplicate pool shapes should use their maximum floor instead of summing");
        expect(result.expert_bytes == 300*MiB, "all routed expert bytes should be inventoried");

        std::vector<common_moe_cache_fit_shape_input> unsupported = mixed;
        unsupported[2].cacheable = false;
        expect(!common_moe_cache_plan_fit(devices, unsupported, MiB, 0, 1).feasible,
                "partially unsupported routed weights should reject global cache placement");
    }

    {
        const std::vector<common_moe_cache_fit_device_input> devices = {
            {0, 860, 128*(int64_t)MiB, 0},
        };
        const std::vector<common_moe_cache_fit_shape_input> aggregated = {
            shape(GGML_TYPE_Q4_0, MiB, 16*MiB, MiB/4, 64*MiB),
            shape(GGML_TYPE_Q4_0, MiB, 49*MiB, MiB/2, 64*MiB),
        };
        const common_moe_cache_fit_result result = common_moe_cache_plan_fit(
                devices, aggregated, 0, 0, 1);
        expect(result.feasible, "small tensors should satisfy a shared pool floor in aggregate");
        expect(result.minimum_device_bytes == 64*MiB + MiB/2,
                "an aggregate pool should retain its largest scratch requirement");

        const std::vector<common_moe_cache_fit_shape_input> underfilled = {
            aggregated.front(),
        };
        expect(!common_moe_cache_plan_fit(devices, underfilled, 0, 0, 1).feasible,
                "a shape with too few aggregate entries should remain ineligible");
    }

    {
        // 28 layers of 512 experts in tiers, the first tier with 2 experts per layer in a type that no other tier has: 56 experts, a pool needs 64
        const std::vector<common_moe_cache_fit_device_input> devices = {
            {0, 860, 20*1024*(int64_t)MiB, 4*1024*MiB},
        };
        std::vector<common_moe_cache_fit_shape_input> tiers;
        for (int il = 0; il < 28; ++il) {
            tiers.push_back(shape(GGML_TYPE_MXFP4, 2*MiB,   2*2*MiB, MiB/2, 64*2*MiB));
            tiers.push_back(shape(GGML_TYPE_AIT3V,   MiB, 300*MiB,   MiB/4, 64*MiB));
            tiers.push_back(shape(GGML_TYPE_AIT2V,   MiB, 210*MiB,   MiB/4, 64*MiB));
        }
        const common_moe_cache_fit_result result = common_moe_cache_plan_fit(devices, tiers, 0, 0, 1);
        expect(result.feasible, "a tier with too few experts for a pool must fall out of the cache, not the model");
        expect(result.minimum_device_bytes == 128*MiB + MiB/4, "a tier outside the cache needs no pool and no scratch");
        expect(result.expert_bytes == (size_t) 28*514*MiB, "a tier outside the cache still counts as expert weights");

        std::vector<common_moe_cache_fit_shape_input> unsupported = tiers;
        unsupported[0].cacheable = false;
        expect(!common_moe_cache_plan_fit(devices, unsupported, 0, 0, 1).feasible, "a type the cache cannot hold still rejects the placement");

        // the small pool is a large part of the experts: refused as before
        const std::vector<common_moe_cache_fit_shape_input> half = {
            shape(GGML_TYPE_MXFP4, 2*MiB,  60*2*MiB, MiB/2, 64*2*MiB),
            shape(GGML_TYPE_AIT3V,   MiB, 128*MiB,   MiB/4, 64*MiB),
        };
        expect(!common_moe_cache_plan_fit(devices, half, 0, 0, 1).feasible, "a large part of the experts outside the cache rejects the placement");
    }

    {
        const std::vector<common_moe_cache_fit_device_input> devices = {
            {0, 860, 16*(int64_t)MiB, MiB},
        };
        const std::vector<common_moe_cache_fit_shape_input> tensor_overflow = {
            shape(GGML_TYPE_Q4_0, MiB, std::numeric_limits<size_t>::max(), 0, MiB),
            shape(GGML_TYPE_Q4_0, MiB, 1, 0, MiB),
        };
        expect(!common_moe_cache_plan_fit(devices, tensor_overflow, MiB, 0, 1).feasible,
                "expert inventory overflow should fail closed");

        const std::vector<common_moe_cache_fit_shape_input> pool_overflow = {
            shape(GGML_TYPE_Q4_0, MiB, MiB, std::numeric_limits<size_t>::max(), 1),
        };
        expect(!common_moe_cache_plan_fit(devices, pool_overflow, MiB, 0, 1).feasible,
                "pool inventory overflow should fail closed");

        const std::vector<common_moe_cache_fit_device_input> used_overflow = {
            {0, 860, std::numeric_limits<int64_t>::max(), (size_t)std::numeric_limits<int64_t>::max()},
            {0, 860, std::numeric_limits<int64_t>::max(), 1},
        };
        expect(!common_moe_cache_plan_fit(used_overflow, one_pool, MiB, 0, 1).feasible,
                "aliased projected usage overflow should fail closed");
    }

    expect(!common_moe_cache_plan_fit({}, one_pool, MiB, 0, 1).feasible,
            "an empty eligible device set should be rejected");

    // Multi-GPU balanced dense-layer split planner tests (issue #123)
    {
        constexpr int64_t GiB = 1024ll * (int64_t) MiB;

        const auto sym = common_moe_cache_plan_layer_split(41, { 10 * GiB, 10 * GiB });
        expect(sym.size() == 2 && sym[0] + sym[1] == 41 && sym[0] == 21 && sym[1] == 20,
                "symmetric 2-GPU layer split should divide layers evenly");

        const auto asym = common_moe_cache_plan_layer_split(41, { 8 * GiB, 12 * GiB });
        expect(asym.size() == 2 && asym[0] + asym[1] == 41 && asym[0] == 16 && asym[1] == 25,
                "asymmetric 2-GPU layer split should follow spare VRAM ratio (8:12 -> 16:25)");

        const auto tri = common_moe_cache_plan_layer_split(48, { 8 * GiB, 10 * GiB, 12 * GiB });
        expect(tri.size() == 3 && tri[0] + tri[1] + tri[2] == 48 && tri[0] == 13 && tri[1] == 16 && tri[2] == 19,
                "3-GPU heterogeneous layer split should follow spare VRAM ratio");

        const auto skip_zero = common_moe_cache_plan_layer_split(40, { 0, 8 * GiB, -5 * GiB, 8 * GiB });
        expect(skip_zero.size() == 4 && skip_zero[0] == 0 && skip_zero[1] == 20 && skip_zero[2] == 0 && skip_zero[3] == 20,
                "zero/negative weight GPUs should receive 0 layers while active GPUs split evenly");

        const auto min_one = common_moe_cache_plan_layer_split(10, { 100 * MiB, 100 * GiB });
        expect(min_one.size() == 2 && min_one[0] == 1 && min_one[1] == 9,
                "small positive-weight GPU should still receive at least 1 layer when total_layers >= active GPUs");

        const auto fewer = common_moe_cache_plan_layer_split(1, { 8 * GiB, 12 * GiB });
        expect(fewer.size() == 2 && fewer[0] == 0 && fewer[1] == 1,
                "fewer layers than GPUs should assign to the roomiest GPU");

        expect(common_moe_cache_plan_layer_split(40, { 0, -1 }).empty(),
                "all non-positive weights should return empty split");
        expect(common_moe_cache_plan_layer_split(0, { 8 * GiB, 8 * GiB }).empty(),
                "zero total layers should return empty split");

        // DeepSeek-V4.1 Layer-20 KV-source boundary snapping (L0..19 GPU0, L20..39 + output GPU1)
        auto dsv41 = common_moe_cache_plan_layer_split(41, { 10 * GiB, 10 * GiB });
        expect(common_moe_cache_snap_dsv41_layer_split(dsv41, 40) && dsv41[0] == 20 && dsv41[1] == 21,
                "DeepSeek-V4.1 symmetric 2-GPU split [21, 20] should snap to [20, 21] (L0..19 / L20..39+out)");
        expect(!common_moe_cache_snap_dsv41_layer_split(dsv41, 40),
                "already-snapped [20, 21] split should report no change");

        std::vector<uint32_t> dsv41_sparse = { 0, 21, 0, 20 };
        expect(common_moe_cache_snap_dsv41_layer_split(dsv41_sparse, 40) &&
                dsv41_sparse[0] == 0 && dsv41_sparse[1] == 20 && dsv41_sparse[2] == 0 && dsv41_sparse[3] == 21,
                "DeepSeek-V4.1 snap should handle 2 active GPUs among 4 devices");

        std::vector<uint32_t> other_layers = { 25, 24 };
        expect(!common_moe_cache_snap_dsv41_layer_split(other_layers, 48) && other_layers[0] == 25,
                "non-40-layer models should not be snapped by DeepSeek-V4.1 Layer-20 rule");
    }

    if (failures != 0) {
        std::fprintf(stderr, "%d MoE cache fit tests failed\n", failures);
        return 1;
    }
    std::printf("MoE cache fit tests passed\n");
    return 0;
}
