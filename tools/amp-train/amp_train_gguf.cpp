#include "amp_train_internal.h"

#include "ggml-ai4-decode.h"
#include "ggml-ai8h.h"
#include "ggml-aif25v3.h"
#include "ggml-aif35v3.h"
#include "ggml-aif25.h"
#include "ggml-aif175.h"
#include "ggml-ait.h"
#include "gguf.h"
#include "llama-ait-format.h"

#include <cerrno>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#  define AMP_HAS_POSIX_MMAP 1
#else
#  define AMP_HAS_POSIX_MMAP 0
#endif

struct amp_gguf_handle {
    gguf_context * ctx = nullptr;
    ggml_context * ggml_ctx = nullptr;
    std::string    arch;
    uint64_t       data_offset = 0;
    uint64_t       file_size   = 0;
#if AMP_HAS_POSIX_MMAP
    int            fd          = -1;
    void *         mapped      = nullptr;
#else
    std::vector<uint8_t> file_buf;
#endif
    std::vector<std::string> tensor_names;
    std::vector<amp_tensor_info_t> tensors;

    ~amp_gguf_handle() {
#if AMP_HAS_POSIX_MMAP
        if (mapped && mapped != MAP_FAILED) {
            munmap(mapped, (size_t) file_size);
        }
        if (fd >= 0) {
            close(fd);
        }
#endif
        if (ggml_ctx) {
            ggml_free(ggml_ctx);
        }
        if (ctx) {
            gguf_free(ctx);
        }
    }
};

namespace {

bool str_ends_with(const std::string & s, const char * suffix) {
    const size_t sl = std::strlen(suffix);
    return s.size() >= sl && s.compare(s.size() - sl, sl, suffix) == 0;
}

bool str_starts_with(const std::string & s, const char * prefix) {
    const size_t pl = std::strlen(prefix);
    return s.size() >= pl && s.compare(0, pl, prefix) == 0;
}

size_t ai_plus_slab_nbytes(ggml_type type, int64_t K) {
    if (K <= 0) {
        return 0;
    }
    if (type == GGML_TYPE_AI8H) {
        return ggml_ai8h_slab_nbytes(K);
    }
    if (type == GGML_TYPE_AIF25_U) {
        if (K % 128 != 0) {
            return 0;
        }
        const uint64_t nu = (uint64_t) (K / 128);
        if (nu > SIZE_MAX / (size_t) AIF25_UNIT_BYTES) {
            return 0;
        }
        return (size_t) nu * (size_t) AIF25_UNIT_BYTES;
    }
    return ggml_ai4_slab_nbytes(type, K);
}

} // namespace

namespace amp_train {

amp_status_t validate_slice_and_rows(
    int32_t ggml_type_i,
    size_t  base_nbytes,
    int64_t K,
    int64_t M,
    int64_t slice_idx,
    int64_t row_start,
    int64_t row_count,
    size_t * out_slice_bytes) {
    if (ggml_type_i < 0 || ggml_type_i >= GGML_TYPE_COUNT) {
        return set_err(AMP_ERR_UNSUPPORTED_TYPE, "invalid ggml_type %d", ggml_type_i);
    }
    const ggml_type t = (ggml_type) ggml_type_i;
    if (!amp_type_is_supported(ggml_type_i)) {
        return set_err(AMP_ERR_UNSUPPORTED_TYPE, "unsupported ggml_type %d (%s)", ggml_type_i, ggml_type_name(t));
    }
    if (K <= 0 || M <= 0 || slice_idx < 0 || row_start < 0 || row_count < 0 || row_start + row_count > M) {
        return set_err(AMP_ERR_INVALID_ARG,
            "invalid geometry K=%lld M=%lld slice=%lld row_start=%lld row_count=%lld",
            (long long) K, (long long) M, (long long) slice_idx, (long long) row_start, (long long) row_count);
    }

    const int32_t slab_r = amp_type_slab_rows(ggml_type_i);
    if (is_ai_plus_type(t)) {
        if (ggml_ait_rate(t) != 0) {
            if (M < AIT_MIN_M || (M % AIT_TR) != 0 || (K % AIT_KB) != 0) {
                return set_err(AMP_ERR_FORMAT,
                    "AIT type %s requires M>=%d, M%%%d==0, K%%%d==0 (got M=%lld K=%lld)",
                    ggml_type_name(t), AIT_MIN_M, AIT_TR, AIT_KB, (long long) M, (long long) K);
            }
            if ((row_start % 16) != 0 || (row_count % 16) != 0) {
                return set_err(AMP_ERR_INVALID_ARG,
                    "AIT row_start (%lld) and row_count (%lld) must be multiples of 16",
                    (long long) row_start, (long long) row_count);
            }
        } else {
            if ((M % 16) != 0) {
                return set_err(AMP_ERR_FORMAT, "AI+ slab16 type %s requires M%%16==0 (got M=%lld)",
                    ggml_type_name(t), (long long) M);
            }
            if ((row_start % 16) != 0 || (row_count % 16) != 0) {
                return set_err(AMP_ERR_INVALID_ARG,
                    "AI+ row_start (%lld) and row_count (%lld) must be multiples of 16",
                    (long long) row_start, (long long) row_count);
            }
        }
        if ((t == GGML_TYPE_AIF175_U2 || t == GGML_TYPE_AIF25_U2 || t == GGML_TYPE_AIF25_U2_512) && slice_idx != 0) {
            return set_err(AMP_ERR_FORMAT, "type %s does not support 3D expert slices", ggml_type_name(t));
        }
    } else {
        (void) slab_r;
        const int64_t blck = ggml_blck_size(t);
        if (blck <= 0 || (K % blck) != 0) {
            return set_err(AMP_ERR_FORMAT, "type %s requires K%%%lld==0 (got K=%lld)",
                ggml_type_name(t), (long long) blck, (long long) K);
        }
    }

    const uint64_t slice_b = amp_type_slice_nbytes(ggml_type_i, K, M);
    if (slice_b == 0) {
        return set_err(AMP_ERR_FORMAT, "failed to compute slice bytes for type %s K=%lld M=%lld",
            ggml_type_name(t), (long long) K, (long long) M);
    }
    const uint64_t sidx = (uint64_t) slice_idx;
    if (sidx > std::numeric_limits<uint64_t>::max() / slice_b) {
        return set_err(AMP_ERR_INVALID_ARG, "slice offset overflow");
    }
    const uint64_t slice_off = sidx * slice_b;
    if (slice_off > (uint64_t) base_nbytes || slice_b > (uint64_t) base_nbytes - slice_off) {
        return set_err(AMP_ERR_INVALID_ARG,
            "slice %lld [%llu..%llu) exceeds base buffer size %zu",
            (long long) slice_idx, (unsigned long long) slice_off,
            (unsigned long long) (slice_off + slice_b), base_nbytes);
    }
    if (out_slice_bytes) {
        *out_slice_bytes = (size_t) slice_b;
    }
    return AMP_OK;
}

} // namespace amp_train

extern "C" {

const char * amp_last_error(void) {
    return amp_train::g_last_error.c_str();
}

int32_t amp_type_is_ai_plus(int32_t ggml_type_i) {
    if (ggml_type_i < 0 || ggml_type_i >= GGML_TYPE_COUNT) {
        return 0;
    }
    return amp_train::is_ai_plus_type((ggml_type) ggml_type_i) ? 1 : 0;
}

int32_t amp_type_is_supported(int32_t ggml_type_i) {
    if (ggml_type_i < 0 || ggml_type_i >= GGML_TYPE_COUNT) {
        return 0;
    }
    const ggml_type t = (ggml_type) ggml_type_i;
    return (amp_train::is_ai_plus_type(t) || amp_train::is_standard_allowed_type(t)) ? 1 : 0;
}

int32_t amp_type_rot_block(int32_t ggml_type_i, int64_t K) {
    if (ggml_type_i < 0 || ggml_type_i >= GGML_TYPE_COUNT || K <= 0) {
        return 0;
    }
    const ggml_type t = (ggml_type) ggml_type_i;
    if (!amp_train::is_ai_plus_type(t)) {
        return 0;
    }
    if (t == GGML_TYPE_AIF25_V3_128 || t == GGML_TYPE_AIF35_V3_128) {
        return 128; // Always H128 even when K % 256 == 0.
    }
    if (t == GGML_TYPE_AIF25_V3 || t == GGML_TYPE_AIF35_V3 || t == GGML_TYPE_AIF175_U2 || ggml_ait_rate(t) != 0) {
        return 256;
    }
    return (K % 256 == 0) ? 256 : 128;
}

int32_t amp_type_slab_rows(int32_t ggml_type_i) {
    if (ggml_type_i < 0 || ggml_type_i >= GGML_TYPE_COUNT) {
        return 0;
    }
    const ggml_type t = (ggml_type) ggml_type_i;
    if (!amp_train::is_ai_plus_type(t)) {
        return amp_train::is_standard_allowed_type(t) ? 1 : 0;
    }
    return (ggml_ait_rate(t) != 0) ? 32 : 16;
}

uint64_t amp_type_slice_nbytes(int32_t ggml_type_i, int64_t K, int64_t M) {
    if (ggml_type_i < 0 || ggml_type_i >= GGML_TYPE_COUNT || K <= 0 || M <= 0) {
        return 0;
    }
    const ggml_type t = (ggml_type) ggml_type_i;
    if (amp_train::is_ai_plus_type(t)) {
        if ((M % 16) != 0) {
            return 0;
        }
        if (ggml_ait_rate(t) != 0 && ((M % 32) != 0 || M < AIT_MIN_M)) {
            return 0;
        }
        const size_t sb = ai_plus_slab_nbytes(t, K);
        if (sb == 0) {
            return 0;
        }
        const uint64_t n_slabs = (uint64_t) (M / 16);
        if (n_slabs > std::numeric_limits<uint64_t>::max() / (uint64_t) sb) {
            return 0;
        }
        return n_slabs * (uint64_t) sb;
    }
    if (amp_train::is_standard_allowed_type(t)) {
        const int64_t blck = ggml_blck_size(t);
        if (blck <= 0 || (K % blck) != 0) {
            return 0;
        }
        const size_t row_b = ggml_row_size(t, K);
        if (row_b == 0 || (uint64_t) M > std::numeric_limits<uint64_t>::max() / (uint64_t) row_b) {
            return 0;
        }
        return (uint64_t) M * (uint64_t) row_b;
    }
    return 0;
}

amp_dtype_t amp_type_default_tile_dtype(int32_t ggml_type_i) {
    if (ggml_type_i < 0 || ggml_type_i >= GGML_TYPE_COUNT) {
        return AMP_DTYPE_BF16;
    }
    switch ((ggml_type) ggml_type_i) {
        case GGML_TYPE_F32:
            return AMP_DTYPE_F32;
        case GGML_TYPE_F16:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_AI65NL:
        case GGML_TYPE_AI8H:
            return AMP_DTYPE_F16; // 11-bit mantissa preserves FP16 scales + 6.5/8-bit levels cleanly
        case GGML_TYPE_MXFP4:
            return AMP_DTYPE_BF16; // E8M0 spans 2^-128..2^126; BF16 avoids FP16 overflow/underflow
        default:
            return AMP_DTYPE_BF16;
    }
}

const char * amp_type_name(int32_t ggml_type_i) {
    if (ggml_type_i < 0 || ggml_type_i >= GGML_TYPE_COUNT) {
        return "UNKNOWN";
    }
    const char * n = ggml_type_name((ggml_type) ggml_type_i);
    return n ? n : "UNKNOWN";
}

amp_status_t amp_gguf_open(const char * path, amp_gguf_handle ** out_handle) {
    try {
        amp_train::clear_err();
        if (!path || !out_handle) {
            return amp_train::set_err(AMP_ERR_INVALID_ARG, "amp_gguf_open: null path or out_handle");
        }
        *out_handle = nullptr;

        ggml_context * ggml_ctx = nullptr;
        gguf_init_params params = {
            /* .no_alloc = */ true,
            /* .ctx      = */ &ggml_ctx,
        };
        gguf_context * ctx = gguf_init_from_file(path, params);
        if (!ctx) {
            return amp_train::set_err(AMP_ERR_IO, "amp_gguf_open: failed to open GGUF '%s'", path);
        }

        auto h = std::make_unique<amp_gguf_handle>();
        h->ctx = ctx;
        h->ggml_ctx = ggml_ctx;

        // Validate AI+ metadata contracts using the runtime's authoritative validator.
        if (const char * err = llama_ait_format_error(ctx)) {
            return amp_train::set_err(AMP_ERR_FORMAT, "amp_gguf_open: %s", err);
        }

        // Fail-closed on unsupported external weight transforms.
        const int64_t n_kv = gguf_get_n_kv(ctx);
        for (int64_t i = 0; i < n_kv; ++i) {
            const char * k = gguf_get_key(ctx, i);
            if (k && str_starts_with(k, "prism.hadamard")) {
                return amp_train::set_err(AMP_ERR_FORMAT,
                    "amp_gguf_open: unsupported external transform metadata '%s'", k);
            }
        }

        const int64_t arch_id = gguf_find_key(ctx, "general.architecture");
        if (arch_id >= 0 && gguf_get_kv_type(ctx, arch_id) == GGUF_TYPE_STRING) {
            h->arch = gguf_get_val_str(ctx, arch_id);
        }

        h->data_offset = (uint64_t) gguf_get_data_offset(ctx);

#if AMP_HAS_POSIX_MMAP
        h->fd = open(path, O_RDONLY);
        if (h->fd < 0) {
            const int e = errno;
            return amp_train::set_err(AMP_ERR_IO, "amp_gguf_open: open('%s') failed: %s", path, std::strerror(e));
        }
        struct stat st{};
        if (fstat(h->fd, &st) != 0 || st.st_size <= 0) {
            return amp_train::set_err(AMP_ERR_IO, "amp_gguf_open: fstat('%s') failed or empty file", path);
        }
        h->file_size = (uint64_t) st.st_size;
        h->mapped = mmap(nullptr, (size_t) h->file_size, PROT_READ, MAP_PRIVATE, h->fd, 0);
        if (h->mapped == MAP_FAILED) {
            const int e = errno;
            h->mapped = nullptr;
            return amp_train::set_err(AMP_ERR_IO, "amp_gguf_open: mmap('%s') failed: %s", path, std::strerror(e));
        }
#else
        FILE * fp = std::fopen(path, "rb");
        if (!fp) {
            return amp_train::set_err(AMP_ERR_IO, "amp_gguf_open: fopen('%s') failed", path);
        }
        std::fseek(fp, 0, SEEK_END);
        long sz = std::ftell(fp);
        std::fseek(fp, 0, SEEK_SET);
        if (sz <= 0) {
            std::fclose(fp);
            return amp_train::set_err(AMP_ERR_IO, "amp_gguf_open: empty file '%s'", path);
        }
        h->file_size = (uint64_t) sz;
        h->file_buf.resize((size_t) h->file_size);
        if (std::fread(h->file_buf.data(), 1, h->file_buf.size(), fp) != h->file_buf.size()) {
            std::fclose(fp);
            return amp_train::set_err(AMP_ERR_IO, "amp_gguf_open: fread('%s') failed", path);
        }
        std::fclose(fp);
#endif

        const int64_t n_tensors = gguf_get_n_tensors(ctx);
        h->tensor_names.reserve((size_t) n_tensors);
        h->tensors.reserve((size_t) n_tensors);

        for (int64_t i = 0; i < n_tensors; ++i) {
            const char * tname = gguf_get_tensor_name(ctx, i);
            if (!tname) {
                return amp_train::set_err(AMP_ERR_FORMAT, "amp_gguf_open: null tensor name at %lld", (long long) i);
            }
            const std::string sname(tname);
            // Fail-closed on unsupported external transform / side scale tensors.
            if (str_ends_with(sname, ".scale") || str_ends_with(sname, ".input_scale") ||
                str_ends_with(sname, ".suh") || str_ends_with(sname, ".svh") ||
                str_ends_with(sname, ".su") || str_ends_with(sname, ".sv") ||
                sname.find("_pass_scale") != std::string::npos ||
                sname.find("hadamard") != std::string::npos) {
                return amp_train::set_err(AMP_ERR_FORMAT,
                    "amp_gguf_open: unsupported external transform tensor '%s'", tname);
            }

            const ggml_tensor * gt = ggml_get_tensor(ggml_ctx, tname);
            if (!gt) {
                return amp_train::set_err(AMP_ERR_FORMAT, "amp_gguf_open: missing ggml_tensor '%s'", tname);
            }
            const ggml_type ttype = gguf_get_tensor_type(ctx, i);
            const uint64_t rel_off = (uint64_t) gguf_get_tensor_offset(ctx, i);
            const uint64_t nbytes = (uint64_t) ggml_nbytes(gt);
            if (rel_off > h->file_size || h->data_offset > h->file_size - rel_off ||
                nbytes > h->file_size - (h->data_offset + rel_off)) {
                return amp_train::set_err(AMP_ERR_FORMAT,
                    "amp_gguf_open: tensor '%s' [%llu..%llu) out of file bounds (%llu)",
                    tname, (unsigned long long) (h->data_offset + rel_off),
                    (unsigned long long) (h->data_offset + rel_off + nbytes),
                    (unsigned long long) h->file_size);
            }

            // Validate 3D expert slice stride matches exact slice bytes.
            const int32_t n_dims = ggml_n_dims(gt);
            if (n_dims >= 2 && amp_type_is_supported((int32_t) ttype)) {
                const uint64_t sb = amp_type_slice_nbytes((int32_t) ttype, gt->ne[0], gt->ne[1]);
                const uint64_t n_slices = (uint64_t) gt->ne[2] * (uint64_t) gt->ne[3];
                if (sb == 0 || n_slices == 0 || sb * n_slices != nbytes) {
                    return amp_train::set_err(AMP_ERR_FORMAT,
                        "amp_gguf_open: tensor '%s' nbytes=%llu != slices(%llu)*slice_bytes(%llu)",
                        tname, (unsigned long long) nbytes, (unsigned long long) n_slices, (unsigned long long) sb);
                }
                if (n_dims >= 3 && (uint64_t) gt->nb[2] != sb) {
                    return amp_train::set_err(AMP_ERR_FORMAT,
                        "amp_gguf_open: 3D tensor '%s' nb[2]=%zu != slice_nbytes=%llu",
                        tname, (size_t) gt->nb[2], (unsigned long long) sb);
                }
            }

            h->tensor_names.push_back(sname);
            amp_tensor_info_t info{};
            info.name = nullptr; // patched below after vector finishes resizing
            info.ggml_type = (int32_t) ttype;
            info.n_dims = n_dims;
            for (int d = 0; d < 4; ++d) {
                info.ne[d] = gt->ne[d];
            }
            info.offset_bytes = h->data_offset + rel_off;
            info.nbytes = nbytes;
            info.is_ai_plus = amp_type_is_ai_plus((int32_t) ttype);
            info.rot_block = amp_type_rot_block((int32_t) ttype, gt->ne[0]);
            info.slab_rows = amp_type_slab_rows((int32_t) ttype);
            info.default_tile_dtype = (int32_t) amp_type_default_tile_dtype((int32_t) ttype);
            h->tensors.push_back(info);
        }
        for (size_t i = 0; i < h->tensors.size(); ++i) {
            h->tensors[i].name = h->tensor_names[i].c_str();
        }

        *out_handle = h.release();
        return AMP_OK;
    } catch (const std::exception & e) {
        return amp_train::set_err(AMP_ERR_INTERNAL, "amp_gguf_open exception: %s", e.what());
    } catch (...) {
        return amp_train::set_err(AMP_ERR_INTERNAL, "amp_gguf_open unknown exception");
    }
}

void amp_gguf_close(amp_gguf_handle * handle) {
    delete handle;
}

const char * amp_gguf_arch(const amp_gguf_handle * handle) {
    return handle ? handle->arch.c_str() : "";
}

int64_t amp_gguf_n_tensors(const amp_gguf_handle * handle) {
    return handle ? (int64_t) handle->tensors.size() : 0;
}

int64_t amp_gguf_find_tensor(const amp_gguf_handle * handle, const char * name) {
    if (!handle || !name) {
        return -1;
    }
    return gguf_find_tensor(handle->ctx, name);
}

amp_status_t amp_gguf_tensor_info(const amp_gguf_handle * handle, int64_t idx, amp_tensor_info_t * out_info) {
    if (!handle || !out_info || idx < 0 || (size_t) idx >= handle->tensors.size()) {
        return amp_train::set_err(AMP_ERR_INVALID_ARG, "amp_gguf_tensor_info: invalid handle/idx");
    }
    *out_info = handle->tensors[(size_t) idx];
    return AMP_OK;
}

amp_status_t amp_gguf_tensor_data(const amp_gguf_handle * handle, int64_t idx, const void ** out_ptr, size_t * out_nbytes) {
    if (!handle || !out_ptr || !out_nbytes || idx < 0 || (size_t) idx >= handle->tensors.size()) {
        return amp_train::set_err(AMP_ERR_INVALID_ARG, "amp_gguf_tensor_data: invalid handle/idx");
    }
    const auto & info = handle->tensors[(size_t) idx];
#if AMP_HAS_POSIX_MMAP
    const uint8_t * base = (const uint8_t *) handle->mapped;
#else
    const uint8_t * base = handle->file_buf.data();
#endif
    *out_ptr = base + info.offset_bytes;
    *out_nbytes = (size_t) info.nbytes;
    return AMP_OK;
}

amp_status_t amp_gguf_copy_tensor_bytes(const amp_gguf_handle * handle, int64_t idx, void * dst, size_t dst_nbytes) {
    const void * src = nullptr;
    size_t nbytes = 0;
    const amp_status_t st = amp_gguf_tensor_data(handle, idx, &src, &nbytes);
    if (st != AMP_OK) {
        return st;
    }
    if (!dst || dst_nbytes < nbytes) {
        return amp_train::set_err(AMP_ERR_INVALID_ARG, "amp_gguf_copy_tensor_bytes: dst too small (%zu < %zu)", dst_nbytes, nbytes);
    }
    std::memcpy(dst, src, nbytes);
    return AMP_OK;
}

int32_t amp_gguf_has_kv(const amp_gguf_handle * handle, const char * key) {
    if (!handle || !key) {
        return 0;
    }
    return gguf_find_key(handle->ctx, key) >= 0 ? 1 : 0;
}

amp_status_t amp_gguf_kv_str(const amp_gguf_handle * handle, const char * key, const char ** out_str) {
    if (!handle || !key || !out_str) {
        return amp_train::set_err(AMP_ERR_INVALID_ARG, "amp_gguf_kv_str: null arg");
    }
    const int64_t id = gguf_find_key(handle->ctx, key);
    if (id < 0 || gguf_get_kv_type(handle->ctx, id) != GGUF_TYPE_STRING) {
        return amp_train::set_err(AMP_ERR_FORMAT, "amp_gguf_kv_str: missing or non-string key '%s'", key);
    }
    *out_str = gguf_get_val_str(handle->ctx, id);
    return AMP_OK;
}

amp_status_t amp_gguf_kv_u32(const amp_gguf_handle * handle, const char * key, uint32_t * out_val) {
    if (!handle || !key || !out_val) {
        return amp_train::set_err(AMP_ERR_INVALID_ARG, "amp_gguf_kv_u32: null arg");
    }
    const int64_t id = gguf_find_key(handle->ctx, key);
    if (id < 0) {
        return amp_train::set_err(AMP_ERR_FORMAT, "amp_gguf_kv_u32: missing key '%s'", key);
    }
    const gguf_type kt = gguf_get_kv_type(handle->ctx, id);
    if (kt == GGUF_TYPE_UINT32) {
        *out_val = gguf_get_val_u32(handle->ctx, id);
        return AMP_OK;
    }
    if (kt == GGUF_TYPE_INT32) {
        const int32_t v = gguf_get_val_i32(handle->ctx, id);
        if (v < 0) {
            return amp_train::set_err(AMP_ERR_FORMAT, "amp_gguf_kv_u32: negative int32 for '%s'", key);
        }
        *out_val = (uint32_t) v;
        return AMP_OK;
    }
    return amp_train::set_err(AMP_ERR_FORMAT, "amp_gguf_kv_u32: wrong type for key '%s'", key);
}

amp_status_t amp_gguf_kv_i64(const amp_gguf_handle * handle, const char * key, int64_t * out_val) {
    if (!handle || !key || !out_val) {
        return amp_train::set_err(AMP_ERR_INVALID_ARG, "amp_gguf_kv_i64: null arg");
    }
    const int64_t id = gguf_find_key(handle->ctx, key);
    if (id < 0) {
        return amp_train::set_err(AMP_ERR_FORMAT, "amp_gguf_kv_i64: missing key '%s'", key);
    }
    switch (gguf_get_kv_type(handle->ctx, id)) {
        case GGUF_TYPE_INT64:  *out_val = gguf_get_val_i64(handle->ctx, id); return AMP_OK;
        case GGUF_TYPE_UINT64: *out_val = (int64_t) gguf_get_val_u64(handle->ctx, id); return AMP_OK;
        case GGUF_TYPE_INT32:  *out_val = (int64_t) gguf_get_val_i32(handle->ctx, id); return AMP_OK;
        case GGUF_TYPE_UINT32: *out_val = (int64_t) gguf_get_val_u32(handle->ctx, id); return AMP_OK;
        default:
            return amp_train::set_err(AMP_ERR_FORMAT, "amp_gguf_kv_i64: non-integer key '%s'", key);
    }
}

amp_status_t amp_gguf_kv_f32(const amp_gguf_handle * handle, const char * key, float * out_val) {
    if (!handle || !key || !out_val) {
        return amp_train::set_err(AMP_ERR_INVALID_ARG, "amp_gguf_kv_f32: null arg");
    }
    const int64_t id = gguf_find_key(handle->ctx, key);
    if (id < 0) {
        return amp_train::set_err(AMP_ERR_FORMAT, "amp_gguf_kv_f32: missing key '%s'", key);
    }
    const gguf_type kt = gguf_get_kv_type(handle->ctx, id);
    if (kt == GGUF_TYPE_FLOAT32) {
        *out_val = gguf_get_val_f32(handle->ctx, id);
        return AMP_OK;
    }
    if (kt == GGUF_TYPE_FLOAT64) {
        *out_val = (float) gguf_get_val_f64(handle->ctx, id);
        return AMP_OK;
    }
    return amp_train::set_err(AMP_ERR_FORMAT, "amp_gguf_kv_f32: non-float key '%s'", key);
}

} // extern "C"
