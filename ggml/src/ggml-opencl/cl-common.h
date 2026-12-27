#pragma once

#define CL_TARGET_OPENCL_VERSION GGML_OPENCL_TARGET_VERSION
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS

// suppress warnings in CL headers for GCC and Clang
#pragma GCC diagnostic ignored "-Woverlength-strings"
#ifdef __clang__
#pragma GCC diagnostic ignored "-Wgnu-anonymous-struct"
#endif

#include "ggml-opencl.h"
#include "ggml-backend.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "ggml.h"

#include "cl-program-cache.h"
#include "ops.h"

#ifdef GGML_OPENCL_USE_ADRENO_BIN_KERNELS
#include "libdl.h"
#ifdef _WIN32
#define KERNEL_LIB_NAME "adreno-opencl-kernels.dll"
#else
#define KERNEL_LIB_NAME "libadreno-opencl-kernels.so"
#endif // _WIN32
#endif // GGML_OPENCL_USE_ADRENO_BIN_KERNELS

typedef const void * (*get_adreno_bin_kernel_func_t)(
    const char * name,
    const char * gpu_name,
    const char * compiler_ver,
    size_t     * out_size
);

#include <CL/cl.h>

#include <inttypes.h>
#include <string.h>

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <vector>
#include <string>
#include <cmath>
#include <map>
#include <memory>
#include <charconv>
#include <mutex>
#include <regex>
#include <set>
#include <tuple>
#include <unordered_set>
#include <cstdarg>
#include <atomic>
#include <chrono>
#ifndef _WIN32
#include <dlfcn.h>
#endif
#include <unordered_map>
#ifdef __linux__
#include <dirent.h>
#include <sched.h>
#endif

#undef MIN
#undef MAX
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define CEIL_DIV(M, N) (((M) + (N)-1) / (N))

#define UNUSED(x) (void)(x)

#define CL_CHECK(err)                                               \
    do {                                                            \
        cl_int err_ = (err);                                        \
        if (err_ != CL_SUCCESS) {                                   \
            GGML_LOG_ERROR("ggml_opencl: %s error %d at %s:%d\n",  \
                #err, err_, __FILE__, __LINE__);                    \
            GGML_ASSERT(0);                                         \
        }                                                           \
    } while (0)
#ifndef CL_QUEUE_RECORDABLE_QCOM
//------------------------------------------------------------------------------
// cl_qcom_recordable_queues
//
// Self-contained declarations for the Qualcomm recordable-queue extension so we
// don't depend on the system <CL/cl_ext_qcom.h> exposing it. ABI matches
// QC's cl_ext_qcom.h exactly (see opencl-adreno skill raw SDK). This extension
// records a fixed sequence of clEnqueueNDRangeKernel dispatches once and replays
// it via a single driver call (clEnqueueRecordingQCOM) — OpenCL's analog of CUDA
// graphs. Only NDRange enqueues may be recorded; events must be NULL while
// recording. Used to cut the per-dispatch CPU enqueue overhead on Adreno decode
// (~1264 tiny dispatches/token, ~15% exposed non-GPU time on Gemma-4-E4B).
//------------------------------------------------------------------------------
#define CL_QUEUE_RECORDABLE_QCOM (1u << 30u)
#define CL_DEVICE_RECORDABLE_QUEUE_MAX_SIZE_QCOM 0x41DE

typedef struct _cl_recording_qcom * cl_recording_qcom;

typedef struct _cl_array_arg_qcom {
    cl_uint      dispatch_index;
    cl_uint      arg_index;
    size_t       arg_size;
    const void * arg_value;
} cl_array_arg_qcom;

typedef struct _cl_workgroup_qcom {
    cl_uint        dispatch_index;
    const size_t * workgroup_size;
} cl_workgroup_qcom;

typedef struct _cl_offset_qcom {
    cl_uint dispatch_index;
    size_t  offsets[3];
} cl_offset_qcom;
#endif

// Function-pointer typedefs (loaded via clGetExtensionFunctionAddressForPlatform).
typedef cl_recording_qcom (CL_API_CALL * ggml_clNewRecordingQCOM_fn)(cl_command_queue, cl_int *);
typedef cl_int (CL_API_CALL * ggml_clEndRecordingQCOM_fn)(cl_recording_qcom);
typedef cl_int (CL_API_CALL * ggml_clReleaseRecordingQCOM_fn)(cl_recording_qcom);
typedef cl_int (CL_API_CALL * ggml_clEnqueueRecordingQCOM_fn)(
    cl_command_queue, cl_recording_qcom,
    size_t, const cl_array_arg_qcom *,
    size_t, const cl_offset_qcom *,
    size_t, const cl_workgroup_qcom *,
    size_t, const cl_workgroup_qcom *,
    cl_uint, const cl_event *, cl_event *);

#include "opencl_profiling_info.h"
#if defined(GGML_OPENCL_USE_ADRENO_KERNELS) && defined(GGML_OPENCL_USE_ADRENO_BIN_KERNELS) && GGML_OPENCL_TARGET_VERSION >= 300
#include "Conv3D_GMEM.h"
#endif

//------------------------------------------------------------------------------
// OpenCL
//------------------------------------------------------------------------------


// See https://gmplib.org/~tege/divcnst-pldi94.pdf figure 4.1.
// Precompute mp (m' in the paper) and L such that division
// can be computed using a multiply (high 32b of 64b result)
// and a shift:
//
// n/d = (mulhi(n, mp) + n) >> L;
struct fastdiv_vals {
    uint32_t mp;
    uint32_t L;
    uint32_t d;
    uint32_t pad;
};
static_assert(sizeof(fastdiv_vals) == 16, "fastdiv_vals size incorrect");

static fastdiv_vals init_fastdiv_values(uint64_t d_64) {
    GGML_ASSERT(d_64 != 0);
    GGML_ASSERT(d_64 <= std::numeric_limits<uint32_t>::max());

    uint32_t d = (uint32_t)d_64;

    // compute L = ceil(log2(d));
    uint32_t L = 0;
    while (L < 32 && (uint32_t{ 1 } << L) < d) {
        L++;
    }

    uint32_t mp = (uint32_t) ((uint64_t{ 1 } << 32) * ((uint64_t{ 1 } << L) - d) / d + 1);
    // pack divisor as well to reduce error surface
    return { mp, L, d, 0 };
}

enum GPU_FAMILY {
    ADRENO,
    INTEL,
    UNKNOWN,
};

enum ADRENO_GPU_GEN {
    ADRENO_UNKNOWN,
    A6X,
    A7X,
    A8X,
    X1E,
    X2E,
};

// Ordered capability level for the gpu-profile gating model (Phase 3). The
// ADRENO_GPU_GEN enum order does NOT reflect ISA capability — A8X (Adreno
// 830/840, Snapdragon 8 Elite) is the SAME generation as the X2 laptop part
// (Snapdragon X2 Elite), a generation ABOVE X1E — so gates cannot use the raw
// enum ordinal. gen_level encodes the true order; forward-facing gates compare
// with >= so a newer chip inherits every path a same-or-older gen enabled.
// (X1E-specific driver-quirk carve-outs still match == X1E; those are negative
// workarounds for one old compiler, not capability levels.)
enum {
    GEN_LEVEL_NONE = 0,
    GEN_LEVEL_A6X  = 60,   // Adreno 6xx (64x/65x/66x/670/680) -- the oldest gen we model
    GEN_LEVEL_A7X  = 70,
    GEN_LEVEL_X1E  = 81,   // Snapdragon X Elite (gen 1)
    GEN_LEVEL_X2   = 90,   // Snapdragon X2 Elite == Snapdragon 8 Elite (A8X); same ISA gen
    GEN_LEVEL_MAX_KNOWN = GEN_LEVEL_X2,
};

enum ADRENO_CL_COMPILER_TYPE {
    E031,
    E17,
    DX,
};

struct ggml_cl_version {
    cl_uint major = 0;
    cl_uint minor = 0;
};


struct ggml_cl_compiler_version {
    ADRENO_CL_COMPILER_TYPE type;
    int major = -1;
    int minor = -1;
    int patch = -1;

    bool same(ADRENO_CL_COMPILER_TYPE t, int x, int y, int z) const {
        return major == x && minor == y && patch == z && type == t;
    }
    bool newer_than(ADRENO_CL_COMPILER_TYPE t, int x, int y, int z) const {
        return major*10000 + minor*100 + patch > x*10000 + y*100 + z && type == t;
    }
    bool newer_than_or_same(ADRENO_CL_COMPILER_TYPE t, int x, int y, int z) const {
        return same(t, x, y, z) || newer_than(t, x, y, z);
    }
};

static size_t align_to(size_t value, size_t to_alignment) {
    GGML_ASSERT(to_alignment && "Invalid alignment (must be non-zero)");
    GGML_ASSERT((to_alignment & (to_alignment - 1)) == 0 && "to_alignment must be power-of-two");

    return ((value + to_alignment - 1) / to_alignment) * to_alignment;
}


// Parses a version string of form "XX.YY ". On an error returns ggml_cl_version with all zeroes.
static ggml_cl_version parse_cl_version(std::string_view str) {
    size_t major_str_begin = 0;
    size_t major_str_end   = str.find(".", major_str_begin);
    if (major_str_end == std::string::npos) {
        return {};
    }

    size_t minor_str_begin = major_str_end + 1;
    size_t minor_str_end   = str.find(" ", minor_str_begin);
    if (minor_str_end == std::string::npos) {
        return {};
    }

    cl_uint version_major;
    if (std::from_chars(str.data() + major_str_begin, str.data() + major_str_end, version_major).ec != std::errc{}) {
        return {};
    }

    cl_uint version_minor;
    if (std::from_chars(str.data() + minor_str_begin, str.data() + minor_str_end, version_minor).ec != std::errc{}) {
        return {};
    }
    return { version_major, version_minor };
}

// Returns OpenCL platform's version. On an error returns ggml_cl_version with all zeroes.
static ggml_cl_version get_opencl_platform_version(cl_platform_id platform) {
    size_t param_size;
    CL_CHECK(clGetPlatformInfo(platform, CL_PLATFORM_VERSION, 0, nullptr, &param_size));
    std::unique_ptr<char[]> param_storage(new char[param_size]);
    CL_CHECK(clGetPlatformInfo(platform, CL_PLATFORM_VERSION, param_size, param_storage.get(), nullptr));

    auto              param_value    = std::string_view(param_storage.get(), param_size);
    const std::string version_prefix = "OpenCL ";  // Suffix: "XX.YY <platform-specific-info>"
    if (param_value.find(version_prefix) != 0) {
        return {};
    }
    param_value.remove_prefix(version_prefix.length());
    return parse_cl_version(param_value);
}

// Return a version to use in OpenCL C compilation. On an error returns ggml_cl_version with all zeroes.
static ggml_cl_version get_opencl_device_version(cl_device_id device) {
    size_t param_size;
    if (clGetDeviceInfo(device, CL_DEVICE_VERSION, 0, nullptr, &param_size) != CL_SUCCESS || !param_size) {
        return {};
    }
    std::unique_ptr<char[]> param_storage(new char[param_size]);
    if (clGetDeviceInfo(device, CL_DEVICE_VERSION, param_size, param_storage.get(), nullptr) != CL_SUCCESS) {
        return {};
    }

    auto param_value = std::string_view(param_storage.get(), param_size);
    const std::string version_prefix = "OpenCL ";  // "OpenCL <major>.<minor> <device-specific-info>"
    if (param_value.find(version_prefix) != 0) {
        return {};
    }
    param_value.remove_prefix(version_prefix.length());
    return parse_cl_version(param_value);
}

static ggml_cl_version get_opencl_c_version(ggml_cl_version platform_version, cl_device_id device) {
    size_t param_size;

#if CL_TARGET_OPENCL_VERSION >= 300
    // CL_DEVICE_OPENCL_C_ALL_VERSIONS is an OpenCL 3.0 *device* query, so gating it on the
    // *platform* version is not enough: a 3.0 platform can expose 2.0 devices, where the
    // query returns CL_INVALID_VALUE and the old CL_CHECK aborted during backend init.
    // Gate on the device version, and treat a failure as "fall back to the legacy query"
    // rather than fatal -- a device may advertise 3.0 and still refuse the property.
    const ggml_cl_version device_version = get_opencl_device_version(device);
    if (platform_version.major >= 3 && device_version.major >= 3) {
        cl_int err = clGetDeviceInfo(device, CL_DEVICE_OPENCL_C_ALL_VERSIONS, 0, nullptr, &param_size);
        if (err == CL_SUCCESS && param_size) {
            std::unique_ptr<cl_name_version[]> versions(new cl_name_version[param_size]);
            err = clGetDeviceInfo(device, CL_DEVICE_OPENCL_C_ALL_VERSIONS, param_size, versions.get(), nullptr);
            if (err == CL_SUCCESS) {
                unsigned versions_count = param_size / sizeof(cl_name_version);

                cl_version version_max = 0;
                for (unsigned i = 0; i < versions_count; i++) {
                    version_max = std::max<cl_version>(versions[i].version, version_max);
                }

                return { CL_VERSION_MAJOR(version_max), CL_VERSION_MINOR(version_max) };
            }
        }
        // fall through to CL_DEVICE_OPENCL_C_VERSION below
    }
#else
    GGML_UNUSED(platform_version);
#endif  // CL_TARGET_OPENCL_VERSION >= 300

    // This function documents "on an error returns ggml_cl_version with all zeroes", so honour
    // that instead of aborting -- the caller can degrade, a dead process cannot.
    if (clGetDeviceInfo(device, CL_DEVICE_OPENCL_C_VERSION, 0, nullptr, &param_size) != CL_SUCCESS || !param_size) {
        return {};
    }

    std::unique_ptr<char[]> param_storage(new char[param_size]);
    if (clGetDeviceInfo(device, CL_DEVICE_OPENCL_C_VERSION, param_size, param_storage.get(), nullptr) != CL_SUCCESS) {
        return {};
    }
    auto param_value = std::string_view(param_storage.get(), param_size);

    const std::string version_prefix = "OpenCL C ";  // Suffix: "XX.YY <platform-specific-info>"
    if (param_value.find(version_prefix) != 0) {
        return {};
    }
    param_value.remove_prefix(version_prefix.length());

    return parse_cl_version(param_value);
}

static ADRENO_GPU_GEN get_adreno_gpu_gen(const char *device_name) {
    // A6X (Adreno 6xx). Named here so the declines below reach it: an Adreno 642L reports
    // "Adreno (TM) 642L" (or "Adreno642Lv1"), which matched none of the patterns and so was
    // treated as an unrecognised -- and, by the policy below, brand-new -- part. Match the
    // number, not an exact name. This is the union of the two lists we had: the low end
    // (610-630) from the A6X enablement work, and 662/670 from x2ue's roster.
    if (strstr(device_name, "610") || strstr(device_name, "612") ||
        strstr(device_name, "613") || strstr(device_name, "615") ||
        strstr(device_name, "616") || strstr(device_name, "618") ||
        strstr(device_name, "619") || strstr(device_name, "620") ||
        strstr(device_name, "623") || strstr(device_name, "630") ||
        strstr(device_name, "640") ||
        strstr(device_name, "642") || strstr(device_name, "643") ||
        strstr(device_name, "644") || strstr(device_name, "650") ||
        strstr(device_name, "660") || strstr(device_name, "662") ||
        strstr(device_name, "663") || strstr(device_name, "670") ||
        strstr(device_name, "680") || strstr(device_name, "685") ||
        strstr(device_name, "690")) {
        return ADRENO_GPU_GEN::A6X;
    }

    if (strstr(device_name, "730") ||
        strstr(device_name, "740") ||
        strstr(device_name, "750")) {
        return ADRENO_GPU_GEN::A7X;
    }

    // The 850 reports "Adreno850v2". It is a generation above the 840, but nothing here
    // depends on that: it is listed so that it does not fall through to ADRENO_UNKNOWN
    // and get treated as a brand-new part (see the unknown-device policy at init). A8X is
    // the closest gen we have actually validated it against.
    //
    // Note for whoever adds the next gen-gated fast path: this puts the 850 at the same
    // capability level as the X2, so anything gated on that level is ON for it. That is
    // NOT safe by itself, and the dense dp4a GEMMs are the standing example: its compiler
    // is not the 840's and it miscompiles kernels the other Adrenos build correctly, so a
    // path gated purely on capability level reaches it and returns wrong results. Those
    // GEMMs are therefore gated on adreno_dense_dp4a_default_on(), which subtracts the E17
    // compiler from the level. Gate anything the E17 compiler cannot build on the compiler,
    // not on the gen.
    //
    // (An earlier revision of this comment claimed the level was "correct for every path in
    // the tree today, verified: the 850 passes MUL_MAT with the dense dp4a paths
    // force-enabled". That is wrong -- the miscompile is shape-dependent and needs ne1>8
    // prefill shapes to show up. Do not re-derive that conclusion from a passing sweep.)
    if (strstr(device_name, "830") ||
        strstr(device_name, "840") ||
        strstr(device_name, "850")) {
        return ADRENO_GPU_GEN::A8X;
    }

    if (strstr(device_name, "X1")) {
        return ADRENO_GPU_GEN::X1E;
    }

    if (strstr(device_name, "X2")) {
        return ADRENO_GPU_GEN::X2E;
    }

    return ADRENO_GPU_GEN::ADRENO_UNKNOWN;
}

// The art.api37 (E17) shader compiler miscompiles or crashes on several kernels. These are
// CORRECTNESS workarounds (a compiler SIGSEGV and silently garbage weights), so they are
// keyed on the compiler class and stay ON until a fixed compiler is verified -- they do not
// lift themselves on a version bump. GGML_OPENCL_ART_QUIRKS=0 turns them all off in one run,
// which is how a new compiler gets re-verified without a rebuild.
struct ggml_backend_opencl_context;
bool adreno_art_compiler_quirks(const ggml_backend_opencl_context *backend_ctx);
bool adreno_e17_plane_gemm_bad(const ggml_backend_opencl_context * backend_ctx);
bool ggml_cl_kq_rowsplit_on(const ggml_backend_opencl_context * backend_ctx);
bool ggml_cl_moe_small_batch(const ggml_backend_opencl_context * backend_ctx, int n_tokens, int n_used, int n_expert, int max_tokens);

static ggml_cl_compiler_version get_adreno_cl_compiler_version(const char *driver_version) {
    std::string driver_ver_str(driver_version);
    ADRENO_CL_COMPILER_TYPE type = ADRENO_CL_COMPILER_TYPE::E031;
    size_t compiler_ver_pos = driver_ver_str.find("E031");
    size_t compiler_ver_len = 13;
    size_t compiler_major_offset = 5;
    size_t compiler_minor_offset = 8;
    size_t compiler_patch_offset = 11;

    if (compiler_ver_pos == std::string::npos) {
        // "Compiler E17.51.05.00" -- the art.api37 driver series. Its prefix is three
        // characters, so every field sits one earlier than in the E031 layout.
        compiler_ver_pos = driver_ver_str.find("E17");
        if (compiler_ver_pos != std::string::npos) {
            type = ADRENO_CL_COMPILER_TYPE::E17;
            compiler_ver_len = 12;
            compiler_major_offset = 4;
            compiler_minor_offset = 7;
            compiler_patch_offset = 10;
        }
    }

    if (compiler_ver_pos == std::string::npos) {
        compiler_ver_pos = driver_ver_str.find("DX");
        if (compiler_ver_pos == std::string::npos) {
            return {};
        }
        type = ADRENO_CL_COMPILER_TYPE::DX;
        compiler_ver_len = 11;
        compiler_major_offset = 3;
        compiler_minor_offset = 6;
        compiler_patch_offset = 9;
    }

    std::string compiler_ver_str = driver_ver_str.substr(compiler_ver_pos, compiler_ver_len);
    int major = std::atoi(compiler_ver_str.substr(compiler_major_offset, 2).c_str());
    int minor = std::atoi(compiler_ver_str.substr(compiler_minor_offset, 2).c_str());
    int patch = std::atoi(compiler_ver_str.substr(compiler_patch_offset, 2).c_str());
    return { type, major, minor, patch };
}

// cl buffer wrapper
struct ggml_cl_buffer {
    cl_mem buffer;
    size_t size;

    ggml_cl_buffer()
        : buffer(nullptr), size(0) {}

    ~ggml_cl_buffer() {
        if (buffer) {
            CL_CHECK(clReleaseMemObject(buffer));
        }
    }

    void allocate(cl_context context, size_t new_size) {
        if (new_size > size) {
            size = new_size;
            if (buffer) {
                CL_CHECK(clReleaseMemObject(buffer));
            }
            cl_int err;
            CL_CHECK((buffer = clCreateBuffer(context, CL_MEM_READ_WRITE, size, NULL, &err), err));
        }
    }
};

// A 2D image kept across calls and grown when a larger one is needed. Users pass their own
// extents to the kernels, so the image may be larger than one call needs. One format per object.
struct ggml_cl_image2d {
    cl_mem image  = nullptr;
    size_t width  = 0;
    size_t height = 0;

    ~ggml_cl_image2d() {
        if (image) {
            CL_CHECK(clReleaseMemObject(image));
        }
    }

    cl_mem get(cl_context context, const cl_image_format & fmt, size_t w, size_t h) {
        if (image == nullptr || w > width || h > height) {
            if (image) {
                CL_CHECK(clReleaseMemObject(image));
            }
            width  = std::max(width, w);
            height = std::max(height, h);
            cl_image_desc desc = {};
            desc.image_type   = CL_MEM_OBJECT_IMAGE2D;
            desc.image_width  = width;
            desc.image_height = height;
            cl_int err;
            CL_CHECK((image = clCreateImage(context, CL_MEM_READ_WRITE, &fmt, &desc, nullptr, &err), err));
        }
        return image;
    }
};

// A CLAMP whose only reader applies the bounds itself (Gemma 4's clippable linears): the reader loads
// the clamp's source and the CLAMP node is skipped. Marked per graph by ggml_opencl_mark_clamp_folds.
struct ggml_cl_clamp_fold {
    const ggml_tensor * clamp;
    float lo;
    float hi;
    bool  used;
};

// Where an op reads t from: t itself, or the source of the folded CLAMP that t is (or is a view of),
// with that clamp's bounds; -inf/+inf otherwise.
struct ggml_cl_src_read {
    cl_mem   mem;
    cl_ulong offset;
    float    lo;
    float    hi;
};

// An f32 -> f16 cast (CPY) read only by a FLASH_ATTN_EXT as its K or V: the node is skipped. The
// library prefill repacks K and V anyway and does it straight from the f32 source; any other
// flash attention path runs the cast first. Marked per graph by ggml_opencl_mark_fa_cast_folds.
struct ggml_cl_fa_cast_fold {
    const ggml_tensor * cpy;  // the cast's f16 result
    bool cast;                // the cast was run after all
    bool done;                // repacked from the source, or cast
};

// A split GEGLU whose only reader is an int8 q8_0 GEMM: the GEMM's activation quantizer computes
// gelu(g) * u while it loads and the GLU node is skipped. Marked per graph by ggml_opencl_mark_glu_folds.
// Also a GELU with that one reader (glu is the UNARY node), and the bias ADD in front of it: the
// quantizer computes gelu(x + b). Marked by ggml_opencl_mark_gelu_folds.
struct ggml_cl_glu_fold {
    const ggml_tensor * glu;
    const ggml_tensor * add;  // the folded bias ADD of a GELU, or nullptr
    bool  used;
};

// The q8_1 activation the last int8 q8_0 GEMM left in prealloc_moe_qa / prealloc_moe_da: what it
// was quantized from. A following GEMM that reads the same activation with the same bounds (the
// Q/K/V or gate/up projections of one layer) reuses it instead of quantizing again.
struct ggml_cl_q8_act_live {
    cl_mem   mem    = nullptr;
    cl_ulong offset = 0;
    float    lo     = 0.0f;
    float    hi     = 0.0f;
    int      n      = 0;
    int      k      = 0;
    int      path   = 0;
};

struct ggml_backend_opencl_context;

struct ggml_backend_opencl_context;
bool ggml_cl_fa_coopmat_can_use(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * op);
bool ggml_cl_fa_coopmat_i8_enabled();
ggml_cl_src_read ggml_cl_read_src(ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t);
// the fold of the GEGLU / GELU that t is, or is the folded CLAMP of; nullptr when there is none
const ggml_cl_glu_fold * ggml_cl_read_glu(ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t);
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
void ggml_cl_adreno_xmem_attn_release_scratch(ggml_backend_opencl_context * backend_ctx);
#endif


// backend device context
struct ggml_backend_opencl_device_context {
    cl_platform_id platform;
    std::string platform_name;

    cl_device_id   device;
    std::string    device_name;
    cl_device_type device_type;
    std::string    device_version;
    std::string    device_description;

    // Initialized by ggml_cl_init().
    ggml_backend_opencl_context * backend_ctx = nullptr;

    // Initialized by ggml_backend_opencl_device_get_buffer_type()
    ggml_backend_buffer_type buffer_type;

    cl_context context = nullptr;

    GPU_FAMILY     gpu_family = GPU_FAMILY::UNKNOWN;
    ADRENO_GPU_GEN adreno_gen = ADRENO_GPU_GEN::ADRENO_UNKNOWN;

    std::regex *opfilter = nullptr; // regex of ops to not claim
    std::string opfilter_str = ""; // regex string for opfilter
    size_t global_mem_size = 0;
    size_t alignment = 0;
    size_t max_alloc_size = 0;
};

// Lazily-compiled flash-attention kernels and their per-(dk,dv) tile metadata.
// One map per (Q/KV dtype, decode/prefill, split) combination; the int maps
// hold tile dims (bm/bn), workgroup sizes and the n_kv split thresholds.
struct ggml_opencl_fa_kernels {
    // f16 Q / f16 KV
    std::map<std::pair<int, int>, cl_kernel> f16;
    std::map<std::pair<int, int>, cl_kernel> f16_q1;
    // f32 Q / f32 KV
    std::map<std::pair<int, int>, cl_kernel> f32;
    std::map<std::pair<int, int>, cl_kernel> f32_q1;
    // f32 Q / f16 KV (mixed)
    std::map<std::pair<int, int>, cl_kernel> f32_f16;
    std::map<std::pair<int, int>, cl_kernel> f32_f16_split;          // N_SPLIT>1 variant
    std::map<std::pair<int, int>, cl_kernel> f32_f16_ksplit;         // BM tile + flash-decoding KV split
    std::map<std::pair<int, int>, cl_kernel> f32_f16_split_k_img;    // DK=512 prefill split, K via image1d_buffer_t
    std::map<std::pair<int, int>, cl_kernel> f32_f16_q1;
    std::map<std::pair<int, int>, cl_kernel> f32_f16_q1_split;       // flash-decoding K-split
    // vec decode
    std::map<std::pair<int, int>, cl_kernel> f32_f16_q1_vec;
    std::map<std::pair<int, int>, cl_kernel> f32_f16_q1_lmem;        // decode without sub-group reduce (A6x)
    std::map<std::pair<int, int>, cl_kernel> f32_f16_lmem;           // lmem prefill tile
    // kv-head-coalesced vec decode
    std::map<std::pair<int, int>, cl_kernel> f32_f16_q1_vec_mq;
    // kv-head-coalesced + flash-decoding split
    std::map<std::pair<int, int>, cl_kernel> f32_f16_q1_vec_mq_split;
    // MQ_GQA=8 specializations
    std::map<std::pair<int, int>, cl_kernel> f32_f16_q1_vec_mq_g8;
    std::map<std::pair<int, int>, cl_kernel> f32_f16_q1_vec_mq_split_g8;
    // MQ_GQA=2/3 specializations, key {dk, dv, gqa}: without them non-GQA4
    // models (e.g. gqa=3 Llama-3.2) fall back to the register-spilled
    // q1_split kernels at depth.
    std::map<std::tuple<int, int, int>, cl_kernel> f32_f16_q1_vec_mq_split_gqa;
    std::map<std::tuple<int, int, int>, cl_kernel> f32_f16_q1_vec_mq_split_gqa_c8;  // cluster kernel, gqa 3
    std::map<std::tuple<int, int, int>, cl_kernel> f32_f16_q1_vec_mq_split_gqa_k_img;
    std::map<std::tuple<int, int, int>, cl_kernel> f32_q8_0_q1_vec_mq_split_gqa;
    // K-image variant of MQ_G8 vec_mq_split: K bound as image1d_buffer_t
    // (Adreno texture cache, separate BW path from L2). Opt-in, GGML_OPENCL_FA_K_IMG=1.
    std::map<std::pair<int, int>, cl_kernel> f32_f16_q1_vec_mq_split_g8_k_img;
    // K-image variant of MQ_GQA=4 vec_mq_split (default program). Same source as
    // _g8_k_img but compiled with the default MQ_GQA=4 — targets dense GQA=4
    // DK=DV=128 (Mistral-7B / Qwen3-8B / Llama-3-8B). Opt-in via
    // GGML_OPENCL_FA_F16_MQ_DK128=1 (+ GGML_OPENCL_FA_K_IMG=1 for the K-image
    // path; without K_IMG, the non-image f32_f16_q1_vec_mq_split fires).
    std::map<std::pair<int, int>, cl_kernel> f32_f16_q1_vec_mq_split_k_img;
    // Cluster-parallel decode (FA_CL_C lanes per KV position, FA_CL_NCL
    // independent position streams per subgroup — the roofline kernel).
    // Opt-in via GGML_OPENCL_FA_C8=1.
    std::map<std::pair<int, int>, cl_kernel> f32_f16_q1_vec_mq_split_c8;
    std::map<std::pair<int, int>, cl_kernel> f32_f16_q1_vec_mq_split_g8_c8;
    // Position-parallel block-softmax decode FA (MQ_GQA=8, WG=32=1 subgroup).
    std::map<std::pair<int, int>, cl_kernel> f32_f16_q1_ppb_g8;
    // Wider-WG ppb: 4 subgroups/WG, head-split (WG=128). Shares q_shared across
    // the 4 subgroups → ~4x occupancy vs ppb's 1-subgroup WG. Opt-in FA_PPB4=1.
    std::map<std::pair<int, int>, cl_kernel> f32_f16_q1_ppb4_g8;
    // MQ_GQA=1 (no KV sharing) c8 for the gqa=1 / MHA decode class — brings the
    // cluster-parallel structure to the shape that otherwise falls to the two-pass
    // q1. Intel-only, DK=DV=128. o_acc[1][FA_CL_DV] = tiny register footprint.
    std::map<std::pair<int, int>, cl_kernel> f32_f16_q1_vec_mq_split_g1_c8;
    // NSG_SPLIT=2 specializations (WG=128): the c8 kernel's register footprint
    // caps its per-kernel WG at 128 on X2, below the stock 256/192 requirement.
    // 2 subgroups × FA_CL_NCL streams still gives 16 in-flight rows per WG.
    std::map<std::pair<int, int>, cl_kernel> f32_f16_q1_vec_mq_split_c8_ns2;
    std::map<std::pair<int, int>, cl_kernel> f32_f16_q1_vec_mq_split_g8_c8_ns2;
    // FA_CL_C=32 / MQ_GQA=8 / NSG_SPLIT=2 specialization for the DK=DV=256
    // GQA=8 class (Qwen3.5/3.6-35B-A3B: 16 Q heads, 2 KV heads). o_acc =
    // DV_VEC/32 × 8 = 128B/lane (in budget); the baseline fa1 path for this
    // shape has NO MQ/FD at all and pays an 8× KV re-read per Q head.
    std::map<std::pair<int, int>, cl_kernel> f32_f16_q1_vec_mq_split_g8_c32;
    // Alternative decode FA: 1 WG per (q_idx, q_head) with a __local K/V tile +
    // pure __local tree-reduce. Compiled only at DK=DV=128. Opt-in.
    std::map<std::pair<int, int>, cl_kernel> f32_f16_q1_local_tile;
    // hybrid local-tile + MQ + FD-split kernel for DK=DV=128 only
    std::map<std::pair<int, int>, cl_kernel> f32_f16_q1_local_mq_split;
    std::map<std::pair<int, int>, cl_kernel> f32_f16_q1_local_mq_split_g8;
    std::map<std::pair<int, int>, int>       f32_f16_bm;
    std::map<std::pair<int, int>, int>       f32_f16_bn;
    std::map<std::pair<int, int>, int>       f32_f16_wg_size;
    std::map<std::pair<int, int>, int>       f32_f16_split_wg_size;
    std::map<std::pair<int, int>, int>       f32_f16_split_nkv_threshold;
    // f32 Q / native q8_0 KV
    std::map<std::pair<int, int>, cl_kernel> f32_q8_0_q1;            // decode
    std::map<std::pair<int, int>, cl_kernel> f32_q8_0_q1_vec;        // DV-split + multi-subgroup decode
    std::map<std::pair<int, int>, cl_kernel> f32_q8_0_q1_split;      // flash-decoding pass 1
    // KV-head-coalesced + flash-decoding split for q8_0 KV; MQ_GQA=4 default,
    // _g8 second compile for the Qwen3-30B-A3B class (GQA=8).
    std::map<std::pair<int, int>, cl_kernel> f32_q8_0_q1_vec_mq_split;
    std::map<std::pair<int, int>, cl_kernel> f32_q8_0_q1_vec_mq_split_g8;
    // Cluster-parallel q8_0 decode, GQA=4 / NSG_SPLIT=2 / WG=128 program
    // (quant-KV long-context, dense GQA4 DK=128 class). Opt-in FA_C8=1.
    std::map<std::pair<int, int>, cl_kernel> f32_q8_0_q1_vec_mq_split_c8;
    std::map<std::pair<int, int>, cl_kernel> f32_q8_0_q1_vec_mq_split_g8_c8;  // GQA8 cluster (dk=64)
    // Head-split sibling of the above: MQ_GQA=4 x FA_HEAD_SUB=2 workgroups per
    // KV head, to cut the 592 B/WI the GQA8 form reports (f16's head-split
    // kernel is at 368 for the same shape).
    std::map<std::pair<int, int>, cl_kernel> f32_q8_0_q1_vec_mq_split_g8_c8_hs2;
    std::map<std::pair<int, int>, int>       f32_q8_0_q1_vec_mq_split_g8_c8_hs2_sub;  // FA_HEAD_SUB it was built with
    std::map<std::pair<int, int>, cl_kernel> f32_f16_q1_vec_mq_split_g8_hs2;  // gqa8 via MQ_GQA=4 x 2 WGs
    // Per-shape workgroup size and head-split factor for the above. fa_hs_wg /
    // fa_hs_sub below are single scalars written by the DK=64 build site; once a
    // second head dimension builds the same family they stop being unambiguous.
    std::map<std::pair<int, int>, int>       f32_f16_q1_vec_mq_split_g8_hs2_wg;
    std::map<std::pair<int, int>, int>       f32_f16_q1_vec_mq_split_g8_hs2_sub;
    std::map<std::pair<int, int>, cl_kernel> f32_f16_q1_vec_mq_split_gqa4_hs2;  // gqa4 via MQ_GQA=2 x 2 WGs
    // gqa16 at DK=128 via the same cluster kernel, MQ_GQA=16/sub over sub WGs per KV head
    std::map<std::pair<int, int>, cl_kernel> f32_f16_q1_vec_mq_split_g16_hs;
    std::map<std::pair<int, int>, int>       f32_f16_q1_vec_mq_split_g16_hs_wg;
    std::map<std::pair<int, int>, int>       f32_f16_q1_vec_mq_split_g16_hs_sub;
    // q1_vec_mq_split built alone (FA_MQ_SPLIT_ONLY) for a specific
    // (dk, dv, gqa), with its own MQ_NSG_SPLIT / FA_HEAD_SUB. Used where the
    // shared program either cannot hold the MQ family (DK=512) or produces a
    // kernel the device refuses to launch at the required workgroup size
    // (DK=256 gqa=8: per-kernel max 128 < required 192 on the X2-90).
    std::map<std::tuple<int, int, int>, cl_kernel> mq_narrow;
    std::map<std::tuple<int, int, int>, cl_kernel> mq_narrow_k_img;  // same, K as image1d_buffer_t
    std::map<std::tuple<int, int, int>, int>       mq_narrow_wg;
    std::map<std::tuple<int, int, int>, int>       mq_narrow_k_img_wg;  // the K-image build can settle on a narrower width
    std::map<std::tuple<int, int, int>, int>       mq_narrow_hs;
    std::map<std::tuple<int, int, int>, cl_kernel> mq_narrow_q8;     // q8_0-KV twin of mq_narrow
    std::map<std::tuple<int, int, int>, int>       mq_narrow_q8_wg;
    std::map<std::tuple<int, int, int>, int>       mq_narrow_q8_hs;
    int fa_hs_wg  = 128;  // workgroup size of the head-split program
    int fa_hs_sub = 2;    // FA_HEAD_SUB it was built with
    std::map<std::pair<int, int>, cl_kernel> f32_q8_0_mq_decode_g2;  // GQA 2, one work-group per Q head
    std::map<std::pair<int, int>, cl_kernel> f32_f16_mq_decode_g2;
    std::map<std::pair<int, int>, cl_kernel> f32_q8_0;               // prefill (baseline)
    std::map<std::pair<int, int>, cl_kernel> f32_q8_0_split;         // N_SPLIT>1 variant
    std::map<std::pair<int, int>, int>       f32_q8_0_split_wg_size;        // wg_size = bm*n_split
    std::map<std::pair<int, int>, int>       f32_q8_0_split_nkv_threshold;  // use split when n_kv >= this
    std::map<std::pair<int, int>, int>       f32_q8_0_split_bm;             // per-split BLOCK_M
    // f32 Q / native q4_0 KV
    std::map<std::pair<int, int>, cl_kernel> f32_q4_0_q1;
    std::map<std::pair<int, int>, cl_kernel> f32_q4_0_q1_vec;        // DV-split + multi-subgroup decode
    std::map<std::pair<int, int>, cl_kernel> f32_q4_0_q1_split;
    // KV-head-coalesced + flash-decoding split for q4_0 KV (dp4a K dot);
    // MQ_GQA=4 default, _g8 second compile for the Qwen3-30B-A3B class.
    std::map<std::pair<int, int>, cl_kernel> f32_q4_0_q1_vec_mq_split;
    std::map<std::pair<int, int>, cl_kernel> f32_q4_0_q1_vec_mq_split_g8;
    // Cluster-parallel q4_0 decode (MQ_GQA=8 / NSG_SPLIT=2 / WG=128 program;
    // gpt-oss DK=64 class). Opt-in via GGML_OPENCL_FA_C8=1.
    std::map<std::pair<int, int>, cl_kernel> f32_q4_0_q1_vec_mq_split_g8_c8;
    // Cluster-parallel q4_0 decode, GQA=4 / NSG_SPLIT=2 / WG=128 program
    // (quant-KV long-context, dense GQA4 DK=128 class). Opt-in FA_C8=1.
    std::map<std::pair<int, int>, cl_kernel> f32_q4_0_q1_vec_mq_split_c8;
    std::map<std::pair<int, int>, cl_kernel> f32_q4_0_mq_decode_g2;  // GQA 2, one work-group per Q head
    std::map<std::pair<int, int>, cl_kernel> f32_q4_0;
    std::map<std::pair<int, int>, cl_kernel> f32_q4_0_split;
    std::map<std::pair<int, int>, int>       f32_q4_0_split_wg_size;
    std::map<std::pair<int, int>, int>       f32_q4_0_split_nkv_threshold;
    std::map<std::pair<int, int>, int>       f32_q4_0_split_bm;
    // shared: flash-decoding merge + prefill prepass (kv-pad, mask-pad, blk class)
    std::map<std::pair<int, int>, cl_kernel> f32_merge;
    std::map<std::pair<int, int>, cl_kernel> kv_pad_f16;
    std::map<std::pair<int, int>, cl_kernel> mask_pad_f16;
    std::map<std::pair<int, int>, cl_kernel> blk_f16;
    // V transpose feeding the decomposed prefill path (see ggml_cl_flash_attn_decompose)
    std::map<std::pair<int, int>, cl_kernel> v_transpose_f16;
    cl_kernel kernel_fa_decompose_soft_max_4_f16 = nullptr;
    cl_kernel kernel_fa_decompose_scale_rows_f32 = nullptr;
    cl_kernel kernel_mul_mm_f16_f32_kq_p8 = nullptr;
    cl_kernel kernel_mul_mm_q8_f32_kqv = nullptr;
    cl_kernel kernel_fa_p8_fixup = nullptr;
    cl_kernel kernel_fa_kqv_direct_f16 = nullptr;
    cl_kernel kernel_fa_kqv_direct_reduce = nullptr;
    cl_kernel kernel_fa_v_transpose_q8 = nullptr;
    cl_kernel kernel_fa_q8_rows_f16 = nullptr;
    cl_kernel kernel_fa_q8_rows_f32 = nullptr;
    cl_kernel kernel_mul_mm_q8_kq_p8 = nullptr;
    cl_kernel kernel_mul_mm_q8_kq_p8_dk512 = nullptr;
    // generic prefill tile dims (f16 / f32 paths)
    std::map<std::pair<int, int>, int>       bm;
    std::map<std::pair<int, int>, int>       bn;
    // attempted (variant, (dk, dv))
    // all attempted FA kernels appear here, but those not registered failed compilation
    std::set<std::pair<int, std::pair<int, int>>> variant_attempted;

    // Flash-decoding partials scratch, reused across FA calls. Decode issues
    // one FD dispatch per attention layer, so a per-call clCreateBuffer /
    // clReleaseMemObject pair costs one driver round-trip per layer per token.
    // Reuse is safe on the in-order queue: the split kernel fully writes the
    // range the immediately following merge reads, and no FA call outlives its
    // own merge.
    cl_mem fd_partial_pool      = nullptr;
    size_t fd_partial_pool_size = 0;

    // prefill in on-chip global memory, key is (dk, dv, gqa)
    std::map<std::tuple<int, int, int>, cl_kernel> gmem_kernels;
    // the same for a few query rows, key is (dk, dv, rows per job)
    std::map<std::tuple<int, int, int>, cl_kernel> gmem_decode_kernels;
    ggml_cl_buffer gmem;
    cl_mem gmem_counters = nullptr;

    // FA bin kernels
    cl_kernel kernel_flash_attn_f32_f16_bin;

    cl_kernel kernel_repack_q_for_wmm;
    cl_kernel kernel_repack_k_for_wmm;
    cl_kernel kernel_repack_v_for_wmm;
    cl_kernel kernel_repack_mask_for_wmm;
    cl_kernel kernel_repack_k_for_wmm_f32 = nullptr;
    cl_kernel kernel_repack_v_for_wmm_f32 = nullptr;
    // x2ue
    cl_kernel kernel_fa_scale_rows_f32;
    cl_kernel kernel_fa_kqv_direct_f16_c8 = nullptr;
    cl_kernel kernel_fa_kqv_direct_q8_0 = nullptr;
    cl_kernel kernel_mul_mm_q8_kqv = nullptr;
    cl_kernel kernel_mul_mm_q8_kq = nullptr;
    cl_kernel kernel_fa_q8_rows_q8_0 = nullptr;
    cl_kernel kernel_fa_v_transpose_q8_q8_0 = nullptr;
    // coopmat FA, one set per K/V type (f16, q8_0, q4_0) and head size DK = DV = 64, 128, 256, 512
    // (+ 80, 96, 112 and DK/DV 96/64, 192/128, 320/256, 576/512 for f16) (indices ggml_cl_fa_coopmat_kv_idx,
    // ggml_cl_fa_coopmat_hd_idx)
    struct fa_coopmat_kernels {
        cl_kernel plain   = nullptr;
        cl_kernel sb      = nullptr;     // small batch: P streamed into P.V
        cl_kernel rows    = nullptr;     // K/V row lists (ggml_flash_attn_ext_rows; f16, DK <= 256)
        cl_kernel sb_rows = nullptr;
        cl_kernel reduce  = nullptr;     // combines the KV splits
        cl_kernel prefill = nullptr;     // DV = 256 prefill: O dims split over two waves (FA_DV_SPLIT)
        cl_kernel vec     = nullptr;     // single-token decode without the matrix unit (head <= 128)
        cl_kernel deq     = nullptr;     // q8_0 / q4_0: K/V to f16 for the f16 prefill build; f16: V without inf / nan
        cl_kernel i8      = nullptr;     // prefill with int8 Q K^T (FA_QK_I8); the only f16 build at DK 512
        cl_kernel i8_pre[5] = {};        // its pre-pass
        int       ndv     = 1;           // waves per 64 rows of plain / sb (DV = 512 splits O over them)
        bool      shared_s = false;      // those waves form one work group and share S (FA_SHARED_S)
    } fa_coopmat[3][11];
};

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
struct ggml_cl_adreno_xmem_attn_scratch {
    cl_mem q_img = nullptr;
    cl_mem k_img = nullptr;
    cl_mem v_img = nullptr;
    cl_mem out_img = nullptr;
    cl_mem k_transpose_buf = nullptr;
    cl_mem k_transpose_img1d = nullptr;
    cl_mem k_packed_buf = nullptr;
    cl_mem v_packed_buf = nullptr;
    cl_mem score_buf = nullptr;
    cl_mem prob_buf = nullptr;
    cl_mem score_img1d = nullptr;
    cl_mem prob_img1d = nullptr;
    cl_mem softmax_stats_img2d = nullptr;
    cl_mem xmem_qk = nullptr;
    cl_mem xmem_pv = nullptr;

    int n_q = 0;
    int n_kv = 0;
    int n_kv_padded = 0;
    int d_head_q = 0;
    int d_head_v = 0;
    int q_width = 0;
    int kv_heads_total = 0;
};

struct ggml_cl_adreno_xmem_attn_state {
    bool compiled = false;
    bool logged = false;

    cl_kernel kernel_q_f32_to_img_scaled = nullptr;
    cl_kernel kernel_kv_f32_to_img_gqa = nullptr;
    cl_kernel kernel_kv_f16_to_img_gqa = nullptr;
    cl_kernel kernel_img_to_f32 = nullptr;
    cl_kernel kernel_k_gather = nullptr;
    cl_kernel kernel_pack_k = nullptr;
    cl_kernel kernel_qk_gemm = nullptr;
    cl_kernel kernel_softmax_reduce_basic = nullptr;
    cl_kernel kernel_softmax_apply_basic = nullptr;
    cl_kernel kernel_mask_scores = nullptr;
    cl_kernel kernel_pack_v = nullptr;
    cl_kernel kernel_pv_gemm = nullptr;

    ggml_cl_adreno_xmem_attn_scratch scratch;
};
#endif

// backend context
// Per-node fingerprint used to decide whether a recorded dispatch sequence is
// still valid for the current cgraph (mirrors ggml-cuda's node_properties +
// memcmp). Any change in op, tensor dims/strides, or buffer data pointers
// invalidates the recording and forces a re-record.
struct ggml_cl_node_fingerprint {
    int     op;
    void *  dst_data;
    int64_t dst_ne[GGML_MAX_DIMS];
    size_t  dst_nb[GGML_MAX_DIMS];
    void *  src_data[GGML_MAX_SRC];
    int64_t src_ne[GGML_MAX_SRC][GGML_MAX_DIMS];
    size_t  src_nb[GGML_MAX_SRC][GGML_MAX_DIMS];
    // op_params capture position/scale-style scalars baked into kernel args
    int32_t op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t)];
    // Every OpenCL buffer reports the same base address, so `data` is only an offset into its
    // buffer; the cl_mem behind each tensor tells a reallocated buffer from the recorded one.
    cl_mem  dst_mem;
    cl_mem  src_mem[GGML_MAX_SRC];
};

// One recorded graph. The cache holds a few, so graphs that alternate (a speculative draft
// step and the verify batches of each width) each keep their recording.
struct ggml_cl_rec_entry {
    const void *                          key  = nullptr;  // cgraph->nodes[0]
    uint64_t                              uid  = 0;        // cgraph->uid when last matched
    std::vector<ggml_cl_node_fingerprint> fp;
    cl_recording_qcom                     rec  = nullptr;  // null until the graph is seen a second time
    std::vector<cl_recording_qcom>        more;            // further chunks of a graph larger than one recording
    std::vector<cl_mem>                   kept;            // per-call objects the recording uses
    uint64_t                              last = 0;        // last use, for eviction
};

// x2ue: defined in a .cpp, used by inline code in this header
extern std::vector<std::unique_ptr<ggml_backend_opencl_device_context>> g_ggml_backend_opencl_dev_ctxs;
extern std::vector<ggml_backend_device> g_ggml_backend_opencl_devices;
extern int                        g_cl_rec_live;
void ggml_cl_rec_flush_kept();
void ggml_cl_rec_release_list(std::vector<cl_mem> & v);
bool ggml_cl_mul_mv_f16_pl(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const ggml_tensor * gate);

struct ggml_backend_opencl_context {
    int ref_count;

    cl_device_id device;
    std::string device_name;

    ggml_cl_version platform_version;
    ggml_cl_version opencl_c_version;

    // argmax and argsort are loaded in supports_op; argsort availability depends on the compiled kernel's workgroup limit.
    bool kernels_loaded_argmax = false;
    bool kernels_loaded_argsort = false;
    // TOP_K is loaded from supports_op for the same reason as argsort: whether a
    // row is servable depends on the workgroup the compiled kernel can launch.
    bool kernels_loaded_top_k = false;
    bool kernels_loaded_fa_sparse = false;
    bool kernels_loaded_pad = false;
    // rest of the kernels are currently always loaded in alloc_buffer.
    bool kernels_loaded = false;

    std::string driver_version;

    GPU_FAMILY gpu_family;
    ADRENO_GPU_GEN adreno_gen;

    size_t alignment;
    size_t global_mem_size;
    size_t max_alloc_size;
    cl_ulong local_mem_size = 0;
    size_t max_workgroup_size;
    size_t gmem_size = 0;                    // cl_qcom_onchip_global_memory
    bool fp16_support;
    bool half_denorm_support = false;        // CL_DEVICE_HALF_FP_CONFIG & CL_FP_DENORM (A7X flushes f16 denorms)
    bool has_vector_subgroup_broadcast;
    // On some Adreno compilers a program cannot define any kernel after a kernel that calls
    // a subgroup builtin (sub_group_reduce_*, _scan_*, _shuffle_*): the build fails with -6,
    // or crashes outright in a larger program. A subgroup kernel that comes last is fine, and
    // a program with no subgroup builtins is fine at any size. It is the ordering that breaks
    // the compiler, not the kernel count. Such a device gets one program per kernel, which
    // trivially satisfies the rule.
    bool split_kernel_programs = false;
    bool has_khr_subgroup_shuffle = false;
    bool has_subgroup_shuffle = false;       // cl_khr_subgroup_shuffle or cl_qcom_subgroup_shuffle
    bool has_qcom_subgroup_shuffle = false;  // specifically cl_qcom_subgroup_shuffle
    bool has_integer_dot_product = false;    // cl_khr_integer_dot_product (dp4a); kernels #ifdef on the same name
    bool use_q40_gemv_dp4a    = false;       // Adreno 650 with cl_qcom_dot_product8
    int  qcom_int_dot = -1;                  // -1 unknown, 0 no, 1 yes; BUILD-probed, see ggml_cl_qcom_int_dot_ok
    cl_uint compute_units = 0;               // CL_DEVICE_MAX_COMPUTE_UNITS (scale axis for tuning formulas)
    int gen_level = GEN_LEVEL_NONE;          // ordered capability level (see adreno_gen_level); set at init,
                                             // ADRENO_UNKNOWN -> optimistic highest-known + GGML_OPENCL_GEN_LEVEL override

    // dp4a MoE GEMM/GEMV paths gate on capability, not chip identity, so any
    // Adreno advertising the integer-dot extension (X2E, X1E, A8X/840, future
    // gens) inherits them.
    // upstream members (re-added after the x2ue merge)
    ggml_opencl_add_kernels add = {};
    ggml_opencl_add_id_kernels add_id = {};
    ggml_opencl_mul_kernels mul = {};
    ggml_opencl_div_kernels div = {};
    ggml_opencl_sub_kernels sub = {};
    ggml_opencl_scale_kernels scale = {};
    ggml_opencl_sqr_kernels sqr = {};
    ggml_opencl_sqrt_kernels sqrt = {};
    ggml_opencl_mean_kernels mean = {};
    ggml_opencl_silu_kernels silu = {};
    ggml_opencl_gelu_kernels gelu = {};
    ggml_opencl_relu_kernels relu = {};
    ggml_opencl_sigmoid_kernels sigmoid = {};
    ggml_opencl_tri_kernels tri = {};
    ggml_opencl_fill_kernels fill = {};
    ggml_opencl_arange_kernels arange = {};
    ggml_opencl_clamp_kernels clamp = {};
    ggml_opencl_glu_kernels glu = {};
    ggml_opencl_norm_kernels norm = {};
    ggml_opencl_rms_norm_kernels rms_norm = {};
    ggml_opencl_l2_norm_kernels l2_norm = {};
    ggml_opencl_group_norm_kernels group_norm = {};
    ggml_opencl_diag_kernels diag = {};
    ggml_opencl_soft_max_kernels soft_max = {};
    ggml_opencl_get_rows_kernels get_rows = {};
    ggml_opencl_set_rows_kernels set_rows = {};
    ggml_opencl_rope_kernels rope = {};
    ggml_opencl_cpy_kernels cpy = {};
    ggml_opencl_repack_kernels repack = {};
    ggml_opencl_mul_mat_kernels mul_mat = {};
    ggml_opencl_mul_mat_id_kernels mul_mat_id = {};
    ggml_opencl_solve_tri_kernels solve_tri = {};
    ggml_opencl_im2col_kernels im2col = {};
    ggml_opencl_im2col_3d_kernels im2col_3d = {};
    ggml_opencl_col2im_1d_kernels col2im_1d = {};
    cl_kernel kernel_pool_1d_f32 = nullptr;
    cl_kernel kernel_pool_1d_max_f32 = nullptr;
    cl_kernel kernel_conv_transpose_1d_f32 = nullptr;
    cl_kernel kernel_pool_2d_f32 = nullptr;
    cl_kernel kernel_pool_2d_max_128_f32 = nullptr;
    cl_kernel kernel_sum_f32 = nullptr;
    cl_kernel kernel_roll_f32 = nullptr;
    ggml_opencl_argmax_kernels argmax = {};
    ggml_opencl_top_k_kernels top_k = {};
    ggml_opencl_top_k_mask_kernels top_k_mask = {};
    ggml_opencl_lightning_indexer_kernels lightning_indexer = {};
    ggml_opencl_argsort_kernels argsort = {};
    ggml_opencl_dsv4_hc_kernels dsv4_hc = {};
    ggml_opencl_sum_rows_kernels sum_rows = {};
    ggml_opencl_cumsum_kernels cumsum = {};
    ggml_opencl_repeat_kernels repeat = {};
    ggml_opencl_pad_kernels pad = {};
    ggml_opencl_tanh_kernels tanh = {};
    ggml_opencl_neg_kernels neg = {};
    ggml_opencl_exp_kernels exp = {};
    ggml_opencl_expm1_kernels expm1 = {};
    ggml_opencl_abs_kernels abs = {};
    ggml_opencl_xielu_kernels xielu = {};
    ggml_opencl_unary_ext_kernels unary_ext = {};
    ggml_opencl_softplus_kernels softplus = {};
    ggml_opencl_upscale_kernels upscale = {};
    ggml_opencl_concat_kernels concat = {};
    ggml_opencl_conv_2d_kernels conv_2d = {};
    ggml_opencl_conv_2d_dw_kernels conv_2d_dw = {};
    ggml_opencl_conv_3d_kernels conv_3d = {};
    ggml_opencl_ssm_conv_kernels ssm_conv = {};
    ggml_opencl_gated_delta_net_kernels gated_delta_net = {};
    ggml_opencl_ssm_scan_kernels ssm_scan = {};
    ggml_opencl_timestep_embedding_kernels timestep_embedding = {};

    bool adreno_dp4a_moe() const {
        return gpu_family == GPU_FAMILY::ADRENO && has_integer_dot_product;
    }
    // The dense dp4a GEMMs must NOT gate on the extension alone: X1E advertises
    // it but its compiler spills the dense dp4a kernels (792B vs 352B private
    // on X2) and they lose to f16 there. Gate on the ISA capability LEVEL (>=),
    // not chip identity: X2-class = the X2/8-Elite generation (X2E, its mobile
    // twin A8X = Adreno 830/840) and anything newer. A future higher gen
    // inherits these without a code edit; an unknown chip gets them via the
    // optimistic init default (dialable with GGML_OPENCL_GEN_LEVEL).
    bool adreno_x2_class() const {
        return gpu_family == GPU_FAMILY::ADRENO && gen_level >= GEN_LEVEL_X2;
    }
    // Multi-token gated_delta_net geometry (see ggml_opencl_gdn_lanes_per_column).
    // The 16-float state shard wins on every axis from A7X up (740, 840, X2-90)
    // but costs an A6X 11-28% of prefill while winning only the n_tokens=2..8
    // band it never runs a GDN model at; below A7X keep the inherited 8x4.
    // Intel is unmeasured and keeps the inherited geometry too.
    bool gdn_narrow_shard() const {
        return gpu_family == GPU_FAMILY::ADRENO && gen_level >= GEN_LEVEL_A7X;
    }

    // Derived FA tuning (scale axis of the capability/scale model): computed
    // once in ggml_cl2_init after the identity/capability/scale queries, read
    // by the compile/dispatch sites instead of per-chip constants there.
    //
    // fa_c8_cluster: GQA4 c8 cluster width the FA programs compile at (the g8
    // programs use 2x). 0 = kernel-default widths (C=8 / g8 16). On X2-class
    // the deciding property is per-lane o_acc register pressure: those
    // compilers spill the kernel-default widths (868/916B private, c8 loses
    // e2e) and need 16/32 to keep o_acc at 128B/lane. X1E's compiler holds the
    // defaults unspilled, yet measured wide-C is STILL a win there (hp-hamoa
    // 2026-07-10: C=16 = +28-30% on DK128-GQA4 decode, neutral on DK64 / GQA1
    // / quant-KV), so every c8-default-on gen (>= X1E) takes base 16.
    // GGML_OPENCL_FA_CL_C={8,16,32} overrides for per-device A/B.
    // fa_c8_cluster is the base/quant-KV width; fa_c8_cluster_f16 is the f16
    // GQA4-dense width, which wants a WIDER cluster on the 12-CU A8X (hphq
    // 2026-07-09: f16 C=32 beats C=16 by +25.7%, while quant KV stays best at
    // 16). Three validated f16 points: X1E @6 CU -> 16, A8X @12 CU -> 32,
    // X2E @16 CU -> 16 — NOT monotonic in compute-unit count, so the width is
    // encoded per-gen; do not generalize to f(n_cu). The g8 (GQA8) program
    // always doubles the BASE width (never the f16 32: 2x=64 trips the kernel
    // cluster guard).
    int  fa_c8_cluster = 0;
    int  fa_c8_cluster_f16 = 0;
    // fa_c8_default_on: cluster-parallel decode FA default. Gated on gen_level
    // >= X1 (X1E, A8X/840, X2E and newer). All device-validated: X2E (wide-C
    // re-measure 2026-07-07), X1E (hp-hamoa 2026-07-04/05), A8X (hphq 840
    // 2026-07-09: c8 +296..563% tg at d4096/d8192, coherent). Newer/unknown
    // gens inherit via the optimistic init default.
    bool fa_c8_default_on = false;

    bool disable_fusion;
    uint64_t graph_serial = 0;                   // number of the graph_compute call being run
    bool fuse_rope_set_rows = true;  // opt-out GGML_OPENCL_FUSE_ROPE_SET_ROWS=0
    bool fuse_rms_rope = true;       // opt-out GGML_OPENCL_FUSE_RMS_ROPE=0
    bool fuse_rope_2d = true;        // opt-out GGML_OPENCL_FUSE_ROPE_2D=0 (two ropes on disjoint dims)
    bool fuse_add_norm = true;       // opt-out GGML_OPENCL_FUSE_ADD_NORM=0 (residual add and its bias add fused into norm*w + b)
    bool fuse_qkv_rope = true;       // opt-out GGML_OPENCL_FUSE_QKV_ROPE=0 (qkv bias add fused into the rope of Q and K)
    bool fuse_gdn_cache = true;      // opt-out GGML_OPENCL_FUSE_GDN_CACHE=0
    bool fuse_gdn_state = true;      // opt-out GGML_OPENCL_FUSE_GDN_STATE=0 (read the input state from the cache)
    bool fuse_clamp = true;                      // opt-out GGML_OPENCL_FUSE_CLAMP=0 (a CLAMP applied by the op that reads it)
    std::vector<ggml_cl_clamp_fold> clamp_folds; // this graph's folded CLAMPs
    bool fuse_fa_cast = true;                    // opt-out GGML_OPENCL_FUSE_FA_CAST=0 (an f32 -> f16 cast of K / V read straight by the library flash attention prefill)
    std::vector<ggml_cl_fa_cast_fold> fa_cast_folds; // this graph's folded K / V casts, last node first
    bool fuse_glu_q8_act = true;                 // opt-out GGML_OPENCL_FUSE_GLU_Q8_ACT=0 (a split GEGLU computed by the activation quantizer of the int8 q8_0 GEMM that reads it)
    bool fuse_gelu_q8_act = true;                // opt-out GGML_OPENCL_FUSE_GELU_Q8_ACT=0 (a bias ADD + GELU computed by the activation quantizer of the int8 q8_0 GEMM that reads it)
    std::vector<ggml_cl_glu_fold> glu_folds;     // this graph's folded GEGLUs and GELUs
    bool share_q8_act = true;                    // opt-out GGML_OPENCL_SHARE_Q8_ACT=0 (one activation quantization for the int8 q8_0 GEMMs that read the same input)
    std::vector<const ggml_tensor *> q8_act_reuse; // this graph's MUL_MATs that may reuse the previous one's quantized activation
    ggml_cl_q8_act_live q8_act_live;             // what prealloc_moe_qa / da hold, mem == nullptr when unknown
    bool q8_act_reuse_ok = false;                // the MUL_MAT being dispatched is in q8_act_reuse
    bool q8_act_quantized = false;               // the last MUL_MAT / MUL_MAT_ID dispatch went through the q8_1 quantizer
    bool fuse_cpy_slots = true;      // opt-out GGML_OPENCL_FUSE_CPY_SLOTS=0 (offset-stepped cpy run in one launch)
    bool fuse_mm_gelu = false;       // opt-IN GGML_OPENCL_FUSE_MM_GELU=1 (not byte-identical: scalar vs vector tanh)
    bool fuse_mm_glu = true;         // opt-out GGML_OPENCL_FUSE_MM_GLU=0 (byte-identical gate+up GEMV + GLU, q4_K FFN)
    bool fuse_rms_rope_set_rows = false; // opt-IN GGML_OPENCL_FUSE_RMS_ROPE_SET_ROWS=1 (cross-gap K-cache scatter fold)
    bool fuse_unary_mul = true;      // opt-out GGML_OPENCL_FUSE_UNARY_MUL=0 (byte-identical sigmoid+mul, gated attention)
    bool f16_mrow = true;            // opt-out GGML_OPENCL_F16_MROW=0 (multi-row-per-WG f16 decode GEMV for attn proj + lm_head)
    int  f16_mrow_rpt = 1;           // GGML_OPENCL_F16_MROW_RPT={1,2,4} rows-per-subgroup register blocking for the mrow GEMV
    bool fuse_moe_glu = true;        // opt-out GGML_OPENCL_FUSE_MOE_GLU=0 (byte-identical combined gate_up MoE GEMV + GLU, q4_K)
    // Separate gate/up MoE GEMV + GLU (q4_K). Default on the X2E, GGML_OPENCL_FUSE_MOE_GLU2=0/1
    // overrides. X2-90 tg with contiguous K chunks: Qwen3-30B-A3B +6%, Qwen3.5-35B-A3B +13%.
    bool fuse_moe_glu2 = false;
    bool fuse_moe_glu_mxfp4 = true;  // opt-out GGML_OPENCL_FUSE_MOE_GLU_MXFP4=0 (byte-identical separate gate/up + bias + swiglu_oai MoE GEMV, gpt-oss mxfp4)
    bool fuse_moe_bias_glu = true;   // opt-out GGML_OPENCL_FUSE_MOE_BIAS_GLU=0 (fold both add_id bias passes into swiglu_oai on the MoE prefill path, gpt-oss)
    bool fuse_moe_bias_combine = true; // opt-out GGML_OPENCL_FUSE_MOE_BIAS_COMBINE=0 (fold the down-projection add_id bias pass into the MoE combine)
    bool fuse_topk_moe = true;       // opt-out GGML_OPENCL_FUSE_TOPK_MOE=0 (router top-k + late softmax -> one kernel; replaces argsort/get_rows/soft_max)
    bool fuse_topk_moe_early = true;  // opt-out GGML_OPENCL_FUSE_TOPK_MOE_EARLY=0 (soft_max -> top-k -> renormalise; same kernel)
    bool fuse_moe_combine = true;    // opt-out GGML_OPENCL_FUSE_MOE_COMBINE=0 (router-weight mul + cross-expert add chain -> one weighted-sum kernel; +4-5% MoE prefill, PPL-parity; weights copied to scratch + bails on experts/dst alias)
    bool moe_gemm_ragged = true;     // opt-out GGML_OPENCL_MOE_RAGGED=0 (skip the ~50% per-expert padded tokens in the q4_K/q6_K MoE prefill GEMM tiles; byte-identical, +8-16% pp)

    // ragged moe, use int to directly pass to kernel
    cl_uint  adreno_use_moe_ragged;
    cl_uint  adreno_moe_ragged_skip_gran;
    cl_uint  adreno_use_moe_ragged_dp4;   // ragged tiles in the malu int8 MoE bin GEMMs (GGML_OPENCL_MOE_RAGGED)

    bool adreno_has_large_buffer;
    bool adreno_use_large_buffer;
#if GGML_OPENCL_TARGET_VERSION >= 210
    decltype(&clGetKernelSubGroupInfo) get_kernel_sub_group_info = nullptr;
#endif
#if GGML_OPENCL_TARGET_VERSION >= 300
    decltype(&clCreateBufferWithProperties) create_buffer_with_properties = nullptr;
#endif
    bool adreno_large_buffer_requested = false;  // env asked for it (may be declined below)
    bool adreno_large_buffer_used = false;  // the >2 GB retry actually fired at least once
    bool adreno_use_bin_kernels;
    get_adreno_bin_kernel_func_t get_adreno_bin_kernel_func = nullptr;
    ggml_cl_compiler_version adreno_cl_compiler_version;
    // The q6_K flat mul_mat codegen workarounds are needed by old E031 compilers only.
    bool q6_k_flat_old_compiler = false;

    std::string kernel_compile_opts;  // cached for lazy-compiled kernels.

    int adreno_wave_size;

    cl_bool non_uniform_workgroups;
    size_t  image_max_buffer_size;
    size_t  image2d_max_width;
    size_t  image2d_max_height;
    size_t  image3d_max_width;
    size_t  image3d_max_height;
    size_t  image3d_max_depth;

    cl_device_svm_capabilities svm_caps;

    cl_context context;
    cl_command_queue queue;

    // --- cl_qcom_recordable_queues state (decode dispatch-overhead reduction) ---
    bool             rec_supported = false;   // extension present
    bool             rec_enabled   = false;   // opt-in via GGML_OPENCL_RECORDABLE_QUEUE
    cl_command_queue rec_queue     = nullptr; // CL_QUEUE_RECORDABLE_QCOM queue used only to capture
    cl_uint          rec_max_size  = 0;       // CL_DEVICE_RECORDABLE_QUEUE_MAX_SIZE_QCOM
    ggml_clNewRecordingQCOM_fn      clNewRecordingQCOM     = nullptr;
    ggml_clEndRecordingQCOM_fn      clEndRecordingQCOM     = nullptr;
    ggml_clReleaseRecordingQCOM_fn  clReleaseRecordingQCOM = nullptr;
    ggml_clEnqueueRecordingQCOM_fn  clEnqueueRecordingQCOM = nullptr;
    // recorded graphs, most of them small-batch decode / verify graphs
    std::vector<ggml_cl_rec_entry>  rec_cache;
    uint64_t                        rec_tick = 0;
    bool                            rec_active = false; // true while capturing into rec_queue
    bool                            rec_fa_blocked = false; // a FLASH_ATTN_EXT path could not be recorded
    int                             rec_dispatch_count = 0; // dispatches in the last capture
    cl_int                          rec_enqueue_err = CL_SUCCESS; // first failed enqueue in the current capture
    // A graph with more dispatches than one recording holds (CL_DEVICE_RECORDABLE_QUEUE_MAX_SIZE_QCOM,
    // 4096 on the 840 against ~2.2k for Qwen4-35B-A3B decode) is captured as several recordings,
    // switched every rec_chunk_cap dispatches and replayed in order.
    cl_recording_qcom               rec_cur = nullptr;      // recording being captured into
    std::vector<cl_recording_qcom>  rec_done;               // finished chunks of the current capture
    cl_uint                         rec_chunk_cap = 0;      // dispatches per chunk, 0 = no limit
    cl_uint                         rec_chunk_n = 0;        // dispatches in rec_cur
    bool                            rec_chunk_err = false;  // a chunk switch failed during this capture

    // prealloc buffer for transposing activations
    ggml_cl_buffer prealloc_act_trans;
    // host reads and writes of small tensors go through these, see ggml_cl_use_staging()
    ggml_cl_buffer staging_read;
    ggml_cl_buffer staging_write;
    // small writes wait here and go out together, see ggml_cl_flush_writes()
    struct queued_write {
        cl_mem dst;
        size_t dst_offset;
        size_t src_offset;
        size_t size;
    };
    std::vector<queued_write> queued_writes;
    std::vector<uint8_t>      queued_data;
    ggml_cl_buffer prealloc_splitk_partial;  // [ksplit * M] partials for split-K GEMV
    ggml_cl_buffer prealloc_q2a_q;   // int8 activations of the q2_0 mc GEMV [N * K]
    ggml_cl_buffer prealloc_q2a_d;   // their (scale, scale * sum) per 64 [N * K/64] float2
    // q8_1-quantized reordered MoE activations for the dp4a prefill GEMM.
    ggml_cl_buffer prealloc_moe_qa;   // int8 quants  [tok_slots * ne00]
    ggml_cl_buffer prealloc_topk_val;  // TOP_K stage-1 candidate values  [nrows * ncand]
    ggml_cl_buffer prealloc_fa_sparse; // sparse FA: count + idx[cap] + K/V/mask gathered over cap cells
    ggml_cl_buffer prealloc_topk_idx;  // TOP_K stage-1 candidate columns [nrows * ncand]
    ggml_cl_buffer prealloc_topk_ord;  // TOP_K stage-2 argsort output    [nrows * ncand]
    ggml_cl_buffer prealloc_moe_da;   // per-block d  [tok_slots * ne00/32] (half)
    ggml_cl_buffer prealloc_moe_sa;   // per-block s  [tok_slots * ne00/32] (half)
    // per-tile transposed qa/da and on-chip scratch for the ldck dp4a MoE GEMM
    ggml_cl_buffer prealloc_moe_qa_trans;    // int8 quants  [tok_slots * ne00]
    ggml_cl_buffer prealloc_moe_da_trans;    // per-block d  [tok_slots * ne00/32] (float)
    ggml_cl_buffer prealloc_moe_qda_on_chip;

    // Gemma-4 per-layer-block megakernel (software-grid-barrier) scratch.
    ggml_cl_buffer prealloc_mega_pl_scratch;  // y1[n_pl] + y2[n_pl] + y3[D] f32
    ggml_cl_buffer prealloc_mega_pl_counters; // [3] int grid-barrier counters
    bool           mega_perlayer = false;     // opt-in GGML_OPENCL_MEGA_PERLAYER
    // int8-quantized Q for the dp4a fa=0 prefill KQ GEMM off a quantized K cache
    ggml_cl_buffer prealloc_kq_qq;   // int8 Q         [D_B * N * K]
    ggml_cl_buffer prealloc_kq_qd;   // per-block d    [D_B * N * K/32] (half)
    ggml_cl_buffer prealloc_kq_qs;   // per-block sum(q) [D_B * N * K/32] (float, q4_0 only)

    // Pool of persistent image1d_buffer views over KV-cache layers, keyed by
    // (parent buffer, offset within parent). Used by the IMG-variant KQ/KQV
    // dispatch paths to avoid per-call clCreateSubBuffer + clCreateImage +
    // pending-release-queue churn on long-context decode (which was
    // catastrophic on Qwen3.6-35B-A3B: 0.99 t/s vs 14.33 t/s on the smaller
    // 30B model). Entries grow if a later dispatch sees a larger byte-span;
    // released in free().
    struct ImagePoolKey {
        uintptr_t buf;
        uint64_t  offset;
        bool operator<(const ImagePoolKey & o) const {
            if (buf != o.buf) return buf < o.buf;
            return offset < o.offset;
        }
    };
    struct ImagePoolEntry {
        cl_mem sub_buffer = nullptr;
        cl_mem image      = nullptr;
        size_t k_bytes    = 0;
        cl_channel_type channel_data_type = CL_FLOAT;
    };
    std::map<ImagePoolKey, ImagePoolEntry> kq_img_pool;
    std::map<ImagePoolKey, ImagePoolEntry> kqv_img_pool;
    // Separate pool for the q8_0 K-cache KQ image: CL_R/CL_UNSIGNED_INT32 (4-byte
    // pixel) rather than the f16 pool's CL_RGBA/CL_FLOAT, so a 136-byte q8_0 row
    // (DK=128 = 4 blocks x 34 B) maps to exactly 34 integer pixels.
    std::map<ImagePoolKey, ImagePoolEntry> kq_img_pool_q8;

    // Pool for the on-device f16 buffer backing the non-FA quantized-K (q8_0/q4_0)
    // KV-cache dequant path. Keyed by the stable KV-cache device buffer + view offset
    // so one buffer is reused (and grown) across decode steps instead of being
    // allocated/freed per attention op. The per-op churn exhausts the allocator on
    // deep-context 20 GB MoE decode (old clCreateBuffer hit GGML_ASSERT). Buffer stored
    // in .image; .k_bytes = current capacity. Released at teardown.
    std::map<ImagePoolKey, ImagePoolEntry> dequant_f16_pool;

    // prealloc buffers for src0 and src1
    ggml_cl_buffer prealloc_src0;
    ggml_cl_buffer prealloc_src1;
    ggml_cl_buffer prealloc_src1_cont; // permuted f32 src1 of a quantized matmul
    ggml_cl_buffer prealloc_top_k;
    ggml_cl_buffer prealloc_cumsum;
    ggml_cl_buffer prealloc_transpose;

    // K and V of a quantized cache dequantized to f16, one layer
    ggml_cl_buffer prealloc_fa_k16;
    ggml_cl_buffer prealloc_fa_v16;

    // Scratch for the decomposed prefill flash-attention path: transposed V, the
    // KQ scores (softmaxed in place) and the KQV result before it is permuted into
    // dst. Sized per query chunk, so they do not scale with the ubatch.
    ggml_cl_buffer prealloc_fa_vt;
    ggml_cl_buffer prealloc_fa_kq;
    ggml_cl_buffer prealloc_fa_kqv;
    // Row sums published by the deferred-normalisation softmax.
    ggml_cl_buffer prealloc_fa_sums;
    ggml_cl_buffer prealloc_fa_vtq;
    ggml_cl_buffer prealloc_fa_vtd;
    ggml_cl_buffer prealloc_fa_pq;
    ggml_cl_buffer prealloc_fa_pd;
    // fused KQ+softmax (kq_p8): per-32-block score max and exp-sum, one float each.
    ggml_cl_buffer prealloc_fa_bmax;
    ggml_cl_buffer prealloc_fa_bsum;
    // int8 KQ: K and the Q chunk as int8 with per-32 half scales along dk.
    ggml_cl_buffer prealloc_fa_kq_q;
    ggml_cl_buffer prealloc_fa_kq_d;
    ggml_cl_buffer prealloc_fa_qq_q;
    ggml_cl_buffer prealloc_fa_qq_d;
    // Diagnostic: force the decomposition's GEMMs onto the generic mul_mat path,
    // to tell a bug in this plumbing apart from one in the tuned image kernels.
    bool fa_decompose_generic_gemm = false;

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    ggml_cl_buffer prealloc_adreno_xmem_const;
    // xmem GEMM scratch, reused across calls: packed weights, packed activations, packed result
    ggml_cl_buffer  prealloc_adreno_xmem_weight;
    ggml_cl_image2d adreno_xmem_src_img;
    ggml_cl_image2d adreno_xmem_dst_img;
    bool adreno_xmem_gemm_enabled = false;
#endif

    // prealloc buffers for MoE router table preprocess
    bool toggle_reorder = false;
    // backends with a graph enqueued since the last synchronize; they share the queue
    std::set<ggml_backend_t> pending_backends;
    // the routing table the post-router tables were last built from; cleared per graph
    const ggml_tensor * moe_reorder_ids = nullptr;
    ggml_cl_buffer prealloc_router_ids;   // aligned copy of a router table at an unaligned offset
    ggml_cl_buffer prealloc_post_router;
    ggml_cl_buffer prealloc_emap;
    ggml_cl_buffer prealloc_hist;
    ggml_cl_buffer prealloc_tile_offset;
    ggml_cl_buffer prealloc_total_tiles;
    ggml_cl_buffer prealloc_slot_counter;

    cl_program program_add;
    cl_program program_add_id;
    cl_program program_moe_add_id_glu;
    cl_program program_clamp;
    cl_program program_cvt;
    cl_program program_gelu;
    cl_program program_gemv_noshuffle_general;
    cl_program program_gemv_noshuffle;
    cl_program program_get_rows;
    cl_program program_set_rows;
    cl_program program_glu;
    cl_program program_im2col_f16;
    cl_program program_im2col_f32;
    cl_program program_mul_mat_Ab_Bi_8x4;
    cl_program program_mul_mv_q4_0_f32;
    cl_program program_mul_mv_q4_0_f32_v;
    cl_program program_mul_mv_q4_0_f32_8x_flat;
    cl_program program_mul_mv_q4_0_f32_1d_8x_flat;
    cl_program program_mul_mv_q4_0_f32_1d_16x_flat;
    cl_program program_mul_mv_q6_K;
    cl_program program_mul_mv_q8_0_f32, program_mul_mv_q8_0_f32_flat;
    cl_program program_mul_mv_mxfp4_f32;
    cl_program program_mul_mv_mxfp4_f32_flat;
    cl_program program_mul_mv_f16_f16;
    cl_program program_mul_mv_f16_f32_1row;
    cl_program program_mul_mv_f16_f32_mrow;
    cl_program program_mul_mv_f16_f32;
    cl_program program_mul_mv_f32_f32;
    cl_program program_mul;
    cl_program program_mul_mat_f16_f32_tiled;
    cl_program program_mul_mm_f16_f32_kqv;
    cl_program program_mul_mm_f16_f32_kq;
    cl_program program_mul_mm_f16_f32_kq_p8;
    cl_program program_div;
    cl_program program_sub;
    cl_program program_norm;
    cl_program program_relu;
    cl_program program_group_norm;
    cl_program program_rope;
    cl_program program_silu;
    cl_program program_sigmoid;
    cl_program program_unary_mul;
    cl_program program_softmax_f32;
    cl_program program_softmax_f16;
    cl_program program_softmax_4_f32;
    cl_program program_softmax_4_f16;
    cl_program program_mul_mm_q8_kqv;
    cl_program program_mul_mm_q8_kq;
    cl_program program_argsort_f32_i32;
    cl_program program_top_k = nullptr;
    cl_program program_sum_rows_f32;
    cl_program program_pad;
    cl_program program_upscale;
    cl_program program_conv_2d_f16;
    cl_program program_conv_2d_f32;
    cl_program program_conv_2d_f16_f32;
    cl_program program_tsembd;
    cl_program program_gemv_moe_mxfp4_f32, program_gemm_moe_mxfp4_f32;
    cl_program program_mul_mv_id_q4_0_f32_8x_flat;
    cl_program program_mul_mv_id_q8_0_f32, program_mul_mv_id_q8_0_f32_flat;
    cl_program program_mul_mv_id_mxfp4_f32;
    cl_program program_mul_mv_id_mxfp4_f32_flat;
    cl_program program_mul_mm_f32_f32_l4_lm;
    cl_program program_mul_mm_f16_f32_l4_lm;
    cl_program program_mul_mm_f16_f32_l4_lm_n8;   // same source, narrow N tile (verify widths)
    cl_program program_mul_mm_q8_0_f32_l4_lm;

    cl_kernel kernel_geglu, kernel_reglu, kernel_swiglu, kernel_swiglu_oai, kernel_swiglu_clamp, kernel_geglu_erf,
              kernel_geglu_quick, kernel_geglu_f16, kernel_reglu_f16, kernel_swiglu_f16, kernel_swiglu_oai_f16, kernel_swiglu_clamp_f16,
              kernel_geglu_erf_f16, kernel_geglu_quick_f16;
    int fa_kq_tn = 32;    // queries per int8 KQ workgroup, matches the kernel's KQ_TN
    int fa_kq_mb = 8;     // 64-row kv blocks per int8 KQ workgroup, matches the kernel's KQ_MB
    int fa_kqv_tn = 32;   // queries per int8 KQV workgroup, matches the kernel's KQV_TN
    int fa_kqv_nb = 8;    // P blocks per barrier in the int8 KQV
    ggml_opencl_fa_kernels fa;
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    ggml_cl_adreno_xmem_attn_state adreno_xmem_attn;
#endif
    // dp4a fa=0 prefill KQ straight off a quantized K cache (+ its Q int8 pre-pass)
    int       kq_dp4a_rows                   = 2;   // K rows per lane     (compiled in)
    int       kq_dp4a_cols                   = 32;  // query cols per tile (compiled in)
    // NSG each plane GEMV program was COMPILED with, after narrowing to a
    // workgroup the device will launch; the dispatch must use this, not the
    // requested value.
    int q2k_mv_nsg_eff = 0;
    int q3k_mv_nsg_eff = 0;
    int       iq4xs_mv_nsg_eff = 0;   // NSG the device actually accepts; see ggml_cl_nsg_fit

    // Same, for every other plane-split decode GEMV. Each of those programs is
    // compiled with a fixed NSG -- it sizes the local reduction array -- and is
    // then dispatched at 64*NSG work items, so a device that refuses that
    // workgroup cannot be accommodated at dispatch and the program has to be
    // rebuilt narrower. Zero means the program was never built.
    int       iq3s_mv_nsg_eff    = 0;
    int       iq3xxs_mv_nsg_eff  = 0;
    int       iq2xxs_mv_nsg_eff  = 0;
    int       iq2xxs_mc4_nsg_eff = 0;   // the mc4 variant is a program of its own
    int       iq2xs_mv_nsg_eff   = 0;
    int       iq2s_mv_nsg_eff    = 0;
    int       iq2s_mc4_nsg_eff   = 0;
    int       iq1s_mv_nsg_eff    = 0;
    int       iq1s_mc4_nsg_eff   = 0;
    int       iq1m_mv_nsg_eff    = 0;
    int       iq1m_mc4_nsg_eff   = 0;
    // Grid tables as image1d_buffer, filled once at init from the table the kernel
    // itself compiles in (see the *_grid_export kernels). Singletons; the backing
    // buffer is kept alongside so the image can never outlive it.
    cl_mem iq2s_grid_buf = nullptr, iq2s_grid_img = nullptr;
    // plane buffer -> its 16-bit image1d_buffer view. Weight planes live for the
    // model's lifetime, so the view is built once rather than per dispatch.
    std::map<cl_mem, cl_mem> plane_img_u16;
    cl_mem iq1s_grid_buf = nullptr, iq1s_grid_img = nullptr;
    // 2-bit twin of the above, half the bytes; see IQ1S_MV_G2
    cl_mem iq1s_grid2_buf = nullptr, iq1s_grid2_img = nullptr;
    cl_mem iq3s_grid_buf = nullptr, iq3s_grid_img = nullptr;
    // pre-signed IQ3_S table, 512 grid entries x 16 sign nibbles. See IQ3S_MV_SGRID.
    cl_mem iq3s_sgrid_buf = nullptr, iq3s_sgrid_img = nullptr;
    cl_mem iq3xxs_grid_buf = nullptr, iq3xxs_grid_img = nullptr;
    cl_mem iq1m_grid_buf = nullptr, iq1m_grid_img = nullptr;
    cl_mem iq2xxs_grid_buf = nullptr, iq2xxs_grid_img = nullptr;
    cl_mem iq2xs_grid_buf = nullptr, iq2xs_grid_img = nullptr;
    // Persistent q8_1 activation scratch for the int8 decode GEMV — grown on demand
    // to the largest K seen, reused across ops to avoid per-call clCreateBuffer churn.
    cl_mem q4k_i8_qa = nullptr;   // int8 quants   [cap_k]
    cl_mem q4k_i8_da = nullptr;   // per-block d   [cap_k/32]
    cl_mem q4k_i8_sa = nullptr;   // per-block d*sum [cap_k/32]
    int    q4k_i8_cap_k = 0;      // current scratch capacity in K elements
    // Multi-column twins of the flat q6_K GEMV (ne1 > 1): one weight pass per
    // N_COLS output columns. Two widths -- a 2-column build for ne1 == 2 and a
    // 4-column build above it -- because the accumulator block is what limits
    // occupancy, so the wider tile only pays once there are columns to fill it.
    // Null when the variant is disabled.
    int       q6k_flat_ndst = 16;  // tile the single-column flat GEMV was built with
    int       q6k_flat_nsg  = 2;
    int       q6k_flat_num_args = 17;  // 18 when built with ADRENO_OLD_COMPILER
    int       q6k_mc2_ndst = 0;   // N_DST each variant was built with
    int       q6k_mc4_ndst = 0;
    int       q6k_mc3_ndst = 0;
    // [size_idx][kda][tgpp] where size_idx: 0=S_V=16, 1=32, 2=64, 3=128; kda: 0 or 1.
    // tgpp 0 = TG variant (COLS_PER_LANE_GROUP=1), tgpp 1 = prefill variant (COLS_PER_LANE_GROUP=4).
    // [size_idx][kda][tgpp][replay]; replay 1 = the -DREPLAY=1 build for ggml_gated_delta_net_ext
    // Chunkwise (WY) gated_delta_net prefill, S_V=128 scalar gate only; see
    // kernels/gated_delta_net_chunk.cl. Default on for X2-class Adreno (GGML_OPENCL_GDN_CHUNK=0
    // opts out), GGML_OPENCL_GDN_CHUNK=1 opts in elsewhere;
    // GGML_OPENCL_GDN_CHUNK_NCOL={4,8,16} sets the state columns per scan workgroup.
    int  gdn_chunk_ncol = 8;
    bool gdn_chunk = false;
    ggml_cl_buffer prealloc_gdn_chunk; // W/Qg/Kg/U/P/gamma per (chunk, head, seq)
    ggml_cl_buffer prealloc_gdn_state; // state hand-over from the chunk scan to the recurrent tail
    ggml_cl_buffer prealloc_moe_combine_w;        // small scratch copy of the router weights (avoids dst-aliasing)

    // the register-A / packed-B (-DMOE_RP) build of each coopmat MoE GEMM, keyed by the original
    int       moe_flat_ndst = 8;   // rows per subgroup the flat q4_0 MoE GEMV was built with
    // Local size for the f32 l4_lm dispatch: (BM*BN)/(TM*TN). Set at program build
    // when the tile is overridden per-device (A8X builds with -DTN=4 -> 256).
    int f32_lm_nth0 = 128;
    // Same, for the quantized l4_lm GEMMs. Overridable via GGML_OPENCL_LM_*.
    int quant_lm_nth0 = 128;
    // Skinny-N variant for the GQA-folded KQ / KQV of a verify batch
    // (8 < ne11 <= mm_skinny_bn_max); the tile is a build-time constant.
    cl_program program_mul_mm_f16_f32_skinny = nullptr;
    int mm_skinny_tr = 2;   // rows per cluster
    int mm_skinny_tc = 16;  // columns per lane
    int mm_skinny_kl = 4;   // lanes per cluster (K phases); K step = 8 * kl
    int mm_skinny_cr = 16;  // clusters per column group
    int mm_skinny_bn_max = 64;

    ProfilingInfo profiling_info;

#if defined(GGML_OPENCL_USE_ADRENO_KERNELS) && defined(GGML_OPENCL_USE_ADRENO_BIN_KERNELS) && GGML_OPENCL_TARGET_VERSION >= 300
    std::map<std::string, cl_program> conv3d_gmem_programs;
    std::map<size_t, Conv3D_GMEM *> conv3d_gmem_cache;
#endif

    size_t get_kernel_workgroup_size(cl_kernel kernel) const {
        size_t workgroup_size = 0;
        size_t ret_size = 0;
        CL_CHECK(
            clGetKernelWorkGroupInfo(kernel, device, CL_KERNEL_WORK_GROUP_SIZE,
                sizeof(size_t), &workgroup_size, &ret_size));
        GGML_ASSERT(sizeof(size_t) == ret_size);
        return workgroup_size;
    }

    void enqueue_ndrange_kernel(cl_kernel kernel, cl_uint work_dim, size_t *global_work_size, size_t *local_work_size, const ggml_tensor * tensor) {
        // From the spec on clEnqueueNDRangeKernel:
        // If the device associated with command_queue is an OpenCL 2.1 or newer device,
        // and global_work_size is NULL or the value in any passed dimension is zero,
        // then the kernel command will trivially succeed after its event dependencies
        // are satisfied and subsequently update its completion event.
        // So this ensures such cases always return trivially without causing errors in
        // case of an older device.
        for (cl_uint i = 0; i < work_dim; i++) {
            if (global_work_size[i] == 0) {
                return;
            }
        }
        // While capturing into a recordable queue, only NDRange enqueues are
        // legal and the event must be NULL. The recordable queue also cannot
        // have profiling enabled, so skip the profiling path entirely.
        if (rec_active) {
            GGML_UNUSED(tensor);
            // Some drivers reject dispatches that the live queue accepts (the 840 on 889.0 returns
            // CL_INVALID_OPERATION). Note the first error and skip the rest of the capture; the
            // caller then drops the recording and runs the graph on the live queue.
            if (rec_enqueue_err != CL_SUCCESS) {
                return;
            }
            if (rec_chunk_cap != 0 && rec_chunk_n >= rec_chunk_cap && !rec_chunk_err) {
                cl_int err = clEndRecordingQCOM(rec_cur);
                cl_recording_qcom next = err == CL_SUCCESS ? clNewRecordingQCOM(rec_queue, &err) : nullptr;
                if (err != CL_SUCCESS || next == nullptr) {
                    rec_chunk_err = true;   // the capture is dropped after it ends
                } else {
                    rec_done.push_back(rec_cur);
                    rec_cur     = next;
                    rec_chunk_n = 0;
                }
            }
            rec_chunk_n++;
            rec_dispatch_count++;
            const cl_int err = clEnqueueNDRangeKernel(rec_queue, kernel, work_dim, NULL, global_work_size, local_work_size, 0, NULL, NULL);
            if (err != CL_SUCCESS) {
                rec_enqueue_err = err;
                char name[128] = {0};
                clGetKernelInfo(kernel, CL_KERNEL_FUNCTION_NAME, sizeof(name) - 1, name, NULL);
                fprintf(stderr, "ggml_opencl: recordable queue rejected %s (err %d, global %zu,%zu,%zu)\n", name, err,
                        global_work_size[0], work_dim > 1 ? global_work_size[1] : (size_t) 1,
                        work_dim > 2 ? global_work_size[2] : (size_t) 1);
            }
            return;
        }
#ifdef GGML_OPENCL_PROFILING
        cl_event evt;
        CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, work_dim, NULL, global_work_size, local_work_size, 0, NULL, &evt));

        profiling_info.populate(evt, kernel, work_dim, global_work_size, local_work_size, tensor);
        CL_CHECK(clReleaseEvent(evt));
#else
        GGML_UNUSED(tensor);
        // Dispatch-submission profile (GGML_OPENCL_ENQ_PROF=1). Splits the per-dispatch host
        // cost in two: time spent INSIDE clEnqueueNDRangeKernel (i.e. blocked on driver
        // backpressure) versus the ggml host work BETWEEN enqueues. That split is what
        // identified the OpenMP spin above -- enqueue was blocking ~440 us/call while ggml's
        // own host work was only ~60 us -- and it is the tool for the idle time that remains
        // (the GPU is still only ~25% busy during decode on the 850).
        static const bool enq_prof = getenv("GGML_OPENCL_ENQ_PROF") != nullptr;
        if (enq_prof) {
            using clk = std::chrono::steady_clock;
            static double   t_enq = 0, t_host = 0, t_max = 0;
            static uint64_t n = 0, n_slow = 0;
            static clk::time_point last_end;
            static bool have_last = false;

            const clk::time_point t0 = clk::now();
            if (have_last) {
                t_host += std::chrono::duration<double, std::micro>(t0 - last_end).count();
            }
            CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, work_dim, NULL, global_work_size, local_work_size, 0, NULL, NULL));
            const clk::time_point t1 = clk::now();

            const double dt = std::chrono::duration<double, std::micro>(t1 - t0).count();
            t_enq += dt;
            if (dt > t_max)   t_max = dt;
            if (dt > 1000.0)  n_slow++;
            last_end = t1;
            have_last = true;
            ++n;

            if (n % 2000 == 0) {
                fprintf(stderr,
                    "[ENQ] n=%llu | clEnqueue: mean %7.1f us  max %8.0f us  >1ms %llu (%.1f%%) "
                    "| ggml host between enqueues: mean %7.1f us\n",
                    (unsigned long long) n, t_enq / n, t_max,
                    (unsigned long long) n_slow, 100.0 * n_slow / n, t_host / n);
                fflush(stderr);
            }
            return;
        }
        {
            const cl_int enq_err = clEnqueueNDRangeKernel(queue, kernel, work_dim, NULL,
                                                          global_work_size, local_work_size,
                                                          0, NULL, NULL);
            if (enq_err != CL_SUCCESS) {
                // A bare error code here costs a bisect. -54 in particular says a
                // workgroup was refused, and the only thing worth knowing is WHICH
                // kernel and by how much, so ask the driver before dying.
                char kname[128] = {0};
                size_t kmax = 0;
                clGetKernelInfo(kernel, CL_KERNEL_FUNCTION_NAME, sizeof(kname) - 1, kname, NULL);
                clGetKernelWorkGroupInfo(kernel, device, CL_KERNEL_WORK_GROUP_SIZE,
                                         sizeof(kmax), &kmax, NULL);
                size_t req = 1;
                for (cl_uint d = 0; d < work_dim; ++d) {
                    req *= local_work_size ? local_work_size[d] : 1;
                }
                GGML_LOG_ERROR("ggml_opencl: enqueue of '%s' failed (%d); local %zu work items, "
                               "kernel max %zu\n", kname[0] ? kname : "?", enq_err, req, kmax);
            }
            CL_CHECK(enq_err);
        }
#endif
    }

    const void * get_adreno_bin_kernel(const std::string &kernel_name, size_t *bin_size) const {
        if (!get_adreno_bin_kernel_func) {
            return nullptr;
        }

        size_t sz = 0;
        const void * kernel_bin = get_adreno_bin_kernel_func(
            kernel_name.c_str(), device_name.c_str(), driver_version.c_str(), &sz);
        if (bin_size) {
            *bin_size = sz;
        }
        return kernel_bin;
    }

    // Transpose kernels
    cl_program program_transpose;


    // Gemm and Gemv related programs, kernels, etc
    int q80_dp4a_ts_narrow  = 32;   // == 32 disables the split
    int q80_dp4a_narrow_max = 16;   // widest ne1 routed to the narrow tile
    bool fa_coopmat_possible = false;
    bool coopmat_possible = false;      // the coopmat GEMMs will be built (decided before they are, for supports_op)
    bool adreno_850 = false;            // decode GEMV defaults measured on the Adreno 850
    ggml_cl_buffer prealloc_fa_cm_part_o;
    ggml_cl_buffer prealloc_fa_cm_part_ml;
    ggml_cl_buffer prealloc_fa_cm_zero_mask;   // one zero mask row, read when the op has no mask
    // prefill: copies of the mask with a longer row pitch, each made once per graph (ggml_cl_fa_coopmat_mask_pad)
    cl_kernel fa_cm_mask_pad = nullptr;
    struct fa_cm_mask_copy {
        ggml_cl_buffer      buf;
        const ggml_tensor * mask  = nullptr;
        uint64_t            graph = 0;
        int                 n_q   = 0;
        int                 n_kv  = 0;
    } fa_cm_mask[2];
    int fa_cm_mask_evict = 0;
    ggml_cl_buffer prealloc_fa_cm_k16;         // q8_0 / q4_0 prefill: K and V dequantized to f16
    ggml_cl_buffer prealloc_fa_cm_v16;
    ggml_cl_buffer prealloc_fa_cm_nonfinite;  // id of the last call with inf / nan in O
    cl_int         fa_cm_call_id = 0;
    ggml_cl_buffer prealloc_fa_cm_i8_pk;       // int8 FA: max |K| per dim and split
    ggml_cl_buffer prealloc_fa_cm_i8_pq;       // max |Q| per dim and split
    ggml_cl_buffer prealloc_fa_cm_i8_gain;     // gain per kv head and dim
    ggml_cl_buffer prealloc_fa_cm_i8_k8;       // K as int8
    ggml_cl_buffer prealloc_fa_cm_i8_qg;       // scaled Q: f32, or int8 rows at DK 512
    // Same dp4a GEMM compiled at a NARROWER TILESIZE_N for the spec/MTP verify band.
    // TILESIZE_N is a compile-time constant that sets both the accumulator count
    // (float4 acc[TILESIZE_N/4]) and the LDS staging width, and the kernel pads
    // unused token slots with zeros -- so a 32-wide tile does 2x the arithmetic at
    // ne1=16 and 3.5x at ne1=9. nullptr when no second tile is needed.
    // Activations via texture instead of __local staging (see the kernel header).
    // Activations read straight from global instead of a __local tile (no barriers).
    // MID tile. The pass costs a STEP per PADDED column tile and is flat inside one -- measured
    // on X2-90/muse-glimmer-30B, N=17..28 all cost 371-384 ms/pass against 232 at N=16, because
    // a 32-wide tile computes 32 columns whatever N is. With only {16, 32} available, N=17
    // pays for 32. A third tile at 24 takes pp24 377.4 -> 282.7 ms (t/s +33.5%), bit-exact.
    // Nothing in single-stream decode lands in 17..31 today (verify batch ~7.4, DFlash block
    // exactly 16) -- this is the prerequisite for TREE drafting, which needs cheap width.
    int q4k_dp4a_ts        = 32;  // tile for prefill (ne1 > q4k_dp4a_mid_max)
    // cok-shaped q4_K GEMM with a dp4a inner dot, for the narrow band ne1 = 2..8.
    // Opt-in (GGML_OPENCL_Q4K_COK_DP4A): it exists to test whether int8 arithmetic
    // beats the f16 cok kernel there, so it must not displace the default dispatch.
    int q4k_cok_dp4a_bin_nsg_c4 = 8;
    int q4k_cok_dp4a_bin_nsg_c2 = 8;
    int       q6k_cok_dp4a_nsg  = 4;
    // Each column-width build narrows its K-split independently, so the launch must use
    // the one belonging to the width it dispatches. Sharing a single value silently
    // launches the wrong subgroup count whenever the widths narrow differently.
    int       q6k_cok_dp4a_nsg_c2 = 4;
    int       q6k_cok_dp4a_rows = 4;
    int q40_cok_dp4a_bin_nsg = 8, q40_cok_dp4a_bin_nsg_c2 = 8;
    int       q40_cok_dp4a_nsg  = 4;
    int       q40_cok_dp4a_nsg_c2 = 4;
    int       q40_cok_dp4a_rows = 4;
    cl_kernel kernel_gemm_cok8_q4_0_q8_1_dp4a_bin = nullptr; // same, bin (32b-transposed) weights
    int q40_cok8_bin_nsg = 6;
    cl_kernel kernel_gemm_cok8_q4_0_q8_1_dp4a_bin_r2 = nullptr; // bin, two rows per lane (rows % 128)
    int q40_cok8_bin_r2_nsg = 6;
    int       q40_cok8_nsg  = 6;
    int       q40_cok8_rows = 4;
    bool      q40_cok8_built = false;
    // RGBA32UI views of prealloc_moe_qa / prealloc_moe_da for the cok8 kernel's texture
    // reads, rebuilt when allocate() replaces the buffer underneath
    cl_mem    q40_cok8_qa_img     = nullptr;
    cl_mem    q40_cok8_qa_img_buf = nullptr;
    cl_mem    q40_cok8_da_img     = nullptr;
    cl_mem    q40_cok8_da_img_buf = nullptr;
    int       q5k_cok8_nsg   = 6;
    bool      q5k_cok8_built = false;
    // int8 GEMM for the tiled q4_K vocab head at verify widths
    int       q4k_tiled_c8_nsg   = 4;
    bool      q4k_tiled_c8_built = false;
    bool      q6k_tiled_c8_built = false;
    cl_mem    coopk_c8_qa_image = nullptr;
    cl_mem    coopk_c8_qa_buffer = nullptr;
    size_t    coopk_c8_qa_image_bytes = 0;
    cl_mem    coopk_c8_ds_image = nullptr;
    cl_mem    coopk_c8_ds_buffer = nullptr;
    size_t    coopk_c8_ds_image_bytes = 0;
    int       q6k_cok8_nsg   = 4;
    bool      q6k_cok8_built = false;
    int       q6k_fcok8_nsg   = 2;
    bool      q6k_fcok8_built = false;
    int       q4k_cok_dp4a_nsg_c8  = 4;   // the 8-column build deadlocks at 8
    int       q4k_cok_dp4a_nsg_narrow = 8;
    int       q4k_cok_dp4a_nsg_c2 = 8;
    int       q4k_cok_dp4a_nsg_eff = 4;
    int       q4k_cok_dp4a_rows    = 4;
    bool      q4k_cok_built = false;   // the cok programs are built on first use
    bool      q6k_cok_built = false;
    bool      q40_cok_built = false;
    // Tile the low-bit plane dp4a GEMMs were COMPILED with. The dispatch must use
    // this and not a literal: TILESIZE_N sets how many columns one workgroup covers,
    // so a host that launches CEIL_DIV(N, 32) against a kernel built at 8 covers a
    // quarter of the columns and silently returns wrong answers for large N.
    int lowbit_dp4a_ts     = 32;
    int q4k_dp4a_ts_narrow = 32;  // tile for the verify band; == q4k_dp4a_ts disables the split
    int q4k_dp4a_narrow_max = 16; // widest ne1 routed to the narrow tile
    int q4k_dp4a_ts_mid    = 24;  // tile for ne1 in (narrow_max, mid_max]
    int q4k_dp4a_mid_max   = 24;  // widest ne1 routed to the mid tile; <= narrow_max disables it
    // Narrow-tile twin for the verify band; see the q4_K pair above for the rationale.
    int q5k_dp4a_ts_narrow  = 32;  // == 32 disables the split
    int q5k_dp4a_narrow_max = 16;
    // TILESIZE_N each GEMM program was BUILT with; the dispatch launches
    // CEIL_DIV(N, tile) workgroups and must read these, never a literal
    int       kquant_plane_gemm_ts_narrow = 8;
    int       kquant_plane_gemm_ts_wide   = 32;
    // Narrow-tile twin for the verify band; see the q4_K pair above for the rationale.
    // Weight-as-texture twins (-DQ6K_WIMG=1): src0_ql bound as an image1d_buffer.
    bool q6k_dense_wimg_on = false;   // resolved once at init; see the build block
    // MID tile, the q6_K twin of the q4_K one: ne1 in (narrow_max, mid_max] would
    // otherwise pay a full 32 padded columns. muse's ffn_down is q6_K on 26 layers.
    int q6k_dp4a_ts_narrow  = 32;  // == 32 disables the split
    int q6k_dp4a_narrow_max = 16;
    int q6k_dp4a_ts_mid     = 24;
    int q6k_dp4a_mid_max    = 24;  // <= narrow_max disables the mid tile
    int       q4k_cok_nsg = 8;   // K-split width the q4_K cok kernels were built with
    // Second q4_K cok program at a narrower K-split, for shapes that launch enough
    // workgroups to prefer residency over reduction depth. Built lazily on first use.
    int       q4k_cok_nsg_alt = 6;
    bool      q4k_cok_alt_built = false;
    // COK_NSG each cok program was COMPILED with, after narrowing to what the device
    // will actually launch. The dispatch must use these: COK_NSG sets both the
    // workgroup (64 x COK_NSG) and the K-slice axis, so launching 8 against a kernel
    // built at 4 is a -54 abort, and the reverse silently drops K slices. Separate
    // programs, so a device is free to refuse them at different widths.
    int       q40_cok_nsg_eff = 8;
    int       q41_cok_nsg_eff = 8;
    int       q5k_cok_nsg_eff = 8;
    int       q6k_cok_nsg_eff = 8;
    int       q80_cok_nsg_eff = 8;
    bool      q6k_o4_fits = true;         // per-kernel WG ceiling admits the 64x4 the o4 reductions assume
    bool      q6k_o4_global_fits = true;
    cl_mem    iq1m_bias_buf = nullptr;   // pre-biased dp4a operand table, CL_RG (see IQ1M_GEMM_BIAS)
    cl_mem    iq1m_bias_img = nullptr;
    // Narrow-tile twin for the verify band; see the q4_K pair above for the rationale.
    // uint4 staging tile: the inner loop read the __local activation tile one
    // uint at a time (TILESIZE_N*8 scalar loads per 32-K step against the same
    // number of dot instructions). Measured on q4_K: pp16 +7.4%, pp512 +15.2%,
    // byte-identical, same private/local footprint. Same defect here.
    int q40_dp4a_ts_narrow  = 32;  // == 32 disables the split
    int q40_dp4a_narrow_max = 16;

    void free() {
        clFinish(queue);

        ref_count--;
        if (ref_count == 0) {
#ifdef GGML_OPENCL_PROFILING
            profiling_info.write();
            profiling_info.clear();
#endif
            // Release persistent q8_1 activation scratch (int8 decode GEMV).
            if (q4k_i8_qa) { CL_CHECK(clReleaseMemObject(q4k_i8_qa)); q4k_i8_qa = nullptr; }
            if (q4k_i8_da) { CL_CHECK(clReleaseMemObject(q4k_i8_da)); q4k_i8_da = nullptr; }
            if (q4k_i8_sa) { CL_CHECK(clReleaseMemObject(q4k_i8_sa)); q4k_i8_sa = nullptr; }
            q4k_i8_cap_k = 0;

            if (coopk_c8_qa_image) { CL_CHECK(clReleaseMemObject(coopk_c8_qa_image)); coopk_c8_qa_image = nullptr; }
            if (coopk_c8_ds_image) { CL_CHECK(clReleaseMemObject(coopk_c8_ds_image)); coopk_c8_ds_image = nullptr; }

            // Release the flash-decoding partials scratch.
            if (fa.fd_partial_pool) {
                CL_CHECK(clReleaseMemObject(fa.fd_partial_pool));
                fa.fd_partial_pool      = nullptr;
                fa.fd_partial_pool_size = 0;
            }
            if (fa.gmem.buffer) {
                CL_CHECK(clReleaseMemObject(fa.gmem.buffer));
                fa.gmem.buffer = nullptr;
                fa.gmem.size = 0;
            }
            if (fa.gmem_counters) {
                CL_CHECK(clReleaseMemObject(fa.gmem_counters));
                fa.gmem_counters = nullptr;
            }

            // Release pooled image1d_buffer views over KV cache layers.
            for (auto & kv : kq_img_pool) {
                if (kv.second.image)      CL_CHECK(clReleaseMemObject(kv.second.image));
                if (kv.second.sub_buffer) CL_CHECK(clReleaseMemObject(kv.second.sub_buffer));
            }
            kq_img_pool.clear();
            for (auto & kv : kqv_img_pool) {
                if (kv.second.image)      CL_CHECK(clReleaseMemObject(kv.second.image));
                if (kv.second.sub_buffer) CL_CHECK(clReleaseMemObject(kv.second.sub_buffer));
            }
            kqv_img_pool.clear();
            for (auto & kv : kq_img_pool_q8) {
                if (kv.second.image)      CL_CHECK(clReleaseMemObject(kv.second.image));
                if (kv.second.sub_buffer) CL_CHECK(clReleaseMemObject(kv.second.sub_buffer));
            }
            kq_img_pool_q8.clear();
            for (auto & kv : dequant_f16_pool) {
                if (kv.second.image) CL_CHECK(clReleaseMemObject(kv.second.image));
            }
            dequant_f16_pool.clear();

            // Release recordable-queue state.
            for (auto & e : rec_cache) {
                if (e.rec && clReleaseRecordingQCOM) {
                    clReleaseRecordingQCOM(e.rec);
                    for (cl_recording_qcom r : e.more) {
                        clReleaseRecordingQCOM(r);
                    }
                    g_cl_rec_live--;
                }
                ggml_cl_rec_release_list(e.kept);
            }
            rec_cache.clear();
            ggml_cl_rec_flush_kept();
            if (rec_queue) {
                clReleaseCommandQueue(rec_queue);
                rec_queue = nullptr;
            }
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
            ggml_cl_adreno_xmem_attn_release_scratch(this);
#endif
#if defined(GGML_OPENCL_USE_ADRENO_KERNELS) && defined(GGML_OPENCL_USE_ADRENO_BIN_KERNELS) && GGML_OPENCL_TARGET_VERSION >= 300
            for (auto & entry : conv3d_gmem_cache) {
                delete entry.second;
            }
            conv3d_gmem_cache.clear();
            for (auto & entry : conv3d_gmem_programs) {
                if (entry.second) {
                    CL_CHECK(clReleaseProgram(entry.second));
                }
            }
            conv3d_gmem_programs.clear();
#endif
        }
    }

    const cl_program_cache_state & get_program_cache() {
        std::call_once(program_cache_once_, [this] {
            program_cache_ = cl_program_cache_init(device);
        });
        return program_cache_;
    }

private:
    // On-disk compiled-program cache (see GGML_OPENCL_KERNEL_CACHE_DIR).
    cl_program_cache_state program_cache_;
    std::once_flag program_cache_once_;
};

struct ggml_tensor_extra_cl {
    // The buffer object that holds the data.
    cl_mem data_device;
    // The offset into the buffer object. This is primarily for scratch buffer
    // and view operation.
    // NB: this offset no longer includes view offset (view_offs). Whenever this
    // offset is used, view_offs should be considered.
    cl_ulong offset;
    // The actual size of the cl_mem object. This is needed when returning the
    // block to the pool.
    size_t actual_size;
    // Set only on the stack extra of the f16 scratch copy that ggml_cl_mul_mat
    // dequantizes a quantized attention operand into. That copy is packed
    // head-major, which is not the layout the Adreno KQ/KQV kernels admit by.
    bool dequant_scratch;
    // f16 copy of a 2-D f32 weight, read by the single-token GEMV instead of the f32
    // data (which stays as is for every other use). Owned by this extra.
    cl_mem f16_shadow;

    void reset() {
        data_device = nullptr;
        offset = 0;
        actual_size = 0;
        dequant_scratch = false;
        if (f16_shadow) { clReleaseMemObject(f16_shadow); }
        f16_shadow = nullptr;
    }
};

struct ggml_tensor_extra_cl_q1_0 {
    cl_mem q = nullptr;
    cl_mem q_img = nullptr;

    cl_mem d = nullptr;
    cl_mem d_img = nullptr;

    size_t size_q = 0;
    size_t size_d = 0;

    ~ggml_tensor_extra_cl_q1_0() {
        reset();
    }

    void reset() {
        // q and d are subbuffers into the bigger buffer allocated in ggml_backend_buffer.
        // They must be properly released so that the original buffer can be
        // properly released to avoid memory leak.
        if (q != nullptr) {
            CL_CHECK(clReleaseMemObject(q));
            q = nullptr;
        }
        if (d != nullptr) {
            CL_CHECK(clReleaseMemObject(d));
            d = nullptr;
        }
        q_img = nullptr;
        d_img = nullptr;
        size_q = 0;
        size_d = 0;
    }
};

// Additional tensor extra structs for quantized tensors.
// These tensors are loaded from files and should not be allocated in scratch --
// they should always be allocated from the pool. Hence, they do not have an
// `offset`, which indicate their locations in the scratch buffer.
struct ggml_tensor_extra_cl_q4_0 {
    // Quantized values.
    cl_mem q = nullptr;
    // Quantized values in image1d_buffer_t.
    cl_mem q_img = nullptr;
    // Scales.
    cl_mem d = nullptr;
    // Scales in image1d_buffer_t.
    cl_mem d_img = nullptr;
    // Size of quantized values.
    size_t size_q = 0;
    // Size of scales.
    size_t size_d = 0;

    ~ggml_tensor_extra_cl_q4_0() {
        reset();
    }

    void reset() {
        // q and d are subbuffers into the bigger buffer allocated in ggml_backend_buffer.
        // They must be properly released so that the original buffer can be
        // properly released to avoid memory leak.
        if (q != nullptr) {
            CL_CHECK(clReleaseMemObject(q));
            q = nullptr;
        }
        if (d != nullptr) {
            CL_CHECK(clReleaseMemObject(d));
            d = nullptr;
        }
        if (q_img != nullptr) {
            CL_CHECK(clReleaseMemObject(q_img));
            q_img = nullptr;
        }
        if (d_img != nullptr) {
            CL_CHECK(clReleaseMemObject(d_img));
            d_img = nullptr;
        }
        size_q = 0;
        size_d = 0;
    }
};

struct ggml_tensor_extra_cl_q4_1 {
    // Quantized values.
    cl_mem q = nullptr;
    // Quantized values in image1d_buffer_t.
    cl_mem q_img = nullptr;
    // Scales.
    cl_mem d = nullptr;
    // Scales in image1d_buffer_t.
    cl_mem d_img = nullptr;
    // Min
    cl_mem m = nullptr;
    // Min in image1d_buffer_t.
    cl_mem m_img = nullptr;
    // Size of quantized values.
    size_t size_q = 0;
    // Size of scales.
    size_t size_d = 0;
    // Size of min values.
    size_t size_m = 0;

    ~ggml_tensor_extra_cl_q4_1() {
        reset();
    }

    void reset() {
        // q and d are subbuffers into the bigger buffer allocated in ggml_backend_buffer.
        // They must be properly released so that the original buffer can be
        // properly released to avoid memory leak.
        if (q != nullptr) {
            CL_CHECK(clReleaseMemObject(q));
            q = nullptr;
        }
        if (d != nullptr) {
            CL_CHECK(clReleaseMemObject(d));
            d = nullptr;
        }
        if (m != nullptr) {
            CL_CHECK(clReleaseMemObject(m));
            m = nullptr;
        }
        if (q_img != nullptr) {
            CL_CHECK(clReleaseMemObject(q_img));
            q_img = nullptr;
        }
        // Currently, q_img and d_img are only initialized when SMALL_ALLOC is
        // enabled. They point to the images in ggml_backend_opencl_buffer_context.
        // So, there is no need to release them here.
        // TODO: initialize them for non SMALL_PATH path, or remove them.
        d_img = nullptr;
        m_img = nullptr;
        size_q = 0;
        size_d = 0;
        size_m = 0;
    }
};

struct ggml_tensor_extra_cl_q5_0 {
    // Quantized values.
    cl_mem qs = nullptr;
    // Quantized values in image1d_buffer_t.
    cl_mem qs_img = nullptr;
    // 5-th bit values.
    cl_mem qh = nullptr;
    // 5-th bit values in image1d_buffer_t.
    cl_mem qh_img = nullptr;
    // Scales.
    cl_mem d = nullptr;
    // Scales in image1d_buffer_t.
    cl_mem d_img = nullptr;
    // Uniform per-32-block scale (2/block) + min (1/block, = d*16 for the -16 centering)
    // for the generic dp4a MoE GEMM (kernel_gemm_moe_q8_1_dp4a, MOE_QT=50). Built from d.
    cl_mem scale = nullptr;
    cl_mem min = nullptr;
    // Size of quantized values.
    size_t size_qs = 0;
    // Size of 5-th bit values.
    size_t size_qh = 0;
    // Size of scales.
    size_t size_d = 0;

    ~ggml_tensor_extra_cl_q5_0() {
        reset();
    }

    void reset() {
        if (qs != nullptr) {
            CL_CHECK(clReleaseMemObject(qs));
            qs = nullptr;
        }
        if (qh != nullptr) {
            CL_CHECK(clReleaseMemObject(qh));
            qh = nullptr;
        }
        if (d != nullptr) {
            CL_CHECK(clReleaseMemObject(d));
            d = nullptr;
        }
        if (qs_img != nullptr) {
            CL_CHECK(clReleaseMemObject(qs_img));
            qs_img = nullptr;
        }
        if (scale != nullptr) {
            CL_CHECK(clReleaseMemObject(scale));
            scale = nullptr;
        }
        if (min != nullptr) {
            CL_CHECK(clReleaseMemObject(min));
            min = nullptr;
        }

        qh_img = nullptr;
        d_img = nullptr;
        size_qs = 0;
        size_qh = 0;
        size_d = 0;
    }
};

struct ggml_tensor_extra_cl_q5_1 {
    // Quantized values.
    cl_mem qs = nullptr;
    // Quantized values in image1d_buffer_t.
    cl_mem qs_img = nullptr;
    // 5-th bit values.
    cl_mem qh = nullptr;
    // 5-th bit values in image1d_buffer_t.
    cl_mem qh_img = nullptr;
    // Scales.
    cl_mem d = nullptr;
    // Scales in image1d_buffer_t.
    cl_mem d_img = nullptr;
    // Min
    cl_mem m = nullptr;
    // Min in image1d_buffer_t.
    cl_mem m_img = nullptr;
    // Size of quantized values.
    size_t size_qs = 0;
    // Size of 5-th bit values.
    size_t size_qh = 0;
    // Size of scales.
    size_t size_d = 0;
    // Size of min values.
    size_t size_m = 0;

    ~ggml_tensor_extra_cl_q5_1() {
        reset();
    }

    void reset() {
        // q and d are subbuffers into the bigger buffer allocated in ggml_backend_buffer.
        // They must be properly released so that the original buffer can be
        // properly released to avoid memory leak.
        if (qs != nullptr) {
            CL_CHECK(clReleaseMemObject(qs));
            qs = nullptr;
        }
        if (qh != nullptr) {
            CL_CHECK(clReleaseMemObject(qh));
            qh = nullptr;
        }
        if (d != nullptr) {
            CL_CHECK(clReleaseMemObject(d));
            d = nullptr;
        }
        if (m != nullptr) {
            CL_CHECK(clReleaseMemObject(m));
            m = nullptr;
        }
        if (qs_img != nullptr) {
            CL_CHECK(clReleaseMemObject(qs_img));
            qs_img = nullptr;
        }
        // qh_img, d_img, and m_img are not currently allocated separately.
        // TODO: initialize them for non SMALL_PATH path, or remove them.
        qh_img = nullptr;
        d_img = nullptr;
        m_img = nullptr;
        size_qs = 0;
        size_qh = 0;
        size_d = 0;
        size_m = 0;
    }
};

struct ggml_tensor_extra_cl_mxfp4 {
    // Quantized values.
    cl_mem q = nullptr;
    // Quantized values in image1d_buffer_t.
    cl_mem q_img = nullptr;
    // Scales in E8M0.
    cl_mem e = nullptr;
    // Scales in image1d_buffer_t.
    cl_mem e_img = nullptr;
    // Size of quantized values.
    size_t size_q = 0;
    // Size of scales.
    size_t size_e = 0;

    ~ggml_tensor_extra_cl_mxfp4() {
        reset();
    }

    void reset() {
        // q and d are subbuffers into the bigger buffer allocated in ggml_backend_buffer.
        // They must be properly released so that the original buffer can be
        // properly released to avoid memory leak.
        if (q != nullptr) {
            CL_CHECK(clReleaseMemObject(q));
            q = nullptr;
        }
        if (e != nullptr) {
            CL_CHECK(clReleaseMemObject(e));
            e = nullptr;
        }
        if (q_img != nullptr) {
            CL_CHECK(clReleaseMemObject(q_img));
            q_img = nullptr;
        }
        // Currently, e_img is not used. They can be image1d_buffer_t
        // that wraps around q and d to utilize image access path.
        e_img = nullptr;
        size_q = 0;
        size_e = 0;
    }
};

struct ggml_tensor_extra_cl_q8_0 {
    cl_mem q = nullptr;
    cl_mem q_img = nullptr;

    cl_mem d = nullptr;
    cl_mem d_img = nullptr;

    // Uniform per-16-segment scale (16/superblock) for the generic dp4a MoE GEMM
    // (kernel_gemm_moe_q8_1_dp4a, MOE_QT=80). Expanded from d at set_tensor; the int8
    // codes are reused from q. q8_0 is symmetric so no min buffer (has_min=0).
    cl_mem scale = nullptr;

    size_t size_q = 0;
    size_t size_d = 0;

    // the Adreno GEMM layout: q and d transposed at set_tensor
    bool transposed = false;

    ~ggml_tensor_extra_cl_q8_0() {
        reset();
    }

    void reset() {
        // q and d are subbuffers into the bigger buffer allocated in ggml_backend_buffer.
        // They must be properly released so that the original buffer can be
        // properly released to avoid memory leak.
        if (q != nullptr) {
            CL_CHECK(clReleaseMemObject(q));
            q = nullptr;
        }
        if (d != nullptr) {
            CL_CHECK(clReleaseMemObject(d));
            d = nullptr;
        }
        if (scale != nullptr) {
            CL_CHECK(clReleaseMemObject(scale));
            scale = nullptr;
        }
        // Currently, q_img and d_img are not used. They can be image1d_buffer_t
        // that wraps around q and d to utilize image access path.
        q_img = nullptr;
        d_img = nullptr;
        size_q = 0;
        size_d = 0;
        transposed = false;
    }
};

struct ggml_tensor_extra_cl_iq4_nl {
    cl_mem q = nullptr;
    cl_mem q_img = nullptr;

    cl_mem d = nullptr;
    cl_mem d_img = nullptr;

    size_t size_q = 0;
    size_t size_d = 0;

    ~ggml_tensor_extra_cl_iq4_nl() {
        reset();
    }

    void reset() {
        if (q != nullptr) { CL_CHECK(clReleaseMemObject(q)); q = nullptr; }
        if (d != nullptr) { CL_CHECK(clReleaseMemObject(d)); d = nullptr; }
        q_img = nullptr;
        d_img = nullptr;
        size_q = 0;
        size_d = 0;
    }
};

struct ggml_tensor_extra_cl_q4_K {
    // Quantized values
    cl_mem q = nullptr;
    // Quantized values in image1d_buffer_t.
    cl_mem q_img = nullptr;
    // Scales for each super block.
    cl_mem s  = nullptr;
    // Scales
    cl_mem d = nullptr;
    // Min
    cl_mem dm  = nullptr;
    // Bin layout only: q as uint4, d and dm as half4, s as uint texels (four rows each).
    cl_mem q_img4 = nullptr;
    cl_mem d_img  = nullptr;
    cl_mem dm_img = nullptr;
    cl_mem s_img  = nullptr;

    // Noshuffle (row-major, un-shuffled) copies for the int8 q8_1 decode GEMV
    // (kernel_mul_mv_q4_k_q8_1). Populated at set_tensor for small-m Intel
    // weights only; null otherwise. The flat q/s/d/dm above stay for the f32
    // flat GEMV and the prefill mul_mm.
    cl_mem q_ns_base = nullptr;   // single backing buffer; q/s/d/dm_ns are subbuffers of it
    cl_mem q_ns  = nullptr;
    cl_mem s_ns  = nullptr;
    cl_mem d_ns  = nullptr;
    cl_mem dm_ns = nullptr;

    ~ggml_tensor_extra_cl_q4_K() {
        reset();
    }

    void reset() {
        for (cl_mem * img : { &q_img4, &d_img, &dm_img, &s_img }) {
            if (*img != nullptr) {
                CL_CHECK(clReleaseMemObject(*img));
                *img = nullptr;
            }
        }
        if (q != nullptr) {
            CL_CHECK(clReleaseMemObject(q));
            q = nullptr;
        }
        if (s != nullptr) {
            CL_CHECK(clReleaseMemObject(s));
            s = nullptr;
        }
        if (d != nullptr) {
            CL_CHECK(clReleaseMemObject(d));
            d = nullptr;
        }
        if (dm != nullptr) {
            CL_CHECK(clReleaseMemObject(dm));
            dm = nullptr;
        }
        if (q_img != nullptr) {
            CL_CHECK(clReleaseMemObject(q_img));
            q_img = nullptr;
        }
        if (q_ns  != nullptr) { CL_CHECK(clReleaseMemObject(q_ns));  q_ns  = nullptr; }
        if (s_ns  != nullptr) { CL_CHECK(clReleaseMemObject(s_ns));  s_ns  = nullptr; }
        if (d_ns  != nullptr) { CL_CHECK(clReleaseMemObject(d_ns));  d_ns  = nullptr; }
        if (dm_ns != nullptr) { CL_CHECK(clReleaseMemObject(dm_ns)); dm_ns = nullptr; }
        if (q_ns_base != nullptr) { CL_CHECK(clReleaseMemObject(q_ns_base)); q_ns_base = nullptr; }
    }
};

struct ggml_tensor_extra_cl_q5_K {
    // Lower 4 bits of quantized weights.
    cl_mem q  = nullptr;
    // Quantized values in image1d_buffer_t.
    cl_mem q_img = nullptr;
    // Upper 1 bit of quantized weights.
    cl_mem qh = nullptr;
    // Scales for each block.
    cl_mem s  = nullptr;
    // Scales for each super block.
    cl_mem d  = nullptr;
    // Min for each super block.
    cl_mem dm = nullptr;
    // Uniform per-32-block scale (2/block) + min (1/block, = dm*mn) decoded from the
    // 6-bit packed s[] for the generic dp4a MoE GEMM (kernel_gemm_moe_q8_1_dp4a,
    // MOE_QT=5). Built from s/d/dm at set_tensor; q/qh are reused as-is.
    cl_mem scale = nullptr;
    cl_mem min   = nullptr;

    size_t size_q  = 0;
    size_t size_qh = 0;
    size_t size_s  = 0;
    size_t size_d  = 0;
    size_t size_dm = 0;

    ~ggml_tensor_extra_cl_q5_K() {
        reset();
    }

    void reset() {
        if (q != nullptr) {
            CL_CHECK(clReleaseMemObject(q));
            q = nullptr;
        }
        if (qh != nullptr) {
            CL_CHECK(clReleaseMemObject(qh));
            qh = nullptr;
        }
        if (s != nullptr) {
            CL_CHECK(clReleaseMemObject(s));
            s = nullptr;
        }
        if (d != nullptr) {
            CL_CHECK(clReleaseMemObject(d));
            d = nullptr;
        }
        if (dm != nullptr) {
            CL_CHECK(clReleaseMemObject(dm));
            dm = nullptr;
        }
        if (q_img != nullptr) {
            CL_CHECK(clReleaseMemObject(q_img));
            q_img = nullptr;
        }
        if (scale != nullptr) {
            CL_CHECK(clReleaseMemObject(scale));
            scale = nullptr;
        }
        if (min != nullptr) {
            CL_CHECK(clReleaseMemObject(min));
            min = nullptr;
        }

        size_q  = 0;
        size_qh = 0;
        size_s  = 0;
        size_d  = 0;
        size_dm = 0;
    }
};

// IQ3_XXS split into planes. Size preserving: the AoS block's qs array holds
// two different things back to back -- QK_K/4 grid indices and then QK_K/8 bytes
// of packed scale+sign words -- so splitting them apart costs nothing:
// 64 + 32 + 2 == 98 == sizeof(block_iq3_xxs).
struct ggml_tensor_extra_cl_iq3_xxs {
    cl_mem qs  = nullptr;   // grid index, one per 4 weights, feature-major
    cl_mem sas = nullptr;   // uint per 32 weights: 4-bit scale + four 7-bit sign codes
    cl_mem d   = nullptr;   // super-block scale

    size_t size_qs = 0, size_sas = 0, size_d = 0;

    ~ggml_tensor_extra_cl_iq3_xxs() { reset(); }

    void reset() {
        if (qs  != nullptr) { CL_CHECK(clReleaseMemObject(qs));  qs  = nullptr; }
        if (sas != nullptr) { CL_CHECK(clReleaseMemObject(sas)); sas = nullptr; }
        if (d   != nullptr) { CL_CHECK(clReleaseMemObject(d));   d   = nullptr; }
        size_qs = size_sas = size_d = 0;
    }
};

struct ggml_tensor_extra_cl_iq3_s {
    cl_mem qs = nullptr;   // grid index low byte, one per 4 weights, feature-major
    cl_mem qh = nullptr;   // the 9th index bit, one byte per 32 weights
    cl_mem sg = nullptr;   // sign bits, one byte per 8 weights
    cl_mem sc = nullptr;   // 4-bit sub-scales, one byte per 64 weights
    cl_mem d  = nullptr;   // super-block scale

    size_t size_qs = 0, size_qh = 0, size_sg = 0, size_sc = 0, size_d = 0;

    ~ggml_tensor_extra_cl_iq3_s() { reset(); }

    void reset() {
        if (qs != nullptr) { CL_CHECK(clReleaseMemObject(qs)); qs = nullptr; }
        if (qh != nullptr) { CL_CHECK(clReleaseMemObject(qh)); qh = nullptr; }
        if (sg != nullptr) { CL_CHECK(clReleaseMemObject(sg)); sg = nullptr; }
        if (sc != nullptr) { CL_CHECK(clReleaseMemObject(sc)); sc = nullptr; }
        if (d  != nullptr) { CL_CHECK(clReleaseMemObject(d));  d  = nullptr; }
        size_qs = size_qh = size_sg = size_sc = size_d = 0;
    }
};

// IQ2_XXS split into planes. Size preserving: the AoS block packs two different
// things into one qs array -- per 32 weights, four grid indices in the first two
// ushorts and a scale+signs word in the last two -- so pulling them apart costs
// nothing: 32 + 32 + 2 == 66 == sizeof(block_iq2_xxs).
struct ggml_tensor_extra_cl_iq2_xxs {
    cl_mem qs  = nullptr;   // grid index, one per 8 weights, feature-major
    cl_mem sas = nullptr;   // uint per 32 weights: 4-bit scale + four 7-bit sign codes
    cl_mem d   = nullptr;   // super-block scale

    size_t size_qs = 0, size_sas = 0, size_d = 0;

    ~ggml_tensor_extra_cl_iq2_xxs() { reset(); }

    void reset() {
        if (qs  != nullptr) { CL_CHECK(clReleaseMemObject(qs));  qs  = nullptr; }
        if (sas != nullptr) { CL_CHECK(clReleaseMemObject(sas)); sas = nullptr; }
        if (d   != nullptr) { CL_CHECK(clReleaseMemObject(d));   d   = nullptr; }
        size_qs = size_sas = size_d = 0;
    }
};

// IQ2_XS split into planes. A straight field split -- the grid index and its sign
// code already share one ushort -- and size preserving at
// 2*32 + 8 + 2 == 74 == sizeof(block_iq2_xs).
struct ggml_tensor_extra_cl_iq2_xs {
    cl_mem qs = nullptr;   // ushort per 8 weights: 9-bit index, 7-bit sign code
    cl_mem sc = nullptr;   // uchar per 32 weights: two 4-bit sub-scales
    cl_mem d  = nullptr;   // super-block scale

    size_t size_qs = 0, size_sc = 0, size_d = 0;

    ~ggml_tensor_extra_cl_iq2_xs() { reset(); }

    void reset() {
        if (qs != nullptr) { CL_CHECK(clReleaseMemObject(qs)); qs = nullptr; }
        if (sc != nullptr) { CL_CHECK(clReleaseMemObject(sc)); sc = nullptr; }
        if (d  != nullptr) { CL_CHECK(clReleaseMemObject(d));  d  = nullptr; }
        size_qs = size_sc = size_d = 0;
    }
};

// IQ2_S split into planes. Size preserving at 32 + 32 + 8 + 8 + 2 == 82 ==
// sizeof(block_iq2_s); a straight field split, the AoS qs array just carries the
// grid lows and the signs back to back.
struct ggml_tensor_extra_cl_iq2_s {
    cl_mem qs = nullptr;   // grid index low byte, one per 8 weights, feature-major
    cl_mem sg = nullptr;   // 8 sign bits per grid entry
    cl_mem qh = nullptr;   // four 2-bit index highs per 32 weights
    cl_mem sc = nullptr;   // two 4-bit sub-scales per 32 weights
    cl_mem d  = nullptr;   // super-block scale

    size_t size_qs = 0, size_sg = 0, size_qh = 0, size_sc = 0, size_d = 0;

    ~ggml_tensor_extra_cl_iq2_s() { reset(); }

    void reset() {
        if (qs != nullptr) { CL_CHECK(clReleaseMemObject(qs)); qs = nullptr; }
        if (sg != nullptr) { CL_CHECK(clReleaseMemObject(sg)); sg = nullptr; }
        if (qh != nullptr) { CL_CHECK(clReleaseMemObject(qh)); qh = nullptr; }
        if (sc != nullptr) { CL_CHECK(clReleaseMemObject(sc)); sc = nullptr; }
        if (d  != nullptr) { CL_CHECK(clReleaseMemObject(d));  d  = nullptr; }
        size_qs = size_sg = size_qh = size_sc = size_d = 0;
    }
};

// Q2_K split into planes. Size preserving at 64 + 16 + 4 == 84 ==
// sizeof(block_q2_K); the quant plane is reordered the same way Q3_K's is.
struct ggml_tensor_extra_cl_q2_K_ns {
    cl_mem qs = nullptr;   // four 2-bit values per group of 4 weights, feature-major
    cl_mem sc = nullptr;   // one uchar per 16 weights: scale nibble + min nibble
    cl_mem dm = nullptr;   // half2 per super-block: d, dmin

    size_t size_qs = 0, size_sc = 0, size_dm = 0;

    ~ggml_tensor_extra_cl_q2_K_ns() { reset(); }

    void reset() {
        if (qs != nullptr) { CL_CHECK(clReleaseMemObject(qs)); qs = nullptr; }
        if (sc != nullptr) { CL_CHECK(clReleaseMemObject(sc)); sc = nullptr; }
        if (dm != nullptr) { CL_CHECK(clReleaseMemObject(dm)); dm = nullptr; }
        size_qs = size_sc = size_dm = 0;
    }
};

// Q3_K split into planes. Size preserving at 64 + 32 + 12 + 2 == 110 ==
// sizeof(block_q3_K), but unlike the IQ splits the quant plane is REORDERED --
// see kernel_convert_block_q3_k_ns for why.
struct ggml_tensor_extra_cl_q3_K_ns {
    cl_mem qs = nullptr;   // four 2-bit lows per group of 4 weights, feature-major
    cl_mem hm = nullptr;   // two groups' high bits per byte
    cl_mem sc = nullptr;   // the 12 scale bytes, three uints per super-block
    cl_mem d  = nullptr;   // super-block scale

    size_t size_qs = 0, size_hm = 0, size_sc = 0, size_d = 0;

    ~ggml_tensor_extra_cl_q3_K_ns() { reset(); }

    void reset() {
        if (qs != nullptr) { CL_CHECK(clReleaseMemObject(qs)); qs = nullptr; }
        if (hm != nullptr) { CL_CHECK(clReleaseMemObject(hm)); hm = nullptr; }
        if (sc != nullptr) { CL_CHECK(clReleaseMemObject(sc)); sc = nullptr; }
        if (d  != nullptr) { CL_CHECK(clReleaseMemObject(d));  d  = nullptr; }
        size_qs = size_hm = size_sc = size_d = 0;
    }
};

// IQ1_S split into planes. Size preserving at 32 + 16 + 2 == 50 ==
// sizeof(block_iq1_s); a straight field split.
struct ggml_tensor_extra_cl_iq1_s {
    cl_mem qs = nullptr;   // grid index low byte, one per 8 weights, feature-major
    cl_mem qh = nullptr;   // ushort per 32 weights: index highs, scale, delta sign
    cl_mem d  = nullptr;   // super-block scale

    size_t size_qs = 0, size_qh = 0, size_d = 0;

    ~ggml_tensor_extra_cl_iq1_s() { reset(); }

    void reset() {
        if (qs != nullptr) { CL_CHECK(clReleaseMemObject(qs)); qs = nullptr; }
        if (qh != nullptr) { CL_CHECK(clReleaseMemObject(qh)); qh = nullptr; }
        if (d  != nullptr) { CL_CHECK(clReleaseMemObject(d));  d  = nullptr; }
        size_qs = size_qh = size_d = 0;
    }
};

// IQ1_M split into planes. Size preserving at 32 + 16 + 8 == 56 ==
// sizeof(block_iq1_m). There is no d plane: IQ1_M has no d field at all, its
// super-block scale is assembled from the top nibbles of the four scale ushorts.
struct ggml_tensor_extra_cl_iq1_m {
    cl_mem qs = nullptr;   // grid index low byte, one per 8 weights, feature-major
    cl_mem qh = nullptr;   // uchar per 16 weights: two index highs, two delta signs
    cl_mem sc = nullptr;   // ushort per 64 weights: 4 sub-scales + a super nibble

    size_t size_qs = 0, size_qh = 0, size_sc = 0;

    ~ggml_tensor_extra_cl_iq1_m() { reset(); }

    void reset() {
        if (qs != nullptr) { CL_CHECK(clReleaseMemObject(qs)); qs = nullptr; }
        if (qh != nullptr) { CL_CHECK(clReleaseMemObject(qh)); qh = nullptr; }
        if (sc != nullptr) { CL_CHECK(clReleaseMemObject(sc)); sc = nullptr; }
        size_qs = size_qh = size_sc = 0;
    }
};

// IQ4_XS split into planes. The split is size preserving --
// 128 + 2 + 2 + 4 == sizeof(block_iq4_xs) -- so these are subbuffers of the
// tensor's own allocation, the way q4_K's are. The scales stay packed
// (scales_h + scales_l) rather than being flattened to one half per 32,
// because a flat per-32 scale would need 144 bytes per 256 and would no
// longer fit.
struct ggml_tensor_extra_cl_iq4_xs {
    cl_mem q  = nullptr;   // 4 codebook indices per ushort, feature-major
    cl_mem q_img = nullptr; // the same plane as CL_R/UINT32 texels (prefill GEMM)
    cl_mem d  = nullptr;   // super-block scale
    cl_mem sh = nullptr;   // scales_h
    cl_mem sl = nullptr;   // scales_l, 4 bytes packed into a uint

    size_t size_q = 0, size_d = 0, size_sh = 0, size_sl = 0;

    ~ggml_tensor_extra_cl_iq4_xs() { reset(); }

    void reset() {
        if (q_img != nullptr) { CL_CHECK(clReleaseMemObject(q_img)); q_img = nullptr; }
        if (q  != nullptr) { CL_CHECK(clReleaseMemObject(q));  q  = nullptr; }
        if (d  != nullptr) { CL_CHECK(clReleaseMemObject(d));  d  = nullptr; }
        if (sh != nullptr) { CL_CHECK(clReleaseMemObject(sh)); sh = nullptr; }
        if (sl != nullptr) { CL_CHECK(clReleaseMemObject(sl)); sl = nullptr; }
        size_q = size_d = size_sh = size_sl = 0;
    }
};

struct ggml_tensor_extra_cl_q6_K {
    // Lower 4 bits of quantized weights.
    cl_mem ql = nullptr;
    // Lower 4 bits as image1d_buffer_t
    cl_mem ql_img = nullptr;
    // Upper 2 bits of quantized weights.
    cl_mem qh = nullptr;
    // Upper 2 bits as image1d_buffer_t
    cl_mem qh_img = nullptr;
    // Scales for each block.
    cl_mem s  = nullptr;
    // Scales for each super block.
    cl_mem d  = nullptr;

    size_t size_ql = 0;
    size_t size_qh = 0;
    size_t size_s  = 0;
    size_t size_d  = 0;

    ~ggml_tensor_extra_cl_q6_K() {
        reset();
    }

    void reset() {
        if (ql != nullptr) {
            CL_CHECK(clReleaseMemObject(ql));
            ql = nullptr;
        }
        if (qh != nullptr) {
            CL_CHECK(clReleaseMemObject(qh));
            qh = nullptr;
        }
        if (s != nullptr) {
            CL_CHECK(clReleaseMemObject(s));
            s = nullptr;
        }
        if (d != nullptr) {
            CL_CHECK(clReleaseMemObject(d));
            d = nullptr;
        }
        if (ql_img != nullptr) {
            CL_CHECK(clReleaseMemObject(ql_img));
            ql_img = nullptr;
        }
        if (qh_img != nullptr) {
            CL_CHECK(clReleaseMemObject(qh_img));
            qh_img = nullptr;
        }

        size_ql = 0;
        size_qh = 0;
        size_s  = 0;
        size_d  = 0;
    }
};
//
// buffer
//
struct ggml_backend_opencl_buffer_context {
    // A buffer context can hold multiple cl_mem objects. This is for flattening
    // quantized weights and should be used with GGML_OPENCL_SMALL_ALLOC where
    // each tensor is allocated a separate buffer. When flattening is enabled
    // with small allocation, each tensor is backed by two cl_mem objects (for
    // quants and scales) packed into a backend_opencl_buffer.
    ggml_backend_opencl_buffer_context(cl_mem buf)
        : name("OpenCL") {
        buffer.push_back(buf);
    }

    ~ggml_backend_opencl_buffer_context() {
        for (cl_mem buf : buffer) {
            CL_CHECK(clReleaseMemObject(buf));
        }
        for (cl_mem im : img) {
            CL_CHECK(clReleaseMemObject(im));
        }

        // Delete all extras to trigger their destructors
        for (ggml_tensor_extra_cl * e : temp_tensor_extras) {
            delete e;
        }
        for (ggml_tensor_extra_cl * e : temp_tensor_extras_in_use) {
            delete e;
        }
        for (ggml_tensor_extra_cl_q4_0 * e : temp_tensor_extras_q4_0) {
            delete e;
        }
        for (ggml_tensor_extra_cl_q4_0 * e : temp_tensor_extras_q4_0_in_use) {
            delete e;
        }
        for (ggml_tensor_extra_cl_q4_1 * e : temp_tensor_extras_q4_1) {
            delete e;
        }
        for (ggml_tensor_extra_cl_q4_1 * e : temp_tensor_extras_q4_1_in_use) {
            delete e;
        }
        for (ggml_tensor_extra_cl_q5_0 * e : temp_tensor_extras_q5_0) {
            delete e;
        }
        for (ggml_tensor_extra_cl_q5_0 * e : temp_tensor_extras_q5_0_in_use) {
            delete e;
        }
        for (ggml_tensor_extra_cl_q5_1 * e : temp_tensor_extras_q5_1) {
            delete e;
        }
        for (ggml_tensor_extra_cl_q5_1 * e : temp_tensor_extras_q5_1_in_use) {
            delete e;
        }
        for (ggml_tensor_extra_cl_mxfp4 * e : temp_tensor_extras_mxfp4) {
            delete e;
        }
        for (ggml_tensor_extra_cl_mxfp4 * e : temp_tensor_extras_mxfp4_in_use) {
            delete e;
        }
        for (ggml_tensor_extra_cl_q8_0 * e : temp_tensor_extras_q8_0) {
            delete e;
        }
        for (ggml_tensor_extra_cl_q8_0 * e : temp_tensor_extras_q8_0_in_use) {
            delete e;
        }
        for (ggml_tensor_extra_cl_q1_0 * e : temp_tensor_extras_q1_0) {
            delete e;
        }
        for (ggml_tensor_extra_cl_q1_0 * e : temp_tensor_extras_q1_0_in_use) {
            delete e;
        }
        for (ggml_tensor_extra_cl_iq4_xs * e : temp_tensor_extras_iq4_xs) {
            e->reset();
            delete e;
        }
        for (ggml_tensor_extra_cl_iq4_xs * e : temp_tensor_extras_iq4_xs_in_use) {
            e->reset();
            delete e;
        }
        for (ggml_tensor_extra_cl_iq1_m * e : temp_tensor_extras_iq1_m) {
            e->reset();
            delete e;
        }
        for (ggml_tensor_extra_cl_iq1_m * e : temp_tensor_extras_iq1_m_in_use) {
            e->reset();
            delete e;
        }
        for (ggml_tensor_extra_cl_iq1_s * e : temp_tensor_extras_iq1_s) {
            e->reset();
            delete e;
        }
        for (ggml_tensor_extra_cl_iq1_s * e : temp_tensor_extras_iq1_s_in_use) {
            e->reset();
            delete e;
        }
        for (ggml_tensor_extra_cl_iq2_s * e : temp_tensor_extras_iq2_s) {
            e->reset();
            delete e;
        }
        for (ggml_tensor_extra_cl_iq2_s * e : temp_tensor_extras_iq2_s_in_use) {
            e->reset();
            delete e;
        }
        for (ggml_tensor_extra_cl_q2_K_ns * e : temp_tensor_extras_q2_K_ns) {
            e->reset();
            delete e;
        }
        for (ggml_tensor_extra_cl_q2_K_ns * e : temp_tensor_extras_q2_K_ns_in_use) {
            e->reset();
            delete e;
        }
        for (ggml_tensor_extra_cl_q3_K_ns * e : temp_tensor_extras_q3_K_ns) {
            e->reset();
            delete e;
        }
        for (ggml_tensor_extra_cl_q3_K_ns * e : temp_tensor_extras_q3_K_ns_in_use) {
            e->reset();
            delete e;
        }
        for (ggml_tensor_extra_cl_iq3_xxs * e : temp_tensor_extras_iq3_xxs) {
            e->reset();
            delete e;
        }
        for (ggml_tensor_extra_cl_iq3_xxs * e : temp_tensor_extras_iq3_xxs_in_use) {
            e->reset();
            delete e;
        }
        for (ggml_tensor_extra_cl_iq2_xxs * e : temp_tensor_extras_iq2_xxs) {
            e->reset();
            delete e;
        }
        for (ggml_tensor_extra_cl_iq2_xxs * e : temp_tensor_extras_iq2_xxs_in_use) {
            e->reset();
            delete e;
        }
        for (ggml_tensor_extra_cl_iq2_xs * e : temp_tensor_extras_iq2_xs) {
            e->reset();
            delete e;
        }
        for (ggml_tensor_extra_cl_iq2_xs * e : temp_tensor_extras_iq2_xs_in_use) {
            e->reset();
            delete e;
        }
        for (ggml_tensor_extra_cl_iq3_s * e : temp_tensor_extras_iq3_s) {
            e->reset();
            delete e;
        }
        for (ggml_tensor_extra_cl_iq3_s * e : temp_tensor_extras_iq3_s_in_use) {
            e->reset();
            delete e;
        }
        for (ggml_tensor_extra_cl_iq4_nl * e : temp_tensor_extras_iq4_nl) {
            delete e;
        }
        for (ggml_tensor_extra_cl_iq4_nl * e : temp_tensor_extras_iq4_nl_in_use) {
            delete e;
        }
        for (ggml_tensor_extra_cl_q4_K * e : temp_tensor_extras_q4_K) {
            delete e;
        }
        for (ggml_tensor_extra_cl_q4_K * e : temp_tensor_extras_q4_K_in_use) {
            delete e;
        }
        for (ggml_tensor_extra_cl_q6_K * e : temp_tensor_extras_q6_K) {
            delete e;
        }
        for (ggml_tensor_extra_cl_q6_K * e : temp_tensor_extras_q6_K_in_use) {
            delete e;
        }
        for (ggml_tensor_extra_cl_q5_K * e : temp_tensor_extras_q5_K) {
            delete e;
        }
        for (ggml_tensor_extra_cl_q5_K * e : temp_tensor_extras_q5_K_in_use) {
            delete e;
        }
    }

    ggml_tensor_extra_cl * ggml_opencl_alloc_temp_tensor_extra() {
        ggml_tensor_extra_cl * extra;
        if (temp_tensor_extras.empty()) {
            extra = new ggml_tensor_extra_cl();
        } else {
            extra = temp_tensor_extras.back();
            temp_tensor_extras.pop_back();
        }

        temp_tensor_extras_in_use.push_back(extra);

        extra->reset();
        return extra;
    }

    ggml_tensor_extra_cl_q1_0 * ggml_opencl_alloc_temp_tensor_extra_q1_0() {
        ggml_tensor_extra_cl_q1_0 * extra;
        if (temp_tensor_extras_q1_0.empty()) {
            extra = new ggml_tensor_extra_cl_q1_0();
        } else {
            extra = temp_tensor_extras_q1_0.back();
            temp_tensor_extras_q1_0.pop_back();
        }

        temp_tensor_extras_q1_0_in_use.push_back(extra);

        extra->reset();
        return extra;
    }

    ggml_tensor_extra_cl_q4_0 * ggml_opencl_alloc_temp_tensor_extra_q4_0() {
        ggml_tensor_extra_cl_q4_0 * extra;
        if (temp_tensor_extras_q4_0.empty()) {
            extra = new ggml_tensor_extra_cl_q4_0();
        } else {
            extra = temp_tensor_extras_q4_0.back();
            temp_tensor_extras_q4_0.pop_back();
        }

        temp_tensor_extras_q4_0_in_use.push_back(extra);

        extra->reset();
        return extra;
    }

    ggml_tensor_extra_cl_q4_1 * ggml_opencl_alloc_temp_tensor_extra_q4_1() {
        ggml_tensor_extra_cl_q4_1 * extra;
        if (temp_tensor_extras_q4_1.empty()) {
            extra = new ggml_tensor_extra_cl_q4_1();
        } else {
            extra = temp_tensor_extras_q4_1.back();
            temp_tensor_extras_q4_1.pop_back();
        }

        temp_tensor_extras_q4_1_in_use.push_back(extra);

        extra->reset();
        return extra;
    }

    ggml_tensor_extra_cl_q5_0 * ggml_opencl_alloc_temp_tensor_extra_q5_0() {
        ggml_tensor_extra_cl_q5_0 * extra;
        if (temp_tensor_extras_q5_0.empty()) {
            extra = new ggml_tensor_extra_cl_q5_0();
        } else {
            extra = temp_tensor_extras_q5_0.back();
            temp_tensor_extras_q5_0.pop_back();
        }

        temp_tensor_extras_q5_0_in_use.push_back(extra);

        extra->reset();
        return extra;
    }

    ggml_tensor_extra_cl_q5_1 * ggml_opencl_alloc_temp_tensor_extra_q5_1() {
        ggml_tensor_extra_cl_q5_1 * extra;
        if (temp_tensor_extras_q5_1.empty()) {
            extra = new ggml_tensor_extra_cl_q5_1();
        } else {
            extra = temp_tensor_extras_q5_1.back();
            temp_tensor_extras_q5_1.pop_back();
        }

        temp_tensor_extras_q5_1_in_use.push_back(extra);

        extra->reset();
        return extra;
    }

    ggml_tensor_extra_cl_mxfp4 * ggml_opencl_alloc_temp_tensor_extra_mxfp4() {
        ggml_tensor_extra_cl_mxfp4 * extra;
        if (temp_tensor_extras_mxfp4.empty()) {
            extra = new ggml_tensor_extra_cl_mxfp4();
        } else {
            extra = temp_tensor_extras_mxfp4.back();
            temp_tensor_extras_mxfp4.pop_back();
        }

        temp_tensor_extras_mxfp4_in_use.push_back(extra);

        extra->reset();
        return extra;
    }

    ggml_tensor_extra_cl_q8_0 * ggml_opencl_alloc_temp_tensor_extra_q8_0() {
        ggml_tensor_extra_cl_q8_0 * extra;
        if (temp_tensor_extras_q8_0.empty()) {
            extra = new ggml_tensor_extra_cl_q8_0();
        } else {
            extra = temp_tensor_extras_q8_0.back();
            temp_tensor_extras_q8_0.pop_back();
        }

        temp_tensor_extras_q8_0_in_use.push_back(extra);

        extra->reset();
        return extra;
    }

    ggml_tensor_extra_cl_iq4_nl * ggml_opencl_alloc_temp_tensor_extra_iq4_nl() {
        ggml_tensor_extra_cl_iq4_nl * extra;
        if (temp_tensor_extras_iq4_nl.empty()) {
            extra = new ggml_tensor_extra_cl_iq4_nl();
        } else {
            extra = temp_tensor_extras_iq4_nl.back();
            temp_tensor_extras_iq4_nl.pop_back();
        }

        temp_tensor_extras_iq4_nl_in_use.push_back(extra);

        extra->reset();
        return extra;
    }

    ggml_tensor_extra_cl_iq4_xs * ggml_opencl_alloc_temp_tensor_extra_iq4_xs() {
        ggml_tensor_extra_cl_iq4_xs * extra;
        if (temp_tensor_extras_iq4_xs.empty()) {
            extra = new ggml_tensor_extra_cl_iq4_xs();
        } else {
            extra = temp_tensor_extras_iq4_xs.back();
            temp_tensor_extras_iq4_xs.pop_back();
        }

        temp_tensor_extras_iq4_xs_in_use.push_back(extra);

        extra->reset();
        return extra;
    }

    ggml_tensor_extra_cl_iq1_m * ggml_opencl_alloc_temp_tensor_extra_iq1_m() {
        ggml_tensor_extra_cl_iq1_m * extra;
        if (temp_tensor_extras_iq1_m.empty()) {
            extra = new ggml_tensor_extra_cl_iq1_m();
        } else {
            extra = temp_tensor_extras_iq1_m.back();
            temp_tensor_extras_iq1_m.pop_back();
        }

        temp_tensor_extras_iq1_m_in_use.push_back(extra);

        extra->reset();
        return extra;
    }

    ggml_tensor_extra_cl_iq1_s * ggml_opencl_alloc_temp_tensor_extra_iq1_s() {
        ggml_tensor_extra_cl_iq1_s * extra;
        if (temp_tensor_extras_iq1_s.empty()) {
            extra = new ggml_tensor_extra_cl_iq1_s();
        } else {
            extra = temp_tensor_extras_iq1_s.back();
            temp_tensor_extras_iq1_s.pop_back();
        }

        temp_tensor_extras_iq1_s_in_use.push_back(extra);

        extra->reset();
        return extra;
    }

    ggml_tensor_extra_cl_iq2_s * ggml_opencl_alloc_temp_tensor_extra_iq2_s() {
        ggml_tensor_extra_cl_iq2_s * extra;
        if (temp_tensor_extras_iq2_s.empty()) {
            extra = new ggml_tensor_extra_cl_iq2_s();
        } else {
            extra = temp_tensor_extras_iq2_s.back();
            temp_tensor_extras_iq2_s.pop_back();
        }

        temp_tensor_extras_iq2_s_in_use.push_back(extra);

        extra->reset();
        return extra;
    }

    ggml_tensor_extra_cl_q2_K_ns * ggml_opencl_alloc_temp_tensor_extra_q2_K_ns() {
        ggml_tensor_extra_cl_q2_K_ns * extra;
        if (temp_tensor_extras_q2_K_ns.empty()) {
            extra = new ggml_tensor_extra_cl_q2_K_ns();
        } else {
            extra = temp_tensor_extras_q2_K_ns.back();
            temp_tensor_extras_q2_K_ns.pop_back();
        }

        temp_tensor_extras_q2_K_ns_in_use.push_back(extra);

        extra->reset();
        return extra;
    }

    ggml_tensor_extra_cl_q3_K_ns * ggml_opencl_alloc_temp_tensor_extra_q3_K_ns() {
        ggml_tensor_extra_cl_q3_K_ns * extra;
        if (temp_tensor_extras_q3_K_ns.empty()) {
            extra = new ggml_tensor_extra_cl_q3_K_ns();
        } else {
            extra = temp_tensor_extras_q3_K_ns.back();
            temp_tensor_extras_q3_K_ns.pop_back();
        }

        temp_tensor_extras_q3_K_ns_in_use.push_back(extra);

        extra->reset();
        return extra;
    }

    ggml_tensor_extra_cl_iq3_xxs * ggml_opencl_alloc_temp_tensor_extra_iq3_xxs() {
        ggml_tensor_extra_cl_iq3_xxs * extra;
        if (temp_tensor_extras_iq3_xxs.empty()) {
            extra = new ggml_tensor_extra_cl_iq3_xxs();
        } else {
            extra = temp_tensor_extras_iq3_xxs.back();
            temp_tensor_extras_iq3_xxs.pop_back();
        }

        temp_tensor_extras_iq3_xxs_in_use.push_back(extra);

        extra->reset();
        return extra;
    }

    ggml_tensor_extra_cl_iq2_xxs * ggml_opencl_alloc_temp_tensor_extra_iq2_xxs() {
        ggml_tensor_extra_cl_iq2_xxs * extra;
        if (temp_tensor_extras_iq2_xxs.empty()) {
            extra = new ggml_tensor_extra_cl_iq2_xxs();
        } else {
            extra = temp_tensor_extras_iq2_xxs.back();
            temp_tensor_extras_iq2_xxs.pop_back();
        }

        temp_tensor_extras_iq2_xxs_in_use.push_back(extra);

        extra->reset();
        return extra;
    }

    ggml_tensor_extra_cl_iq2_xs * ggml_opencl_alloc_temp_tensor_extra_iq2_xs() {
        ggml_tensor_extra_cl_iq2_xs * extra;
        if (temp_tensor_extras_iq2_xs.empty()) {
            extra = new ggml_tensor_extra_cl_iq2_xs();
        } else {
            extra = temp_tensor_extras_iq2_xs.back();
            temp_tensor_extras_iq2_xs.pop_back();
        }

        temp_tensor_extras_iq2_xs_in_use.push_back(extra);

        extra->reset();
        return extra;
    }

    ggml_tensor_extra_cl_iq3_s * ggml_opencl_alloc_temp_tensor_extra_iq3_s() {
        ggml_tensor_extra_cl_iq3_s * extra;
        if (temp_tensor_extras_iq3_s.empty()) {
            extra = new ggml_tensor_extra_cl_iq3_s();
        } else {
            extra = temp_tensor_extras_iq3_s.back();
            temp_tensor_extras_iq3_s.pop_back();
        }

        temp_tensor_extras_iq3_s_in_use.push_back(extra);

        extra->reset();
        return extra;
    }

    ggml_tensor_extra_cl_q4_K * ggml_opencl_alloc_temp_tensor_extra_q4_K() {
        ggml_tensor_extra_cl_q4_K * extra;
        if (temp_tensor_extras_q4_K.empty()) {
            extra = new ggml_tensor_extra_cl_q4_K();
        } else {
            extra = temp_tensor_extras_q4_K.back();
            temp_tensor_extras_q4_K.pop_back();
        }

        temp_tensor_extras_q4_K_in_use.push_back(extra);

        extra->reset();
        return extra;
    }

    ggml_tensor_extra_cl_q5_K * ggml_opencl_alloc_temp_tensor_extra_q5_K() {
        ggml_tensor_extra_cl_q5_K * extra;
        if (temp_tensor_extras_q5_K.empty()) {
            extra = new ggml_tensor_extra_cl_q5_K();
        } else {
            extra = temp_tensor_extras_q5_K.back();
            temp_tensor_extras_q5_K.pop_back();
        }

        temp_tensor_extras_q5_K_in_use.push_back(extra);

        extra->reset();
        return extra;
    }

    ggml_tensor_extra_cl_q6_K * ggml_opencl_alloc_temp_tensor_extra_q6_K() {
        ggml_tensor_extra_cl_q6_K * extra;
        if (temp_tensor_extras_q6_K.empty()) {
            extra = new ggml_tensor_extra_cl_q6_K();
        } else {
            extra = temp_tensor_extras_q6_K.back();
            temp_tensor_extras_q6_K.pop_back();
        }

        temp_tensor_extras_q6_K_in_use.push_back(extra);

        extra->reset();
        return extra;
    }


    void reset() {
        for (ggml_tensor_extra_cl * e : temp_tensor_extras_in_use) {
            temp_tensor_extras.push_back(e);
        }
        temp_tensor_extras_in_use.clear();

        for (ggml_tensor_extra_cl_q1_0 * e : temp_tensor_extras_q1_0_in_use) {
            temp_tensor_extras_q1_0.push_back(e);
        }
        temp_tensor_extras_q1_0_in_use.clear();

        for (ggml_tensor_extra_cl_q4_0 * e : temp_tensor_extras_q4_0_in_use) {
            temp_tensor_extras_q4_0.push_back(e);
        }
        temp_tensor_extras_q4_0_in_use.clear();

        for (ggml_tensor_extra_cl_q4_1 * e : temp_tensor_extras_q4_1_in_use) {
            temp_tensor_extras_q4_1.push_back(e);
        }
        temp_tensor_extras_q4_1_in_use.clear();

        for (ggml_tensor_extra_cl_q5_0 * e : temp_tensor_extras_q5_0_in_use) {
            temp_tensor_extras_q5_0.push_back(e);
        }
        temp_tensor_extras_q5_0_in_use.clear();

        for (ggml_tensor_extra_cl_q5_1 * e : temp_tensor_extras_q5_1_in_use) {
            temp_tensor_extras_q5_1.push_back(e);
        }
        temp_tensor_extras_q5_1_in_use.clear();

        for (ggml_tensor_extra_cl_mxfp4 * e : temp_tensor_extras_mxfp4_in_use) {
            temp_tensor_extras_mxfp4.push_back(e);
        }
        temp_tensor_extras_mxfp4_in_use.clear();

        for (ggml_tensor_extra_cl_q8_0 * e : temp_tensor_extras_q8_0_in_use) {
            temp_tensor_extras_q8_0.push_back(e);
        }
        temp_tensor_extras_q8_0_in_use.clear();

        for (ggml_tensor_extra_cl_iq4_nl * e : temp_tensor_extras_iq4_nl_in_use) {
            temp_tensor_extras_iq4_nl.push_back(e);
        }
        temp_tensor_extras_iq4_nl_in_use.clear();
        for (ggml_tensor_extra_cl_iq4_xs * e : temp_tensor_extras_iq4_xs_in_use) {
            temp_tensor_extras_iq4_xs.push_back(e);
        }
        temp_tensor_extras_iq4_xs_in_use.clear();

        for (ggml_tensor_extra_cl_iq3_s * e : temp_tensor_extras_iq3_s_in_use) {
            temp_tensor_extras_iq3_s.push_back(e);
        }
        temp_tensor_extras_iq3_s_in_use.clear();
        for (ggml_tensor_extra_cl_iq3_xxs * e : temp_tensor_extras_iq3_xxs_in_use) {
            temp_tensor_extras_iq3_xxs.push_back(e);
        }
        temp_tensor_extras_iq3_xxs_in_use.clear();
        for (ggml_tensor_extra_cl_iq2_xxs * e : temp_tensor_extras_iq2_xxs_in_use) {
            temp_tensor_extras_iq2_xxs.push_back(e);
        }
        temp_tensor_extras_iq2_xxs_in_use.clear();
        for (ggml_tensor_extra_cl_iq2_xs * e : temp_tensor_extras_iq2_xs_in_use) {
            temp_tensor_extras_iq2_xs.push_back(e);
        }
        temp_tensor_extras_iq2_xs_in_use.clear();
        for (ggml_tensor_extra_cl_q3_K_ns * e : temp_tensor_extras_q3_K_ns_in_use) {
            temp_tensor_extras_q3_K_ns.push_back(e);
        }
        temp_tensor_extras_q3_K_ns_in_use.clear();
        for (ggml_tensor_extra_cl_q2_K_ns * e : temp_tensor_extras_q2_K_ns_in_use) {
            temp_tensor_extras_q2_K_ns.push_back(e);
        }
        temp_tensor_extras_q2_K_ns_in_use.clear();
        for (ggml_tensor_extra_cl_iq2_s * e : temp_tensor_extras_iq2_s_in_use) {
            temp_tensor_extras_iq2_s.push_back(e);
        }
        temp_tensor_extras_iq2_s_in_use.clear();
        for (ggml_tensor_extra_cl_iq1_s * e : temp_tensor_extras_iq1_s_in_use) {
            temp_tensor_extras_iq1_s.push_back(e);
        }
        temp_tensor_extras_iq1_s_in_use.clear();
        for (ggml_tensor_extra_cl_iq1_m * e : temp_tensor_extras_iq1_m_in_use) {
            temp_tensor_extras_iq1_m.push_back(e);
        }
        temp_tensor_extras_iq1_m_in_use.clear();

        for (ggml_tensor_extra_cl_q4_K * e : temp_tensor_extras_q4_K_in_use) {
            temp_tensor_extras_q4_K.push_back(e);
        }
        temp_tensor_extras_q4_K_in_use.clear();

        for (ggml_tensor_extra_cl_q5_K * e : temp_tensor_extras_q5_K_in_use) {
            temp_tensor_extras_q5_K.push_back(e);
        }
        temp_tensor_extras_q5_K_in_use.clear();

        for (ggml_tensor_extra_cl_q6_K * e : temp_tensor_extras_q6_K_in_use) {
            temp_tensor_extras_q6_K.push_back(e);
        }
        temp_tensor_extras_q6_K_in_use.clear();

        temp_tensor_extras_q2_K_ns_in_use.clear();

        temp_tensor_extras_q3_K_ns_in_use.clear();

        q8_0_soa_tensors.clear();
        q4_0_soa_tensors.clear();
    }

    // Pools for extras. Available extras are in `temp_tensor_extras`. Extras
    // being used are in `temp_tensor_extras_in_use`. At the first run, new
    // extras get created and put in `in_use`. When the buffer is reset via
    // the `reset` callback, all extras in `in_use` get moved to available extras
    // for reuse.
    std::vector<ggml_tensor_extra_cl *> temp_tensor_extras;
    std::vector<ggml_tensor_extra_cl *> temp_tensor_extras_in_use;
    std::vector<ggml_tensor_extra_cl_q1_0 *> temp_tensor_extras_q1_0;
    std::vector<ggml_tensor_extra_cl_q1_0 *> temp_tensor_extras_q1_0_in_use;
    std::vector<ggml_tensor_extra_cl_q4_0 *> temp_tensor_extras_q4_0;
    std::vector<ggml_tensor_extra_cl_q4_0 *> temp_tensor_extras_q4_0_in_use;
    std::vector<ggml_tensor_extra_cl_q4_1 *> temp_tensor_extras_q4_1;
    std::vector<ggml_tensor_extra_cl_q4_1 *> temp_tensor_extras_q4_1_in_use;
    std::vector<ggml_tensor_extra_cl_q5_0 *> temp_tensor_extras_q5_0;
    std::vector<ggml_tensor_extra_cl_q5_0 *> temp_tensor_extras_q5_0_in_use;
    std::vector<ggml_tensor_extra_cl_q5_1 *> temp_tensor_extras_q5_1;
    std::vector<ggml_tensor_extra_cl_q5_1 *> temp_tensor_extras_q5_1_in_use;
    std::vector<ggml_tensor_extra_cl_mxfp4 *> temp_tensor_extras_mxfp4;
    std::vector<ggml_tensor_extra_cl_mxfp4 *> temp_tensor_extras_mxfp4_in_use;
    std::vector<ggml_tensor_extra_cl_q8_0 *> temp_tensor_extras_q8_0;
    std::vector<ggml_tensor_extra_cl_q8_0 *> temp_tensor_extras_q8_0_in_use;
    std::vector<ggml_tensor_extra_cl_iq4_nl *> temp_tensor_extras_iq4_nl;
    std::vector<ggml_tensor_extra_cl_iq4_nl *> temp_tensor_extras_iq4_nl_in_use;
    std::vector<ggml_tensor_extra_cl_iq4_xs *> temp_tensor_extras_iq4_xs;
    std::vector<ggml_tensor_extra_cl_iq1_m *>  temp_tensor_extras_iq1_m;
    std::vector<ggml_tensor_extra_cl_iq1_m *>  temp_tensor_extras_iq1_m_in_use;
    std::vector<ggml_tensor_extra_cl_iq1_s *>  temp_tensor_extras_iq1_s;
    std::vector<ggml_tensor_extra_cl_iq1_s *>  temp_tensor_extras_iq1_s_in_use;
    std::vector<ggml_tensor_extra_cl_iq2_s *>  temp_tensor_extras_iq2_s;
    std::vector<ggml_tensor_extra_cl_iq2_s *>  temp_tensor_extras_iq2_s_in_use;
    std::vector<ggml_tensor_extra_cl_q2_K_ns *> temp_tensor_extras_q2_K_ns;
    std::vector<ggml_tensor_extra_cl_q2_K_ns *> temp_tensor_extras_q2_K_ns_in_use;
    std::vector<ggml_tensor_extra_cl_q3_K_ns *> temp_tensor_extras_q3_K_ns;
    std::vector<ggml_tensor_extra_cl_q3_K_ns *> temp_tensor_extras_q3_K_ns_in_use;
    std::vector<ggml_tensor_extra_cl_iq3_xxs *> temp_tensor_extras_iq3_xxs;
    std::vector<ggml_tensor_extra_cl_iq3_xxs *> temp_tensor_extras_iq3_xxs_in_use;
    std::vector<ggml_tensor_extra_cl_iq2_xxs *> temp_tensor_extras_iq2_xxs;
    std::vector<ggml_tensor_extra_cl_iq2_xxs *> temp_tensor_extras_iq2_xxs_in_use;
    std::vector<ggml_tensor_extra_cl_iq2_xs *>  temp_tensor_extras_iq2_xs;
    std::vector<ggml_tensor_extra_cl_iq2_xs *>  temp_tensor_extras_iq2_xs_in_use;
    std::vector<ggml_tensor_extra_cl_iq3_s *>  temp_tensor_extras_iq3_s;
    std::vector<ggml_tensor_extra_cl_iq3_s *>  temp_tensor_extras_iq3_s_in_use;
    std::vector<ggml_tensor_extra_cl_iq4_xs *> temp_tensor_extras_iq4_xs_in_use;
    std::vector<ggml_tensor_extra_cl_q4_K *> temp_tensor_extras_q4_K;
    std::vector<ggml_tensor_extra_cl_q4_K *> temp_tensor_extras_q4_K_in_use;
    std::vector<ggml_tensor_extra_cl_q5_K *> temp_tensor_extras_q5_K;
    std::vector<ggml_tensor_extra_cl_q5_K *> temp_tensor_extras_q5_K_in_use;
    std::vector<ggml_tensor_extra_cl_q6_K *> temp_tensor_extras_q6_K;
    std::vector<ggml_tensor_extra_cl_q6_K *> temp_tensor_extras_q6_K_in_use;

    // q8_0 tensors with AoS->SoA layout conversion installed by set_tensor.
    // Two types of tensors get SOA'ed - normal weights and MoE weights.
    // In Q8_0's case, we only have normal weights. If we ever have Q8_0 as MoE
    // weights, they need to be added to this set in `set_tensors`.
    std::unordered_set<const ggml_tensor *> q8_0_soa_tensors;

    // Same for q4_0. KV-cache q4_0 tensors are allocated but never pass
    // through set_tensor, so they stay AoS and aren't in this set.
    // In Q4_0's case, in addition to normal weights, we have MoE weights.
    std::unordered_set<const ggml_tensor *> q4_0_soa_tensors;

    // The buffer_context is initially created by ggml_backend_buft_alloc_buffer
    // before any tensor is initialized (at the beginning of alloc_tensor_range).
    // Hence, there is always a buffer object in this vector. When each tensor is
    // being initialized, this original buffer object will be released if both
    // flattening and small allocation are enabled, and additional buffer
    // objects will be created in init_tensor to represent flattened quantized
    // weights.
    std::vector<cl_mem> buffer;
    // These are image1d_buffer_t objects that wrap around the quants and scales.
    // For Q4_0 quantization, there should be two of them - one for quants and
    // one for scales. They should be populated only when flattening and small
    // allocation are enabled.
    std::vector<cl_mem> img;
    std::string name;
};

std::string read_file(const std::string & path);
cl_program build_program_from_source_ex(cl_context ctx, cl_device_id dev, const char* program_buffer, const std::string &compile_opts, bool fatal, const char *tag = nullptr, size_t bin_size = 0, cl_command_queue retry_queue = nullptr, cl_int *build_err = nullptr);
cl_program build_program_from_source(ggml_backend_opencl_context * backend_ctx, const char* program_buffer, const std::string &compile_opts, size_t bin_size = 0);
cl_program build_program_from_source_cached_ex(ggml_backend_opencl_context * backend_ctx, const char * program_buffer,
        const std::string & compile_opts, bool fatal, const char * tag, cl_command_queue retry_queue);
cl_program build_program_from_binary(
        cl_context ctx, cl_device_id dev, const char * program_buffer,
        const std::string & compile_opts, size_t bin_size = 0, bool fatal = true);
bool use_adreno_bin_kernels(ggml_backend_opencl_context * backend_ctx);

std::string ggml_opencl_make_compile_opts(ggml_backend_opencl_context *backend_ctx, bool fast_math = true);
void load_cl_kernels(ggml_backend_opencl_context * backend_ctx);
void sync_with_other_backends(ggml_backend_opencl_context * backend_ctx);
void sync_with_other_backends(ggml_backend_t backend);
void transpose_2d(ggml_backend_opencl_context * backend_ctx, cl_kernel kernel,
                  cl_mem src, cl_mem dst, size_t size, cl_int stride, cl_int rows,
                  bool blocking = true, bool auto_local = false);
void transpose_2d_as_8b( ggml_backend_opencl_context * backend_ctx, cl_mem src, cl_mem dst, size_t size, cl_int stride, cl_int rows, bool blocking = true, bool auto_local = false );
void transpose_2d_as_16b(ggml_backend_opencl_context * backend_ctx, cl_mem src, cl_mem dst,
                         size_t size, cl_int stride, cl_int rows,
                         bool blocking = true, bool auto_local = false);
void transpose_2d_as_32b(ggml_backend_opencl_context * backend_ctx, cl_mem src, cl_mem dst,
                         size_t size, cl_int stride, cl_int rows,
                         bool blocking = true, bool auto_local = false);
bool use_q4_0_bin_kernels(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * tensor);
bool use_q4_k_bin_kernels(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * tensor);
bool use_q5_k_bin_kernels(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * tensor);
bool use_q6_k_bin_kernels(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * tensor);
bool use_adreno_kernels(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * tensor);
bool use_adreno_moe_kernels(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * tensor);
bool enable_adreno_trans_weight(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * tensor);
bool use_q6k_tiled(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * tensor);
bool use_q4k_tiled(const ggml_backend_opencl_context *backend_ctx, const ggml_tensor *tensor);   // defined below
bool use_adreno_moe_kernels(const ggml_backend_opencl_context *backend_ctx, const ggml_tensor *tensor);   // defined below
bool enable_adreno_trans_weight_q5_K(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * tensor);
bool use_flat_gemv_for_large_m_q4_K(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * tensor);
bool use_flat_gemv_for_large_m_q6_K(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * tensor);
bool ggml_cl_is_q4_0_soa(const ggml_tensor * tensor);
bool ggml_cl_iq_moe_aos(const ggml_tensor * tensor);
bool ggml_cl_is_q8_0_soa(const ggml_tensor * tensor);
cl_mem ggml_cl_img_pool_get_or_create(
        ggml_backend_opencl_context * backend_ctx,
        std::map<ggml_backend_opencl_context::ImagePoolKey,
                 ggml_backend_opencl_context::ImagePoolEntry> & pool,
        cl_mem data_device, cl_ulong offset0, size_t required_bytes,
        cl_channel_type channel_data_type);

bool ggml_cl_use_staging(const ggml_backend_opencl_device_context * dev_ctx, ggml_backend_buffer_t buffer, size_t size);
void ggml_cl_flush_writes(ggml_backend_opencl_context * backend_ctx);
void ggml_backend_opencl_buffer_set_tensor(
        ggml_backend_buffer_t buffer, ggml_tensor * tensor,
        const void * data, size_t offset, size_t size);
void ggml_backend_opencl_buffer_get_tensor(
        ggml_backend_buffer_t buffer, const ggml_tensor * tensor,
        void * data, size_t offset, size_t size);

extern std::vector<ggml_backend_device> g_ggml_backend_opencl_devices;
extern std::vector<std::unique_ptr<ggml_backend_opencl_device_context>> g_ggml_backend_opencl_dev_ctxs;
extern struct ggml_backend_device_i ggml_backend_opencl_device_i;

bool ggml_cl_compute_forward(ggml_backend_t backend, struct ggml_tensor * tensor);
void ggml_cl_load_kernels_repack(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_unpack(ggml_backend_opencl_context * backend_ctx);

// x2ue declarations

// gated_delta_net + cpy(snapshots -> recurrent cache): the kernel writes its
// state snapshots straight into the cache view the cpy would have filled.
// Matcher and dispatch are defined with the op.
struct ggml_opencl_gdn_fused_cache {
    const ggml_tensor * view        = nullptr; // [D, n_seqs, n_written] view of the cache
    cl_ulong            slot_stride = 0;       // floats between rollback groups
    // input side: the kernel gathers the state itself from cache rows ids[seq]
    // and the get_rows node that did it is skipped
    const ggml_tensor * state_rows  = nullptr; // [D, mem_size] view of the cache
    const ggml_tensor * state_ids   = nullptr; // I32 [n_seqs]
    cl_ulong            state_row_stride = 0;  // floats between cache rows
};

// TOP_K plan. ncand = ntiles*k has to fit the workgroup the stage-2 argsort can
// actually launch, so the tile widens with k rather than being a constant (the
// CUDA reference fixes 4096/8192, which does not survive a 512-item cap).
// Returns false when no variant fits; the op then stays on the CPU.
struct ggml_cl_top_k_plan {
    cl_kernel tile_kernel = nullptr;
    int items_per_lane    = 0;
    int block             = 0;
    int ntiles            = 0;
    int ncand             = 0;
};
void ggml_cl_rope_set_rows(ggml_backend_t backend, ggml_tensor * rope_tensor, ggml_tensor * , ggml_tensor * set_rows_tensor);
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
bool ggml_opencl_can_fuse_gemma4_perlayer_block(const ggml_backend_opencl_context * backend_ctx, const struct ggml_cgraph * cgraph, int i, int * out_idx);
bool ggml_cl_mul_mv_f16_pl(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const ggml_tensor * gate);
void ggml_opencl_op_gemma4_perlayer_block(ggml_backend_t backend, const struct ggml_cgraph * cgraph, const int * idx);
#endif
bool use_q4k_tiled(const ggml_backend_opencl_context *backend_ctx, const ggml_tensor *tensor);   // defined below
void ggml_opencl_op_add_rms_norm_mul_fused(ggml_backend_t backend, ggml_tensor * add, ggml_tensor * rms, ggml_tensor * mul);
bool ggml_opencl_can_fuse_add_rms_norm(const ggml_backend_opencl_context * backend_ctx, const struct ggml_cgraph * cgraph, int i);
void ggml_opencl_op_rms_norm_mul_add_fused(ggml_backend_t backend, ggml_tensor * rms_norm_tensor, ggml_tensor * mul_tensor, ggml_tensor * add_tensor);
void ggml_opencl_op_rms_norm_mul_add_scale_fused(ggml_backend_t backend, ggml_tensor * rms_norm_tensor, ggml_tensor * mul_tensor, ggml_tensor * add_tensor, ggml_tensor * mul2_tensor);
void ggml_cl_rope_rms_fused(ggml_backend_t backend, ggml_tensor * rms_norm_tensor, ggml_tensor * mul_tensor, ggml_tensor * rope_tensor);
void ggml_cl_rope_rms_2d_fused(ggml_backend_t backend, ggml_tensor * rms_norm_tensor, ggml_tensor * mul_tensor, ggml_tensor * rope_a, ggml_tensor * rope_b);
void ggml_cl_mul_mat_q4_K_glu_fused(ggml_backend_t backend, ggml_tensor * gate_tensor, ggml_tensor * up_tensor, ggml_tensor * glu_tensor);
void ggml_cl_mul_mat_iq2_xxs_glu_fused(ggml_backend_t backend, ggml_tensor * gate_tensor, ggml_tensor * up_tensor, ggml_tensor * glu_tensor);
void ggml_cl_mul_mat_iq3_s_glu_fused(ggml_backend_t backend, ggml_tensor * gate_tensor, ggml_tensor * up_tensor, ggml_tensor * glu_tensor);
void ggml_cl_mul_mat_iq1_s_glu_fused(ggml_backend_t backend, ggml_tensor * gate_tensor, ggml_tensor * up_tensor, ggml_tensor * glu_tensor);
void ggml_cl_mul_mat_iq1_m_glu_fused(ggml_backend_t backend, ggml_tensor * gate_tensor, ggml_tensor * up_tensor, ggml_tensor * glu_tensor);
void ggml_cl_mul_mat_iq4_xs_glu_fused(ggml_backend_t backend, ggml_tensor * gate_tensor, ggml_tensor * up_tensor, ggml_tensor * glu_tensor);
void ggml_cl_mul_mat_iq2_s_glu_fused(ggml_backend_t backend, ggml_tensor * gate_tensor, ggml_tensor * up_tensor, ggml_tensor * glu_tensor);
void ggml_cl_mul_mat_q4_0_glu_fused(ggml_backend_t backend, ggml_tensor * gate_tensor, ggml_tensor * up_tensor, ggml_tensor * glu_tensor);
void ggml_cl_mul_mat_id_q4_k_glu_fused(ggml_backend_t backend, ggml_tensor * mmid_tensor, ggml_tensor * glu_tensor);
void ggml_cl_mul_mat_id_mxfp4_glu_fused(ggml_backend_t backend, ggml_tensor * gate_mm, ggml_tensor * gate_add, ggml_tensor * up_mm, ggml_tensor * up_add, ggml_tensor * glu_tensor);
void ggml_cl_mul_mat_id_glu2_fused(ggml_backend_t backend, ggml_tensor * gate_mm, ggml_tensor * up_mm, ggml_tensor * glu_tensor);
void ggml_cl_rope_rms_set_rows_fused(ggml_backend_t backend, ggml_tensor * rms_norm_tensor, ggml_tensor * mul_tensor, ggml_tensor * rope_tensor, ggml_tensor * set_rows_tensor);
// Look ahead from a contiguous {RMS_NORM,MUL,ROPE} at node i for a VIEW+SET_ROWS
// that scatters the rope output into a cache, even when other (independent)
// compute nodes sit between the rope and the view. Returns the SET_ROWS node
// index (its VIEW is index-1) or -1. Safe only if the rope output feeds nothing
// but that view in the gap (so the scatter may run early).
int ggml_opencl_find_rope_set_rows_after(const struct ggml_cgraph * cgraph, int rope_idx);
void ggml_cl_mul_mat_f32_gelu_fused(ggml_backend_t backend, ggml_tensor * mm_tensor, ggml_tensor * gelu_tensor);
void ggml_cl_unary_mul_fused(ggml_backend_t backend, const ggml_tensor * un, ggml_tensor * dst);
bool ggml_cl_mul_mat_q8_0_hc_pre_fused(ggml_backend_t backend, const ggml_tensor * mm, ggml_tensor * dst);
bool ggml_cl_mul_mat_q8_0_scale_silu_fused(ggml_backend_t backend, const ggml_tensor * mm, ggml_tensor * scale, const ggml_tensor * silu);
void ggml_cl_soft_max(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_soft_max_ex(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, cl_mem sums, cl_mem qp = nullptr, cl_mem dp = nullptr, int qp_pitch = 0, int use_quantized_v = 0);

// x2ue: defined in one file, used from others
cl_program build_program_from_source_ex_cached( ggml_backend_opencl_context * backend_ctx, const char * program_buffer, const std::string & compile_opts, bool fatal, const char * tag = nullptr, size_t bin_size = 0, cl_command_queue retry_queue = nullptr);
cl_program cl_program_for_kernel(ggml_backend_opencl_context * backend_ctx, const std::string & kernel_src, const std::string & opts, cl_program & shared, int idx);
extern cl_program_cache_state g_cl_program_cache;
cl_mem ggml_cl_activation_image(ggml_backend_opencl_context * backend_ctx, cl_mem buf, cl_ulong offset1, int ne10, int ne11, cl_uint * tex_off);
cl_program ggml_cl_build_cok_program(ggml_backend_opencl_context * backend_ctx, const char * kernel_src, const std::string & opts_base, int nsg_req, int * nsg_eff_out, const char * nsg_macro = "COK_NSG");
int ggml_cl_env_int(const char * name, int fallback);
bool ggml_cl_iq1m_is_split(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t);
bool ggml_cl_iq1s_is_split(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t);
bool ggml_cl_iq2s_is_split(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t);
bool ggml_cl_iq2xs_is_split(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t);
bool ggml_cl_iq2xxs_is_split(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t);
bool ggml_cl_iq3s_is_split(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t);
bool ggml_cl_iq3xxs_is_split(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t);
bool ggml_cl_iq4xs_is_split(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t);
bool ggml_cl_mc_gemv_ok(const ggml_backend_opencl_context * backend_ctx);
// q8_0 weight times 2..4 columns with the kernels that take 4 rows per lane (kernel_*_r4_mc<n>)
bool ggml_cl_q8_0_r4_mc(const ggml_backend_opencl_context * backend_ctx);
bool ggml_cl_q2_0_is_trans(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * tensor);
bool ggml_cl_q2k_is_split(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t);
bool ggml_cl_q3k_is_split(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t);
bool ggml_cl_top_k_plan_for(ggml_backend_opencl_context * backend_ctx, int ncols, int k, ggml_cl_top_k_plan * out);
bool q4k_gemv_tiled_enabled(const ggml_backend_opencl_context *backend_ctx);
bool q5_K_weight_images_fit(const ggml_backend_opencl_context *backend_ctx, const ggml_tensor *tensor);
int adreno_gen_level(ADRENO_GPU_GEN gen);
ggml_backend_reg_t ggml_backend_opencl_reg(void);
bool ggml_cl_cok_dp4a_build_on();
bool ggml_cl_env_flag(const char * name);
bool ggml_cl_env_flag_zero(const char * name);
const ggml_tensor * ggml_cl_f16_shadow_view(const ggml_tensor * src0, ggml_tensor * tmp, ggml_tensor_extra_cl * tmp_extra);
int ggml_cl_q2_0_gemv_rows();
cl_mem ggml_cl_tensor_mem(const ggml_tensor * t);
int ggml_opencl_gdn_cols_per_lane_group(int tgpp, bool narrow_shard);
int ggml_opencl_gdn_lanes_per_column(int S_V, int sg_size, int cpl, int tgpp, bool narrow_shard);
bool ggml_opencl_is_device_supported(ggml_backend_dev_t dev);
cl_kernel ggml_cl_fa_kq_p8_dk512(ggml_backend_opencl_context * backend_ctx);
bool ggml_cl_fa_decompose_q4_ok(ggml_backend_opencl_context * backend_ctx, const ggml_tensor * op);
bool ggml_cl_flash_attn_sparse(ggml_backend_t backend, const ggml_tensor * q, const ggml_tensor * k, ggml_tensor * dst);
void ggml_opencl_ensure_fa_pre_kernels(ggml_backend_opencl_context * backend_ctx, int dk, int dv);
bool ggml_opencl_ensure_fa_q8_vec_512(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_gated_delta_net_impl(ggml_backend_t backend, ggml_tensor * dst, const ggml_opencl_gdn_fused_cache * cache);
extern int g_cl_programs_built;
extern bool g_cl_sg_arith_compat;
void ggml_cl_copy_to_contiguous(ggml_backend_t backend, const ggml_tensor * src, cl_mem dst, cl_ulong &nb0, cl_ulong &nb1, cl_ulong &nb2, cl_ulong &nb3);
int ggml_cl_gridimg_default(const ggml_backend_opencl_context * backend_ctx, const char * env);
int ggml_cl_iq1m_lm_gridimg(const ggml_backend_opencl_context * backend_ctx);
int ggml_cl_iq1m_mv_aimg(const ggml_backend_opencl_context * backend_ctx);
int ggml_cl_iq1m_mv_gridimg(const ggml_backend_opencl_context * backend_ctx);
int ggml_cl_iq1m_mv_ldsgrid();
int ggml_cl_iq1m_mv_nc();
int ggml_cl_iq1m_mv_nsg();
int ggml_cl_iq1m_mv_r2();
int ggml_cl_iq1s_lm_gridimg(const ggml_backend_opencl_context * backend_ctx);
int ggml_cl_iq1s_mv_abl();
int ggml_cl_iq1s_mv_aimg(const ggml_backend_opencl_context * backend_ctx);
int ggml_cl_iq1s_mv_g2();
cl_mem ggml_cl_iq1s_mv_grid_img(const ggml_backend_opencl_context * backend_ctx);
int ggml_cl_iq1s_mv_gridimg(const ggml_backend_opencl_context * backend_ctx);
int ggml_cl_iq1s_mv_ldsgrid();
int ggml_cl_iq1s_mv_nc();
int ggml_cl_iq1s_mv_nsg();
int ggml_cl_iq1s_mv_pf();
int ggml_cl_iq1s_mv_r();
int ggml_cl_iq1s_mv_r_glu();
int ggml_cl_iq2s_lm_gridimg(const ggml_backend_opencl_context * backend_ctx);
int ggml_cl_iq2s_mv_aimg(const ggml_backend_opencl_context * backend_ctx);
int ggml_cl_iq2s_mv_gridimg(const ggml_backend_opencl_context * backend_ctx);
int ggml_cl_iq2s_mv_ldsgrid();
int ggml_cl_iq2s_mv_mc4_nsg();
int ggml_cl_iq2s_mv_nc();
int ggml_cl_iq2s_mv_nsg();
int ggml_cl_iq2s_mv_r2();
int ggml_cl_iq2s_mv_signxor();
int ggml_cl_iq2xs_flat_gridimg(const ggml_backend_opencl_context * backend_ctx);
int ggml_cl_iq2xs_lm_gridimg(const ggml_backend_opencl_context * backend_ctx);
int ggml_cl_iq2xs_mv_aimg(const ggml_backend_opencl_context * backend_ctx);
int ggml_cl_iq2xs_mv_gridimg();
int ggml_cl_iq2xs_mv_nsg();
int ggml_cl_iq2xs_mv_r2();
int ggml_cl_iq2xs_mv_signxor();
int ggml_cl_iq2xxs_flat_gridimg(const ggml_backend_opencl_context * backend_ctx);
int ggml_cl_iq2xxs_lm_gridimg(const ggml_backend_opencl_context * backend_ctx);
int ggml_cl_iq2xxs_mv_abl();
int ggml_cl_iq2xxs_mv_aimg(const ggml_backend_opencl_context * backend_ctx);
int ggml_cl_iq2xxs_mv_gridimg();
int ggml_cl_iq2xxs_mv_mc4_nsg();
int ggml_cl_iq2xxs_mv_nc();
int ggml_cl_iq2xxs_mv_nsg();
int ggml_cl_iq2xxs_mv_r2();
int ggml_cl_iq2xxs_mv_signxor();
int ggml_cl_iq3s_lm_gridimg(const ggml_backend_opencl_context * backend_ctx);
int ggml_cl_iq3s_mv_abl();
int ggml_cl_iq3s_mv_aimg(const ggml_backend_opencl_context * backend_ctx);
int ggml_cl_iq3s_mv_dp4a_fastpack();
cl_mem ggml_cl_iq3s_mv_grid_arg(ggml_backend_opencl_context * backend_ctx);
int ggml_cl_iq3s_mv_gridimg(const ggml_backend_opencl_context * backend_ctx);
int ggml_cl_iq3s_mv_gridsrc();
int ggml_cl_iq3s_mv_ldsgrid();
int ggml_cl_iq3s_mv_nsg();
int ggml_cl_iq3s_mv_r2();
int ggml_cl_iq3s_mv_r4();
int ggml_cl_iq3s_mv_r_max();
int ggml_cl_iq3s_mv_sgnmul(void);
int ggml_cl_iq3s_mv_sgrid(const ggml_backend_opencl_context * backend_ctx);
int ggml_cl_iq3s_mv_signxor();
int ggml_cl_iq3s_mv_work();
int ggml_cl_iq3xxs_lm_gridimg(const ggml_backend_opencl_context * backend_ctx);
int ggml_cl_iq3xxs_mv_aimg(const ggml_backend_opencl_context * backend_ctx);
int ggml_cl_iq3xxs_mv_gridimg(const ggml_backend_opencl_context * backend_ctx);
int ggml_cl_iq3xxs_mv_ldsgrid();
int ggml_cl_iq3xxs_mv_nsg();
int ggml_cl_iq3xxs_mv_r2();
int ggml_cl_iq3xxs_mv_signxor();
int ggml_cl_iq4xs_mv_abl();
int ggml_cl_iq4xs_mv_aimg(const ggml_backend_opencl_context * backend_ctx);
int ggml_cl_iq4xs_mv_cb();
int ggml_cl_iq4xs_mv_nsg();
int ggml_cl_iq4xs_mv_r2();
int ggml_cl_iq4xs_mv_r4();
int ggml_cl_mv_work2();
int ggml_cl_nsg_fit(ggml_backend_opencl_context * backend_ctx, cl_kernel k, int nsg, const char * what);
int ggml_cl_q2k_mv_nsg();
int ggml_cl_q2k_mv_r();
int ggml_cl_q3k_mv_nsg(const ggml_backend_opencl_context * backend_ctx);
int ggml_cl_q3k_mv_r(const ggml_backend_opencl_context * backend_ctx);
void ggml_cl_moe_zero_skipped_rows(ggml_backend_opencl_context * backend_ctx, const ggml_tensor * ids, const ggml_tensor * dst);
void ggml_cl_mul_mat_kq_kqv_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, bool is_kq);
