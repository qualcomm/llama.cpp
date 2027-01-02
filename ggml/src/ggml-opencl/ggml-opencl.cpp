#include "cl-common.h"
#include "ops.h"

#include <climits>

#if GGML_OPENCL_TARGET_VERSION >= 210 && !defined(_WIN32) && !defined(GGML_OPENCL_STATIC)
#include "libdl.h"
#endif

#ifdef GGML_OPENCL_USE_ADRENO_BIN_KERNELS
// directory of the module this code is in: the ggml-opencl library, or the executable in a static build
static fs::path ggml_opencl_module_dir() {
#ifdef _WIN32
    HMODULE module = nullptr;
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           (LPCWSTR) &ggml_opencl_module_dir, &module)) {
        wchar_t path[MAX_PATH];
        const DWORD len = GetModuleFileNameW(module, path, MAX_PATH);
        if (len > 0 && len < MAX_PATH) {
            return fs::path(path).parent_path();
        }
    }
#else
    Dl_info info;
    if (dladdr((void *) &ggml_opencl_module_dir, &info) && info.dli_fname && strchr(info.dli_fname, '/')) {
        return fs::path(info.dli_fname).parent_path();
    }
#endif // _WIN32
    return {};
}
#endif // GGML_OPENCL_USE_ADRENO_BIN_KERNELS

// Recording guard. A recording captures only the NDRange kernels enqueued on the recordable
// queue. Anything else an op does while it is being captured -- reading or writing a buffer
// from the host, a fill or copy, a wait, a kernel enqueued straight on the live queue -- runs
// immediately and out of order, or bakes per-call host data into the recording. The wrappers
// below note the first such call; the capture is then thrown away and the graph runs normally.
// Objects an op creates and releases per call (image views, sub-buffers, grown scratch) are
// fine as long as they outlive the recordings that use them:
//  - an object created and released within one capture belongs to that recording and is
//    released with it;
//  - any other object released while capturing, or released while a recording is alive and
//    existing since before the last capture began, may be used by a recording (a graph run
//    normally next to a cached recording may grow and free a scratch buffer the recording still
//    points at); it is released once no recording is left. This also keeps a released cl_mem
//    handle from being reused by a new buffer while recordings are matched by handle;
//  - an object created since the last capture began (the per-call views of a graph run
//    normally) cannot be in any recording and is released at once.
static bool                       g_cl_rec_capturing = false;
int                        g_cl_rec_live      = 0;         // recordings alive, all devices
static const char *               g_cl_rec_poison    = nullptr;   // first unrecordable call seen while capturing
static cl_command_queue           g_cl_rec_queue     = nullptr;
static std::vector<cl_mem>        g_cl_rec_kept;                  // deferred until no recording is left
static std::unordered_set<cl_mem> g_cl_rec_fresh;                 // created since the last capture ended
static std::unordered_set<cl_mem> g_cl_rec_cap_new;               // created during the current capture
static std::vector<cl_mem>        g_cl_rec_cap_kept;              // ... and released during it

static inline void ggml_cl_rec_note(const char * what) {
    if (g_cl_rec_capturing && g_cl_rec_poison == nullptr) {
        g_cl_rec_poison = what;
    }
}

static inline void ggml_cl_rec_note_q(cl_command_queue q, const char * what) {
    if (g_cl_rec_capturing && q != g_cl_rec_queue) {
        ggml_cl_rec_note(what);
    }
}

static inline cl_mem ggml_cl_rec_created(cl_mem m) {
    if (m != nullptr) {
        if (g_cl_rec_capturing) {
            g_cl_rec_cap_new.insert(m);
        } else if (g_cl_rec_live > 0) {
            g_cl_rec_fresh.insert(m);
        }
    }
    return m;
}

static inline cl_int ggml_cl_rec_release_mem(cl_mem m) {
    if (g_cl_rec_capturing) {
        if (g_cl_rec_cap_new.erase(m) != 0) {
            g_cl_rec_cap_kept.push_back(m);
        } else {
            g_cl_rec_kept.push_back(m);
        }
        return CL_SUCCESS;
    }
    if (g_cl_rec_live == 0 || g_cl_rec_fresh.erase(m) != 0) {
        return (clReleaseMemObject)(m);
    }
    g_cl_rec_kept.push_back(m);
    return CL_SUCCESS;
}

void ggml_cl_rec_release_list(std::vector<cl_mem> & v) {
    for (cl_mem m : v) {
        (clReleaseMemObject)(m);
    }
    v.clear();
}

// Do the deferred releases once no recording can refer to them.
void ggml_cl_rec_flush_kept() {
    if (g_cl_rec_capturing || g_cl_rec_live > 0) {
        return;
    }
    ggml_cl_rec_release_list(g_cl_rec_kept);
    g_cl_rec_fresh.clear();
}

#define clReleaseMemObject(m)        ggml_cl_rec_release_mem(m)
#define clCreateBuffer(...)          ggml_cl_rec_created((clCreateBuffer)(__VA_ARGS__))
#define clCreateSubBuffer(...)       ggml_cl_rec_created((clCreateSubBuffer)(__VA_ARGS__))
#define clCreateImage(...)           ggml_cl_rec_created((clCreateImage)(__VA_ARGS__))
#define clEnqueueReadBuffer(...)     (ggml_cl_rec_note("clEnqueueReadBuffer"), (clEnqueueReadBuffer)(__VA_ARGS__))
#define clEnqueueWriteBuffer(...)    (ggml_cl_rec_note("clEnqueueWriteBuffer"), (clEnqueueWriteBuffer)(__VA_ARGS__))
#define clEnqueueFillBuffer(...)     (ggml_cl_rec_note("clEnqueueFillBuffer"), (clEnqueueFillBuffer)(__VA_ARGS__))
#define clEnqueueCopyBuffer(...)     (ggml_cl_rec_note("clEnqueueCopyBuffer"), (clEnqueueCopyBuffer)(__VA_ARGS__))
#define clEnqueueCopyBufferToImage(...) (ggml_cl_rec_note("clEnqueueCopyBufferToImage"), (clEnqueueCopyBufferToImage)(__VA_ARGS__))
#define clFinish(...)                (ggml_cl_rec_note("clFinish"), (clFinish)(__VA_ARGS__))
#define clWaitForEvents(...)         (ggml_cl_rec_note("clWaitForEvents"), (clWaitForEvents)(__VA_ARGS__))
#define clEnqueueNDRangeKernel(q, ...) \
    (ggml_cl_rec_note_q((q), "clEnqueueNDRangeKernel on the live queue"), (clEnqueueNDRangeKernel)((q), __VA_ARGS__))

// An env flag is only "set" if it is present AND non-empty. A bare getenv() presence
// check treats VAR="" as set, so a shell that clears a flag by assigning an empty string
// (PowerShell's `$env:VAR = ""` does exactly that) leaves the flag silently ON -- which
// turns an A/B into two copies of the same arm.
bool ggml_cl_env_flag(const char * name) {
    const char * v = getenv(name);
    return v != nullptr && v[0] != '\0';
}

// Explicit "=0" test, for knobs that are default-ON and need an opt-out.
// ggml_cl_env_flag above treats any non-empty value as true, so it cannot
// express one.
bool ggml_cl_env_flag_zero(const char * name) {
    const char * v = getenv(name);
    return v != nullptr && v[0] == '0';
}

// rows per fiber of the q2_0 noshuffle GEMV (1, 2 or 4); the build and the dispatch read this
int ggml_cl_q2_0_gemv_rows() {
    static const int rows = [] {
        const char * e = getenv("GGML_OPENCL_Q20_ROWS");
        const int r = e ? atoi(e) : 2;
        return (r == 1 || r == 4) ? r : 2;
    }();
    return rows;
}

// gated_delta_net lane geometry. The build site and the dispatcher have to agree
// exactly -- they were two hand-kept copies of the same heuristic, which is not a
// safe place to add a tuning knob, so both now call these.
//
// LANES_PER_COLUMN: how many lanes cooperate on one column of the recurrent
// state. The 8-for-S_V>=128 rule came across from the Vulkan shader, where it is
// conditioned on subgroupClustered making a narrow reduce cheap. Every backend
// that was tuned against its own hardware gives a FULL warp/sub-group to one
// column instead -- CUDA and SYCL use min(warp_size, S_v) = 32, Metal one
// simdgroup. At 8 lanes on a 64-wide Adreno wave each state access touches eight
// disjoint 32-byte chunks, and the state is essentially this kernel's entire
// traffic (S_v*S_v*H_v floats read and written per token, ~0.5 FLOP/byte).
// Widening also divides ROWS_PER_LANE -- hence the s_shard/k_reg/q_reg/g_exp
// register footprint -- and multiplies the work-group count by the same factor.
// GGML_OPENCL_GDN_LANES_PER_COLUMN sweeps it without a rebuild; 0/unset keeps
// the default.
//
// Default for the multi-token kernel (tgpp=1) at S_V=128 when narrow_shard is
// set: 16, paired with COLS_PER_LANE_GROUP=2. Measured on Adreno X2-90 over lpc
// {8,16,32} x cpl {1,2,4}, 48 heads, K=8 snapshots: the per-lane state shard
// (cpl*ROWS_PER_LANE floats) is the lever -- every 16-float geometry is fast and
// every 32/64-float one is ~4x slower at n_tokens=2..8, so the inherited 8x4
// (64 floats) paid for its register footprint on both axes. 16x2 vs 8x4: a
// width-8 spec-decode verify 626 -> 202 us, n_tokens=1024 prefill 9894 -> 7828 us
// on X2-90; 2713 -> 566 us and 32-head prefill 199 -> 35 ms on Adreno 740. The
// single-token kernel keeps 8 (16 costs it 2.5%). narrow_shard is false where the
// 8x4 geometry still wins prefill (A6X) or is unmeasured (Intel); see
// ggml_backend_opencl_context::gdn_narrow_shard.
int ggml_opencl_gdn_lanes_per_column(int S_V, int sg_size, int cpl, int tgpp, bool narrow_shard) {
    static const int env = []{
        const char * e = getenv("GGML_OPENCL_GDN_LANES_PER_COLUMN");
        return (e && e[0]) ? atoi(e) : 0;
    }();

    // COLS_PER_WG = (sg_size / lpc) * cpl, and the dispatcher asserts
    // S_V % COLS_PER_WG == 0. The inherited rule satisfied that only by accident:
    // it takes min(S_V, sg_size) below S_V=128, which always leaves
    // COLS_PER_WG == cpl. Anything that picks a narrower lpc at a small S_V --
    // e.g. the 8 that S_V>=128 uses -- aborts the op, so validate here rather
    // than let the assert be the check.
    auto geometry_ok = [&](int lpc) {
        const int cols_per_wg = (sg_size / lpc) * cpl;
        return cols_per_wg > 0 && (S_V % cols_per_wg) == 0;
    };
    auto normalize = [&](int lpc) {
        // Power-of-two, divides both S_V and sg_size.
        while (lpc > 1 &&
               (((lpc & (lpc - 1)) != 0) || (S_V % lpc) != 0 || (sg_size % lpc) != 0)) {
            lpc >>= 1;
        }
        return lpc;
    };

    const int inherited = normalize(S_V >= 128 ? ((tgpp && narrow_shard) ? 16 : 8)
                                              : (S_V < sg_size ? S_V : sg_size));

    if (env <= 0) {
        return inherited;
    }

    int lpc = normalize(env < S_V ? env : S_V);
    // Widen until the work-group geometry is legal; a narrower lpc means MORE
    // columns per work-group, so widening is the direction that fixes it.
    while (!geometry_ok(lpc) && lpc < sg_size && lpc < S_V) {
        lpc <<= 1;
        lpc = normalize(lpc);
    }
    // A non-power-of-two cpl can leave nothing legal; keep the shipped geometry
    // rather than launching one the dispatcher will assert on.
    return geometry_ok(lpc) ? lpc : inherited;
}

// COLS_PER_LANE_GROUP: columns each lane group carries. 1 at decode; 2 for the
// multi-token kernel where narrow_shard holds (see ggml_opencl_gdn_lanes_per_column
// for the sweep -- the inherited 4 was an Adreno 750 register-budget choice that
// the X2-90 and 740 numbers do not support at any n_tokens), else the inherited 4.
// GGML_OPENCL_GDN_CPL_PP overrides the prompt value.
int ggml_opencl_gdn_cols_per_lane_group(int tgpp, bool narrow_shard) {
    static const int env = []{
        const char * e = getenv("GGML_OPENCL_GDN_CPL_PP");
        return (e && e[0]) ? atoi(e) : 0;
    }();
    if (tgpp == 0) {
        return 1;
    }
    if (env > 0) {
        return env;
    }
    return narrow_shard ? 2 : 4;
}

int adreno_gen_level(ADRENO_GPU_GEN gen) {
    switch (gen) {
        case ADRENO_GPU_GEN::A6X: return GEN_LEVEL_A6X;
        case ADRENO_GPU_GEN::A7X: return GEN_LEVEL_A7X;
        case ADRENO_GPU_GEN::X1E: return GEN_LEVEL_X1E;
        case ADRENO_GPU_GEN::A8X: return GEN_LEVEL_X2;   // same gen as X2E
        case ADRENO_GPU_GEN::X2E: return GEN_LEVEL_X2;
        default:                  return GEN_LEVEL_NONE; // ADRENO_UNKNOWN handled at init (optimistic)
    }
}

// Should the narrow cok+dp4a programs (q4_K / q6_K / q4_0, ne1 2..4) be BUILT at all?
// Default yes; GGML_OPENCL_COK_DP4A=0 skips the build as well as the dispatch, so opting
// out costs nothing at init either. The dispatch-side test is
// ggml_cl_cok_dp4a_narrow_on(), which additionally declines two compilers -- it lives
// further down because it needs the context.
bool ggml_cl_cok_dp4a_build_on() {
    static const char * const e = getenv("GGML_OPENCL_COK_DP4A");
    return !(e && *e && atoi(e) == 0);
}

#ifdef __linux__
#include <sched.h>
#endif

static ggml_backend_opencl_context * ggml_cl_init(ggml_backend_dev_t dev);
bool ggml_opencl_is_device_supported(ggml_backend_dev_t dev);

// Adreno 650 on Linux: keep only the biggest cores, and pin the blocking read too.
// Set before the first ggml_cl_fast_cores call.
static bool ggml_cl_pin_biggest = false;

#ifdef __linux__
// keep the queue's producer and consumer off a big.LITTLE CPU's little cores.
static bool ggml_cl_fast_cores(cpu_set_t * set) {
    struct fast_cores {
        cpu_set_t set;
        bool      ok;
    };

    static const fast_cores cached = [] {
        fast_cores res;
        CPU_ZERO(&res.set);

        long cap[CPU_SETSIZE] = {};
        int  n       = 0;
        long biggest = 0;

        for (int i = 0; i < CPU_SETSIZE; i++) {
            char path[128];
            snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpu_capacity", i);

            std::ifstream f(path);
            long v = 0;
            if (!f || !(f >> v) || v <= 0) {
                break;
            }

            cap[n++] = v;
            biggest  = std::max(biggest, v);
        }

        for (int i = 0; i < n; i++) {
            // an empirical ratio
            if (ggml_cl_pin_biggest ? cap[i] == biggest : 3*cap[i] >= 2*biggest) {
                CPU_SET(i, &res.set);
            }
        }

        // Nothing to gain unless some core was actually left out.
        res.ok = CPU_COUNT(&res.set) > 0 && CPU_COUNT(&res.set) < n;
        return res;
    }();

    if (!cached.ok) {
        return false;
    }

    *set = cached.set;
    return true;
}

static bool ggml_cl_pin_cores_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_OPENCL_PIN_DRIVER_CORES");
        return !env || atoi(env) != 0;
    }();
    return enabled;
}

static bool ggml_cl_pin_current(cpu_set_t * prev_out) {
    cpu_set_t fast;
    cpu_set_t prev;
    if (!ggml_cl_pin_cores_enabled() || !ggml_cl_fast_cores(&fast) ||
        sched_getaffinity(0, sizeof(prev), &prev) != 0) {
        return false;
    }

    cpu_set_t target;
    CPU_ZERO(&target);
    for (int i = 0; i < CPU_SETSIZE; i++) {
        if (CPU_ISSET(i, &fast) && CPU_ISSET(i, &prev)) {
            CPU_SET(i, &target);
        }
    }

    // Nothing left to run on, or the thread is already confined to exactly these cores.
    if (CPU_COUNT(&target) == 0 || CPU_EQUAL(&target, &prev)) {
        return false;
    }

    if (sched_setaffinity(0, sizeof(target), &target) != 0) {
        return false;
    }

    *prev_out = prev;
    return true;
}

// Restore the caller's affinity before other backends run.
struct ggml_cl_pin_self {
    cpu_set_t prev;
    bool      pinned = false;

    ggml_cl_pin_self(bool on = true) { pinned = on && ggml_cl_pin_current(&prev); }

    ~ggml_cl_pin_self() {
        if (pinned) {
            sched_setaffinity(0, sizeof(prev), &prev);
        }
    }
};

#else

// Non-trivial constructor, so the scoped local is not flagged by -Wunused-variable (an error under
// GGML_FATAL_WARNINGS).
struct ggml_cl_pin_self {
    ggml_cl_pin_self(bool on = true) { GGML_UNUSED(on); }
};

#endif // __linux__

// Look for available and suitable devices.
static std::vector<ggml_backend_device> ggml_opencl_probe_devices(ggml_backend_reg * reg) {
    std::vector<ggml_backend_device> found_devices;

    struct cl_device;
    struct cl_platform {
        cl_platform_id id;
        unsigned number;
        char name[128];
        char vendor[128];
        struct cl_device * devices;
        unsigned n_devices;
        struct cl_device * default_device;
    };

    struct cl_device {
        struct cl_platform * platform;
        cl_device_id id;
        unsigned number;
        cl_device_type type;
        char name[128];
        char version[128];
    };

    enum { NPLAT = 16, NDEV = 16 };

    struct cl_platform platforms[NPLAT];
    unsigned n_platforms = 0;
    struct cl_device devices[NDEV];
    unsigned n_devices = 0;
    struct cl_device * default_device = NULL;
    unsigned           default_platform_number = 0;

    cl_platform_id platform_ids[NPLAT];
    if (clGetPlatformIDs(NPLAT, platform_ids, &n_platforms) != CL_SUCCESS) {
        GGML_LOG_ERROR("ggml_opencl: platform IDs not available.\n");
        return found_devices;
    }

    for (unsigned i = 0; i < n_platforms; i++) {
        struct cl_platform * p = &platforms[i];
        p->number = i;
        p->id = platform_ids[i];
        CL_CHECK(clGetPlatformInfo(p->id, CL_PLATFORM_NAME, sizeof(p->name), &p->name, NULL));
        CL_CHECK(clGetPlatformInfo(p->id, CL_PLATFORM_VENDOR, sizeof(p->vendor), &p->vendor, NULL));

        cl_device_id device_ids[NDEV];
        cl_int clGetDeviceIDsError = clGetDeviceIDs(p->id, CL_DEVICE_TYPE_ALL, NDEV, device_ids, &p->n_devices);
        if (clGetDeviceIDsError == CL_DEVICE_NOT_FOUND) {
            p->n_devices = 0;
        } else {
            CL_CHECK(clGetDeviceIDsError);
        }
        p->devices = p->n_devices > 0 ? &devices[n_devices] : NULL;
        p->default_device = NULL;

        for (unsigned j = 0; j < p->n_devices; j++) {
            struct cl_device * d = &devices[n_devices];
            d->number = n_devices++;
            d->id = device_ids[j];
            d->platform = p;
            CL_CHECK(clGetDeviceInfo(d->id, CL_DEVICE_NAME, sizeof(d->name), &d->name, NULL));
            CL_CHECK(clGetDeviceInfo(d->id, CL_DEVICE_TYPE, sizeof(d->type), &d->type, NULL));
            CL_CHECK(clGetDeviceInfo(d->id, CL_DEVICE_VERSION, sizeof(d->version), &d->version, NULL));

            if (p->default_device == NULL && d->type == CL_DEVICE_TYPE_GPU) {
                p->default_device = d;
            }
        }

        if (default_device == NULL && p->default_device != NULL) {
            default_device          = p->default_device;
            default_platform_number = i;
        }
    }

    if (n_devices == 0) {
        GGML_LOG_ERROR("ggml_opencl: could find any OpenCL devices.\n");
        return found_devices;
    }

    char *      user_platform_string = getenv("GGML_OPENCL_PLATFORM");
    char *      user_device_string   = getenv("GGML_OPENCL_DEVICE");
    int         user_platform_number = -1;
    int         user_device_number   = -1;
    cl_device * candidate_devices    = nullptr;
    unsigned    n_candidate_devices  = 0;

    unsigned n;
    if (user_platform_string != NULL && sscanf(user_platform_string, " %u", &n) == 1 && n < n_platforms) {
        user_platform_number = (int)n;
    }
    if (user_device_string != NULL && sscanf(user_device_string, " %u", &n) == 1 && n < n_devices) {
        user_device_number = (int)n;
    }
    if (user_platform_number != -1 && user_device_number != -1) {
        cl_platform* platform = &platforms[user_platform_number];
        if ((unsigned)user_device_number >= platform->n_devices) {
            GGML_LOG_ERROR("ggml_opencl: invalid device number %d\n", user_device_number);
            exit(1);
        }
        default_device      = &platform->devices[user_device_number];
        candidate_devices   = platform->devices;
        n_candidate_devices = platform->n_devices;
    } else {
        // Choose a platform by matching a substring.
        if (user_platform_number == -1 && user_platform_string != NULL && user_platform_string[0] != 0) {
            for (unsigned i = 0; i < n_platforms; i++) {
                struct cl_platform * p = &platforms[i];
                if (strstr(p->name, user_platform_string) != NULL ||
                    strstr(p->vendor, user_platform_string) != NULL) {
                    user_platform_number = (int)i;
                    break;
                }
            }
            if (user_platform_number == -1) {
                GGML_LOG_ERROR("ggml_opencl: no platform matching '%s' was found.\n", user_platform_string);
                exit(1);
            }
        }

        int                  platform_idx = user_platform_number != -1 ? user_platform_number : default_platform_number;
        struct cl_platform * p            = &platforms[platform_idx];
        candidate_devices                 = p->devices;
        n_candidate_devices               = p->n_devices;
        default_device                    = p->default_device;
        if (n_candidate_devices == 0) {
            GGML_LOG_ERROR("ggml_opencl: selected platform '%s' does not have any devices.\n", p->name);
            exit(1);
        }

        if (user_device_number == -1 && user_device_string != NULL && user_device_string[0] != 0) {
            for (unsigned i = 0; i < n_candidate_devices; i++) {
                struct cl_device * d = &candidate_devices[i];
                if (strstr(d->name, user_device_string) != NULL) {
                    user_device_number = d->number;
                    break;
                }
            }
            if (user_device_number == -1) {
                GGML_LOG_ERROR("ggml_opencl: no device matching '%s' was found.\n", user_device_string);
                exit(1);
            }
        }
        if (user_device_number != -1) {
            candidate_devices   = &devices[user_device_number];
            n_candidate_devices = 1;
            default_device      = &candidate_devices[0];
        }

        GGML_ASSERT(n_candidate_devices > 0);

        if (default_device == NULL) {
            default_device = &candidate_devices[0];
        }
    }

    GGML_ASSERT(n_candidate_devices != 0 && candidate_devices);

    // Put the default device in front.
    for (unsigned i = 1; i < n_candidate_devices; i++) {
        if (&candidate_devices[i] == default_device) {
            std::swap(candidate_devices[0], candidate_devices[i]);
            default_device = &candidate_devices[0];
            break;
        }
    }

    GGML_LOG_INFO("ggml_opencl: selected platform: '%s'\n", default_device->platform->name);

    std::vector<cl_device_id> device_ids;
    for (auto dev = candidate_devices, dev_end = candidate_devices + n_candidate_devices; dev != dev_end; dev++) {
        device_ids.push_back(dev->id);
    }

    cl_int                err;
    cl_context            shared_context;

    // cl_qcom_perf_hint (not in the public headers). Requesting HIGH biases the
    // driver toward performance clocks over power — meaningful for agent loops
    // that fire many encodes back-to-back on a throttling mobile GPU. Added as a
    // context property only when the device advertises the extension (else
    // clCreateContext rejects the unknown property). Env override:
    // GGML_OPENCL_PERF_HINT = high|normal|low|off (default high when supported).
#ifndef CL_CONTEXT_PERF_HINT_QCOM
#define CL_CONTEXT_PERF_HINT_QCOM 0x40C2
#define CL_PERF_HINT_HIGH_QCOM    0x40C3
#define CL_PERF_HINT_NORMAL_QCOM  0x40C4
#define CL_PERF_HINT_LOW_QCOM     0x40C5
#endif
    std::vector<cl_context_properties> properties = {
        (cl_context_properties) CL_CONTEXT_PLATFORM, (cl_context_properties) default_device->platform->id
    };
    {
        size_t ext_size = 0;
        clGetDeviceInfo(default_device->id, CL_DEVICE_EXTENSIONS, 0, NULL, &ext_size);
        std::string exts(ext_size, '\0');
        if (ext_size) {
            clGetDeviceInfo(default_device->id, CL_DEVICE_EXTENSIONS, ext_size, &exts[0], NULL);
        }
        bool enable = exts.find("cl_qcom_perf_hint") != std::string::npos;
        cl_context_properties hint = CL_PERF_HINT_HIGH_QCOM;
        const char * ph = getenv("GGML_OPENCL_PERF_HINT");
        if (ph) {
            if (!strcmp(ph, "off") || !strcmp(ph, "0")) enable = false;
            else if (!strcmp(ph, "normal")) hint = CL_PERF_HINT_NORMAL_QCOM;
            else if (!strcmp(ph, "low"))    hint = CL_PERF_HINT_LOW_QCOM;
        }
        if (enable) {
            properties.push_back(CL_CONTEXT_PERF_HINT_QCOM);
            properties.push_back(hint);
            GGML_LOG_INFO("ggml_opencl: Qualcomm perf hint enabled (%s)\n",
                hint == CL_PERF_HINT_HIGH_QCOM ? "high" :
                hint == CL_PERF_HINT_NORMAL_QCOM ? "normal" : "low");
        }
    }
    properties.push_back(0);


#if defined(__linux__) && !defined(__ANDROID__)
    ggml_cl_pin_biggest = strstr(default_device->version, "Adreno(TM) 650") != NULL;
#endif

    {
        // Driver threads created here inherit the caller's affinity.
        ggml_cl_pin_self pin;
        CL_CHECK(
            (shared_context = clCreateContext(properties.data(), device_ids.size(), device_ids.data(), NULL, NULL, &err), err));
    }

    for (auto dev = candidate_devices, dev_end = candidate_devices + n_candidate_devices; dev != dev_end; dev++) {
        GGML_LOG_INFO("\nggml_opencl: device: '%s (%s)'\n", dev->name, dev->version);

        std::string description = dev->name;
        // Older devices don't include the version number, so let's append it ourselves if it's not there.
        if (description == "QUALCOMM Adreno(TM)") {
            description += ", ";
            description += dev->version;
        }

        auto dev_ctx = std::unique_ptr<ggml_backend_opencl_device_context>(new ggml_backend_opencl_device_context{
            /*.platform           =*/dev->platform->id,
            /*.platform_name      =*/dev->platform->name,
            /*.device             =*/dev->id,
            /*.device_name        =*/dev->name,
            /*.device_type        =*/dev->type,
            /*.device_version     =*/dev->version,
            /*.device_description =*/description,
            /*.backend_ctx        =*/nullptr,
            /*.buffer_type        =*/{},
            /*.context            =*/shared_context,
        });

        found_devices.push_back(ggml_backend_device{
            /* .iface   = */ ggml_backend_opencl_device_i,
            /* .reg     = */ reg,
            /* .context = */ dev_ctx.get(),
        });

        if (!ggml_opencl_is_device_supported(&found_devices.back())) {
            found_devices.pop_back();
            GGML_LOG_WARN("ggml_opencl: drop unsupported device '%s'.\n", dev->name);
            continue;
        }

        g_ggml_backend_opencl_dev_ctxs.push_back(std::move(dev_ctx));
    }

    if (found_devices.size()) {
        auto * dev_ctx = static_cast<ggml_backend_opencl_device_context *>(found_devices.front().context);
        GGML_LOG_INFO("ggml_opencl: default device: '%s (%s)'\n", dev_ctx->device_name.c_str(),
                      dev_ctx->device_version.c_str());

        if (dev_ctx->device_type != CL_DEVICE_TYPE_GPU) {
            GGML_LOG_WARN("ggml_opencl: warning, the default device is not a GPU: '%s'.\n",
                          dev_ctx->device_name.c_str());
        }
    }

    return found_devices;
}

static void ggml_opencl_print_backend_info(ggml_backend_opencl_device_context * dev_ctx) {
    GGML_ASSERT(dev_ctx);
    GGML_ASSERT(dev_ctx->backend_ctx);

    auto * backend_ctx = dev_ctx->backend_ctx;

    GGML_LOG_INFO("ggml_opencl: OpenCL device: %s\n",
        backend_ctx->device_name.c_str());
    GGML_LOG_INFO("ggml_opencl: OpenCL driver: %s\n",
        backend_ctx->driver_version.c_str());
    GGML_LOG_INFO("ggml_opencl: vector subgroup broadcast support: %s\n",
        backend_ctx->has_vector_subgroup_broadcast ? "true" : "false");
    GGML_LOG_INFO("ggml_opencl: subgroup shuffle support: %s\n",
        backend_ctx->has_subgroup_shuffle ? "true" : "false");
    GGML_LOG_INFO("ggml_opencl: device FP16 support: %s (denorm: %s)\n",
        backend_ctx->fp16_support ? "true" : "false",
        backend_ctx->half_denorm_support ? "true" : "false");
    GGML_LOG_INFO("ggml_opencl: integer dot product (dp4a) support: %s, compute units: %u\n",
        backend_ctx->has_integer_dot_product ? "true" : "false", backend_ctx->compute_units);
    GGML_LOG_INFO("ggml_opencl: gpu capability level: %d (x2-class paths: %s)\n",
        backend_ctx->gen_level, backend_ctx->adreno_x2_class() ? "on" : "off");
    GGML_LOG_INFO("ggml_opencl: fa c8 tuning: cluster=%d (0=kernel default), default_on=%s\n",
        backend_ctx->fa_c8_cluster, backend_ctx->fa_c8_default_on ? "true" : "false");
    GGML_LOG_INFO("ggml_opencl: mem base addr align: %zu\n",
        backend_ctx->alignment);
    GGML_LOG_INFO("ggml_opencl: global mem size: %zu MB\n",
        backend_ctx->global_mem_size/1024/1024);
    GGML_LOG_INFO("ggml_opencl: max mem alloc size: %zu MB\n",
        backend_ctx->max_alloc_size/1024/1024);
    GGML_LOG_INFO("ggml_opencl: on-chip global mem size: %zu KB\n",
        backend_ctx->gmem_size/1024);
    GGML_LOG_INFO("ggml_opencl: device max image buffer size (pixels): %zu\n",
        backend_ctx->image_max_buffer_size);
    GGML_LOG_INFO("ggml_opencl: device max image2d size: %zu x %zu\n",
        backend_ctx->image2d_max_width, backend_ctx->image2d_max_height);
    GGML_LOG_INFO("ggml_opencl: device max workgroup size: %zu\n",
        backend_ctx->max_workgroup_size);
    GGML_LOG_INFO("ggml_opencl: SVM coarse grain buffer support: %s\n",
        backend_ctx->svm_caps & CL_DEVICE_SVM_COARSE_GRAIN_BUFFER ? "true" : "false");
    GGML_LOG_INFO("ggml_opencl: SVM fine grain buffer support: %s\n",
        backend_ctx->svm_caps & CL_DEVICE_SVM_FINE_GRAIN_BUFFER ? "true" : "false");
    GGML_LOG_INFO("ggml_opencl: SVM fine grain system support: %s\n",
        backend_ctx->svm_caps & CL_DEVICE_SVM_FINE_GRAIN_SYSTEM ? "true" : "false");
    GGML_LOG_INFO("ggml_opencl: SVM atomics support: %s\n",
        backend_ctx->svm_caps & CL_DEVICE_SVM_ATOMICS ? "true" : "false");
    GGML_LOG_INFO("ggml_opencl: cl_qcom_subgroup_shuffle support: %s\n",
        backend_ctx->has_qcom_subgroup_shuffle ? "true" : "false");

    // Print out configurations
#ifdef GGML_OPENCL_SOA_Q
    GGML_LOG_INFO("ggml_opencl: flattening quantized weights representation as struct of arrays (GGML_OPENCL_SOA_Q)\n");
#endif // GGML_OPENCL_SOA_Q

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    GGML_LOG_INFO("ggml_opencl: using kernels optimized for Adreno (GGML_OPENCL_USE_ADRENO_KERNELS)\n");
    if (backend_ctx->adreno_xmem_gemm_enabled) {
        GGML_LOG_INFO("ggml_opencl: Adreno xmem F16xF32 GEMM enabled (temporary weight prepack)\n");
    }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

    if (backend_ctx->adreno_large_buffer_requested) {
        if (!backend_ctx->adreno_use_large_buffer) {
            GGML_LOG_INFO("ggml_opencl: Adreno large buffer requested but not supported by driver, will use regular buffer\n");
        } else {
            GGML_LOG_INFO("ggml_opencl: Adreno large buffer enabled\n");
        }
    }

    if (dev_ctx->opfilter) {
        // for information only, the actual regex object is created in ggml_opencl_is_device_supported
        GGML_LOG_INFO("ggml_opencl: opfilter regex = \"%s\"\n", dev_ctx->opfilter_str.c_str());
    }

#ifdef GGML_OPENCL_PROFILING
    GGML_LOG_INFO("ggml_opencl: OpenCL profiling enabled\n");
#endif
}

// check if device should be accepted
bool ggml_opencl_is_device_supported(ggml_backend_dev_t dev) {
    GGML_ASSERT(dev);
    GGML_ASSERT(dev->context);

    ggml_backend_opencl_device_context * dev_ctx = (ggml_backend_opencl_device_context *) dev->context;
    GGML_ASSERT(dev_ctx->platform);
    GGML_ASSERT(dev_ctx->device);

    if (strstr(dev_ctx->device_name.c_str(), "Adreno") ||
        strstr(dev_ctx->device_name.c_str(), "Qualcomm") ||
        strstr(dev_ctx->device_version.c_str(), "Adreno")) {
        dev_ctx->gpu_family = GPU_FAMILY::ADRENO;

        // Usually device version contains the detailed device name
        dev_ctx->adreno_gen = get_adreno_gpu_gen(dev_ctx->device_version.c_str());
        if (dev_ctx->adreno_gen == ADRENO_GPU_GEN::ADRENO_UNKNOWN) {
            dev_ctx->adreno_gen = get_adreno_gpu_gen(dev_ctx->device_name.c_str());
        }
    } else if (strstr(dev_ctx->device_name.c_str(), "Intel")) {
        dev_ctx->gpu_family = GPU_FAMILY::INTEL;
    } else {
        GGML_LOG_WARN("ggml_opencl: unsupported GPU '%s'.\n", dev_ctx->device_name.c_str());
        dev_ctx->gpu_family = GPU_FAMILY::UNKNOWN;
        return false;
    }

    ggml_cl_version platform_version = get_opencl_platform_version(dev_ctx->platform);

    // Check device OpenCL version, OpenCL 2.0 or above is required
    ggml_cl_version opencl_c_version = get_opencl_c_version(platform_version, dev_ctx->device);
    if (opencl_c_version.major < 2) {
        GGML_LOG_WARN("ggml_opencl: OpenCL 2.0 or above is required\n");
        return false;
    }

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    if (dev_ctx->gpu_family != GPU_FAMILY::ADRENO) {
        GGML_LOG_WARN("ggml_opencl: Adreno-specific kernels should not be enabled for non-Adreno GPUs; "
            "run on an Adreno GPU or recompile with CMake option `-DGGML_OPENCL_USE_ADRENO_KERNELS=OFF`\n");
        return false;
    }
#endif

    size_t ext_str_size;
    CL_CHECK(clGetDeviceInfo(dev_ctx->device, CL_DEVICE_EXTENSIONS, 0, NULL, &ext_str_size));

    std::vector<char> ext_buffer(ext_str_size + 1);
    CL_CHECK(clGetDeviceInfo(dev_ctx->device, CL_DEVICE_EXTENSIONS, ext_str_size, ext_buffer.data(), NULL));
    ext_buffer[ext_str_size] = '\0';

    // Check if ext_buffer contains cl_khr_fp16
    bool fp16_support = strstr(ext_buffer.data(), "cl_khr_fp16") != NULL;
    if (!fp16_support) {
        GGML_LOG_WARN("ggml_opencl: device does not support FP16\n");
        return false;
    }

    // If OpenCL 3.0 is supported, then check for cl_khr_subgroups, which becomes
    // optional in OpenCL 3.0 (cl_khr_subgroup is mandatory in OpenCL 2.x)
    if (opencl_c_version.major == 3 && strstr(ext_buffer.data(), "cl_khr_subgroups") == NULL &&
        strstr(ext_buffer.data(), "cl_intel_subgroups") == NULL) {
        GGML_LOG_WARN("ggml_opencl: device does not support subgroups (cl_khr_subgroups or cl_intel_subgroups) "
            "(note that subgroups is an optional feature in OpenCL 3.0)\n");
        return false;
    }

    clGetDeviceInfo(dev_ctx->device, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(size_t), &dev_ctx->global_mem_size, NULL);

    cl_uint base_align_in_bits = 0;
    cl_int err = clGetDeviceInfo(dev_ctx->device, CL_DEVICE_MEM_BASE_ADDR_ALIGN, sizeof(cl_uint), &base_align_in_bits, NULL);
    if (err != CL_SUCCESS || base_align_in_bits == 0 || base_align_in_bits % 8u != 0) {
        GGML_LOG_WARN("ggml_opencl: invalid device memory base address alignment (err=%d, bits=%u)\n",
            err, base_align_in_bits);
        return false;
    }
    dev_ctx->alignment = base_align_in_bits / 8u;

    cl_ulong max_alloc_size = 0;
    err = clGetDeviceInfo(dev_ctx->device, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(cl_ulong), &max_alloc_size, NULL);
    if (err != CL_SUCCESS || max_alloc_size == 0) {
        GGML_LOG_WARN("ggml_opencl: invalid device max mem alloc size (err=%d, size=%llu)\n",
            err, (unsigned long long) max_alloc_size);
        return false;
    }
    dev_ctx->max_alloc_size = (size_t) std::min<cl_ulong>(max_alloc_size, std::numeric_limits<size_t>::max());

    const char * str_opfilter = getenv("GGML_OPENCL_OPFILTER");
    if (str_opfilter) {
        dev_ctx->opfilter_str = str_opfilter;
        dev_ctx->opfilter = new std::regex(str_opfilter, std::regex_constants::icase);
    }

    return true;
}

// Runtime dp4a (cl_khr_integer_dot_product) availability, mirrored to file scope so the
// backend_ctx-less use_q*k_tiled helpers can gate the int-dot-only tiled kernels. Some
// Adreno compilers #define the extension macro even when the runtime does not implement
// the builtin (e.g. Adreno 642L / E031.38), so gate on this, not on a kernel #ifdef.
// Set in ggml_cl_init.
static bool g_ggml_cl_has_int_dot = false;

// Compile-option prefix shared by every program this backend builds.
//
// Built in its own function because it is needed before load_cl_kernels() runs:
// the lazily-compiled flash_attn programs are built from supports_op (the DK=512
// probe), and load_cl_kernels() only runs on the first buffer allocation. When
// the probe wins that race the prefix is empty, the build loses -cl-std, and
// every subgroup builtin in the kernel is rejected as unsupported.
// Does this compiler actually ACCEPT a build option? Advertising an extension is not the same
// as being able to build for it: the Adreno 850 (E17.51) reports cl_qcom_large_buffer and then
// rejects -qcom-enable-large-buffer with "invalid option", which fails EVERY kernel build and
// takes the process down. Build a trivial program once and ask.
static bool ggml_opencl_compiler_accepts(ggml_backend_opencl_context *backend_ctx, const char * opt) {
    const char * src = "__kernel void ggml_cl_probe(void) {}\n";
    cl_int err = CL_SUCCESS;
    cl_program p = clCreateProgramWithSource(backend_ctx->context, 1, &src, NULL, &err);
    if (err != CL_SUCCESS || p == NULL) {
        return false;
    }
    err = clBuildProgram(p, 0, NULL, opt, NULL, NULL);
    clReleaseProgram(p);
    return err == CL_SUCCESS;
}

// Stop the OpenMP runtime's idle worker threads from spin-waiting.
//
// ggml-cpu is (usually) built against libomp, whose workers spin for KMP_BLOCKTIME after
// every parallel region before they sleep -- 200 ms by default, i.e. effectively forever
// between tokens. Even with the graph fully offloaded the CPU backend still runs an op or
// two per token, so every worker spins continuously, saturates the CPU, and starves the
// GPU driver's command-submission thread. The GPU then goes idle waiting for work while
// clEnqueueNDRangeKernel BLOCKS in the caller: on the Adreno 850 it blocked for a mean of
// 440 us per dispatch and the GPU sat idle ~84% of decode. Dropping the blocktime lets the
// workers sleep and hands that CPU back to the driver.
//
// Measured on the Adreno 850 (Qwen3-4B-Q4_0, -fa 0, interleaved A/B/B/A): tg32 3.96 ->
// 6.59 t/s (+66.5%), prefill unaffected (pp512 349.0 -> 343.7, inside this device's
// run-to-run wander).
//
// It is only demonstrated to help where the driver is actually starved, so it is not applied
// everywhere. On a device that is NOT starved there is nothing to win back, and the CPU ops
// the graph still runs each token pay a futex wake instead of landing on a hot spinning
// thread. On the Adreno 840 that predicted cost did not actually materialize -- an
// interleaved A/B/B/A at a stable clock came out NEUTRAL (tg32 17.43/17.54 with the default,
// 17.44/17.48 with the workers asleep: no difference outside noise) -- so there is no
// evidence it hurts either. Absent a measured win on any driver but one, default it on only
// for the driver where the starvation was measured: art.api37, which reports the E17.xx
// compiler. Match the parsed E17 type directly (a deliberately separate test from the E17
// workaround predicates, which can be lifted by env override -- this is a perf default, not
// a workaround, and must not silently expire with them), and keep major < 0 so a future
// driver the version parser cannot classify yet is treated like the starved one until it
// is measured.
//
// GGML_OPENCL_KMP_BLOCKTIME=<ms> overrides the gate and applies that value on ANY device --
// which is how the numbers above were taken, and how to try it on a device you suspect is
// starved. Negative leaves the runtime's setting alone.
//
// Resolved dynamically, so this is a no-op when the process is not linked against libomp
// (MSVC's vcomp, GOMP, or no OpenMP at all) -- there is no build-time dependency on the
// OpenMP runtime.
static void ggml_cl_quiesce_omp_threads(ggml_backend_opencl_context * backend_ctx) {
    int blocktime_ms = 0;

    if (const char * env = getenv("GGML_OPENCL_KMP_BLOCKTIME")) {
        blocktime_ms = atoi(env);
        if (blocktime_ms < 0) {
            return;
        }
    } else if (!(backend_ctx->gpu_family == ADRENO &&
                 (backend_ctx->adreno_cl_compiler_version.type == ADRENO_CL_COMPILER_TYPE::E17 ||
                  backend_ctx->adreno_cl_compiler_version.major < 0))) {
        return;
    }

#ifndef _WIN32
    typedef void (*kmp_set_blocktime_t)(int);
    kmp_set_blocktime_t set_blocktime =
        (kmp_set_blocktime_t) dlsym(RTLD_DEFAULT, "kmp_set_blocktime");
    if (set_blocktime) {
        set_blocktime(blocktime_ms);
        GGML_LOG_INFO("ggml_opencl: OpenMP blocktime set to %d ms "
                      "(idle CPU threads would otherwise spin and starve GPU submission)\n",
                      blocktime_ms);
    }
#else
    GGML_UNUSED(blocktime_ms);
#endif
}

// Initialize device if it is supported (returns nullptr if it is not).
static ggml_backend_opencl_context * ggml_cl_init(ggml_backend_dev_t dev) {
    GGML_ASSERT(dev);
    GGML_ASSERT(dev->context);

    ggml_backend_opencl_device_context * dev_ctx = (ggml_backend_opencl_device_context *) dev->context;
    GGML_ASSERT(dev_ctx->platform);
    GGML_ASSERT(dev_ctx->device);

    if (dev_ctx->backend_ctx) {
        return dev_ctx->backend_ctx;
    }

    auto backend_ctx        = std::make_unique<ggml_backend_opencl_context>();
    backend_ctx->device     = dev_ctx->device;
    backend_ctx->gpu_family = GPU_FAMILY::UNKNOWN;

    // ref_count get increased in ggml_backend_opencl_device_init
    // This function is also used to retrieve backend context, so we don't want
    // to increase ref_count for each call. We only want to increase ref_count
    // when the associated device is initialized
    backend_ctx->ref_count  = 0;

    backend_ctx->gpu_family = dev_ctx->gpu_family;
    backend_ctx->adreno_gen = dev_ctx->adreno_gen;
    if (backend_ctx->gpu_family == GPU_FAMILY::ADRENO) {
        // A6X keeps the BM=64 tile for DK=128 as well: prefill runs the tile there, and the lmem
        // tile needs BLOCK_M to be a multiple of 32
        ggml_cl_init_fa_dims_table(backend_ctx->adreno_gen == ADRENO_GPU_GEN::X1E ||
                                   backend_ctx->adreno_gen == ADRENO_GPU_GEN::A6X);

        // Use wave size of 64 for all Adreno GPUs.
        backend_ctx->adreno_wave_size = 64;
    }

    // Populate backend device name
    backend_ctx->device_name = dev_ctx->device_name;

    // A local ref of cl_device_id for convenience
    cl_device_id device = backend_ctx->device;

    // Initialise the on-disk program-binary cache (opt-in via
    // GGML_OPENCL_KERNEL_CACHE_DIR; a no-op when unset). Must precede any
    // build_program_from_source_ex call (load_cl_kernels + lazy FA).
    g_cl_program_cache = cl_program_cache_init(device);

    ggml_cl_version platform_version = get_opencl_platform_version(dev_ctx->platform);
    ggml_cl_version opencl_c_version = get_opencl_c_version(platform_version, device);

    backend_ctx->platform_version = platform_version;
    backend_ctx->opencl_c_version = opencl_c_version;

    // Check driver version
    size_t driver_version_str_size;
    CL_CHECK(clGetDeviceInfo(device, CL_DRIVER_VERSION, 0, NULL, &driver_version_str_size));
    std::vector<char> driver_version(driver_version_str_size + 1);
    CL_CHECK(clGetDeviceInfo(device, CL_DRIVER_VERSION, driver_version_str_size, driver_version.data(), NULL));
    driver_version[driver_version_str_size] = '\0';
    backend_ctx->driver_version = driver_version.data();

    backend_ctx->adreno_cl_compiler_version = get_adreno_cl_compiler_version(driver_version.data());
    // Later Adreno 850 (art) drivers report the compiler as a changelist ("build: 900.0
    // Compiler 7327125/3") rather than "E17.51.xx", which leaves the version unparsed and
    // every E17 workaround off: the head-size-256 flash-attention programs then fail to
    // build and decode aborts on the missing kernel. It is the same compiler family, so
    // treat an unparsed 850 as E17.
    if (backend_ctx->gpu_family == GPU_FAMILY::ADRENO && backend_ctx->adreno_cl_compiler_version.major < 0 &&
        strstr(backend_ctx->device_name.c_str(), "850")) {
        backend_ctx->adreno_cl_compiler_version = { ADRENO_CL_COMPILER_TYPE::E17, -1, -1, -1 };
    }

    ggml_cl_quiesce_omp_threads(backend_ctx.get());

    // The Adreno 642L's compiler (E031.38.01) miscompiles a program in which any kernel is
    // defined AFTER a kernel that calls a subgroup builtin (sub_group_reduce_*, _scan_*,
    // _shuffle_*): the build returns CL_OUT_OF_HOST_MEMORY, or segfaults outright in the
    // larger files. A subgroup-using kernel that is LAST in its program is fine, and so is a
    // program with no subgroup builtins at all, at any size -- cvt.cl holds 66 kernels and
    // builds. So this is not a limit on how many kernels a program may hold; it is per-kernel
    // state the compiler emits for subgroup lowering and then fails to carry across the next
    // kernel in the same program.
    //
    // Reordering each file so its subgroup kernel comes last would satisfy the compiler, but
    // it only works while there is at most ONE such kernel per file and it silently breaks the
    // day someone appends a kernel below it. One program per kernel removes the ordering
    // constraint entirely, which is why it is done that way. Same version boundary the
    // mul_mv_q4_0_f32_1d_8x_flat skip below already uses.
    backend_ctx->split_kernel_programs =
        backend_ctx->gpu_family == GPU_FAMILY::ADRENO &&
        backend_ctx->adreno_cl_compiler_version.major >= 0 &&
        backend_ctx->adreno_cl_compiler_version.type != DX &&
        !backend_ctx->adreno_cl_compiler_version.newer_than_or_same(E031, 38, 11, 0);

    // Without an override the split path is reachable only on the few devices whose
    // compiler needs it, so a wrong GGML_CL_ONLY index -- which surfaces as -46 at
    // clCreateKernel, and only there -- can be found only on hardware almost nobody has.
    // Forcing it lets any device build every per-kernel program and check that each index
    // still agrees with the guard in the .cl source. It changes nothing in a normal run.
    if (const char * e = getenv("GGML_OPENCL_SPLIT_PROGRAMS")) {
        if (e[0] != '\0') {
            backend_ctx->split_kernel_programs = (atoi(e) != 0);
            GGML_LOG_INFO("ggml_opencl: split_kernel_programs forced %s by "
                          "GGML_OPENCL_SPLIT_PROGRAMS\n",
                          backend_ctx->split_kernel_programs ? "on" : "off");
        }
    }

    backend_ctx->has_vector_subgroup_broadcast =
        (backend_ctx->adreno_cl_compiler_version.type == E031 && backend_ctx->adreno_cl_compiler_version.major >= 47) ||
        (backend_ctx->adreno_cl_compiler_version.type == DX   && backend_ctx->adreno_cl_compiler_version.major >= 17) ||
        (backend_ctx->adreno_cl_compiler_version.type == E17);

    // The q6_K flat mul_mat miscompile is a defect of the older E031 compilers, not a
    // property of any GPU generation: it reproduces on E031.38 (Adreno 642L) and E031.41
    // (Adreno 740) and is fixed by E031.45 (Adreno 619). Gate on the compiler so parts
    // that do not need the workarounds do not pay for them. The explicit type check is
    // required: newer_than_or_same() is false for every non-E031 compiler, so negating it
    // alone would enable the workarounds on E17/DX.
    backend_ctx->q6_k_flat_old_compiler =
        backend_ctx->adreno_cl_compiler_version.type == E031 &&
        !backend_ctx->adreno_cl_compiler_version.newer_than_or_same(E031, 45, 0, 0);

    size_t ext_str_size;
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_EXTENSIONS, 0, NULL, &ext_str_size));
    std::vector<char> ext_buffer(ext_str_size + 1);
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_EXTENSIONS, ext_str_size, ext_buffer.data(), NULL));
    ext_buffer[ext_str_size] = '\0'; // ensure it is null terminated

    // check support for qcom_subgroup_shuffle
    if (strstr(ext_buffer.data(), "cl_qcom_subgroup_shuffle") != NULL) {
        backend_ctx->has_qcom_subgroup_shuffle = true;
    }

    // Check if ext_buffer contains cl_khr_fp16
    backend_ctx->fp16_support = strstr(ext_buffer.data(), "cl_khr_fp16") != NULL;

    // dp4a capability, feature-detected so new same-class devices pick up the
    // dp4a paths without a per-name gate
    backend_ctx->has_integer_dot_product = strstr(ext_buffer.data(), "cl_khr_integer_dot_product") != NULL;

    // f16 denormal support, feature-detected. The A7X (Adreno 740) reports no
    // CL_FP_DENORM in its half config and flushes f16 denormals to zero on store,
    // which diverges from a denorm-preserving reference on any kernel writing f16.
    {
        cl_device_fp_config half_cfg = 0;
        if (backend_ctx->fp16_support &&
            clGetDeviceInfo(device, 0x1033 /*CL_DEVICE_HALF_FP_CONFIG*/, sizeof(half_cfg), &half_cfg, NULL) == CL_SUCCESS) {
            backend_ctx->half_denorm_support = (half_cfg & CL_FP_DENORM) != 0;
        }
    }

    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cl_uint), &backend_ctx->compute_units, NULL));

    // Ordered capability level (Phase 3 of the capability/scale gating model).
    // Forward-facing gates compare gen_level with >= so a newer chip inherits
    // every path a same-or-older gen enabled. Unknown Adreno -> optimistic:
    // assume the highest known gen (the motivating case, the Adreno 840, was a
    // NEW same-or-newer chip stranded at zero opts, not a resurrected old one),
    // but still feature-gated (dp4a paths also require the extension) and
    // dialable back for bring-up on a genuinely older unknown part.
    //   GGML_OPENCL_GEN_LEVEL=<n>  (e.g. 81 to cap an unknown chip at X1-class)
    if (backend_ctx->gpu_family == GPU_FAMILY::ADRENO) {
        int lvl = adreno_gen_level(backend_ctx->adreno_gen);
        if (backend_ctx->adreno_gen == ADRENO_GPU_GEN::ADRENO_UNKNOWN) {
            lvl = GEN_LEVEL_MAX_KNOWN;
            GGML_LOG_WARN("ggml_opencl: unrecognized Adreno '%s'; assuming it is newer than "
                          "anything known and using capability level %d. If this is an OLDER "
                          "part, pin it with GGML_OPENCL_GEN_LEVEL (e.g. %d) and add it to "
                          "get_adreno_gpu_gen().\n",
                          backend_ctx->device_name.c_str(), lvl, GEN_LEVEL_A6X);
        }
        if (const char * env = getenv("GGML_OPENCL_GEN_LEVEL")) {
            if (env[0]) lvl = atoi(env);
        }
        backend_ctx->gen_level = lvl;
    }

    // Derived FA c8 tuning (see the field comments on the context struct):
    // cluster width follows the compiler class, default-on follows the gen
    // level (>= X1: X1E, A8X/840, X2E and newer — all device-validated or
    // optimistic-forward).
    {
        const char * env = getenv("GGML_OPENCL_FA_CL_C");
        const int v = (env && env[0]) ? atoi(env) : 0;
        const bool env_set = (v == 8 || v == 16 || v == 32);  // else unset/invalid -> derived
        // Base width 16 for every gen that runs c8 by default (>= X1E): X2-class
        // needs it to avoid the o_acc spill; X1E doesn't spill but measures C=16
        // as a +28-30% DK128-GQA4 decode win anyway (see the field comment).
        const int base = env_set ? v
            : (backend_ctx->gpu_family == GPU_FAMILY::ADRENO &&
               backend_ctx->gen_level >= GEN_LEVEL_X1E ? 16 : 0);
        backend_ctx->fa_c8_cluster = base;
        // f16 GQA4-dense wants a wider cluster on the 12-CU A8X (see the field
        // comment). Env override wins uniformly.
        backend_ctx->fa_c8_cluster_f16 = env_set ? v
            : (backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X ? 32 : base);
    }
    backend_ctx->fa_c8_default_on = backend_ctx->gpu_family == GPU_FAMILY::ADRENO &&
                                    backend_ctx->gen_level >= GEN_LEVEL_X1E;

    // check Adreno large buffer support
    backend_ctx->adreno_has_large_buffer = strstr(ext_buffer.data(), "cl_qcom_large_buffer") != NULL;

    // check recordable-queue support (cl_qcom_recordable_queues). Opt-in via
    // GGML_OPENCL_RECORDABLE_QUEUE=1 — it records the decode dispatch sequence
    // once and replays it in one driver call, cutting per-dispatch CPU overhead.
    // Cannot coexist with profiling (the recordable queue forbids
    // CL_QUEUE_PROFILING_ENABLE), so it is force-disabled in profiling builds.
    if (const char * env = getenv("GGML_OPENCL_FUSE_ROPE_SET_ROWS")) {
        backend_ctx->fuse_rope_set_rows = atoi(env) != 0;
    }
    if (const char * env = getenv("GGML_OPENCL_FUSE_RMS_ROPE")) {
        backend_ctx->fuse_rms_rope = atoi(env) != 0;
    }
    if (const char * env = getenv("GGML_OPENCL_FUSE_ROPE_2D")) {
        backend_ctx->fuse_rope_2d = atoi(env) != 0;
    }
    if (const char * env = getenv("GGML_OPENCL_FUSE_GDN_CACHE")) {
        backend_ctx->fuse_gdn_cache = atoi(env) != 0;
    }
    if (const char * env = getenv("GGML_OPENCL_FUSE_QKV_ROPE")) {
        backend_ctx->fuse_qkv_rope = atoi(env) != 0;
    }
    if (const char * env = getenv("GGML_OPENCL_FUSE_GDN_STATE")) {
        backend_ctx->fuse_gdn_state = atoi(env) != 0;
    }
    if (const char * env = getenv("GGML_OPENCL_FUSE_CLAMP")) {
        backend_ctx->fuse_clamp = atoi(env) != 0;
    }
    if (const char * env = getenv("GGML_OPENCL_FUSE_FA_CAST")) {
        backend_ctx->fuse_fa_cast = atoi(env) != 0;
    }
    if (const char * env = getenv("GGML_OPENCL_FUSE_GLU_Q8_ACT")) {
        backend_ctx->fuse_glu_q8_act = atoi(env) != 0;
    }
    if (const char * env = getenv("GGML_OPENCL_FUSE_GELU_Q8_ACT")) {
        backend_ctx->fuse_gelu_q8_act = atoi(env) != 0;
    }
    if (const char * env = getenv("GGML_OPENCL_SHARE_Q8_ACT")) {
        backend_ctx->share_q8_act = atoi(env) != 0;
    }
    if (const char * env = getenv("GGML_OPENCL_FUSE_CPY_SLOTS")) {
        backend_ctx->fuse_cpy_slots = atoi(env) != 0;
    }
    if (const char * env = getenv("GGML_OPENCL_FUSE_MM_GELU")) {
        backend_ctx->fuse_mm_gelu = atoi(env) != 0;
    }
    if (const char * env = getenv("GGML_OPENCL_FUSE_MM_GLU")) {
        backend_ctx->fuse_mm_glu = atoi(env) != 0;
    }
    if (const char * env = getenv("GGML_OPENCL_FUSE_ADD_NORM")) {
        backend_ctx->fuse_add_norm = atoi(env) != 0;
    }
    if (const char * env = getenv("GGML_OPENCL_FUSE_RMS_ROPE_SET_ROWS")) {
        backend_ctx->fuse_rms_rope_set_rows = atoi(env) != 0;
    }
    if (const char * env = getenv("GGML_OPENCL_FUSE_UNARY_MUL")) {
        backend_ctx->fuse_unary_mul = atoi(env) != 0;
    }
    if (const char * env = getenv("GGML_OPENCL_F16_MROW")) {
        backend_ctx->f16_mrow = atoi(env) != 0;
    }
    if (const char * env = getenv("GGML_OPENCL_F16_MROW_RPT")) {
        int v = atoi(env);
        // 1/2/4 = half4 register blocking; 8 = half8(1 row); 16 = half8(2 rows)
        backend_ctx->f16_mrow_rpt = (v == 2 || v == 4 || v == 8 || v == 16) ? v : 1;
    }
    if (const char * env = getenv("GGML_OPENCL_FUSE_MOE_GLU")) {
        backend_ctx->fuse_moe_glu = atoi(env) != 0;
    }
    if (const char * env = getenv("GGML_OPENCL_FUSE_MOE_GLU_MXFP4")) {
        backend_ctx->fuse_moe_glu_mxfp4 = atoi(env) != 0;
    }
    backend_ctx->fuse_moe_glu2 = backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E ||
                                 backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X;
    if (const char * env = getenv("GGML_OPENCL_FUSE_MOE_GLU2")) {
        backend_ctx->fuse_moe_glu2 = atoi(env) != 0;
    }
    if (const char * env = getenv("GGML_OPENCL_FUSE_MOE_BIAS_GLU")) {
        backend_ctx->fuse_moe_bias_glu = atoi(env) != 0;
    }
    if (const char * env = getenv("GGML_OPENCL_FUSE_MOE_BIAS_COMBINE")) {
        backend_ctx->fuse_moe_bias_combine = atoi(env) != 0;
    }
    if (const char * env = getenv("GGML_OPENCL_FUSE_MOE_COMBINE")) {
        backend_ctx->fuse_moe_combine = atoi(env) != 0;
    }
    if (const char * env = getenv("GGML_OPENCL_FUSE_TOPK_MOE")) {
        backend_ctx->fuse_topk_moe = atoi(env) != 0;
    }    if (const char * env = getenv("GGML_OPENCL_FUSE_TOPK_MOE_EARLY")) {
        backend_ctx->fuse_topk_moe_early = atoi(env) != 0;
    }
    if (const char * env = getenv("GGML_OPENCL_MOE_RAGGED")) {
        backend_ctx->moe_gemm_ragged = atoi(env) != 0;
    }

    backend_ctx->rec_supported = strstr(ext_buffer.data(), "cl_qcom_recordable_queues") != NULL;
#ifndef GGML_OPENCL_PROFILING
    {
        // On by default on the Adreno 840 only: its decode is bound by the per-kernel host submit
        // (5.8 us per kernel with the threads pinned, 35 us when the CPU idles at low clocks, against
        // ~3 us of GPU time), and replaying the recorded graph removes it: decode +40% on
        // Qwen3.5-0.8B and +21% on granite-3b-a800m (larger models are GPU-bound and flat). The X2-90
        // (-15%) and the 850 (-24%) lose, so they stay off. GGML_OPENCL_RECORDABLE_QUEUE=1 / =0 forces it
        // either way.
        const char * e = getenv("GGML_OPENCL_RECORDABLE_QUEUE");
        const bool def_on = strstr(backend_ctx->device_name.c_str(), "840") != nullptr;
        backend_ctx->rec_enabled = backend_ctx->rec_supported && (e ? e[0] == '1' : def_on);
    }
#endif

    // cooperative matrix (Adreno 850): decides FLASH_ATTN_EXT support before the kernels are built
    {
        const char * e = getenv("GGML_OPENCL_FA_COOPMAT");
        backend_ctx->fa_coopmat_possible =
            strstr(ext_buffer.data(), "cl_qcom_kernel_cooperative_matrix") != NULL &&
            strstr(backend_ctx->device_name.c_str(), "850") != NULL && !(e && e[0] == '0');
        const char * ec = getenv("GGML_OPENCL_COOPMAT");
        // the conditions load_cl_kernels_coopmat builds the coopmat GEMMs under
        backend_ctx->adreno_850 = backend_ctx->gpu_family == GPU_FAMILY::ADRENO &&
            strstr(backend_ctx->device_name.c_str(), "850") != NULL;
        backend_ctx->coopmat_possible =
            backend_ctx->gpu_family == GPU_FAMILY::ADRENO &&
            strstr(ext_buffer.data(), "cl_qcom_kernel_cooperative_matrix") != NULL &&
            strstr(backend_ctx->device_name.c_str(), "850") != NULL &&
            !(ec != nullptr && ec[0] != '\0' && atoi(ec) == 0);
        GGML_LOG_INFO("ggml_opencl: cl_qcom_kernel_cooperative_matrix %s, coopmat FA %s\n",
            strstr(ext_buffer.data(), "cl_qcom_kernel_cooperative_matrix") ? "present" : "absent",
            backend_ctx->fa_coopmat_possible ? "on" : "off");
    }

    // on-chip global memory
    if (strstr(ext_buffer.data(), "cl_qcom_onchip_global_memory") != NULL) {
        CL_CHECK(clGetDeviceInfo(device, 0x41A4 /* CL_DEVICE_ONCHIP_GLOBAL_MEM_SIZE_QCOM */, sizeof(size_t), &backend_ctx->gmem_size, NULL));
    }

    // subgroup shuffle support (N_SPLIT>1 FA kernel)
    backend_ctx->has_qcom_subgroup_shuffle = strstr(ext_buffer.data(), "cl_qcom_subgroup_shuffle") != NULL;
    backend_ctx->has_khr_subgroup_shuffle = strstr(ext_buffer.data(), "cl_khr_subgroup_shuffle") != NULL;
    backend_ctx->has_subgroup_shuffle = backend_ctx->has_khr_subgroup_shuffle || backend_ctx->has_qcom_subgroup_shuffle;

    // Pre-38.11 E031 compilers mis-lower the subgroup arithmetic builtins (see the
    // GGML_CL_SG_ARITH_COMPAT_PREAMBLE comment). Same version gate the
    // mul_mv_q4_0_f32_1d_*x_flat skips already use. Needs the qcom shuffle
    // extension, since the replacement reductions are built out of it.
    g_cl_sg_arith_compat =
        backend_ctx->gpu_family == ADRENO &&
        backend_ctx->has_qcom_subgroup_shuffle &&
        !backend_ctx->adreno_cl_compiler_version.newer_than_or_same(E031, 38, 11, 0) &&
        backend_ctx->adreno_cl_compiler_version.type != E17 &&
        backend_ctx->adreno_cl_compiler_version.type != DX;
    if (const char * e = getenv("GGML_OPENCL_SG_ARITH_COMPAT")) {
        g_cl_sg_arith_compat = (e[0] != '0');
    }
    if (g_cl_sg_arith_compat) {
        GGML_LOG_INFO("ggml_opencl: subgroup arithmetic builtins are unreliable on this "
                      "compiler; substituting shuffle-based reductions\n");
    }

    // 4x8-packed integer dot product (dp4a), used by the int8 prefill GEMM kernels. Those
    // kernels call dot_acc_sat_4x8packed_ss_int unconditionally, so on a device that does
    // not declare it the program fails to build -- and since the build is fatal, the whole
    // backend fails to initialize. Skip those programs there instead (see load_cl_kernels).
    //
    // Only the KHR name is accepted, and that is not a conservatism -- there is nothing
    // else to accept. Two separate reasons, both checked rather than assumed:
    //
    // 1. cl_qcom_dot_product8 declares only
    //        int qcom_udot8_acc(uint, uint, int);   // unsigned x unsigned
    //        int qcom_dot8_acc (uint, uint, int);   // signed x UNSIGNED
    //    and the kernels here call dot_acc_sat_4x8packed_ss_int, signed x SIGNED. So
    //    qcom_dot8_acc is the analogue of KHR's _su_ form, not _ss_, and substituting it
    //    silently reinterprets the second operand. Nibble-quantized types put 0..15 there,
    //    where the two agree; q8_0 spans the full signed range and its negatives read as
    //    128..255. That is exactly the failure this comment used to attribute to a
    //    sign-EXTENSION difference: forcing the swap on an X2-90 (which advertises both)
    //    fails MUL_MAT(q8_0, m=2880, n=32, k=2880) with ERR 1.50 while every nibble case
    //    passes. It is a signature mismatch, not a driver quirk.
    //
    // 2. It DOES build and it works -- but only with its pragma AND -cl-std=CL2.0 or
    //    later. At CL1.2, which is what clBuildProgram defaults to when no -cl-std is
    //    passed, the pragma is rejected as an unsupported extension; that is what made it
    //    look dead. Every Adreno is CL2.0 or later and this backend always passes a
    //    -cl-std derived from CL_DEVICE_OPENCL_C_VERSION, so it is available in practice.
    //    Verified building at CL2.0 AND CL3.0 on an Adreno 840 and a 642L.
    //    Note the Adreno 619 compiles and runs the builtins while advertising NEITHER
    //    extension, so the extension string understates what is there.
    //
    // The KHR builtins themselves are exact: on an Adreno 840 both _ss_ and _su_ match a
    // host reference over the full signed range, (127,-128,1,-1) squared included.
    //
    // So a device without the KHR extension is NOT without int8 dot. Signed x signed is
    // recoverable from the signed x unsigned form exactly, by biasing the unsigned operand
    // and correcting with the signed operand's byte sum:
    //
    //     ss(a,b) == qcom_dot8_acc(a, b ^ 0x80808080, acc) - 128 * sbytesum(a)
    //
    // since b_i == (b_i ^ 0x80) - 128 reading the left as int8 and the right as uint8.
    // Verified bit-exact on the 619, the 642L and the 840 over cases chosen to separate
    // the three interpretations, saturation edges included: (-128)^2 x4 gives 65536 and
    // 127 x -128 x4 gives -65024, both matching a host reference.
    //
    // That correction is affordable in a GEMM -- the bias is one XOR that folds into the
    // q8_1 quantisation, and sbytesum over the WEIGHT operand is per block and can be
    // precomputed into a plane at upload like the existing scale planes, leaving the inner
    // loop at the same builtin count as the KHR form.
    //
    // NOT wired up: the plane prefill GEMMs below are still gated on the KHR name, so they
    // stay off on A6X. Opening that is a per-kernel change, not a gate flip.
    backend_ctx->has_integer_dot_product =
        strstr(ext_buffer.data(), "cl_khr_integer_dot_product") != NULL;
    g_ggml_cl_has_int_dot = backend_ctx->has_integer_dot_product;
    // no gain on the Adreno 619 and 642L
    backend_ctx->use_q40_gemv_dp4a =
        dev_ctx->device_version.find("Adreno(TM) 650") != std::string::npos &&
        strstr(ext_buffer.data(), "cl_qcom_dot_product8") != NULL;

    backend_ctx->alignment       = dev_ctx->alignment;
    backend_ctx->global_mem_size = dev_ctx->global_mem_size;
    backend_ctx->max_alloc_size  = dev_ctx->max_alloc_size;
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_IMAGE_MAX_BUFFER_SIZE, sizeof(size_t), &backend_ctx->image_max_buffer_size, NULL));
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_IMAGE2D_MAX_WIDTH, sizeof(size_t), &backend_ctx->image2d_max_width, NULL));
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_IMAGE2D_MAX_HEIGHT, sizeof(size_t), &backend_ctx->image2d_max_height, NULL));
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_IMAGE3D_MAX_WIDTH, sizeof(size_t), &backend_ctx->image3d_max_width, NULL));
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_IMAGE3D_MAX_HEIGHT, sizeof(size_t), &backend_ctx->image3d_max_height, NULL));
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_IMAGE3D_MAX_DEPTH, sizeof(size_t), &backend_ctx->image3d_max_depth, NULL));
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(size_t), &backend_ctx->max_workgroup_size, NULL));
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(cl_ulong), &backend_ctx->local_mem_size, NULL));
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_SVM_CAPABILITIES, sizeof(cl_device_svm_capabilities), &backend_ctx->svm_caps, 0));

    if (opencl_c_version.major >= 3) {
        // Assume it is not available for 3.0, since it is optional in 3.0.
        // If compiling against 3.0, then we can query.
        backend_ctx->non_uniform_workgroups = false;
#if CL_TARGET_OPENCL_VERSION >= 300
        CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_NON_UNIFORM_WORK_GROUP_SUPPORT, sizeof(cl_bool),
                                 &backend_ctx->non_uniform_workgroups, 0));
#endif
    } else {
        GGML_ASSERT(opencl_c_version.major == 2);
        // Non-uniform workgroup sizes is mandatory feature in v2.x.
        backend_ctx->non_uniform_workgroups = true;
    }

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    // Adreno xmem F16xF32 GEMM, default on adreno, opt out with GGML_OPENCL_ADRENO_XMEM_GEMM=0.
    // This helps models with f16 attention weights, e.g., gpt-oss-20b-f16
    {
        const char * xmem_env = getenv("GGML_OPENCL_ADRENO_XMEM_GEMM");
        backend_ctx->adreno_xmem_gemm_enabled = backend_ctx->gpu_family == GPU_FAMILY::ADRENO &&
                                                (xmem_env ? atoi(xmem_env) != 0 : true);
    }
#endif

    // determine whether to use large buffer for Adreno
    // The capability check has to happen HERE, not at the info print in
    // ggml_opencl_print_backend_info(): kernel_compile_opts is baked a few lines below, and
    // that function only runs after ggml_cl_init() has returned. Deciding there left a device
    // WITHOUT cl_qcom_large_buffer carrying -qcom-enable-large-buffer on every program while
    // the log said the request had been declined.
    backend_ctx->adreno_large_buffer_requested =
        getenv("GGML_OPENCL_ADRENO_USE_LARGE_BUFFER") != nullptr &&
        backend_ctx->gpu_family == GPU_FAMILY::ADRENO;
    backend_ctx->adreno_use_large_buffer =
        backend_ctx->adreno_large_buffer_requested && backend_ctx->adreno_has_large_buffer;
    // ...and the compiler has to accept the option, which is a separate question from the
    // device advertising the extension -- see ggml_opencl_compiler_accepts().
    if (backend_ctx->adreno_use_large_buffer &&
        !ggml_opencl_compiler_accepts(backend_ctx.get(), " -qcom-enable-large-buffer ")) {
        GGML_LOG_WARN("ggml_opencl: this driver advertises cl_qcom_large_buffer but its "
                      "compiler rejects -qcom-enable-large-buffer; large buffer mode is off. "
                      "Allocations over the device cap will fall back to host memory.\n");
        backend_ctx->adreno_use_large_buffer = false;
    }

#if GGML_OPENCL_TARGET_VERSION >= 210
#if defined(_WIN32) || defined(GGML_OPENCL_STATIC)
    backend_ctx->get_kernel_sub_group_info = clGetKernelSubGroupInfo;
#else
    backend_ctx->get_kernel_sub_group_info = reinterpret_cast<decltype(&clGetKernelSubGroupInfo)>(dl_get_sym(RTLD_DEFAULT, "clGetKernelSubGroupInfo"));
#endif
#endif

#if GGML_OPENCL_TARGET_VERSION >= 300
#if defined(_WIN32) || defined(GGML_OPENCL_STATIC)
    backend_ctx->create_buffer_with_properties = clCreateBufferWithProperties;
#else
    backend_ctx->create_buffer_with_properties = reinterpret_cast<decltype(&clCreateBufferWithProperties)>(dl_get_sym(RTLD_DEFAULT, "clCreateBufferWithProperties"));
#endif
#endif

    // Every input to the shared compile-option prefix is known by now, so populate it
    // here rather than in load_cl_kernels(): that function only runs on the first
    // buffer allocation, and the DK=512 flash_attn programs are built earlier than
    // that when supports_op probes them (llama.cpp's `-fa auto`).
    backend_ctx->kernel_compile_opts = ggml_opencl_make_compile_opts(backend_ctx.get());

    // ragged moe, unspecified or non-zero means enabled, set to 0 to disable
    static const char * ragged_fp16_env = getenv("GGML_OPENCL_MOE_RAGGED_FP16");
    backend_ctx->adreno_use_moe_ragged = (ragged_fp16_env == NULL) ? 1 : (atoi(ragged_fp16_env) != 0);

    // ragged moe, tile-skip granularity (columns per skip-group): 8 = quarter (default),
    // 16 = half (legacy), 32 = disabled. Override with GGML_OPENCL_MOE_RAGGED_GRAN={8,16,32}
    static const char * ragged_gran_env = getenv("GGML_OPENCL_MOE_RAGGED_GRAN");
    backend_ctx->adreno_moe_ragged_skip_gran = (ragged_gran_env != NULL) ? atoi(ragged_gran_env) : 8;
    backend_ctx->adreno_use_moe_ragged_dp4 = backend_ctx->moe_gemm_ragged ? 1 : 0;

#ifdef GGML_OPENCL_USE_ADRENO_BIN_KERNELS
    // try loading adreno binary kernels if enabled
    // if fails to load, builtin kernels will be used
    {
        dl_handle * kernel_lib_handle = nullptr;
        // a bare name is not searched for next to the backend (dlopen: not at all; LoadLibrary: only
        // next to the executable), so try that directory first
        const fs::path module_dir = ggml_opencl_module_dir();
        if (!module_dir.empty()) {
            kernel_lib_handle = dl_load_library(module_dir / KERNEL_LIB_NAME);
        }
        if (!kernel_lib_handle) {
            kernel_lib_handle = dl_load_library(KERNEL_LIB_NAME);
        }
        backend_ctx->adreno_use_bin_kernels = false;

        if (kernel_lib_handle) {
            backend_ctx->get_adreno_bin_kernel_func = (get_adreno_bin_kernel_func_t)dl_get_sym(kernel_lib_handle, "get_adreno_kernels");
            if (backend_ctx->get_adreno_bin_kernel_func) {
                GGML_LOG_INFO("ggml_opencl: loaded bin kernel library %s\n", KERNEL_LIB_NAME);
                backend_ctx->adreno_use_bin_kernels = true;
            } else {
                GGML_LOG_INFO("ggml_opencl: bin kernel library %s is invalid, will use builtin kernels\n", KERNEL_LIB_NAME);
            }
        } else {
            GGML_LOG_INFO("ggml_opencl: failed to load %s, will use builtin kernels\n", KERNEL_LIB_NAME);
        }
    }
#endif // GGML_OPENCL_USE_ADRENO_BIN_KERNELS

    cl_int err;

    // A local ref of cl_context for convenience
    cl_context context = backend_ctx->context = dev_ctx->context;

    //CL_CHECK((queue = clCreateCommandQueue(context, device, CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE, &err),
    //    (err != CL_INVALID_QUEUE_PROPERTIES && err != CL_INVALID_VALUE ? err :
    //    (queue = clCreateCommandQueue(context, device, 0, &err), err)
    //)));
    cl_command_queue_properties command_queue_props = 0;
#ifdef GGML_OPENCL_PROFILING
    command_queue_props |= CL_QUEUE_PROFILING_ENABLE;
#endif
    CL_CHECK((backend_ctx->queue = clCreateCommandQueue(context, device, command_queue_props, &err), err));

    // Set up the recordable queue (cl_qcom_recordable_queues) used to capture
    // the decode dispatch sequence. Kernels are only *recorded* here; replay
    // happens on backend_ctx->queue. If anything fails, fall back silently to
    // the normal per-dispatch path.
    if (backend_ctx->rec_enabled) {
        backend_ctx->clNewRecordingQCOM = (ggml_clNewRecordingQCOM_fn)
            clGetExtensionFunctionAddressForPlatform(dev_ctx->platform, "clNewRecordingQCOM");
        backend_ctx->clEndRecordingQCOM = (ggml_clEndRecordingQCOM_fn)
            clGetExtensionFunctionAddressForPlatform(dev_ctx->platform, "clEndRecordingQCOM");
        backend_ctx->clReleaseRecordingQCOM = (ggml_clReleaseRecordingQCOM_fn)
            clGetExtensionFunctionAddressForPlatform(dev_ctx->platform, "clReleaseRecordingQCOM");
        backend_ctx->clEnqueueRecordingQCOM = (ggml_clEnqueueRecordingQCOM_fn)
            clGetExtensionFunctionAddressForPlatform(dev_ctx->platform, "clEnqueueRecordingQCOM");

        clGetDeviceInfo(device, CL_DEVICE_RECORDABLE_QUEUE_MAX_SIZE_QCOM,
                        sizeof(cl_uint), &backend_ctx->rec_max_size, NULL);

        cl_int rec_err = CL_SUCCESS;
        if (backend_ctx->clNewRecordingQCOM && backend_ctx->clEndRecordingQCOM &&
            backend_ctx->clReleaseRecordingQCOM && backend_ctx->clEnqueueRecordingQCOM) {
            backend_ctx->rec_queue = clCreateCommandQueue(
                context, device, CL_QUEUE_RECORDABLE_QCOM, &rec_err);
        }
        if (!backend_ctx->rec_queue || rec_err != CL_SUCCESS) {
            fprintf(stderr, "ggml_opencl: recordable queue requested but unavailable (err %d) — using per-dispatch path\n", rec_err);
            backend_ctx->rec_enabled = false;
            backend_ctx->rec_queue   = nullptr;
        } else {
            fprintf(stderr, "ggml_opencl: recordable queue ENABLED (max %u commands)\n", backend_ctx->rec_max_size);
        }
    } else {
        const char * e = getenv("GGML_OPENCL_RECORDABLE_QUEUE");
        if (e && e[0] == '1') {
            fprintf(stderr, "ggml_opencl: recordable queue NOT enabled (supported=%d; a profiling build disables it)\n",
                    (int) backend_ctx->rec_supported);
        }
    }

    // delay kernel loading until the first buffer is created
    // load_cl_kernels(backend_ctx.get());

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    // Allocate the intermediate buffer for transposed activations
    size_t required_B_d_bytes = 45088768;

    // Ensure the buffer size does not exceed the maximum allocation size
    size_t max_B_d_bytes = MIN(required_B_d_bytes, backend_ctx->max_alloc_size);
    if (required_B_d_bytes > backend_ctx->max_alloc_size) {
        GGML_LOG_WARN("ggml_opencl: B_d buffer size reduced from %zu to %zu due to device limitations.\n",
                      required_B_d_bytes, max_B_d_bytes);
    }

    backend_ctx->prealloc_act_trans.allocate(context, max_B_d_bytes);
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

    backend_ctx->disable_fusion = getenv("GGML_OPENCL_DISABLE_FUSION") != nullptr;
    backend_ctx->mega_perlayer  = getenv("GGML_OPENCL_MEGA_PERLAYER") != nullptr;

    dev_ctx->backend_ctx = backend_ctx.release();
    return dev_ctx->backend_ctx;
}

static void ggml_cl_free(ggml_backend_t backend) {
    ggml_backend_opencl_context * ctx = (ggml_backend_opencl_context *) backend->context;
    ctx->pending_backends.erase(backend);
    ctx->free();
}

//------------------------------------------------------------------------------
// Backend API
//------------------------------------------------------------------------------

//
// backend
//
static const char * ggml_backend_opencl_name(ggml_backend_t backend) {
    return "OpenCL";

    UNUSED(backend);
}

static void ggml_backend_opencl_free(ggml_backend_t backend) {
    ggml_cl_free(backend);
}

static void ggml_backend_opencl_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_UNUSED(backend);
    GGML_UNUSED(tensor);
    GGML_UNUSED(data);
    GGML_UNUSED(offset);
    GGML_UNUSED(size);
}

static void ggml_backend_opencl_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_UNUSED(backend);
    GGML_UNUSED(tensor);
    GGML_UNUSED(data);
    GGML_UNUSED(offset);
    GGML_UNUSED(size);
}

static bool ggml_backend_opencl_cpy_tensor_async(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst) {
    GGML_UNUSED(backend);
    GGML_UNUSED(src);
    GGML_UNUSED(dst);
    return false;
}

static void ggml_backend_opencl_synchronize(ggml_backend_t backend) {
    auto * backend_ctx = static_cast<ggml_backend_opencl_context *>(backend->context);

    // nothing of this backend to wait for, do not wait for the graph of another one (e.g. a draft context)
    if (backend_ctx->pending_backends.count(backend) == 0) {
        return;
    }

    cl_event evt;
    CL_CHECK(clEnqueueBarrierWithWaitList(backend_ctx->queue, 0, nullptr, &evt));
    CL_CHECK(clWaitForEvents(1, &evt));
    CL_CHECK(clReleaseEvent(evt));

    backend_ctx->pending_backends.clear();
}

// Synchronizes the 'backend_ctx's device with others so that commands
// enqueued to it won't start until commands in the other devices have
// completed.
static bool ggml_cl_tensors_overlap(const ggml_tensor * x, const ggml_tensor * y) {
    ggml_tensor_extra_cl * ex = (ggml_tensor_extra_cl *)x->extra;
    ggml_tensor_extra_cl * ey = (ggml_tensor_extra_cl *)y->extra;
    if (!ex || !ey || ex->data_device != ey->data_device) return false;
    const cl_ulong xo = ex->offset + x->view_offs, xe = xo + ggml_nbytes(x);
    const cl_ulong yo = ey->offset + y->view_offs, ye = yo + ggml_nbytes(y);
    return xo < ye && yo < xe;
}

// Detect the MoE router gating tail with SOFTMAX_WEIGHT gating (gpt-oss):
// {ARGSORT, VIEW, GET_ROWS, RESHAPE, SOFT_MAX, RESHAPE} — pick the top-k router
// logits, gather them, then softmax over just those k. The three real dispatches
// (argsort / get_rows / soft_max) are all single-wave work on a [n_expert, n_tokens]
// row, so they cost launch latency rather than bandwidth; one kernel replaces them.
//
// Mirrors the CUDA "late softmax" topk-moe variant and Vulkan's TOPK_MOE_LATE_SOFTMAX.
// Two tensors escape the subgraph: the ids VIEW (node_idx+1, read by mul_mat_id) and
// the final RESHAPE (node_idx+5, read by the combine).
// GGML_OPENCL_TOPK_MOE_PROBE=2 reports why a candidate ARGSORT was declined (once per reason).
static void topk_moe_decline(const char * why) {
    static const int probe = []{ const char * e = getenv("GGML_OPENCL_TOPK_MOE_PROBE"); return e ? atoi(e) : 0; }();
    if (probe < 2) {
        return;
    }
    static std::set<std::string> seen;
    if (seen.insert(why).second) {
        GGML_LOG_INFO("ggml_opencl: topk_moe fusion declined: %s\n", why);
    }
}
#define TOPK_MOE_DECLINE(why) do { topk_moe_decline(why); return false; } while (0)

static bool ggml_opencl_can_fuse_topk_moe_late_softmax(const struct ggml_cgraph * cgraph, int node_idx,
                                                       const ggml_tensor ** ids_out,
                                                       const ggml_tensor ** weights_out) {
    static const enum ggml_op tk_ops[] = {
        GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
        GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE
    };
    const int tk_out[] = { node_idx + 1, node_idx + 5 };

    if (!ggml_can_fuse_subgraph(cgraph, node_idx, 6, tk_ops, tk_out, 2)) {
        if (node_idx + 6 <= cgraph->n_nodes) {
            static const int probe = []{ const char * e = getenv("GGML_OPENCL_TOPK_MOE_PROBE"); return e ? atoi(e) : 0; }();
            static bool once = false;
            if (probe >= 2 && !once) {
                once = true;
                GGML_LOG_INFO("ggml_opencl: topk_moe subgraph mismatch at %d, ops:", node_idx);
                for (int j = 0; j < 6 && node_idx + j < cgraph->n_nodes; ++j) {
                    GGML_LOG_INFO(" %s", ggml_op_name(cgraph->nodes[node_idx+j]->op));
                }
                GGML_LOG_INFO("\n");
            }
        }
        return false;
    }

    const ggml_tensor * srt = cgraph->nodes[node_idx];
    const ggml_tensor * ids = cgraph->nodes[node_idx+1];
    const ggml_tensor * grw = cgraph->nodes[node_idx+2];
    const ggml_tensor * rs0 = cgraph->nodes[node_idx+3];
    const ggml_tensor * sfm = cgraph->nodes[node_idx+4];
    const ggml_tensor * rs1 = cgraph->nodes[node_idx+5];

    const ggml_tensor * logits = srt->src[0];

    // descending sort over a contiguous f32 [n_expert, n_tokens] logit block
    if ((enum ggml_sort_order) srt->op_params[0] != GGML_SORT_ORDER_DESC ||
        logits->type != GGML_TYPE_F32 || !ggml_is_contiguous(logits) ||
        logits->ne[2] != 1 || logits->ne[3] != 1 || srt->type != GGML_TYPE_I32) {
        TOPK_MOE_DECLINE("argsort shape/type/order");
    }

    const int64_t n_expert = logits->ne[0];
    const int64_t n_tokens = logits->ne[1];
    const int64_t k        = ids->ne[0];

    // the fused kernel keeps the row in local scratch and softmaxes k values with
    // the float4 reduction of kernel_soft_max_4 — see topk_moe.cl
    if (n_expert > 512 || k > 64 || k < 1 || k > n_expert || k % 4 != 0) {
        TOPK_MOE_DECLINE("n_expert/k out of range or k not a multiple of 4");
    }

    // ids is the leading-k view of the argsort result (ggml_argsort_top_k)
    if (ids->view_src != srt || ids->view_offs != 0 ||
        ids->type != GGML_TYPE_I32 || ids->ne[1] != n_tokens ||
        ids->nb[1] != srt->nb[1]) {
        TOPK_MOE_DECLINE("ids view is not the leading-k slice of the argsort");
    }

    // get_rows gathers the same logits the sort ranked, reshaped to [1, n_expert, n_tokens]
    const ggml_tensor * probs = grw->src[0];
    if (grw->src[1] != ids || grw->type != GGML_TYPE_F32 ||
        probs->type != GGML_TYPE_F32 ||
        (probs->view_src ? probs->view_src : probs) != logits ||
        probs->ne[0] != 1 || probs->ne[1] != n_expert || probs->ne[2] != n_tokens) {
        TOPK_MOE_DECLINE("get_rows does not gather the ranked logits");
    }

    // plain softmax over the k gathered values: no mask, no sinks, unit scale
    float scale = 1.0f, max_bias = 0.0f;
    memcpy(&scale,    (const float *) sfm->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) sfm->op_params + 1, sizeof(float));
    if (sfm->src[1] || sfm->src[2] || scale != 1.0f || max_bias != 0.0f ||
        sfm->type != GGML_TYPE_F32 || sfm->src[0] != rs0 || rs0->view_src != grw ||
        sfm->ne[0] != k || sfm->ne[1] != n_tokens || !ggml_is_contiguous(sfm)) {
        TOPK_MOE_DECLINE("soft_max is masked/scaled or not over the gathered values");
    }
    if (rs1->view_src != sfm) {
        TOPK_MOE_DECLINE("trailing reshape is not a view of the soft_max");
    }

    // The pool routinely places the soft_max output over the logits, which are dead
    // once get_rows has run. At one token that is harmless: the dispatch is a single
    // workgroup that copies the whole logit row into local memory and barriers before
    // it writes anything, so there is no reader left to race. With more than one token
    // the workgroups are independent - workgroup t's write can land in a logit row that
    // workgroup t' has not read yet - so an alias has to decline. CUDA draws the same
    // line (ggml_cuda_check_fusion_memory_ranges exempts topk-moe at ggml_nrows == 1).
    if (n_tokens > 1 &&
        (ggml_cl_tensors_overlap(logits, sfm) || ggml_cl_tensors_overlap(logits, srt))) {
        TOPK_MOE_DECLINE("output aliases the logits at more than one token");
    }

    *ids_out     = ids;
    *weights_out = sfm;
    return true;
}

// Early-softmax MoE router: soft_max over all experts, then top-k, then renormalise
// over the selected k (gemma-4 / qwen "norm_topk_prob" gating). The subgraph is
//   SOFT_MAX RESHAPE ARGSORT VIEW GET_ROWS RESHAPE SUM_ROWS CLAMP DIV
// and it is NOT the late-softmax shape above, so it used to fall through as seven
// separate single-wave dispatches.
//
// It maps onto the SAME kernel because the normalisation cancels the softmax
// denominator exactly. With p = softmax(l) over all experts and S = sum_all exp(l-M):
//   w_i = p_i / sum_{j in topk} p_j
//       = [exp(l_i-M)/S] / [sum_j exp(l_j-M)/S]
//       = exp(l_i-M) / sum_{j in topk} exp(l_j-M)
// which is softmax over the k selected *logits* -- what kernel_topk_moe_late_softmax
// computes. M is the global max and the top-1 selection is the global argmax, so the
// max used by the kernel is the same M. Top-k is also unchanged because softmax is
// monotonic. We therefore feed the kernel the RAW logits (soft_max->src[0]).
//
// The CLAMP is required to be inert: the selected set contains the largest probability,
// so sum_{topk} p >= 1/n_expert, and we only fuse when the clamp floor cannot bind.
static bool ggml_opencl_can_fuse_topk_moe_early_softmax(const struct ggml_cgraph * cgraph, int node_idx,
                                                        const ggml_tensor ** ids_out,
                                                        const ggml_tensor ** weights_out) {
    static const enum ggml_op tk_ops[] = {
        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW,
        GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV
    };
    const int tk_out[] = { node_idx + 3, node_idx + 8 };

    if (!ggml_can_fuse_subgraph(cgraph, node_idx, 9, tk_ops, tk_out, 2)) {
        // One-shot dump of what the router subgraph actually looks like, so a shape
        // change upstream is diagnosable without a rebuild: GGML_OPENCL_TOPK_MOE_PROBE=2.
        static const int probe = []{ const char * e = getenv("GGML_OPENCL_TOPK_MOE_PROBE"); return e ? atoi(e) : 0; }();
        static bool once = false;
        if (probe >= 2 && !once && node_idx + 9 <= cgraph->n_nodes &&
            cgraph->nodes[node_idx]->op == GGML_OP_SOFT_MAX &&
            strncmp(cgraph->nodes[node_idx]->name, "ffn_moe_probs", 13) == 0) {
            once = true;
            GGML_LOG_INFO("ggml_opencl: topk_moe(early) mismatch at %d, ops:", node_idx);
            for (int j = 0; j < 9 && node_idx + j < cgraph->n_nodes; ++j) {
                GGML_LOG_INFO(" %s", ggml_op_name(cgraph->nodes[node_idx+j]->op));
            }
            GGML_LOG_INFO("\n");
        }
        return false;
    }

    const ggml_tensor * sfm = cgraph->nodes[node_idx];
    const ggml_tensor * srt = cgraph->nodes[node_idx+2];
    const ggml_tensor * ids = cgraph->nodes[node_idx+3];
    const ggml_tensor * grw = cgraph->nodes[node_idx+4];
    const ggml_tensor * clp = cgraph->nodes[node_idx+7];
    const ggml_tensor * dv  = cgraph->nodes[node_idx+8];

    const ggml_tensor * logits = sfm->src[0];

    // plain softmax: no mask, unit scale, no ALiBi slope
    float scale = 1.0f, max_bias = 0.0f;
    memcpy(&scale,    (const float *) sfm->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) sfm->op_params + 1, sizeof(float));
    if (sfm->src[1] != nullptr || scale != 1.0f || max_bias != 0.0f) {
        TOPK_MOE_DECLINE("softmax has a mask/scale/slope");
    }

    if (logits->type != GGML_TYPE_F32 || !ggml_is_contiguous(logits) ||
        logits->ne[2] != 1 || logits->ne[3] != 1) {
        TOPK_MOE_DECLINE("logits shape/type");
    }

    // the top-k must be taken over the softmax output, descending
    if ((enum ggml_sort_order) srt->op_params[0] != GGML_SORT_ORDER_DESC ||
        srt->type != GGML_TYPE_I32) {
        TOPK_MOE_DECLINE("argsort order/type");
    }

    const int64_t n_expert = logits->ne[0];
    const int64_t n_tokens = logits->ne[1];
    const int64_t k        = ids->ne[0];

    if (n_expert > 512 || k > 64 || k < 1 || k > n_expert || k % 4 != 0) {
        TOPK_MOE_DECLINE("n_expert/k out of range or k not a multiple of 4");
    }

    if (ids->view_src != srt || ids->view_offs != 0 ||
        ids->type != GGML_TYPE_I32 || ids->ne[1] != n_tokens ||
        ids->nb[1] != srt->nb[1]) {
        TOPK_MOE_DECLINE("ids view is not the leading-k slice of the argsort");
    }

    // gather must read the softmax probabilities, indexed by the top-k ids
    if (grw->src[1] != ids || grw->src[0]->type != GGML_TYPE_F32) {
        TOPK_MOE_DECLINE("get_rows does not gather the probs by the top-k ids");
    }

    // the clamp floor must not be reachable: sum over the selected set includes the
    // maximum probability, hence is >= 1/n_expert.
    float cmin = 0.0f, cmax = 0.0f;
    memcpy(&cmin, (const float *) clp->op_params + 0, sizeof(float));
    memcpy(&cmax, (const float *) clp->op_params + 1, sizeof(float));
    if (!(cmin <= 1.0f / (float) n_expert) || cmax < 1.0f) {
        TOPK_MOE_DECLINE("clamp floor could bind");
    }

    if (dv->src[1] != clp || dv->type != GGML_TYPE_F32 || dv->ne[0] != k) {
        TOPK_MOE_DECLINE("div is not the renormalisation by the clamped sum");
    }

    *ids_out     = ids;
    *weights_out = dv;
    return true;
}
static void ggml_cl_topk_moe_late_softmax_fused(ggml_backend_t backend, const ggml_tensor * srt,
                                                const ggml_tensor * ids, const ggml_tensor * weights) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    const ggml_tensor * logits = srt->src[0];

    ggml_tensor_extra_cl * el = (ggml_tensor_extra_cl *)logits->extra;
    ggml_tensor_extra_cl * ei = (ggml_tensor_extra_cl *)ids->extra;
    ggml_tensor_extra_cl * ew = (ggml_tensor_extra_cl *)weights->extra;

    cl_ulong off_l = el->offset + logits->view_offs;
    cl_ulong off_i = ei->offset + ids->view_offs;
    cl_ulong off_w = ew->offset + weights->view_offs;

    const int n_expert = (int)logits->ne[0];
    const int n_tokens = (int)logits->ne[1];
    const int k        = (int)ids->ne[0];

    const cl_uint l1 = (cl_uint)(logits->nb[1]  / sizeof(float));
    const cl_uint i1 = (cl_uint)(ids->nb[1]     / sizeof(int));
    const cl_uint w1 = (cl_uint)(weights->nb[1] / sizeof(float));

    // one-shot confirmation that this arm is the one that fired (GGML_OPENCL_TOPK_MOE_PROBE=1)
    static const bool probe = []{ const char * e = getenv("GGML_OPENCL_TOPK_MOE_PROBE"); return e && e[0] != '0'; }();
    static bool probed = false;
    if (probe && !probed) {
        probed = true;
        GGML_LOG_INFO("ggml_opencl: fused topk_moe late-softmax active (n_expert=%d, k=%d, n_tokens=%d)\n",
                      n_expert, k, n_tokens);
    }

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    // ggml_cl_argsort raises toggle_reorder for a multi-token MoE routing, and the
    // MoE GEMM uses it to rebuild its post-router tables (which is what allocates
    // prealloc_post_router). Fusing the argsort away must not lose that signal, or
    // the first mul_mat_id fails with CL_INVALID_MEM_OBJECT on an unallocated
    // sub-buffer. Decode runs n_tokens == 1 and never set it; the allocation comes
    // from the warmup prefill, so losing it there breaks the model at load.
    if (n_tokens != 1 && strstr(logits->name, "_moe") != NULL) {
        backend_ctx->toggle_reorder = true;
    }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

    cl_kernel kernel = backend_ctx->mul_mat.kernel_topk_moe_late_softmax;
    int a = 0;
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &el->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &off_l));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &ei->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &off_i));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &ew->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &off_w));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &n_expert));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &k));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_uint),  &l1));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_uint),  &i1));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_uint),  &w1));

    // one workgroup per token, exactly one wave wide: the kernel's cross-lane
    // reductions are sub_group ops, so the workgroup must not exceed the wave
    const size_t wave = backend_ctx->gpu_family == INTEL ? 32 : 64;
    size_t lws[1] = { wave };
    size_t gws[1] = { (size_t)n_tokens * wave };
    backend_ctx->enqueue_ndrange_kernel(kernel, 1, gws, lws, (ggml_tensor *)weights);
}

static bool ggml_cl_tensors_alias(const ggml_tensor * a, const ggml_tensor * b) {
    const ggml_tensor_extra_cl * ea = (const ggml_tensor_extra_cl *) a->extra;
    const ggml_tensor_extra_cl * eb = (const ggml_tensor_extra_cl *) b->extra;
    return ea && eb && ea->data_device == eb->data_device && ea->offset + a->view_offs == eb->offset + b->view_offs &&
           ggml_nbytes(a) == ggml_nbytes(b) && ggml_is_contiguous(a) && ggml_is_contiguous(b);
}

static int ggml_opencl_next_reader(const struct ggml_cgraph * cgraph, int i, const ggml_tensor * t) {
    for (int j = i + 1; j < cgraph->n_nodes; ++j) {
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            if (cgraph->nodes[j]->src[k] == t) {
                return j;
            }
        }
    }
    return -1;
}

// Gemma 4's clippable linears put a CLAMP before and after every vision and audio GEMM. A CLAMP
// whose only reader can apply the bounds while it loads (the activation quantizer of the q8_0 int8
// GEMMs, RMS_NORM and its fused forms, GEGLU) is folded into that reader: the reader loads the
// clamp's source through ggml_cl_read_src and the CLAMP node is skipped.
static bool ggml_opencl_clamp_reader_fused(const ggml_backend_opencl_context * backend_ctx, const struct ggml_cgraph * cgraph, int r);

static void ggml_opencl_mark_clamp_folds(ggml_backend_opencl_context * backend_ctx, const struct ggml_cgraph * cgraph,
                                         std::vector<char> & skip_node, std::vector<char> & fold_reader) {
    backend_ctx->clamp_folds.clear();
    // backwards: a later CLAMP that is folded writes nothing, which matters to the checks of an earlier one
    for (int i = cgraph->n_nodes - 1; i >= 0; --i) {
        const ggml_tensor * clamp = cgraph->nodes[i];
        if (clamp->op != GGML_OP_CLAMP || skip_node[i]) {
            continue;
        }
        const ggml_tensor * src = clamp->src[0];
        if (clamp->type != GGML_TYPE_F32 || src->type != GGML_TYPE_F32 || !ggml_is_contiguous(clamp) ||
            !ggml_is_contiguous(src) || !ggml_are_same_shape(clamp, src) ||
            (clamp->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || !ggml_node_has_n_uses(cgraph, i, 1)) {
            continue;
        }
        // the reader, directly or through one reshape / view of the whole clamp
        const ggml_tensor * read = clamp;
        int r = ggml_opencl_next_reader(cgraph, i, clamp);
        if (r >= 0 && (cgraph->nodes[r]->op == GGML_OP_RESHAPE || cgraph->nodes[r]->op == GGML_OP_VIEW)) {
            const ggml_tensor * view = cgraph->nodes[r];
            if (view->view_src != clamp || view->view_offs != 0 || !ggml_is_contiguous(view) ||
                (view->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, r) != 1) {
                continue;
            }
            read = view;
            r = ggml_opencl_next_reader(cgraph, r, view);
        }
        if (r < 0) {
            continue;
        }
        const ggml_tensor * reader = cgraph->nodes[r];
        if ((reader->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        bool ok = false;
        bool reads_all_first = false; // the source is fully read before the reader writes anything
        switch (reader->op) {
            case GGML_OP_MUL_MAT:
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
                ok = reader->src[1] == read && reader->src[0] != read &&
                     ggml_cl_mul_mat_q8_0_quantizes_src1(backend_ctx, reader);
#endif
                reads_all_first = true;
                break;
            case GGML_OP_RMS_NORM:
                ok = reader->src[0] == read && reader->type == GGML_TYPE_F32;
                break;
            case GGML_OP_GLU:
                ok = ggml_get_glu_op(reader) == GGML_GLU_OP_GEGLU && reader->type == GGML_TYPE_F32 &&
                     reader->src[1] != nullptr && ((reader->src[0] == read) != (reader->src[1] == read));
                break;
            default:
                break;
        }
        if (!ok || ggml_opencl_clamp_reader_fused(backend_ctx, cgraph, r)) {
            continue;
        }
        // The source now has to live until the reader: nothing before it may write over it. The
        // reader, or the two nodes it can be fused with, may write exactly over it (row-wise in place).
        bool safe = true;
        const int last = std::min(r + 2, cgraph->n_nodes - 1);
        for (int k = i + 1; k <= last && safe; ++k) {
            const ggml_tensor * n = cgraph->nodes[k];
            if (skip_node[k] || ggml_is_empty(n) || n->op == GGML_OP_NONE || n->op == GGML_OP_RESHAPE ||
                n->op == GGML_OP_VIEW || n->op == GGML_OP_PERMUTE || n->op == GGML_OP_TRANSPOSE ||
                !ggml_cl_tensors_overlap(n, src)) {
                continue;
            }
            safe = k >= r && (reads_all_first || ggml_cl_tensors_alias(n, src));
        }
        if (!safe) {
            continue;
        }
        backend_ctx->clamp_folds.push_back({ clamp, ggml_get_op_params_f32(clamp, 0), ggml_get_op_params_f32(clamp, 1), false });
        skip_node[i] = 1;
        fold_reader[r] = 1;
    }
}

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
// A split GEGLU read only by an int8 q8_0 GEMM (the FFN down projection, directly or through its
// folded input CLAMP) is computed by that GEMM's activation quantizer: the f32 product is never
// stored. Runs after ggml_opencl_mark_clamp_folds.
static void ggml_opencl_mark_glu_folds(ggml_backend_opencl_context * backend_ctx, const struct ggml_cgraph * cgraph,
                                       std::vector<char> & skip_node, std::vector<char> & fold_reader) {
    auto folded_clamp = [&](const ggml_tensor * t) {
        for (const ggml_cl_clamp_fold & f : backend_ctx->clamp_folds) {
            if (f.clamp == t) {
                return true;
            }
        }
        return false;
    };
    for (int i = 1; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * glu = cgraph->nodes[i];
        if (glu->op != GGML_OP_GLU || skip_node[i] || ggml_get_glu_op(glu) != GGML_GLU_OP_GEGLU ||
            glu->type != GGML_TYPE_F32 || glu->src[1] == nullptr || glu->src[0] == glu->src[1] ||
            (glu->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (glu->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            !ggml_is_contiguous(glu) || glu->ne[2] != 1 || glu->ne[3] != 1 || glu->ne[0] % 32 != 0 ||
            !ggml_node_has_n_uses(cgraph, i, 1)) {
            continue;
        }
        // a fused dispatch that starts at a MUL_MAT before the GLU would compute it there
        if (cgraph->nodes[i - 1]->op == GGML_OP_MUL_MAT || cgraph->nodes[i - 1]->op == GGML_OP_MUL_MAT_ID ||
            cgraph->nodes[i - 1]->op == GGML_OP_ADD_ID) {
            continue;
        }
        // both operands laid out as the product is: the quantizer walks all three as [N, K] blocks
        bool ok = true;
        const ggml_tensor * opnd[2];
        for (int s = 0; s < 2; ++s) {
            const ggml_tensor * t = glu->src[s];
            if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || !ggml_are_same_shape(t, glu)) {
                ok = false;
            }
            // read through a folded CLAMP as ggml_cl_read_src does
            opnd[s] = (t->op == GGML_OP_CLAMP && folded_clamp(t)) ? t->src[0] : t;
            if (t->op != GGML_OP_CLAMP && t->view_src != nullptr) {
                ok = false;
            }
        }
        if (!ok) {
            continue;
        }
        // the reader: the GEMM, or the folded CLAMP in front of it
        int r = ggml_opencl_next_reader(cgraph, i, glu);
        const ggml_tensor * read = glu;
        if (r >= 0 && cgraph->nodes[r]->op == GGML_OP_CLAMP) {
            if (!skip_node[r] || !folded_clamp(cgraph->nodes[r])) {
                continue;
            }
            read = cgraph->nodes[r];
            r = ggml_opencl_next_reader(cgraph, r, read);
        }
        if (r < 0) {
            continue;
        }
        const ggml_tensor * mm = cgraph->nodes[r];
        if (mm->op != GGML_OP_MUL_MAT || skip_node[r] || (mm->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            mm->src[1] != read || mm->src[0] == read ||
            (ggml_cl_mul_mat_q8_0_int8_path(backend_ctx, mm) != 1 && ggml_cl_mul_mat_q8_0_int8_path(backend_ctx, mm) != 2) ||
            ggml_opencl_clamp_reader_fused(backend_ctx, cgraph, r)) {
            continue;
        }
        // the operands now have to live until the GEMM: nothing before it may write over them
        // (the GEMM itself reads them all before it writes)
        for (int k = i + 1; k < r && ok; ++k) {
            const ggml_tensor * n = cgraph->nodes[k];
            if (skip_node[k] || ggml_is_empty(n) || n->op == GGML_OP_NONE || n->op == GGML_OP_RESHAPE ||
                n->op == GGML_OP_VIEW || n->op == GGML_OP_PERMUTE || n->op == GGML_OP_TRANSPOSE) {
                continue;
            }
            if (ggml_cl_tensors_overlap(n, opnd[0]) || ggml_cl_tensors_overlap(n, opnd[1])) {
                ok = false;
            }
        }
        if (!ok) {
            continue;
        }
        backend_ctx->glu_folds.push_back({ glu, nullptr, false });
        skip_node[i] = 1;
        fold_reader[r] = 1;
    }
}

// A GELU read only by an int8 q8_0 GEMM (the down projection of a plain FFN) is computed by that
// GEMM's activation quantizer, together with the bias ADD of the up projection when the GELU is
// its only reader: neither f32 result is stored.
static void ggml_opencl_mark_gelu_folds(ggml_backend_opencl_context * backend_ctx, const struct ggml_cgraph * cgraph,
                                        std::vector<char> & skip_node, std::vector<char> & fold_reader) {
    for (int i = 1; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * gelu = cgraph->nodes[i];
        if (gelu->op != GGML_OP_UNARY || skip_node[i] || ggml_get_unary_op(gelu) != GGML_UNARY_OP_GELU ||
            gelu->type != GGML_TYPE_F32 || gelu->view_src != nullptr ||
            (gelu->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (gelu->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            !ggml_is_contiguous(gelu) || gelu->ne[2] != 1 || gelu->ne[3] != 1 || gelu->ne[0] % 32 != 0 ||
            !ggml_node_has_n_uses(cgraph, i, 1)) {
            continue;
        }
        const ggml_tensor * x = gelu->src[0];
        if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || !ggml_are_same_shape(x, gelu)) {
            continue;
        }
        const int r = ggml_opencl_next_reader(cgraph, i, gelu);
        if (r < 0) {
            continue;
        }
        const ggml_tensor * mm = cgraph->nodes[r];
        if (mm->op != GGML_OP_MUL_MAT || skip_node[r] || (mm->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            mm->src[1] != gelu || mm->src[0] == gelu ||
            (ggml_cl_mul_mat_q8_0_int8_path(backend_ctx, mm) != 1 && ggml_cl_mul_mat_q8_0_int8_path(backend_ctx, mm) != 2) ||
            ggml_opencl_clamp_reader_fused(backend_ctx, cgraph, r)) {
            continue;
        }
        // the bias ADD right in front of the GELU: a MUL_MAT result plus one row
        const ggml_tensor * add = nullptr;
        if (cgraph->nodes[i - 1] == x && x->op == GGML_OP_ADD && !skip_node[i - 1] && x->view_src == nullptr &&
            (x->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ggml_node_has_n_uses(cgraph, i - 1, 1)) {
            const ggml_tensor * y = x->src[0];
            const ggml_tensor * b = x->src[1];
            if (y->op == GGML_OP_MUL_MAT && y->type == GGML_TYPE_F32 && ggml_is_contiguous(y) && ggml_are_same_shape(y, x) &&
                b->type == GGML_TYPE_F32 && ggml_is_contiguous(b) && b->ne[0] == x->ne[0] && ggml_nelements(b) == b->ne[0]) {
                add = x;
                x   = y;
            }
        }
        // x now has to live until the GEMM: nothing before it may write over it
        bool ok = true;
        for (int k = i + 1; k < r && ok; ++k) {
            const ggml_tensor * n = cgraph->nodes[k];
            if (skip_node[k] || ggml_is_empty(n) || n->op == GGML_OP_NONE || n->op == GGML_OP_RESHAPE ||
                n->op == GGML_OP_VIEW || n->op == GGML_OP_PERMUTE || n->op == GGML_OP_TRANSPOSE) {
                continue;
            }
            ok = !ggml_cl_tensors_overlap(n, x);
        }
        if (!ok) {
            continue;
        }
        backend_ctx->glu_folds.push_back({ gelu, add, false });
        skip_node[i] = 1;
        if (add != nullptr) {
            skip_node[i - 1] = 1;
        }
        fold_reader[r] = 1;
        // the MUL_MAT whose result the quantizer reads writes it: no fused form with the GELU
        for (int k = i - 1; k >= 0; --k) {
            if (cgraph->nodes[k] == x) {
                if (x->op == GGML_OP_MUL_MAT) {
                    fold_reader[k] = 1;
                }
                break;
            }
        }
    }
}

// The int8 q8_0 GEMMs quantize their activation first. Projections that read one input with the
// same bounds (Q/K/V, gate/up) would quantize it once each: mark every such MUL_MAT after the
// first, it reuses the quantized activation the previous one left in the scratch buffers.
static void ggml_opencl_mark_q8_act_reuse(ggml_backend_opencl_context * backend_ctx, const struct ggml_cgraph * cgraph,
                                          const std::vector<char> & skip_node) {
    // the tensor a MUL_MAT's activation is read from and its bounds, as ggml_cl_read_src resolves it
    auto resolve = [&](const ggml_tensor * t, float & lo, float & hi) -> const ggml_tensor * {
        lo = -INFINITY;
        hi = INFINITY;
        if (t->op == GGML_OP_CLAMP) {
            for (const ggml_cl_clamp_fold & f : backend_ctx->clamp_folds) {
                if (f.clamp == t) {
                    lo = f.lo;
                    hi = f.hi;
                    return t->src[0];
                }
            }
        } else if (t->view_src != nullptr && t->view_src->op == GGML_OP_CLAMP) {
            for (const ggml_cl_clamp_fold & f : backend_ctx->clamp_folds) {
                if (f.clamp == t->view_src) {
                    return nullptr; // a view of a folded CLAMP: not shared
                }
            }
        }
        return t;
    };

    int                 prev      = -1;
    int                 prev_path = 0;
    const ggml_tensor * prev_x    = nullptr;
    float               prev_lo   = 0.0f;
    float               prev_hi   = 0.0f;
    for (int j = 0; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * mm = cgraph->nodes[j];
        if (mm->op != GGML_OP_MUL_MAT || skip_node[j] || (mm->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        const int path = ggml_cl_mul_mat_q8_0_int8_path(backend_ctx, mm);
        if (path == 0) {
            prev = -1;
            continue;
        }
        float lo, hi;
        const ggml_tensor * x = resolve(mm->src[1], lo, hi);
        bool reuse = prev >= 0 && x != nullptr && path == prev_path && x == prev_x && lo == prev_lo && hi == prev_hi;
        // between the two GEMMs nothing may use the scratch buffers (only the GEMMs do) or write the input
        for (int k = prev; reuse && k < j; ++k) {
            const ggml_tensor * n = cgraph->nodes[k];
            if (k > prev) {
                if (skip_node[k] || ggml_is_empty(n) || n->op == GGML_OP_NONE || n->op == GGML_OP_RESHAPE ||
                    n->op == GGML_OP_VIEW || n->op == GGML_OP_PERMUTE || n->op == GGML_OP_TRANSPOSE) {
                    continue;
                }
                if (n->op != GGML_OP_CLAMP && n->op != GGML_OP_RMS_NORM && n->op != GGML_OP_MUL && n->op != GGML_OP_ADD &&
                    n->op != GGML_OP_ROPE && n->op != GGML_OP_SCALE && n->op != GGML_OP_CPY && n->op != GGML_OP_CONT) {
                    reuse = false;
                }
            }
            if (ggml_cl_tensors_overlap(n, x)) {
                reuse = false;
            }
        }
        if (reuse) {
            backend_ctx->q8_act_reuse.push_back(mm);
        }
        prev      = j;
        prev_path = path;
        prev_x    = x;
        prev_lo   = lo;
        prev_hi   = hi;
    }
}
#endif

// An f32 -> f16 cast (ggml_cast) whose only reader is a FLASH_ATTN_EXT, as K or V, directly or
// through one view: the node is skipped and the flash attention reads the f32 source (see
// ggml_cl_fa_cast_fold). The source may be a view with strided rows (K or V taken out of one qkv
// result) when the attention reads the cast itself or a PERMUTE of it.
static void ggml_opencl_mark_fa_cast_folds(ggml_backend_opencl_context * backend_ctx, const struct ggml_cgraph * cgraph,
                                           std::vector<char> & skip_node) {
    // backwards: a later cast that is folded writes nothing, which matters to the checks of an earlier one
    for (int i = cgraph->n_nodes - 1; i >= 0; --i) {
        const ggml_tensor * cpy = cgraph->nodes[i];
        if (cpy->op != GGML_OP_CPY || skip_node[i] || cpy->type != GGML_TYPE_F16 || cpy->src[1] != cpy ||
            cpy->view_src != nullptr || (cpy->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            (cpy->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            continue;
        }
        const ggml_tensor * src = cpy->src[0];
        // a cast lists itself as a source: one more use than its readers
        if (src->type != GGML_TYPE_F32 || !ggml_is_contiguous(cpy) ||
            !ggml_are_same_shape(cpy, src) || !ggml_node_has_n_uses(cgraph, i, 2)) {
            continue;
        }
        // the repack kernels load float4s at 16-byte steps and read through a sub-buffer of the source
        const bool strided = !ggml_is_contiguous(src);
        if (strided && (src->extra == nullptr || src->nb[0] != sizeof(float) || src->nb[1] != src->nb[0] * (size_t) src->ne[0] ||
                        src->nb[1] % 16 != 0 || src->nb[2] % 16 != 0 || src->nb[3] % 16 != 0 ||
                        (((const ggml_tensor_extra_cl *) src->extra)->offset + src->view_offs) % backend_ctx->alignment != 0)) {
            continue;
        }
        const ggml_tensor * read = cpy;
        int r = ggml_opencl_next_reader(cgraph, i, cpy);
        if (r >= 0 && (cgraph->nodes[r]->op == GGML_OP_PERMUTE || cgraph->nodes[r]->op == GGML_OP_VIEW ||
                       cgraph->nodes[r]->op == GGML_OP_RESHAPE || cgraph->nodes[r]->op == GGML_OP_TRANSPOSE)) {
            const ggml_tensor * view = cgraph->nodes[r];
            if (view->view_src != cpy || (view->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, r) != 1) {
                continue;
            }
            if (strided && view->op != GGML_OP_PERMUTE) {
                continue;
            }
            read = view;
            r = ggml_opencl_next_reader(cgraph, r, view);
        }
        if (r < 0) {
            continue;
        }
        const ggml_tensor * fa = cgraph->nodes[r];
        if (fa->op != GGML_OP_FLASH_ATTN_EXT || (fa->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || fa->src[0] == read ||
            fa->src[3] == read || fa->src[4] == read || ((fa->src[1] == read) == (fa->src[2] == read))) {
            continue;
        }
        // the source now has to live until the flash attention, which reads it all before it writes
        bool safe = true;
        for (int k = i + 1; k < r && safe; ++k) {
            const ggml_tensor * n = cgraph->nodes[k];
            if (skip_node[k] || ggml_is_empty(n) || n->op == GGML_OP_NONE || n->op == GGML_OP_RESHAPE ||
                n->op == GGML_OP_VIEW || n->op == GGML_OP_PERMUTE || n->op == GGML_OP_TRANSPOSE) {
                continue;
            }
            safe = !ggml_cl_tensors_overlap(n, src);
        }
        if (!safe) {
            continue;
        }
        backend_ctx->fa_cast_folds.push_back({ cpy, false, false });
        skip_node[i] = 1;
    }
}

// Detect the MoE combine epilogue: router-weight MUL ([n_embd,k,nt] * [1,k,nt]) followed
// by k VIEWs of it and a (k-1)-long ADD reduction chain producing [n_embd, nt]. When it
// matches (and the output does not alias the inputs), the whole subgraph collapses to one
// weighted-sum-across-experts kernel.
static bool ggml_opencl_can_fuse_moe_combine(const struct ggml_cgraph * cgraph, int node_idx,
                                             const ggml_tensor ** out_final_add) {
    const ggml_tensor * mul = cgraph->nodes[node_idx];
    if (mul->op != GGML_OP_MUL) return false;
    const ggml_tensor * experts = mul->src[0];
    const ggml_tensor * weights = mul->src[1];
    if (!experts || !weights) return false;
    if (experts->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32) return false;

    const int64_t n_embd = experts->ne[0];
    const int64_t k      = experts->ne[1];
    const int64_t nt     = experts->ne[2];
    if (k < 2 || k > 64 || experts->ne[3] != 1 || n_embd % 4 != 0) return false;
    if (weights->ne[0] != 1 || weights->ne[1] != k || weights->ne[2] != nt || weights->ne[3] != 1) return false;
    if (mul->ne[0] != n_embd || mul->ne[1] != k || mul->ne[2] != nt) return false;
    // the fused kernel needs contiguous experts/weights and a contiguous 2D dst
    if (!ggml_is_contiguous(experts) || !ggml_is_contiguous(weights)) return false;

    const int n_nodes = 1 + (int)k + (int)(k - 1);  // MUL + k*VIEW + (k-1)*ADD
    // ggml_can_fuse_subgraph has a fixed idxs[32] buffer (GGML_ASSERT(count < 32));
    // k can be up to 64 here (n_nodes up to 127), so guard before we call it or the
    // host aborts. k >= 16 (n_nodes >= 32) falls back to the correct per-op path.
    if (n_nodes >= 32) return false;
    if (node_idx + n_nodes > cgraph->n_nodes) return false;

    enum ggml_op ops[1 + 64 + 63];
    int n = 0;
    ops[n++] = GGML_OP_MUL;
    for (int j = 0; j < (int)k;     ++j) ops[n++] = GGML_OP_VIEW;
    for (int j = 0; j < (int)k - 1; ++j) ops[n++] = GGML_OP_ADD;
    const int outs[] = { node_idx + n_nodes - 1 };
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, n_nodes, ops, outs, 1)) return false;

    for (int j = 0; j < (int)k; ++j) {
        const ggml_tensor * vw = cgraph->nodes[node_idx + 1 + j];
        if (vw->op != GGML_OP_VIEW || vw->src[0] != mul || vw->ne[0] != n_embd || vw->ne[1] != nt) return false;
    }
    const ggml_tensor * final_add = cgraph->nodes[node_idx + n_nodes - 1];
    if (final_add->op != GGML_OP_ADD || final_add->type != GGML_TYPE_F32 ||
        final_add->ne[0] != n_embd || final_add->ne[1] != nt || final_add->ne[2] != 1) return false;
    if (!ggml_is_contiguous(final_add)) return false;
    // CRITICAL: the fused kernel reads experts + writes final_add in one pass; bail if the
    // pool allocator overlapped the output with the (large) experts input -> would race.
    // The small weights input is copied to a private scratch in the dispatch, so its own
    // aliasing with the output is handled there and does not block the fusion.
    if (ggml_cl_tensors_overlap(experts, final_add)) return false;

    *out_final_add = final_add;
    return true;
}

// Detect the gpt-oss MoE bias+activation epilogue on the PREFILL path:
// {MUL_MAT_ID(gate), ADD_ID(gate_bias), MUL_MAT_ID(up), ADD_ID(up_bias), GLU(swiglu_oai)}.
// The two matmuls still run as their own dispatches (the prefill GEMM is the vendor's);
// what collapses is the epilogue — both add_id passes are in-place read-modify-writes of a
// tensor the GLU immediately reads again, so they are three full passes over the same
// [n_ff, n_expert_used, n_tokens] f32 tensor where one suffices.
//
// The decode counterpart is handled by the mxfp4 fused GEMV arm in ggml_opencl_can_fuse,
// which folds the matmul too; this one deliberately fires only when that cannot (ne[2] > 1).
static bool ggml_opencl_can_fuse_moe_bias_glu(const struct ggml_cgraph * cgraph, int node_idx) {
    if (node_idx + 4 >= cgraph->n_nodes) {
        return false;
    }

    const enum ggml_op mg_ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };
    const int          mg_out[] = { node_idx + 4 };
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, 5, mg_ops, mg_out, 1)) {
        return false;
    }

    const ggml_tensor * gmm = cgraph->nodes[node_idx];
    const ggml_tensor * gad = cgraph->nodes[node_idx+1];
    const ggml_tensor * umm = cgraph->nodes[node_idx+2];
    const ggml_tensor * uad = cgraph->nodes[node_idx+3];
    const ggml_tensor * glu = cgraph->nodes[node_idx+4];

    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU_OAI) {
        return false;
    }
    // Prefill only — at one token the mxfp4 arm above folds the matmul as well.
    if (gmm->src[1]->ne[2] == 1) {
        return false;
    }
    // Wiring: both matmuls share the activation and the expert selection, each add_id
    // biases its own matmul, and the GLU consumes the two biased results as separate
    // operands (so the same-buffer ne00_off/ne10_off split path is not in play).
    if (gad->src[0] != gmm || uad->src[0] != umm ||
        glu->src[0] != gad || glu->src[1] != uad ||
        umm->src[1] != gmm->src[1] || umm->src[2] != gmm->src[2]) {
        return false;
    }
    // A swapped GLU would exchange the gate/up roles the fused kernel hard-codes.
    if (ggml_get_op_params_i32(glu, 1)) {
        return false;
    }
    if (gad->type != GGML_TYPE_F32 || uad->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32) {
        return false;
    }
    if (!gad->src[1] || gad->src[1]->type != GGML_TYPE_F32 ||
        !uad->src[1] || uad->src[1]->type != GGML_TYPE_F32) {
        return false;
    }
    if (!gad->src[2] || gad->src[2]->type != GGML_TYPE_I32 || uad->src[2] != gad->src[2]) {
        return false;
    }
    // Full width on both operands: the kernel writes one output element per input pair.
    if (!ggml_are_same_shape(gad, uad) || glu->ne[0] != gad->ne[0] ||
        glu->ne[1] != gad->ne[1] || glu->ne[2] != gad->ne[2] || glu->ne[3] != gad->ne[3]) {
        return false;
    }
    if (gad->ne[3] != 1) {
        return false;
    }
    // The destination is addressed by (expert slot, token) rather than the GLU's flat row
    // walk; those agree only for a contiguous destination.
    if (!ggml_is_contiguous(glu) || !ggml_is_contiguous(gmm) || !ggml_is_contiguous(umm)) {
        return false;
    }
    return true;
}

static bool ggml_opencl_can_fuse_moe_bias_combine(const struct ggml_cgraph * cgraph, int node_idx,
                                                  const ggml_tensor ** out_final_add) {
    if (node_idx + 1 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * add = cgraph->nodes[node_idx];
    if (add->op != GGML_OP_ADD_ID) {
        return false;
    }
    const ggml_tensor * mul = cgraph->nodes[node_idx+1];
    if (mul->op != GGML_OP_MUL || mul->src[0] != add) {
        return false;
    }

    const ggml_tensor * final_add = NULL;
    if (!ggml_opencl_can_fuse_moe_combine(cgraph, node_idx+1, &final_add)) {
        return false;
    }

    const ggml_tensor * raw  = add->src[0];
    const ggml_tensor * bias = add->src[1];
    const ggml_tensor * ids  = add->src[2];
    if (!raw || !bias || !ids) {
        return false;
    }
    if (raw->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 ||
        ids->type != GGML_TYPE_I32 || add->type != GGML_TYPE_F32) {
        return false;
    }
    // The combine reads the raw matmul output with the strides it computed from the
    // add_id result, so the two must have the same layout.
    if (!ggml_are_same_shape(raw, add) || !ggml_is_contiguous(raw)) {
        return false;
    }
    if (raw->nb[1] != add->nb[1] || raw->nb[2] != add->nb[2]) {
        return false;
    }
    // ids is indexed as [expert slot, token]; the combine walks the same two axes.
    if (ids->ne[0] < add->ne[1] || ids->ne[1] < add->ne[2]) {
        return false;
    }

    // Whole-run escape check: ADD_ID + MUL + k VIEWs + (k-1) ADDs, only the last node escapes.
    const int k       = (int)add->ne[1];
    const int n_nodes = 2 + k + (k - 1);
    if (n_nodes >= 32 || node_idx + n_nodes > cgraph->n_nodes) {
        return false;
    }
    enum ggml_op ops[32];
    int n = 0;
    ops[n++] = GGML_OP_ADD_ID;
    ops[n++] = GGML_OP_MUL;
    for (int j = 0; j < k;     ++j) ops[n++] = GGML_OP_VIEW;
    for (int j = 0; j < k - 1; ++j) ops[n++] = GGML_OP_ADD;
    const int outs[] = { node_idx + n_nodes - 1 };
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, n_nodes, ops, outs, 1)) {
        return false;
    }

    *out_final_add = final_add;
    return true;
}

// The last type in the family still running ffn_gate and ffn_up as two plane
// GEMVs plus an elementwise pass. Its per-8 activation sum is shared by both
// streams, so there is four times as much to share as on IQ1_S. The family rule
// (fuse where the codebook gather is cheap) puts IQ1_M with IQ1_S and IQ2_S at
// four gathers per sub-block, but that rule is a predictor, so this default only
// stands on a measurement at both scales.
// MEASURED NEGATIVE, both of them. Llama-3.2-3B-IQ4_XS tg64 on an X2-90, arms
// repeated, and FIRED-CHECKED (the fused kernel logs ~400 dispatches in a
// 16-token run -- llama-bench hides the backend log without -v, which made the
// first check read as "never fires"):
//
//     fusion   39.98 / 39.91  ->  39.77 / 40.03   a wash, arms straddle
//     split-K  39.98          ->  39.26           -1.8%  (-2.1% with fusion on)
//
// PPL 7.2534 -> 7.2533, prefill unchanged at 843. Both DEFAULT OFF; the kernels
// stay so the result can be re-measured rather than re-derived.
//
// 🔑 WHY, and it refines the family rule. The wins on IQ1_S/IQ1_M/IQ2_S came from
// sharing COMPUTATION: each has a delta or min term multiplied by a per-block sum
// of activations, and that sum is identical for gate and up, so fusing computes it
// once instead of twice. IQ4_XS has no such term -- fusing shares only the
// activation LOAD, which is negligible against the weight traffic that dominates a
// linear quant's decode. The q4_0 precedent (+10.2%) does not transfer either:
// q4_0 is the fastest type here and therefore the most host-bound, so what it
// gained was the halved dispatch count, and IQ4_XS at 40 t/s is not there yet.
//
// ⇒ For the types still missing a fusion, ask whether it shares WORK, not just a
// load: q2_K has mins and is a candidate; q3_K, q5_K, q6_K and q8_0 do not.
static int ggml_cl_iq4xs_fuse_glu(const ggml_backend_opencl_context * backend_ctx) {
    GGML_UNUSED(backend_ctx);
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ4XS_FUSE_GLU", 0);
    return v;
}

static int ggml_cl_iq1m_fuse_glu(const ggml_backend_opencl_context * backend_ctx) {
    static const char * const e = getenv("GGML_OPENCL_IQ1M_FUSE_GLU");
    if (e && *e) {
        return atoi(e) != 0;
    }
    return backend_ctx->adreno_x2_class();
}

static int ggml_cl_iq2xxs_fuse_glu(const ggml_backend_opencl_context * backend_ctx) {
    static const char * const e = getenv("GGML_OPENCL_IQ2XXS_FUSE_GLU");
    if (e && *e) {
        return atoi(e) != 0;
    }
    return backend_ctx->adreno_x2_class();
}

// MEASURED NEGATIVE: -4.9% on Qwen3.8-27B-UD-IQ3_S. Default OFF everywhere; the
// kernel stays so the result can be re-measured instead of re-derived. See the
// kernel header for the ladder and the register-pressure hypothesis.
static int ggml_cl_iq3s_fuse_glu(const ggml_backend_opencl_context * backend_ctx) {
    GGML_UNUSED(backend_ctx);
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ3S_FUSE_GLU", 0);
    return v;
}

static int ggml_cl_iq1s_fuse_glu(const ggml_backend_opencl_context * backend_ctx) {
    static const char * const e = getenv("GGML_OPENCL_IQ1S_FUSE_GLU");
    if (e && *e) {
        return atoi(e) != 0;
    }
    return backend_ctx->adreno_x2_class();
}

static int ggml_cl_iq2s_fuse_glu(const ggml_backend_opencl_context * backend_ctx) {
    static const char * const e = getenv("GGML_OPENCL_IQ2S_FUSE_GLU");
    if (e && *e) {
        return atoi(e) != 0;
    }
    return backend_ctx->adreno_x2_class();
}

// A fused group reads its inputs while it writes its output, all in one dispatch, but the
// allocator placed that output as if the group's earlier nodes had already run: an input
// whose last reader is an earlier node of the group is free by the time the last node runs,
// so the output may be put on top of it (Qwen3.8-27B's last-layer ffn_swiglu landed exactly
// on ffn_gate/ffn_up's activation). The fused kernel then overwrites input that other
// work-groups have not read yet. Decline the fusion when the output overlaps an input.
static bool ggml_cl_fused_out_overlaps(const ggml_tensor * out, std::initializer_list<const ggml_tensor *> ins) {
    if (out == nullptr || out->data == nullptr || out->buffer == nullptr) {
        return false;
    }
    const char * o0 = (const char *) out->data;
    const char * o1 = o0 + ggml_nbytes(out);
    for (const ggml_tensor * t : ins) {
        if (t == nullptr || t->data == nullptr || t->buffer != out->buffer) {
            continue;
        }
        const char * i0 = (const char *) t->data;
        const char * i1 = i0 + ggml_nbytes(t);
        if (i0 < o1 && o0 < i1) {
            return true;
        }
    }
    return false;
}

// Fused ROPE + VIEW + SET_ROWS eligibility — mirrors ggml_cuda_should_fuse_rope_set_rows.
// f32 src → f16 dst, NORMAL/NEOX rope, i64 row indices, contiguous view that
// flattens the two rope dims, ne[3] == 1.
static bool ggml_opencl_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                  const ggml_tensor * view,
                                                  const ggml_tensor * set_rows) {
    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }
    if (rope->src[0]->type != GGML_TYPE_F32) {
        return false;
    }
    if (set_rows->type != GGML_TYPE_F16) {
        return false;
    }
    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) {
        return false;
    }
    // ggml_rope_set_offset (op_params[15]) rotates a sub-range of the row. The fused
    // rope+set_rows kernels predate it and have no n_offs argument, so they would apply
    // the full-row rotation and silently drop the offset. supports_op used to reject
    // every offset rope outright; since it stopped doing that the decline belongs here.
    if (((const int32_t *) rope->op_params)[15] != 0) {
        return false;
    }
    return true;
}

static bool ggml_opencl_can_fuse(const ggml_backend_opencl_context * backend_ctx, const struct ggml_cgraph * cgraph, int node_idx, std::initializer_list<enum ggml_op> ops) {
    // A scaled matmul gets its scale applied by ggml_cl_mul_mat_ext after the matmul;
    // a fused kernel would skip that step, so never fuse one.
    for (int k = 0; k < (int) ops.size() && node_idx + k < cgraph->n_nodes; k++) {
        const ggml_tensor * n = cgraph->nodes[node_idx + k];
        if ((n->op == GGML_OP_MUL_MAT || n->op == GGML_OP_MUL_MAT_ID) && ggml_get_src_scale(n, 0)) {
            return false;
        }
    }
    // ROPE + VIEW + SET_ROWS uses ggml_can_fuse_subgraph (the VIEW is a no-op
    // node) instead of the contiguous ggml_can_fuse below.
    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_ROPE &&
        ops.begin()[1] == GGML_OP_VIEW && ops.begin()[2] == GGML_OP_SET_ROWS) {
        const enum ggml_op rsr_ops[] = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };
        const int          rsr_out[] = { node_idx + 2 };
        if (!ggml_can_fuse_subgraph(cgraph, node_idx, 3, rsr_ops, rsr_out, 1)) {
            return false;
        }
        // The fused kernel stores rope output straight to the f16 K-cache. On a
        // device without f16 denormal support (A7X) that flush-to-zero diverges
        // from the denorm-preserving reference; the unfused path (f32 rope then
        // set_rows) avoids it. Decline the fusion there.
        if (!backend_ctx->half_denorm_support) {
            return false;
        }
        return ggml_opencl_should_fuse_rope_set_rows(
            cgraph->nodes[node_idx], cgraph->nodes[node_idx + 1], cgraph->nodes[node_idx + 2]);
    }

    // glu(mul_mat(Wg,x), mul_mat(Wu,x)) - the FFN gate/up GEMVs + GLU. This is a
    // non-linear subgraph (up does NOT consume gate), so the contiguous
    // ggml_can_fuse below rejects it; use ggml_can_fuse_subgraph with the glu as
    // the sole output and validate the edges explicitly. q4_K decode only;
    // byte-identical to the per-op path.
    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_MUL_MAT &&
        ops.begin()[1] == GGML_OP_MUL_MAT && ops.begin()[2] == GGML_OP_GLU) {
        const enum ggml_op glu_ops[] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
        const int          glu_out[] = { node_idx + 2 };
        if (!ggml_can_fuse_subgraph(cgraph, node_idx, 3, glu_ops, glu_out, 1)) {
            return false;
        }

        const ggml_tensor *gate = cgraph->nodes[node_idx];
        const ggml_tensor *up   = cgraph->nodes[node_idx+1];
        const ggml_tensor *glu  = cgraph->nodes[node_idx+2];
        if (ggml_cl_fused_out_overlaps(glu, { gate->src[1], up->src[1] })) {
            return false;
        }

        if (ggml_get_src_scale(gate, 0) || ggml_get_src_scale(up, 0)) {
            return false;
        }

        // decode GEMV path only (single token, up to 4 for q8_0); prefill GEMM is separate
        const int max_cols = gate->src[0]->type == GGML_TYPE_Q8_0 && ggml_cl_q8_0_r4_mc(backend_ctx) ? 4 : 1;
        if (gate->ne[1] > max_cols || up->ne[1] > max_cols) {
            return false;
        }
        // both projections must be q4_K (default) or q4_0, f32 activation/output.
        // q4_0 GLU fusion: default ON for validated gens (gen_level >= X1E: X1E/A8X/X2E
        // and newer), opt-in on A7X/A6X (unvalidated). Env overrides:
        // GGML_OPENCL_FUSE_MM_GLU_Q40=1 forces on, =0 forces off. q4_K stays default-on.
        const bool wg_q4_0 = gate->src[0]->type == GGML_TYPE_Q4_0;
        const bool wg_q4_k = gate->src[0]->type == GGML_TYPE_Q4_K;
        const bool wg_q8_0 = gate->src[0]->type == GGML_TYPE_Q8_0;
        if (wg_q8_0) {
            // narrow FFNs (shared experts), default on the X2E and A8X; GGML_OPENCL_FUSE_MM_GLU_Q80=0/1 forces it
            static const char * env = getenv("GGML_OPENCL_FUSE_MM_GLU_Q80");
            const bool gen_ok = backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E || backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X;
            if (env ? atoi(env) == 0 : (!gen_ok || gate->src[0]->ne[1] > 1024)) {
                return false;
            }
            if (backend_ctx->mul_mat.kernel_gemv_noshuffle_q8_0_f32_glu == nullptr || backend_ctx->adreno_wave_size != 64 || gate->src[0]->ne[1] % 4 != 0 ||
                gate->src[1]->ne[2] != 1 || gate->src[1]->ne[3] != 1 || gate->src[0]->ne[2] != 1 || gate->src[0]->ne[3] != 1) {
                return false;
            }
        }
        static const int fuse_glu_q40_env = []{ const char*e=std::getenv("GGML_OPENCL_FUSE_MM_GLU_Q40"); return (e && e[0] != '\0') ? (e[0] != '0' ? 1 : 0) : -1; }();
        const bool fuse_glu_q40_on = fuse_glu_q40_env < 0
            ? (backend_ctx->gen_level >= GEN_LEVEL_X1E)
            : (fuse_glu_q40_env == 1);
        if (wg_q4_0 && !fuse_glu_q40_on) {
            return false;
        }
        // kernel_gemv_noshuffle_q4_0_f32_glu dispatches ceil(M/2 / 64)*64 work-items in x, so
        // M % 128 != 0 leaves a padded tail. On such a grid its cross-subgroup reduce returns a
        // WRONG and run-varying result at the nsg=4 the host picks -- capping 8 -> 4 moved the
        // defect, it did not remove it. Measured on X2-90, gemma-4-26B-A4B-it-QAT-Q4_0
        // (n_ff = 2112, 2112 % 128 = 64), 128-token greedy completions:
        //     nsg=1   1 distinct / 5 runs, bit-identical to the unfused path
        //     nsg=2   1 distinct / 5 runs, bit-identical to the unfused path
        //     nsg=4   4 distinct / 5 runs, never equal to the unfused path
        // Unpadded shapes are correct at nsg=4 and were re-verified bit-identical to the
        // unfused path over 4 runs each (E4B n_ff = 10240, 12B n_ff = 15360), so only the
        // padded grid is declined.
        // Declining is also the FASTER choice here, so there is nothing to trade off:
        // tg128 unfused 37.6 vs 35.8 at the broken nsg=4 and 34.1 at a correct nsg=2.
        if (wg_q4_0 && (gate->src[0]->ne[1] % 128) != 0) {
            return false;
        }
        // Same as for q4_K below: a weight in the bin (32b-transposed) layout cannot be read
        // by the fused noshuffle GEMV, which would silently compute garbage.
        if (wg_q4_0) {
            const bool bin_g = use_q4_0_bin_kernels(backend_ctx, gate->src[0]);
            const bool bin_u = use_q4_0_bin_kernels(backend_ctx, up->src[0]);
            // both in the bin layout: the bin build of the fused kernel serves them
            if ((bin_g || bin_u) && !(bin_g && bin_u && backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_glu_bin != nullptr)) {
                return false;
            }
        }
        const bool wg_iq2_xxs = gate->src[0]->type == GGML_TYPE_IQ2_XXS;
        if (wg_iq2_xxs) {
            if (!ggml_cl_iq2xxs_fuse_glu(backend_ctx) ||
                backend_ctx->mul_mat.kernel_mul_mv_iq2_xxs_f32_flat_glu == nullptr ||
                !ggml_cl_iq2xxs_is_split(backend_ctx, gate->src[0]) ||
                !ggml_cl_iq2xxs_is_split(backend_ctx, up->src[0]) ||
                gate->src[0]->ne[0] % 256 != 0) {
                return false;
            }
        }
        const bool wg_iq3_s = gate->src[0]->type == GGML_TYPE_IQ3_S;
        if (wg_iq3_s) {
            if (!ggml_cl_iq3s_fuse_glu(backend_ctx) ||
                backend_ctx->mul_mat.kernel_mul_mv_iq3_s_f32_flat_glu == nullptr ||
                !ggml_cl_iq3s_is_split(backend_ctx, gate->src[0]) ||
                !ggml_cl_iq3s_is_split(backend_ctx, up->src[0]) ||
                gate->src[0]->ne[0] % 256 != 0) {
                return false;
            }
        }
        const bool wg_iq1_s = gate->src[0]->type == GGML_TYPE_IQ1_S;
        if (wg_iq1_s) {
            if (!ggml_cl_iq1s_fuse_glu(backend_ctx) ||
                backend_ctx->mul_mat.kernel_mul_mv_iq1_s_f32_flat_glu == nullptr ||
                !ggml_cl_iq1s_is_split(backend_ctx, gate->src[0]) ||
                !ggml_cl_iq1s_is_split(backend_ctx, up->src[0]) ||
                gate->src[0]->ne[0] % 256 != 0) {
                return false;
            }
        }
        const bool wg_iq4_xs = gate->src[0]->type == GGML_TYPE_IQ4_XS;
        if (wg_iq4_xs) {
            if (!ggml_cl_iq4xs_fuse_glu(backend_ctx) ||
                backend_ctx->mul_mat.kernel_mul_mv_iq4_xs_f32_flat_glu == nullptr ||
                !ggml_cl_iq4xs_is_split(backend_ctx, gate->src[0]) ||
                !ggml_cl_iq4xs_is_split(backend_ctx, up->src[0]) ||
                gate->src[0]->ne[0] % 256 != 0) {
                return false;
            }
        }
        const bool wg_iq1_m = gate->src[0]->type == GGML_TYPE_IQ1_M;
        if (wg_iq1_m) {
            if (!ggml_cl_iq1m_fuse_glu(backend_ctx) ||
                backend_ctx->mul_mat.kernel_mul_mv_iq1_m_f32_flat_glu == nullptr ||
                !ggml_cl_iq1m_is_split(backend_ctx, gate->src[0]) ||
                !ggml_cl_iq1m_is_split(backend_ctx, up->src[0]) ||
                gate->src[0]->ne[0] % 256 != 0) {
                return false;
            }
        }
        const bool wg_iq2_s = gate->src[0]->type == GGML_TYPE_IQ2_S;
        // IQ2_S rides the same gate. It needs the plane split (the fused kernel
        // reads planes), the R2 row pairing it was written for, and its own opt-in.
        if (wg_iq2_s) {
            if (!ggml_cl_iq2s_fuse_glu(backend_ctx) ||
                backend_ctx->mul_mat.kernel_mul_mv_iq2_s_f32_flat_glu == nullptr ||
                !ggml_cl_iq2s_is_split(backend_ctx, gate->src[0]) ||
                !ggml_cl_iq2s_is_split(backend_ctx, up->src[0]) ||
                gate->src[0]->ne[0] % 256 != 0) {
                return false;
            }
        }
        if ((!wg_q4_0 && !wg_q4_k && !wg_q8_0 && !wg_iq2_s && !wg_iq1_s && !wg_iq1_m && !wg_iq4_xs && !wg_iq2_xxs && !wg_iq3_s) ||
            up->src[0]->type != gate->src[0]->type ||
            gate->src[1]->type != GGML_TYPE_F32  || up->src[1]->type != GGML_TYPE_F32  ||
            gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32) {
            return false;
        }
        // gate and up must share the same activation and have matching shape/stride
        if (gate->src[1] != up->src[1] ||
            !ggml_are_same_shape(gate->src[0], up->src[0]) ||
            !ggml_are_same_stride(gate->src[0], up->src[0])) {
            return false;
        }
        // kernel_gemv_noshuffle_q4_k_f32_glu reads the NOSHUFFLE image layout, which is
        // only produced at set_tensor time when use_adreno_kernels() accepts the weight.
        // Below that threshold the weight stays in the plain q4_K layout and the fused
        // kernel misreads it -> defer to the per-op path. Real FFN gate/up weights are far
        // above the threshold, so production dispatch is unchanged; this closes a latent
        // gate defect, not shipping corruption.
        if (!use_adreno_kernels(backend_ctx, gate->src[0]) ||
            !use_adreno_kernels(backend_ctx, up->src[0])) {
            return false;
        }
        // GLU must read gate as src[0] and up as src[1], no swap (the fused
        // epilogue applies the activation to gate, multiplies by up)
        if (glu->src[0] != gate || glu->src[1] != up) {
            return false;
        }
        if (ggml_get_op_params_i32(glu, 1) /* swapped */) {
            return false;
        }
        // SWIGLU_OAI carries extra alpha/limit params -> not handled by the fused kernel
        if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI || ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_CLAMP) {
            return false;
        }
        // the fused kernel reads the standard noshuffle image layout; the tiled
        // layout packs weights differently -> defer those to the per-op path (q4_K only)
        if (wg_q4_k && (use_q4k_tiled(backend_ctx, gate->src[0]) || use_q4k_tiled(backend_ctx, up->src[0]))) {
            return false;
        }
        // 🔴 Decline the class the dispatcher would run at nsg=8 (see the nsg_y
        // heuristic in ggml_cl_mul_mat_q4_K_glu_fused: K >= 4096 on X2E -> 1, else
        // M % 128 != 0 -> 4, else 8). That class is the ONLY one in which the fused
        // kernel has been observed to compute wrong values, and it is not worth
        // anything to keep.
        //
        // Falcon-H1-7B-Q4_K_M (K=3072, M=12288) lands there and is WRONG -- not
        // merely non-deterministic. Decode step 0, ffn_swiglu-0 float sum vs the
        // unfused per-op path (llama-nodehash, fused kernel confirmed firing):
        //
        //     unfused      71.670833      nsg=1   71.670841   <- agrees
        //     nsg=2       -23.209502      nsg=4   -9.837156   nsg=8   75.938068
        //
        // The whole-model symptom is multilingual garbage from the first token.
        // No shape rule predicts which members of this class break: Llama-3.2-3B
        // (K=3072, M=8192) and gemma-4-E4B (K=2560, M=10240) are CORRECT at nsg=8 at
        // the same K / the same M % 128 == 0, so this is the same uncharacterised
        // defect as the q4_0 twin, not something a tighter bound can express.
        //
        // Declining costs ~nothing because the fusion does not pay in this class
        // anyway (X2-90 tg128, fused vs GGML_OPENCL_FUSE_MM_GLU=0):
        //
        //     gemma-4-E4B      25.18 vs 25.86   fusion already a 2.6% LOSS
        //     Llama-3.2-3B     46.86 vs 45.88   fusion +2.1%
        //     Falcon-H1        10.96 vs 15.06   fusion a 27% LOSS (and wrong)
        //
        // The two classes that DO pay are kept, and both are verified correct here:
        // nsg=4 (M % 128 != 0; gemma-4-26B-A4B +26.6%) and nsg=1 (K >= 4096; muse
        // +0.7%, correct by construction -- no cross-subgroup reduce at all).
        //
        // 🔴 X2E-SCOPED ON PURPOSE. Falcon-H1 was run on the rest of the Adreno fleet with
        // the fusion FIRING at the identical K=3072 M=12288 nsg=8 (confirmed via
        // GGML_OPENCL_FUSE_DEBUG, not assumed) and every one of them is COHERENT:
        //
        //     840 (A8X)  ok     740 (A7X)  ok     850 (E17)  ok     X2-90  GARBAGE
        //
        // and the decline is NOT free off X2 (Qwen3-1.7B-Q4_K_M tg64, fusion on vs off):
        // 850 0.750 -> 0.634 (-15%), 740 14.18 -> 12.96 (-8.6%). So a fleet-wide decline
        // would pay a real cost everywhere to guard a defect only this generation has.
        //
        // The structural explanations are excluded on X2E: the reduce barrier is outside
        // the divergent store, every weight/scale/activation fetch is exactly in range at
        // this shape, and clGetKernelSubGroupInfo reports sg_size=64 / sg_count=8 for the
        // 64x8 NDRange, so subgroups map one-per-row and the slid<4 activation broadcast
        // stays convergent. That leaves X2E code generation -- the same place the q4_0
        // twin's defect was never explained either. Widen this gate only on a NEW
        // measurement, and narrow it only with a mechanism.
        if (wg_q4_k && backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E &&
            gate->src[0]->ne[0] < 4096 && (gate->src[0]->ne[1] % 128) == 0) {
            return false;
        }
        // A weight in the bin (32b-transposed) layout needs the bin build of the fused kernel,
        // and gate and up must share the layout. GGML_OPENCL_Q4_K_BIN_GEMV2=0 leaves them unfused.
        {
            static const bool bin_gemv2_off = ggml_cl_env_flag_zero("GGML_OPENCL_Q4_K_BIN_GEMV2");
            const bool bin_g = use_q4_k_bin_kernels(backend_ctx, gate->src[0]);
            const bool bin_u = use_q4_k_bin_kernels(backend_ctx, up->src[0]);
            if ((bin_g || bin_u) && (bin_gemv2_off || !bin_g || !bin_u ||
                                     (backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_glu_bin == nullptr &&
                                      backend_ctx->mul_mat.kernel_gemv_q4_k_bin_r4_glu == nullptr))) {
                return false;
            }
        }
        // that noshuffle layout is only produced at set_tensor time when
        // use_adreno_kernels() accepts the weight (ne0 >= 512 && ne1 >= 512).
        // Smaller weights stay in the plain q4_K layout, which this kernel would
        // misread -> defer them to the per-op path. Real FFN gate/up weights are
        // far above the threshold, so production dispatch is unchanged.
        if (!use_adreno_kernels(backend_ctx, gate->src[0]) ||
            !use_adreno_kernels(backend_ctx, up->src[0])) {
            return false;
        }
        return true;
    }

    // glu(view(gate_up,[0:n_ff)), view(gate_up,[n_ff:2n_ff))) — the Gemma-4 MoE
    // FFN: a single mul_mat_id over the COMBINED ffn_gate_up_exps weight, then the
    // GLU on the two row-halves. Non-linear subgraph (the two views feed one GLU),
    // validated with ggml_can_fuse_subgraph (the VIEW nodes are no-ops); the fused
    // MoE GEMV applies the GLU in its epilogue. q4_K decode only; byte-identical.
    if (ops.size() == 4 && ops.begin()[0] == GGML_OP_MUL_MAT_ID &&
        ops.begin()[1] == GGML_OP_VIEW && ops.begin()[2] == GGML_OP_VIEW &&
        ops.begin()[3] == GGML_OP_GLU) {
        const enum ggml_op mg_ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_GLU };
        const int          mg_out[] = { node_idx + 3 };
        if (!ggml_can_fuse_subgraph(cgraph, node_idx, 4, mg_ops, mg_out, 1)) {
            return false;
        }

        const ggml_tensor *mmid = cgraph->nodes[node_idx];
        const ggml_tensor *vg   = cgraph->nodes[node_idx+1];
        const ggml_tensor *vu   = cgraph->nodes[node_idx+2];
        const ggml_tensor *glu  = cgraph->nodes[node_idx+3];
        if (ggml_cl_fused_out_overlaps(glu, { mmid->src[1], mmid->src[2] })) {
            return false;
        }

        // combined gate_up weight must be q4_K, f32 activation/output
        if (mmid->src[0]->type != GGML_TYPE_Q4_K ||
            mmid->src[1]->type != GGML_TYPE_F32  ||
            mmid->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32) {
            return false;
        }
        // decode GEMV path only (single token) and the noshuffle MoE layout
        if (mmid->src[1]->ne[2] != 1 || !use_adreno_moe_kernels(backend_ctx, mmid->src[0])) {
            return false;
        }
        // both GLU operands must be the gate/up halves of THIS mul_mat_id output:
        // vg = view at offset 0, vu = view at offset n_ff rows, each n_ff wide
        if (glu->src[0] != vg || glu->src[1] != vu ||
            vg->view_src != mmid || vu->view_src != mmid) {
            return false;
        }
        // mul_mat_id output ne = [2*n_ff, n_expert_used, n_tokens]; the combined
        // gate_up width is ne[0] (ne[1] is n_expert_used). build_moe_ffn splits
        // along ne[0] at offset n_ff*nb[0] (see llama-graph.cpp merged gate_up path).
        const int64_t n_ff = mmid->ne[0] / 2;
        if (mmid->ne[0] % 2 != 0 || vg->ne[0] != n_ff || vu->ne[0] != n_ff ||
            vg->view_offs != 0 || vu->view_offs != (size_t)n_ff * mmid->nb[0]) {
            return false;
        }
        if (ggml_get_op_params_i32(glu, 1) /* swapped */) {
            return false;
        }
        if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI || ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_CLAMP) {
            return false;
        }
        return true;
    }

    // glu(mul_mat_id(Wg,x,ids), mul_mat_id(Wu,x,ids)) — the separate gate/up MoE FFN
    // (qwen3-moe, granite-moe, olmoe, ...): two distinct expert weights over the same
    // activation and expert list, joined by one GLU, with no per-expert bias. Non-linear
    // subgraph (up does not consume gate), so it needs ggml_can_fuse_subgraph with the
    // GLU as sole output. q4_K, q5_K and iq4_xs, decode only, iq4_xs small batches too.
    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_MUL_MAT_ID &&
        ops.begin()[1] == GGML_OP_MUL_MAT_ID && ops.begin()[2] == GGML_OP_GLU) {
        const enum ggml_op mg_ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
        const int          mg_out[] = { node_idx + 2 };
        if (!ggml_can_fuse_subgraph(cgraph, node_idx, 3, mg_ops, mg_out, 1)) {
            return false;
        }

        const ggml_tensor *gate = cgraph->nodes[node_idx];
        const ggml_tensor *up   = cgraph->nodes[node_idx+1];
        const ggml_tensor *glu  = cgraph->nodes[node_idx+2];
        if (ggml_cl_fused_out_overlaps(glu, { gate->src[1], gate->src[2], up->src[1], up->src[2] })) {
            return false;
        }

        // both expert weights of one type, q4_K, q5_K or iq4_xs, f32 activation/output
        const ggml_type wtype = gate->src[0]->type;
        if ((wtype != GGML_TYPE_Q4_K && wtype != GGML_TYPE_Q5_K && wtype != GGML_TYPE_IQ4_XS) || up->src[0]->type != wtype ||
            gate->src[1]->type != GGML_TYPE_F32  || gate->type != GGML_TYPE_F32 ||
            up->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32) {
            return false;
        }
        // GEMV path only, more than one token for iq4_xs
        if (gate->src[1]->ne[2] != 1 &&
            (wtype != GGML_TYPE_IQ4_XS ||
             !ggml_cl_moe_small_batch(backend_ctx, gate->src[1]->ne[2], gate->src[2]->ne[0], gate->src[0]->ne[2], 16))) {
            return false;
        }
        if (wtype == GGML_TYPE_IQ4_XS) {
            // AoS experts; the kernel takes rows of 1, 2, 4 or a multiple of 8 super blocks
            const int64_t nb = gate->src[0]->ne[0] / 256;
            if (backend_ctx->mul_mat_id.kernel_mul_mv_id_iq4_xs_f32_glu2 == nullptr ||
                (nb != 1 && nb != 2 && nb != 4 && nb % 8 != 0)) {
                return false;
            }
        } else if (!use_adreno_moe_kernels(backend_ctx, gate->src[0]) || // the noshuffle MoE layout
                   !use_adreno_moe_kernels(backend_ctx, up->src[0])) {
            return false;
        }
        // both matmuls must share the activation and the expert selection
        if (up->src[1] != gate->src[1] || up->src[2] != gate->src[2]) {
            return false;
        }
        // identical weight geometry: same K and same n_ff, so one set of expert/scale
        // offsets serves both halves of the fused kernel
        if (gate->src[0]->ne[0] != up->src[0]->ne[0] ||
            gate->src[0]->ne[1] != up->src[0]->ne[1] ||
            !ggml_are_same_stride(gate->src[0], up->src[0])) {
            return false;
        }
        // the GLU must read gate as src[0] and up as src[1], unswapped
        if (glu->src[0] != gate || glu->src[1] != up ||
            ggml_get_op_params_i32(glu, 1) /* swapped */) {
            return false;
        }
        // SWIGLU_OAI carries alpha/limit params the fused epilogue does not apply
        if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI || ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_CLAMP) {
            return false;
        }
        // the fused kernel reads the plain noshuffle layout, not the tiled one
        if (wtype == GGML_TYPE_Q4_K && (use_q4k_tiled(backend_ctx, gate->src[0]) || use_q4k_tiled(backend_ctx, up->src[0]))) {
            return false;
        }
        return true;
    }

    // gpt-oss MoE FFN: {MUL_MAT_ID(gate), ADD_ID(gate_bias), MUL_MAT_ID(up),
    // ADD_ID(up_bias), GLU(swiglu_oai)} — two separate mxfp4 expert matmuls, each
    // with a per-expert bias add, joined by a single swiglu_oai. Non-linear subgraph
    // (the two add_id outputs feed one GLU), validated with ggml_can_fuse_subgraph;
    // the fused MoE GEMV folds both biases and the activation into its epilogue.
    if (ops.size() == 5 && ops.begin()[0] == GGML_OP_MUL_MAT_ID &&
        ops.begin()[1] == GGML_OP_ADD_ID && ops.begin()[2] == GGML_OP_MUL_MAT_ID &&
        ops.begin()[3] == GGML_OP_ADD_ID && ops.begin()[4] == GGML_OP_GLU) {
        const enum ggml_op mg_ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };
        const int          mg_out[] = { node_idx + 4 };
        if (!ggml_can_fuse_subgraph(cgraph, node_idx, 5, mg_ops, mg_out, 1)) {
            return false;
        }

        const ggml_tensor *gmm = cgraph->nodes[node_idx];
        const ggml_tensor *gad = cgraph->nodes[node_idx+1];
        const ggml_tensor *umm = cgraph->nodes[node_idx+2];
        const ggml_tensor *uad = cgraph->nodes[node_idx+3];
        const ggml_tensor *glu = cgraph->nodes[node_idx+4];
        if (ggml_cl_fused_out_overlaps(glu, { gmm->src[1], gmm->src[2], umm->src[1], umm->src[2], gad->src[2], uad->src[2] })) {
            return false;
        }

        if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU_OAI) {
            return false;
        }
        // mxfp4 expert weights, f32 activation/bias/output
        if (gmm->src[0]->type != GGML_TYPE_MXFP4 || umm->src[0]->type != GGML_TYPE_MXFP4 ||
            gmm->src[1]->type != GGML_TYPE_F32   || gmm->type != GGML_TYPE_F32 ||
            glu->type != GGML_TYPE_F32) {
            return false;
        }
        if (!gad->src[1] || gad->src[1]->type != GGML_TYPE_F32 ||
            !uad->src[1] || uad->src[1]->type != GGML_TYPE_F32) {
            return false;
        }
        // decode GEMV path only (single token) and the noshuffle MoE layout
        if (gmm->src[1]->ne[2] != 1 || !use_adreno_moe_kernels(backend_ctx, gmm->src[0])) {
            return false;
        }
        // wiring: both matmuls share the same activation + expert selection; each
        // add_id biases its own matmul; the GLU consumes the two biased results.
        if (gad->src[0] != gmm || uad->src[0] != umm ||
            glu->src[0] != gad || glu->src[1] != uad ||
            umm->src[1] != gmm->src[1] || umm->src[2] != gmm->src[2]) {
            return false;
        }
        // gate and up weights must share shape (same K, n_ff)
        if (gmm->src[0]->ne[0] != umm->src[0]->ne[0] ||
            gmm->src[0]->ne[1] != umm->src[0]->ne[1]) {
            return false;
        }
        return true;
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *w        = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];

        if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32) {
            return false;
        }

        // rms_norm only supports f32
        if (mul->src[0]->type != GGML_TYPE_F32 ||
            mul->src[1]->type != GGML_TYPE_F32 ||
            mul->type != GGML_TYPE_F32) {
            return false;
        }

        // if rms_norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] &&
            !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }
        // the kernel reads w as float4 and broadcasts it by whole float4s
        if (w->ne[0] % 4 != 0) {
            return false;
        }

        // rms_norm assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }
    } else if (ops.size() == 3 && ops.begin()[0] == GGML_OP_NORM && ops.begin()[1] == GGML_OP_MUL && ops.begin()[2] == GGML_OP_ADD) {
        const ggml_tensor *norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul  = cgraph->nodes[node_idx+1];
        const ggml_tensor *add  = cgraph->nodes[node_idx+2];
        const ggml_tensor *w    = mul->src[0] == norm ? mul->src[1] : mul->src[0];
        const ggml_tensor *b    = add->src[0] == mul  ? add->src[1] : add->src[0];

        // norm fusion only supports F32
        if (norm->src[0]->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32) {
            return false;
        }

        if (norm->src[0]->ne[0] % 4 != 0) {
            return false;
        }

        if (!ggml_is_contiguous(norm->src[0]) || !ggml_is_contiguous(w) || !ggml_is_contiguous(b)) {
            return false;
        }
        // the kernel writes the norm's shape and reads full w and b rows (rows may broadcast)
        if (!ggml_are_same_shape(add, norm) ||
            w->ne[0] != norm->ne[0] || b->ne[0] != norm->ne[0]) {
            return false;
        }
    } else if (ops.size() == 3 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL && ops.begin()[2] == GGML_OP_ADD) {
        // rms_norm(x) * w + b, fused. Dominant residual pattern on Gemma
        // matformers (post_attention_norm / post_ffw_norm). Mirrors the
        // RMS_NORM+MUL gate plus the residual-add operand's constraints.
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = cgraph->nodes[node_idx+2];
        const ggml_tensor *w        = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
        const ggml_tensor *b        = add->src[0] == mul      ? add->src[1] : add->src[0];

        if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32) {
            return false;
        }

        if (w->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            b->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32) {
            return false;
        }

        if (rms_norm->src[0]->ne[0] % 4 != 0) {
            return false;
        }
        // the kernel reads w as float4 and broadcasts it by whole float4s
        if (w->ne[0] % 4 != 0) {
            return false;
        }

        // if rms_norm is the B operand of mul, broadcast is not handled
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        // the residual must match the normed output shape (no add broadcast);
        // the kernel indexes the residual per-row like the norm weight.
        if (!ggml_are_same_shape(b, add)) {
            return false;
        }

        // rms_norm assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1]) ||
            !ggml_is_contiguous_rows(b)) {
            return false;
        }
    } else if (ops.size() == 4 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL &&
               ops.begin()[2] == GGML_OP_ADD && ops.begin()[3] == GGML_OP_MUL) {
        // ((rms_norm(x) * w) + residual) * s, with s a broadcast SCALAR. The
        // Gemma-4 per-layer l_out = (post_norm residual) * layer_output_scale.
        // Same constraints as the 3-op rms_norm+mul+add plus a scalar tail-mul.
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = cgraph->nodes[node_idx+2];
        const ggml_tensor *mul2     = cgraph->nodes[node_idx+3];
        const ggml_tensor *w        = mul->src[0]  == rms_norm ? mul->src[1]  : mul->src[0];
        const ggml_tensor *b        = add->src[0]  == mul      ? add->src[1]  : add->src[0];
        const ggml_tensor *s        = mul2->src[0] == add      ? mul2->src[1] : mul2->src[0];

        if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32) {
            return false;
        }

        if (w->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            b->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 ||
            s->type != GGML_TYPE_F32 || mul2->type != GGML_TYPE_F32) {
            return false;
        }

        if (rms_norm->src[0]->ne[0] % 4 != 0) {
            return false;
        }
        // the kernel reads w as float4 and broadcasts it by whole float4s
        if (w->ne[0] % 4 != 0) {
            return false;
        }

        // tail multiply must be by a single broadcast scalar; mul2 must consume add
        if (ggml_nelements(s) != 1 || !ggml_is_contiguous(s)) {
            return false;
        }
        if (mul2->src[0] != add && mul2->src[1] != add) {
            return false;
        }

        // if rms_norm is the B operand of mul, broadcast is not handled
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        // the residual must match the normed output shape (no add broadcast)
        if (!ggml_are_same_shape(b, add)) {
            return false;
        }

        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1]) ||
            !ggml_is_contiguous_rows(b)) {
            return false;
        }
    } else if (ops.size() == 4 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL &&
               ops.begin()[2] == GGML_OP_ROPE && ops.begin()[3] == GGML_OP_ROPE) {
        // rope_b(rope_a(rms_norm(x) * w)) with the two neox ropes on disjoint dim
        // ranges: the q/k norm and 2D rope of the gemma-4 vision encoder.
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor * ra       = cgraph->nodes[node_idx+2];
        const ggml_tensor * rb       = cgraph->nodes[node_idx+3];
        const ggml_tensor * x        = rms_norm->src[0];
        const ggml_tensor * w        = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];

        if (rms_norm->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
            mul->type != GGML_TYPE_F32 || ra->type != GGML_TYPE_F32 || rb->type != GGML_TYPE_F32) {
            return false;
        }
        if ((mul->src[0] != rms_norm && mul->src[1] != rms_norm) || ra->src[0] != mul || rb->src[0] != ra) {
            return false;
        }
        if (!ggml_are_same_shape(x, rb) || !ggml_are_same_shape(mul, x)) {
            return false;
        }
        // a 64-wide WG per token, one lane per pair; rows read as float4
        if (x->ne[0] % 4 != 0 || x->ne[0] < 64 || x->ne[0] > 128) {
            return false;
        }
        if (x->nb[0] != sizeof(float) || rb->nb[0] != sizeof(float) || !ggml_is_contiguous_rows(x) ||
            !ggml_is_contiguous(w) || ggml_nrows(w) != 1) {
            return false;
        }
        // no frequency factors; both plain neox with the same parameters except the offset
        if (ra->src[2] != nullptr || rb->src[2] != nullptr) {
            return false;
        }
        const int32_t * pa = (const int32_t *) ra->op_params;
        const int32_t * pb = (const int32_t *) rb->op_params;
        if (pa[2] != GGML_ROPE_TYPE_NEOX || pb[2] != GGML_ROPE_TYPE_NEOX) {
            return false;
        }
        for (int k = 1; k <= 10; k++) {
            if (k != 2 && k != 3 && pa[k] != pb[k]) {
                return false;
            }
        }
        if (!ggml_rope_get_truncate(ra) || !ggml_rope_get_truncate(rb)) {
            return false;
        }
        const int n_dims = pa[1];
        const int oa = pa[15];
        const int ob = pb[15];
        if (n_dims <= 0 || n_dims % 2 != 0 || oa % 2 != 0 || ob % 2 != 0 ||
            oa < 0 || ob < 0 || oa + n_dims > x->ne[0] || ob + n_dims > x->ne[0] ||
            (oa < ob + n_dims && ob < oa + n_dims)) {
            return false;
        }
        if (ra->src[1]->type != GGML_TYPE_I32 || rb->src[1]->type != GGML_TYPE_I32 ||
            ra->src[1]->ne[0] != x->ne[2] || rb->src[1]->ne[0] != x->ne[2]) {
            return false;
        }
    } else if (ops.size() == 3 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL && ops.begin()[2] == GGML_OP_ROPE) {
        // rope(rms_norm(x) * w), fused. The per-head Q/K norm + learned-weight
        // multiply (Gemma/Qwen q_norm/k_norm) folded into the rope kernel.
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *rope     = cgraph->nodes[node_idx+2];
        const ggml_tensor *w        = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];

        if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32) {
            return false;
        }

        // f32 source only (rope reads/writes f32 here)
        if (w->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            rope->src[0]->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
            return false;
        }

        // mul must consume the rms_norm output (so the rope sees rmsnorm(x)*w)
        if (mul->src[0] != rms_norm && mul->src[1] != rms_norm) {
            return false;
        }
        // rope must consume the mul output
        if (rope->src[0] != mul) {
            return false;
        }

        // only plain NORM / NEOX rope; mrope/vision have extra section params
        const int mode = ((const int32_t *) rope->op_params)[2];
        if ((mode & GGML_ROPE_TYPE_MROPE) || mode == GGML_ROPE_TYPE_VISION) {
            return false;
        }

        // ggml_rope_set_offset (op_params[15]) rotates a sub-range of the row. The
        // fused rms+rope kernels predate it and take no n_offs argument, so they would
        // rotate the whole row and silently drop the offset. supports_op used to reject
        // every offset rope outright; since it stopped doing that the decline is here.
        if (((const int32_t *) rope->op_params)[15] != 0) {
            return false;
        }

        // the reduction runs one 64-wide subgroup per row
        if (rms_norm->src[0]->ne[0] % 4 != 0 || rms_norm->src[0]->ne[0] < 64) {
            return false;
        }

        // if rms_norm is the B operand of mul, broadcast is not handled
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        // rms_norm assumes contiguous rows; weight indexed per element
        if (!ggml_is_contiguous_rows(rms_norm->src[0]) || !ggml_is_contiguous(w)) {
            return false;
        }

        // the kernel reads the weight as src3[i0 % ne_w0], i.e. one row broadcast
        // over every row of the norm input. A multi-row weight would silently use
        // row 0 for all rows. Real q/k_norm weights are 1-D (per head_dim).
        if (ggml_nrows(w) != 1) {
            return false;
        }
    } else if (ops.size() == 3 && ops.begin()[0] == GGML_OP_GROUP_NORM && ops.begin()[1] == GGML_OP_MUL && ops.begin()[2] == GGML_OP_ADD) {
        const ggml_tensor *gn = cgraph->nodes[node_idx];
        const ggml_tensor *mul = cgraph->nodes[node_idx+1];
        const ggml_tensor *add = cgraph->nodes[node_idx+2];
        const ggml_tensor *w   = mul->src[0] == gn ? mul->src[1] : mul->src[0];
        const ggml_tensor *b   = add->src[0] == mul ? add->src[1] : add->src[0];

        if (gn->src[0]->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32) {
            return false;
        }

        if (!ggml_is_contiguous(gn->src[0]) || !ggml_is_contiguous(w) || !ggml_is_contiguous(b)) {
            return false;
        }
        // The kernel reads w and b at the same index as the input.
        if (!ggml_are_same_shape(w, gn) || !ggml_are_same_shape(b, gn)) {
            return false;
        }
        // A shifted output can overwrite input or weight values that another group still needs.
        if ((gn->src[0]->data != add->data && ggml_cl_tensors_overlap(gn->src[0], add)) ||
            (w->data != add->data && ggml_cl_tensors_overlap(w, add))) {
            return false;
        }
    } else if (ops.size() == 2 && ops.begin()[0] == GGML_OP_MUL_MAT && ops.begin()[1] == GGML_OP_UNARY) {
        // gelu(mul_mat(W, x)) — fold a GELU activation into the f32 matmul
        // epilogue (Gemma-4 inp_gate). Scoped to the f32xf32 GEMV kernel.
        const ggml_tensor *mm  = cgraph->nodes[node_idx];
        const ggml_tensor *un  = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(un) != GGML_UNARY_OP_GELU) {
            return false;
        }
        // f32 weights + f32 activation -> kernel_mul_mat_f32_f32(_gelu) path only
        if (mm->src[0]->type != GGML_TYPE_F32 || mm->src[1]->type != GGML_TYPE_F32 ||
            mm->type != GGML_TYPE_F32 || un->type != GGML_TYPE_F32) {
            return false;
        }
        // gelu must consume the matmul output
        if (un->src[0] != mm) {
            return false;
        }
    }

    return true;
}

// UNARY(sigmoid|silu) + MUL — the gated epilogue emitted by muse-glimmer, afmoe
// and qwen3.5: either gate = sigmoid(Wg @ x) then attn_out * gate (gated
// attention), or gate = silu(Wg @ x) then y * gate (the gated delta net blocks'
// build_norm_gated). Two dispatches over a tensor of only n_embd_head_k*n_head
// elements, so the pair is almost pure launch overhead (~11% of all decode
// dispatches on muse-glimmer-30B).
//
// ggml_can_fuse already guarantees the unary has exactly one use, feeds the mul,
// and matches its shape; the checks here cover what it does not: the unary sub-op,
// f32-only, contiguity, and that the other mul operand is not a broadcast.
// GGML_OPENCL_UNARY_MUL_PROBE=2 reports why a candidate was declined (once per reason).
static void unary_mul_decline(const char * why) {
    static const int probe = []{ const char * e = getenv("GGML_OPENCL_UNARY_MUL_PROBE"); return e ? atoi(e) : 0; }();
    if (probe < 2) {
        return;
    }
    static std::set<std::string> seen;
    if (seen.insert(why).second) {
        GGML_LOG_INFO("ggml_opencl: unary+mul fusion declined: %s\n", why);
    }
}
#define UNARY_MUL_DECLINE(why) do { unary_mul_decline(why); return false; } while (0)

static bool ggml_opencl_can_fuse_unary_mul(const struct ggml_cgraph * cgraph, int node_idx) {
    if (cgraph->nodes[node_idx]->op != GGML_OP_UNARY) {
        return false;   // not a candidate at all; stay silent
    }
    const ggml_unary_op uop = ggml_get_unary_op(cgraph->nodes[node_idx]);
    if (uop != GGML_UNARY_OP_SIGMOID && uop != GGML_UNARY_OP_SILU) {
        return false;   // no fused kernel for this activation; stay silent
    }

    if (!ggml_can_fuse(cgraph, node_idx, { GGML_OP_UNARY, GGML_OP_MUL })) {
        UNARY_MUL_DECLINE("not a fusable UNARY,MUL pair (op order / extra uses / shape)");
    }

    const ggml_tensor * un  = cgraph->nodes[node_idx];
    const ggml_tensor * mul = cgraph->nodes[node_idx + 1];

    // kernel_sigmoid_mul_f32 / kernel_silu_mul_f32 are f32-only
    if (un->src[0]->type != GGML_TYPE_F32 || un->type != GGML_TYPE_F32 ||
        mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32) {
        UNARY_MUL_DECLINE("non-f32 operand");
    }

    // the fused kernel indexes all three tensors with one flat global id
    if (!ggml_is_contiguous(un->src[0]) || !ggml_is_contiguous(mul->src[0]) ||
        !ggml_is_contiguous(mul->src[1]) || !ggml_is_contiguous(mul)) {
        UNARY_MUL_DECLINE("non-contiguous operand");
    }

    // no broadcast: the mul's two operands must have identical shape. (Only the
    // unary side is shape-checked by ggml_can_fuse_ext.)
    if (!ggml_are_same_shape(mul->src[0], mul->src[1])) {
        UNARY_MUL_DECLINE("broadcast mul");
    }

    // The fused kernel reads the sigmoid's INPUT, which the per-op mul never touches.
    // Once the sigmoid is elided that input is sequentially dead, so the pool allocator
    // routinely places the mul's output right on top of it -- safe for the two separate
    // kernels, but a read/write hazard inside one.
    //
    // An EXACT alias is still safe: work-item i reads index i and writes index i, and no
    // other work-item touches that element. Only a PARTIAL overlap (different offset, or
    // a different length) can have one work-item clobber another's input, so decline just
    // that. On muse-glimmer the allocator picks the exact alias (both tensors are
    // [n_embd_head_k*n_head, n_tokens] f32, identical size), so rejecting all overlap
    // would disable the fusion on the very model it targets.
    if (ggml_cl_tensors_overlap(mul, un->src[0])) {
        const ggml_tensor_extra_cl * ed = (const ggml_tensor_extra_cl *)mul->extra;
        const ggml_tensor_extra_cl * eb = (const ggml_tensor_extra_cl *)un->src[0]->extra;
        const bool exact = ed && eb &&
                           ed->data_device == eb->data_device &&
                           (ed->offset + mul->view_offs) == (eb->offset + un->src[0]->view_offs) &&
                           ggml_nbytes(mul) == ggml_nbytes(un->src[0]);
        if (!exact) {
            UNARY_MUL_DECLINE("dst partially overlaps the sigmoid input");
        }
    }

    return true;
}

// A graph node the dispatch loop skips (no kernel): VIEW/RESHAPE/PERMUTE/etc.
static inline bool ggml_opencl_node_is_noop(const ggml_tensor * n) {
    return ggml_is_empty(n) || n->op == GGML_OP_RESHAPE || n->op == GGML_OP_TRANSPOSE ||
           n->op == GGML_OP_VIEW || n->op == GGML_OP_PERMUTE || n->op == GGML_OP_NONE;
}
// Match the Gemma-4 per-layer-embedding block (graph nodes DG48..65, one per
// layer): MUL_MAT(inp_gate q4_K) -> UNARY(gelu) -> MUL(inp_this_layer) ->
// MUL_MAT(proj q4_K) -> RMS_NORM -> MUL(post_norm) -> ADD(pe_in residual) ->
// MUL(layer_output_scale). Decode-only (single token column). The 8 nodes are
// contiguous in graph order for every layer (the one-time inp_per_layer
// precompute lives elsewhere). Highly specific wiring -> the intermediate
// outputs are private to the block, no separate use-count guard needed.
// An f32 weight with an f16 copy (see set_tensor) seen as an f16 tensor over that copy.
// Returns src0 itself when it has no copy. tmp/tmp_extra must outlive the use.
const ggml_tensor * ggml_cl_f16_shadow_view(const ggml_tensor * src0, ggml_tensor * tmp, ggml_tensor_extra_cl * tmp_extra) {
    if (src0->type != GGML_TYPE_F32 || src0->view_src != nullptr || src0->extra == nullptr ||
        ((const ggml_tensor_extra_cl *) src0->extra)->f16_shadow == nullptr) {
        return src0;
    }
    *tmp       = *src0;
    *tmp_extra = {};
    tmp_extra->data_device = ((const ggml_tensor_extra_cl *) src0->extra)->f16_shadow;
    tmp_extra->offset      = 0;
    tmp->type      = GGML_TYPE_F16;
    tmp->extra     = tmp_extra;
    tmp->view_offs = 0;
    tmp->nb[0] = sizeof(ggml_fp16_t);
    tmp->nb[1] = tmp->nb[0] * src0->ne[0];
    tmp->nb[2] = tmp->nb[1] * src0->ne[1];
    tmp->nb[3] = tmp->nb[2] * src0->ne[2];
    return tmp;
}

// gemma-4 per-layer block: MUL_MAT(inp_gate) -> GELU -> MUL(inp_this_layer) as one small
// f16 GEMV with a GELU*gate epilogue (ggml_cl_mul_mv_f16_pl). No-op view nodes between the
// ops are skipped. In the layers after the output rows are selected, a GET_ROWS that makes
// the gate sits between the GELU and the MUL; it does not depend on the GEMV, so it is run
// first. Returns the index of the MUL (the last node handled), or -1.
static int ggml_opencl_try_pl_gelu_mul(ggml_backend_t backend, const struct ggml_cgraph * cgraph, int i) {
    static const bool off = ggml_cl_env_flag_zero("GGML_OPENCL_FUSE_PL_GELU");
    if (off) {
        return -1;
    }
    int idx[4];
    int got = 0;
    for (int j = i; j < cgraph->n_nodes && got < 4; ++j) {
        if (j > i && ggml_opencl_node_is_noop(cgraph->nodes[j])) { continue; }
        idx[got++] = j;
    }
    if (got < 3) {
        return -1;
    }
    ggml_tensor * pre = nullptr; // the GET_ROWS that makes the gate, if any
    if (got == 4 && cgraph->nodes[idx[2]]->op == GGML_OP_GET_ROWS) {
        pre    = cgraph->nodes[idx[2]];
        idx[2] = idx[3];
    }
    const enum ggml_op ops[3] = { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL };
    if (!ggml_can_fuse_ext(cgraph, idx, ops, 3)) {
        return -1;
    }
    const ggml_tensor * mm  = cgraph->nodes[idx[0]];
    const ggml_tensor * un  = cgraph->nodes[idx[1]];
    ggml_tensor       * mul = cgraph->nodes[idx[2]];
    if (ggml_get_unary_op(un) != GGML_UNARY_OP_GELU || un->src[0] != mm || mul->src[0] != un) {
        return -1;
    }
    const ggml_tensor * x    = mm->src[1];
    const ggml_tensor * gate = mul->src[1];
    if (gate->type != GGML_TYPE_F32 || !ggml_is_contiguous(gate) || !ggml_are_same_shape(gate, mul)) {
        return -1;
    }
    // every work-group reads all of x, and gate[r] is read where dst[r] is written:
    // the output may not overlap either (the pool allocator can reuse a dead buffer)
    if (ggml_cl_tensors_overlap(mul, x) || ggml_cl_tensors_overlap(mul, gate)) {
        return -1;
    }
    if (pre != nullptr) {
        // run ahead of the GEMV: it must make the gate, read neither GEMV result, and
        // not land on x (x may be dead by the GET_ROWS, so its buffer can be reused)
        if (pre != gate || pre->src[0] == mm || pre->src[0] == un || pre->src[1] == mm || pre->src[1] == un ||
            ggml_cl_tensors_overlap(pre, x) || !ggml_cl_compute_forward(backend, pre)) {
            return -1;
        }
    }
    ggml_tensor          tmp;
    ggml_tensor_extra_cl tmp_extra;
    const ggml_tensor * w = ggml_cl_f16_shadow_view(mm->src[0], &tmp, &tmp_extra);
    // on a decline the caller runs the nodes one by one; an early GET_ROWS is simply redone
    return ggml_cl_mul_mv_f16_pl(backend, w, x, mul, gate) ? idx[2] : -1;
}

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
bool ggml_opencl_can_fuse_gemma4_perlayer_block(const ggml_backend_opencl_context * backend_ctx, const struct ggml_cgraph * cgraph, int i, int * out_idx) {
    // Gather the next 8 COMPUTED nodes from index i (skipping no-op VIEW/RESHAPE/
    // PERMUTE/etc nodes that sit between the block's ops, e.g. the inp_this_layer
    // view). out_idx receives their graph indices so the caller can advance past
    // the whole span (the skipped no-ops produce no kernels).
    int idx[8];
    int got = 0;
    for (int j = i; j < cgraph->n_nodes && got < 8; ++j) {
        if (ggml_opencl_node_is_noop(cgraph->nodes[j])) { continue; }
        idx[got++] = j;
    }
    if (got < 8) { return false; }

    ggml_tensor * n0 = cgraph->nodes[idx[0]]; // MUL_MAT inp_gate
    ggml_tensor * n1 = cgraph->nodes[idx[1]]; // UNARY gelu
    ggml_tensor * n2 = cgraph->nodes[idx[2]]; // MUL gate
    ggml_tensor * n3 = cgraph->nodes[idx[3]]; // MUL_MAT proj
    ggml_tensor * n4 = cgraph->nodes[idx[4]]; // RMS_NORM
    ggml_tensor * n5 = cgraph->nodes[idx[5]]; // MUL post_norm
    ggml_tensor * n6 = cgraph->nodes[idx[6]]; // ADD residual
    ggml_tensor * n7 = cgraph->nodes[idx[7]]; // MUL out_scale (= dst)

    if (n0->op != GGML_OP_MUL_MAT)  { return false; }
    if (n1->op != GGML_OP_UNARY || ggml_get_unary_op(n1) != GGML_UNARY_OP_GELU) { return false; }
    if (n2->op != GGML_OP_MUL)      { return false; }
    if (n3->op != GGML_OP_MUL_MAT)  { return false; }
    if (n4->op != GGML_OP_RMS_NORM) { return false; }
    if (n5->op != GGML_OP_MUL)      { return false; }
    if (n6->op != GGML_OP_ADD)      { return false; }
    if (n7->op != GGML_OP_MUL)      { return false; }

    // dataflow wiring (linear chain + the pe_in residual reused by ADD)
    if (n1->src[0] != n0)          { return false; }
    if (n2->src[0] != n1)          { return false; }
    if (n3->src[1] != n2)          { return false; }
    if (n4->src[0] != n3)          { return false; }
    if (n5->src[0] != n4)          { return false; }
    if (n6->src[1] != n5)          { return false; }
    if (n7->src[0] != n6)          { return false; }
    if (n6->src[0] != n0->src[1])  { return false; }   // ADD residual == inp_gate act (pe_in)

    const ggml_tensor * Wg = n0->src[0];
    const ggml_tensor * Wp = n3->src[0];
    if (Wg->type != Wp->type || !Wg->extra || !Wp->extra)         { return false; }
    const bool is_q4k = (Wg->type == GGML_TYPE_Q4_K);
    const bool is_f32 = (Wg->type == GGML_TYPE_F32);
    if (!is_q4k && !is_f32)                                       { return false; }
    if (is_q4k) {
        if (use_q4k_tiled(backend_ctx, Wg) || use_q4k_tiled(backend_ctx, Wp))               { return false; }
        // the megakernel reads the noshuffle layout; a weight in the bin layout would be misread
        if (use_q4_k_bin_kernels(backend_ctx, Wg) || use_q4_k_bin_kernels(backend_ctx, Wp)) { return false; }
        if (((ggml_tensor_extra_cl_q4_K *)Wg->extra)->q == nullptr) { return false; }
        if (((ggml_tensor_extra_cl_q4_K *)Wp->extra)->q == nullptr) { return false; }
        const int blck = ggml_blck_size(GGML_TYPE_Q4_K);           // QK_K = 256
        if (Wg->ne[0] % blck != 0 || Wp->ne[0] % blck != 0)       { return false; }
        if (n0->ne[0] % 2 != 0 || n3->ne[0] % 2 != 0)             { return false; }  // 2 outputs / fiber (q4_K)
    } else { // f32
        if (!ggml_is_contiguous(Wg) || !ggml_is_contiguous(Wp))   { return false; }
    }
    if (Wp->ne[0] != n0->ne[0])                                   { return false; }  // proj K == inp_gate M (n_pl)
    if (n0->ne[1] != 1)                                           { return false; }  // decode: 1 token column
    if (n7->type != GGML_TYPE_F32)                               { return false; }
    for (int k = 0; k < 8; ++k) { out_idx[k] = idx[k]; }
    return true;
}

void ggml_opencl_op_gemma4_perlayer_block(ggml_backend_t backend, const struct ggml_cgraph * cgraph, const int * idx) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor * n_gate_mm = cgraph->nodes[idx[0]];  // MUL_MAT inp_gate
    ggml_tensor * n_mul_g   = cgraph->nodes[idx[2]];  // MUL gate
    ggml_tensor * n_proj_mm = cgraph->nodes[idx[3]];  // MUL_MAT proj
    ggml_tensor * n_rms     = cgraph->nodes[idx[4]];  // RMS_NORM
    ggml_tensor * n_mul_wn  = cgraph->nodes[idx[5]];  // MUL post_norm
    ggml_tensor * n_out     = cgraph->nodes[idx[7]];  // MUL out_scale (= dst)

    const ggml_tensor * Wg     = n_gate_mm->src[0];   // inp_gate weight
    const ggml_tensor * x_t    = n_gate_mm->src[1];   // pe_in [D]
    const ggml_tensor * gate_t = n_mul_g->src[1];     // inp_this_layer [n_pl]
    const ggml_tensor * Wp     = n_proj_mm->src[0];   // proj weight
    const ggml_tensor * wn_t   = n_mul_wn->src[1];    // per_layer_post_norm [D]
    const ggml_tensor * os_t   = n_out->src[1];       // layer_output_scale [D]
    const bool is_f32 = (Wg->type == GGML_TYPE_F32);

    ggml_tensor_extra_cl * ex_x   = (ggml_tensor_extra_cl *) x_t->extra;
    ggml_tensor_extra_cl * ex_gate = (ggml_tensor_extra_cl *) gate_t->extra;
    ggml_tensor_extra_cl * ex_wn  = (ggml_tensor_extra_cl *) wn_t->extra;
    ggml_tensor_extra_cl * ex_os  = (ggml_tensor_extra_cl *) os_t->extra;
    ggml_tensor_extra_cl * ex_out = (ggml_tensor_extra_cl *) n_out->extra;

    const int D    = (int) n_proj_mm->ne[0];          // 2560
    const int n_pl = (int) n_gate_mm->ne[0];          // 256

    float eps = 0.0f;
    memcpy(&eps, n_rms->op_params, sizeof(float));

    static int dbg = 0;
    if (getenv("GGML_OPENCL_MEGA_DEBUG") && dbg < 3) {
        dbg++;
        fprintf(stderr, "[MEGA] call#%d f32=%d D=%d n_pl=%d eps=%g | Wg='%s'(%lldx%lld) x='%s'(%lldx%lld) gate='%s' Wp='%s'(%lldx%lld) wn='%s' os='%s' out='%s'\n",
            dbg, (int)is_f32, D, n_pl, eps,
            Wg->name,(long long)Wg->ne[0],(long long)Wg->ne[1],
            x_t->name,(long long)x_t->ne[0],(long long)x_t->ne[1], gate_t->name,
            Wp->name,(long long)Wp->ne[0],(long long)Wp->ne[1],
            wn_t->name, os_t->name, n_out->name);
    }

    const cl_ulong off_x   = ex_x->offset   + x_t->view_offs;
    const cl_ulong off_gate = ex_gate->offset + gate_t->view_offs;
    const cl_ulong off_wn  = ex_wn->offset   + wn_t->view_offs;
    const cl_ulong off_os  = ex_os->offset   + os_t->view_offs;
    const cl_ulong off_out = ex_out->offset  + n_out->view_offs;

    // scratch (y1[n_pl] | y2[n_pl] | y3[D]) + 3 grid-barrier counters (pre-zeroed)
    backend_ctx->prealloc_mega_pl_scratch.allocate(backend_ctx->context, (size_t)(2 * n_pl + D) * sizeof(float));
    backend_ctx->prealloc_mega_pl_counters.allocate(backend_ctx->context, 3 * sizeof(cl_int));
    cl_mem scratch  = backend_ctx->prealloc_mega_pl_scratch.buffer;
    cl_mem counters = backend_ctx->prealloc_mega_pl_counters.buffer;
    const cl_int zero = 0;
    CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, counters, &zero, sizeof(cl_int), 0, 3 * sizeof(cl_int), 0, NULL, NULL));

    // Persistent-threads grid: the software grid barrier REQUIRES every launched
    // WG to be concurrently resident (OpenCL gives no independent-forward-progress
    // guarantee — a non-resident WG never reaches the barrier, so the resident WGs
    // spin forever -> GPU hang/TDR -> garbage). Concurrent capacity = (CU count) x
    // (WGs per CU), where WGs/CU is bounded by TWO per-CU hardware limits (X2-90,
    // measured): <=16 concurrent SUBGROUPS/CU (register-file bound) AND <=8 WGs/CU.
    //   nsg=8 (8 sg/WG): 16/8 = 2 WG/CU -> 16*2 = 32 WG cap (R<=32 OK, R>=33 hangs)
    //   nsg=4 (4 sg/WG): 16/4 = 4 WG/CU -> ~64 WG cap
    //   nsg=2 (2 sg/WG): hits BOTH (8 WG/CU, 16 sg/CU) -> ~128 WG cap
    // Device ceiling = 16 CU x 16 sg/CU = 256 concurrent subgroups regardless.
    // Default R = reported CU count (always safe; lower R is also the less-bad perf
    // point). GGML_OPENCL_MEGA_R overrides (do NOT exceed the cap for the chosen nsg
    // -- near-cap configs are also TDR-flaky under sustained load).
    static const size_t cu = [backend_ctx]{
        cl_uint n = 0;
        clGetDeviceInfo(backend_ctx->device, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(n), &n, NULL);
        if (getenv("GGML_OPENCL_MEGA_DEBUG")) fprintf(stderr, "[MEGA] CL_DEVICE_MAX_COMPUTE_UNITS=%u (concurrent-WG cap = 1 WG/CU)\n", n);
        return (size_t)(n ? n : 16);
    }();
    static const size_t R   = []{ const char* e = getenv("GGML_OPENCL_MEGA_R");   return e && atoi(e) > 0 ? (size_t)atoi(e) : (size_t)0; }();
    const size_t        Reff = R ? R : cu;
    static const size_t nsg = []{ const char* e = getenv("GGML_OPENCL_MEGA_NSG"); return e && atoi(e) > 0 ? (size_t)atoi(e) : (size_t)8;   }();
    size_t local_work_size[3]  = { 64, nsg, 1 };
    size_t global_work_size[3] = { Reff * 64, nsg, 1 };

    if (is_f32) {
        // F32-weight variant (E4B per-layer weights are stored f32).
        ggml_tensor_extra_cl * ex_gw = (ggml_tensor_extra_cl *) Wg->extra;
        ggml_tensor_extra_cl * ex_pw = (ggml_tensor_extra_cl *) Wp->extra;
        const cl_ulong off_gw = ex_gw->offset + Wg->view_offs;
        const cl_ulong off_pw = ex_pw->offset + Wp->view_offs;
        cl_kernel kernel = backend_ctx->mul_mat.kernel_gemma4_perlayer_block_f32;
        int a = 0;
        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &ex_gw->data_device));
        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &off_gw));
        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &ex_pw->data_device));
        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &off_pw));
        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &ex_x->data_device));
        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &off_x));
        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &ex_gate->data_device));
        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &off_gate));
        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &ex_wn->data_device));
        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &off_wn));
        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &ex_os->data_device));
        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &off_os));
        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &ex_out->data_device));
        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &off_out));
        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &scratch));
        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &counters));
        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_int),   &D));
        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_int),   &n_pl));
        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_float), &eps));
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, n_out);
        return;
    }

    // q4_K-weight variant: images over the two weight buffers (noshuffle 4*M
    // layout; width = M*K/2/4).
    ggml_tensor_extra_cl_q4_K * eg = (ggml_tensor_extra_cl_q4_K *) Wg->extra;
    ggml_tensor_extra_cl_q4_K * ep = (ggml_tensor_extra_cl_q4_K *) Wp->extra;
    const cl_uchar mask_d6 = 0x3F, mask_d4 = 0x0F, mask_hi2 = 0xC0;
    cl_int err;
    cl_image_format img_fmt = { CL_R, CL_UNSIGNED_INT32 };
    cl_image_desc   img_desc;
    cl_mem g_img = nullptr, p_img = nullptr;
    memset(&img_desc, 0, sizeof(img_desc));
    img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    img_desc.image_width = (size_t) Wg->ne[1] * Wg->ne[0] / 2 / 4;
    img_desc.buffer      = eg->q;
    CL_CHECK((g_img = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));
    memset(&img_desc, 0, sizeof(img_desc));
    img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    img_desc.image_width = (size_t) Wp->ne[1] * Wp->ne[0] / 2 / 4;
    img_desc.buffer      = ep->q;
    CL_CHECK((p_img = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

    cl_kernel kernel = backend_ctx->mul_mat.kernel_gemma4_perlayer_block;
    int a = 0;
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &g_img));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &eg->d));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &eg->dm));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &eg->s));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &p_img));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &ep->d));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &ep->dm));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &ep->s));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &ex_x->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &off_x));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &ex_gate->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &off_gate));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &ex_wn->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &off_wn));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &ex_os->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &off_os));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &ex_out->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &off_out));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &scratch));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &counters));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_int),   &D));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_int),   &n_pl));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_float), &eps));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_uchar), &mask_d6));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_uchar), &mask_d4));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_uchar), &mask_hi2));
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, n_out);

    CL_CHECK(clReleaseMemObject(g_img));
    CL_CHECK(clReleaseMemObject(p_img));
}
#endif
static int  ggml_opencl_try_gdn_cache_fusion(const ggml_cgraph * cgraph, int node_idx,
                                             ggml_opencl_gdn_fused_cache & cache);
static int  ggml_opencl_try_gdn_state_fusion(const ggml_cgraph * cgraph, int node_idx,
                                             ggml_opencl_gdn_fused_cache & cache);
static void ggml_opencl_mark_gdn_state_fusions(const ggml_cgraph * cgraph, std::vector<char> & skip_node);
void ggml_cl_gated_delta_net_impl(ggml_backend_t backend, ggml_tensor * dst,
                                         const ggml_opencl_gdn_fused_cache * cache);

// A run of consecutive f32 cpy nodes that move one shape between fixed byte
// steps of the same two buffers, dispatched as a single launch. Defined with
// the cpy op.
static int  ggml_opencl_try_cpy_slots(ggml_backend_opencl_context * backend_ctx,
                                      const ggml_cgraph * cgraph, int node_idx, int * last_idx);
static void ggml_cl_cpy_slots(ggml_backend_t backend, const ggml_cgraph * cgraph, int node_idx, int last_idx, int n_slots);

// Count the run of f32 -> f32 cpy nodes starting at node_idx that copy the same
// shape with the same strides, from the same source buffer to the same destination
// buffer, with both byte offsets advancing by a constant step per node. Such a run
// is one kernel_cpy_f32_f32_pack_slots launch. Destination regions must be disjoint
// and must not overlap any source region of the run, so that the order the slots
// execute in cannot change the result. Returns the run length (1 = no fusion).
static int ggml_opencl_try_cpy_slots(ggml_backend_opencl_context * backend_ctx,
                                     const ggml_cgraph * cgraph, int node_idx, int * last_idx) {
    *last_idx = node_idx;
    if (backend_ctx->cpy.kernel_cpy_f32_f32_pack_slots == nullptr) {
        return 1;
    }
    const ggml_tensor * first = cgraph->nodes[node_idx];
    const ggml_tensor * s0    = first->src[0];
    const ggml_tensor * d0    = first->src[1];
    if (first->op != GGML_OP_CPY || s0 == nullptr || d0 == nullptr ||
        s0->type != GGML_TYPE_F32 || d0->type != GGML_TYPE_F32 ||
        s0->extra == nullptr || d0->extra == nullptr ||
        s0->ne[0] >= 32 || ggml_nelements(s0) != ggml_nelements(d0)) {
        return 1;
    }
    const ggml_tensor_extra_cl * es0 = (const ggml_tensor_extra_cl *) s0->extra;
    const ggml_tensor_extra_cl * ed0 = (const ggml_tensor_extra_cl *) d0->extra;
    const cl_long off_s0 = (cl_long) (es0->offset + s0->view_offs);
    const cl_long off_d0 = (cl_long) (ed0->offset + d0->view_offs);
    const cl_long bytes  = (cl_long) ggml_nbytes(d0);

    cl_long step_s = 0, step_d = 0;
    int n = 1;
    int last = node_idx;
    for (int j = node_idx + 1; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        if (node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_PERMUTE ||
            node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_NONE) {
            continue;  // the views each cpy reads and writes sit between them; no work
        }
        if (node->op != GGML_OP_CPY || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            break;
        }
        const ggml_tensor * s = node->src[0];
        const ggml_tensor * d = node->src[1];
        if (s == nullptr || d == nullptr || s->type != GGML_TYPE_F32 || d->type != GGML_TYPE_F32 ||
            s->extra == nullptr || d->extra == nullptr ||
            !ggml_are_same_shape(s, s0) || !ggml_are_same_shape(d, d0) ||
            !ggml_are_same_stride(s, s0) || !ggml_are_same_stride(d, d0)) {
            break;
        }
        const ggml_tensor_extra_cl * es = (const ggml_tensor_extra_cl *) s->extra;
        const ggml_tensor_extra_cl * ed = (const ggml_tensor_extra_cl *) d->extra;
        if (es->data_device != es0->data_device || ed->data_device != ed0->data_device) {
            break;
        }
        const cl_long ds = (cl_long) (es->offset + s->view_offs) - off_s0;
        const cl_long dd = (cl_long) (ed->offset + d->view_offs) - off_d0;
        if (n == 1) {
            step_s = ds;
            step_d = dd;
            if (step_d == 0 || (step_d < 0 ? -step_d : step_d) < bytes) {
                break;  // destination slots overlap
            }
        } else if (ds != (cl_long) n * step_s || dd != (cl_long) n * step_d) {
            break;
        }
        n++;
        last = j;
    }
    if (n < 2) {
        return 1;
    }
    if (es0->data_device == ed0->data_device) {
        // same buffer: the union of the source spans must not touch the union of
        // the destination spans
        const cl_long s_lo = off_s0 + (step_s < 0 ? (n - 1) * step_s : 0);
        const cl_long s_hi = off_s0 + (step_s > 0 ? (n - 1) * step_s : 0) + (cl_long) ggml_nbytes(s0);
        const cl_long d_lo = off_d0 + (step_d < 0 ? (n - 1) * step_d : 0);
        const cl_long d_hi = off_d0 + (step_d > 0 ? (n - 1) * step_d : 0) + bytes;
        if (s_lo < d_hi && d_lo < s_hi) {
            return 1;
        }
    }
    *last_idx = last;
    return n;
}

static void ggml_cl_cpy_slots(ggml_backend_t backend, const ggml_cgraph * cgraph, int node_idx, int last_idx, int n_slots) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

    const ggml_tensor * first = cgraph->nodes[node_idx];
    const ggml_tensor * last  = cgraph->nodes[last_idx];
    const ggml_tensor * src0  = first->src[0];
    const ggml_tensor * src1  = first->src[1];

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);

    const ggml_tensor_extra_cl * extra0 = (const ggml_tensor_extra_cl *) src0->extra;
    const ggml_tensor_extra_cl * extra1 = (const ggml_tensor_extra_cl *) src1->extra;
    const ggml_tensor_extra_cl * extra0l = (const ggml_tensor_extra_cl *) last->src[0]->extra;
    const ggml_tensor_extra_cl * extra1l = (const ggml_tensor_extra_cl *) last->src[1]->extra;

    const cl_ulong offset0 = extra0->offset + src0->view_offs;
    const cl_ulong offset1 = extra1->offset + src1->view_offs;
    const cl_long  step0   = ((cl_long) (extra0l->offset + last->src[0]->view_offs) - (cl_long) offset0) / (n_slots - 1);
    const cl_long  step1   = ((cl_long) (extra1l->offset + last->src[1]->view_offs) - (cl_long) offset1) / (n_slots - 1);

    cl_kernel kernel = backend_ctx->cpy.kernel_cpy_f32_f32_pack_slots;
    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne03));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb00));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne10));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne11));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne13));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong), &nb10));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(cl_long),  &step0));
    CL_CHECK(clSetKernelArg(kernel, 21, sizeof(cl_long),  &step1));

    // One row per work item for short rows. The row-per-thread-group rule below maps ne00
    // work items to a row, so with the delta-net conv window (ne00 = 3) the row indexing
    // runs three times per row and the workgroup is 63 wide -- not a whole wave. A work
    // item per row touches the same cache lines with a third of the index arithmetic and
    // a 64-wide workgroup. GGML_OPENCL_CPY_SLOTS_FAST=0 restores the original geometry
    // and addressing, for A/B.
    static const bool cpy_slots_fast = []{
        const char * e = getenv("GGML_OPENCL_CPY_SLOTS_FAST");
        return !(e && atoi(e) == 0);
    }();

    // same row mapping as the single-slot pack kernel, slots on the second dimension
    const int maxwg = (int) backend_ctx->get_kernel_workgroup_size(kernel);
    const int base  = MIN(64, maxwg);
    const int tpr   = (cpy_slots_fast && ne00 <= 4) ? 1 : MIN(ne00, base);
    const int rpw   = MAX(1, base / tpr);
    const int lsz   = tpr * rpw;
    const int nrows = ne01*ne02*ne03;
    const int nwg   = (nrows + rpw - 1) / rpw;

    // The destination of these snapshots is a flat tensor: nrows*ne00 fits in its first
    // dimension with a one-float stride, so the row unflatten in the kernel collapses to
    // i0 = row*ne00. Say so and the kernel skips two emulated 64-bit divides per row.
    const cl_int dst_flat = (cpy_slots_fast && nb10 == sizeof(float) &&
                             (cl_long) nrows * ne00 <= (cl_long) ne10) ? 1 : 0;

    CL_CHECK(clSetKernelArg(kernel, 22, sizeof(int),      &tpr));
    CL_CHECK(clSetKernelArg(kernel, 23, sizeof(int),      &dst_flat));

    size_t global_work_size[] = {(size_t) nwg*lsz, (size_t) n_slots, 1};
    size_t local_work_size[]  = {(size_t) lsz, 1, 1};

    if (getenv("GGML_OPENCL_CPY_PROBE")) {
        fprintf(stderr, "[CPY-PROBE] slots n=%d ne00=%d rows=%d tpr=%d lsz=%d nwg=%d flat=%d "
                        "src nb00=%llu nb01=%llu  dst ne0=%d nb0=%llu nb1=%llu\n",
                n_slots, ne00, nrows, tpr, lsz, nwg, dst_flat,
                (unsigned long long) nb00, (unsigned long long) nb01,
                ne10, (unsigned long long) nb10, (unsigned long long) nb11);
        fflush(stderr);
    }
    backend_ctx->enqueue_ndrange_kernel(kernel, 2, global_work_size, local_work_size, src1);
}

// gated_delta_net -> cpy(snapshot tail -> recurrent cache): have the kernel write
// its K state snapshots straight into the cache (slot s -> rollback group s, slot
// 0 newest) and skip the cpy. Mirrors ggml_cuda_try_gdn_cache_fusion. On a
// width-w verify batch the cpy moves w*S_v*S_v*H_v floats per layer (24 MB at
// w=8 on Qwen3.8-27B) that the kernel has just written; this is pure traffic.
// Returns the number of nodes to skip after the gdn (0 = no fusion).
static int ggml_opencl_try_gdn_cache_fusion(const ggml_cgraph * cgraph, int node_idx,
                                            ggml_opencl_gdn_fused_cache & cache) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel leaves the snapshot tail unwritten, so gdn must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0);
    const int64_t       n_written = std::min<int64_t>(n_tokens, K);

    // the snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // the snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_is_empty(n) || n->op == GGML_OP_RESHAPE || n->op == GGML_OP_TRANSPOSE ||
            n->op == GGML_OP_VIEW || n->op == GGML_OP_PERMUTE || n->op == GGML_OP_NONE) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view with the per-seq stride the kernel assumes
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->extra == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    const cl_ulong slot_stride = K > 1 ? (cl_ulong) (dst->nb[2] / sizeof(float)) : 0;
    // the kernel forms slot*stride + D*n_seqs as a uint
    if (slot_stride * (cl_ulong) K + (cl_ulong) D * n_seqs > (cl_ulong) UINT32_MAX) {
        return 0;
    }

    cache.view        = dst;
    cache.slot_stride = slot_stride;
    return skip;
}

// gated_delta_net whose input state is get_rows(cache, ids) (reshaped): the
// kernel can read cache row ids[0] in place. Single sequence only: every row
// the kernel writes (the new state and its rollback snapshots) then belongs to
// that one sequence, and each lane reads exactly the elements it may later
// write, so no read can observe another workgroup's write. With several
// sequences in the batch, ids[a] may name the row sequence b is about to
// write (llama's recurrent memory swaps cells through exactly this
// indirection), and the unfused gather-before-write order is what makes that
// correct. Returns the get_rows node's index (it sits a few nodes before the
// gdn) with cache.state_* filled in, or -1. The caller still has to make sure
// nothing else consumes the gathered state and nothing writes the cache in
// between; see ggml_opencl_mark_gdn_state_fusions.
static int ggml_opencl_try_gdn_state_fusion(const ggml_cgraph * cgraph, int node_idx,
                                            ggml_opencl_gdn_fused_cache & cache) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    if (gdn->op != GGML_OP_GATED_DELTA_NET) {
        return -1;
    }
    const ggml_tensor * src_v = gdn->src[2];
    const ggml_tensor * st    = gdn->src[5];
    const int64_t       D     = src_v->ne[0] * src_v->ne[0] * src_v->ne[1];
    const int64_t n_seqs      = src_v->ne[3];
    if (n_seqs != 1) {
        return -1;
    }

    // st is a reshape of the get_rows result (no offset)
    if (st == nullptr || st->op != GGML_OP_RESHAPE || st->view_src == nullptr || st->view_offs != 0 ||
        (st->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return -1;
    }
    const ggml_tensor * gr = st->view_src;
    // llama's build_rs gathers all n_rs states with one get_rows and hands the
    // gdn a view of its first n_seqs rows: reshape(view(get_rows)). Accept that
    // single offset-0 view, or the reshape straight on the get_rows.
    const ggml_tensor * mid = st->src[0];
    if (mid != gr && (mid == nullptr || mid->op != GGML_OP_VIEW || mid->src[0] != gr || mid->view_offs != 0 ||
                      (mid->flags & GGML_TENSOR_FLAG_OUTPUT))) {
        return -1;
    }
    if (gr->op != GGML_OP_GET_ROWS || gr->type != GGML_TYPE_F32 || (gr->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        gr->ne[0] != D || gr->ne[1] != n_seqs || gr->ne[2] != 1 || gr->ne[3] != 1) {
        return -1;
    }
    const ggml_tensor * rows = gr->src[0];
    const ggml_tensor * ids  = gr->src[1];
    if (rows == nullptr || ids == nullptr || rows->extra == nullptr || ids->extra == nullptr ||
        rows->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
        rows->ne[0] != D || rows->ne[2] != 1 || rows->ne[3] != 1 ||
        rows->nb[0] != sizeof(float) || rows->nb[1] % sizeof(float) != 0 ||
        ids->ne[0] != n_seqs || ids->ne[1] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        ids->nb[0] != sizeof(int32_t)) {
        return -1;
    }
    // the get_rows node precedes the gdn by a handful of nodes
    int gr_idx = -1;
    for (int j = node_idx - 1; j >= 0 && j >= node_idx - 64; --j) {
        if (cgraph->nodes[j] == gr) {
            gr_idx = j;
            break;
        }
    }
    if (gr_idx < 0) {
        return -1;
    }
    cache.state_rows       = rows;
    cache.state_ids        = ids;
    cache.state_row_stride = (cl_ulong) (rows->nb[1] / sizeof(float));
    return gr_idx;
}

// Mark the get_rows nodes that ggml_opencl_try_gdn_state_fusion folds into a
// gdn, provided (a) the gathered state has no other consumer in the graph (the
// gdn and the reshape between them are the only allowed users; any other node
// or view that touches either tensor keeps the get_rows), and (b) nothing writes
// the cache between the get_rows and the gdn: llama's build_rs copies the
// "extra" recurrent states (cells beyond the batch's own) right after the
// gather, and a fused gdn would read those rows after that copy instead of
// before it.
static void ggml_opencl_mark_gdn_state_fusions(const ggml_cgraph * cgraph, std::vector<char> & skip_node) {
    struct cand { int gr_idx; int gdn_idx; const ggml_tensor * gdn; const ggml_tensor * st; const ggml_tensor * ids; bool ok; };
    std::vector<cand> cands;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op != GGML_OP_GATED_DELTA_NET) {
            continue;
        }
        ggml_opencl_gdn_fused_cache cache;
        const int gr_idx = ggml_opencl_try_gdn_state_fusion(cgraph, i, cache);
        if (gr_idx < 0) {
            continue;
        }
        // (b): a non-empty node between the two that is a view into the cache
        // (cpy, set_rows and in-place ops all are) writes it
        const ggml_tensor * rows       = cache.state_rows;
        const ggml_tensor * cache_base = rows->view_src ? rows->view_src : rows;
        bool cache_written = false;
        for (int j = gr_idx + 1; j < i && !cache_written; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (n->op == GGML_OP_VIEW || n->op == GGML_OP_RESHAPE || n->op == GGML_OP_PERMUTE ||
                n->op == GGML_OP_TRANSPOSE || n->op == GGML_OP_NONE || ggml_is_empty(n)) {
                continue;
            }
            cache_written = n->view_src == cache_base;
        }
        if (!cache_written) {
            cands.push_back({ gr_idx, i, node, node->src[5], cache.state_ids, true });
        }
    }
    if (cands.empty()) {
        return;
    }
    // (c) the ids stay allocated until the gdn reads them. The allocator frees a
    // tensor after its last consumer in the graph, and with the get_rows skipped
    // that consumer can be the get_rows itself: on the last delta-net layer the
    // ids are then reused for the tensors computed between the two, and the gdn
    // reads a stale row index (an out-of-bounds read that hung the GPU on
    // Qwen3.5-35B-A3B at -ub 1). Keep the fusion only when a later node reads the
    // ids too.
    std::unordered_map<const ggml_tensor *, int> ids_last_use;
    for (const cand & cd : cands) {
        ids_last_use[cd.ids] = -1;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        for (int k = 0; k < GGML_MAX_SRC && node->src[k] != nullptr; ++k) {
            const ggml_tensor * s = node->src[k];
            auto it = ids_last_use.find(s->view_src ? s->view_src : s);
            if (it != ids_last_use.end()) {
                it->second = i;
            }
        }
    }
    for (cand & cd : cands) {
        if (ids_last_use[cd.ids] <= cd.gdn_idx) {
            cd.ok = false;
        }
    }
    // get_rows result, the optional view between it and the reshape, and the reshape -> cand
    std::unordered_map<const ggml_tensor *, size_t> owner;
    for (size_t c = 0; c < cands.size(); ++c) {
        owner[cgraph->nodes[cands[c].gr_idx]] = c;
        owner[cands[c].st] = c;
        owner[cands[c].st->src[0]] = c;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        // a zero-element node reads and writes nothing: build_rs's view of the
        // extra states and its cpy are empty whenever n_rs == n_seqs
        if (ggml_is_empty(node)) {
            continue;
        }
        if (node->view_src != nullptr) {
            auto it = owner.find(node->view_src);
            if (it != owner.end() && node != cands[it->second].st && node != cands[it->second].st->src[0]) {
                cands[it->second].ok = false;
            }
        }
        for (int k = 0; k < GGML_MAX_SRC && node->src[k] != nullptr; ++k) {
            auto it = owner.find(node->src[k]);
            if (it == owner.end()) {
                continue;
            }
            const cand & cd = cands[it->second];
            if (!(node == cd.gdn && k == 5) && !(node == cd.st) && !(node == cd.st->src[0])) {
                cands[it->second].ok = false;
            }
        }
    }
    for (const cand & cd : cands) {
        if (cd.ok) {
            skip_node[cd.gr_idx] = 1;
        }
    }
}

// q4_0 variant of the fused gate+up decode GEMV + GLU. Same structure as the q4_K
// version minus the min/6-bit-scale machinery (q4_0 has only a per-block d scale).
void ggml_cl_mul_mat_iq2_xxs_glu_fused(ggml_backend_t backend, ggml_tensor * gate_tensor, ggml_tensor * up_tensor, ggml_tensor * glu_tensor) {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    GGML_ASSERT(gate_tensor && up_tensor && glu_tensor);
    const ggml_tensor * Wg   = gate_tensor->src[0];
    const ggml_tensor * Wu   = up_tensor->src[0];
    const ggml_tensor * src1 = gate_tensor->src[1];
    const ggml_tensor * dst  = glu_tensor;
    GGML_ASSERT(Wg && Wg->extra); GGML_ASSERT(Wu && Wu->extra);
    GGML_ASSERT(src1 && src1->extra); GGML_ASSERT(dst && dst->extra);

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    ggml_tensor_extra_cl        * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl        * extrad = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl_iq2_xxs * ex_g = (ggml_tensor_extra_cl_iq2_xxs *)Wg->extra;
    ggml_tensor_extra_cl_iq2_xxs * ex_u = (ggml_tensor_extra_cl_iq2_xxs *)Wu->extra;

    const cl_ulong offset1 = extra1->offset + src1->view_offs;
    const cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int ne00 = Wg->ne[0];
    const int ne01 = Wg->ne[1];
    const int ne10 = src1->ne[0];
    const int ne0  = dst->ne[0];
    const int ne11 = src1->ne[1];
    const int glu_op = (int)ggml_get_glu_op(dst);

    cl_kernel fk  = backend_ctx->mul_mat.kernel_mul_mv_iq2_xxs_f32_flat_glu;
    const int nsg = backend_ctx->iq2xxs_mv_nsg_eff;

    cl_int ai = 0;
    cl_uint iq2xxs_y_off = 0;
    cl_mem  iq2xxs_y_img = ggml_cl_iq2xxs_mv_aimg(backend_ctx)
        ? ggml_cl_activation_image(backend_ctx, extra1->data_device, offset1, ne10, ne11, &iq2xxs_y_off)
        : nullptr;
    cl_mem  iq2xxs_y_arg = iq2xxs_y_img ? iq2xxs_y_img : backend_ctx->iq2xxs_grid_img;
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &backend_ctx->iq2xxs_grid_img));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),  &iq2xxs_y_arg));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_uint), &iq2xxs_y_off));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_g->qs));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_g->sas));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_g->d));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_u->qs));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_u->sas));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_u->d));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne10));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &glu_op));

    size_t f_global[3] = { CEIL_DIV((size_t)ne01, (size_t)128) * 64,
                           (size_t)ne11 * (size_t)nsg, 1 };
    size_t f_local[3]  = { 64, (size_t)nsg, 1 };
    backend_ctx->enqueue_ndrange_kernel(fk, 3, f_global, f_local, (ggml_tensor *)dst);
    if (iq2xxs_y_img) { CL_CHECK(clReleaseMemObject(iq2xxs_y_img)); }
#else
    GGML_UNUSED(backend); GGML_UNUSED(gate_tensor);
    GGML_UNUSED(up_tensor); GGML_UNUSED(glu_tensor);
    GGML_ASSERT(false && "fused GLU needs the Adreno kernels");
#endif
}

void ggml_cl_mul_mat_iq3_s_glu_fused(ggml_backend_t backend, ggml_tensor * gate_tensor, ggml_tensor * up_tensor, ggml_tensor * glu_tensor) {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    GGML_ASSERT(gate_tensor && up_tensor && glu_tensor);
    const ggml_tensor * Wg   = gate_tensor->src[0];
    const ggml_tensor * Wu   = up_tensor->src[0];
    const ggml_tensor * src1 = gate_tensor->src[1];
    const ggml_tensor * dst  = glu_tensor;
    GGML_ASSERT(Wg && Wg->extra); GGML_ASSERT(Wu && Wu->extra);
    GGML_ASSERT(src1 && src1->extra); GGML_ASSERT(dst && dst->extra);

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    ggml_tensor_extra_cl        * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl        * extrad = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl_iq3_s * ex_g = (ggml_tensor_extra_cl_iq3_s *)Wg->extra;
    ggml_tensor_extra_cl_iq3_s * ex_u = (ggml_tensor_extra_cl_iq3_s *)Wu->extra;

    const cl_ulong offset1 = extra1->offset + src1->view_offs;
    const cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int ne00 = Wg->ne[0];
    const int ne01 = Wg->ne[1];
    const int ne10 = src1->ne[0];
    const int ne0  = dst->ne[0];
    const int ne11 = src1->ne[1];
    const int glu_op = (int)ggml_get_glu_op(dst);

    cl_kernel fk  = backend_ctx->mul_mat.kernel_mul_mv_iq3_s_f32_flat_glu;
    const int nsg = backend_ctx->iq3s_mv_nsg_eff;

    cl_int ai = 0;
    cl_mem iq3s_sgrid_arg = ggml_cl_iq3s_mv_grid_arg(backend_ctx);
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &backend_ctx->iq3s_grid_img));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_g->qs));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_g->qh));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_g->sg));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_g->sc));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_g->d));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_u->qs));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_u->qh));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_u->sg));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_u->sc));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_u->d));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne10));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &glu_op));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &iq3s_sgrid_arg));

    size_t f_global[3] = { CEIL_DIV((size_t)ne01, (size_t)128) * 64,
                           (size_t)ne11 * (size_t)nsg, 1 };
    size_t f_local[3]  = { 64, (size_t)nsg, 1 };
    backend_ctx->enqueue_ndrange_kernel(fk, 3, f_global, f_local, (ggml_tensor *)dst);
#else
    GGML_UNUSED(backend); GGML_UNUSED(gate_tensor);
    GGML_UNUSED(up_tensor); GGML_UNUSED(glu_tensor);
    GGML_ASSERT(false && "fused GLU needs the Adreno kernels");
#endif
}

void ggml_cl_mul_mat_iq1_s_glu_fused(ggml_backend_t backend, ggml_tensor * gate_tensor, ggml_tensor * up_tensor, ggml_tensor * glu_tensor) {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    GGML_ASSERT(gate_tensor && up_tensor && glu_tensor);
    const ggml_tensor * Wg   = gate_tensor->src[0];
    const ggml_tensor * Wu   = up_tensor->src[0];
    const ggml_tensor * src1 = gate_tensor->src[1];
    const ggml_tensor * dst  = glu_tensor;
    GGML_ASSERT(Wg && Wg->extra); GGML_ASSERT(Wu && Wu->extra);
    GGML_ASSERT(src1 && src1->extra); GGML_ASSERT(dst && dst->extra);

    ggml_backend_opencl_context  * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    ggml_tensor_extra_cl         * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl         * extrad = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl_iq1_s   * ex_g   = (ggml_tensor_extra_cl_iq1_s *)Wg->extra;
    ggml_tensor_extra_cl_iq1_s   * ex_u   = (ggml_tensor_extra_cl_iq1_s *)Wu->extra;

    const cl_ulong offset1 = extra1->offset + src1->view_offs;
    const cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int ne00 = Wg->ne[0];
    const int ne01 = Wg->ne[1];
    const int ne10 = src1->ne[0];
    const int ne0  = dst->ne[0];
    const int ne11 = src1->ne[1];
    const int glu_op = (int)ggml_get_glu_op(dst);

    cl_kernel fk  = backend_ctx->mul_mat.kernel_mul_mv_iq1_s_f32_flat_glu;
    const int nsg = backend_ctx->iq1s_mv_nsg_eff;

    cl_int ai = 0;
    cl_uint iq1s_y_off = 0;
    cl_mem  iq1s_y_img = ggml_cl_iq1s_mv_aimg(backend_ctx)
        ? ggml_cl_activation_image(backend_ctx, extra1->data_device, offset1, ne10, ne11, &iq1s_y_off)
        : nullptr;
    cl_mem  iq1s_y_arg = iq1s_y_img ? iq1s_y_img : ggml_cl_iq1s_mv_grid_img(backend_ctx);
    cl_mem  iq1s_grid_arg = ggml_cl_iq1s_mv_grid_img(backend_ctx);
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &iq1s_grid_arg));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),  &iq1s_y_arg));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_uint), &iq1s_y_off));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_g->qs));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_g->qh));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_g->d));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_u->qs));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_u->qh));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_u->d));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne10));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &glu_op));

    size_t f_global[3] = { CEIL_DIV((size_t)ne01, 64u * (size_t)ggml_cl_iq1s_mv_r_glu()) * 64,
                           (size_t)ne11 * (size_t)nsg, 1 };
    size_t f_local[3]  = { 64, (size_t)nsg, 1 };
    backend_ctx->enqueue_ndrange_kernel(fk, 3, f_global, f_local, (ggml_tensor *)dst);
    if (iq1s_y_img) { CL_CHECK(clReleaseMemObject(iq1s_y_img)); }
#else
    GGML_UNUSED(backend); GGML_UNUSED(gate_tensor);
    GGML_UNUSED(up_tensor); GGML_UNUSED(glu_tensor);
    GGML_ASSERT(false && "IQ1_S fused GLU needs the Adreno kernels");
#endif
}

void ggml_cl_mul_mat_iq1_m_glu_fused(ggml_backend_t backend, ggml_tensor * gate_tensor, ggml_tensor * up_tensor, ggml_tensor * glu_tensor) {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    GGML_ASSERT(gate_tensor && up_tensor && glu_tensor);
    const ggml_tensor * Wg   = gate_tensor->src[0];
    const ggml_tensor * Wu   = up_tensor->src[0];
    const ggml_tensor * src1 = gate_tensor->src[1];
    const ggml_tensor * dst  = glu_tensor;
    GGML_ASSERT(Wg && Wg->extra); GGML_ASSERT(Wu && Wu->extra);
    GGML_ASSERT(src1 && src1->extra); GGML_ASSERT(dst && dst->extra);

    ggml_backend_opencl_context  * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    ggml_tensor_extra_cl         * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl         * extrad = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl_iq1_m   * ex_g   = (ggml_tensor_extra_cl_iq1_m *)Wg->extra;
    ggml_tensor_extra_cl_iq1_m   * ex_u   = (ggml_tensor_extra_cl_iq1_m *)Wu->extra;

    const cl_ulong offset1 = extra1->offset + src1->view_offs;
    const cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int ne00 = Wg->ne[0];
    const int ne01 = Wg->ne[1];
    const int ne10 = src1->ne[0];
    const int ne0  = dst->ne[0];
    const int ne11 = src1->ne[1];
    const int glu_op = (int)ggml_get_glu_op(dst);

    cl_kernel fk  = backend_ctx->mul_mat.kernel_mul_mv_iq1_m_f32_flat_glu;
    const int nsg = backend_ctx->iq1m_mv_nsg_eff;

    cl_int ai = 0;
    cl_uint iq1m_y_off = 0;
    cl_mem  iq1m_y_img = ggml_cl_iq1m_mv_aimg(backend_ctx)
        ? ggml_cl_activation_image(backend_ctx, extra1->data_device, offset1, ne10, ne11, &iq1m_y_off)
        : nullptr;
    cl_mem  iq1m_y_arg = iq1m_y_img ? iq1m_y_img : backend_ctx->iq1m_grid_img;
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &backend_ctx->iq1m_grid_img));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),  &iq1m_y_arg));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_uint), &iq1m_y_off));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_g->qs));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_g->qh));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_g->sc));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_u->qs));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_u->qh));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_u->sc));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne10));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &glu_op));

    size_t f_global[3] = { CEIL_DIV((size_t)ne01, (size_t)128) * 64,
                           (size_t)ne11 * (size_t)nsg, 1 };
    size_t f_local[3]  = { 64, (size_t)nsg, 1 };
    backend_ctx->enqueue_ndrange_kernel(fk, 3, f_global, f_local, (ggml_tensor *)dst);
    if (iq1m_y_img) { CL_CHECK(clReleaseMemObject(iq1m_y_img)); }
#else
    GGML_UNUSED(backend); GGML_UNUSED(gate_tensor);
    GGML_UNUSED(up_tensor); GGML_UNUSED(glu_tensor);
    GGML_ASSERT(false && "IQ1_M fused GLU needs the Adreno kernels");
#endif
}

void ggml_cl_mul_mat_iq4_xs_glu_fused(ggml_backend_t backend, ggml_tensor * gate_tensor, ggml_tensor * up_tensor, ggml_tensor * glu_tensor) {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    GGML_ASSERT(gate_tensor && up_tensor && glu_tensor);
    const ggml_tensor * Wg   = gate_tensor->src[0];
    const ggml_tensor * Wu   = up_tensor->src[0];
    const ggml_tensor * src1 = gate_tensor->src[1];
    const ggml_tensor * dst  = glu_tensor;
    GGML_ASSERT(Wg && Wg->extra); GGML_ASSERT(Wu && Wu->extra);
    GGML_ASSERT(src1 && src1->extra); GGML_ASSERT(dst && dst->extra);

    ggml_backend_opencl_context  * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    ggml_tensor_extra_cl         * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl         * extrad = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl_iq4_xs  * ex_g   = (ggml_tensor_extra_cl_iq4_xs *)Wg->extra;
    ggml_tensor_extra_cl_iq4_xs  * ex_u   = (ggml_tensor_extra_cl_iq4_xs *)Wu->extra;

    const cl_ulong offset1 = extra1->offset + src1->view_offs;
    const cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int ne00 = Wg->ne[0];
    const int ne01 = Wg->ne[1];
    const int ne10 = src1->ne[0];
    const int ne0  = dst->ne[0];
    const int ne11 = src1->ne[1];
    const int glu_op = (int)ggml_get_glu_op(dst);

    cl_kernel fk  = backend_ctx->mul_mat.kernel_mul_mv_iq4_xs_f32_flat_glu;
    const int nsg = backend_ctx->iq4xs_mv_nsg_eff;

    cl_int ai = 0;
    cl_uint iq4xs_y_off = 0;
    cl_mem  iq4xs_y_img = ggml_cl_iq4xs_mv_aimg(backend_ctx)
        ? ggml_cl_activation_image(backend_ctx, extra1->data_device, offset1, ne10, ne11, &iq4xs_y_off)
        : nullptr;
    cl_mem  iq4xs_y_arg = iq4xs_y_img ? iq4xs_y_img : backend_ctx->iq1s_grid_img;
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),  &iq4xs_y_arg));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_uint), &iq4xs_y_off));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_g->q));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_g->d));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_g->sh));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_g->sl));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_u->q));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_u->d));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_u->sh));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_u->sl));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne10));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &glu_op));

    size_t f_global[3] = { CEIL_DIV((size_t)ne01, (size_t)128) * 64,
                           (size_t)ne11 * (size_t)nsg, 1 };
    size_t f_local[3]  = { 64, (size_t)nsg, 1 };
    backend_ctx->enqueue_ndrange_kernel(fk, 3, f_global, f_local, (ggml_tensor *)dst);
    if (iq4xs_y_img) { CL_CHECK(clReleaseMemObject(iq4xs_y_img)); }
#else
    GGML_UNUSED(backend); GGML_UNUSED(gate_tensor);
    GGML_UNUSED(up_tensor); GGML_UNUSED(glu_tensor);
    GGML_ASSERT(false && "IQ4_XS fused GLU needs the Adreno kernels");
#endif
}

void ggml_cl_mul_mat_iq2_s_glu_fused(ggml_backend_t backend, ggml_tensor * gate_tensor, ggml_tensor * up_tensor, ggml_tensor * glu_tensor) {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    GGML_ASSERT(gate_tensor && up_tensor && glu_tensor);
    const ggml_tensor * Wg   = gate_tensor->src[0];
    const ggml_tensor * Wu   = up_tensor->src[0];
    const ggml_tensor * src1 = gate_tensor->src[1];   // == up_tensor->src[1]
    const ggml_tensor * dst  = glu_tensor;
    GGML_ASSERT(Wg && Wg->extra); GGML_ASSERT(Wu && Wu->extra);
    GGML_ASSERT(src1 && src1->extra); GGML_ASSERT(dst && dst->extra);

    ggml_backend_opencl_context  * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    ggml_tensor_extra_cl         * extra1  = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl         * extrad  = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl_iq2_s   * ex_g    = (ggml_tensor_extra_cl_iq2_s *)Wg->extra;
    ggml_tensor_extra_cl_iq2_s   * ex_u    = (ggml_tensor_extra_cl_iq2_s *)Wu->extra;

    const cl_ulong offset1 = extra1->offset + src1->view_offs;
    const cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int ne00 = Wg->ne[0];              // K
    const int ne01 = Wg->ne[1];              // M
    const int ne10 = src1->ne[0];            // activation row stride
    const int ne0  = dst->ne[0];
    const int ne11 = src1->ne[1];            // tokens
    const int glu_op = (int)ggml_get_glu_op(dst);

    cl_kernel fk  = backend_ctx->mul_mat.kernel_mul_mv_iq2_s_f32_flat_glu;
    const int nsg = backend_ctx->iq2s_mv_nsg_eff;

    cl_int ai = 0;
    cl_uint iq2s_y_off = 0;
    cl_mem  iq2s_y_img = ggml_cl_iq2s_mv_aimg(backend_ctx)
        ? ggml_cl_activation_image(backend_ctx, extra1->data_device, offset1, ne10, ne11, &iq2s_y_off)
        : nullptr;
    cl_mem  iq2s_y_arg = iq2s_y_img ? iq2s_y_img : backend_ctx->iq2s_grid_img;
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &backend_ctx->iq2s_grid_img));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &iq2s_y_arg));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_g->qs));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_g->sg));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_g->qh));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_g->sc));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_g->d));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_u->qs));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_u->sg));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_u->qh));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_u->sc));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex_u->d));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne10));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &glu_op));

    // the fused kernel is R2 only, so 128 rows per workgroup as in the base GEMV
    size_t f_global[3] = { CEIL_DIV((size_t)ne01, (size_t)128) * 64,
                           (size_t)ne11 * (size_t)nsg, 1 };
    size_t f_local[3]  = { 64, (size_t)nsg, 1 };
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_uint), &iq2s_y_off));
    backend_ctx->enqueue_ndrange_kernel(fk, 3, f_global, f_local, (ggml_tensor *)dst);
    if (iq2s_y_img) { CL_CHECK(clReleaseMemObject(iq2s_y_img)); }
#else
    GGML_UNUSED(backend); GGML_UNUSED(gate_tensor);
    GGML_UNUSED(up_tensor); GGML_UNUSED(glu_tensor);
    GGML_ASSERT(false && "IQ2_S fused GLU needs the Adreno kernels");
#endif
}

void ggml_cl_mul_mat_q4_0_glu_fused(ggml_backend_t backend, ggml_tensor * gate_tensor, ggml_tensor * up_tensor, ggml_tensor * glu_tensor) {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    GGML_ASSERT(gate_tensor && up_tensor && glu_tensor);
    const ggml_tensor * Wg   = gate_tensor->src[0];
    const ggml_tensor * Wu   = up_tensor->src[0];
    const ggml_tensor * src1 = gate_tensor->src[1];   // == up_tensor->src[1]
    const ggml_tensor * dst  = glu_tensor;
    GGML_ASSERT(Wg && Wg->extra); GGML_ASSERT(Wu && Wu->extra);
    GGML_ASSERT(src1 && src1->extra); GGML_ASSERT(dst && dst->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;
    ggml_tensor_extra_cl       * extra1  = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl       * extrad  = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl_q4_0  * extra_g = (ggml_tensor_extra_cl_q4_0 *)Wg->extra;
    ggml_tensor_extra_cl_q4_0  * extra_u = (ggml_tensor_extra_cl_q4_0 *)Wu->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int K = Wg->ne[0];
    const int M = Wg->ne[1];
    const int N = 1;
    const int glu_op = (int)ggml_get_glu_op(dst);

    cl_context context = backend_ctx->context;
    cl_int           err;
    cl_image_format  img_fmt;
    cl_image_desc    img_desc;
    cl_buffer_region region;

    img_fmt = { CL_R, CL_UNSIGNED_INT32 };
    memset(&img_desc, 0, sizeof(img_desc));
    img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    img_desc.image_width = (size_t)M * K / 2 / 4;
    img_desc.buffer      = extra_g->q;
    cl_mem qg_img = nullptr, qu_img = nullptr;
    CL_CHECK((qg_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));
    img_desc.buffer = extra_u->q;
    CL_CHECK((qu_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

    region.origin = offset1;
    region.size   = (size_t)K * N * sizeof(float);
    cl_mem b_sub_buf = nullptr, b_img = nullptr;
    CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
    img_fmt = { CL_RGBA, CL_FLOAT };
    memset(&img_desc, 0, sizeof(img_desc));
    img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    img_desc.image_width = (size_t)K * N / 4;
    img_desc.buffer      = b_sub_buf;
    CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

    // Same R32UI view either way: the bin plane has the same texel count (M*K/8).
    cl_kernel kernel = use_q4_0_bin_kernels(backend_ctx, Wg)
                     ? backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_glu_bin
                     : backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_glu;
    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &qg_img));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra_g->d));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &qu_img));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extra_u->d));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &b_img));
    CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &K));
    CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_int),   &M));
    CL_CHECK(clSetKernelArg(kernel, 9, sizeof(cl_int),   &glu_op));

    // float4 reduceLM (gate+up packed) = 2x the base LDS. Kernel reduceLM is sized for
    // nsg<=8, but 8 IS NOT SAFE HERE -- cap at 4.
    //
    // At nsg=8 this kernel returns a WRONG and RUN-VARYING result. Measured on
    // gemma-4-26B-A4B-it-QAT-Q4_0 (X2-90), top-1 logprob at the first decode position,
    // 5 identical greedy requests to one server process:
    //     nsg=1  -0.0002267  bit-exact
    //     nsg=2  -0.0002266  bit-exact
    //     nsg=4  -0.0002265  bit-exact
    //     nsg=8  -0.000337 .. -0.000371   4 of 5 runs distinct
    // nsg 1/2/4 are three different reduction orders and agree to ~1e-7, which is the
    // reassociation you expect. nsg=8 is 1.1e-4 away -- a thousand times further -- and
    // is not reproducible, so it is not reassociation: the 8-subgroup reduce is simply
    // wrong. A 64x8 = 512 work-item group needs all 8 subgroups co-resident for the
    // barrier to mean anything, and CL_KERNEL_WORK_GROUP_SIZE does not express that
    // constraint on Adreno's streaming model, so the host clamp above cannot see it.
    //
    // 4 matches the base decode GEMV (N_SIMDGROUP 4), which has always been
    // bit-reproducible. GGML_OPENCL_GLU_NSG overrides for A/B.
    size_t maxwg = backend_ctx->get_kernel_workgroup_size(kernel);
    // The bin build runs at 2 on short K: X2-90 gemma-4-E4B q4_0 (K 2560) tg128 33.8 at 2 vs
    // 32.2 at 4 (the noshuffle build 33.5 at 4). Longer K keeps 4: Qwen3.8-27B q4_0 (K 5120)
    // tg64 7.09 at 4 vs 6.69 at 2 (noshuffle 6.75). Both are bit-exact orders measured above.
    size_t nsg_y = (use_q4_0_bin_kernels(backend_ctx, Wg) && K < 4096) ? 2 : 4;
    while (nsg_y > 1 && 64 * nsg_y > maxwg) { nsg_y >>= 1; }
    static const int glu_nsg_force = []{
        const char * e = std::getenv("GGML_OPENCL_GLU_NSG");
        return e ? atoi(e) : 0;
    }();
    if (glu_nsg_force > 0 && (size_t)(64 * glu_nsg_force) <= maxwg) { nsg_y = (size_t)glu_nsg_force; }
    size_t local_work_size[3]  = { 64, nsg_y, 1 };
    size_t global_work_size[3] = { (size_t)CEIL_DIV(M / 2, 64) * 64, nsg_y, 1 };

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

    CL_CHECK(clReleaseMemObject(qg_img));
    CL_CHECK(clReleaseMemObject(qu_img));
    CL_CHECK(clReleaseMemObject(b_img));
    CL_CHECK(clReleaseMemObject(b_sub_buf));
#else
    GGML_UNUSED(backend); GGML_UNUSED(gate_tensor); GGML_UNUSED(up_tensor); GGML_UNUSED(glu_tensor);
    GGML_ABORT("q4_0 GLU fusion requires GGML_OPENCL_USE_ADRENO_KERNELS");
#endif
}

// Fused combined-gate_up MoE GEMV + GLU. mmid_tensor = the mul_mat_id over the
// combined ffn_gate_up_exps weight (rows [0,n_ff)=gate, [n_ff,2n_ff)=up);
// glu_tensor = the GLU on the two row-halves. Folds the GLU into the MoE GEMV
// epilogue: one dispatch writes the n_ff-wide GLU output directly, skipping the
// 2*n_ff intermediate. q4_K decode (gemv) only; byte-identical to the per-op path.
void ggml_cl_mul_mat_id_q4_k_glu_fused(ggml_backend_t backend, ggml_tensor * mmid_tensor, ggml_tensor * glu_tensor) {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    GGML_ASSERT(mmid_tensor && glu_tensor);

    const ggml_tensor * src0 = mmid_tensor->src[0];   // combined gate_up weight (q4_K)
    const ggml_tensor * src1 = mmid_tensor->src[1];   // activation (f32)
    const ggml_tensor * src2 = mmid_tensor->src[2];   // selected_experts (i32)
    const ggml_tensor * dst  = glu_tensor;

    GGML_ASSERT(src0 && src0->extra);
    GGML_ASSERT(src1 && src1->extra);
    GGML_ASSERT(src2 && src2->extra);
    GGML_ASSERT(dst && dst->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_q4_K * extra0 = (ggml_tensor_extra_cl_q4_K *)soa0_src->extra;
    ggml_tensor_extra_cl       * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl       * extra2 = (ggml_tensor_extra_cl *)src2->extra;
    ggml_tensor_extra_cl       * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offset2 = extra2->offset + src2->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int ne00 = src0->ne[0];          // K
    const int ne01 = src0->ne[1];          // combined rows = 2*n_ff
    const int n_ff = ne01 / 2;             // GLU output rows
    const int ne10 = src1->ne[0];
    const int ne11 = src1->ne[1];
    const int ne12 = src1->ne[2];          // == 1 (gemv)
    const int ne20 = src2->ne[0];          // n_expert_used
    const int ne21 = src2->ne[1];
    const int glu_op = (int)ggml_get_glu_op(dst);

    cl_int status;

    // sub-buffer for src2 (selected experts)
    cl_buffer_region region;
    region.origin = offset2;
    region.size   = (size_t)ne20 * ne21 * sizeof(int);
    cl_mem buf_src2 = clCreateSubBuffer(extra2->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
    CL_CHECK(status);

    // sub-buffer + image for src1 (activation)
    region.origin = offset1;
    region.size   = (size_t)ne10 * ne11 * ne12 * sizeof(float);
    cl_mem src1_sub_buffer = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
    CL_CHECK(status);

    cl_image_format image_format_buf_src1 = {CL_RGBA, CL_FLOAT};
    cl_image_desc image_desc_buf_src1 = {CL_MEM_OBJECT_IMAGE1D_BUFFER, (size_t)(ne10 * ne11 * ne12 / 4), 0,0,0,0,0,0,0, {src1_sub_buffer}};
    cl_mem buf_src1_image = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &image_format_buf_src1, &image_desc_buf_src1, NULL, &status);
    CL_CHECK(status);

    cl_kernel kernel = backend_ctx->mul_mat.kernel_gemv_moe_q4_k_f32_ns_glu;
    // Weight-as-texture for the fused GLU GEMV: byte-identical, q_img for arg 0.
    // DEFAULT OFF (opt-in GGML_OPENCL_MOE_DECODE_WIMG_GLU=1): unlike the plain MoE
    // decode GEMV (a win), the combined gate_up GLU path is perf-NEUTRAL on gemma-4
    // (+0.25%); the mxfp4 two-image GLU sibling regresses. So only the plain paths
    // default-on; the GLU variants are kept opt-in.
    static const char * moe_decode_wimg_glu_env = getenv("GGML_OPENCL_MOE_DECODE_WIMG_GLU");
    const bool use_moe_decode_wimg =
        (moe_decode_wimg_glu_env && (atoi(moe_decode_wimg_glu_env) != 0))
        && backend_ctx->mul_mat.kernel_gemv_moe_q4_k_f32_ns_glu_wimg != nullptr
        && extra0->q_img != nullptr;
    if (use_moe_decode_wimg) {
        kernel = backend_ctx->mul_mat.kernel_gemv_moe_q4_k_f32_ns_glu_wimg;
    }
    // Contiguous K chunks per subgroup, one scale fetch per super-block. The kernel is 1.48x
    // on the X2-90 (qwen4exp 2560 -> 2x640, 0.249 -> 0.168 ms) and 1.3-1.6x on the 840;
    // gemma-4-26B-A4B tg64 31.6 -> 34.4 on the X2-90. GGML_OPENCL_MOE_GLU_CS=0 keeps the
    // interleaved kernel (summation order differs; KLD vs it is at the level of a split-K
    // reorder on the same model).
    static const bool moe_glu_cs = []{
        const char * e = getenv("GGML_OPENCL_MOE_GLU_CS");
        return !(e && e[0] == '0');
    }();
    if (!use_moe_decode_wimg && moe_glu_cs && backend_ctx->mul_mat.kernel_gemv_moe_q4_k_f32_ns_glu_cs != nullptr) {
        kernel = backend_ctx->mul_mat.kernel_gemv_moe_q4_k_f32_ns_glu_cs;
    }
    int arg_idx = 0;
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    use_moe_decode_wimg ? &extra0->q_img : &extra0->q));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0->d));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0->dm));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0->s));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src1_image));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src2));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne00));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne01));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne11));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &n_ff));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &glu_op));

    size_t local_size[3]  = {64, 4, 1};
    size_t global_size[3] = {(size_t)(((n_ff + 63) / 64) * 64), 4, (size_t)ne20};

    if (getenv("GGML_OPENCL_FUSE_DEBUG")) {
        static int dbg = 0;
        if (dbg < 3) { fprintf(stderr, "[FUSE_MOE_GLU] fired #%d K=%d 2nff=%d n_ff=%d ne20=%d glu_op=%d\n", ++dbg, ne00, ne01, n_ff, ne20, glu_op); fflush(stderr); }
    }

    ggml_cl_moe_zero_skipped_rows(backend_ctx, src2, dst);
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_size, local_size, dst);

    CL_CHECK(clReleaseMemObject(src1_sub_buffer));
    CL_CHECK(clReleaseMemObject(buf_src1_image));
    CL_CHECK(clReleaseMemObject(buf_src2));
#else
    GGML_UNUSED(backend);
    GGML_UNUSED(mmid_tensor);
    GGML_UNUSED(glu_tensor);
    GGML_ABORT("q4_K MoE GLU fusion requires GGML_OPENCL_USE_ADRENO_KERNELS");
#endif
}

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
// {MUL_MAT(gate), MUL_MAT(up), GLU} with noshuffle q8_0 weights, 1..4 tokens
static void ggml_cl_mul_mat_q8_0_glu_fused(ggml_backend_t backend, ggml_tensor * gate, ggml_tensor * up, ggml_tensor * glu) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;

    const ggml_tensor * src1 = gate->src[1];
    ggml_tensor_extra_cl_q8_0 * extra_g = (ggml_tensor_extra_cl_q8_0 *)(gate->src[0]->view_src ? gate->src[0]->view_src : gate->src[0])->extra;
    ggml_tensor_extra_cl_q8_0 * extra_u = (ggml_tensor_extra_cl_q8_0 *)(up->src[0]->view_src ? up->src[0]->view_src : up->src[0])->extra;
    ggml_tensor_extra_cl      * extra1  = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl      * extrad  = (ggml_tensor_extra_cl *)glu->extra;

    const cl_ulong offsetd = extrad->offset + glu->view_offs;
    const int K = gate->src[0]->ne[0];
    const int M = gate->src[0]->ne[1];
    const int N = src1->ne[1];
    const int glu_op = (int)ggml_get_glu_op(glu);

    cl_context context = backend_ctx->context;
    cl_int     err;

    cl_image_format img_fmt = { CL_RGBA, CL_UNSIGNED_INT32 };
    cl_image_desc   img_desc;
    memset(&img_desc, 0, sizeof(img_desc));
    img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    img_desc.image_width = (size_t)M * K / 16;
    img_desc.buffer      = extra_g->q;
    cl_mem qg_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err);
    CL_CHECK(err);
    img_desc.buffer      = extra_u->q;
    cl_mem qu_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err);
    CL_CHECK(err);

    cl_buffer_region region;
    region.origin = extra1->offset + src1->view_offs;
    region.size   = K * N * sizeof(float);
    cl_mem b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);
    img_fmt = { CL_RGBA, CL_FLOAT };
    img_desc.image_width = K * N / 4;
    img_desc.buffer      = b_sub_buf;
    cl_mem b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err);
    CL_CHECK(err);

    cl_kernel kernel = N > 1 ? backend_ctx->mul_mat.kernel_gemv_noshuffle_q8_0_f32_glu_mc[N] : backend_ctx->mul_mat.kernel_gemv_noshuffle_q8_0_f32_glu;
    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &qg_img));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra_g->d));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &qu_img));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extra_u->d));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &b_img));
    CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &K));
    CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_int),   &M));
    CL_CHECK(clSetKernelArg(kernel, 9, sizeof(cl_int),   &glu_op));

    size_t local_size[3]  = { 64, 4, 1 };
    size_t global_size[3] = { (size_t)CEIL_DIV(M, 64) * 64, 4, 1 };
    if (N > 1) {
        // 32 rows, half of the lanes for each weight
        local_size[0]  = 256;
        global_size[0] = (size_t)CEIL_DIV(M, 32) * 256;
        local_size[1]  = global_size[1] = 1;
    }
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_size, local_size, glu);

    CL_CHECK(clReleaseMemObject(b_img));
    CL_CHECK(clReleaseMemObject(b_sub_buf));
    CL_CHECK(clReleaseMemObject(qu_img));
    CL_CHECK(clReleaseMemObject(qg_img));
}
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
// iq4_xs experts of the fused separate gate/up MoE FFN, AoS weights
static void ggml_cl_mul_mat_id_iq4_xs_glu2_fused(ggml_backend_t backend, ggml_tensor * gate_mm,
                                                 ggml_tensor * up_mm, ggml_tensor * glu_tensor) {
    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    const ggml_tensor * gw   = gate_mm->src[0];
    const ggml_tensor * uw   = up_mm->src[0];
    const ggml_tensor * src1 = gate_mm->src[1];
    const ggml_tensor * src2 = gate_mm->src[2];

    ggml_tensor_extra_cl * extrag = (ggml_tensor_extra_cl *)gw->extra;
    ggml_tensor_extra_cl * extrau = (ggml_tensor_extra_cl *)uw->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extra2 = (ggml_tensor_extra_cl *)src2->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)glu_tensor->extra;

    const cl_ulong offsetg = extrag->offset + gw->view_offs;
    const cl_ulong offsetu = extrau->offset + uw->view_offs;
    const cl_ulong offset1 = extra1->offset + src1->view_offs;
    const cl_ulong offset2 = extra2->offset + src2->view_offs;
    const cl_ulong offsetd = extrad->offset + glu_tensor->view_offs;

    const int      ne00   = gw->ne[0];
    const int      ne01   = gw->ne[1];
    const cl_ulong nb01   = gw->nb[1];
    const cl_ulong nb02   = gw->nb[2];
    const int      ne11   = src1->ne[1];
    const cl_ulong nb11   = src1->nb[1];
    const int      ne12   = src1->ne[2];
    const cl_ulong nb12   = src1->nb[2];
    const int      ne20   = src2->ne[0];
    const cl_ulong nb21   = src2->nb[1];
    const int      glu_op = (int)ggml_get_glu_op(glu_tensor);

    cl_kernel kernel = backend_ctx->mul_mat_id.kernel_mul_mv_id_iq4_xs_f32_glu2;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extrag->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offsetg));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extrau->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offsetu));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extra2->data_device));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offset2));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne11));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &ne20));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(cl_ulong), &nb21));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &glu_op));

    // two subgroups of 64 per workgroup, 8 rows each, more on rows under 8 super blocks
    const int ndst = 2 * 8 * (8 / std::min(ne00 / 256, 8));
    size_t local_size[3]  = {64, 2, 1};
    size_t global_size[3] = {(size_t)((ne01 + ndst - 1) / ndst) * 64, 2, (size_t)ne20 * ne12};

    ggml_cl_moe_zero_skipped_rows(backend_ctx, src2, glu_tensor);
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_size, local_size, glu_tensor);
}
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

// Fused separate gate/up MoE FFN: {MUL_MAT_ID(gate), MUL_MAT_ID(up), GLU} -> one MoE
// GEMV that computes both projections and applies the GLU in its epilogue, so the
// two [n_ff, n_expert_used] intermediates never reach memory.
// Covers qwen3-moe / granite-moe / olmoe style FFNs (no per-expert bias).
void ggml_cl_mul_mat_id_glu2_fused(ggml_backend_t backend, ggml_tensor * gate_mm,
                                               ggml_tensor * up_mm, ggml_tensor * glu_tensor) {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    GGML_ASSERT(gate_mm && up_mm && glu_tensor);

    if (gate_mm->src[0]->type == GGML_TYPE_IQ4_XS) {
        ggml_cl_mul_mat_id_iq4_xs_glu2_fused(backend, gate_mm, up_mm, glu_tensor);
        return;
    }

    const ggml_tensor * gw   = gate_mm->src[0];   // gate expert weights (q4_K or q5_K)
    const ggml_tensor * uw   = up_mm->src[0];     // up   expert weights
    const ggml_tensor * src1 = gate_mm->src[1];   // activation (f32)
    const ggml_tensor * src2 = gate_mm->src[2];   // selected_experts (i32)
    const ggml_tensor * dst  = glu_tensor;

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    const ggml_tensor * gw_src = gw->view_src != nullptr ? gw->view_src : gw;
    const ggml_tensor * uw_src = uw->view_src != nullptr ? uw->view_src : uw;
    ggml_tensor_extra_cl       * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl       * extra2 = (ggml_tensor_extra_cl *)src2->extra;
    ggml_tensor_extra_cl       * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offset2 = extra2->offset + src2->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int ne00 = gw->ne[0];          // K
    const int ne01 = gw->ne[1];          // n_ff (rows per weight)
    const int ne10 = src1->ne[0];
    const int ne11 = src1->ne[1];
    const int ne12 = src1->ne[2];        // == 1 (gemv)
    const int ne20 = src2->ne[0];        // n_expert_used
    const int ne21 = src2->ne[1];
    const int glu_op = (int)ggml_get_glu_op(dst);

    cl_int status;

    cl_buffer_region region;
    region.origin = offset2;
    region.size   = (size_t)ne20 * ne21 * sizeof(int);
    cl_mem buf_src2 = clCreateSubBuffer(extra2->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
    CL_CHECK(status);

    region.origin = offset1;
    region.size   = (size_t)ne10 * ne11 * ne12 * sizeof(float);
    cl_mem src1_sub_buffer = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
    CL_CHECK(status);

    cl_image_format image_format_buf_src1 = {CL_RGBA, CL_FLOAT};
    cl_image_desc image_desc_buf_src1 = {CL_MEM_OBJECT_IMAGE1D_BUFFER, (size_t)(ne10 * ne11 * ne12 / 4), 0,0,0,0,0,0,0, {src1_sub_buffer}};
    cl_mem buf_src1_image = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &image_format_buf_src1, &image_desc_buf_src1, NULL, &status);
    CL_CHECK(status);

    cl_kernel kernel = backend_ctx->mul_mat.kernel_gemv_moe_q4_k_f32_ns_glu2;
    // contiguous K chunks per subgroup, as for the merged gate_up GLU; GGML_OPENCL_MOE_GLU_CS=0 off
    static const bool moe_glu2_cs = []{
        const char * e = getenv("GGML_OPENCL_MOE_GLU_CS");
        return !(e && e[0] == '0');
    }();
    if (moe_glu2_cs && backend_ctx->mul_mat.kernel_gemv_moe_q4_k_f32_ns_glu2_cs != nullptr) {
        kernel = backend_ctx->mul_mat.kernel_gemv_moe_q4_k_f32_ns_glu2_cs;
    }
    int arg_idx = 0;
    if (gw->type == GGML_TYPE_Q5_K) {
        kernel = backend_ctx->mul_mat_id.kernel_gemv_moe_q5_k_f32_ns_glu2;
        for (const ggml_tensor * w : { gw_src, uw_src }) {
            ggml_tensor_extra_cl_q5_K * e = (ggml_tensor_extra_cl_q5_K *)w->extra;
            CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem), &e->q));
            CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem), &e->qh));
            CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem), &e->d));
            CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem), &e->dm));
            CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem), &e->s));
        }
    } else {
        for (const ggml_tensor * w : { gw_src, uw_src }) {
            ggml_tensor_extra_cl_q4_K * e = (ggml_tensor_extra_cl_q4_K *)w->extra;
            CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem), &e->q));
            CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem), &e->d));
            CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem), &e->dm));
            CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem), &e->s));
        }
    }
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src1_image));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src2));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne00));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne01));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne11));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &glu_op));

    size_t local_size[3]  = {64, 4, 1};
    size_t global_size[3] = {(size_t)(((ne01 + 63) / 64) * 64), 4, (size_t)ne20};

    static const bool probe = []{ const char * e = getenv("GGML_OPENCL_MOE_GLU2_PROBE"); return e && e[0] != '0'; }();
    static bool probed = false;
    if (probe && !probed) {
        probed = true;
        GGML_LOG_INFO("ggml_opencl: fused separate gate/up MoE GEMV+GLU active (K=%d, n_ff=%d, k=%d, glu_op=%d)\n",
                      ne00, ne01, ne20, glu_op);
    }

    ggml_cl_moe_zero_skipped_rows(backend_ctx, src2, glu_tensor);
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_size, local_size, dst);

    CL_CHECK(clReleaseMemObject(src1_sub_buffer));
    CL_CHECK(clReleaseMemObject(buf_src1_image));
    CL_CHECK(clReleaseMemObject(buf_src2));
#else
    GGML_UNUSED(backend);
    GGML_UNUSED(gate_mm);
    GGML_UNUSED(up_mm);
    GGML_UNUSED(glu_tensor);
    GGML_ABORT("separate gate/up MoE GLU fusion requires GGML_OPENCL_USE_ADRENO_KERNELS");
#endif
}

// Fused gpt-oss MoE FFN: {MUL_MAT_ID(gate), ADD_ID(gate_bias), MUL_MAT_ID(up),
// ADD_ID(up_bias), GLU(swiglu_oai)} -> one mxfp4 MoE GEMV that folds both bias adds
// and the SWIGLU_OAI activation into its epilogue. Byte-identical to the per-op path.
void ggml_cl_mul_mat_id_mxfp4_glu_fused(ggml_backend_t backend,
        ggml_tensor * gate_mm, ggml_tensor * gate_add,
        ggml_tensor * up_mm,   ggml_tensor * up_add, ggml_tensor * glu_tensor) {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    GGML_ASSERT(gate_mm && gate_add && up_mm && up_add && glu_tensor);

    const ggml_tensor * gate_w = gate_mm->src[0];     // ffn_gate_exps (mxfp4)
    const ggml_tensor * up_w   = up_mm->src[0];       // ffn_up_exps   (mxfp4)
    const ggml_tensor * src1   = gate_mm->src[1];     // activation (f32), shared
    const ggml_tensor * src2   = gate_mm->src[2];     // selected_experts (i32)
    const ggml_tensor * gate_b = gate_add->src[1];    // per-expert gate bias (f32)
    const ggml_tensor * up_b   = up_add->src[1];      // per-expert up bias   (f32)
    const ggml_tensor * dst    = glu_tensor;

    GGML_ASSERT(gate_w && gate_w->extra && up_w && up_w->extra);
    GGML_ASSERT(src1 && src1->extra && src2 && src2->extra);
    GGML_ASSERT(gate_b && gate_b->extra && up_b && up_b->extra && dst && dst->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    const ggml_tensor * gate_soa = gate_w->view_src != nullptr ? gate_w->view_src : gate_w;
    const ggml_tensor * up_soa   = up_w->view_src   != nullptr ? up_w->view_src   : up_w;
    ggml_tensor_extra_cl_mxfp4 * eg  = (ggml_tensor_extra_cl_mxfp4 *)gate_soa->extra;
    ggml_tensor_extra_cl_mxfp4 * eu  = (ggml_tensor_extra_cl_mxfp4 *)up_soa->extra;
    ggml_tensor_extra_cl * e1   = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * e2   = (ggml_tensor_extra_cl *)src2->extra;
    ggml_tensor_extra_cl * egb  = (ggml_tensor_extra_cl *)gate_b->extra;
    ggml_tensor_extra_cl * eub  = (ggml_tensor_extra_cl *)up_b->extra;
    ggml_tensor_extra_cl * ed   = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = e1->offset  + src1->view_offs;
    cl_ulong offset2 = e2->offset  + src2->view_offs;
    cl_ulong offsetd = ed->offset  + dst->view_offs;
    cl_ulong gboff   = egb->offset + gate_b->view_offs;
    cl_ulong uboff   = eub->offset + up_b->view_offs;

    const int ne00 = gate_w->ne[0];        // K
    const int ne01 = gate_w->ne[1];        // n_ff (output rows of each weight)
    const int ne10 = src1->ne[0];
    const int ne11 = src1->ne[1];
    const int ne12 = src1->ne[2];          // == 1 (gemv)
    const int ne20 = src2->ne[0];          // n_expert_used
    const int ne21 = src2->ne[1];
    const float alpha = ggml_get_op_params_f32(dst, 2);
    const float limit = ggml_get_op_params_f32(dst, 3);

    cl_int status;

    cl_buffer_region region;
    region.origin = offset2;
    region.size   = (size_t)ne20 * ne21 * sizeof(int);
    cl_mem buf_src2 = clCreateSubBuffer(e2->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
    CL_CHECK(status);

    region.origin = offset1;
    region.size   = (size_t)ne10 * ne11 * ne12 * sizeof(float);
    cl_mem src1_sub_buffer = clCreateSubBuffer(e1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
    CL_CHECK(status);

    cl_image_format image_format_buf_src1 = {CL_RGBA, CL_FLOAT};
    cl_image_desc image_desc_buf_src1 = {CL_MEM_OBJECT_IMAGE1D_BUFFER, (size_t)(ne10 * ne11 * ne12 / 4), 0,0,0,0,0,0,0, {src1_sub_buffer}};
    cl_mem buf_src1_image = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &image_format_buf_src1, &image_desc_buf_src1, NULL, &status);
    CL_CHECK(status);

    cl_kernel kernel = backend_ctx->mul_mat.kernel_gemv_moe_mxfp4_f32_ns_glu;
    // Weight-as-texture for the fused GLU GEMV (gate_q + up_q as images).
    // DEFAULT OFF (opt-in GGML_OPENCL_MOE_DECODE_WIMG_GLU=1): this two-image GLU path
    // REGRESSES ~6% on gpt-oss (the two competing weight texture streams thrash the
    // cache), unlike the single-image plain MoE decode GEMV which wins. Kept opt-in.
    static const char * moe_decode_wimg_glu_env = getenv("GGML_OPENCL_MOE_DECODE_WIMG_GLU");
    const bool use_moe_decode_wimg =
        (moe_decode_wimg_glu_env && (atoi(moe_decode_wimg_glu_env) != 0))
        && backend_ctx->mul_mat.kernel_gemv_moe_mxfp4_f32_ns_glu_wimg != nullptr
        && eg->q_img != nullptr && eu->q_img != nullptr;
    if (use_moe_decode_wimg) {
        kernel = backend_ctx->mul_mat.kernel_gemv_moe_mxfp4_f32_ns_glu_wimg;
    }
    int arg_idx = 0;
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),   use_moe_decode_wimg ? &eg->q_img : &eg->q));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),   &eg->e));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),   use_moe_decode_wimg ? &eu->q_img : &eu->q));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),   &eu->e));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),   &egb->data_device));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_ulong), &gboff));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),   &eub->data_device));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_ulong), &uboff));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),   &buf_src1_image));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),   &buf_src2));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),   &ed->data_device));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),      &ne11));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(float),    &alpha));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(float),    &limit));

    size_t local_size[3]  = {64, 4, 1};
    size_t global_size[3] = {(size_t)(((ne01 + 63) / 64) * 64), 4, (size_t)ne20};

    if (getenv("GGML_OPENCL_FUSE_DEBUG")) {
        static int dbg = 0;
        if (dbg < 3) { fprintf(stderr, "[FUSE_MOE_GLU_MXFP4] fired #%d K=%d n_ff=%d ne20=%d alpha=%.3f limit=%.3f\n", ++dbg, ne00, ne01, ne20, alpha, limit); fflush(stderr); }
    }

    ggml_cl_moe_zero_skipped_rows(backend_ctx, src2, dst);
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_size, local_size, (ggml_tensor *)dst);

    CL_CHECK(clReleaseMemObject(src1_sub_buffer));
    CL_CHECK(clReleaseMemObject(buf_src1_image));
    CL_CHECK(clReleaseMemObject(buf_src2));
#else
    GGML_UNUSED(backend); GGML_UNUSED(gate_mm); GGML_UNUSED(gate_add);
    GGML_UNUSED(up_mm); GGML_UNUSED(up_add); GGML_UNUSED(glu_tensor);
    GGML_ABORT("mxfp4 MoE GLU fusion requires GGML_OPENCL_USE_ADRENO_KERNELS");
#endif
}

int ggml_opencl_find_rope_set_rows_after(const struct ggml_cgraph * cgraph, int rope_idx) {
    const ggml_tensor * rope = cgraph->nodes[rope_idx];
    const int n = cgraph->n_nodes;
    const int WINDOW = 8;   // the K-path V-compute interposes ~2-4 nodes
    for (int j = rope_idx + 1; j < n && j <= rope_idx + WINDOW; ++j) {
        const ggml_tensor * sr = cgraph->nodes[j];
        if (sr->op != GGML_OP_SET_ROWS) {
            continue;
        }
        const ggml_tensor * view = sr->src[0];
        if (!view || view->op != GGML_OP_VIEW || view->src[0] != rope) {
            continue;
        }
        if (!ggml_opencl_should_fuse_rope_set_rows(rope, view, sr)) {
            return -1;
        }
        // Safety: no node strictly between the rope and the set_rows (other than
        // the fusion's own VIEW) may read the rope output or the view — else
        // moving the scatter early would skip a needed read. The rope output here
        // is single-use (only this scatter via the view).
        for (int k = rope_idx + 1; k < j; ++k) {
            const ggml_tensor * mid = cgraph->nodes[k];
            if (mid == view) {
                continue;
            }
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (mid->src[s] == rope || mid->src[s] == view) {
                    return -1;
                }
            }
        }
        return j;
    }
    return -1;
}

// Fused dispatch for RMS_NORM + MUL(weight) + ROPE(neox) + SET_ROWS. Same as
// ggml_cl_rope_rms_fused but scatters the roped (rmsnorm*w) result straight into
// the f16 K-cache at the set_rows row indices, folding the K-cache write in too.
void ggml_cl_rope_rms_set_rows_fused(ggml_backend_t backend, ggml_tensor * rms_norm_tensor, ggml_tensor * mul_tensor, ggml_tensor * rope_tensor, ggml_tensor * set_rows_tensor) {
    GGML_ASSERT(rms_norm_tensor && mul_tensor && rope_tensor && set_rows_tensor);

    const ggml_tensor * src0 = rms_norm_tensor->src[0];                                  // un-normed K
    const ggml_tensor * w    = mul_tensor->src[0] == rms_norm_tensor ? mul_tensor->src[1] : mul_tensor->src[0];
    const ggml_tensor * pos  = rope_tensor->src[1];
    const ggml_tensor * freq = rope_tensor->src[2];
    const ggml_tensor * idx  = set_rows_tensor->src[1];
    const ggml_tensor * dst  = set_rows_tensor;

    GGML_ASSERT(src0 && src0->extra);
    GGML_ASSERT(w    && w->extra);
    GGML_ASSERT(pos  && pos->extra);
    GGML_ASSERT(idx  && idx->extra);
    GGML_ASSERT(dst  && dst->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)pos->extra;
    ggml_tensor_extra_cl * extra3 = (ggml_tensor_extra_cl *)w->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl * extra_idx = (ggml_tensor_extra_cl *)idx->extra;
    ggml_tensor_extra_cl * extra2 = freq ? (ggml_tensor_extra_cl *)freq->extra : nullptr;

    cl_ulong offset0 = extra0->offset + src0->view_offs;
    cl_ulong offset1 = extra1->offset + pos->view_offs;
    cl_ulong offset3 = extra3->offset + w->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    cl_ulong offset_idx = extra_idx->offset + idx->view_offs;
    cl_ulong offset2 = extra2 ? extra2->offset + freq->view_offs : offset0;

    const int      ne00 = src0->ne[0], ne01 = src0->ne[1], ne02 = src0->ne[2], ne03 = src0->ne[3];
    const cl_ulong nb00 = src0->nb[0], nb01 = src0->nb[1], nb02 = src0->nb[2], nb03 = src0->nb[3];
    const int      ne0  = rope_tensor->ne[0];
    const int      ne_w0 = w->ne[0];
    const int      set_rows_stride = (int) (set_rows_tensor->nb[1] / ggml_type_size(set_rows_tensor->type));

    float eps;
    memcpy(&eps, rms_norm_tensor->op_params, sizeof(float));

    const int n_past     = ((const int32_t *) rope_tensor->op_params)[0];
    const int n_dims     = ((const int32_t *) rope_tensor->op_params)[1];
    const int n_ctx_orig = ((const int32_t *) rope_tensor->op_params)[4];

    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    memcpy(&freq_base,   (const int32_t *) rope_tensor->op_params + 5,  sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) rope_tensor->op_params + 6,  sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) rope_tensor->op_params + 7,  sizeof(float));
    memcpy(&attn_factor, (const int32_t *) rope_tensor->op_params + 8,  sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) rope_tensor->op_params + 9,  sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) rope_tensor->op_params + 10, sizeof(float));

    size_t sgs;
    if (backend_ctx->gpu_family == ADRENO)      sgs = 64;
    else if (backend_ctx->gpu_family == INTEL)  sgs = 32;
    else { GGML_ASSERT(false && "Unsupported GPU"); }

    const int nth = MIN(64, ne00);

    cl_kernel kernel = backend_ctx->mul_mat.kernel_rope_neox_f32_rms_set_rows_f16;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   extra2 ? &extra2->data_device : &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offset2));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extra3->data_device));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offset3));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne_w0));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(float),    &eps));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_mem),   &extra_idx->data_device));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &offset_idx));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &set_rows_stride));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &ne03));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(cl_ulong), &nb00));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel, 21, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 22, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 23, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 24, sizeof(int),      &n_past));
    CL_CHECK(clSetKernelArg(kernel, 25, sizeof(int),      &n_dims));
    CL_CHECK(clSetKernelArg(kernel, 26, sizeof(int),      &n_ctx_orig));
    CL_CHECK(clSetKernelArg(kernel, 27, sizeof(float),    &freq_base));
    CL_CHECK(clSetKernelArg(kernel, 28, sizeof(float),    &freq_scale));
    CL_CHECK(clSetKernelArg(kernel, 29, sizeof(float),    &ext_factor));
    CL_CHECK(clSetKernelArg(kernel, 30, sizeof(float),    &attn_factor));
    CL_CHECK(clSetKernelArg(kernel, 31, sizeof(float),    &beta_fast));
    CL_CHECK(clSetKernelArg(kernel, 32, sizeof(float),    &beta_slow));
    CL_CHECK(clSetKernelArg(kernel, 33, sizeof(float)*sgs, NULL));

    if (getenv("GGML_OPENCL_FUSE_DEBUG")) {
        static int dbg = 0;
        if (dbg < 3) { fprintf(stderr, "[FUSE_RMS_ROPE_SET_ROWS] fired #%d ne00=%d ne01=%d stride=%d\n", ++dbg, ne00, ne01, set_rows_stride); }
    }

    size_t global_work_size[] = {(size_t)ne01*nth, (size_t)ne02, (size_t)ne03};
    size_t local_work_size[]  = {(size_t)nth, 1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

// Fused dispatch for RMS_NORM + MUL(weight) + ROPE. src0 = the un-normed Q/K
// (rms_norm input), w = the norm weight (mul's non-rms operand), dst = the rope
// output. Folds the per-head q_norm/k_norm rms+weight into the rope kernel,
// saving one dispatch (and the normed intermediate's round-trip) per Q/K rope.
void ggml_cl_rope_rms_fused(ggml_backend_t backend, ggml_tensor * rms_norm_tensor, ggml_tensor * mul_tensor, ggml_tensor * rope_tensor) {
    GGML_ASSERT(rms_norm_tensor && mul_tensor && rope_tensor);

    const ggml_tensor * src0 = rms_norm_tensor->src[0];                                  // un-normed Q/K
    const ggml_tensor * w    = mul_tensor->src[0] == rms_norm_tensor ? mul_tensor->src[1] : mul_tensor->src[0];
    const ggml_tensor * pos  = rope_tensor->src[1];
    const ggml_tensor * freq = rope_tensor->src[2];
    const ggml_tensor * dst  = rope_tensor;

    GGML_ASSERT(src0 && src0->extra);
    GGML_ASSERT(w    && w->extra);
    GGML_ASSERT(pos  && pos->extra);
    GGML_ASSERT(dst  && dst->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)pos->extra;
    ggml_tensor_extra_cl * extra3 = (ggml_tensor_extra_cl *)w->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl * extra2 = freq ? (ggml_tensor_extra_cl *)freq->extra : nullptr;

    cl_ulong offset0 = extra0->offset + src0->view_offs;
    cl_ulong offset1 = extra1->offset + pos->view_offs;
    cl_ulong offset3 = extra3->offset + w->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    cl_ulong offset2 = extra2 ? extra2->offset + freq->view_offs : offset0;

    const int     ne00 = src0->ne[0], ne01 = src0->ne[1], ne02 = src0->ne[2], ne03 = src0->ne[3];
    const cl_ulong nb00 = src0->nb[0], nb01 = src0->nb[1], nb02 = src0->nb[2], nb03 = src0->nb[3];

    const int     ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];
    const cl_ulong nb0 = dst->nb[0], nb1 = dst->nb[1], nb2 = dst->nb[2], nb3 = dst->nb[3];

    const int ne_w0 = w->ne[0];

    float eps;
    memcpy(&eps, rms_norm_tensor->op_params, sizeof(float));

    const int n_past     = ((const int32_t *) dst->op_params)[0];
    const int n_dims     = ((const int32_t *) dst->op_params)[1];
    const int mode       = ((const int32_t *) dst->op_params)[2];
    const int n_ctx_orig = ((const int32_t *) dst->op_params)[4];

    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    memcpy(&freq_base,   (const int32_t *) dst->op_params + 5,  sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) dst->op_params + 6,  sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) dst->op_params + 7,  sizeof(float));
    memcpy(&attn_factor, (const int32_t *) dst->op_params + 8,  sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) dst->op_params + 9,  sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) dst->op_params + 10, sizeof(float));

    const bool is_neox = mode & 2;

    if (getenv("GGML_OPENCL_FUSE_DEBUG")) {
        static int dbg = 0;
        if (dbg < 4) { fprintf(stderr, "[FUSE_RMS_ROPE] fired #%d ne00=%d ne01=%d neox=%d ne_w0=%d\n", ++dbg, ne00, ne01, (int)is_neox, ne_w0); }
    }

    cl_kernel kernel = is_neox ? backend_ctx->mul_mat.kernel_rope_neox_f32_rms
                               : backend_ctx->mul_mat.kernel_rope_norm_f32_rms;

    size_t sgs;
    if (backend_ctx->gpu_family == ADRENO)      sgs = 64;
    else if (backend_ctx->gpu_family == INTEL)  sgs = 32;
    else { GGML_ASSERT(false && "Unsupported GPU"); }

    const int nth = MIN(64, ne00);

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   extra2 ? &extra2->data_device : &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offset2));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extra3->data_device));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offset3));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne_w0));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(float),    &eps));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne03));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong), &nb00));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 21, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 22, sizeof(int),      &ne2));
    CL_CHECK(clSetKernelArg(kernel, 23, sizeof(int),      &ne3));
    CL_CHECK(clSetKernelArg(kernel, 24, sizeof(cl_ulong), &nb0));
    CL_CHECK(clSetKernelArg(kernel, 25, sizeof(cl_ulong), &nb1));
    CL_CHECK(clSetKernelArg(kernel, 26, sizeof(cl_ulong), &nb2));
    CL_CHECK(clSetKernelArg(kernel, 27, sizeof(cl_ulong), &nb3));
    CL_CHECK(clSetKernelArg(kernel, 28, sizeof(int),      &n_past));
    CL_CHECK(clSetKernelArg(kernel, 29, sizeof(int),      &n_dims));
    CL_CHECK(clSetKernelArg(kernel, 30, sizeof(int),      &n_ctx_orig));
    CL_CHECK(clSetKernelArg(kernel, 31, sizeof(float),    &freq_base));
    CL_CHECK(clSetKernelArg(kernel, 32, sizeof(float),    &freq_scale));
    CL_CHECK(clSetKernelArg(kernel, 33, sizeof(float),    &ext_factor));
    CL_CHECK(clSetKernelArg(kernel, 34, sizeof(float),    &attn_factor));
    CL_CHECK(clSetKernelArg(kernel, 35, sizeof(float),    &beta_fast));
    CL_CHECK(clSetKernelArg(kernel, 36, sizeof(float),    &beta_slow));
    CL_CHECK(clSetKernelArg(kernel, 37, sizeof(float)*sgs, NULL));

    size_t global_work_size[] = {(size_t)ne01*nth, (size_t)ne02, (size_t)ne03};
    size_t local_work_size[]  = {(size_t)nth, 1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

// Fused RMS_NORM + MUL(w) + ADD(residual) + MUL(scalar s). dst = the second mul.
// Mirrors ggml_opencl_op_rms_norm_mul_add_fused with one extra scalar operand s.
void ggml_opencl_op_rms_norm_mul_add_scale_fused(ggml_backend_t backend, ggml_tensor * rms_norm_tensor, ggml_tensor * mul_tensor, ggml_tensor * add_tensor, ggml_tensor * mul2_tensor) {
    GGML_ASSERT(rms_norm_tensor && mul_tensor && add_tensor && mul2_tensor);

    const ggml_tensor * src0 = rms_norm_tensor->src[0];
    const ggml_tensor * src1 = mul_tensor->src[0] == rms_norm_tensor ? mul_tensor->src[1] : mul_tensor->src[0];
    const ggml_tensor * src2 = add_tensor->src[0] == mul_tensor ? add_tensor->src[1] : add_tensor->src[0];
    const ggml_tensor * src3 = mul2_tensor->src[0] == add_tensor ? mul2_tensor->src[1] : mul2_tensor->src[0];
    const ggml_tensor * dst  = mul2_tensor;

    GGML_ASSERT(src0 && src0->extra);
    GGML_ASSERT(src1 && src1->extra);
    GGML_ASSERT(src2 && src2->extra);
    GGML_ASSERT(src3 && src3->extra);
    GGML_ASSERT(dst  && dst->extra);

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extra2 = (ggml_tensor_extra_cl *)src2->extra;
    ggml_tensor_extra_cl * extra3 = (ggml_tensor_extra_cl *)src3->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset0 = extra0->offset + src0->view_offs;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offset2 = extra2->offset + src2->view_offs;
    cl_ulong offset3 = extra3->offset + src3->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    float eps;
    memcpy(&eps, rms_norm_tensor->op_params, sizeof(float));

    const int ne00 = src0->ne[0], ne01 = src0->ne[1], ne02 = src0->ne[2], ne03 = src0->ne[3];
    const cl_ulong nb01 = src0->nb[1], nb02 = src0->nb[2], nb03 = src0->nb[3];
    const int ne10 = src1->ne[0], ne11 = src1->ne[1], ne12 = src1->ne[2], ne13 = src1->ne[3];
    const cl_ulong nb11 = src1->nb[1], nb12 = src1->nb[2], nb13 = src1->nb[3];
    const int ne20 = src2->ne[0], ne21 = src2->ne[1], ne22 = src2->ne[2], ne23 = src2->ne[3];
    const cl_ulong nb21 = src2->nb[1], nb22 = src2->nb[2], nb23 = src2->nb[3];
    const cl_ulong nb1 = dst->nb[1], nb2 = dst->nb[2], nb3 = dst->nb[3];

    GGML_ASSERT(ne00 % 4 == 0);

    size_t sgs;
    if (backend_ctx->gpu_family == ADRENO) sgs = 64;
    else if (backend_ctx->gpu_family == INTEL) sgs = 32;
    else GGML_ASSERT(false && "Unsupported GPU");

    cl_kernel kernel = backend_ctx->rms_norm.kernel_rms_norm_mul_add_scale;

    if (getenv("GGML_OPENCL_FUSE_DEBUG")) {
        static int dbg = 0;
        if (dbg < 3) { fprintf(stderr, "[FUSE_RMS_ADD_SCALE] fired #%d ne00=%d ne01=%d\n", ++dbg, ne00, ne01); }
    }

    int nth = sgs;
    int max_workgroup_size = backend_ctx->get_kernel_workgroup_size(kernel);
    while (nth < ne00 && nth < max_workgroup_size) nth *= 2;
    nth = MIN(nth, max_workgroup_size);
    nth = MIN(nth, ne00);

    size_t global_work_size[] = {(size_t)ne01*nth, (size_t)ne02, (size_t)ne03};
    size_t local_work_size[]  = {(size_t)nth, 1, 1};

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra2->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offset2));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extra3->data_device));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offset3));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne03));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &ne10));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &ne11));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),      &ne13));
    CL_CHECK(clSetKernelArg(kernel, 21, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 22, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 23, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(kernel, 24, sizeof(int),      &ne20));
    CL_CHECK(clSetKernelArg(kernel, 25, sizeof(int),      &ne21));
    CL_CHECK(clSetKernelArg(kernel, 26, sizeof(int),      &ne22));
    CL_CHECK(clSetKernelArg(kernel, 27, sizeof(int),      &ne23));
    CL_CHECK(clSetKernelArg(kernel, 28, sizeof(cl_ulong), &nb21));
    CL_CHECK(clSetKernelArg(kernel, 29, sizeof(cl_ulong), &nb22));
    CL_CHECK(clSetKernelArg(kernel, 30, sizeof(cl_ulong), &nb23));
    CL_CHECK(clSetKernelArg(kernel, 31, sizeof(cl_ulong), &nb1));
    CL_CHECK(clSetKernelArg(kernel, 32, sizeof(cl_ulong), &nb2));
    CL_CHECK(clSetKernelArg(kernel, 33, sizeof(cl_ulong), &nb3));
    CL_CHECK(clSetKernelArg(kernel, 34, sizeof(float),    &eps));
    CL_CHECK(clSetKernelArg(kernel, 35, sizeof(float)*sgs, NULL));

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

// Fused dispatch for MUL_MAT(f32,f32) + UNARY(GELU). Mirrors the f32xf32 GEMV
// arg setup but writes gelu(matmul) directly to the unary's output tensor,
// removing the separate gelu dispatch (Gemma-4 per-layer inp_gate gate).
void ggml_cl_mul_mat_f32_gelu_fused(ggml_backend_t backend, ggml_tensor * mm_tensor, ggml_tensor * gelu_tensor) {
    GGML_ASSERT(mm_tensor && gelu_tensor);

    const ggml_tensor * src0 = mm_tensor->src[0];
    const ggml_tensor * src1 = mm_tensor->src[1];
    const ggml_tensor * dst  = gelu_tensor;

    GGML_ASSERT(src0 && src0->extra);
    GGML_ASSERT(src1 && src1->extra);
    GGML_ASSERT(dst  && dst->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset0 = extra0->offset + src0->view_offs;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int      ne00 = src0->ne[0], ne01 = src0->ne[1], ne02 = src0->ne[2], ne03 = src0->ne[3];
    const cl_ulong nb00 = src0->nb[0], nb01 = src0->nb[1], nb02 = src0->nb[2], nb03 = src0->nb[3];
    const int      ne10 = src1->ne[0], ne11 = src1->ne[1], ne12 = src1->ne[2], ne13 = src1->ne[3];
    const cl_ulong nb10 = src1->nb[0], nb11 = src1->nb[1], nb12 = src1->nb[2], nb13 = src1->nb[3];
    const int      ne0 = dst->ne[0], ne1 = dst->ne[1];
    const int      r2 = ne12 / ne02;
    const int      r3 = ne13 / ne03;

    cl_kernel kernel = backend_ctx->rms_norm.kernel_mul_mat_f32_f32_gelu;

    int nth0 = 64, nth1 = 1, nrows = 4;
    if (backend_ctx->gpu_family == INTEL) { nth0 = 32; }

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb00));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne10));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne11));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong), &nb10));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 21, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 22, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 23, sizeof(int),      &r3));

    int64_t ny = (ne11 + nrows - 1)/nrows;
    size_t global_work_size[] = {(size_t)ne01*nth0, (size_t)ny*nth1, (size_t)ne12*ne13};
    size_t local_work_size[]  = {(size_t)nth0, (size_t)nth1, 1};

    if (getenv("GGML_OPENCL_FUSE_DEBUG")) {
        static int dbg = 0;
        if (dbg < 3) { fprintf(stderr, "[FUSE_MM_GELU] fired #%d ne00=%d ne01=%d ne11=%d\n", ++dbg, ne00, ne01, ne11); }
    }

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

// add + rms_norm + mul(weight) in one dispatch: s = a + b (the add tensor, still the residual
// stream), y = rmsnorm(s) * w (the mul tensor). Matched by ggml_opencl_can_fuse_add_rms_norm.
void ggml_opencl_op_add_rms_norm_mul_fused(ggml_backend_t backend, ggml_tensor * add, ggml_tensor * rms, ggml_tensor * mul) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    const ggml_tensor * a = add->src[0];
    const ggml_tensor * b = add->src[1];
    const ggml_tensor * w = mul->src[0] == rms ? mul->src[1] : mul->src[0];

    ggml_tensor_extra_cl * ea = (ggml_tensor_extra_cl *)a->extra;
    ggml_tensor_extra_cl * eb = (ggml_tensor_extra_cl *)b->extra;
    ggml_tensor_extra_cl * ew = (ggml_tensor_extra_cl *)w->extra;
    ggml_tensor_extra_cl * es = (ggml_tensor_extra_cl *)add->extra;
    ggml_tensor_extra_cl * ey = (ggml_tensor_extra_cl *)mul->extra;
    cl_ulong oa = ea->offset + a->view_offs;
    cl_ulong ob = eb->offset + b->view_offs;
    cl_ulong ow = ew->offset + w->view_offs;
    cl_ulong os = es->offset + add->view_offs;
    cl_ulong oy = ey->offset + mul->view_offs;

    float eps;
    memcpy(&eps, rms->op_params, sizeof(float));
    const int    ne00  = (int)add->ne[0];
    const size_t nrows = (size_t)ggml_nrows(add);

    cl_kernel kernel = backend_ctx->rms_norm.kernel_add_rms_norm_mul;
    if (getenv("GGML_OPENCL_FUSE_DEBUG")) {
        static int dbg = 0;
        if (dbg < 3) { fprintf(stderr, "[FUSE_ADD_RMS] fired #%d ne00=%d nrows=%zu\n", ++dbg, ne00, nrows); }
    }
    const size_t sgs = backend_ctx->gpu_family == INTEL ? 32 : 64;
    int nth = (int)sgs;
    const int max_wg = backend_ctx->get_kernel_workgroup_size(kernel);
    while (nth < ne00/4 && nth < max_wg) {
        nth *= 2;
    }
    nth = MIN(nth, max_wg);

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &ea->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &oa));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &eb->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &ob));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &ew->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &ow));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &es->data_device));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &os));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_mem),   &ey->data_device));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &oy));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(float),    &eps));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(float)*sgs, NULL));

    size_t global_work_size[] = { nrows*(size_t)nth, 1, 1 };
    size_t local_work_size[]  = { (size_t)nth, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, mul);
}

// ADD -> RMS_NORM(that add) -> MUL(norm, w): the add may have other consumers (it is the residual
// stream and is still written); the norm must feed only the mul. All operands contiguous f32 rows of
// the same shape, w a single row of ne00, ne00 % 4 == 0.
bool ggml_opencl_can_fuse_add_rms_norm(const ggml_backend_opencl_context * backend_ctx, const struct ggml_cgraph * cgraph, int i) {
    if (backend_ctx->rms_norm.kernel_add_rms_norm_mul == nullptr || i + 2 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * add = cgraph->nodes[i];
    const ggml_tensor * rms = cgraph->nodes[i + 1];
    const ggml_tensor * mul = cgraph->nodes[i + 2];
    if (add->op != GGML_OP_ADD || rms->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL ||
        rms->src[0] != add || (mul->src[0] != rms && mul->src[1] != rms)) {
        return false;
    }
    // the norm output is consumed by the mul alone
    for (int j = i + 3; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            if (n->src[k] == rms) {
                return false;
            }
        }
    }
    if (rms->flags & GGML_TENSOR_FLAG_OUTPUT) {
        return false;
    }
    const ggml_tensor * a = add->src[0];
    const ggml_tensor * b = add->src[1];
    const ggml_tensor * w = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    const ggml_tensor * t[] = { a, b, add, mul };
    for (const ggml_tensor * x : t) {
        if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || !ggml_are_same_shape(x, add)) {
            return false;
        }
    }
    return w->type == GGML_TYPE_F32 && ggml_is_contiguous(w) && w->ne[0] == add->ne[0] &&
           ggml_nrows(w) == 1 && (add->ne[0] % 4) == 0;
}

// Fused dispatch for ROPE + VIEW + SET_ROWS. Scope: f32 source, f16 K-cache
// destination, NORMAL/NEOX rope, i64 row indices. Eligibility gated by
// ggml_opencl_should_fuse_rope_set_rows. Folds the K-cache row scatter into the
// rope kernel so we save one dispatch per layer per token (the set_rows call).
void ggml_cl_rope_set_rows(ggml_backend_t backend,
                                  ggml_tensor * rope_tensor,
                                  ggml_tensor * /*view_tensor*/,
                                  ggml_tensor * set_rows_tensor) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

    const ggml_tensor * src0 = rope_tensor->src[0];
    const ggml_tensor * src1 = rope_tensor->src[1];
    const ggml_tensor * src2 = rope_tensor->src[2];
    const ggml_tensor * row_indices_tensor = set_rows_tensor->src[1];

    GGML_ASSERT(src0 && src0->extra);
    GGML_ASSERT(src1 && src1->extra);
    GGML_ASSERT(set_rows_tensor && set_rows_tensor->extra);
    GGML_ASSERT(row_indices_tensor && row_indices_tensor->extra);

    ggml_tensor_extra_cl * extra0      = (ggml_tensor_extra_cl *) src0->extra;
    ggml_tensor_extra_cl * extra1      = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extra2      = src2 ? (ggml_tensor_extra_cl *) src2->extra : nullptr;
    ggml_tensor_extra_cl * extra_dst   = (ggml_tensor_extra_cl *) set_rows_tensor->extra;
    ggml_tensor_extra_cl * extra_idx   = (ggml_tensor_extra_cl *) row_indices_tensor->extra;

    cl_ulong offset0 = extra0->offset + src0->view_offs;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offset2 = extra2 ? extra2->offset + src2->view_offs : offset0;
    cl_ulong offsetd = extra_dst->offset + set_rows_tensor->view_offs;
    cl_ulong offset_row_indices = extra_idx->offset + row_indices_tensor->view_offs;

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];
    const int ne02 = src0->ne[2];
    const int ne03 = src0->ne[3];

    const cl_ulong nb00 = src0->nb[0];
    const cl_ulong nb01 = src0->nb[1];
    const cl_ulong nb02 = src0->nb[2];
    const cl_ulong nb03 = src0->nb[3];

    const int ne0 = rope_tensor->ne[0];
    const int ne1 = rope_tensor->ne[1];
    const int ne2 = rope_tensor->ne[2];
    const int ne3 = rope_tensor->ne[3];
    const cl_ulong nb0 = rope_tensor->nb[0];
    const cl_ulong nb1 = rope_tensor->nb[1];
    const cl_ulong nb2 = rope_tensor->nb[2];
    const cl_ulong nb3 = rope_tensor->nb[3];

    const int n_past     = ((int32_t *) rope_tensor->op_params)[0];
    const int n_dims     = ((int32_t *) rope_tensor->op_params)[1];
    const int n_ctx_orig = ((int32_t *) rope_tensor->op_params)[4];

    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;
    memcpy(&freq_base,   (int32_t *) rope_tensor->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (int32_t *) rope_tensor->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (int32_t *) rope_tensor->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (int32_t *) rope_tensor->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (int32_t *) rope_tensor->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (int32_t *) rope_tensor->op_params + 10, sizeof(float));

    const int set_rows_stride = (int) (set_rows_tensor->nb[1] / ggml_type_size(set_rows_tensor->type));

    const int mode = ((const int32_t *) rope_tensor->op_params)[2];
    cl_kernel kernel = (mode == GGML_ROPE_TYPE_NEOX)
        ? backend_ctx->rope.kernel_rope_neox_f32_set_rows_f16
        : backend_ctx->rope.kernel_rope_norm_f32_set_rows_f16;

    int nth = MIN(64, ne00);

    int arg = 0;
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   extra2 ? &extra2->data_device : &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &offset2));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &extra_dst->data_device));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &extra_idx->data_device));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &offset_row_indices));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &set_rows_stride));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne03));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb00));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne2));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne3));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb0));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb1));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb2));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb3));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &n_past));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &n_dims));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &n_ctx_orig));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(float),    &freq_base));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(float),    &freq_scale));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(float),    &ext_factor));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(float),    &attn_factor));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(float),    &beta_fast));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(float),    &beta_slow));

    size_t global_work_size[] = { (size_t) ne01 * nth, (size_t) ne02, (size_t) ne03 };
    size_t local_work_size[]  = { (size_t) nth, 1, 1 };

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, set_rows_tensor);
}

// Fused UNARY(sigmoid|silu) + MUL: dst = other * act(un->src[0]). Eligibility is
// decided by ggml_opencl_can_fuse_unary_mul; byte-identical to the per-op path.
void ggml_cl_unary_mul_fused(ggml_backend_t backend, const ggml_tensor * un, ggml_tensor * dst) {
    GGML_ASSERT(un && un->src[0] && un->src[0]->extra);
    GGML_ASSERT(dst && dst->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    // the mul operand that is not the unary output
    const ggml_tensor * other = (dst->src[0] == un) ? dst->src[1] : dst->src[0];
    const ggml_tensor * sig_in = un->src[0];
    GGML_ASSERT(other && other->extra);

    ggml_tensor_extra_cl * extra_a = (ggml_tensor_extra_cl *)other->extra;
    ggml_tensor_extra_cl * extra_b = (ggml_tensor_extra_cl *)sig_in->extra;
    ggml_tensor_extra_cl * extrad  = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offseta = extra_a->offset + other->view_offs;
    cl_ulong offsetb = extra_b->offset + sig_in->view_offs;
    cl_ulong offsetd = extrad->offset  + dst->view_offs;

    const bool is_silu = ggml_get_unary_op(un) == GGML_UNARY_OP_SILU;

    cl_kernel kernel = is_silu ? backend_ctx->sigmoid.kernel_silu_mul_f32
                               : backend_ctx->sigmoid.kernel_sigmoid_mul_f32;

    // one-shot confirmation that this arm is the one that fired, per activation
    // (GGML_OPENCL_UNARY_MUL_PROBE=1)
    static const bool probe = []{ const char * e = getenv("GGML_OPENCL_UNARY_MUL_PROBE"); return e && e[0] != '0'; }();
    static bool probed_sigmoid = false;
    static bool probed_silu    = false;
    bool & probed = is_silu ? probed_silu : probed_sigmoid;
    if (probe && !probed) {
        probed = true;
        GGML_LOG_INFO("ggml_opencl: fused %s+mul active (ne=[%lld,%lld,%lld,%lld])\n",
                      is_silu ? "silu" : "sigmoid",
                      (long long)dst->ne[0], (long long)dst->ne[1],
                      (long long)dst->ne[2], (long long)dst->ne[3]);
    }

    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extra_a->data_device));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_ulong), &offseta));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra_b->data_device));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_ulong), &offsetb));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_ulong), &offsetd));

    const int64_t n = ggml_nelements(dst);

    size_t global_work_size[] = {(size_t)n, 1, 1};
    size_t local_work_size[]  = {64, 1, 1};

    size_t * local_work_size_ptr = local_work_size;
    if (n % 64 != 0 && !backend_ctx->non_uniform_workgroups) {
        local_work_size_ptr = nullptr;  // Let driver choose the work-group sizes.
    }

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size_ptr, dst);
}

// ---------------------------------------------------------------------------------------------
// Short-chain fusions for the qwen4exp decode step. Each chain is two to four launches over a
// few hundred floats; folding them removes ~400 launches per token. GGML_OPENCL_FUSE_TINY is a
// bitmask (default all on, 0 = off): 1 sigmoid+scale into DSV4_HC_POST, 2 scale+silu,
// 4 rms_norm+scale, 8 GDN gate+beta, 16 shared-expert sigmoid+mul+add, 32 the delta net's conv step
// (state, conv, silu, q/k norm), 64 hc gate projection+HC_PRE, 128 hc down projection+scale+silu,
// 256 the shared-expert gate's dot product into 16.
enum {
    GGML_CL_TINY_HC_POST   = 1,
    GGML_CL_TINY_SCALE_SILU = 2,
    GGML_CL_TINY_RMS_SCALE = 4,
    GGML_CL_TINY_GDN_GATE  = 8,
    GGML_CL_TINY_SHEXP     = 16,
    GGML_CL_TINY_CONV_STEP = 32,
    GGML_CL_TINY_HC_PRE    = 64,
    GGML_CL_TINY_HC_DOWN   = 128,
    GGML_CL_TINY_SHEXP_DOT = 256,
};

static int ggml_cl_fuse_tiny_mask() {
    static const int mask = [] {
        const char * e = getenv("GGML_OPENCL_FUSE_TINY");
        return (e && e[0]) ? atoi(e) : 511;
    }();
    return mask;
}

// the next node after i that launches a kernel, or -1
static int ggml_cl_next_compute_node(const struct ggml_cgraph * cgraph, int i) {
    for (++i; i < cgraph->n_nodes; ++i) {
        if (!ggml_opencl_node_is_noop(cgraph->nodes[i])) {
            return i;
        }
    }
    return -1;
}

static bool ggml_cl_is_unary(const ggml_tensor * t, ggml_unary_op op) {
    return t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == op;
}

// x and y cover the same bytes (an in-place op); anything else that overlaps is a hazard
// once two ops run as one kernel
static bool ggml_cl_tensors_same_range(const ggml_tensor * x, const ggml_tensor * y) {
    const ggml_tensor_extra_cl * ex = (const ggml_tensor_extra_cl *) x->extra;
    const ggml_tensor_extra_cl * ey = (const ggml_tensor_extra_cl *) y->extra;
    return ex && ey && ex->data_device == ey->data_device &&
           ex->offset + x->view_offs == ey->offset + y->view_offs && ggml_nbytes(x) == ggml_nbytes(y);
}

static cl_ulong ggml_cl_off(const ggml_tensor * t) {
    return ((const ggml_tensor_extra_cl *) t->extra)->offset + t->view_offs;
}

static cl_mem ggml_cl_mem(const ggml_tensor * t) {
    return ((const ggml_tensor_extra_cl *) t->extra)->data_device;
}

// x is a dense f32 tensor whose data starts on a float4
static bool ggml_cl_is_f32x4(const ggml_tensor * x) {
    return x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && ggml_nelements(x) % 4 == 0 && ggml_cl_off(x) % 16 == 0;
}

// SIGMOID -> SCALE -> DSV4_HC_POST (the scale result is the post weights). Returns the last node.
static int ggml_cl_try_fuse_hc_post_sig(ggml_backend_t backend, const struct ggml_cgraph * cgraph, int i) {
    ggml_tensor * sig = cgraph->nodes[i];
    if (!ggml_cl_is_unary(sig, GGML_UNARY_OP_SIGMOID)) {
        return -1;
    }
    const int j = ggml_cl_next_compute_node(cgraph, i);
    const int k = j < 0 ? -1 : ggml_cl_next_compute_node(cgraph, j);
    if (k < 0) {
        return -1;
    }
    ggml_tensor * sc   = cgraph->nodes[j];
    ggml_tensor * post = cgraph->nodes[k];
    if (sc->op != GGML_OP_SCALE || post->op != GGML_OP_DSV4_HC_POST || sc->src[0] != sig || post->src[2] != sc) {
        return -1;
    }
    const ggml_tensor * raw = sig->src[0];
    if (raw->type != GGML_TYPE_F32 || sig->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(raw, sc) || !ggml_is_contiguous(sc)) {
        return -1;
    }
    const int idxs[3] = { i, j, k };
    const enum ggml_op ops[3] = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };
    const int outs[1] = { k };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 3, ops, outs, 1)) {
        return -1;
    }
    // the sigmoid input is dead after the sigmoid, so the post output may have been placed on it
    if (ggml_cl_tensors_overlap(post, raw)) {
        return -1;
    }
    ggml_cl_dsv4_hc_post_sig(backend, post, raw, ggml_get_op_params_f32(sc, 0), ggml_get_op_params_f32(sc, 1));
    return k;
}

// SCALE -> SILU over a view of the scale's leading elements. Both results are kept.
static int ggml_cl_try_fuse_scale_silu(ggml_backend_t backend, const struct ggml_cgraph * cgraph, int i) {
    ggml_tensor * sc = cgraph->nodes[i];
    if (sc->op != GGML_OP_SCALE) {
        return -1;
    }
    const int j = ggml_cl_next_compute_node(cgraph, i);
    if (j < 0) {
        return -1;
    }
    ggml_tensor * su = cgraph->nodes[j];
    if (!ggml_cl_is_unary(su, GGML_UNARY_OP_SILU)) {
        return -1;
    }
    const ggml_tensor * v = su->src[0];
    if (v->op != GGML_OP_VIEW || v->view_src != sc || v->view_offs != 0) {
        return -1;
    }
    const ggml_tensor * x = sc->src[0];
    if (x->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 || su->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(sc) || !ggml_is_contiguous(v) || !ggml_is_contiguous(su)) {
        return -1;
    }
    const int64_t n   = ggml_nelements(sc);
    const int64_t n_u = ggml_nelements(su);
    if (n % 4 != 0 || n_u % 4 != 0 || n_u > n ||
        ggml_cl_off(x) % 16 != 0 || ggml_cl_off(sc) % 16 != 0 || ggml_cl_off(su) % 16 != 0) {
        return -1;
    }
    const int idxs[2] = { i, j };
    const enum ggml_op ops[2] = { GGML_OP_SCALE, GGML_OP_UNARY };
    const int outs[2] = { i, j };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 2, ops, outs, 2)) {
        return -1;
    }
    if ((ggml_cl_tensors_overlap(sc, x) && !ggml_cl_tensors_same_range(sc, x)) ||
        ggml_cl_tensors_overlap(su, x) || ggml_cl_tensors_overlap(su, sc)) {
        return -1;
    }
    auto * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    cl_kernel kernel = backend_ctx->scale.kernel_scale_silu_f32_4;
    const cl_mem   mx = ggml_cl_mem(x), ms = ggml_cl_mem(sc), mu = ggml_cl_mem(su);
    const cl_ulong ox = ggml_cl_off(x), os = ggml_cl_off(sc), ou = ggml_cl_off(su);
    const float scale = ggml_get_op_params_f32(sc, 0);
    const float bias  = ggml_get_op_params_f32(sc, 1);
    const int n4 = (int) (n / 4), n4_u = (int) (n_u / 4);
    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &mx));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_ulong), &ox));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &ms));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_ulong), &os));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &mu));
    CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_ulong), &ou));
    CL_CHECK(clSetKernelArg(kernel, 6, sizeof(float),    &scale));
    CL_CHECK(clSetKernelArg(kernel, 7, sizeof(float),    &bias));
    CL_CHECK(clSetKernelArg(kernel, 8, sizeof(int),      &n4));
    CL_CHECK(clSetKernelArg(kernel, 9, sizeof(int),      &n4_u));
    size_t lws[] = { 64, 1, 1 };
    size_t gws[] = { (size_t) CEIL_DIV(n4, 64) * 64, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, gws, lws, su);
    return j;
}

// RMS_NORM -> SCALE (the gated delta net's q/k l2 norm)
static int ggml_cl_try_fuse_rms_scale(ggml_backend_t backend, const struct ggml_cgraph * cgraph, int i) {
    ggml_tensor * rms = cgraph->nodes[i];
    if (rms->op != GGML_OP_RMS_NORM) {
        return -1;
    }
    const int j = ggml_cl_next_compute_node(cgraph, i);
    if (j < 0) {
        return -1;
    }
    ggml_tensor * sc = cgraph->nodes[j];
    if (sc->op != GGML_OP_SCALE || sc->src[0] != rms || ggml_get_op_params_f32(sc, 1) != 0.0f) {
        return -1;
    }
    const ggml_tensor * x = rms->src[0];
    if (x->type != GGML_TYPE_F32 || rms->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 ||
        x->ne[0] % 4 != 0 || !ggml_is_contiguous(rms) || !ggml_is_contiguous(sc)) {
        return -1;
    }
    const int idxs[2] = { i, j };
    const enum ggml_op ops[2] = { GGML_OP_RMS_NORM, GGML_OP_SCALE };
    const int outs[1] = { j };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 2, ops, outs, 1) || ggml_cl_tensors_overlap(sc, x)) {
        return -1;
    }
    ggml_cl_rms_norm_scaled(backend, x, rms, sc, ggml_get_op_params_f32(sc, 0));
    return j;
}

// ADD(alpha, dt) -> SOFTPLUS -> MUL(., a) ... SIGMOID(beta): the gated delta net's gate and beta
static int ggml_cl_try_fuse_gdn_gate(ggml_backend_t backend, const struct ggml_cgraph * cgraph, int i) {
    ggml_tensor * add = cgraph->nodes[i];
    if (add->op != GGML_OP_ADD) {
        return -1;
    }
    const int j = ggml_cl_next_compute_node(cgraph, i);
    const int k = j < 0 ? -1 : ggml_cl_next_compute_node(cgraph, j);
    const int l = k < 0 ? -1 : ggml_cl_next_compute_node(cgraph, k);
    if (l < 0) {
        return -1;
    }
    ggml_tensor * sp  = cgraph->nodes[j];
    ggml_tensor * mul = cgraph->nodes[k];
    ggml_tensor * sig = cgraph->nodes[l];
    if (!ggml_cl_is_unary(sp, GGML_UNARY_OP_SOFTPLUS) || mul->op != GGML_OP_MUL || !ggml_cl_is_unary(sig, GGML_UNARY_OP_SIGMOID) ||
        sp->src[0] != add || mul->src[0] != sp) {
        return -1;
    }
    const ggml_tensor * alpha = add->src[0];
    const ggml_tensor * dt    = add->src[1];
    const ggml_tensor * ga    = mul->src[1];
    const ggml_tensor * beta  = sig->src[0];
    const int64_t H = alpha->ne[0];
    const int64_t T = alpha->ne[1] * alpha->ne[2] * alpha->ne[3];
    const ggml_tensor * ts[] = { alpha, dt, ga, beta, add, sp, mul, sig };
    for (const ggml_tensor * t : ts) {
        if (t->type != GGML_TYPE_F32) {
            return -1;
        }
    }
    // alpha: rows of H contiguous floats; dt and a: H contiguous floats broadcast over the rows
    if (H % 4 != 0 || alpha->nb[0] != sizeof(float) || alpha->ne[3] != 1 || alpha->nb[2] != alpha->nb[1] * alpha->ne[1] ||
        alpha->nb[1] % 16 != 0 || ggml_cl_off(alpha) % 16 != 0 ||
        !ggml_is_contiguous(dt) || dt->ne[0] != H || ggml_nelements(dt) != H || ggml_cl_off(dt) % 16 != 0 ||
        !ggml_is_contiguous(ga) || ga->ne[0] != H || ggml_nelements(ga) != H || ggml_cl_off(ga) % 16 != 0 ||
        !ggml_is_contiguous(mul) || !ggml_are_same_shape(mul, alpha) || ggml_cl_off(mul) % 16 != 0) {
        return -1;
    }
    // beta: [1, H, T] with any element and token strides, written out contiguous
    if (beta->ne[0] != 1 || beta->ne[1] != H || beta->ne[2] * beta->ne[3] != T ||
        (beta->ne[3] != 1 && beta->nb[3] != beta->nb[2] * beta->ne[2]) || !ggml_is_contiguous(sig)) {
        return -1;
    }
    const int idxs[4] = { i, j, k, l };
    const enum ggml_op ops[4] = { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_UNARY };
    const int outs[2] = { k, l };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 4, ops, outs, 2)) {
        return -1;
    }
    if (ggml_cl_tensors_overlap(mul, alpha) || ggml_cl_tensors_overlap(mul, beta) ||
        ggml_cl_tensors_overlap(sig, alpha) || ggml_cl_tensors_overlap(sig, beta) || ggml_cl_tensors_overlap(mul, sig)) {
        return -1;
    }
    auto * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    cl_kernel kernel = backend_ctx->softplus.kernel_gdn_gate_beta_f32_4;
    const cl_mem   m_a = ggml_cl_mem(alpha), m_dt = ggml_cl_mem(dt), m_ga = ggml_cl_mem(ga), m_b = ggml_cl_mem(beta);
    const cl_mem   m_g = ggml_cl_mem(mul), m_bo = ggml_cl_mem(sig);
    const cl_ulong o_a = ggml_cl_off(alpha), o_dt = ggml_cl_off(dt), o_ga = ggml_cl_off(ga), o_b = ggml_cl_off(beta);
    const cl_ulong o_g = ggml_cl_off(mul), o_bo = ggml_cl_off(sig);
    const cl_ulong nba1 = alpha->nb[1], nbb1 = beta->nb[1], nbb2 = beta->nb[2];
    const int n_head = (int) H, n_tok = (int) T;
    int a = 0;
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &m_a));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &o_a));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nba1));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &m_dt));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &o_dt));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &m_ga));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &o_ga));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &m_b));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &o_b));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nbb1));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nbb2));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &m_g));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &o_g));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &m_bo));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &o_bo));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &n_head));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &n_tok));
    size_t lws[] = { (size_t) (H / 4), 1, 1 };
    size_t gws[] = { (size_t) (H / 4), (size_t) T, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, gws, lws, sig);
    return l;
}

// SIGMOID(g) -> MUL(b, .) -> ADD(a, .): a shared expert scaled by its one-per-token gate and added
static int ggml_cl_try_fuse_shexp_gate(ggml_backend_t backend, const struct ggml_cgraph * cgraph, int i) {
    ggml_tensor * sig = cgraph->nodes[i];
    if (!ggml_cl_is_unary(sig, GGML_UNARY_OP_SIGMOID)) {
        return -1;
    }
    const int j = ggml_cl_next_compute_node(cgraph, i);
    const int k = j < 0 ? -1 : ggml_cl_next_compute_node(cgraph, j);
    if (k < 0) {
        return -1;
    }
    ggml_tensor * mul = cgraph->nodes[j];
    ggml_tensor * add = cgraph->nodes[k];
    if (mul->op != GGML_OP_MUL || add->op != GGML_OP_ADD) {
        return -1;
    }
    const ggml_tensor * b = mul->src[0] == sig ? mul->src[1] : mul->src[0];
    const ggml_tensor * a = add->src[0] == mul ? add->src[1] : add->src[0];
    const ggml_tensor * g = sig->src[0];
    if ((mul->src[0] != sig && mul->src[1] != sig) || (add->src[0] != mul && add->src[1] != mul)) {
        return -1;
    }
    const int64_t N = b->ne[0];
    const ggml_tensor * ts[] = { g, sig, b, mul, a, add };
    for (const ggml_tensor * t : ts) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
            return -1;
        }
    }
    if (g->ne[0] != 1 || N % 4 != 0 || !ggml_are_same_shape(a, b) || !ggml_are_same_shape(add, b) ||
        b->ne[1] != g->ne[1] || b->ne[2] != g->ne[2] || b->ne[3] != g->ne[3] ||
        ggml_cl_off(a) % 16 != 0 || ggml_cl_off(b) % 16 != 0 || ggml_cl_off(add) % 16 != 0) {
        return -1;
    }
    const int idxs[3] = { i, j, k };
    const enum ggml_op ops[3] = { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };
    const int outs[1] = { k };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 3, ops, outs, 1)) {
        return -1;
    }
    if (ggml_cl_tensors_overlap(add, g) ||
        (ggml_cl_tensors_overlap(add, a) && !ggml_cl_tensors_same_range(add, a)) ||
        (ggml_cl_tensors_overlap(add, b) && !ggml_cl_tensors_same_range(add, b))) {
        return -1;
    }
    auto * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    cl_kernel kernel = backend_ctx->sigmoid.kernel_sigmoid_mul_add_f32_4;
    const cl_mem   m_a = ggml_cl_mem(a), m_b = ggml_cl_mem(b), m_g = ggml_cl_mem(g), m_d = ggml_cl_mem(add);
    const cl_ulong o_a = ggml_cl_off(a), o_b = ggml_cl_off(b), o_g = ggml_cl_off(g), o_d = ggml_cl_off(add);
    const int n4 = (int) (N / 4);
    const int n4_tot = (int) (ggml_nelements(add) / 4);
    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &m_a));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_ulong), &o_a));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &m_b));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_ulong), &o_b));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &m_g));
    CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_ulong), &o_g));
    CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_mem),   &m_d));
    CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_ulong), &o_d));
    CL_CHECK(clSetKernelArg(kernel, 8, sizeof(int),      &n4));
    CL_CHECK(clSetKernelArg(kernel, 9, sizeof(int),      &n4_tot));
    size_t lws[] = { 64, 1, 1 };
    size_t gws[] = { (size_t) CEIL_DIV(n4_tot, 64) * 64, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, gws, lws, add);
    return k;
}

// MUL_MAT(w, x) with a single output -> SIGMOID(g) -> MUL(b, .) -> ADD(a, .): as above, with the gate's dot product
static int ggml_cl_try_fuse_shexp_dot(ggml_backend_t backend, const struct ggml_cgraph * cgraph, int i) {
    auto * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    cl_kernel kernel = backend_ctx->sigmoid.kernel_dot_sigmoid_mul_add_f32_4;
    ggml_tensor * mm = cgraph->nodes[i];
    if (mm->op != GGML_OP_MUL_MAT || ggml_nelements(mm) != 1 || kernel == nullptr) {
        return -1;
    }
    const int j = ggml_cl_next_compute_node(cgraph, i);
    const int k = j < 0 ? -1 : ggml_cl_next_compute_node(cgraph, j);
    const int l = k < 0 ? -1 : ggml_cl_next_compute_node(cgraph, k);
    if (l < 0) {
        return -1;
    }
    ggml_tensor * sig = cgraph->nodes[j];
    ggml_tensor * mul = cgraph->nodes[k];
    ggml_tensor * add = cgraph->nodes[l];
    if (!ggml_cl_is_unary(sig, GGML_UNARY_OP_SIGMOID) || sig->src[0] != mm || mul->op != GGML_OP_MUL || add->op != GGML_OP_ADD ||
        (mul->src[0] != sig && mul->src[1] != sig) || (add->src[0] != mul && add->src[1] != mul)) {
        return -1;
    }
    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * x = mm->src[1];
    const ggml_tensor * b = mul->src[0] == sig ? mul->src[1] : mul->src[0];
    const ggml_tensor * a = add->src[0] == mul ? add->src[1] : add->src[0];
    if (!ggml_cl_is_f32x4(w) || !ggml_cl_is_f32x4(x) || !ggml_cl_is_f32x4(a) || !ggml_cl_is_f32x4(b) || !ggml_cl_is_f32x4(add) ||
        !ggml_are_same_shape(a, b) || !ggml_are_same_shape(add, b)) {
        return -1;
    }
    const int idxs[4] = { i, j, k, l };
    const enum ggml_op ops[4] = { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };
    const int outs[1] = { l };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 4, ops, outs, 1) ||
        ggml_cl_tensors_overlap(add, w) || ggml_cl_tensors_overlap(add, x) ||
        (ggml_cl_tensors_overlap(add, a) && !ggml_cl_tensors_same_range(add, a)) ||
        (ggml_cl_tensors_overlap(add, b) && !ggml_cl_tensors_same_range(add, b))) {
        return -1;
    }
    const ggml_tensor * ts[] = { a, b, x, w, add };
    int n = 0;
    for (const ggml_tensor * t : ts) {
        const cl_mem   m = ggml_cl_mem(t);
        const cl_ulong o = ggml_cl_off(t);
        CL_CHECK(clSetKernelArg(kernel, n++, sizeof(cl_mem),   &m));
        CL_CHECK(clSetKernelArg(kernel, n++, sizeof(cl_ulong), &o));
    }
    const int nx4 = (int) (ggml_nelements(x)/4);
    const int n4  = (int) (ggml_nelements(add)/4);
    CL_CHECK(clSetKernelArg(kernel, n++, sizeof(int), &nx4));
    CL_CHECK(clSetKernelArg(kernel, n++, sizeof(int), &n4));
    size_t lws[] = { 256, 1, 1 };
    size_t gws[] = { 256, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, gws, lws, add);
    return l;
}

// MUL_MAT(gate weight, x) -> DSV4_HC_PRE (gated by it), or MUL_MAT(down weight, x) -> SCALE -> SILU over its first rows
static int ggml_cl_try_fuse_hc_proj(ggml_backend_t backend, const struct ggml_cgraph * cgraph, int i, int tiny) {
    ggml_tensor * mm = cgraph->nodes[i];
    if (mm->op != GGML_OP_MUL_MAT || mm->src[0]->type != GGML_TYPE_Q8_0 || !ggml_cl_is_f32x4(mm->src[1]) ||
        mm->src[1]->ne[0]*mm->src[1]->ne[1] != ggml_nelements(mm->src[1])) {
        return -1;
    }
    const int64_t n_cols = mm->src[1]->ne[1];
    const int j = ggml_cl_next_compute_node(cgraph, i);
    if (j < 0) {
        return -1;
    }
    ggml_tensor * next = cgraph->nodes[j];
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    if (n_cols == 1 && (tiny & GGML_CL_TINY_HC_PRE) && next->op == GGML_OP_DSV4_HC_PRE && ggml_get_op_params_i32(next, 1) != 0) {
        const ggml_tensor * x = next->src[0];
        const ggml_tensor * g = next->src[1];
        int i_g = -1;
        for (int n = i + 1; n < j; ++n) {
            if (cgraph->nodes[n] == g) {
                i_g = n;
            }
        }
        if (i_g < 0 || g->op != GGML_OP_RESHAPE || g->src[0] != mm || x->ne[1] != 4 || !ggml_are_same_shape(g, x) ||
            ggml_nelements(x) != ggml_nelements(mm) || !ggml_cl_is_f32x4(x) || !ggml_cl_is_f32x4(next)) {
            return -1;
        }
        const int idxs[3] = { i, i_g, j };
        const enum ggml_op ops[3] = { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_DSV4_HC_PRE };
        const int outs[1] = { j };
        if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 3, ops, outs, 1) ||
            ggml_cl_tensors_overlap(next, x) || ggml_cl_tensors_overlap(next, mm->src[1])) {
            return -1;
        }
        return ggml_cl_mul_mat_q8_0_hc_pre_fused(backend, mm, next) ? j : -1;
    }
#endif
#ifdef GGML_OPENCL_SOA_Q
    if ((tiny & GGML_CL_TINY_HC_DOWN) && next->op == GGML_OP_SCALE && next->src[0] == mm) {
        int k = ggml_cl_next_compute_node(cgraph, j);
        if (k < 0) {
            return -1;
        }
        // the first rows of several tokens are made contiguous before the silu
        int i_c = -1;
        if (n_cols > 1) {
            i_c = k;
            k = ggml_cl_next_compute_node(cgraph, i_c);
            if (k < 0 || cgraph->nodes[i_c]->op != GGML_OP_CONT || cgraph->nodes[k]->src[0] != cgraph->nodes[i_c]) {
                return -1;
            }
        }
        ggml_tensor * su = cgraph->nodes[k];
        if (!ggml_cl_is_unary(su, GGML_UNARY_OP_SILU)) {
            return -1;
        }
        const ggml_tensor * v = i_c < 0 ? su->src[0] : cgraph->nodes[i_c]->src[0];
        if (v->op != GGML_OP_VIEW || v->view_src != next || v->view_offs != 0 || v->nb[0] != sizeof(float) ||
            v->ne[0] % 4 != 0 || v->ne[1] != n_cols || v->nb[1] != (n_cols > 1 ? next->nb[1] : v->nb[1]) || ggml_nelements(v) != v->ne[0]*n_cols ||
            !ggml_cl_is_f32x4(next) || !ggml_cl_is_f32x4(su)) {
            return -1;
        }
        const int idxs[4] = { i, j, i_c < 0 ? k : i_c, k };
        const enum ggml_op ops[4] = { GGML_OP_MUL_MAT, GGML_OP_SCALE, i_c < 0 ? GGML_OP_UNARY : GGML_OP_CONT, GGML_OP_UNARY };
        const int outs[2] = { j, k };
        if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, i_c < 0 ? 3 : 4, ops, outs, 2) || ggml_cl_tensors_overlap(su, next) ||
            ggml_cl_tensors_overlap(next, mm->src[1]) || ggml_cl_tensors_overlap(su, mm->src[1])) {
            return -1;
        }
        return ggml_cl_mul_mat_q8_0_scale_silu_fused(backend, mm, next, su) ? k : -1;
    }
#endif
    GGML_UNUSED(tiny);
    return -1;
}

// One token of a delta net's conv: CONCAT(state, x^T) -> CPY(newest 3 columns -> cell) -> SSM_CONV -> SILU, and the
// RMS_NORM -> SCALE of q and of k (rows of 128 at the start of the output) when they follow
static int ggml_cl_try_fuse_conv_step(ggml_backend_t backend, const struct ggml_cgraph * cgraph, int i) {
    auto * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    cl_kernel kernel = backend_ctx->ssm_conv.kernel_ssm_conv_step_f32_4;
    ggml_tensor * cat = cgraph->nodes[i];
    if (cat->op != GGML_OP_CONCAT || cat->ne[0] != 4 || cat->ne[2] != 1 || cat->ne[3] != 1 || kernel == nullptr ||
        ggml_get_op_params_i32(cat, 0) != 0) {
        return -1;
    }
    int n[8] = { i };
    int cnt = 1;
    for (; cnt < 8; ++cnt) {
        n[cnt] = ggml_cl_next_compute_node(cgraph, n[cnt - 1]);
        if (n[cnt] < 0) {
            break;
        }
    }
    if (cnt < 4) {
        return -1;
    }
    ggml_tensor * cpy  = cgraph->nodes[n[1]];
    ggml_tensor * conv = cgraph->nodes[n[2]];
    ggml_tensor * su   = cgraph->nodes[n[3]];
    if (cpy->op != GGML_OP_CPY || conv->op != GGML_OP_SSM_CONV || conv->src[0] != cat ||
        !ggml_cl_is_unary(su, GGML_UNARY_OP_SILU) || su->src[0] != conv) {
        return -1;
    }
    const ggml_tensor * st   = cat->src[0];
    const ggml_tensor * x    = cat->src[1];
    const ggml_tensor * last = cpy->src[0];
    const ggml_tensor * w    = conv->src[1];
    const int64_t C = cat->ne[1];
    int i_last = -1;
    for (int m = i + 1; m < n[1]; ++m) {
        if (cgraph->nodes[m] == last) {
            i_last = m;
        }
    }
    if (i_last < 0 || last->op != GGML_OP_VIEW || last->view_src != cat || last->view_offs != sizeof(float) ||
        last->ne[0] != 3 || last->ne[1] != C || last->nb[1] != cat->nb[1] ||
        C % 256 != 0 || st->ne[0] != 3 || !ggml_cl_is_f32x4(st) || !ggml_is_contiguous(cat) ||
        x->type != GGML_TYPE_F32 || x->ne[0] != 1 || x->nb[1] != sizeof(float) || w->ne[0] != 4 || !ggml_cl_is_f32x4(w) ||
        !ggml_cl_is_f32x4(cpy) || ggml_nelements(cpy) != 3*C || !ggml_cl_is_f32x4(su) || ggml_nelements(su) != C) {
        return -1;
    }
    if ((ggml_cl_tensors_overlap(cpy, st) && !ggml_cl_tensors_same_range(cpy, st)) || ggml_cl_tensors_overlap(cpy, x) ||
        ggml_cl_tensors_overlap(cpy, w) || ggml_cl_tensors_overlap(su, st) || ggml_cl_tensors_overlap(su, x) ||
        ggml_cl_tensors_overlap(su, w) || ggml_cl_tensors_overlap(su, cpy)) {
        return -1;
    }

    // q and k
    const ggml_tensor * qk[2] = { su, su };
    int   n_norm = 0;
    float eps    = 0.0f;
    float oscale = 0.0f;
    if (cnt == 8) {
        bool ok = true;
        for (int s = 0; s < 2 && ok; ++s) {
            const ggml_tensor * rms = cgraph->nodes[n[4 + 2*s]];
            const ggml_tensor * sc  = cgraph->nodes[n[5 + 2*s]];
            const ggml_tensor * v   = rms->src[0];
            ok = rms->op == GGML_OP_RMS_NORM && sc->op == GGML_OP_SCALE && sc->src[0] == rms && ggml_get_op_params_f32(sc, 1) == 0.0f &&
                 v->op == GGML_OP_VIEW && v->view_src == su && v->ne[0] == 128 && ggml_is_contiguous(v) && ggml_cl_is_f32x4(sc);
            if (!ok) {
                break;
            }
            if (s == 0) {
                n_norm = (int) (2*ggml_nelements(v)/128);
                eps    = ggml_get_op_params_f32(rms, 0);
                oscale = ggml_get_op_params_f32(sc,  0);
            }
            ok = v->view_offs == s*ggml_nbytes(v) && ggml_nelements(v)*2 == (int64_t) n_norm*128 && (int64_t) n_norm*128 <= C &&
                 ggml_get_op_params_f32(rms, 0) == eps && ggml_get_op_params_f32(sc, 0) == oscale &&
                 !ggml_cl_tensors_overlap(sc, st) && !ggml_cl_tensors_overlap(sc, x) && !ggml_cl_tensors_overlap(sc, w) &&
                 !ggml_cl_tensors_overlap(sc, cpy) && !ggml_cl_tensors_overlap(sc, su);
            qk[s] = sc;
        }
        if (!ok || ggml_cl_tensors_overlap(qk[0], qk[1])) {
            n_norm = 0;
            qk[0] = qk[1] = su;
        }
    }

    const int idxs[9] = { i, i_last, n[1], n[2], n[3], n[4], n[5], n[6], n[7] };
    const enum ggml_op ops[9] = { GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_UNARY,
                                  GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_SCALE };
    const int outs[4] = { n[1], n[3], n[5], n[7] };
    if (n_norm > 0 && !ggml_can_fuse_subgraph_ext(cgraph, idxs, 9, ops, outs, 4)) {
        n_norm = 0;
        qk[0] = qk[1] = su;
    }
    if (n_norm == 0 && !ggml_can_fuse_subgraph_ext(cgraph, idxs, 5, ops, outs, 2)) {
        return -1;
    }

    const ggml_tensor * ts[] = { st, x, w, cpy, su, qk[0], qk[1] };
    int a = 0;
    for (const ggml_tensor * t : ts) {
        const cl_mem   m = ggml_cl_mem(t);
        const cl_ulong o = ggml_cl_off(t);
        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &m));
        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &o));
    }
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),   &n_norm));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(float), &eps));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(float), &oscale));
    size_t lws[] = { 64, 1, 1 };
    size_t gws[] = { (size_t) C/4, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, gws, lws, su);
    return n_norm > 0 ? n[7] : n[3];
}

// Whether node r starts, or is part of, a fused form that does not apply a folded CLAMP: that CLAMP stays a node.
static bool ggml_opencl_clamp_reader_fused(const ggml_backend_opencl_context * backend_ctx, const struct ggml_cgraph * cgraph, int r) {
    const ggml_tensor * reader = cgraph->nodes[r];
    const int n1 = ggml_cl_next_compute_node(cgraph, r);
    const ggml_tensor * next = n1 >= 0 ? cgraph->nodes[n1] : nullptr;
    if (reader->op == GGML_OP_RMS_NORM) {
        return (next && next->op == GGML_OP_SCALE) ||
               ggml_opencl_can_fuse(backend_ctx, cgraph, r, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_MUL }) ||
               ggml_opencl_can_fuse(backend_ctx, cgraph, r, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }) ||
               ggml_opencl_can_fuse(backend_ctx, cgraph, r, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_ROPE });
    }
    if (reader->op == GGML_OP_MUL_MAT) {
        // MUL_MAT + GELU (+ MUL), and either MUL_MAT of MUL_MAT + MUL_MAT + GLU
        const int n2 = n1 >= 0 ? ggml_cl_next_compute_node(cgraph, n1) : -1;
        return next && (next->op == GGML_OP_UNARY || next->op == GGML_OP_GLU ||
                        (next->op == GGML_OP_MUL_MAT && n2 >= 0 && cgraph->nodes[n2]->op == GGML_OP_GLU));
    }
    return false;
}

// ADD(x, bias row) -> VIEW -> ROPE -> VIEW -> ROPE: the bias add of a fused qkv projection.
// Its only readers are the views of its thirds; the first two are read by one vision ROPE each
// and by nothing else, so only the last third of the add is needed.
static bool ggml_opencl_can_fuse_qkv_rope(const ggml_backend_opencl_context * backend_ctx, const struct ggml_cgraph * cgraph, int i) {
    if (backend_ctx->rope.kernel_rope_vision_f32_qkv == nullptr || i + 5 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * add = cgraph->nodes[i];
    if (add->op != GGML_OP_ADD || add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add) || add->view_src != nullptr ||
        add->ne[0] % 3 != 0 || add->ne[2] != 1 || add->ne[3] != 1 || (add->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ggml_node_get_use_count(cgraph, i) != 3) {
        return false;
    }
    const ggml_tensor * x    = add->src[0];
    const ggml_tensor * bias = add->src[1];
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || !ggml_are_same_shape(x, add) ||
        bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias) || bias->ne[0] != add->ne[0] || ggml_nrows(bias) != 1) {
        return false;
    }
    const size_t n = add->ne[0] / 3;
    // the third reader of the add
    const ggml_tensor * view_v = nullptr;
    for (int j = i + 5; j < cgraph->n_nodes && view_v == nullptr; ++j) {
        if (cgraph->nodes[j]->src[0] == add) {
            view_v = cgraph->nodes[j];
        }
    }
    const ggml_tensor * views[3] = { cgraph->nodes[i + 1], cgraph->nodes[i + 3], view_v };
    for (int j = 0; j < 3; ++j) {
        const ggml_tensor * view = views[j];
        if (view == nullptr || view->op != GGML_OP_VIEW || view->view_src != add || view->view_offs != j * n * sizeof(float) ||
            (view->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || (size_t) (view->ne[0] * view->ne[1]) != n ||
            view->ne[2] != add->ne[1] || view->ne[3] != 1 || view->nb[1] != view->ne[0] * sizeof(float) ||
            view->nb[2] != add->nb[1]) {
            return false;
        }
    }
    const ggml_tensor * rope_q = cgraph->nodes[i + 2];
    const ggml_tensor * rope_k = cgraph->nodes[i + 4];
    for (int j = 0; j < 2; ++j) {
        const ggml_tensor * view = cgraph->nodes[i + 1 + 2*j];
        const ggml_tensor * rope = cgraph->nodes[i + 2 + 2*j];
        if (rope->op != GGML_OP_ROPE || rope->src[0] != view || rope->src[2] != nullptr || rope->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(rope) || !ggml_are_same_shape(rope, view) || (rope->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            ggml_node_get_use_count(cgraph, i + 1 + 2*j) != 1 || rope->src[1] != rope_q->src[1] ||
            memcmp(rope->op_params, rope_q->op_params, sizeof(rope->op_params)) != 0) {
            return false;
        }
        // written at the add: x is still read then
        if (ggml_cl_tensors_overlap(rope, x) || ggml_cl_tensors_overlap(rope, add) || ggml_cl_tensors_overlap(rope, bias)) {
            return false;
        }
    }
    const ggml_tensor * pos = rope_q->src[1];
    const int32_t * params = (const int32_t *) rope_q->op_params;
    if (params[2] != GGML_ROPE_TYPE_VISION || rope_q->ne[0] % 2 != 0 || params[1] != rope_q->ne[0] / 2 || params[15] != 0 ||
        pos->type != GGML_TYPE_I32 || pos->ne[0] < 2 * rope_q->ne[2] || ggml_cl_tensors_overlap(rope_q, rope_k)) {
        return false;
    }
    // V is written where the add writes it: over x (a work-item reads its elements first) or apart from it
    if (add->extra == nullptr || x->extra == nullptr || ggml_cl_tensors_overlap(add, bias) ||
        (ggml_cl_tensors_overlap(add, x) &&
         ((const ggml_tensor_extra_cl *) add->extra)->offset + add->view_offs != ((const ggml_tensor_extra_cl *) x->extra)->offset + x->view_offs)) {
        return false;
    }
    return true;
}

// ADD -> NORM(that add) -> MUL(norm, w) -> ADD(mul, e), with a bias ADD in front when with_bias:
// the residual add may have other readers (it is still written), the bias add only the residual
// add. Operands contiguous f32 of one shape, the bias, w and e one row of ne00.
static bool ggml_opencl_can_fuse_add_norm(const ggml_backend_opencl_context * backend_ctx, const struct ggml_cgraph * cgraph, int i, bool with_bias) {
    const int j = with_bias ? i + 1 : i;
    if (backend_ctx->norm.kernel_add_norm_mul_add == nullptr || j + 3 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * add  = cgraph->nodes[j];
    const ggml_tensor * norm = cgraph->nodes[j + 1];
    if (add->op != GGML_OP_ADD || norm->src[0] != add ||
        !ggml_opencl_can_fuse(backend_ctx, cgraph, j + 1, { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD })) {
        return false;
    }
    const ggml_tensor * mul  = cgraph->nodes[j + 2];
    const ggml_tensor * add2 = cgraph->nodes[j + 3];
    const ggml_tensor * a = add->src[0];
    const ggml_tensor * b = add->src[1];
    const ggml_tensor * c = nullptr;
    const ggml_tensor * w = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    const ggml_tensor * e = add2->src[0] == mul ? add2->src[1] : add2->src[0];
    if (with_bias) {
        const ggml_tensor * bias = cgraph->nodes[i];
        if (bias->op != GGML_OP_ADD || (a == bias) == (b == bias) || (bias->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            !ggml_node_has_n_uses(cgraph, i, 1)) {
            return false;
        }
        a = a == bias ? b : a;
        b = bias->src[0];
        c = bias->src[1];
        if (c->type != GGML_TYPE_F32 || !ggml_is_contiguous(c) || c->ne[0] != add->ne[0] || ggml_nrows(c) != 1) {
            return false;
        }
    }
    if (add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add) || !ggml_is_contiguous(add2) ||
        ggml_nrows(w) != 1 || ggml_nrows(e) != 1) {
        return false;
    }
    // the pool may place s or y over an operand that is dead by then: fine at the same address
    // (a work-item reads its elements before it writes them), not when shifted
    for (const ggml_tensor * x : { a, b }) {
        if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || !ggml_are_same_shape(x, add)) {
            return false;
        }
        for (const ggml_tensor * d : { add, add2 }) {
            if (ggml_cl_tensors_overlap(d, x) && (d->extra == nullptr || x->extra == nullptr ||
                ((const ggml_tensor_extra_cl *) d->extra)->offset + d->view_offs != ((const ggml_tensor_extra_cl *) x->extra)->offset + x->view_offs)) {
                return false;
            }
        }
    }
    for (const ggml_tensor * x : { c, w, e }) {
        if (x != nullptr && (ggml_cl_tensors_overlap(add, x) || ggml_cl_tensors_overlap(add2, x))) {
            return false;
        }
    }
    return true;
}

// Walk the cgraph and dispatch each node's kernels. When backend_ctx->rec_active
// is set, the per-op enqueue helper records into the recordable queue instead of
// the live queue (so this same path both executes normally and captures a
// recording, with no per-op changes). sync_with_other_backends is skipped while
// recording: it is a cross-backend host sync, not part of the dispatch sequence,
// and the single replay handles ordering on the live queue.
static void ggml_backend_opencl_exec_graph_nodes(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    // Nodes already executed early as part of a cross-gap fusion (e.g. a SET_ROWS
    // whose K-cache scatter was folded into an earlier rms+rope dispatch). Skipped
    // when the loop reaches them.
    std::vector<char> skip_node(cgraph->n_nodes, 0);
    // gated_delta_net reading its input state straight from the recurrent cache:
    // the get_rows that gathered it runs before the gdn, so it is marked up front.
    if (!backend_ctx->disable_fusion && backend_ctx->fuse_gdn_state) {
        ggml_opencl_mark_gdn_state_fusions(cgraph, skip_node);
    }
    // Feed the queue from a fast core; the driver's own threads were pinned at init.
    ggml_cl_pin_self pin;
    backend_ctx->graph_serial++;
    // nodes that read a folded CLAMP: they take only the paths that apply it
    std::vector<char> fold_reader(cgraph->n_nodes, 0);
    const std::vector<char> skip_before = skip_node;
    backend_ctx->clamp_folds.clear();
    if (!backend_ctx->disable_fusion && backend_ctx->fuse_clamp) {
        ggml_opencl_mark_clamp_folds(backend_ctx, cgraph, skip_node, fold_reader);
    }
    backend_ctx->q8_act_reuse.clear();
    backend_ctx->q8_act_live.mem = nullptr;
    backend_ctx->q8_act_reuse_ok = false;
    backend_ctx->glu_folds.clear();
    backend_ctx->fa_cast_folds.clear();
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    if (!backend_ctx->disable_fusion && backend_ctx->fuse_fa_cast &&
        backend_ctx->fa.kernel_repack_k_for_wmm_f32 != nullptr && backend_ctx->fa.kernel_repack_v_for_wmm_f32 != nullptr) {
        ggml_opencl_mark_fa_cast_folds(backend_ctx, cgraph, skip_node);
    }
    if (!backend_ctx->disable_fusion && backend_ctx->fuse_glu_q8_act &&
        backend_ctx->mul_mat.kernel_quant_a_q8_1_geglu != nullptr) {
        ggml_opencl_mark_glu_folds(backend_ctx, cgraph, skip_node, fold_reader);
    }
    if (!backend_ctx->disable_fusion && backend_ctx->fuse_gelu_q8_act &&
        backend_ctx->mul_mat.kernel_quant_a_q8_1_gelu != nullptr) {
        ggml_opencl_mark_gelu_folds(backend_ctx, cgraph, skip_node, fold_reader);
    }
    if (!backend_ctx->disable_fusion && backend_ctx->share_q8_act) {
        ggml_opencl_mark_q8_act_reuse(backend_ctx, cgraph, skip_node);
    }
#endif

    int prev_i = -1;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        // nodes run inside a fused form did not pass the q8_act checks below
        if (i != prev_i + 1) {
            backend_ctx->q8_act_live.mem = nullptr;
            // and a node folded into its reader is not written: a fused form must not take it
            for (int k = prev_i + 1; k < i; ++k) {
                if (skip_node[k] && !skip_before[k] && cgraph->nodes[k]->op != GGML_OP_CPY) {
                    GGML_ABORT("%s: a fused op ran over the folded node %s", __func__, cgraph->nodes[k]->name);
                }
            }
        }
        prev_i = i;

        if (skip_node[i]) {
            continue;
        }

        // NOTE: this may oversynchronize by synchronizing with
        //       backends/devices which don't compute 'cgraph's
        //       dependencies.
        if (!backend_ctx->rec_active) {
            sync_with_other_backends(backend);
        }

        if (ggml_is_empty(node) || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE || node->op == GGML_OP_NONE) {
            continue;
        }

        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) {
            // the scratch buffers hold a known activation only while every GEMM since went through the quantizer
            backend_ctx->q8_act_reuse_ok = std::find(backend_ctx->q8_act_reuse.begin(), backend_ctx->q8_act_reuse.end(), node) !=
                                           backend_ctx->q8_act_reuse.end();
            if (!backend_ctx->q8_act_quantized || !backend_ctx->q8_act_reuse_ok) {
                backend_ctx->q8_act_live.mem = nullptr;
            }
            backend_ctx->q8_act_quantized = false;
        } else {
            backend_ctx->q8_act_reuse_ok = false;
        }

        if (fold_reader[i]) {
            if (ggml_opencl_can_fuse(backend_ctx, cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD })) {
                ggml_opencl_op_rms_norm_mul_add_fused(backend, node, cgraph->nodes[i+1], cgraph->nodes[i+2]);
                i += 2;
                continue;
            }
            if (ggml_opencl_can_fuse(backend_ctx, cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL })) {
                ggml_opencl_op_rms_norm_fused(backend, node, cgraph->nodes[i+1]);
                i++;
                continue;
            }
            GGML_ASSERT(ggml_cl_compute_forward(backend, node));
            continue;
        }

        // [add (bias row)] + add (residual) + norm + mul + add: the adds in front of a LayerNorm.
        // Opt out GGML_OPENCL_FUSE_ADD_NORM=0.
        if (!backend_ctx->disable_fusion && backend_ctx->fuse_add_norm && node->op == GGML_OP_ADD) {
            const int k = ggml_opencl_can_fuse_add_norm(backend_ctx, cgraph, i, true)  ? 1 :
                          ggml_opencl_can_fuse_add_norm(backend_ctx, cgraph, i, false) ? 0 : -1;
            if (k >= 0) {
                ggml_opencl_op_add_norm_fused(backend, k ? node : nullptr, cgraph->nodes[i+k], cgraph->nodes[i+k+1],
                                              cgraph->nodes[i+k+2], cgraph->nodes[i+k+3]);
                i += k + 3;
                continue;
            }
        }
        if (!backend_ctx->disable_fusion && ggml_opencl_can_fuse(backend_ctx, cgraph, i, { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD })) {
            ggml_opencl_op_norm_fused(backend, node, cgraph->nodes[i+1], cgraph->nodes[i+2]);
            i += 2;
            continue;
        }
        // add (qkv bias) + rope (Q) + rope (K): the bias is added where Q and K are rotated.
        // Opt out GGML_OPENCL_FUSE_QKV_ROPE=0.
        if (!backend_ctx->disable_fusion && backend_ctx->fuse_qkv_rope && ggml_opencl_can_fuse_qkv_rope(backend_ctx, cgraph, i)) {
            ggml_opencl_op_add_rope_fused(backend, node, cgraph->nodes[i+2], cgraph->nodes[i+4]);
            i += 4;
            continue;
        }
        if (!backend_ctx->disable_fusion && ggml_opencl_can_fuse(backend_ctx, cgraph, i, { GGML_OP_GROUP_NORM, GGML_OP_MUL, GGML_OP_ADD })) {
            ggml_opencl_op_group_norm_fused(backend, node, cgraph->nodes[i+1], cgraph->nodes[i+2]);
            i += 2;
            continue;
        }
        if (!backend_ctx->disable_fusion && backend_ctx->fuse_rope_set_rows &&
            ggml_opencl_can_fuse(backend_ctx, cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS })) {
            ggml_cl_rope_set_rows(backend, node, cgraph->nodes[i+1], cgraph->nodes[i+2]);
            i += 2;
            continue;
        }
        // gated_delta_net -> cpy(snapshot tail -> recurrent cache). Byte-identical
        // to the unfused pair; saves the cpy dispatch and its S_v*S_v*H_v*w floats
        // of traffic per layer (24 MB at verify width 8 on Qwen3.8-27B).
        // The input side is the mirror image: the get_rows(cache, ids) that
        // gathered the state is skipped (marked above) and the kernel reads the
        // cache rows in place, saving another D*n_seqs floats per layer.
        if (!backend_ctx->disable_fusion && node->op == GGML_OP_GATED_DELTA_NET &&
            (backend_ctx->fuse_gdn_cache || backend_ctx->fuse_gdn_state)) {
            ggml_opencl_gdn_fused_cache cache;
            const int skip = backend_ctx->fuse_gdn_cache ? ggml_opencl_try_gdn_cache_fusion(cgraph, i, cache) : 0;
            bool state_fused = false;
            if (backend_ctx->fuse_gdn_state) {
                const int gr_idx = ggml_opencl_try_gdn_state_fusion(cgraph, i, cache);
                state_fused = gr_idx >= 0 && skip_node[gr_idx];
            }
            if (!state_fused) {
                cache.state_rows = nullptr;
                cache.state_ids  = nullptr;
                cache.state_row_stride = 0;
            }
            if (skip > 0 || state_fused) {
                ggml_cl_gated_delta_net_impl(backend, node, &cache);
                i += skip;
                continue;
            }
        }
        // cpy x K at fixed offset steps -> one launch. The conv-state snapshots of a
        // delta-net layer are K such copies (8 launches of 30720 floats at verify
        // width 8 on Qwen3.8-27B); byte-identical, saves the launches.
        if (!backend_ctx->disable_fusion && backend_ctx->fuse_cpy_slots &&
            node->op == GGML_OP_CPY) {
            int last_idx = i;
            const int n_slots = ggml_opencl_try_cpy_slots(backend_ctx, cgraph, i, &last_idx);
            if (n_slots > 1) {
                ggml_cl_cpy_slots(backend, cgraph, i, last_idx, n_slots);
                i = last_idx;
                continue;
            }
        }

        if (!backend_ctx->disable_fusion && node->op == GGML_OP_MUL_MAT &&
            backend_ctx->mul_mat.kernel_mul_mv_f16_f32_pl[0][0] != nullptr) {
            const int last = ggml_opencl_try_pl_gelu_mul(backend, cgraph, i);
            if (last > 0) {
                i = last;
                continue;
            }
        }

        // Gemma-4 per-layer-embedding block megakernel (software grid barrier):
        // collapse the 8-op chain (DG48..65) into one dispatch. Opt-in via
        // GGML_OPENCL_MEGA_PERLAYER. Checked before the rms_add fuse so it wins
        // over the inner rms_norm+mul+add sub-pattern it contains.
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        int mega_idx[8];
        if (backend_ctx->mega_perlayer && !backend_ctx->disable_fusion &&
            ggml_opencl_can_fuse_gemma4_perlayer_block(backend_ctx, cgraph, i, mega_idx)) {
            ggml_opencl_op_gemma4_perlayer_block(backend, cgraph, mega_idx);
            i = mega_idx[7];   // jump past the whole block (interspersed no-ops produce no kernels)
            continue;
        }
#endif

        // Fuse mul_mat(f32) + gelu — fold the GELU activation into the f32 matmul
        // epilogue (Gemma-4 inp_gate gate). Opt-in GGML_OPENCL_FUSE_MM_GELU=1: it
        // is numerically faithful but NOT byte-identical (the epilogue uses scalar
        // tanh vs the standalone kernel_gelu_4's vector tanh), and the isolated
        // gain is below the tg noise floor, so it is off by default.
        if (backend_ctx->fuse_mm_gelu && !backend_ctx->disable_fusion &&
            ggml_opencl_can_fuse(backend_ctx, cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_UNARY })) {
            ggml_cl_mul_mat_f32_gelu_fused(backend, node, cgraph->nodes[i+1]);
            i += 1;
            continue;
        }

        if (!backend_ctx->disable_fusion && ggml_cl_fuse_tiny_mask() != 0) {
            const int tiny = ggml_cl_fuse_tiny_mask();
            int last = -1;
            if (last < 0 && (tiny & GGML_CL_TINY_HC_POST))    { last = ggml_cl_try_fuse_hc_post_sig(backend, cgraph, i); }
            if (last < 0 && (tiny & GGML_CL_TINY_CONV_STEP))  { last = ggml_cl_try_fuse_conv_step(backend, cgraph, i); }
            if (last < 0 && (tiny & (GGML_CL_TINY_HC_PRE | GGML_CL_TINY_HC_DOWN))) { last = ggml_cl_try_fuse_hc_proj(backend, cgraph, i, tiny); }
            if (last < 0 && (tiny & GGML_CL_TINY_SHEXP_DOT))  { last = ggml_cl_try_fuse_shexp_dot(backend, cgraph, i); }
            if (last < 0 && (tiny & GGML_CL_TINY_SHEXP))      { last = ggml_cl_try_fuse_shexp_gate(backend, cgraph, i); }
            if (last < 0 && (tiny & GGML_CL_TINY_SCALE_SILU)) { last = ggml_cl_try_fuse_scale_silu(backend, cgraph, i); }
            if (last < 0 && (tiny & GGML_CL_TINY_RMS_SCALE))  { last = ggml_cl_try_fuse_rms_scale(backend, cgraph, i); }
            if (last < 0 && (tiny & GGML_CL_TINY_GDN_GATE))   { last = ggml_cl_try_fuse_gdn_gate(backend, cgraph, i); }
            if (last > 0) {
                i = last;
                continue;
            }
        }

        // Fuse unary(sigmoid|silu) + mul — the gated-attention epilogue (muse-glimmer,
        // afmoe, qwen3.5) and the gated delta net's norm-gate. Two launch-bound dispatches
        // over a small tensor collapse into one; byte-identical to the per-op path.
        // Opt out GGML_OPENCL_FUSE_UNARY_MUL=0.
        if (backend_ctx->fuse_unary_mul && !backend_ctx->disable_fusion &&
            ggml_opencl_can_fuse_unary_mul(cgraph, i)) {
            ggml_cl_unary_mul_fused(backend, node, cgraph->nodes[i+1]);
            i += 1;
            continue;
        }

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        // Fuse mul_mat(Wg,x) + mul_mat(Wu,x) + glu — fold the FFN's two decode
        // GEMVs and the GLU into one dispatch (CUDA/Vulkan parity). q4_K only;
        // byte-identical to the per-op path (same accumulation/reduction order,
        // same scalar GLU formula). Default on, opt-out GGML_OPENCL_FUSE_MM_GLU=0.
        if (backend_ctx->fuse_mm_glu && !backend_ctx->disable_fusion &&
            ggml_opencl_can_fuse(backend_ctx, cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU })) {
            if (node->src[0]->type == GGML_TYPE_IQ2_XXS) {
                ggml_cl_mul_mat_iq2_xxs_glu_fused(backend, node, cgraph->nodes[i+1], cgraph->nodes[i+2]);
            } else if (node->src[0]->type == GGML_TYPE_IQ3_S) {
                ggml_cl_mul_mat_iq3_s_glu_fused(backend, node, cgraph->nodes[i+1], cgraph->nodes[i+2]);
            } else if (node->src[0]->type == GGML_TYPE_IQ1_S) {
                ggml_cl_mul_mat_iq1_s_glu_fused(backend, node, cgraph->nodes[i+1], cgraph->nodes[i+2]);
            } else if (node->src[0]->type == GGML_TYPE_IQ1_M) {
                ggml_cl_mul_mat_iq1_m_glu_fused(backend, node, cgraph->nodes[i+1], cgraph->nodes[i+2]);
            } else if (node->src[0]->type == GGML_TYPE_IQ4_XS) {
                ggml_cl_mul_mat_iq4_xs_glu_fused(backend, node, cgraph->nodes[i+1], cgraph->nodes[i+2]);
            } else if (node->src[0]->type == GGML_TYPE_IQ2_S) {
                ggml_cl_mul_mat_iq2_s_glu_fused(backend, node, cgraph->nodes[i+1], cgraph->nodes[i+2]);
            } else if (node->src[0]->type == GGML_TYPE_Q8_0) {
                ggml_cl_mul_mat_q8_0_glu_fused(backend, node, cgraph->nodes[i+1], cgraph->nodes[i+2]);
            } else if (node->src[0]->type == GGML_TYPE_Q4_0) {
                ggml_cl_mul_mat_q4_0_glu_fused(backend, node, cgraph->nodes[i+1], cgraph->nodes[i+2]);
            } else {
                ggml_cl_mul_mat_q4_K_glu_fused(backend, node, cgraph->nodes[i+1], cgraph->nodes[i+2]);
            }
            i += 2;
            continue;
        }

        // Fuse mul_mat_id(combined gate_up) + glu(view,view) — the Gemma-4 MoE FFN
        // (one mul_mat_id over ffn_gate_up_exps, GLU on the two row-halves). Folds
        // the GLU into the MoE GEMV epilogue; q4_K decode only, byte-identical to
        // the per-op path. Default on, opt-out GGML_OPENCL_FUSE_MOE_GLU=0.
        if (backend_ctx->fuse_moe_glu && !backend_ctx->disable_fusion &&
            ggml_opencl_can_fuse(backend_ctx, cgraph, i, { GGML_OP_MUL_MAT_ID, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_GLU })) {
            ggml_cl_mul_mat_id_q4_k_glu_fused(backend, node, cgraph->nodes[i+3]);
            i += 3;
            continue;
        }

        // Fuse the separate gate/up MoE FFN: mul_mat_id(gate) + mul_mat_id(up) + glu ->
        // one MoE GEMV with the GLU folded into the epilogue. This is the shape most
        // MoE models emit (qwen3-moe, granite-moe, olmoe); the arm above handles the
        // merged gate_up weight. q4_K, q5_K and iq4_xs, decode only.
        // Default on the X2E and A8X, GGML_OPENCL_FUSE_MOE_GLU2=0/1 overrides.
        if (backend_ctx->fuse_moe_glu2 && !backend_ctx->disable_fusion &&
            ggml_opencl_can_fuse(backend_ctx, cgraph, i, { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU })) {
            ggml_cl_mul_mat_id_glu2_fused(backend, node, cgraph->nodes[i+1], cgraph->nodes[i+2]);
            i += 2;
            continue;
        }

        // Fuse the gpt-oss MoE FFN: mul_mat_id(gate) + add_id(bias) + mul_mat_id(up)
        // + add_id(bias) + glu(swiglu_oai) -> one mxfp4 MoE GEMV with both biases and
        // the activation folded into the epilogue. mxfp4 decode only, byte-identical
        // to the per-op path. Default on, opt-out GGML_OPENCL_FUSE_MOE_GLU_MXFP4=0.
        if (backend_ctx->fuse_moe_glu_mxfp4 && !backend_ctx->disable_fusion &&
            ggml_opencl_can_fuse(backend_ctx, cgraph, i, { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU })) {
            ggml_cl_mul_mat_id_mxfp4_glu_fused(backend, node, cgraph->nodes[i+1], cgraph->nodes[i+2], cgraph->nodes[i+3], cgraph->nodes[i+4]);
            i += 4;
            continue;
        }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

        // Fold the gpt-oss MoE bias epilogue: add_id(gate_bias) + add_id(up_bias) +
        // glu(swiglu_oai) -> one kernel, leaving the two matmuls as their own dispatches.
        // Both add_ids are in-place passes over a tensor the GLU reads again, so this
        // drops two full read+write passes per layer. Prefill only (the mxfp4 arm above
        // folds the matmul as well at one token). Opt out GGML_OPENCL_FUSE_MOE_BIAS_GLU=0.
        if (backend_ctx->fuse_moe_bias_glu && !backend_ctx->disable_fusion &&
            ggml_opencl_can_fuse_moe_bias_glu(cgraph, i)) {
            ggml_cl_moe_bias_glu_fused(backend, node, cgraph->nodes[i+1], cgraph->nodes[i+2],
                                       cgraph->nodes[i+3], cgraph->nodes[i+4]);
            i += 4;
            continue;
        }

        // Fuse the MoE router gating tail: argsort + view + get_rows + reshape +
        // soft_max + reshape -> one top-k + late-softmax kernel. Three single-wave
        // dispatches collapse to one. Opt out GGML_OPENCL_FUSE_TOPK_MOE=0.
        if (backend_ctx->fuse_topk_moe && !backend_ctx->disable_fusion &&
            backend_ctx->mul_mat.kernel_topk_moe_late_softmax != nullptr) {
            const ggml_tensor * tk_ids = nullptr;
            const ggml_tensor * tk_w   = nullptr;
            if (ggml_opencl_can_fuse_topk_moe_late_softmax(cgraph, i, &tk_ids, &tk_w)) {
                ggml_cl_topk_moe_late_softmax_fused(backend, node, tk_ids, tk_w);
                i += 5;
                continue;
            }
            // Early-softmax gating (gemma-4 / qwen norm_topk_prob): seven dispatches
            // collapse to the same kernel. Opt out GGML_OPENCL_FUSE_TOPK_MOE_EARLY=0.
            if (backend_ctx->fuse_topk_moe_early &&
                ggml_opencl_can_fuse_topk_moe_early_softmax(cgraph, i, &tk_ids, &tk_w)) {
                ggml_cl_topk_moe_late_softmax_fused(backend, node, tk_ids, tk_w);
                i += 8;
                continue;
            }
        }

        // Fold the MoE down-projection bias into the combine: add_id(down_bias) +
        // the whole combine subgraph -> one kernel. Checked before the plain combine
        // arm so the longer pattern wins. Opt out GGML_OPENCL_FUSE_MOE_BIAS_COMBINE=0.
        if (backend_ctx->fuse_moe_bias_combine && backend_ctx->fuse_moe_combine &&
            !backend_ctx->disable_fusion) {
            const ggml_tensor * combine_out = nullptr;
            if (ggml_opencl_can_fuse_moe_bias_combine(cgraph, i, &combine_out)) {
                ggml_cl_moe_bias_combine_fused(backend, node, cgraph->nodes[i+1], combine_out);
                i += 2 * (int)node->ne[1];   // ADD_ID + MUL + k VIEWs + (k-1) ADDs
                continue;
            }
        }

        // Fuse the MoE combine: router-weight mul + cross-expert add chain ->
        // one weighted-sum-across-experts kernel (opt-in GGML_OPENCL_FUSE_MOE_COMBINE).
        if (backend_ctx->fuse_moe_combine && !backend_ctx->disable_fusion) {
            const ggml_tensor * combine_out = nullptr;
            if (ggml_opencl_can_fuse_moe_combine(cgraph, i, &combine_out)) {
                ggml_cl_moe_combine_fused(backend, node, combine_out);
                i += 2 * (int)node->ne[1] - 1;   // skip the k VIEWs + (k-1) ADDs
                continue;
            }
        }

        // add + rms_norm + mul(weight): the residual add before every pre-norm. Opt out with
        // GGML_OPENCL_FUSE_ADD_RMS=0.
        static const bool fuse_add_rms = []{
            const char * e = std::getenv("GGML_OPENCL_FUSE_ADD_RMS");
            return !(e && e[0] == '0');
        }();
        if (fuse_add_rms && !backend_ctx->disable_fusion && ggml_opencl_can_fuse_add_rms_norm(backend_ctx, cgraph, i)) {
            ggml_opencl_op_add_rms_norm_mul_fused(backend, node, cgraph->nodes[i+1], cgraph->nodes[i+2]);
            i += 2;
            continue;
        }

        // Fuse rms_norm + mul(weight) + add(residual). Default on; opt out with
        // GGML_OPENCL_FUSE_RMS_ADD=0 (kept separate from the rms_norm+mul fuse so
        // the residual fold can be A/B'd in isolation).
        // Fuse rms_norm + mul(weight) + add(residual) + mul(scalar) — Gemma-4's
        // per-layer l_out = (post_norm residual) * layer_output_scale. Checked
        // before the 3-op rms+mul+add so the longer pattern wins. Opt out with
        // GGML_OPENCL_FUSE_RMS_ADD_SCALE=0.
        static const bool fuse_rms_add_scale = []{
            const char * e = std::getenv("GGML_OPENCL_FUSE_RMS_ADD_SCALE");
            return !e || e[0] == '\0' || e[0] != '0';
        }();
        if (fuse_rms_add_scale && !backend_ctx->disable_fusion &&
            ggml_opencl_can_fuse(backend_ctx, cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_MUL })) {
            ggml_opencl_op_rms_norm_mul_add_scale_fused(backend, node, cgraph->nodes[i+1], cgraph->nodes[i+2], cgraph->nodes[i+3]);
            i += 3;
            continue;
        }

        static const bool fuse_rms_add = []{
            const char * e = std::getenv("GGML_OPENCL_FUSE_RMS_ADD");
            return !e || e[0] == '\0' || e[0] != '0';
        }();
        if (fuse_rms_add && !backend_ctx->disable_fusion &&
            ggml_opencl_can_fuse(backend_ctx, cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD })) {
            ggml_opencl_op_rms_norm_mul_add_fused(backend, node, cgraph->nodes[i+1], cgraph->nodes[i+2]);
            i += 2;
            continue;
        }
        // rms_norm + mul + two neox ropes on disjoint dims (gemma-4 vision q/k norm and 2D rope)
        if (backend_ctx->fuse_rms_rope && backend_ctx->fuse_rope_2d && !backend_ctx->disable_fusion &&
            ggml_opencl_can_fuse(backend_ctx, cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_ROPE })) {
            ggml_cl_rope_rms_2d_fused(backend, node, cgraph->nodes[i+1], cgraph->nodes[i+2], cgraph->nodes[i+3]);
            i += 3;
            continue;
        }
        // Fuse rms_norm + mul(weight) + rope (Gemma/Qwen per-head Q/K norm folded
        // into the rope kernel). Default on; opt out with GGML_OPENCL_FUSE_RMS_ROPE=0.
        // Checked before the 2-op rms_norm+mul fuse so the longer pattern wins.
        if (backend_ctx->fuse_rms_rope && !backend_ctx->disable_fusion &&
            ggml_opencl_can_fuse(backend_ctx, cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE })) {
            // Cross-gap extension: if the rope output is scattered into the K-cache
            // by a later SET_ROWS (V-compute interposes on Gemma), fold that scatter
            // in too. Opt-in; otherwise just the rms+mul+rope fold.
            int sr = backend_ctx->fuse_rms_rope_set_rows
                   ? ggml_opencl_find_rope_set_rows_after(cgraph, i + 2) : -1;
            if (sr >= 0) {
                ggml_cl_rope_rms_set_rows_fused(backend, node, cgraph->nodes[i+1], cgraph->nodes[i+2], cgraph->nodes[sr]);
                skip_node[sr] = 1;   // the SET_ROWS is done early; its VIEW is a no-op
            } else {
                ggml_cl_rope_rms_fused(backend, node, cgraph->nodes[i+1], cgraph->nodes[i+2]);
            }
            i += 2;
            continue;
        }
        if (!backend_ctx->disable_fusion && ggml_opencl_can_fuse(backend_ctx, cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL })) {
            ggml_opencl_op_rms_norm_fused(backend, node, cgraph->nodes[i+1]);
            i++;
            continue;
        }
        bool ok = ggml_cl_compute_forward(backend, node);
        if (!ok) {
            GGML_LOG_ERROR("%s: error: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
        }
        GGML_ASSERT(ok);
    }

    // a folded CLAMP whose reader took another path would have left that reader with unclamped input
    for (const ggml_cl_clamp_fold & f : backend_ctx->clamp_folds) {
        if (!f.used) {
            GGML_ABORT("%s: CLAMP %s was folded into a reader that did not apply it", __func__, f.clamp->name);
        }
    }
    backend_ctx->clamp_folds.clear();
    for (const ggml_cl_glu_fold & f : backend_ctx->glu_folds) {
        if (!f.used) {
            GGML_ABORT("%s: GLU %s was folded into a GEMM that did not compute it", __func__, f.glu->name);
        }
    }
    backend_ctx->glu_folds.clear();
    for (const ggml_cl_fa_cast_fold & f : backend_ctx->fa_cast_folds) {
        if (!f.done) {
            GGML_ABORT("%s: cast %s was folded into a flash attention that did not read it", __func__, f.cpy->name);
        }
    }
    backend_ctx->fa_cast_folds.clear();
    backend_ctx->q8_act_reuse.clear();
    backend_ctx->q8_act_live.mem = nullptr;
    backend_ctx->q8_act_reuse_ok = false;
}

cl_mem ggml_cl_tensor_mem(const ggml_tensor * t);

// Fill a per-node fingerprint (op + dst/src dims/strides/pointers/buffers + op_params).
// Any change between tokens invalidates the cached recording.
static void ggml_cl_node_fp_fill(ggml_cl_node_fingerprint & fp, const ggml_tensor * node) {
    memset(&fp, 0, sizeof(fp));
    fp.op       = (int) node->op;
    fp.dst_data = node->data;
    fp.dst_mem  = ggml_cl_tensor_mem(node);
    memcpy(fp.dst_ne,    node->ne,        sizeof(fp.dst_ne));
    memcpy(fp.dst_nb,    node->nb,        sizeof(fp.dst_nb));
    memcpy(fp.op_params, node->op_params, sizeof(fp.op_params));
    for (int j = 0; j < GGML_MAX_SRC; j++) {
        const ggml_tensor * s = node->src[j];
        if (s) {
            fp.src_data[j] = s->data;
            fp.src_mem[j]  = ggml_cl_tensor_mem(s);
            memcpy(fp.src_ne[j], s->ne, sizeof(fp.src_ne[j]));
            memcpy(fp.src_nb[j], s->nb, sizeof(fp.src_nb[j]));
        }
    }
}

// A cgraph is recording-eligible only if every node dispatches purely via
// clEnqueueNDRangeKernel. FLASH_ATTN_EXT allocates per-call temp buffers whose
// cl_mem handles change every token (mask blocks / split partials), which a
// replayed recording would reference as dangling args — so exclude any graph
// containing it. (Gemma-4 fa=0 dense decode — the target — contains none.)
static bool ggml_cl_graph_has_fa(const ggml_cgraph * cgraph) {
    for (int i = 0; i < cgraph->n_nodes; i++) {
        if (cgraph->nodes[i]->op == GGML_OP_FLASH_ATTN_EXT) {
            return true;
        }
    }
    return false;
}

// Replay pays only where the per-kernel host submit is a large share of the time, i.e. on decode
// and speculative-verify graphs; on a prompt graph the kernels are long, and replaying one measured
// 4-5% slower on the 840. Only graphs whose matmuls see at most 16 tokens are recorded.
static constexpr int64_t GGML_CL_REC_MAX_TOKENS = 16;

static bool ggml_cl_graph_is_small_batch(const ggml_cgraph * cgraph) {
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op == GGML_OP_MUL_MAT && node->src[1] && node->src[1]->ne[1] > GGML_CL_REC_MAX_TOKENS) {
            return false;
        }
        if (node->op == GGML_OP_MUL_MAT_ID && node->src[1] && node->src[1]->ne[2] > GGML_CL_REC_MAX_TOKENS) {
            return false;
        }
    }
    return true;
}

// FLASH_ATTN_EXT used to be excluded outright. Some of its paths are not recordable (they
// allocate per call or read tensors back to the host), but the recording guard now catches
// those at capture time, so a FA graph is tried and only given up on if a capture shows it
// cannot be recorded. GGML_OPENCL_RECORDABLE_FA=0 restores the old exclusion.
static bool ggml_cl_graph_recordable(const ggml_backend_opencl_context * backend_ctx, const ggml_cgraph * cgraph) {
    static const char * env = getenv("GGML_OPENCL_RECORDABLE_FA");
    static const bool fa_ok = !(env && env[0] == '0');
    if (!ggml_cl_graph_is_small_batch(cgraph)) {
        return false;
    }
    if (fa_ok && !backend_ctx->rec_fa_blocked) {
        return true;
    }
    return !ggml_cl_graph_has_fa(cgraph);
}

// Recorded graphs kept per context. Speculative decoding alternates a draft step with verify
// batches whose width follows the number of drafted tokens; with a single recording each switch
// threw the last one away and re-recorded (30-50 ms on the 840), which cost more than replay saved.
// With a separate draft model both models' graphs come through here, about 27 shapes for
// Qwen3-4B + Qwen3-0.6B; 12 entries kept evicting and lost 9%.
static constexpr size_t GGML_CL_REC_CACHE_SIZE = 32;
// Releases deferred until no recording is left (grown scratch and the like) accumulate while
// recordings are alive; past this many, drop the recordings.
static constexpr size_t GGML_CL_REC_MAX_KEPT   = 1024;

static void ggml_cl_rec_cache_clear(ggml_backend_opencl_context * backend_ctx) {
    for (auto & e : backend_ctx->rec_cache) {
        if (e.rec) {
            backend_ctx->clReleaseRecordingQCOM(e.rec);
            for (cl_recording_qcom r : e.more) {
                backend_ctx->clReleaseRecordingQCOM(r);
            }
            g_cl_rec_live--;
        }
        ggml_cl_rec_release_list(e.kept);
    }
    backend_ctx->rec_cache.clear();
    ggml_cl_rec_flush_kept();
}

// Find the cached entry for this cgraph, comparing per-node fingerprints unless the uid fast path
// hits (mirrors ggml-cuda: an unchanged, non-zero cgraph->uid means the scheduler reused the exact
// same split graph, so the ~600 KB fingerprint build and compare for a 1.5k-node graph is skipped).
// On a miss, a new entry without a recording is added (evicting the least recently used one) and
// null is returned: the graph is recorded only if it comes back.
static ggml_cl_rec_entry * ggml_cl_rec_cache_lookup(ggml_backend_opencl_context * backend_ctx, ggml_cgraph * cgraph) {
    const void * key = (cgraph->n_nodes > 0) ? (const void *) cgraph->nodes[0] : nullptr;
    auto & cache = backend_ctx->rec_cache;

    if (cgraph->uid != 0) {
        for (auto & e : cache) {
            if (e.rec != nullptr && e.key == key && e.uid == cgraph->uid) {
                return &e;
            }
        }
    }

    std::vector<ggml_cl_node_fingerprint> cur;
    cur.reserve(cgraph->n_nodes);
    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];
        if (ggml_is_empty(node) || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_TRANSPOSE ||
            node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE || node->op == GGML_OP_NONE) {
            continue;
        }
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        cur.emplace_back();
        ggml_cl_node_fp_fill(cur.back(), node);
    }

    for (auto & e : cache) {
        if (e.key == key && e.fp.size() == cur.size() &&
            memcmp(e.fp.data(), cur.data(), cur.size() * sizeof(ggml_cl_node_fingerprint)) == 0) {
            e.uid = cgraph->uid;
            return &e;
        }
    }

    if (cache.size() >= GGML_CL_REC_CACHE_SIZE) {
        size_t lru = 0;
        for (size_t j = 1; j < cache.size(); j++) {
            if (cache[j].last < cache[lru].last) {
                lru = j;
            }
        }
        if (cache[lru].rec) {
            backend_ctx->clReleaseRecordingQCOM(cache[lru].rec);
            for (cl_recording_qcom r : cache[lru].more) {
                backend_ctx->clReleaseRecordingQCOM(r);
            }
            g_cl_rec_live--;
        }
        ggml_cl_rec_release_list(cache[lru].kept);
        cache.erase(cache.begin() + lru);
        ggml_cl_rec_flush_kept();
    }
    ggml_cl_rec_entry e;
    e.key  = key;
    e.uid  = cgraph->uid;
    e.fp   = std::move(cur);
    e.last = ++backend_ctx->rec_tick;
    cache.push_back(std::move(e));
    return nullptr;
}

static ggml_status ggml_backend_opencl_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;
    backend_ctx->pending_backends.insert(backend);
    // a routing tensor of an earlier graph may share an address with one of this graph
    backend_ctx->moe_reorder_ids = nullptr;

    ggml_cl_flush_writes(backend_ctx);

    // One-shot decode-graph dump to discover fusable op adjacencies.
    // GGML_OPENCL_DUMP_GRAPH=1 prints, for each compute node: index, op, name,
    // dims, and the op of each src (producer). Used to find fusion targets.
    static const bool dump_graph = getenv("GGML_OPENCL_DUMP_GRAPH") != nullptr;
    if (dump_graph) {
        static int dump_done = 0;
        if (dump_done < 2) {  // skip warmup graph, dump the 2nd (steady-state decode)
            if (dump_done == 1) {
                for (int i = 0; i < cgraph->n_nodes; i++) {
                    ggml_tensor * n = cgraph->nodes[i];
                    if (ggml_is_empty(n) || n->op == GGML_OP_RESHAPE || n->op == GGML_OP_TRANSPOSE ||
                        n->op == GGML_OP_VIEW || n->op == GGML_OP_PERMUTE || n->op == GGML_OP_NONE) continue;
                    fprintf(stderr, "DG %4d %-16s %-28s [%lldx%lldx%lld] <- %s(%s) , %s(%s)\n", i,
                        ggml_op_name(n->op), n->name,
                        (long long)n->ne[0], (long long)n->ne[1], (long long)n->ne[2],
                        n->src[0] ? ggml_op_name(n->src[0]->op) : "-", n->src[0] ? n->src[0]->name : "-",
                        n->src[1] ? ggml_op_name(n->src[1]->op) : "-", n->src[1] ? n->src[1]->name : "-");
                }
                fprintf(stderr, "DG: total nodes = %d\n", cgraph->n_nodes);
            }
            dump_done++;
        }
    }

    // Fast path: recordable queues disabled, or graph not eligible.
    if (!backend_ctx->rec_enabled || !ggml_cl_graph_recordable(backend_ctx, cgraph)) {
        // Drop the recordings: a prompt or other large graph ends the decode they were made for,
        // and their deferred releases can go.
        if (!backend_ctx->rec_cache.empty()) {
            ggml_cl_rec_cache_clear(backend_ctx);
        }
        ggml_backend_opencl_exec_graph_nodes(backend, cgraph);
        return GGML_STATUS_SUCCESS;
    }

    static int  s_record_count = 0;
    static int  s_replay_count = 0;
    static bool s_log = getenv("GGML_OPENCL_RECORDABLE_LOG") != nullptr;

    if (g_cl_rec_kept.size() > GGML_CL_REC_MAX_KEPT) {
        ggml_cl_rec_cache_clear(backend_ctx);
    }

    ggml_cl_rec_entry * entry = ggml_cl_rec_cache_lookup(backend_ctx, cgraph);
    if (entry == nullptr) {
        // First sighting of this graph: run it normally and record it only if it comes back.
        // A prompt is split into ubatches that each differ (n_kv grows), and capturing one costs
        // 30-50 ms per 500 kernels on the 840, so recording a graph that runs once would only
        // add to the prompt time.
        ggml_backend_opencl_exec_graph_nodes(backend, cgraph);
        return GGML_STATUS_SUCCESS;
    }
    entry->last = ++backend_ctx->rec_tick;

    if (entry->rec == nullptr) {
        // A graph without compute nodes has nothing to record (and an empty
        // recording cannot be enqueued). A graph larger than the driver's max
        // recording size is captured in chunks (see rec_chunk_cap).
        if (entry->fp.empty()) {
            ggml_backend_opencl_exec_graph_nodes(backend, cgraph);
            return GGML_STATUS_SUCCESS;
        }

        // The compute graph for *this* token has not run yet; capturing into the
        // recordable queue records dispatches without executing them, so we must
        // replay afterwards to actually produce results.
        cl_int err = CL_SUCCESS;
        // The context outlives its last backend (it is cached per device), and that backend's
        // free() releases the recordable queue. llama-completion frees a probe context before
        // the real one, so recording found a null queue and turned itself off for good.
        if (backend_ctx->rec_queue == nullptr) {
            backend_ctx->rec_queue = clCreateCommandQueue(backend_ctx->context, backend_ctx->device,
                                                          CL_QUEUE_RECORDABLE_QCOM, &err);
            if (err != CL_SUCCESS) {
                backend_ctx->rec_queue = nullptr;
            }
        }
        cl_recording_qcom rec = backend_ctx->rec_queue ?
            backend_ctx->clNewRecordingQCOM(backend_ctx->rec_queue, &err) : nullptr;
        if (!rec || err != CL_SUCCESS) {
            if (s_log) GGML_LOG_INFO("ggml_opencl: clNewRecordingQCOM failed (err %d) — disabling recordable queue\n", err);
            backend_ctx->rec_enabled = false;
            ggml_cl_rec_cache_clear(backend_ctx);
            ggml_backend_opencl_exec_graph_nodes(backend, cgraph);
            return GGML_STATUS_SUCCESS;
        }

        backend_ctx->rec_dispatch_count = 0;
        backend_ctx->rec_enqueue_err    = CL_SUCCESS;
        backend_ctx->rec_cur       = rec;
        backend_ctx->rec_done.clear();
        backend_ctx->rec_chunk_n   = 0;
        backend_ctx->rec_chunk_err = false;
        // headroom under the driver cap: one op may emit a few dispatches past the check
        backend_ctx->rec_chunk_cap = backend_ctx->rec_max_size != 0 ? backend_ctx->rec_max_size * 3 / 4 : 0;
        backend_ctx->rec_active = true;
        g_cl_rec_queue     = backend_ctx->rec_queue;
        g_cl_rec_poison    = nullptr;
        g_cl_rec_fresh.clear();   // anything that exists now may end up in the recording
        g_cl_rec_cap_new.clear();
        g_cl_rec_cap_kept.clear();
        g_cl_rec_capturing = true;
        ggml_backend_opencl_exec_graph_nodes(backend, cgraph);  // records into rec_queue
        g_cl_rec_capturing = false;
        backend_ctx->rec_active = false;
        g_cl_rec_cap_new.clear();   // still alive after the capture: owned by whoever made them
        if (backend_ctx->rec_enqueue_err != CL_SUCCESS && g_cl_rec_poison == nullptr) {
            g_cl_rec_poison = "a dispatch the driver would not record";
        }
        rec = backend_ctx->rec_cur; // the last chunk; the earlier ones are in rec_done
        backend_ctx->rec_cur = nullptr;
        std::vector<cl_recording_qcom> chunks = std::move(backend_ctx->rec_done);
        backend_ctx->rec_done.clear();
        auto release_chunks = [&]() {
            for (cl_recording_qcom r : chunks) {
                backend_ctx->clReleaseRecordingQCOM(r);
            }
            chunks.clear();
        };
        if (backend_ctx->rec_chunk_err && !g_cl_rec_poison) {
            g_cl_rec_poison = "a recording chunk switch failing";
        }

        if (g_cl_rec_poison) {
            // Not recordable: drop the capture and run the graph normally. What the ops did on
            // the live queue while capturing only touched their own scratch.
            backend_ctx->clEndRecordingQCOM(rec);
            backend_ctx->clReleaseRecordingQCOM(rec);
            release_chunks();
            ggml_cl_rec_release_list(g_cl_rec_cap_kept);
            if (ggml_cl_graph_has_fa(cgraph) && backend_ctx->rec_enqueue_err == CL_SUCCESS) {
                backend_ctx->rec_fa_blocked = true;
                fprintf(stderr, "ggml_opencl: recordable queue: graphs with FLASH_ATTN_EXT are not recordable here (%s while capturing); they run normally\n",
                        g_cl_rec_poison);
            } else {
                backend_ctx->rec_enabled = false;
                fprintf(stderr, "ggml_opencl: recordable queue disabled: %s while capturing\n", g_cl_rec_poison);
            }
            ggml_cl_rec_cache_clear(backend_ctx);
            ggml_backend_opencl_exec_graph_nodes(backend, cgraph);
            return GGML_STATUS_SUCCESS;
        }

        if (backend_ctx->rec_dispatch_count == 0) {
            // Every node was empty: nothing was captured, and an empty recording cannot be
            // enqueued (CL_INVALID_OPERATION). Run the graph normally.
            backend_ctx->clEndRecordingQCOM(rec);
            backend_ctx->clReleaseRecordingQCOM(rec);
            release_chunks();
            ggml_cl_rec_release_list(g_cl_rec_cap_kept);
            ggml_backend_opencl_exec_graph_nodes(backend, cgraph);
            return GGML_STATUS_SUCCESS;
        }

        if (s_log && s_record_count < 2) {
            fprintf(stderr, "ggml_opencl: recorded %d dispatches in %zu recording(s) (%zu compute nodes, max %u)\n",
                backend_ctx->rec_dispatch_count, chunks.size() + 1, entry->fp.size(), backend_ctx->rec_max_size);
        }

        err = backend_ctx->clEndRecordingQCOM(rec);
        if (err != CL_SUCCESS) {
            if (s_log) GGML_LOG_INFO("ggml_opencl: clEndRecordingQCOM failed (err %d) — disabling recordable queue\n", err);
            backend_ctx->clReleaseRecordingQCOM(rec);
            release_chunks();
            ggml_cl_rec_release_list(g_cl_rec_cap_kept);
            backend_ctx->rec_enabled = false;
            ggml_cl_rec_cache_clear(backend_ctx);
            // Recording captured nothing executable; run the graph normally.
            ggml_backend_opencl_exec_graph_nodes(backend, cgraph);
            return GGML_STATUS_SUCCESS;
        }
        // replay order: the earlier chunks, then the last one
        chunks.push_back(rec);
        entry->rec  = chunks[0];
        entry->more.assign(chunks.begin() + 1, chunks.end());
        entry->kept = std::move(g_cl_rec_cap_kept);
        g_cl_rec_cap_kept.clear();
        g_cl_rec_live++;
        s_record_count++;
    }

    // Order any prior cross-backend work before consuming its outputs.
    sync_with_other_backends(backend);

    // Replay the recording on the live queue (single driver submit for the whole
    // dispatch sequence). No arg/work-size overrides yet: a fingerprint change is
    // what selects another recording, so the recorded args are always current.
    cl_int err = backend_ctx->clEnqueueRecordingQCOM(
        backend_ctx->queue, entry->rec,
        0, NULL,   // args
        0, NULL,   // global offsets
        0, NULL,   // global work sizes
        0, NULL,   // local work sizes
        0, NULL, NULL);
    CL_CHECK(err);
    for (cl_recording_qcom r : entry->more) {
        CL_CHECK(backend_ctx->clEnqueueRecordingQCOM(backend_ctx->queue, r, 0, NULL, 0, NULL, 0, NULL, 0, NULL, 0, NULL, NULL));
    }
    s_replay_count++;

    if (s_log && (s_replay_count % 64) == 0) {
        fprintf(stderr, "ggml_opencl: recordable queue: %d records / %d replays (%.0f%% re-record), %zu cached\n",
            s_record_count, s_replay_count, 100.0 * s_record_count / s_replay_count, backend_ctx->rec_cache.size());
    }

    return GGML_STATUS_SUCCESS;
}

// q8_0-KV prefill at DK=DV=512 exists on the GPU only as the int8 decomposed path: there is no
// q8_0 fused tile at DK=512 (a full program there OOMs the compiler) and nothing to fall back to.
// So admit exactly the shapes that path takes and leave the rest on the CPU. Every condition
// here restates a gate of ggml_cl_flash_attn_decompose for kv_q8, DK=512 and its default
// environment; ggml_cl_flash_attn aborts if the two ever disagree.
static bool ggml_cl_fa_q8_dk512_prefill_ok(ggml_backend_opencl_context * backend_ctx, const ggml_tensor * op) {
    const ggml_tensor * q    = op->src[0];
    const ggml_tensor * k    = op->src[1];
    const ggml_tensor * v    = op->src[2];
    const ggml_tensor * mask = op->src[3];

    if (backend_ctx->gpu_family != ADRENO ||
        !(backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E || backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X ||
          backend_ctx->adreno_gen == ADRENO_GPU_GEN::X1E)) {
        return false;
    }
    auto env_is = [](const char * name, char c) { const char * e = getenv(name); return e && e[0] == c; };
    if (env_is("GGML_OPENCL_FA_PREFILL_DECOMPOSE", '0') || env_is("GGML_OPENCL_FA_DECOMPOSE_Q8", '0') ||
        env_is("GGML_OPENCL_FA_KQV_INT8", '0') || env_is("GGML_OPENCL_FA_SOFTMAX_DEFER_NORM", '0') ||
        env_is("GGML_OPENCL_FA_KQ_P8", '0') || env_is("GGML_OPENCL_FA_KQ_INT8", '0') ||
        ggml_cl_env_flag("GGML_OPENCL_FA_DECOMPOSE_GENERIC")) {
        return false;
    }
    const char * min_dk_e = getenv("GGML_OPENCL_FA_DECOMPOSE_MIN_DK");
    if (min_dk_e && min_dk_e[0] && atoi(min_dk_e) > 512) {
        return false;
    }
    const char * min_nq_e = getenv("GGML_OPENCL_FA_DECOMPOSE_MIN_NQ");
    const int min_n_q = (min_nq_e && min_nq_e[0]) ? atoi(min_nq_e) : 2;

    const int64_t dk = q->ne[0], dv = v->ne[0], n_q = q->ne[1], n_kv = k->ne[1];
    const int64_t n_head = q->ne[2], n_head_kv = k->ne[2];
    const float logit_softcap = ((const float *)op->op_params)[2];
    if (dk != 512 || dv != 512 || n_q < MAX(min_n_q, 2) || n_kv % 64 != 0 ||
        q->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
        k->type != GGML_TYPE_Q8_0 || v->type != GGML_TYPE_Q8_0 ||
        ggml_cl_is_q8_0_soa(k) || ggml_cl_is_q8_0_soa(v) ||
        q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 || op->ne[3] != 1 ||
        n_head_kv <= 0 || n_head % n_head_kv != 0 || logit_softcap != 0.0f ||
        k->nb[0] != ggml_type_size(GGML_TYPE_Q8_0) || v->nb[0] != ggml_type_size(GGML_TYPE_Q8_0) ||
        q->nb[0] != sizeof(float) || q->nb[2] != (size_t)dk*sizeof(float) ||
        q->nb[1] != (size_t)dk*n_head*sizeof(float) ||
        mask == nullptr || mask->type != GGML_TYPE_F16 || mask->ne[0] < n_kv || (mask->nb[1] % 2) != 0) {
        return false;
    }
    if (backend_ctx->fa_kq_tn != 32 || backend_ctx->fa.kernel_mul_mm_q8_kq_p8 == nullptr ||
        backend_ctx->fa.kernel_fa_p8_fixup == nullptr || ggml_cl_fa_kq_p8_dk512(backend_ctx) == nullptr) {
        return false;
    }
    ggml_opencl_ensure_fa_pre_kernels(backend_ctx, 512, 512);
    return backend_ctx->fa.kernel_fa_v_transpose_q8_q8_0 != nullptr &&
           backend_ctx->fa.v_transpose_f16.count({512, 512}) > 0;
}

// TOP_K stage 1 + stage 3. Built non-fatally: a compiler that rejects the
// program leaves the handles null, supports_op then declines and the op stays on
// the CPU, which is the behaviour before this path existed.
static void load_cl_kernels_top_k(ggml_backend_opencl_context * backend_ctx) {
    if (backend_ctx->kernels_loaded_top_k) {
        return;
    }
    backend_ctx->kernels_loaded_top_k = true;

    const auto opencl_c_std =
        std::string("CL") + std::to_string(backend_ctx->opencl_c_version.major) + "." +
        std::to_string(backend_ctx->opencl_c_version.minor);
    // No fast-math: the key packing is a bit-level reinterpretation of the float
    // and must not be reassociated or flushed.
    const std::string compile_opts = std::string("-cl-std=") + opencl_c_std + " -cl-mad-enable";

#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string kernel_src {
        #include "top_k.cl.h"
    };
#else
    const std::string kernel_src = read_file("top_k.cl");
#endif

    // Two variants so the host can widen the tile when ntiles*k would otherwise
    // exceed the workgroup the stage-2 argsort can launch.
    cl_int err;
    for (int items : {16, 32}) {
        const std::string opts = compile_opts + " -DITEMS_PER_LANE=" + std::to_string(items);
        cl_program prog = build_program_from_source_ex(
            backend_ctx->context, backend_ctx->device, kernel_src.c_str(), opts,
            /*fatal=*/false, "top_k");
        if (!prog) {
            GGML_LOG_WARN("ggml_opencl: TOP_K program (ITEMS_PER_LANE=%d) failed to build; "
                          "op stays on CPU\n", items);
            continue;
        }
        cl_kernel tile = clCreateKernel(prog, "kernel_top_k_tile", &err);
        if (err != CL_SUCCESS) { CL_CHECK(clReleaseProgram(prog)); continue; }
        if (items == 16) { backend_ctx->argsort.kernel_top_k_tile_16 = tile; }
        else             { backend_ctx->argsort.kernel_top_k_tile_32 = tile; }
        if (backend_ctx->argsort.kernel_top_k_unmap == nullptr) {
            backend_ctx->argsort.kernel_top_k_unmap = clCreateKernel(prog, "kernel_top_k_unmap", &err);
            if (err != CL_SUCCESS) { backend_ctx->argsort.kernel_top_k_unmap = nullptr; }
        }
        backend_ctx->program_top_k = prog;
    }
}

// A DK=512 kernel that fails to build or to fit sends Gemma-4's global-attention layers to the
// CPU through supports_op, which used to happen without a word: a driver whose compiler rejects
// one of these programs shows up only as slow decode and prefill. Say so once per kernel.
// An empty kernel_compile_opts means supports_op ran before the kernels loaded, not a failure.
static bool ggml_opencl_fa512_built_or_warn(ggml_backend_opencl_context * backend_ctx, bool built,
                                            bool & warned, const char * what) {
    if (!built && !warned && !backend_ctx->kernel_compile_opts.empty()) {
        warned = true;
        GGML_LOG_WARN("ggml_opencl: WARNING: the flash-attention %s kernel (head size 512) could not be "
                      "built on driver %s; those attention layers will run on the CPU and be much slower. "
                      "Run with -fa 0, or use a validated driver.\n",
                      what, backend_ctx->driver_version.c_str());
    }
    return built;
}

static bool ggml_opencl_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    ggml_backend_opencl_device_context * dev_ctx     = (ggml_backend_opencl_device_context *)dev->context;
    ggml_backend_opencl_context *        backend_ctx = dev_ctx->backend_ctx;

    // reject ops that match the opfilter regex
    if (dev_ctx->opfilter && std::regex_match(std::string(ggml_op_desc(op)), *dev_ctx->opfilter)) {
        return false;
    }

    // src1 precision floor (ggml_prec_set_src): the matmul paths for non-f32 weights convert
    // src1 to f16 or q8_1, so a floor finer than Q8 (e.g. F32 for activations beyond the f16
    // range) cannot be met; leave those ops to a backend that can.
    if ((op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_MUL_MAT_ID) && op->src[0]->type != GGML_TYPE_F32) {
        const int32_t prec_src1 = ggml_get_op_params_i32(op, 3);
        if (prec_src1 != GGML_PREC_UNDEFINED && prec_src1 < GGML_PREC_Q8) {
            return false;
        }
    }

    // A tensor larger than CL_DEVICE_MAX_MEM_ALLOC_SIZE cannot be put in an OpenCL buffer
    // unless large-buffer mode is on, or can still be turned on by the first allocation
    // (ggml_opencl_maybe_enable_large_buffer), so its op cannot run here.
    if (backend_ctx && !backend_ctx->adreno_use_large_buffer &&
        (!backend_ctx->adreno_has_large_buffer || g_cl_programs_built != 0)) {
        // The model loader probes a weight with an unnamed, unallocated 512-row src1. Its result is
        // never allocated, so only the weight counts there (Adreno 650: 256 MB cap, a 151936-row
        // lm_head probes at 311 MB).
        const bool loader_probe = op->op == GGML_OP_MUL_MAT && op->src[1]->op == GGML_OP_NONE &&
                                  op->src[1]->buffer == nullptr && op->src[1]->data == nullptr &&
                                  op->src[1]->name[0] == '\0' && op->src[1]->ne[1] == 512;
        if (!loader_probe && ggml_nbytes(op) > backend_ctx->max_alloc_size) {
            return false;
        }
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (op->src[i] && ggml_nbytes(op->src[i]) > backend_ctx->max_alloc_size) {
                return false;
            }
        }
    }

    // A weight scale (src scale 0) is applied after the matmul by ggml_cl_mul_mat_ext, as
    // upstream does since #33240. An activation scale has no implementation here.
    if (ggml_get_src_scale(op, 1)) {
        return false;
    }

    switch (op->op) {
        case GGML_OP_NONE:
            return true;
        case GGML_OP_GET_ROWS:
            switch (op->src[0]->type) {
                case GGML_TYPE_I32:
                    return op->type == GGML_TYPE_I32;
                case GGML_TYPE_F32:
                case GGML_TYPE_F16:
                    return true;
                case GGML_TYPE_Q4_0:
#ifdef GGML_OPENCL_SOA_Q
                    // We do not support flattened Q4_0 (and possibly other Q's)
                    return false;
#else // GGML_OPENCL_SOA_Q
                    return true;
#endif // GGML_OPENCL_SOA_Q
                case GGML_TYPE_Q8_0:
                    return true;
                default:
                    return false;
            }
        case GGML_OP_SET_ROWS:
            {
                // TODO: add support
                // ref: https://github.com/ggml-org/llama.cpp/pull/14274
#pragma message("TODO: implement BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL support (https://github.com/ggml-org/llama.cpp/pull/14661)")
                if (op->src[0]->type != GGML_TYPE_F32) {
                    return false;
                }
                switch (op->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q4_0:
                        return (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
                    default:
                        return false;
                }
            }
        case GGML_OP_CPY:
        case GGML_OP_DUP:
        case GGML_OP_CONT:
            // the copy kernels write each source row as one run along dst dim 0, which holds
            // when dst is contiguous or each source row is exactly one unit-stride dst row
            if (!ggml_is_contiguous(op) &&
                !(op->nb[0] == ggml_type_size(op->type) && op->src[0]->ne[0] == op->ne[0])) {
                return false;
            }
            switch (op->src[0]->type) {
                case GGML_TYPE_F32:
                    switch (op->type) {
                        case GGML_TYPE_I32:
                        case GGML_TYPE_F16:
                        case GGML_TYPE_F32:
                            return true;
                        case GGML_TYPE_Q8_0:
                        case GGML_TYPE_Q4_0: {
                            // whole blocks from contiguous source rows into a contiguous destination
                            const ggml_tensor * dst = op->op == GGML_OP_CPY ? op->src[1] : op;
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
                            // a whole q4_0 tensor uploaded with set_tensor has the Adreno weight layout, which ggml_cl_cpy cannot write
                            if (op->type == GGML_TYPE_Q4_0 && ggml_cl_is_q4_0_soa(dst)) {
                                const ggml_tensor * base = dst->view_src != nullptr ? dst->view_src : dst;
                                if (use_adreno_kernels(backend_ctx, base) || use_adreno_moe_kernels(backend_ctx, base)) {
                                    return false;
                                }
                            }
#endif
                            return op->src[0]->nb[0] == sizeof(float) && op->src[0]->ne[0] % 32 == 0 && ggml_is_contiguous(dst);
                        }
                        default:
                            return false;
                    }
                case GGML_TYPE_F16:
                    switch (op->type) {
                        case GGML_TYPE_F16:
                        case GGML_TYPE_F32:
                            return true;
                        default:
                            return false;
                    }
                case GGML_TYPE_I32:
                    switch (op->type) {
                        case GGML_TYPE_F32:
                        case GGML_TYPE_I32:
                            return true;
                        default:
                            return false;
                    }
                default:
                    return false;
            }
        case GGML_OP_SET: {
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_I32) &&
                    op->type == op->src[0]->type &&
                    op->type == op->src[1]->type;
        }
        case GGML_OP_SCALE:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) &&
                   op->src[0]->type == op->type && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_ARANGE:
            return op->type == GGML_TYPE_F32;
        case GGML_OP_ADD:
            if (op->type == GGML_TYPE_F16) {
                const bool src0_ok = op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32;
                const bool src1_ok = op->src[1]->type == GGML_TYPE_F16 || op->src[1]->type == GGML_TYPE_F32;
                if (src0_ok && src1_ok) {
                    return true;
                }
            }
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_SUB:
            return (op->src[0]->type == op->src[1]->type) &&
                   (op->src[0]->type == op->type) &&
                   (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16);
        case GGML_OP_ADD_ID:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_LOG:
        case GGML_OP_SIN:
        case GGML_OP_COS:
            return op->src[0]->type == op->type && (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16);
        case GGML_OP_LEAKY_RELU:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op);
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                    ggml_is_contiguous(op->src[0]);
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_SILU:
                    return op->src[0]->type == op->type &&
                           (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16);
                case GGML_UNARY_OP_XIELU:
                    for (int64_t ne : op->src[0]->ne) {
                        if (ne > INT_MAX) {
                            return false;
                        }
                    }
                    return op->src[0]->type == op->type &&
                           (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16);
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                    return op->src[0]->type == op->type &&
                           (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16);
                case GGML_UNARY_OP_SIGMOID:
                    return op->src[0]->type == op->type &&
                           (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16);
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_NEG:
                    return op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16;
                case GGML_UNARY_OP_EXP:
                    // Adreno F16 exp/expm1 overflow even post-half->float convert.
                    return op->src[0]->type == GGML_TYPE_F32;
                case GGML_UNARY_OP_EXPM1:
                    return op->src[0]->type == GGML_TYPE_F32;
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    return op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16;
                case GGML_UNARY_OP_SOFTPLUS:
                    return op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16;
                default:
                    return false;
            }
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    return ggml_is_contiguous_1(op->src[0]) && (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16);
                default:
                    return false;
            }
        case GGML_OP_TRI:
            return op->type == GGML_TYPE_F32 && ggml_is_contiguous(op);
        case GGML_OP_FILL:
            // f16: the indexer's flash-attention masks are filled in f16; on the CPU they split the graph per layer
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) && ggml_is_contiguous(op) &&
                   ggml_nelements(op) <= INT_MAX;
        case GGML_OP_CLAMP:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_SOFT_MAX:
            return true;
        case GGML_OP_NORM:
            return ggml_is_contiguous(op);
        case GGML_OP_RMS_NORM:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]) &&
                   ggml_is_contiguous(op);
        case GGML_OP_L2_NORM:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op);
        case GGML_OP_REPEAT:
            switch (op->type) {
                case GGML_TYPE_F32:
                case GGML_TYPE_F16:
                case GGML_TYPE_I32:
                case GGML_TYPE_I16:
                case GGML_TYPE_BF16:
                    return op->src[0]->type == op->type;
                default:
                    return false;
            }
        case GGML_OP_PAD_REFLECT_1D: {
            const ggml_tensor * src0 = op->src[0];
            const int32_t left = ggml_get_op_params_i32(op, 0);
            const int32_t right = ggml_get_op_params_i32(op, 1);
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(src0) || !ggml_is_contiguous(op) ||
                left < 0 || right < 0 || left >= src0->ne[0] || right >= src0->ne[0] ||
                op->ne[0] < src0->ne[0] || op->ne[0] - src0->ne[0] != (int64_t) left + right ||
                op->ne[1] != src0->ne[1] || op->ne[2] != src0->ne[2] || op->ne[3] != src0->ne[3]) {
                return false;
            }
            ggml_cl_load_kernels_pad(backend_ctx);
            return backend_ctx->pad.kernel_pad_reflect_1d != nullptr;
        }
        case GGML_OP_PAD:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_UPSCALE: {
            ggml_scale_mode mode = (ggml_scale_mode)(ggml_get_op_params_i32(op, 0) & 0xFF);
            const bool antialias = (ggml_scale_mode)(ggml_get_op_params_i32(op, 0) & GGML_SCALE_FLAG_ANTIALIAS);
            if (op->src[0]->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
                return false;
            }
            // antialias is only defined for bilinear (matches the CPU implementation)
            if (antialias) {
                return mode == GGML_SCALE_MODE_BILINEAR;
            }
            return mode == GGML_SCALE_MODE_NEAREST || mode == GGML_SCALE_MODE_BILINEAR ||
                   mode == GGML_SCALE_MODE_BICUBIC;
        }
        case GGML_OP_CONV_2D:
            // The kernel walks both operands as if they were contiguous WHCN, so a
            // channel-most-contiguous (CWHN) input or kernel -- which reaches us as a permuted,
            // non-contiguous tensor with the same ne -- is read with the wrong strides and
            // produces garbage rather than being declined. Decline non-contiguous layouts, as
            // the CUDA and Vulkan backends already do.
            return (ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op)) &&
                   ((op->src[0]->type == GGML_TYPE_F16 && op->src[1]->type == GGML_TYPE_F16 && op->type == GGML_TYPE_F16) ||
                    (op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32) ||
                    (op->src[0]->type == GGML_TYPE_F16 && op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32));
        case GGML_OP_CONV_2D_DW:
            return op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) &&
                   op->src[1]->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                   (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16);
        case GGML_OP_CONV_3D:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_SSM_CONV:
            return (op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32);
        case GGML_OP_SSM_SCAN: {
            // Fused per-token scan; all sources f32, ids i32.
            // GGML_OPENCL_DISABLE_SSM_SCAN=1 forces CPU fallback for A/B benching.
            static const bool disabled = getenv("GGML_OPENCL_DISABLE_SSM_SCAN") != nullptr;
            if (disabled) return false;
            for (int i = 0; i < 6; ++i) {
                if (op->src[i]->type != GGML_TYPE_F32) return false;
            }
            if (op->src[6]->type != GGML_TYPE_I32) return false;
            if (op->type != GGML_TYPE_F32) return false;
            // Rollback snapshots (ggml_ssm_scan's K argument) ask the op to emit K
            // intermediate copies of the state, not just the final one. The kernel
            // writes slots 1..K-1 inside its token loop, so any K >= 1 is served.
            // K IS in op_params: ggml_ssm_scan does ggml_set_op_params_i32(result, 0, K),
            // so read it rather than reconstructing it from the destination length.
            // Speculative decoding on a hybrid model is the only producer of K > 1
            // (K = n_rs_seq + 1); before the kernel emitted them, every verify batch
            // fell back to the CPU for each SSM layer, which cost 35.6% of decode
            // throughput on the X2-90 and was invisible to the GPU profile.
            const int K = ggml_get_op_params_i32(op, 0);
            if (K < 1) return false;

            // Snapshots cover only the last K-1 tokens, which is the regime a speculative
            // verify runs in: the draft is at most n_max tokens and K = n_max + 1, so the
            // batch is never wider than K. Wider batches -- a prefill ubatch under an armed
            // drafter -- are held back to the CPU because the Adreno compiler miscompiles the
            // snapshot store for some of them: K=3 with 8 tokens aborts the process, while
            // the same code at K=3/512 tokens and K=4/4 tokens is fine, and storing a
            // constant to the identical addresses is fine. Those batches already ran on the
            // CPU before this kernel emitted snapshots, so the restriction costs nothing
            // against the previous behaviour; lifting it is worth about 3.7% of prefill in a
            // speculative server, once that miscompile is understood.
            const int n_tokens = (int) op->src[1]->ne[2];
            if (K > 1 && n_tokens > K) return false;

            // Mamba-2 with d_state 128/256 takes the specialised kernels; everything else
            // (element-wise A, other d_state) the generic one, which holds one lane per
            // state element in a single workgroup.
            const int64_t d_state = op->src[0]->ne[0];
            return d_state >= 1 && d_state <= 256 && (d_state & (d_state - 1)) == 0;
        }
        case GGML_OP_GATED_DELTA_NET:
            {
                // Match the Vulkan backend: only F32 -> F32, S_v in {16, 32, 64, 128}.
                if (op->src[0]->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
                    return false;
                }
                const int64_t S_v = op->src[2]->ne[0];
                return S_v == 16 || S_v == 32 || S_v == 64 || S_v == 128;
            }
        case GGML_OP_CONCAT:
            {
                const ggml_type t = op->src[0]->type;
                return op->src[1]->type == t && op->type == t &&
                       !ggml_is_quantized(t) && ggml_blck_size(t) == 1 &&
                       (ggml_type_size(t) == 1 || ggml_type_size(t) == 2 ||
                        ggml_type_size(t) == 4 || ggml_type_size(t) == 8);
            }
        case GGML_OP_TIMESTEP_EMBEDDING:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_GROUP_NORM:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && op->op_params[0] > 0 &&
                   op->ne[3] > 0 && ggml_nelements(op) / op->ne[3] <= INT_MAX;
        case GGML_OP_MUL_MAT:
            if (op->type != GGML_TYPE_F32) { // the kernels write an F32 result
                return false;
            }
            if (ggml_prec_get_src(op, 1) == GGML_PREC_BF16 || ggml_prec_get_src(op, 1) == GGML_PREC_F32) {
                return false;
            }
            if (op->src[0]->type == GGML_TYPE_F16) {
                return true;
            } else if (op->src[0]->type == GGML_TYPE_BF16) {
                return true;
            } else if (op->src[0]->type == GGML_TYPE_F32) {
                return op->src[1]->type == GGML_TYPE_F32;
            } else if (op->src[0]->type == GGML_TYPE_Q1_0) {
                return op->src[1]->type == GGML_TYPE_F32;
            } else if (op->src[0]->type == GGML_TYPE_Q4_0) {
                // Non-contig src0 routes through on-device dequant-to-f16.
                return op->src[1]->type == GGML_TYPE_F32;
            } else if (op->src[0]->type == GGML_TYPE_Q2_K ||
                       op->src[0]->type == GGML_TYPE_Q3_K ||
                       op->src[0]->type == GGML_TYPE_Q2_0 ||
                       op->src[0]->type == GGML_TYPE_TQ2_0 ||
                       op->src[0]->type == GGML_TYPE_NVFP4 ||
                       op->src[0]->type == GGML_TYPE_IQ3_XXS ||
                       op->src[0]->type == GGML_TYPE_IQ3_S ||
                       op->src[0]->type == GGML_TYPE_IQ2_XXS ||
                       op->src[0]->type == GGML_TYPE_IQ2_XS ||
                       op->src[0]->type == GGML_TYPE_IQ2_S ||
                       op->src[0]->type == GGML_TYPE_IQ1_S ||
                       op->src[0]->type == GGML_TYPE_IQ1_M ||
                       op->src[0]->type == GGML_TYPE_TQ1_0 ||
                       op->src[0]->type == GGML_TYPE_IQ4_XS) {
                if (op->src[1]->type != GGML_TYPE_F32) {
                    return false;
                }
                // The l4_lm GEMM covers ne1 >= 32 but needs contiguous operands.
                // Non-contiguous large-batch shapes fall back to the GEMV, which
                // is not correct there, so keep them on the CPU.
                if (op->src[1]->ne[1] >= 512 &&
                    (!ggml_is_contiguous(op->src[0]) || !ggml_is_contiguous(op->src[1]))) {
                    return false;
                }
                // A plane-split weight has no AoS fallback -- the block kernels
                // would read the planes as blocks -- so a shape the plane path
                // cannot express has to go to the CPU rather than to one of them.
                if (ggml_cl_q2k_is_split(backend_ctx, op->src[0]) ||
                    ggml_cl_q3k_is_split(backend_ctx, op->src[0])) {
                    return op->src[0]->ne[0] % 256 == 0 &&
                           op->src[0]->ne[2] == 1 && op->src[0]->ne[3] == 1 &&
                           op->src[1]->ne[2] == 1 && op->src[1]->ne[3] == 1 &&
                           ggml_is_contiguous(op->src[1]);
                }
                return true;
            } else if (op->src[0]->type == GGML_TYPE_Q4_1 ||
                       op->src[0]->type == GGML_TYPE_Q5_0  || op->src[0]->type == GGML_TYPE_Q5_1 ||
                       op->src[0]->type == GGML_TYPE_MXFP4 ||
                       op->src[0]->type == GGML_TYPE_IQ4_NL ||
                       op->src[0]->type == GGML_TYPE_Q4_K  ||
                       op->src[0]->type == GGML_TYPE_Q5_K  ||
                       op->src[0]->type == GGML_TYPE_Q6_K) {
                // The generic mul_mv (GEMV) kernels CORRUPT large-batch prefill
                // (N=src1->ne[1] >= 512) on Adreno. Quant mul_mats only avoid the
                // GEMV when they hit the Adreno trans-weight GEMM, which requires
                // a GEMM kernel for the type AND use_adreno_kernels(weight) (weight
                // dims >= 512). Q5_K DOES have a trans-weight GEMM (PR #21595) and
                // is correct at large N (720-token-prompt greedy generation matches
                // the CPU reference, modulo expected FP drift in the tail); it only
                // takes the buggy GEMV for small/odd-shaped projections that fail
                // use_adreno_kernels. Reject any large-N quant mul_mat that would
                // fall to the buggy GEMV.
                {
                    const ggml_type t = op->src[0]->type;
                    const bool type_has_gemm = (t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q4_1 ||
                                                t == GGML_TYPE_IQ4_NL || t == GGML_TYPE_Q8_0 ||
                                                t == GGML_TYPE_Q4_K  || t == GGML_TYPE_Q5_K  ||
                                                t == GGML_TYPE_Q6_K);
                    const bool uses_gemm = type_has_gemm && use_adreno_kernels(backend_ctx, op->src[0]);
                    // The Adreno trans-weight GEMM is not the ONLY way to avoid the buggy
                    // GEMV at large N: the generic tiled mul_mm handles these types too,
                    // and unlike the Adreno path it needs no use_adreno_kernels() -- only
                    // an f32 activation and ne00 % 16 == 0 (see ggml_cl_mul_mat's
                    // "GEMM using local memory" switch, which covers f32/f16/q1_0/q4_0/
                    // q4_1/q5_0/q5_1/q8_0/iq4_nl/q4_K/q5_K/q6_K). Treating "has an Adreno
                    // GEMM" as "has a correct large-N path" CPU-pinned every type in this
                    // branch that the mul_mm covers but the Adreno GEMM does not.
                    //
                    // 🔴 q5_0 was the victim: gemma-4-26B-A4B-Q4_K_M gives its shared-expert
                    // ffn_down [2112,2816] q8_0 on 14 layers and **q5_0 on the other 16**
                    // (the Q4_K_M mixed-quant rule). The q8_0 ones ran on GPU in 54 us; the
                    // q5_0 ones were declined here, pinned to the CPU buffer, and cost a
                    // 214 us GPU BUBBLE each -- 106 ms of 216 ms total GPU idle, i.e. half
                    // of all idle and ~10% of decode. MXFP4 stays declined: it is in this
                    // branch but NOT in the mul_mm switch.
                    const bool type_has_mm = (t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q4_1 ||
                                              t == GGML_TYPE_Q5_0 || t == GGML_TYPE_Q5_1 ||
                                              t == GGML_TYPE_IQ4_NL || t == GGML_TYPE_Q8_0 ||
                                              t == GGML_TYPE_Q4_K  || t == GGML_TYPE_Q5_K  ||
                                              t == GGML_TYPE_Q6_K);
                    const bool uses_mm = type_has_mm &&
                                         op->src[1]->type == GGML_TYPE_F32 &&
                                         (op->src[0]->ne[0] % 16) == 0;
                    // Small-output projections (weight ne1 < 512, e.g. GQA K/V
                    // [n_embd, n_kv_head*head_dim] = [3072,256] on Falcon-H1) fail
                    // use_adreno_kernels (needs ne0,ne1 >= 512) so they have no
                    // trans-weight GEMM. Blanket-rejecting them at activation
                    // ne1>=512 made the reserve graph (ubatch=512) mark the op
                    // unsupported, so llama NEVER offloaded the weight -> every
                    // DECODE K/V MUL_MAT ran on CPU (88 CPU MUL_MATs/token, ~46
                    // CPU<->GPU sync barriers, Falcon-H1-7B tg ~4 t/s). The
                    // documented GEMV corruption is the LARGE-ne1 regime
                    // (lm_head/large-vocab); allow small-ne1 weights through so
                    // they offload and decode runs the (correct) GEMV on GPU.
                    // GGML_OPENCL_GEMV_LARGE_N_GUARD_ALL=1 restores the blanket reject.
                    static const bool guard_all = getenv("GGML_OPENCL_GEMV_LARGE_N_GUARD_ALL") != nullptr;
                    const bool small_out = op->src[0]->ne[1] < 512;
                    if (!uses_gemm && !uses_mm && op->src[1]->ne[1] >= 512 && (guard_all || !small_out)) {
                        return false;
                    }

                    // Batched large-vocab Q6_K lm_head/embed (ne1>1) now runs correctly on
                    // GPU. The historical garbage was a weight-LAYOUT mismatch (not a
                    // data-dependent/compiler bug): the default q6k-tiled convert stores the
                    // weight in the 64-row-tiled canonical layout, but the batched path used
                    // kernel_gemm_noshuffle_q6_K_f32 which reads the plain M-transposed
                    // layout. Fixed by dispatching the tiled weight to
                    // kernel_gemm_noshuffle_q6_K_f32_tiled (matches the decode tiled GEMV
                    // layout); the plain noshuffle GEMM still handles the non-tiled convert
                    // (GGML_OPENCL_Q6K_GEMV_TILED=0). Verified Llama-3.2-1B-Q4_K_M GPU PPL
                    // == CPU in both convert modes. No CPU fallback needed.

                    // ... EXCEPT it is NOT fully fixed: the batched large-vocab quant
                    // lm_head/embed (ne1>1) still corrupts on the Adreno trans-weight GEMM
                    // in a DATA-DEPENDENT way — gemma-4-E4B GPU PPL explodes (94 -> 1.5e5)
                    // at ne1>=128, and the gemma4 MTP verify batch produces garbage logits
                    // (wrong argmax) from a byte-correct hidden even at ne1=3. The hidden
                    // feeding the lm_head matches CPU to f16 rounding; only the GEMM output
                    // is wrong, and only for certain activation distributions (so random
                    // op-tests pass). Route batched large-vocab quant lm_head/embed to CPU;
                    // single-token decode (ne1==1, GEMV) is correct and stays on GPU.
                    // Large-vocab quant lm_head/embed at ne1>1: DEFAULT to CPU.
                    // Perf: GPU lm_head decode is a wash on X2 (GPU BW ~= CPU LPDDR,
                    // CPU runs it off the decode critical path), and the GPU batched
                    // win (dp4a tiled GEMM, ~3.4-4x) only matters for PPL/MTP, not
                    // single-stream generation. Opt into GPU lm_head with
                    // GGML_OPENCL_Q6K_LMHEAD_GPU=1 (also needs the tiled convert,
                    // GGML_OPENCL_Q6K/Q4K_GEMV_TILED=1): that routes ne1>1 to the
                    // correct dp4a tiled GEMM (the trans-weight GEMM still corrupts,
                    // so only the tiled path is exempted from the CPU pin).
                    // The tiled escape hatch below is NOT usable: the tiled q6_K
                    // GEMV is wrong for every shape it actually runs (measured on
                    // X2-90, test-backend-ops MUL_MAT q6_K m=32768..262144,
                    // k=512..2816 -> ERR ~1.95 at every K-split width), which is
                    // why GGML_OPENCL_Q6K_GEMV_TILED defaults off. The earlier
                    // "single-superblock k=256 is correct" reading was an artifact:
                    // ne0=256 fails use_adreno_kernels' 512 threshold, so that case
                    // never reaches the tiled kernel at all.
                    //
                    // The NON-tiled path, by contrast, is correct at the real
                    // lm_head shape (262144 x 1 x 2816) and at ne1 = 2/3/4/8/512.
                    // So gate GPU placement on the opt-in alone and let the normal
                    // dispatch pick the (correct) non-tiled GEMV/GEMM.
                    // DEFAULT-ON, X2E ONLY. Measured on X2-90, gemma-4-26B-A4B QAT-Q4_0 at
                    // the shipping config (-b 512 -ub 512), palindromed: pp512 546.9 -> 543.6
                    // (-0.6%) and tg32 35.96 -> 36.18 (+0.6%), both inside noise, CPU bookends
                    // agreeing to 0.03%. Quality gated with KL divergence against the CPU-head
                    // run on a templated corpus: max KLD 0.0025, RMS dp 0.209%, same-top
                    // 99.461%, identical at lm_head ne1 = 64 and 128, with CPU-vs-CPU and
                    // cross-ubatch controls both bit-exact at 100.000%. Removing the CPU island
                    // takes graph splits 4 -> 3 and moves 577.50 MiB off the CPU buffer.
                    //
                    // Deliberately NOT gated on the capability level: the 850 shares A8X with
                    // the 840 (see get_adreno_gpu_gen) and its E17 compiler miscompiles K-quant
                    // kernels the other Adrenos build correctly, so a level-gated fast path
                    // would silently reach it. The A7X already declines vocab-scale K-quant
                    // heads below; A6X (642L/619) has its own known flat-GEMV defects. Every
                    // non-X2E part therefore keeps the historical CPU pin until measured.
                    //
                    // GGML_OPENCL_Q6K_LMHEAD_GPU=1 opts in elsewhere, =0 opts out on X2E.
                    // Also scoped by TYPE, not just device. This branch covers
                    // MXFP4 / IQ4_NL / Q4_1 / Q5_0 / Q5_1 as well, and none of those
                    // has vocab-scale coverage -- the 127 correctness cases and both
                    // measured models are Q4_K/Q5_K/Q6_K. A vocab-scale head in one of
                    // the other formats keeps the CPU pin until it is measured.
                    // (gpt-oss is unaffected either way: its head is F16, which returns
                    // true far above this branch and was never pinned.)
                    const ggml_type ht = op->src[0]->type;
                    // Q5_0 where its batched GEMM is the coopmat one (Adreno 850): gpt-oss-20b with a
                    // Q5_0 head, 8-chunk wikitext PPL 447.50 (GPU head) vs 447.44 (CPU head) at -ub 512,
                    // 445.19 vs 445.40 at -ub 4, and tg64 28.3 -> 33.6 t/s.
                    const bool lmhead_type_validated = (ht == GGML_TYPE_Q4_K ||
                                                        ht == GGML_TYPE_Q5_K ||
                                                        ht == GGML_TYPE_Q6_K ||
                                                        (ht == GGML_TYPE_Q5_0 && backend_ctx->coopmat_possible));
                    static const char * lmhead_env = std::getenv("GGML_OPENCL_Q6K_LMHEAD_GPU");
                    // DEFAULT-ON AGAIN (2026-08-14, second pass), X2E + validated types only.
                    //
                    // History: default-on 08-13 on ne1 == 1 evidence, reverted the same week
                    // because the batched path cost ~22% of speculative decode. The
                    // multi-column GEMV (kernel_mul_mv_q6_K_f32_flat_mc) has since taken that
                    // penalty to ~11%, and the non-speculative case -- which is what decides
                    // placement for most users -- measures as a wash:
                    //
                    //   gemma-4-26B-A4B QAT-Q4_0, X2-90, llama-bench -r 3, one session,
                    //   matched pair against the 08-14 close (8dcdc5ef9) with bookends:
                    //     8dcdc5ef9 (head CPU)      pp512 547.13   tg128 38.01
                    //     8dcdc5ef9 bookend         pp512 549.38   tg128 37.81
                    //     this tip, head CPU (=0)   pp512 548.49   tg128 37.99
                    //     this tip, head GPU        pp512 549.43   tg128 36.63
                    //
                    // Two readings. (a) At matched placement the tip equals the 08-14 close, so
                    // nothing here regressed decode. (b) GPU placement costs **-3.5% of tg128**
                    // (36.63 +/- 0.04 vs 37.99 +/- 0.41; the arms do not overlap). An earlier
                    // note here claimed -1.9% "inside the noise" from a 3-rep interleaved run
                    // whose CPU arm straddled (38.25/36.99/38.23) -- that understated it.
                    // prefill is unaffected (547-549 everywhere).
                    //
                    // The 3.5% buys: 577.50 MiB out of the CPU buffer, graph splits 4 -> 3, the
                    // CPU no longer streaming 0.606 GB per token (the "why is the CPU busy when
                    // it should be on the GPU" complaint), and much steadier decode. That is a
                    // product trade, not a free win -- revisit it if raw single-stream t/s is
                    // the metric that matters.
                    //
                    // 🔴 The trade that remains: SPECULATIVE DECODE prefers the CPU head, by
                    // ~8 ms per verify step. Best current accounting, roughly 2:1 kernel to
                    // fixed overhead:
                    //
                    //   GPU head ~= 9.7 ms kernel + ~5 ms fixed      CPU head ~= 5.5 ms
                    //
                    // The kernel term is measured: varying only the lm_head tile over five
                    // configs (1218..3002 us at ne1=4) moves e2e at 0.913 ms per ms. The CPU
                    // term follows from bandwidth parity -- CPU and GPU decode the same dense
                    // 12B at 100.3 vs 103.5 GB/s effective, so the CPU streams the same 577 MiB
                    // in about the time the GPU does. Whatever is left over is NOT accounted
                    // for, and successive guesses at it have all been wrong; do not add another
                    // without measuring first. Specifically FALSIFIED: a per-token device->host
                    // logits copy. GGML_OPENCL_READBACK_STATS=1 counts ZERO get_tensor readbacks
                    // across a 192-token speculative run in BOTH placements (the counter fires
                    // immediately under test-backend-ops, so it works). clEnqueueReadBuffer is
                    // all over this file, but on weight/debug paths, not the decode loop --
                    // there is no per-token copy for zero-copy techniques to remove.
                    //
                    // NB for anyone extending this, three claims made here earlier were WRONG:
                    //  - "the CPU head is ~90% hidden by overlap with the drafter": no. The
                    //    lm_head is the last split (MUL_MAT(token_embd) -> SCALE -> TANH ->
                    //    SCALE) with no GPU work after it, and the drafter is a separate
                    //    llama_decode besides.
                    //  - "the CPU head costs ~2 ms": that came from reading the regression
                    //    intercept as the rest-of-step. The intercept also absorbs any
                    //    GPU-head-only fixed cost, so it gives C - X, not C.
                    //  - "there is no overhead term": same error. Varying only the kernel cannot
                    //    reveal a cost that is constant across those arms.
                    // Also do not try to time the split from a GGML_SCHED_DEBUG run: at -lv 10
                    // the logging dominates (that split spans ~92-100 ms there); use it for
                    // structure only. The decision does not rest on any of this -- it rests on
                    // the direct A/B, reproduced three times, CPU 41.29/40.13/41.36 vs GPU
                    // 36.73/36.44/32.38 t/s.
                    // Speculative-decode users set GGML_OPENCL_Q6K_LMHEAD_GPU=0 (or
                    // -ot token_embd.weight=CPU). Plain decode has no drafter to overlap with,
                    // which is why it measures as a wash and why this default is still right.
                    // Placement cannot be split per width: weight_buft_supported probes once at
                    // a fixed ne1 = 512.
                    // Also default-on for A8X: the Adreno 840 and the 850; the 830 shares the
                    // generation but was not measured. There the CPU head is not a wash: the
                    // phone's CPU streams the vocab weight far slower than the GPU and the CPU
                    // threads compete with the thread that feeds the GPU. Qwen3-30B-A3B Q4_0
                    // (Q6_K head) tg64 on the 840: 20.9 / 10.5 (bimodal) -> 18.8 / 18.5 at d0,
                    // 6.0 -> 14.4 / 15.0 at d4096. The 850's E17 compiler builds these heads
                    // correctly (Q4_K/Q5_K/Q6_K at vocab 128256/151936, ne1 1-192), and there
                    // the CPU head made decode bimodal on which cores the threads landed on:
                    // Qwen3-4B Q4_0 tg32 22 -> 29.5 at d0, 9.0 or 15.5 -> 19.0 at d4096.
                    // X1E only for a Q4_K head on the tiled path, the one combination measured
                    // there. gemma-4-E4B Q4_K_M on the X1-85 against the CPU head, interleaved:
                    // MTP n-max 7 agentic TG4 23.0 / 22.9 / 22.8 vs 23.2 / 22.8 / 22.1, no-spec
                    // 15.8 / 15.8 vs 14.4 / 14.0; KLD vs the CPU head mean 3e-5, max 1.1e-3, same
                    // top 99.79%. (The flat GPU GEMV gave 18.3 there.)
                    // X1E also for a Q6_K head. On the X1-85, GPU head vs CPU head, interleaved,
                    // tg128: Qwen3-8B 6.41 -> 6.62, Qwen3-4B 19.5 -> 20.6, Llama-3.2-3B 22.9 ->
                    // 24.6, Phi-4-mini 19.0 -> 21.0; pp512 unchanged. KLD vs the CPU head
                    // (wikitext, 8 x 512) mean 1e-4 .. 1.6e-3, same top 97.5 .. 99.6%.
                    const bool lmhead_gen_default =
                        backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E ||
                        backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X ||
                        (backend_ctx->adreno_gen == ADRENO_GPU_GEN::X1E && ht == GGML_TYPE_Q4_K &&
                         q4k_gemv_tiled_enabled(backend_ctx)) ||
                        (backend_ctx->adreno_gen == ADRENO_GPU_GEN::X1E && ht == GGML_TYPE_Q6_K) ||
                        (backend_ctx->adreno_gen == ADRENO_GPU_GEN::A6X && ht == GGML_TYPE_Q6_K &&
                         strstr(backend_ctx->device_name.c_str(), "619") == nullptr);
                    const bool lmhead_gpu = lmhead_env
                        ? (lmhead_env[0] != '\0' && lmhead_env[0] != '0')
                        : (lmhead_type_validated && lmhead_gen_default);
                    if (op->ne[0] >= 32768 && op->src[1]->ne[1] > 1) {
                        if (!lmhead_gpu) {
                            return false;
                        }
                    }
                }
                // The Adreno A7X (E031.41) compiler miscompiles the flat K-quant GEMV
                // (kernel_mul_mv_q*_K_f32_flat) so severely that a vocab-scale lm_head runs
                // ~54x slower than on the A8X (390 vs 7 ms/token on gemma) and dominates
                // decode. Declining it here makes llama BOTH place that weight in a CPU
                // buffer at load time (weight_buft_supported consults supports_op) AND run
                // the op on the CPU -- so there is no per-token weight copy, matching an
                // explicit "-ot token_embd.weight=CPU". Do NOT also gate on src1->ne[1]==1:
                // that made the placement probe (batch>1) pass while the decode op (batch==1)
                // declined, stranding the weight on the GPU and copying it every token.
                // Measured tg on the A7X: gemma-4-E2B 2.2->15.2 (+583%), gemma-4-E4B 1.5->9.4,
                // Qwen3-4B 6.7->14.0 (+110%). The A8X runs the same kernel fine, so A7X-only.
                // Gate on a vocab-scale weight so only the lm_head/embedding is affected.
                // Override with GGML_OPENCL_A7X_LMHEAD_CPU=0.
                static const char * a7x_lmhead_env = getenv("GGML_OPENCL_A7X_LMHEAD_CPU");
                static const bool   a7x_lmhead_cpu = (a7x_lmhead_env == nullptr || a7x_lmhead_env[0] != '0');
                if (a7x_lmhead_cpu &&
                    backend_ctx->adreno_gen == ADRENO_GPU_GEN::A7X &&
                    (op->src[0]->type == GGML_TYPE_Q4_K || op->src[0]->type == GGML_TYPE_Q5_K ||
                     op->src[0]->type == GGML_TYPE_Q6_K) &&
                    op->src[0]->ne[1] >= 32768) {   // vocab-scale weight; no FFN/attn weight is this tall
                    return false;
                }
                // NOTE: the large-N GEMV guard for this type set is applied ONCE, at the
                // top of this branch, in the form that lets small-output projections
                // through (see the GGML_OPENCL_GEMV_LARGE_N_GUARD_ALL block above). A
                // second, blanket copy of it used to sit here; it re-rejected weights with
                // ne1 < 512 and so undid that escape. Because supports_op is what
                // llama.cpp's weight_buft_supported() probes at LOAD time -- with a dummy
                // activation of exactly ne1 = 512 -- the blanket form does not merely
                // decline a prefill dispatch: it pins the weight to the CPU buffer for the
                // whole process, so DECODE runs it on CPU too. On muse-glimmer-30B (GQA
                // K/V = 2 x 128 = 256 rows) that cost 106 MiB of weights off the GPU and
                // -9.5% tg. Keep the guard in one place.
                // a permuted src1 is copied to a contiguous buffer
                return op->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous_rows(op->src[1]);
            } else if (op->src[0]->type == GGML_TYPE_Q8_0) {
                // ggml_cl_mul_mat_q8_0_f32_adreno now honors src1/dst view_offs (the
                // activation sub-buffer starts at offset1 and the kernels take offsetd),
                // so a broadcast q8_0 matmul (src1 batch > src0 batch, e.g. Qwen3.5-9B-UD
                // / Qwen3.6-35B q8_0 GDN ssm_out) runs on GPU via the per-slice broadcast
                // iteration in ggml_cl_mul_mat. No special-casing needed.
                return op->src[1]->type == GGML_TYPE_F32;
            }
            return false;
        case GGML_OP_MUL_MAT_ID:
            if (op->type != GGML_TYPE_F32) { // the kernels write an F32 result
                return false;
            }
            // f32 experts (#31783); f16/bf16 experts keep this backend's own route below
            if (op->src[0]->type == GGML_TYPE_F32) {
                return op->src[1]->type == GGML_TYPE_F32 && op->src[2]->type == GGML_TYPE_I32 && op->type == GGML_TYPE_F32 &&
                       op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && op->src[1]->nb[0] == sizeof(float) &&
                       op->nb[0] == sizeof(float) && op->src[0]->ne[0] <= INT_MAX - 256 && op->ne[0] <= INT_MAX - 64 &&
                       op->src[1]->ne[1] <= INT_MAX && op->ne[1] <= INT_MAX && op->ne[2] <= INT_MAX - 64;
            }
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
            if ((ggml_prec_get_src(op, 1) == GGML_PREC_BF16 || ggml_prec_get_src(op, 1) == GGML_PREC_F32) &&
                use_adreno_moe_kernels(backend_ctx, op->src[0])) {
                return false;
            }
#endif
            if (op->src[0]->type == GGML_TYPE_Q4_0 ||
                op->src[0]->type == GGML_TYPE_Q8_0 ||
                op->src[0]->type == GGML_TYPE_MXFP4 ||
                op->src[0]->type == GGML_TYPE_F16 ||
                op->src[0]->type == GGML_TYPE_BF16) {
                if (op->src[1]->type == GGML_TYPE_F32) {
                    return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
                }
            }
            // iq4_xs / iq3 / iq2 / iq1_m: general per-slot GEMV over AoS expert blocks (unsloth UD quants)
            if (op->src[0]->type == GGML_TYPE_IQ4_XS  || op->src[0]->type == GGML_TYPE_IQ2_XXS ||
                op->src[0]->type == GGML_TYPE_IQ2_XS  || op->src[0]->type == GGML_TYPE_IQ2_S   ||
                op->src[0]->type == GGML_TYPE_IQ1_M   || op->src[0]->type == GGML_TYPE_IQ3_XXS ||
                op->src[0]->type == GGML_TYPE_IQ3_S) {
                return op->src[1]->type == GGML_TYPE_F32 && op->src[0]->ne[0] % 256 == 0 &&
                       ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
            }
            // q4_0, q8_0 and mxfp4 have general MUL_MAT_ID support,
            // the quantizations here currently do not - they are only supported by Adreno with certain shapes
            if (op->src[0]->type == GGML_TYPE_Q4_1 ||
                op->src[0]->type == GGML_TYPE_Q5_0 ||
                op->src[0]->type == GGML_TYPE_Q5_1 ||
                op->src[0]->type == GGML_TYPE_Q4_K ||
                op->src[0]->type == GGML_TYPE_Q5_K ||
                op->src[0]->type == GGML_TYPE_Q6_K) {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
                if (op->src[1]->type == GGML_TYPE_F32) {
                    return use_adreno_moe_kernels(backend_ctx, op->src[0])
                        && ggml_is_contiguous(op->src[0])
                        && ggml_is_contiguous(op->src[1]);
                }
#endif
                return false;
            }
            return false;
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;
        case GGML_OP_DIAG:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_ROPE: {
            const int mode = ((const int32_t *) op->op_params)[2];
            if (!ggml_rope_get_truncate(op)) {
                return false;
            }
            // the kernels take src2 == src0 to mean no frequency factors
            if (op->src[2] != nullptr && op->src[2] == op->src[0]) {
                return false;
            }
            const bool is_mrope = mode & GGML_ROPE_TYPE_MROPE;
            const bool is_vision = mode == GGML_ROPE_TYPE_VISION;
            if (is_mrope && !is_vision) {
                if (op->src[0]->type == GGML_TYPE_F32 ||
                    op->src[0]->type == GGML_TYPE_F16) {
                    return true;
                }
                return false;
            }
            if (is_vision) {
                if (op->src[0]->type == GGML_TYPE_F32 ||
                    op->src[0]->type == GGML_TYPE_F16) {
                    return true;
                }
                return false;
            }
            return op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16;
        }
        case GGML_OP_SOLVE_TRI:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
            return op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32;
        case GGML_OP_COL2IM_1D:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) &&
                   op->src[0]->type == op->type && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op);
        case GGML_OP_TOP_K: {
            if (op->src[0]->type != GGML_TYPE_F32 || op->type != GGML_TYPE_I32) {
                return false;
            }
            if (!ggml_is_contiguous(op->src[0])) {
                return false;
            }
            ggml_cl_load_kernels_argsort(backend_ctx);   // stage 2 reuses it
            load_cl_kernels_top_k(backend_ctx);

            const int ncols = (int)op->src[0]->ne[0];
            const int k     = (int)op->ne[0];

            // Narrow rows: rank the whole row with the argsort alone.
            int padded = 1;
            while (padded < ncols) { padded *= 2; }
            if (padded <= (int)backend_ctx->get_kernel_workgroup_size(backend_ctx->argsort.kernel_argsort_f32_i32)) {
                return true;
            }

            ggml_cl_top_k_plan plan;
            return ggml_cl_top_k_plan_for(backend_ctx, ncols, k, &plan);
        }
        case GGML_OP_POOL_1D: {
            const int32_t mode = ggml_get_op_params_i32(op, 0);
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op) &&
                   // CPU POOL_1D steps through flattened rows using nb[1]. A singleton
                   // dimension can otherwise hide a different row stride from is_contiguous.
                   (ggml_nrows(op->src[0]) == 1 ||
                    op->src[0]->nb[1] == ggml_row_size(op->src[0]->type, op->src[0]->ne[0])) &&
                   ggml_get_op_params_i32(op, 1) > 0 && ggml_get_op_params_i32(op, 2) > 0 &&
                   (mode == GGML_OP_POOL_AVG || mode == GGML_OP_POOL_MAX);
        }
        case GGML_OP_ROLL:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op);
        case GGML_OP_CONV_TRANSPOSE_1D:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_POOL_2D: {
            const int32_t mode = ggml_get_op_params_i32(op, 0);
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op) &&
                   (mode == GGML_OP_POOL_AVG || mode == GGML_OP_POOL_MAX);
        }
        case GGML_OP_ARGMAX:
            ggml_cl_load_kernels_argmax(backend_ctx);
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_I32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op) &&
                   backend_ctx->get_kernel_workgroup_size(backend_ctx->argmax.kernel_argmax_f32_i32) >= 64;
        case GGML_OP_SUM:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_LIGHTNING_INDEXER:
            return op->src[0]->type == GGML_TYPE_F32 &&
                   (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16 || op->src[1]->type == GGML_TYPE_BF16) &&
                   op->src[2]->type == GGML_TYPE_F32 && op->src[3]->type == GGML_TYPE_F16 &&
                   op->src[0]->nb[0] == sizeof(float) && op->src[1]->nb[0] == ggml_type_size(op->src[1]->type) &&
                   op->src[2]->nb[0] == sizeof(float) && op->src[3]->nb[0] == sizeof(ggml_fp16_t);
        case GGML_OP_TOP_K_MASK:
            return (op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32) &&
                op->src[0]->type == op->type &&
                op->src[0]->nb[0] == ggml_type_size(op->type) && op->nb[0] == ggml_type_size(op->type) &&
                op->src[1]->type == GGML_TYPE_I32 &&
                (!op->src[2] || op->src[2]->type == GGML_TYPE_F32) &&
                (!op->src[3] || op->src[3]->type == GGML_TYPE_I32) &&
                (!op->src[4] || op->src[4]->type == GGML_TYPE_I32);
        case GGML_OP_ARGSORT: {
            ggml_cl_load_kernels_argsort(backend_ctx);

            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);
        }
        case GGML_OP_SUM_ROWS:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[0]->nb[0] == sizeof(float);
        case GGML_OP_CUMSUM:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);
        case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_DSV4_HC_POST:
            for (int i = 0; i < (op->op == GGML_OP_DSV4_HC_PRE ? 2 : 4); ++i) {
                if (op->src[i] && op->src[i]->type != GGML_TYPE_F32) {
                    return false;
                }
            }
            return op->type == GGML_TYPE_F32 && ggml_is_contiguous(op);
        case GGML_OP_MEAN:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[0]->nb[0] == ggml_type_size(op->src[0]->type);
        case GGML_OP_FLASH_ATTN_EXT: {
            // bias (ggml_flash_attn_ext_set_bias) is not supported
            if (ggml_flash_attn_ext_has_bias(op)) {
                return false;
            }
            // K/V row lists only on the coopmat kernel, opt-in: GGML_OPENCL_FA_KV_ROWS=1. With one
            // sequence they cost 10-14% in llama-server on the 850 (the row-list build is slower even
            // on contiguous rows), so by default llama falls back to attention over the whole cache.
            if (op->src[5] != nullptr) {
                static const bool kv_rows_on = [] { const char * e = getenv("GGML_OPENCL_FA_KV_ROWS"); return e && atoi(e) != 0; }();
                return kv_rows_on && ggml_cl_fa_coopmat_can_use(backend_ctx, op);
            }
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
            if (use_fa_bin_kernels_prefill(backend_ctx, op->src[0], op->src[1], op->src[2], op->src[4])) {
                return true;
            }
#endif
            // the coopmat FA kernel builds on E17 (850), unlike the generic FA programs below
            if (ggml_cl_fa_coopmat_can_use(backend_ctx, op)) {
                return true;
            }
            const ggml_tensor * q = op->src[0];
            const ggml_tensor * k = op->src[1];
            const ggml_tensor * v = op->src[2];

            const int dk = q->ne[0];
            const int dv = v->ne[0];

            // The art.api37 (E17) shader compiler (Adreno 850) segfaults building the whole
            // flash_attn_f32_f16 program, but builds it as separate prefill and decode programs
            // (ggml_opencl_ensure_fa_variant), and decode runs through the decomposed path there.
            // That is verified for f16 KV at head size 128 (plus 256 and 512 below): other head
            // sizes fail on E17 (40-96) or crash its compiler (192).
            if (adreno_art_compiler_quirks(backend_ctx)) {
                const bool f16_kv = q->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                                    k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16;
                // Head size 256 with the n_kv_max hint (qwen4exp QSA): the op gathers the visible
                // cells and runs the decomposed path over them. On the 850 the 6 f16 head-256 sparse
                // cases pass, the QSA decode op is 0.45 ms flat from 4K to 32K, and qwen4exp
                // real-dims pp512 goes 487 -> 812 t/s at d32768 (895 -> 1067 at d8192) with tg
                // unchanged. GGML_OPENCL_E17_FA_SPARSE_256=0 keeps it on the unfused path.
                static const bool sparse256 = []{
                    const char * e = getenv("GGML_OPENCL_E17_FA_SPARSE_256");
                    return !(e && e[0] == '0');
                }();
                const bool sparse_ok = sparse256 && f16_kv && dk == 256 && dv == 256 &&
                                       ggml_get_op_params_i32(op, 4) > 0;
                // f16 head-256 decode (n_q == 1) on the generic decode program: the 32 non-QSA
                // head-256 decode cases pass on the 850 and the tg cost against FA off is within
                // noise; coopmat FA takes the head-256 batches. GGML_OPENCL_E17_FA_DECODE_256=0 drops it.
                const bool dec256_ok = f16_kv && dk == 256 && dv == 256 && q->ne[1] == 1 &&
                                       !ggml_cl_env_flag_zero("GGML_OPENCL_E17_FA_DECODE_256");
                // f16 head-512 (gemma-4 global layers): the DK=512 programs are already split into
                // per-purpose decode and prefill programs, which the E17 compiler builds. All 149 f16
                // head-512 cases pass on the 850; without this every global layer is a CPU island.
                // GGML_OPENCL_E17_FA_DK512=0 drops it.
                const bool dk512_ok = f16_kv && dk == 512 && dv == 512 &&
                                      !ggml_cl_env_flag_zero("GGML_OPENCL_E17_FA_DK512");
                if (!((dk == 128 && dv == 128 && f16_kv) || sparse_ok || dec256_ok || dk512_ok)) {
                    return false;
                }
            }

            const struct { int dk; int dv; } supported_dims[] = {
                {  8,   8}, { 16,  16},
                { 40,  40}, { 64,  64}, { 80,  80}, { 96,  96},
                { 64,  72}, { 72,  64}, { 72,  72}, { 96,  64},
                {112, 112}, {128, 128}, {128,  96}, {192, 128},
                {192, 192}, {256, 256},
                {320, 256},
                {512, 512}, {576, 512},
            };

            bool dims_supported = false;
            for (size_t i = 0; i < sizeof(supported_dims)/sizeof(supported_dims[0]); ++i) {
                if (supported_dims[i].dk == dk && supported_dims[i].dv == dv) {
                    dims_supported = true;
                    break;
                }
            }
            if (!dims_supported) {
                return false;
            }

            const bool is_f32_f32  = q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F32 &&
                                     v->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
            const bool is_f16_f16  = q->type == GGML_TYPE_F16 && k->type == GGML_TYPE_F16 &&
                                     v->type == GGML_TYPE_F16 && op->type == GGML_TYPE_F16;
            // bf16 K/V is stored as f16 on the device
            const bool is_f32_f16  = q->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                                     (k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_BF16) &&
                                     (v->type == GGML_TYPE_F16 || v->type == GGML_TYPE_BF16);

            const bool is_f32_q8_0 = q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_Q8_0 &&
                                     v->type == GGML_TYPE_Q8_0 && op->type == GGML_TYPE_F32 &&
                                     dk % 32 == 0 && dv % 32 == 0;
            const bool is_f32_q4_0 = q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_Q4_0 &&
                                     v->type == GGML_TYPE_Q4_0 && op->type == GGML_TYPE_F32 &&
                                     dk % 32 == 0 && dv % 32 == 0;

            // Asymmetric KV: host-dequants both sides to F32, uses f32 kernel.
            auto is_kv_type_ok = [](ggml_type t) {
                return t == GGML_TYPE_F16 || t == GGML_TYPE_F32 ||
                       t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q8_0;
            };
            const bool is_f32_asym = q->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                                     k->type != v->type &&
                                     is_kv_type_ok(k->type) && is_kv_type_ok(v->type);

            const bool kv_combo_ok = is_f32_f32 || is_f16_f16 || is_f32_f16 ||
                                         is_f32_q8_0 || is_f32_q4_0 || is_f32_asym;
            if (!kv_combo_ok) {
                return false;
            }

            // A7X quantized KV prefill: the fused q8_0/q4_0 tiles are slower than the CPU here (740,
            // Qwen3-4B pp512 at depth 2048: q8_0 15 vs ~30, q4_0 16.5 vs ~29), so batches over 16
            // queries go to the CPU, except where a q4_0 KV takes the decomposed path. Decode and
            // speculative verify batches stay on the GPU.
            // GGML_OPENCL_A7X_FA_QUANT_PREFILL=1 keeps prefill on the GPU.
            if ((is_f32_q8_0 || is_f32_q4_0) && backend_ctx->adreno_gen == ADRENO_GPU_GEN::A7X && q->ne[1] > 16) {
                static const bool a7x_q_prefill = [] { const char * e = getenv("GGML_OPENCL_A7X_FA_QUANT_PREFILL"); return e && atoi(e) != 0; }();
                if (!a7x_q_prefill && !(is_f32_q4_0 && ggml_cl_fa_decompose_q4_ok(backend_ctx, op))) {
                    return false;
                }
            }

            // Where a program may hold only one kernel, only the f32_f16 programs are split
            // that way. The other types fall back to the unfused path, which is correct.
            if (backend_ctx->split_kernel_programs && !adreno_art_compiler_quirks(backend_ctx) &&
                (!is_f32_f16 || dk >= 320)) {
                return false;
            }

            // f32 Q with f16 K/V only
            if ((dk == 320 || dk == 576) && (backend_ctx->gpu_family == INTEL || !is_f32_f16)) {
                return false;
            }

            if (dk == 512) {
                // The DK=512 program is split into minimal per-purpose
                // programs so each fits the Adreno compiler's host-memory
                // ceiling (the monolithic program OOMs with CL_OUT_OF_HOST_MEMORY).
                // Only f16 KV (Gemma-4 global layers) is built on the GPU here;
                // every other KV combo (f32, f16-q, quant) would need a full
                // program that OOMs, so decline up front — no probe compile —
                // and let the graph run it on CPU. q->ne[1] is n_q.
                // Intel's OpenCL compiler crashes building the DK=512 kernels, so
                // decline on Intel up front and run these layers on the CPU backend.
                if (backend_ctx->gpu_family == INTEL) {
                    return false;
                }
                if (!is_f32_f16) {
                    if (!is_f32_q8_0) {
                        return false;
                    }
                    if (q->ne[1] == 1) {
                        // q8_0 KV decode: q1_vec in its own program, the narrow MQ split on top
                        // where it applies. GGML_OPENCL_FA_DK512_DECODE=0 opts out as for f16.
                        const char * dk512_env = getenv("GGML_OPENCL_FA_DK512_DECODE");
                        if (dk512_env != NULL && dk512_env[0] == '0') {
                            return false;
                        }
                        static bool warned = false;
                        return ggml_opencl_fa512_built_or_warn(backend_ctx,
                            ggml_opencl_ensure_fa_q8_vec_512(backend_ctx), warned, "q8_0 KV decode");
                    }
                    // q8_0 KV prefill: the int8 decomposed path only (see the predicate).
                    return ggml_cl_fa_q8_dk512_prefill_ok(backend_ctx, op);
                }
                if (q->ne[1] == 1) {
                    // Decode (n_q==1): the DK=512 q1 GPU decode path is correct but
                    // bandwidth-bound. Measured on X2-90 (gemma-4-26B-A4B, f16 KV,
                    // tg128): GPU decode is 9% (d0) to 39% (d8192) SLOWER than running
                    // these 5 global-attention layers' FA decode on CPU, and the gap
                    // widens with context (full-attention KV grows unbounded). Decline
                    // decode so the graph runs it on CPU; GPU prefill (n_q>1) is kept
                    // below (prefill is compute-bound and wins on GPU).
                    //
                    // ...that comment described the state before DK=512 decode
                    // had a usable kernel. Declining is NOT free: it makes every
                    // global-attention layer a CPU island whose K and V views
                    // (8.4 MB each at n_kv=4096) are copied device->host every
                    // token - 17 graph splits against 3, and ~13 ms/token of
                    // host time on gemma-4-E4B. With q1_vec and the KV-head
                    // coalescing split kernel available (both built below in
                    // their own minimal programs), keeping it on the GPU wins
                    // 49-61% tg at depth on the X2-90 and 34-36% on the A8X.
                    // Opt out with GGML_OPENCL_FA_DK512_DECODE=0.
                    static const char * dk512_env = getenv("GGML_OPENCL_FA_DK512_DECODE");
                    if (dk512_env != NULL && dk512_env[0] == '0') {
                        return false;
                    }
                    // Only accept if a DV-split decode kernel actually built:
                    // the fallback q1 holds 2 KB/work-item of o_acc at DV=512
                    // and is slower than running these layers on the CPU.
                    static bool warned = false;
                    if (!ggml_opencl_fa512_built_or_warn(backend_ctx,
                            ggml_opencl_ensure_fa_f32_f16_vec_512(backend_ctx), warned, "f16 KV decode")) {
                        return false;
                    }
                } else {
                    // prefill, BM-tile in its own FA_PREFILL_ONLY program
                    static bool warned = false;
                    if (!ggml_opencl_fa512_built_or_warn(backend_ctx,
                            ggml_opencl_supports_fa_prefill_512(backend_ctx, op), warned,
                            "f16 KV prefill")) {
                        return false;
                    }
                }
            }
            return true;
        }
        default:
            return false;
    }
}

// Forward declaration - implementation appears later in the file.
static const char * ggml_backend_opencl_buffer_type_get_name(ggml_backend_buffer_type_t buffer_type);

static ggml_guid_t ggml_backend_opencl_guid() {
    static ggml_guid guid = { 0xde, 0xe0, 0x70, 0xa2, 0x73, 0x4e, 0x4d, 0xbc, 0xb0, 0xc7, 0x4f, 0xd4, 0x6d, 0x4e, 0x90, 0xfe };
    return &guid;
}

static ggml_backend_i ggml_backend_opencl_i = {
    /* .get_name                = */ ggml_backend_opencl_name,
    /* .free                    = */ ggml_backend_opencl_free,
    /* .set_tensor_async        = */ NULL,  /* ggml_backend_opencl_set_tensor_async */
    /* .get_tensor_async        = */ NULL,  /* ggml_backend_opencl_get_tensor_async */
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ NULL,  /* ggml_backend_opencl_cpy_tensor_async */
    /* .synchronize             = */ ggml_backend_opencl_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_opencl_graph_compute,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
    /* .graph_optimize          = */ NULL,
};

ggml_backend_t ggml_backend_opencl_init(void) {
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(ggml_backend_opencl_reg(), 0);
    ggml_backend_opencl_context *backend_ctx = ggml_cl_init(dev);
    backend_ctx->ref_count++;

    ggml_backend_t backend = new ggml_backend {
        /* .guid    = */ ggml_backend_opencl_guid(),
        /* .iface   = */ ggml_backend_opencl_i,
        /* .device  = */ dev,
        /* .context = */ backend_ctx
    };

    return backend;
}

bool ggml_backend_is_opencl(ggml_backend_t backend) {
    return backend && backend->iface.get_name == ggml_backend_opencl_name;
}

//
// buffer
//

static void ggml_backend_opencl_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_opencl_buffer_context * ctx = (ggml_backend_opencl_buffer_context *) buffer->context;
    delete ctx;
}

// The cl_mem behind a tensor (its first one, for a buffer holding several), or null when the
// tensor is not in an OpenCL buffer. Used by the recording fingerprint.
cl_mem ggml_cl_tensor_mem(const ggml_tensor * t) {
    const ggml_tensor * b = t->view_src ? t->view_src : t;
    ggml_backend_buffer_t buf = b->buffer;
    if (buf == nullptr || buf->iface.free_buffer != ggml_backend_opencl_buffer_free_buffer) {
        return nullptr;
    }
    const ggml_backend_opencl_buffer_context * ctx = (const ggml_backend_opencl_buffer_context *) buf->context;
    return ctx->buffer.empty() ? nullptr : ctx->buffer[0];
}

static void * ggml_backend_opencl_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_opencl_device_context * dev_ctx = (ggml_backend_opencl_device_context *) buffer->buft->device->context;
    return (void *) (uintptr_t) dev_ctx->alignment;
}

static enum ggml_status ggml_backend_opencl_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_opencl_buffer_context * ctx = (ggml_backend_opencl_buffer_context *) buffer->context;

    if (tensor->view_src != nullptr) {
        GGML_ASSERT(tensor->view_src->buffer->buft == buffer->buft);

        ggml_tensor_extra_cl * view_extra = (ggml_tensor_extra_cl *) tensor->view_src->extra;
        GGML_ASSERT(view_extra && "view_extra is nullptr?");

        // Reuse extra of the parent tensor. The offset of this view tensor
        // becomes `extra->offset + view_offs` and needs to be calculated when
        // it is used. This changes is needed because of the change to
        // ggml_alloc.c in https://github.com/ggml-org/llama.cpp/pull/7640.
        // `buffer` passed in here will always be `tensor->buffer`. It is OK
        // to allocate extras from the same buffer context for ordinary
        // intermediate tensors. But for views into kv cache tensors, doing so
        // would mess up the extras used by kv cache.
        // Before #7640, `buffer` is for intermediate tensors, which is always
        // different from that of kv cache tensors.
        //
        // NB: now extra->offset no longer accounts for view_offs.
        // NB: this should not apply to weight tensors (for end-to-end runs, but
        //     may apply for test-backend-ops).
        // FIXME: if any unexpected results are seen, double check the offset -
        // there could be other places that need fix.
        tensor->extra = view_extra;
    } else {
        {
            size_t offset = (char *) tensor->data - (char *) ggml_backend_opencl_buffer_get_base(buffer);

            ggml_tensor_extra_cl * extra = ctx->ggml_opencl_alloc_temp_tensor_extra();
            extra->offset = offset;
            extra->data_device = ctx->buffer[0];
            extra->actual_size = ggml_nbytes(tensor);

            tensor->extra = extra;
        }
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_opencl_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_opencl_device_context * dev_ctx = (ggml_backend_opencl_device_context *) buffer->buft->device->context;
    ggml_backend_opencl_context * backend_ctx = dev_ctx->backend_ctx;

    cl_command_queue queue = backend_ctx->queue;

    ggml_cl_flush_writes(backend_ctx);

    ggml_backend_opencl_buffer_context * ctx = (ggml_backend_opencl_buffer_context *) buffer->context;
    for (cl_mem buf : ctx->buffer) {
        CL_CHECK(clEnqueueFillBuffer(queue, buf, &value, sizeof(value), 0, buffer->size, 0, NULL, NULL));
    }
    CL_CHECK(clFinish(queue));
}

static void ggml_backend_opencl_buffer_reset(ggml_backend_buffer_t buffer) {
    ggml_backend_opencl_device_context * dev_ctx = (ggml_backend_opencl_device_context *) buffer->buft->device->context;
    ggml_cl_flush_writes(dev_ctx->backend_ctx);

    ggml_backend_opencl_buffer_context * ctx = (ggml_backend_opencl_buffer_context *) buffer->context;
    ctx->reset();
}

// the read blocks until the queue is done
static void ggml_backend_opencl_buffer_get_tensor_pinned(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_cl_pin_self pin(ggml_cl_pin_biggest);
    ggml_backend_opencl_buffer_get_tensor(buffer, tensor, data, offset, size);
}

static ggml_backend_buffer_i ggml_backend_opencl_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_opencl_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_opencl_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_opencl_buffer_init_tensor,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ ggml_backend_opencl_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_opencl_buffer_get_tensor_pinned,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_backend_opencl_buffer_clear,
    /* .reset           = */ ggml_backend_opencl_buffer_reset,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

//
// buffer type
//

static const char * ggml_backend_opencl_buffer_type_get_name(ggml_backend_buffer_type_t buffer_type) {
    return "OpenCL";

    GGML_UNUSED(buffer_type);
}

// Enable large-buffer mode ONLY when an allocation genuinely cannot fit under the device cap,
// and only while it is still safe to do so.
//
// GGML_OPENCL_ADRENO_USE_LARGE_BUFFER is a poor fit for the job it was given: it is a launch-time
// global that appends -qcom-enable-large-buffer to every program, widening address arithmetic and
// so costing registers and occupancy on every kernel -- while the thing it buys is step 3 of the
// 4-step retry ladder below, which only runs when ONE allocation exceeds the cap. Measured on
// X2-90 (2026-09-01, 5 models, prefill 512/1k/16k and decode to 16k): the retry never fired once,
// including gemma-4-26B at pp16384, and dropping the flag was worth +22% (gemma-26B) and +27%
// (Nemotron) at tg128 d16384. Paying that globally for a path that does not run is the wrong
// default, so decide it from the allocation in hand instead of from an env var set in advance.
//
// This runs BEFORE load_cl_kernels() in the same function, which is the only window where the
// decision is still free: see g_cl_programs_built for why it cannot be made later. An allocation
// that overflows the cap AFTER kernels exist still falls through to the ALLOC_HOST_PTR path,
// which warns and names the env var for a pre-armed re-run.
static void ggml_opencl_maybe_enable_large_buffer(ggml_backend_opencl_context * backend_ctx, size_t size) {
    if (backend_ctx->adreno_use_large_buffer) {
        return;  // already on, from the env or from an earlier allocation
    }
    if (size <= backend_ctx->max_alloc_size) {
        return;  // fits without it; the flag would be pure cost
    }
    if (!backend_ctx->adreno_has_large_buffer) {
        return;  // driver cannot do it at all
    }
    if (g_cl_programs_built != 0) {
        GGML_LOG_WARN("ggml_opencl: a %.2f MiB allocation exceeds the %.2f MiB device cap, but "
                      "%d program(s) are already built without -qcom-enable-large-buffer, so it "
                      "cannot be enabled now. Re-run with GGML_OPENCL_ADRENO_USE_LARGE_BUFFER=1 "
                      "to arm it from the start if this allocation fails.\n",
                      size / 1024.0 / 1024.0, backend_ctx->max_alloc_size / 1024.0 / 1024.0,
                      g_cl_programs_built);
        return;
    }
    // Advertising the extension is not the same as being able to build for it: the Adreno 850
    // (E17.51) reports cl_qcom_large_buffer and then rejects the option, which would fail EVERY
    // kernel build and take the process down.
    if (!ggml_opencl_compiler_accepts(backend_ctx, " -qcom-enable-large-buffer ")) {
        GGML_LOG_WARN("ggml_opencl: a %.2f MiB allocation exceeds the %.2f MiB device cap and this "
                      "driver advertises cl_qcom_large_buffer, but its compiler rejects "
                      "-qcom-enable-large-buffer; continuing without it.\n",
                      size / 1024.0 / 1024.0, backend_ctx->max_alloc_size / 1024.0 / 1024.0);
        return;
    }
    backend_ctx->adreno_use_large_buffer   = true;
    backend_ctx->adreno_large_buffer_requested = true;
    // Rebake the cached option string: it was baked at ggml_cl_init, before this was known, and
    // the lazy FA/cok builds read it directly.
    backend_ctx->kernel_compile_opts = ggml_opencl_make_compile_opts(backend_ctx);
    GGML_LOG_INFO("ggml_opencl: large buffer mode enabled automatically -- a %.2f MiB allocation "
                  "exceeds the %.2f MiB per-allocation cap. This widens address arithmetic in "
                  "every kernel and costs throughput; it is on because this model needs it, not "
                  "by default.\n",
                  size / 1024.0 / 1024.0, backend_ctx->max_alloc_size / 1024.0 / 1024.0);
}

static ggml_backend_buffer_t ggml_backend_opencl_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buffer_type, size_t size) {
    ggml_backend_opencl_context *backend_ctx = ggml_cl_init(buffer_type->device);
    // Must precede load_cl_kernels(): the large-buffer compile option cannot be retrofitted.
    ggml_opencl_maybe_enable_large_buffer(backend_ctx, size);

    load_cl_kernels(backend_ctx);

    // clCreateBuffer returns -61 for size 0
    size = std::max(size, (size_t)1);

    cl_int err;
    cl_mem mem = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE, size, NULL, &err);
    // On Adreno X1-85 the device pool intermittently fails at hundreds of MB
    // once the heap fragments (e.g. graph-allocator compute-buffer reserve
    // after model load). Four-step retry:
    //   1. normal alloc (fast path)
    //   2. clFinish + retry (drains in-flight allocs)
    //   3. cl_qcom_large_buffer (X2-class driver only, OpenCL 3.0 only)
    //   4. ALLOC_HOST_PTR (host-pinned pool) - last-resort fallback. This
    //      buffer backs compute scratch read/written by every kernel in the
    //      graph, so kernel accesses fall to host memory and runtime perf
    //      degrades meaningfully. Better than failing to load, but the user
    //      should see the warning and consider -ngl reduction.
    if (err != CL_SUCCESS) {
        clFinish(backend_ctx->queue);
        mem = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE, size, NULL, &err);
    }
#if GGML_OPENCL_TARGET_VERSION >= 300
    if (err != CL_SUCCESS && backend_ctx->adreno_use_large_buffer && backend_ctx->create_buffer_with_properties) {
        cl_mem_properties props[] = { 0x41A6 /* CL_LARGE_BUFFER_QCOM */, 1, 0 };
        mem = backend_ctx->create_buffer_with_properties(backend_ctx->context, props, CL_MEM_READ_WRITE, size, NULL, &err);
        // Say so the first time it actually fires. Enabling the extension costs throughput
        // on every kernel -- it puts -qcom-enable-large-buffer on every program, which
        // widens address arithmetic -- while this retry only runs when a single allocation
        // exceeds the device cap. Without this line there is no way to tell a run that
        // needed the extension from one that paid for it and never used it.
        if (err == CL_SUCCESS && !backend_ctx->adreno_large_buffer_used) {
            backend_ctx->adreno_large_buffer_used = true;
            GGML_LOG_INFO("%s: %.2f MiB allocated via cl_qcom_large_buffer -- the "
                          "extension is doing real work in this run.\n",
                          __func__, size / 1024.0 / 1024.0);
        }
    }
#endif
    if (err != CL_SUCCESS) {
        mem = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR,
                             size, NULL, &err);
        if (err == CL_SUCCESS) {
            GGML_LOG_WARN("%s: %.2f MiB allocated via CL_MEM_ALLOC_HOST_PTR fallback - "
                          "device pool exhausted; runtime perf will be degraded. "
                          "Consider lowering -ngl or context size.\n",
                          __func__, size / 1024.0 / 1024.0);
            // This is the one situation that justifies paying the large-buffer codegen
            // tax, and it is exactly where the user cannot guess it: the run does not
            // fail, it silently moves the graph's compute scratch to host memory. Name
            // the knob here rather than leaving "required for large models" as folklore.
            if (backend_ctx->adreno_has_large_buffer && !backend_ctx->adreno_use_large_buffer) {
                GGML_LOG_WARN("%s: this device supports cl_qcom_large_buffer; setting "
                              "GGML_OPENCL_ADRENO_USE_LARGE_BUFFER=1 would keep this "
                              "allocation on the device. It is not free -- it adds "
                              "-qcom-enable-large-buffer to every kernel and costs a few "
                              "percent of throughput -- so set it only when this warning "
                              "appears.\n", __func__);
            }
        }
    }

    if (err != CL_SUCCESS) {
        GGML_LOG_ERROR("%s: failed to allocate %.2f MiB (err=%d). On Adreno X1-class "
                       "drivers a per-context cap around 6 GB has been observed even when "
                       "more global memory is reported free; reduce -ngl, lower -c / -ub, "
                       "or use quantized KV cache (-ctk q8_0 -ctv q8_0).\n",
                       __func__, size / 1024.0 / 1024.0, err);
        return nullptr;
    }

    ggml_backend_opencl_buffer_context * ctx = new ggml_backend_opencl_buffer_context(mem);

    return ggml_backend_buffer_init(buffer_type, ggml_backend_opencl_buffer_interface, ctx, size);
}

static size_t ggml_backend_opencl_buffer_type_get_alignment(ggml_backend_buffer_type_t buffer_type) {
    ggml_backend_opencl_device_context * dev_ctx = (ggml_backend_opencl_device_context *) buffer_type->device->context;
    return dev_ctx->alignment;
}

static size_t ggml_backend_opencl_buffer_type_get_max_size(ggml_backend_buffer_type_t buffer_type) {
    ggml_backend_opencl_device_context * dev_ctx = (ggml_backend_opencl_device_context *) buffer_type->device->context;
    return dev_ctx->max_alloc_size;
}

static bool ggml_backend_opencl_buffer_type_supports_backend(ggml_backend_buffer_type_t buft, ggml_backend_t backend) {
    return ggml_backend_is_opencl(backend);

    UNUSED(buft);
}

static size_t ggml_backend_opencl_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    size_t size = ggml_nbytes(tensor);
#ifdef GGML_OPENCL_SOA_Q
    // set_tensor carves quantized weights into per-component subbuffers (d/q,
    // ql/qh/s/d, ...) whose origins are each rounded up to the device base
    // alignment. When a component's size is not a multiple of the alignment
    // (e.g. q6_K [1536,49155]: size_s = 49155*96 leaves a 96-byte gap at 128-byte
    // alignment), the aligned carve extends past ggml_nbytes and the last
    // subbuffer would overlap the next tensor in the pool. Reserve the worst-case
    // carve slack: at most 5 components (q5_K), i.e. 4 aligned gaps.
    if (ggml_is_quantized(tensor->type)) {
        ggml_backend_opencl_device_context * dev_ctx = (ggml_backend_opencl_device_context *) buft->device->context;
        size += 4 * dev_ctx->alignment;
    }
#endif // GGML_OPENCL_SOA_Q
    return size;
}

static ggml_backend_buffer_type_i ggml_backend_opencl_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_opencl_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_opencl_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_opencl_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_opencl_buffer_type_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_opencl_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
};

//
// backend device
//

static const char * ggml_backend_opencl_device_get_name(ggml_backend_dev_t dev) {
    return "GPUOpenCL";

    GGML_UNUSED(dev);
}

static const char * ggml_backend_opencl_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_opencl_device_context *dev_ctx = (ggml_backend_opencl_device_context *) dev->context;
    return dev_ctx->device_description.c_str();
}

static void ggml_backend_opencl_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_opencl_device_context * dev_ctx = (ggml_backend_opencl_device_context *) dev->context;

    static const size_t opencl_extra_margin = 1024ull*1024ull*1024ull;

    // OpenCL does not provide reliable currently-free device memory.
    // Use total/global memory as a best-effort upper bound.
    // Improved safety: Reduce by a 1GiB extra margin for common --fit
    *total = dev_ctx->global_mem_size;
    *free  = *total > opencl_extra_margin ? *total - opencl_extra_margin : 0;
}

static enum ggml_backend_dev_type ggml_backend_opencl_device_get_type(ggml_backend_dev_t dev) {
    return GGML_BACKEND_DEVICE_TYPE_GPU;

    GGML_UNUSED(dev);
}

static void ggml_backend_opencl_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_opencl_device_get_name(dev);
    props->description = ggml_backend_opencl_device_get_description(dev);
    props->type        = ggml_backend_opencl_device_get_type(dev);
    ggml_backend_opencl_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = ggml_backend_dev_caps {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ false,
        /* .mmap_support          = */ false,
        /* .fast_async_host_input = */ false,
    };
}

static ggml_backend_t ggml_backend_opencl_device_init(ggml_backend_dev_t dev, const char * params) {
    ggml_backend_opencl_context * backend_ctx = ggml_cl_init(dev);
    // Getting a new reference to the backend, increase ref_count
    backend_ctx->ref_count++;

    ggml_backend_t backend = new ggml_backend {
        /* .guid      = */ ggml_backend_opencl_guid(),
        /* .interface = */ ggml_backend_opencl_i,
        /* .device    = */ dev,
        /* .context   = */ backend_ctx,
    };

    ggml_backend_opencl_device_context * dev_ctx = (ggml_backend_opencl_device_context *) dev->context;
    ggml_opencl_print_backend_info(dev_ctx);
    return backend;

    GGML_UNUSED(params);
}

static ggml_backend_buffer_type_t ggml_backend_opencl_device_get_buffer_type(ggml_backend_dev_t dev) {
    auto * dev_ctx = static_cast<ggml_backend_opencl_device_context *>(dev->context);

    dev_ctx->buffer_type = ggml_backend_buffer_type{
        /* .iface   = */ ggml_backend_opencl_buffer_type_interface,
        /* .device  = */ dev,
        /* .context = */ nullptr,
    };

    return &dev_ctx->buffer_type;
}

static ggml_backend_buffer_t ggml_backend_opencl_device_buffer_from_ptr(ggml_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    GGML_UNUSED(dev);
    GGML_UNUSED(ptr);
    GGML_UNUSED(size);
    GGML_UNUSED(max_tensor_size);
    return nullptr;
}

static bool ggml_backend_opencl_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    ggml_cl_init(dev);
    return ggml_opencl_supports_op(dev, op);
}

static bool ggml_backend_opencl_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    // Check 'dev' and 'buffer_type' are not objects belonging to this backend.
    if (dev->iface.get_name != ggml_backend_opencl_device_get_name ||
        buft->iface.get_name != ggml_backend_opencl_buffer_type_get_name) {
        return false;
    }

    // Check cl_context is the same. clEnqueue* commands may not use
    // buffers from another cl_context.
    ggml_backend_opencl_context * backend_ctx0 = ggml_cl_init(dev);
    ggml_backend_opencl_context * backend_ctx1 = ggml_cl_init(buft->device);
    return backend_ctx0->context == backend_ctx1->context;
}

struct ggml_backend_device_i ggml_backend_opencl_device_i = {
    /* .get_name             = */ ggml_backend_opencl_device_get_name,
    /* .get_description      = */ ggml_backend_opencl_device_get_description,
    /* .get_memory           = */ ggml_backend_opencl_device_get_memory,
    /* .get_type             = */ ggml_backend_opencl_device_get_type,
    /* .get_props            = */ ggml_backend_opencl_device_get_props,
    /* .init_backend         = */ ggml_backend_opencl_device_init,
    /* .get_buffer_type      = */ ggml_backend_opencl_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ ggml_backend_opencl_device_buffer_from_ptr,
    /* .supports_op          = */ ggml_backend_opencl_device_supports_op,
    /* .supports_buft        = */ ggml_backend_opencl_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

// Backend registry

static const char * ggml_backend_opencl_reg_get_name(ggml_backend_reg_t reg) {
    return "OpenCL";

    GGML_UNUSED(reg);
}

static size_t ggml_backend_opencl_reg_device_count(ggml_backend_reg_t reg) {
    return g_ggml_backend_opencl_devices.size();

    GGML_UNUSED(reg);
}

static ggml_backend_dev_t ggml_backend_opencl_reg_device_get(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(index < ggml_backend_opencl_reg_device_count(reg));

    return &g_ggml_backend_opencl_devices[index];

    GGML_UNUSED(reg);
    GGML_UNUSED(index);
}

static struct ggml_backend_reg_i ggml_backend_opencl_reg_i = {
    /* .get_name         = */ ggml_backend_opencl_reg_get_name,
    /* .device_count     = */ ggml_backend_opencl_reg_device_count,
    /* .device_get       = */ ggml_backend_opencl_reg_device_get,
    /* .get_proc_address = */ NULL,
};

ggml_backend_reg_t ggml_backend_opencl_reg(void) {
    static std::mutex mutex;
    static ggml_backend_reg reg;
    static bool initialized = false;
    std::lock_guard<std::mutex> lock(mutex);

    if (initialized) {
        return &reg;
    }
    initialized = true;

    g_ggml_backend_opencl_devices = ggml_opencl_probe_devices(&reg);

    reg = ggml_backend_reg{
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_opencl_reg_i,
        /* .context     = */ NULL,
    };

    return &reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_opencl_reg)

//------------------------------------------------------------------------------
// Debugging utils
//------------------------------------------------------------------------------
#if 0
#define QK4_0 32
typedef struct {
    ggml_fp16_t d;          // delta
    uint8_t qs[QK4_0 / 2];  // nibbles / quants
} block_q4_0;
static_assert(sizeof(block_q4_0) == sizeof(ggml_fp16_t) + QK4_0 / 2,
    "wrong q4_0 block size/padding");

#define QK_MXFP4 32

#include <math.h>
#ifdef __cplusplus
#include "half.hpp"
#endif

static void dump_tensor(ggml_backend_t backend, const struct ggml_tensor * tensor) {
    void * buf = malloc(ggml_nbytes(tensor));

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;
    cl_command_queue queue = backend_ctx->queue;
#ifdef GGML_OPENCL_SOA_Q
    void * buf_q;
    void * buf_d;
#endif

    // Make sure everything is done.
    CL_CHECK(clFinish(queue));

#ifdef GGML_OPENCL_SOA_Q
    if (tensor->type == GGML_TYPE_Q4_0) {
        ggml_tensor_extra_cl_q4_0 * extra = (ggml_tensor_extra_cl_q4_0 *) tensor->extra;
        GGML_ASSERT(extra);

        size_t size_q = ggml_nelements(tensor)/QK4_0 * QK4_0/2;
        size_t size_d = ggml_nelements(tensor)/QK4_0 * sizeof(ggml_fp16_t);
        GGML_ASSERT(size_q + size_d == ggml_nbytes(tensor));
        buf_q = malloc(size_q);
        buf_d = malloc(size_d);

        CL_CHECK(clEnqueueReadBuffer(queue, extra->q, CL_TRUE, 0, size_q, buf_q, 0, NULL, NULL));
        CL_CHECK(clEnqueueReadBuffer(queue, extra->d, CL_TRUE, 0, size_d, buf_d, 0, NULL, NULL));
        CL_CHECK(clFinish(queue));
    } else if (tensor->type == GGML_TYPE_MXFP4) {
        ggml_tensor_extra_cl_mxfp4 * extra = (ggml_tensor_extra_cl_mxfp4 *) tensor->extra;
        GGML_ASSERT(extra);

        size_t size_q = ggml_nelements(tensor)/QK_MXFP4 * QK_MXFP4/2;
        size_t size_e = ggml_nelements(tensor)/QK_MXFP4 * sizeof(char);
        GGML_ASSERT(size_q + size_e == ggml_nbytes(tensor));
        buf_q = malloc(size_q);
        buf_d = malloc(size_e);

        CL_CHECK(clEnqueueReadBuffer(queue, extra->q, CL_TRUE, 0, size_q, buf_q, 0, NULL, NULL));
        CL_CHECK(clEnqueueReadBuffer(queue, extra->e, CL_TRUE, 0, size_e, buf_d, 0, NULL, NULL));
        CL_CHECK(clFinish(queue));
    } else {
        // Read out the tensor from GPU memory.
        ggml_tensor_extra_cl * extra = (ggml_tensor_extra_cl *) tensor->extra;
        GGML_ASSERT(extra);

        CL_CHECK(clEnqueueReadBuffer(queue, extra->data_device, CL_TRUE,
        extra->offset, ggml_nbytes(tensor), buf, 0, NULL, NULL));
        CL_CHECK(clFinish(queue));
    }
#else
    // Read out the tensor from GPU memory.
    ggml_tensor_extra_cl * extra = (ggml_tensor_extra_cl *) tensor->extra;
    GGML_ASSERT(extra);

    CL_CHECK(clEnqueueReadBuffer(queue, extra->data_device, CL_TRUE,
        extra->offset, ggml_nbytes(tensor), buf, 0, NULL, NULL));
    CL_CHECK(clFinish(queue));
#endif // GGML_OPENCL_SOA_Q

    // Open file and dump.
    char fname[512];
    snprintf(fname, sizeof(fname), "./tensor-dumps/%s.txt", tensor->name);
    FILE * f = fopen(fname, "w");
    if (!f) {
        printf("Failed to open %s\n", fname);
        return;
    }

    if (tensor->type == GGML_TYPE_F32) {
        float * data = (float *) buf;
        for (int i = 0; i < ggml_nelements(tensor); ++i) {
            if (isnan(data[i])) {
                printf("NaN found: %s\n", tensor->name);
                break;
            }
            fprintf(f, "%f\n", data[i]);
        }
    } else if (tensor->type == GGML_TYPE_I32) {
        int * data = (int *) buf;
        for (int i = 0; i < ggml_nelements(tensor); ++i) {
            if (isnan(data[i])) {
                printf("NaN found: %s\n", tensor->name);
                break;
            }
            fprintf(f, "%d\n", data[i]);
        }
    } else if (tensor->type == GGML_TYPE_F16) {
#ifdef __cplusplus
        half_float::half * data = (half_float::half *) buf;
        for (int i = 0; i < ggml_nelements(tensor); ++i) {
            if (std::isnan(data[i])) {
                printf("NaN found: %s\n", tensor->name);
                break;
            }
            fprintf(f, "%f\n", float(data[i]));
        }
#endif
    } else if (tensor->type == GGML_TYPE_Q4_0) {
#ifdef GGML_OPENCL_SOA_Q
        ggml_fp16_t * data_d = (ggml_fp16_t *)buf_d;
        unsigned char * data_q = (unsigned char *)buf_q;

        for (int i = 0; i < ggml_nelements(tensor)/QK4_0; ++i) {
            fprintf(f, "%04x, ", data_d[i]);
            for (int k = 0; k < QK4_0/2; ++k) {
                fprintf(f, "%02x, ", data_q[k]);
            }
            fprintf(f, "\n");
            data_q += QK4_0/2;
        }
        free(buf_d);
        free(buf_q);
#else
        block_q4_0 * data = (block_q4_0 *) buf;
        for (int i = 0; i < ggml_nelements(tensor)/QK4_0; ++i) {
            fprintf(f, "%04x, ", data[i].d);
            for (int k = 0; k < QK4_0/2; ++k) {
                fprintf(f, "%02x, ", data[i].qs[k]);
            }
            fprintf(f, "\n");
        }
#endif // GGML_OPENCL_SOA_Q
    }
    free(buf);
    fflush(f);
    fclose(f);
}
#else
#define dump_tensor(tensor)
#endif

//------------------------------------------------------------------------------
// Ops
//------------------------------------------------------------------------------

static bool ggml_cl_can_mul_mat(const struct ggml_tensor * src0, const struct ggml_tensor * src1, struct ggml_tensor * dst) {
    const int64_t ne10 = src1->ne[0];

    const int64_t ne0 = dst->ne[0];
    const int64_t ne1 = dst->ne[1];

    // TODO: find the optimal values for these
    return (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || ggml_is_quantized(src0->type)) &&
            src1->type == GGML_TYPE_F32 &&
             dst->type == GGML_TYPE_F32 &&
            (ne0 >= 32 && ne1 >= 32 && ne10 >= 32);
}

//------------------------------------------------------------------------------
// Op offloading
//------------------------------------------------------------------------------

typedef void (*ggml_cl_func_t)(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

bool ggml_cl_compute_forward(ggml_backend_t backend, struct ggml_tensor * tensor) {
    ggml_cl_func_t func = nullptr;

    ggml_tensor * src0 = tensor->src[0];
    ggml_tensor * src1 = tensor->src[1];

    const bool any_on_device = tensor->extra
        || (src0 != nullptr && src0->extra)
        || (src1 != nullptr && src1->extra);

    switch (tensor->op) {
        case GGML_OP_GET_ROWS:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_get_rows;
            break;
        case GGML_OP_SET_ROWS:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_set_rows;
            break;
        case GGML_OP_CPY:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_cpy;
            break;
        case GGML_OP_SET:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_set;
            break;
        case GGML_OP_DUP:
        case GGML_OP_CONT:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_dup;
            break;
        case GGML_OP_ADD:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_add;
            break;
        case GGML_OP_ADD_ID:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_add_id;
            break;
        case GGML_OP_MUL:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_mul;
            break;
        case GGML_OP_DIV:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_div;
            break;
        case GGML_OP_SUB:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_sub;
            break;
        case GGML_OP_LOG:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_log;
            break;
        case GGML_OP_SIN:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_sin;
            break;
        case GGML_OP_COS:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_cos;
            break;
        case GGML_OP_SQR:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_sqr;
            break;
        case GGML_OP_SQRT:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_sqrt;
            break;
        case GGML_OP_MEAN:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_mean;
            break;
        case GGML_OP_LEAKY_RELU:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_relu;
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(tensor)) {
                case GGML_UNARY_OP_GELU:
                    if (!any_on_device) {
                        return false;
                    }
                    // f16 and non-contiguous inputs take the unary_ext kernels
                    func = tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor->src[0]) ? ggml_cl_gelu : ggml_cl_gelu_ext;
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    if (!any_on_device) {
                        return false;
                    }
                    func = tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor->src[0]) ? ggml_cl_gelu_erf : ggml_cl_gelu_erf_ext;
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    if (!any_on_device) {
                        return false;
                    }
                    func = tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor->src[0]) ? ggml_cl_gelu_quick : ggml_cl_gelu_quick_ext;
                    break;
                case GGML_UNARY_OP_SILU:
                    if (!any_on_device) {
                        return false;
                    }
                    func = ggml_cl_silu;
                    break;
                case GGML_UNARY_OP_RELU:
                    if (!any_on_device) {
                        return false;
                    }
                    func = tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor->src[0]) ? ggml_cl_relu : ggml_cl_relu_ext;
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    if (!any_on_device) {
                        return false;
                    }
                    func = ggml_cl_sigmoid;
                    break;
                case GGML_UNARY_OP_TANH:
                    if (!any_on_device) {
                        return false;
                    }
                    func = ggml_cl_tanh;
                    break;
                case GGML_UNARY_OP_NEG:
                    if (!any_on_device) {
                        return false;
                    }
                    func = ggml_cl_neg;
                    break;
                case GGML_UNARY_OP_EXP:
                    if (!any_on_device) {
                        return false;
                    }
                    func = ggml_cl_exp;
                    break;
                case GGML_UNARY_OP_EXPM1:
                    if (!any_on_device) {
                        return false;
                    }
                    func = ggml_cl_expm1;
                    break;
                case GGML_UNARY_OP_ABS:
                    if (!any_on_device) {
                        return false;
                    }
                    func = ggml_cl_abs;
                    break;
                case GGML_UNARY_OP_SGN:
                    if (!any_on_device) { return false; }
                    func = ggml_cl_sgn;
                    break;
                case GGML_UNARY_OP_STEP:
                    if (!any_on_device) { return false; }
                    func = ggml_cl_step;
                    break;
                case GGML_UNARY_OP_ELU:
                    if (!any_on_device) { return false; }
                    func = ggml_cl_elu;
                    break;
                case GGML_UNARY_OP_XIELU:
                    if (!any_on_device) { return false; }
                    func = ggml_cl_xielu;
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    if (!any_on_device) { return false; }
                    func = ggml_cl_hardswish;
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    if (!any_on_device) { return false; }
                    func = ggml_cl_hardsigmoid;
                    break;
                case GGML_UNARY_OP_FLOOR:
                    if (!any_on_device) { return false; }
                    func = ggml_cl_floor;
                    break;
                case GGML_UNARY_OP_CEIL:
                    if (!any_on_device) { return false; }
                    func = ggml_cl_ceil;
                    break;
                case GGML_UNARY_OP_ROUND:
                    if (!any_on_device) { return false; }
                    func = ggml_cl_round;
                    break;
                case GGML_UNARY_OP_TRUNC:
                    if (!any_on_device) { return false; }
                    func = ggml_cl_trunc;
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    if (!any_on_device) {
                        return false;
                    }
                    func = ggml_cl_softplus;
                    break;
                default:
                    return false;
            } break;
        case GGML_OP_GLU:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_glu;
            break;
        case GGML_OP_TRI:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_tri;
            break;
        case GGML_OP_FILL:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_fill;
            break;
        case GGML_OP_CLAMP:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_clamp;
            break;
        case GGML_OP_NORM:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_norm;
            break;
        case GGML_OP_RMS_NORM:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_rms_norm;
            break;
        case GGML_OP_L2_NORM:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_l2_norm;
            break;
        case GGML_OP_GROUP_NORM:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_group_norm;
            break;
        case GGML_OP_REPEAT:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_repeat;
            break;
        case GGML_OP_PAD_REFLECT_1D: {
            const auto * ctx = static_cast<const ggml_backend_opencl_context *>(backend->context);
            if (!any_on_device || !ctx->pad.kernel_pad_reflect_1d) {
                return false;
            }
            ggml_cl_pad_reflect_1d(backend, tensor->src[0], tensor);
            return true;
        }
        case GGML_OP_PAD:
            if (!any_on_device) {
                return false;
            }
            ggml_cl_pad(backend, tensor->src[0], tensor);
            return true;
        case GGML_OP_UPSCALE:
            if (!any_on_device) {
                return false;
            }
            ggml_cl_upscale(backend, tensor->src[0], tensor);
            return true;
        case GGML_OP_CONV_2D:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_conv_2d;
            break;
        case GGML_OP_CONV_2D_DW:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_conv2_dw;
            break;
        case GGML_OP_CONV_3D:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_conv_3d;
            break;
        case GGML_OP_SSM_CONV:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_ssm_conv;
            break;
        case GGML_OP_SSM_SCAN:
            if (!any_on_device) {
                return false;
            }
            // SSM_SCAN has 7 source tensors, so it cannot use the standard
            // (src0, src1, dst) func signature. Dispatch directly and return.
            ggml_cl_ssm_scan(backend, tensor);
            return true;
        case GGML_OP_GATED_DELTA_NET:
            if (!any_on_device) {
                return false;
            }
            // GDN has 6 source tensors, so it cannot use the standard
            // (src0, src1, dst) func signature. Dispatch directly and return.
            ggml_cl_gated_delta_net(backend, tensor);
            return true;
        case GGML_OP_CONCAT:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_concat;
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            if (!any_on_device) {
                return false;
            }
            ggml_cl_timestep_embedding(backend, tensor->src[0], tensor);
            return true;
        case GGML_OP_MUL_MAT:
            if (!any_on_device && !ggml_cl_can_mul_mat(tensor->src[0], tensor->src[1], tensor)) {
                return false;
            }
            func = ggml_cl_mul_mat_ext;
            break;
        case GGML_OP_MUL_MAT_ID:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_mul_mat_ext;
            break;
        case GGML_OP_SCALE:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_scale;
            break;
        case GGML_OP_ARANGE:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_arange;
            break;
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_nop;
            break;
        case GGML_OP_DIAG:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_diag;
            break;
        case GGML_OP_SOFT_MAX:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_soft_max;
            break;
        case GGML_OP_ROPE:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_rope;
            break;
        case GGML_OP_SOLVE_TRI:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_solve_tri;
            break;
        case GGML_OP_IM2COL:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_im2col;
            break;
        case GGML_OP_IM2COL_3D:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_im2col_3d;
            break;
        case GGML_OP_COL2IM_1D:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_col2im_1d;
            break;
        case GGML_OP_POOL_1D:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_pool_1d;
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_conv_transpose_1d;
            break;
        case GGML_OP_POOL_2D:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_pool_2d;
            break;
        case GGML_OP_ROLL:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_roll;
            break;
        case GGML_OP_ARGMAX:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_argmax;
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            func = ggml_cl_lightning_indexer;
            break;
        case GGML_OP_TOP_K_MASK:
            func = ggml_cl_top_k_mask;
            break;
        case GGML_OP_ARGSORT:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_argsort;
            break;
        case GGML_OP_TOP_K:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_top_k;
            break;
        case GGML_OP_SUM_ROWS:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_sum_rows;
            break;
        case GGML_OP_SUM:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_sum;
            break;
        case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_DSV4_HC_POST:
            func = ggml_cl_dsv4_hc;
            break;
        case GGML_OP_CUMSUM:
            if (!any_on_device) {
                return false;
            }
            func = ggml_cl_cumsum;
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            if (!any_on_device) {
                return false;
            }
            ggml_cl_flash_attn(backend, tensor->src[0], tensor->src[1], tensor);
            return true;
        default:
            return false;
    }

    func(backend, tensor->src[0], tensor->src[1], tensor);
    return true;
}
