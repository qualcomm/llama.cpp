#include "cl-common.h"
#include "ops.h"

std::string read_file(const std::string &path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return "";
    }
    std::string text;
    ifs.seekg(0, std::ios::end);
    text.resize(ifs.tellg());
    ifs.seekg(0, std::ios::beg);
    ifs.read(&text[0], text.size());
    return text;
}

// fatal=false returns NULL on compile failure instead of aborting; used for
// optional FA variants that may exhaust the Adreno compiler at large DK.
// bin_size>0 loads a precompiled program binary instead of compiling source.
// retry_queue (optional): when the shader compiler returns a *transient*
// resource error (CL_OUT_OF_HOST_MEMORY / CL_OUT_OF_RESOURCES) — seen on the big
// DK>=256/512 FA programs when host memory is momentarily pressured — clFinish the
// queue to drain in-flight ops holding driver host-heap, then rebuild. Mirrors the
// proven set_tensor/alloc clFinish-retry pattern. Real source errors (e.g.
// CL_BUILD_PROGRAM_FAILURE) are NOT retried. nullptr → no retry (legacy behavior).
// On-disk program-binary cache (opt-in via GGML_OPENCL_KERNEL_CACHE_DIR).
// File-static so it transparently covers BOTH the eager load_cl_kernels path
// and the lazy FA build_program_from_source_ex path without threading state
// through every caller. Set once at backend init.
cl_program_cache_state g_cl_program_cache;

int ggml_cl_env_int(const char * name, int fallback) {
    const char * v = getenv(name);
    if (!v || !*v) {
        return fallback;
    }
    return atoi(v);
}

// Pre-KHR Adreno compilers (E031.38-class, 2021 -- e.g. the Adreno 660's
// E031.38.01.05) mis-lower the subgroup *arithmetic* builtins. Symptom is either a
// null deref inside the shader compiler
// (QGPUPeepholeOptimizer::lowerPseudoSubgroupArithOp -> ...WithAdvSubgroupFeature ->
// SplitMBBAt, SIGSEGV killing the host process) or a spurious CL_OUT_OF_HOST_MEMORY
// from clBuildProgram. Those devices advertise cl_khr_subgroups but report
// cl_max_subgroups_qcom=0, i.e. the arithmetic builtins are not really implemented.
// Shuffles lower fine, so redefine the reductions as a shuffle-xor butterfly.
// Prepended to every program's source so all 49 kernel files are covered at once.
static const char * GGML_CL_SG_ARITH_COMPAT_PREAMBLE = R"CLC(
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_qcom_subgroup_shuffle : enable
#define GGML_CL_SG_XOR_F(v, m) qcom_sub_group_shuffle_xor((v), (m), CLK_SUB_GROUP_SHUFFLE_WIDTH_WAVE_SIZE_QCOM, 0.0f)
// Width is the whole wave, so the butterfly depth must follow the actual subgroup
// size (64 for qcom_reqd_sub_group_size("half"), 128 for "full").
static inline float ggml_cl_sg_reduce_add_f32(float v) {
    for (uint m = 1u; m < (uint)get_max_sub_group_size(); m <<= 1) { v += GGML_CL_SG_XOR_F(v, m); }
    return v;
}
static inline float ggml_cl_sg_reduce_max_f32(float v) {
    for (uint m = 1u; m < (uint)get_max_sub_group_size(); m <<= 1) { v = fmax(v, GGML_CL_SG_XOR_F(v, m)); }
    return v;
}
static inline float ggml_cl_sg_reduce_min_f32(float v) {
    for (uint m = 1u; m < (uint)get_max_sub_group_size(); m <<= 1) { v = fmin(v, GGML_CL_SG_XOR_F(v, m)); }
    return v;
}
#define sub_group_reduce_add(v) ggml_cl_sg_reduce_add_f32(v)
#define sub_group_reduce_max(v) ggml_cl_sg_reduce_max_f32(v)
#define sub_group_reduce_min(v) ggml_cl_sg_reduce_min_f32(v)
// The scans are mis-lowered the same way (cumsum.cl). shuffle_up hands out
// default_value to lanes whose source is out of range, which is exactly the
// shift-in-zero a Hillis-Steele scan wants.
#define GGML_CL_SG_UP_F(v, o) qcom_sub_group_shuffle_up((v), (o), CLK_SUB_GROUP_SHUFFLE_WIDTH_WAVE_SIZE_QCOM, 0.0f)
static inline float ggml_cl_sg_scan_incl_add_f32(float v) {
    for (uint o = 1u; o < (uint)get_max_sub_group_size(); o <<= 1) { v += GGML_CL_SG_UP_F(v, o); }
    return v;
}
static inline float ggml_cl_sg_scan_excl_add_f32(float v) {
    return GGML_CL_SG_UP_F(ggml_cl_sg_scan_incl_add_f32(v), 1u);
}
#define sub_group_scan_inclusive_add(v) ggml_cl_sg_scan_incl_add_f32(v)
#define sub_group_scan_exclusive_add(v) ggml_cl_sg_scan_excl_add_f32(v)
)CLC";

static bool ggml_cl_want_sg_arith_compat() {
    return g_cl_sg_arith_compat;
}

cl_program build_program_from_source_ex(cl_context ctx, cl_device_id dev, const char* program_buffer, const std::string &compile_opts, bool fatal, const char *tag, size_t bin_size, cl_command_queue retry_queue, cl_int *build_err) {
    if (build_err) { *build_err = CL_SUCCESS; }
    g_cl_programs_built++;
    // Substitute the mis-lowered subgroup arithmetic builtins before anything else
    // looks at the source: the program cache below keys on it, so the key has to
    // describe what actually gets compiled. Precompiled-binary loads (bin_size>0)
    // are not source and must not be prepended to.
    std::string patched_src;
    if (bin_size == 0 && ggml_cl_want_sg_arith_compat()) {
        patched_src.reserve(strlen(program_buffer) + 2048);
        patched_src.append(GGML_CL_SG_ARITH_COMPAT_PREAMBLE);
        patched_src.append(program_buffer);
        program_buffer = patched_src.c_str();
    }
    // Source compiles only (bin_size==0). Precompiled-binary loads (ILA) have
    // their own path and are not source-cached. A cache hit returns a fully
    // built program and skips the online compiler entirely — which is exactly
    // what saves the big DK>=256 FA programs on repeat runs (they only reach
    // this cache once they're small enough to compile the first time).
    if (bin_size == 0) {
        cl_program p_cached = cl_program_cache_try_load(g_cl_program_cache, ctx, dev, program_buffer, compile_opts);
        if (p_cached != nullptr) {
            if (tag) GGML_LOG_INFO("ggml_opencl: loaded %s from program cache\n", tag);
            return p_cached;
        }
    }
    if (tag) GGML_LOG_INFO("ggml_opencl: compiling %s\n", tag);
    cl_program p;
    char *program_log;
    size_t program_size;
    size_t log_size;
    int err;

    const int max_attempts = retry_queue ? 3 : 1;
    for (int attempt = 0; attempt < max_attempts; ++attempt) {
        if (bin_size == 0) {
            program_size = strlen(program_buffer);
            p = clCreateProgramWithSource(ctx, 1, (const char**)&program_buffer, &program_size, &err);
            if(err < 0) {
                if (build_err) { *build_err = err; }
                GGML_LOG_ERROR("OpenCL error creating program");
                if (fatal) exit(1);
                return NULL;
            }
        } else {
            p = clCreateProgramWithBinary(ctx, 1, &dev, &bin_size, (const unsigned char**)&program_buffer, NULL, &err);
            if(err < 0) {
                if (build_err) { *build_err = err; }
                GGML_LOG_ERROR("OpenCL error creating program from binary");
                if (fatal) exit(1);
                return NULL;
            }
        }

        err = clBuildProgram(p, 0, NULL, compile_opts.c_str(), NULL, NULL);
        if (err == CL_SUCCESS) {
            if (bin_size == 0) {
                cl_program_cache_try_save(g_cl_program_cache, p, dev, program_buffer, compile_opts);
            }
            return p;
        }

        const bool transient = (err == CL_OUT_OF_HOST_MEMORY || err == CL_OUT_OF_RESOURCES);
        if (retry_queue && transient && attempt + 1 < max_attempts) {
            clReleaseProgram(p);
            GGML_LOG_WARN("ggml_opencl: transient compile failure (err=%d)%s%s — clFinish + retry (%d/%d)\n",
                err, tag ? " building " : "", tag ? tag : "", attempt + 2, max_attempts);
            clFinish(retry_queue);  // drain in-flight ops holding driver host-heap
            continue;
        }

        if (build_err) { *build_err = err; }
        clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);
        program_log = (char*) malloc(log_size + 1);
        program_log[log_size] = '\0';
        clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, log_size + 1, program_log, NULL);
        GGML_LOG_ERROR("ggml_opencl: kernel compile error (err=%d)%s%s:\n\n%s\n", err, tag ? " building " : "", tag ? tag : "", program_log);
        free(program_log);
        clReleaseProgram(p);
        if (fatal) {
            exit(1);
        }
        return nullptr;
    }
    return NULL;
}

// Merged: the cache wrapper (hq/cl-program-cache) around x2ue's signature, which also
// carries bin_size for the QPM ILA blob path. The two are orthogonal by construction --
// the cache wraps build-from-source; the bin kernels come in via clCreateProgramWithBinary.
cl_program build_program_from_source(ggml_backend_opencl_context * backend_ctx, const char* program_buffer, const std::string &compile_opts, size_t bin_size) {
    cl_context   ctx = backend_ctx->context;
    cl_device_id dev = backend_ctx->device;

    const cl_program_cache_state & cache = backend_ctx->get_program_cache();

    // Try the on-disk binary cache first. Falls through silently on miss or
    // any failure; never blocks the build path. Disabled cache => nullptr.
    cl_program p_cached = cl_program_cache_try_load(
        cache, ctx, dev, program_buffer, compile_opts);
    if (p_cached != nullptr) {
        return p_cached;
    }

    cl_program p = build_program_from_source_ex(ctx, dev, program_buffer, compile_opts, /*fatal=*/true, /*tag=*/nullptr, bin_size);

    // Best-effort save of the freshly-built binary (no-op if cache disabled).
    if (p != nullptr) {
        cl_program_cache_try_save(cache, p, dev, program_buffer, compile_opts);
    }
    return p;
}

// Can this device run the cl_qcom_dot_product8 builtins?
//
// Probed by COMPILING, not by reading CL_DEVICE_EXTENSIONS, because that string is
// wrong in both directions here: an Adreno 619 advertises neither dot extension and
// runs the QCOM builtins correctly, while every device that does advertise them
// rejects the pragma unless -cl-std is CL2.0 or later (clBuildProgram assumes CL1.2
// when none is passed). compile_opts already carries the device's own -cl-std, so
// probing with it answers the question that actually matters: will the kernels build.
//
// Only asked when cl_khr_integer_dot_product is absent -- where it is present the
// KHR builtins are the ones to use, and they carry a signed x signed form that the
// QCOM extension does not have.
static bool ggml_cl_qcom_int_dot_ok(ggml_backend_opencl_context * backend_ctx,
                                    const std::string & compile_opts) {
    // Opt-in. The path is correct but currently SLOWER than the plane-split GEMV it
    // would replace -- Adreno 619, tinyllama-Q2_K, matched pairs: pp512 15.58 with the
    // GEMV against 10.90 with this GEMM, decode identical to four digits either way.
    // The suspect is the per-word byte sum below; until that is hoisted to a per-block
    // plane there is nothing to gain, and building the program costs init time on a
    // compiler as slow as the A6X's. GGML_OPENCL_QCOM_INT_DOT=1 turns it on.
    if (!ggml_cl_env_int("GGML_OPENCL_QCOM_INT_DOT", 0)) {
        return false;
    }
    if (backend_ctx->qcom_int_dot >= 0) {
        return backend_ctx->qcom_int_dot != 0;
    }
    static const char * const src =
        "#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable\n"
        "kernel void probe(global int * o, global const uint * a, global const uint * b) {\n"
        "    o[0] = qcom_dot8_acc(a[0], b[0], 0);\n"
        "}\n";
    cl_program p = build_program_from_source_ex(backend_ctx->context, backend_ctx->device,
                                                src, compile_opts, /*fatal=*/false,
                                                /*tag=*/"qcom_int_dot_probe");
    backend_ctx->qcom_int_dot = (p != nullptr) ? 1 : 0;
    if (p != nullptr) {
        CL_CHECK(clReleaseProgram(p));
    }
    GGML_LOG_INFO("ggml_opencl: cl_qcom_dot_product8 builtins %s\n",
                  backend_ctx->qcom_int_dot ? "usable (int8 dot via the QCOM path)"
                                            : "not usable");
    return backend_ctx->qcom_int_dot != 0;
}

// Build a cok program and narrow COK_NSG until the device will actually launch
// its (64 x COK_NSG) workgroup. Same shape as ggml_cl_build_mv_program_nsg and
// same reason: COK_NSG is compile-time, so a refusal cannot be repaired at
// dispatch and the program has to be built again.
//
// This was not hypothetical. kernel_gemm_noshuffle_q4_0_f32_cok_r4_splitk asks
// for 64*8 = 512 work items; an Adreno X1-85 caps it at 384 and returns
// CL_INVALID_WORK_GROUP_SIZE, which the backend's assert turns into a hard abort
// at the first q4_0 matmul. The r4 cok path is default-on fleet-wide, so that
// abort shipped -- it went unnoticed because nothing had run the op suite on an
// X1 until now.
cl_program ggml_cl_build_cok_program(ggml_backend_opencl_context * backend_ctx,
                                            const char * kernel_src,
                                            const std::string & opts_base,
                                            int nsg_req,
                                            int * nsg_eff_out,
                                            const char * nsg_macro) {
    int nsg_eff = nsg_req < 1 ? 1 : nsg_req;
    for (;;) {
        const std::string opts = opts_base + " -D" + nsg_macro + "=" + std::to_string(nsg_eff);
        cl_program prog = build_program_from_source(backend_ctx, kernel_src, opts);

        size_t names_len = 0;
        std::string names;
        if (clGetProgramInfo(prog, CL_PROGRAM_KERNEL_NAMES, 0, NULL, &names_len) == CL_SUCCESS
            && names_len > 1) {
            names.resize(names_len);
            if (clGetProgramInfo(prog, CL_PROGRAM_KERNEL_NAMES, names_len,
                                 &names[0], NULL) != CL_SUCCESS) {
                names.clear();
            }
            while (!names.empty() && names.back() == 0) { names.pop_back(); }
        }

        int fit = nsg_eff;
        for (size_t b = 0, e; b < names.size(); b = e + 1) {
            e = names.find(';', b);
            if (e == std::string::npos) { e = names.size(); }
            const std::string kn = names.substr(b, e - b);
            // only the cok kernels launch 64*COK_NSG; the others in this program
            // carry their own geometry and must not narrow it
            if (kn.find("_cok") == std::string::npos) {
                continue;
            }
            cl_int perr = CL_SUCCESS;
            cl_kernel probe = clCreateKernel(prog, kn.c_str(), &perr);
            if (perr != CL_SUCCESS || probe == nullptr) { continue; }
            fit = std::min(fit, ggml_cl_nsg_fit(backend_ctx, probe, nsg_eff, kn.c_str()));
            CL_CHECK(clReleaseKernel(probe));
        }

        if (fit >= nsg_eff) {
            if (nsg_eff_out != nullptr) { *nsg_eff_out = nsg_eff; }
            return prog;
        }
        CL_CHECK(clReleaseProgram(prog));
        nsg_eff = fit;
    }
}

// Cache-aware form of build_program_from_source_ex, for the programs that are
// compiled lazily on first use (the FA variants). Without it every process pays
// the full clBuildProgram on the first token that reaches the op, which is where
// the user sees it: ~1.5 s on the first FA call on an Adreno 840.
cl_program build_program_from_source_ex_cached(
        ggml_backend_opencl_context * backend_ctx, const char * program_buffer,
        const std::string & compile_opts, bool fatal, const char * tag,
        size_t bin_size, cl_command_queue retry_queue) {
    const cl_program_cache_state & cache = backend_ctx->get_program_cache();
    cl_program p_cached = cl_program_cache_try_load(
        cache, backend_ctx->context, backend_ctx->device, program_buffer, compile_opts);
    if (p_cached != nullptr) {
        return p_cached;
    }

    // An optional variant this compiler rejects is not built again in every process.
    // The sentinel cannot collide with a kernel name or with "" (wg-reject).
    static constexpr const char * k_build_fail = "!build_fail";
    const bool optional_src = !fatal && bin_size == 0;
    if (optional_src && cl_program_cache_wg_reject_load(cache, program_buffer, compile_opts, k_build_fail, 0)) {
        GGML_LOG_WARN("ggml_opencl: skipping %s due to cached build failure (delete the cache at '%s' to retry)\n",
            (tag && tag[0]) ? tag : "program", cache.dir.c_str());
        return nullptr;
    }

    cl_int build_err = CL_SUCCESS;
    cl_program p = build_program_from_source_ex(
        backend_ctx->context, backend_ctx->device, program_buffer, compile_opts,
        fatal, tag, bin_size, retry_queue, &build_err);

    // A variant that fails to compile is expected here (fatal=false); only save
    // what actually built.
    if (p != nullptr) {
        cl_program_cache_try_save(cache, p, backend_ctx->device, program_buffer, compile_opts);
    } else if (optional_src && (build_err == CL_BUILD_PROGRAM_FAILURE ||
                                build_err == CL_INVALID_BUILD_OPTIONS ||
                                build_err == CL_COMPILER_NOT_AVAILABLE)) {
        cl_program_cache_wg_reject_save(cache, program_buffer, compile_opts, k_build_fail, 0);
    }
    return p;
}

// Upstream name for the cached build (#31484); same cache and key.
cl_program build_program_from_source_cached_ex(ggml_backend_opencl_context * backend_ctx, const char * program_buffer,
        const std::string & compile_opts, bool fatal, const char * tag, cl_command_queue retry_queue) {
    return build_program_from_source_ex_cached(backend_ctx, program_buffer, compile_opts, fatal, tag, 0, retry_queue);
}

// Returns the program a kernel should be created from. Where a program may hold only one
// kernel, each kernel is compiled from its own program, selected in the .cl source with
// -DGGML_CL_ONLY=<idx> (idx being the kernel's position in the file). Everywhere else the
// file is built once and shared, with GGML_CL_ONLY undefined so every kernel is emitted.
//
// idx MUST be the kernel's 1-based ordinal in its .cl file: it is what the guard in the
// source keys off. A wrong index yields a program without the requested kernel, and
// clCreateKernel fails with -46 at init.
cl_program cl_program_for_kernel(ggml_backend_opencl_context * backend_ctx,
                                        const std::string & kernel_src,
                                        const std::string & opts,
                                        cl_program & shared, int idx) {
    if (!backend_ctx->split_kernel_programs) {
        if (!shared) {
            shared = build_program_from_source(backend_ctx, kernel_src.c_str(), opts);
        }
        return shared;
    }
    return build_program_from_source(backend_ctx, kernel_src.c_str(),
                                     opts + " -DGGML_CL_ONLY=" + std::to_string(idx));
}

cl_program build_program_from_binary(cl_context ctx, cl_device_id dev, const char* program_buffer, const std::string &compile_opts, size_t bin_size, bool fatal) {
    // Deliberately NOT counted in g_cl_programs_built. The QPM/ILA kernels are prebuilt with
    // fixed codegen and cannot accept compile options at all, so -qcom-enable-large-buffer
    // never applies to them: loading one neither constrains the large-buffer decision nor is
    // affected by it. Counting it here would wrongly veto the auto-enable on exactly the ILA
    // builds that ship.
    //
    // Nor do they need a guard against the mixed build that implies. The ILA kernels serve
    // PREFILL only, where it is technically impossible for a buffer over the per-allocation
    // cap to reach them -- so a blob kernel can never be handed an address its fixed codegen
    // cannot form. (Confirmed by the QPM kernel owner, 2026-09-01.)
    cl_program p;
    char *program_log;
    size_t log_size;
    int err;

    p = clCreateProgramWithBinary(ctx, 1, &dev, &bin_size, (const unsigned char**)&program_buffer, NULL, &err);
    if(err < 0) {
        if (!fatal) {
            return nullptr;
        }
        GGML_LOG_ERROR("OpenCL error creating program from binary");
        exit(1);
    }

    err = clBuildProgram(p, 0, NULL, compile_opts.c_str(), NULL, NULL);
    if(err < 0) {
        if (!fatal) {
            CL_CHECK(clReleaseProgram(p));
            return nullptr;
        }
        clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);
        program_log = (char*) malloc(log_size + 1);
        program_log[log_size] = '\0';
        clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, log_size + 1, program_log, NULL);
        GGML_LOG_ERROR("ggml_opencl: kernel compile error:\n\n%s\n", program_log);
        free(program_log);
        exit(1);
    }

    return p;
}


//------------------------------------------------------------------------------
// Feature-major plane split for Q2_K and Q3_K
//------------------------------------------------------------------------------



bool adreno_art_compiler_quirks(const ggml_backend_opencl_context * backend_ctx);   // defined below

// Which generations run the plane split at all. A7X and newer; A6X is excluded
// because it has never been measured there, and an unknown part is excluded
// because the split has no AoS fallback once a weight is converted.
//
// E17 (Adreno 850) runs it from E17.52 on: every split type passes there and the plane
// GEMMs are 2.7-9.5x the AoS l4_lm prefill (q3_K 186 -> 19.6 ms at 4096x512x14336).
// E17.51 miscompiled the dp4a GEMM, so it keeps the AoS layout. IQ3_S still
// miscompiles on E17.52 and is declined in its own predicate.
//
// The gpu_family test is load-bearing: adreno_gen is only assigned inside the
// Adreno branch, so a bare >= would admit every non-Adreno device.
static bool ggml_cl_plane_split_gen_on(const ggml_backend_opencl_context * backend_ctx) {
    if (adreno_e17_plane_gemm_bad(backend_ctx)) {
        return false;
    }
    return backend_ctx->gpu_family == GPU_FAMILY::ADRENO
        && backend_ctx->adreno_gen >= ADRENO_GPU_GEN::A7X;
}





// Defined below (x2ue keeps a single implementation); declared here for the
// plane-split program builder that follows.
int ggml_cl_nsg_fit(ggml_backend_opencl_context * backend_ctx, cl_kernel k,
                           int nsg, const char * what);

bool use_adreno_bin_kernels(ggml_backend_opencl_context * backend_ctx) {
#ifndef GGML_OPENCL_USE_ADRENO_BIN_KERNELS
    GGML_UNUSED(backend_ctx);
    return false;
#else
    if (backend_ctx->gpu_family != GPU_FAMILY::ADRENO) {
        return false;
    }
    return backend_ctx->adreno_use_bin_kernels;
#endif // GGML_OPENCL_USE_ADRENO_BIN_KERNELS
}

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
void transpose_2d(
    ggml_backend_opencl_context * backend_ctx,
    cl_kernel kernel,
    cl_mem src, cl_mem dst, size_t size,
    cl_int stride, cl_int rows,
    bool blocking,
    // let the driver pick the local size when stride is not a multiple of 64
    bool auto_local) {
    ggml_cl_buffer & trans = backend_ctx->prealloc_transpose;
    trans.allocate(backend_ctx->context, size);

    cl_event evt;

    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &src));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &trans.buffer));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_int), &stride));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_int), &rows));

    size_t local_size[3] = {64, 1, 1};
    size_t global_size[3] = {(size_t)stride, (size_t)rows, 1};;
    CL_CHECK(clEnqueueNDRangeKernel(backend_ctx->queue, kernel, 3, NULL,
        global_size, auto_local ? NULL : local_size, 0, NULL, NULL));

    if (blocking) {
        CL_CHECK(clEnqueueCopyBuffer(backend_ctx->queue, trans.buffer, dst, 0, 0, size, 0, NULL, &evt));
        CL_CHECK(clWaitForEvents(1, &evt));
        CL_CHECK(clReleaseEvent(evt));
    } else {
        CL_CHECK(clEnqueueCopyBuffer(backend_ctx->queue, trans.buffer, dst, 0, 0, size, 0, NULL, NULL));
    }
}

void transpose_2d_as_8b(
    ggml_backend_opencl_context * backend_ctx,
    cl_mem src, cl_mem dst, size_t size,
    cl_int stride, cl_int rows,
    bool blocking,
    bool auto_local) {
    transpose_2d(backend_ctx, backend_ctx->mul_mat.kernel_transpose_8_buf,
        src, dst, size, stride, rows, blocking, auto_local);
}

void transpose_2d_as_16b(
    ggml_backend_opencl_context * backend_ctx,
    cl_mem src, cl_mem dst, size_t size,
    cl_int stride, cl_int rows,
    bool blocking,
    bool auto_local) {
    transpose_2d(backend_ctx, backend_ctx->mul_mat.kernel_transpose_16_buf,
        src, dst, size, stride, rows, blocking, auto_local);
}

void transpose_2d_as_32b(
    ggml_backend_opencl_context * backend_ctx,
    cl_mem src, cl_mem dst, size_t size,
    cl_int stride, cl_int rows,
    bool blocking,
    bool auto_local) {
    transpose_2d(backend_ctx, backend_ctx->mul_mat.kernel_transpose_32_buf,
        src, dst, size, stride, rows, blocking, auto_local);
}
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

std::vector<ggml_backend_device> g_ggml_backend_opencl_devices;
std::vector<std::unique_ptr<ggml_backend_opencl_device_context>> g_ggml_backend_opencl_dev_ctxs;

void sync_with_other_backends(ggml_backend_opencl_context * backend_ctx) {
    if (g_ggml_backend_opencl_devices.size() < 2) {
        return; // No other devices to synchronize with.
    }

    std::vector<cl_event> events;
    events.reserve(g_ggml_backend_opencl_devices.size());

    for (ggml_backend_device & backend_dev : g_ggml_backend_opencl_devices) {
        ggml_backend_opencl_device_context * dev_ctx = (ggml_backend_opencl_device_context *) backend_dev.context;
        auto * other_backend_ctx = dev_ctx->backend_ctx;

        if (backend_ctx != other_backend_ctx) {
            cl_event ev;
            CL_CHECK(clEnqueueMarkerWithWaitList(other_backend_ctx->queue, 0, nullptr, &ev));
            CL_CHECK(clFlush(other_backend_ctx->queue));
            events.push_back(ev);
        }
    }

    CL_CHECK(clEnqueueBarrierWithWaitList(backend_ctx->queue, events.size(), events.data(), nullptr));
    for (auto ev : events) {
        CL_CHECK(clReleaseEvent(ev));
    }
}

void sync_with_other_backends(ggml_backend_t backend) {
    auto * backend_ctx = static_cast<ggml_backend_opencl_context *>(backend->context);
    sync_with_other_backends(backend_ctx);
}


// GGML_OPENCL_IQ4XS_SOA: split IQ4_XS into feature-major planes at upload. The
// conversion and every consumer must agree exactly -- if one thinks a tensor is
// plane-split and another reads it as AoS blocks, the result is silent garbage.
// So they all go through this one predicate.
// Default ON for the generations ggml_cl_plane_split_gen_on names. The prefill
// half of this path is the q8_1 dp4a GEMM, and it does not carry across
// generations: on an X2-90 the split is pp512 215 -> 674 (3.13x) on
// Llama-3.2-3B-IQ4_XS, while on an X1 the SAME model and binary goes
// 99.8 -> 82.9, a 17% REGRESSION. Decode is a wash on both. On an A7X it is
// pp512 157.7 -> 209.8 and tg64 12.05 -> 30.58, which is why that generation
// is in. GGML_OPENCL_IQ4XS_SOA forces either way.
static bool ggml_cl_iq4xs_soa_on(const ggml_backend_opencl_context * backend_ctx) {
    static const char * const e = getenv("GGML_OPENCL_IQ4XS_SOA");
    if (e && *e) {
        return atoi(e) != 0;
    }
    return ggml_cl_plane_split_gen_on(backend_ctx);
}

bool ggml_cl_iq4xs_is_split(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t);
bool ggml_cl_iq3s_is_split(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t);
bool ggml_cl_iq3xxs_is_split(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t);
bool ggml_cl_q3k_is_split(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t);
bool ggml_cl_q2k_is_split(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t);
bool ggml_cl_iq2s_is_split(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t);
bool ggml_cl_iq2xxs_is_split(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t);
bool ggml_cl_iq2xs_is_split(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t);
bool ggml_cl_iq1s_is_split(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t);
bool ggml_cl_iq1m_is_split(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t);
void ggml_backend_opencl_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size);

// Forward decl: used by the FA decode dispatch (K-image variant) below.
// Definition lives near the other mul_mat IMG paths.
cl_mem ggml_cl_img_pool_get_or_create(
    ggml_backend_opencl_context * backend_ctx,
    std::map<ggml_backend_opencl_context::ImagePoolKey,
             ggml_backend_opencl_context::ImagePoolEntry> & pool,
    cl_mem data_device,
    cl_ulong offset0,
    size_t required_bytes,
    cl_channel_type channel_data_type);

// The optimized gemm and gemv kernels are used for large matrices without batch.
// tensor is the quantized weights matrix.
// The Adreno 619 MISCOMPILES kernel_gemv_noshuffle_q4_k_f32: it returns wrong values for
// EVERY shape the Adreno path admits (ne01 % 64 == 0 && ne01 >= 512 && ne00 >= 512), i.e.
// essentially every real q4_K decode shape, while the same file's _splitk sibling -- same
// loads, same reduction, differing only in the K-loop stride -- is correct on the same
// device and shapes, and q4_0 / q5_K / q6_K are correct at an identical m=2048,k=2560.
//
// Not a logic bug. Five hypotheses were measured and refuted before landing here: the wide
// intra-WG K-split (fails at nsg 4 and 8 alike), an m % 512 rule (m=576 and 1088 fail and
// are not 512-aligned), a differing subgroup width (clGetKernelSubGroupInfo reports wave=64
// on BOTH the 619 and the 840), an nsg dependence (the 840 forced to nsg=4 is 1200/1200),
// and weight-image overflow (619 limit 134,217,728 px vs 3,112,960 needed; the 740 shares
// that limit and passes).
//
// Declining the Adreno path here puts the weight in the standard layout and serves it with
// the generic kernels -- exactly the configuration the % 64-declined shapes (m = 1023,
// 6680) already use on this device, and which passes. Correct and slower beats fast and
// wrong. Scoped to the 619 by evidence; the 642L is the other A6X part and is NOT yet
// tested for this defect.
static bool q4k_noshuffle_gemv_miscompiles(const ggml_backend_opencl_context *backend_ctx) {
    return strstr(backend_ctx->device_name.c_str(), "619") != nullptr;
}

ggml_cl_src_read ggml_cl_read_src(ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t) {
    const ggml_tensor * clamp = t->op == GGML_OP_CLAMP ? t : t->view_src;
    for (ggml_cl_clamp_fold & f : backend_ctx->clamp_folds) {
        if (clamp == nullptr || f.clamp != clamp) {
            continue;
        }
        // the clamp and its source are contiguous and of the same shape, so a view of the
        // clamp is the same view of the source
        const ggml_tensor * s = clamp->src[0];
        const ggml_tensor_extra_cl * es = (const ggml_tensor_extra_cl *) s->extra;
        f.used = true;
        return { es->data_device, es->offset + s->view_offs + (t == clamp ? 0 : t->view_offs), f.lo, f.hi };
    }
    const ggml_tensor_extra_cl * e = (const ggml_tensor_extra_cl *) t->extra;
    return { e->data_device, e->offset + t->view_offs, -INFINITY, INFINITY };
}

const ggml_cl_glu_fold * ggml_cl_read_glu(ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t) {
    if (backend_ctx->glu_folds.empty()) {
        return nullptr;
    }
    if (t->op == GGML_OP_CLAMP) {
        for (const ggml_cl_clamp_fold & f : backend_ctx->clamp_folds) {
            if (f.clamp == t) {
                t = t->src[0];
                break;
            }
        }
    }
    for (ggml_cl_glu_fold & f : backend_ctx->glu_folds) {
        if (f.glu == t) {
            f.used = true;
            return &f;
        }
    }
    return nullptr;
}

bool use_adreno_kernels(const ggml_backend_opencl_context *backend_ctx, const ggml_tensor *tensor) {
    // See q4k_noshuffle_gemv_miscompiles: the 619 returns wrong values from the noshuffle
    // q4_K GEMV for every shape this predicate would admit. Decline q4_K there so the
    // weight is never converted and the generic path serves it.
    if (tensor->type == GGML_TYPE_Q4_K && q4k_noshuffle_gemv_miscompiles(backend_ctx)) {
        return false;
    }
    int64_t threshold_ne0 = 512;
    int64_t threshold_ne1 = 512;
    if (!backend_ctx->adreno_cl_compiler_version.newer_than_or_same(E031, 38, 11, 0) &&
         backend_ctx->adreno_cl_compiler_version.type != DX) {
        threshold_ne0 = 128;
        threshold_ne1 = 128;
    }
    // A7X takes 128 whatever the compiler: gemma-4 E2B's 256-row K/V weights then run the
    // Adreno GEMM, 740 pp256 2.5x. Models with no weight under 512 rows are unchanged.
    if (backend_ctx->adreno_gen == ADRENO_GPU_GEN::A7X) {
        threshold_ne0 = 128;
        threshold_ne1 = 128;
    }
    // The K floor on the X2 class and the X1E is 256: an MTP drafter's weights are all K = 256 (gemma-4-E4B's
    // 262144 x 256 q8_0 head ran the flat GEMV at 965 us per draft step against 567 us on the
    // Adreno GEMV, X2-90). Other parts keep 512 until measured. GGML_OPENCL_K_FLOOR_256=0/1 forces it.
    static const char * k_floor_256_env = getenv("GGML_OPENCL_K_FLOOR_256");
    const bool k_floor_256 = k_floor_256_env ? atoi(k_floor_256_env) != 0 :
        (backend_ctx->adreno_x2_class() || backend_ctx->gen_level == GEN_LEVEL_X1E);
    if (k_floor_256 && threshold_ne0 > 256) {
        threshold_ne0 = 256;
    }
    // The ne1 floor is 384 on the X2 laptop parts (X2E). At 512, Qwen4's hc-mix
    // projection (K = 10240, 384 rows, two per layer) misses the dp4a GEMM and runs the
    // generic l4_lm matmul at ~1.2 TFLOP/s -- 26% of qwen4-4B pp512 GPU time. ABBA
    // pp512 / tg64 at 384: qwen4-4B q4_0 X2-45 186 -> 247 / 13.9 -> 13.9, q4_K_M
    // 163 -> 207 / 11.0 -> 11.1; X2-90 q4_0 +23-33%, q4_K_M +20-25%, tg flat.
    // Not lower: the noshuffle GEMV is slower than the flat one on narrow GQA K/V
    // weights. At 256, Qwen2.5-3B (256-row K/V) gains pp +9% but X2-45 decode drops
    // 3-4% (23.8 -> 22.7 / 23.1, reproduced); at 64, Qwen2.5-0.5B (128-row K/V) X2-90
    // decode drops 7.5% (168 -> 156).
    // X1E: q4_0 only. The 384-row q4_K / q6_K noshuffle GEMVs launch 4-6 WGs over
    // K = 10240 there (q4_K split-K is X2E-only), so qwen4-4B q4_K_M decode loses 9%
    // (16.93 -> 15.41; forcing q4_K split-K recovers half, 16.12). q4_0 keeps its
    // decode (20.9 -> 21.0) and gains pp512 +8% (178 -> 192).
    // A8X (830/840/850) keeps 512: unmeasured, and it shares X1E's no-split-K q4_K
    // GEMV, so it would likely pay the same decode cost.
    if ((backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E ||
         (backend_ctx->gen_level == GEN_LEVEL_X1E && tensor->type == GGML_TYPE_Q4_0)) &&
        threshold_ne1 > 384) {
        threshold_ne1 = 384;
    }
    // The ne1 (output-row) threshold declines any weight narrower than 512 rows, which on a
    // GQA model is exactly the K and V projections: muse-glimmer-30B has 2 KV heads x 128 =
    // 256 rows, so attn_k/attn_v fall out of the Adreno path onto the generic flat GEMV.
    // Profiling the ne1=16 verify pass, they run at 8.2 / 8.7 GB/s against 65-81 for every
    // neighbouring projection -- 5.0% of the pass to move 0.7% of the bytes. Overridable so
    // the threshold can be A/B'd without a rebuild; the %64 layout rule below still applies
    // and is the one that is about correctness, not performance.
    // Cached: this runs on the per-dispatch path (35 call sites, ~400 matmul
    // dispatches per decoded token), and decode is host bound -- ggml host work
    // between enqueues measures ~43 us/dispatch against ~93 ms/token of GPU work,
    // so uncached getenv here is paid hundreds of times per token.
    // A long-K q4_0 weight narrower than the floor is a projection, not a GQA K/V: qwen4exp's
    // 260-row hc_*_down_inject (K = 8192, two per layer) ran the generic l4_lm GEMM at ~1
    // TFLOP/s, 15% of the X2-90 Qwen4-35B-A3B Q4_0 pp512 GPU time. Its noshuffle split-K GEMV
    // keeps decode about level with the flat one; q4_1 stays out (its noshuffle GEMV has no
    // split-K and ran 5x slower on this shape).
    if (backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E && tensor->type == GGML_TYPE_Q4_0 &&
        tensor->ne[0] >= 8192 && threshold_ne1 > 256) {
        threshold_ne1 = 256;
    }
    static const char * const e_ne1 = getenv("GGML_OPENCL_ADRENO_MIN_NE1");
    static const char * const e_ne0 = getenv("GGML_OPENCL_ADRENO_MIN_NE0");
    if (e_ne1) { threshold_ne1 = atoi(e_ne1); }
    if (e_ne0) { threshold_ne0 = atoi(e_ne0); }
    bool threashold_ok = tensor->ne[0] >= threshold_ne0 && tensor->ne[1] >= threshold_ne1 &&
            tensor->ne[2] == 1 && tensor->ne[3] == 1;

    // The transposed layout is built by transpose_2d_as_16b over M rows and K/4 (q) /
    // K/32 (d) columns, so it needs K % 32 == 0 and M % 4 == 0. set_tensor and get_tensor
    // both assert on them. A legal weight that misses them -- a 2D weight with ne1 % 4 != 0,
    // e.g. a q4_0 [2560, 2049] -- has to DECLINE here and take the flat path: admitting it
    // and then aborting kills the process over a shape the backend is simply not obliged to
    // accelerate. The % 64 rule below is stricter for the types that carry it, so in
    // practice this only bites q4_0 / q4_1 / q5_0 / q5_1 / iq4_nl.
    if (tensor->ne[0] % 32 != 0 || tensor->ne[1] % 4 != 0) {
        return false;
    }

    // The noshuffle (transposed-weight) layout packs 2 rows per 32-bit texel, and the row
    // blocking only works out when ne01 is a multiple of 64 -- otherwise the gemv reads the
    // transposed layout at a truncated stride and returns garbage. That is a property of the
    // LAYOUT, not of one quant: it was first hit on q6_K (granitemoe lm_head, odd vocab
    // 49155) and gated there, but q4_K / q5_K / q8_0 / q1_0 read the same packing and are
    // equally wrong (test-backend-ops MUL_MAT m=6680, k=3072 -> ERR ~1.0 on every one).
    //
    // ⚠️ The bound is % 64, NOT % 128. Both witnesses that FAIL (6680, 49155) are not even
    // multiples of 16, while gpt-oss-20b's q8_0 attention weights are ne01 = 2880 -- a
    // multiple of 64 but NOT of 128 -- and are correct. Gating at % 128 declines them and
    // costs 22% of gpt-oss prefill (pp512 626 -> 475) for nothing. Do not tighten this
    // without a shape that actually fails.
    switch (tensor->type) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q1_0:
            return threashold_ok && tensor->ne[1] % 64 == 0;
        default:
            break;
    }
    return threashold_ok;
}


// Whether a Q2_K / Q3_K weight is stored as feature-major planes rather than AoS
// blocks. This is a property of the TENSOR, decided once at load time, so every
// path that reads it has to agree: the AoS kernels would read the planes as
// blocks and return silent garbage.
//
// Off the split, the decode GEMV for these two types is slower than the CPU
// fallback -- on an Adreno 740, tinyllama-1.1B tg64 reads 4.44 (Q2_K) and 9.32
// (Q3_K) against a CPU doing 9.96 and 12.96. Over the planes the same model
// reads 34.5 and 34.3.
static bool ggml_cl_q2k_soa_on(const ggml_backend_opencl_context * backend_ctx) {
    if (const char * e = getenv("GGML_OPENCL_Q2K_SOA")) {
        if (e[0]) {
            return atoi(e) != 0;
        }
    }
    return ggml_cl_plane_split_gen_on(backend_ctx);
}

static bool ggml_cl_q3k_soa_on(const ggml_backend_opencl_context * backend_ctx) {
    if (const char * e = getenv("GGML_OPENCL_Q3K_SOA")) {
        if (e[0]) {
            return atoi(e) != 0;
        }
    }
    return ggml_cl_plane_split_gen_on(backend_ctx);
}

bool ggml_cl_q2k_is_split(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t) {
#ifndef GGML_OPENCL_USE_ADRENO_KERNELS
    // the planes are stored transposed, and the transpose that produces them is
    // itself under this macro -- without it they would be written block-major and
    // read feature-major
    GGML_UNUSED(backend_ctx);
    GGML_UNUSED(t);
    return false;
#else
    return t->type == GGML_TYPE_Q2_K
        && ggml_cl_q2k_soa_on(backend_ctx)
        && backend_ctx->repack.kernel_convert_block_q2_k_ns != nullptr
        // the GEMV reads Q2K_MV_R adjacent rows as one word, so a row count that
        // is not a multiple of it is declined HERE rather than per dispatch: a
        // tensor that gets split but that some path cannot read is silent garbage
        && t->ne[1] % ggml_cl_q2k_mv_r() == 0
        && use_adreno_kernels(backend_ctx, t);
#endif
}

bool ggml_cl_q3k_is_split(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t) {
#ifndef GGML_OPENCL_USE_ADRENO_KERNELS
    GGML_UNUSED(backend_ctx);
    GGML_UNUSED(t);
    return false;
#else
    return t->type == GGML_TYPE_Q3_K
        && ggml_cl_q3k_soa_on(backend_ctx)
        && backend_ctx->repack.kernel_convert_block_q3_k_ns != nullptr
        && t->ne[1] % ggml_cl_q3k_mv_r(backend_ctx) == 0
        && use_adreno_kernels(backend_ctx, t);
#endif
}

// Is this shape one the narrow cok+dp4a GEMMs (q4_K / q6_K / q4_0) will serve?
//
// DEFAULT ON; opt out with GGML_OPENCL_COK_DP4A=0.
//
// Matmul level (Adreno X2-90, llama-bench, A/B/A):
//   Qwen3.8-27B-Q4_0   pp2 +10.6%  pp3 +10.3%  pp4 +10.2%  pp8 unchanged
//   muse-glimmer-30B   pp2  +3.1%  pp3  +4.4%  pp4  +4.1%  pp8 unchanged
//
// End to end it is worth +8.2% t/s on Qwen3.8-27B-Q4_0 with a DFlash2 drafter (11.67/11.63/
// 11.64 against 12.62, A/A bracket 0.3%, faster on every prompt, acceptance identical at
// 77.2 against 77.3%), and NOTHING on muse with a DFlash drafter -- where it is also not a
// regression (12.75 against a 12.71 control mean, inside a 1.9% A/A bracket).
//
// COVERAGE EXPLAINS BOTH, because the two speculative schemes verify at different widths:
//   Qwen DFlash2   96.2% of matmuls at ne1=4, 98.0% in 2..4  ->  +8.2%
//   muse DFlash    80.6% at ne1 5..8, only 15.6% in 2..4     ->  nothing
// 5..8 is where dp4a structurally loses: a half8 FMA issues 32 ops per row per 32-K block,
// eight columns wide whatever ne1 is, while dp4a issues 8C. So this serves the band DFlash2
// uses and not the one DFlash uses.
//
// ne1 2..4 and no wider, for that same reason -- the crossover is the instruction set, not a
// tuning constant.
//
// DECLINED on two unrelated compilers needing two different tests: A7X and older (E031.41)
// by capability level, and the 850's E17 by compiler class -- the 850 is classed A8X, a
// NEWER level, so the level test alone lets it straight through. Both miscompile this kernel
// family; see the callers for the failing shapes.
// The multi-column GEMV twins (gemv_noshuffle_*_mc3, mul_mv_q6_K_f32_flat_mc) compute
// N output columns per weight read. They carry their own vectorised vload4 /
// convert_float4 / dot() dequant, and two compilers get that wrong: the Adreno 619
// (capability level 60, E031.45) and the 850 (E17). Both return garbage rather than
// failing to build -- ERR ~0.9 against the CPU at ne1 = 2 on 4096x14336, 6656x19968 and
// 19968x6656, i.e. wholly wrong, not a tolerance miss.
//
// A7X (level 70, E031.41) and A8X/X2 run the same source correctly and MUST keep it: it
// is the small-batch decode path. So this is neither a pure generation gate nor a pure
// compiler gate -- level 60 and E17 are simply the two that miscompile it.
// GGML_OPENCL_MC_GEMV=1 forces them back on for measurement.
bool ggml_cl_mc_gemv_ok(const ggml_backend_opencl_context * backend_ctx) {
    static const char * const e = getenv("GGML_OPENCL_MC_GEMV");
    if (e && *e) { return atoi(e) != 0; }
    if (backend_ctx->gpu_family != GPU_FAMILY::ADRENO) { return true; }
    if (backend_ctx->gen_level > 0 && backend_ctx->gen_level <= GEN_LEVEL_A6X) { return false; }
    return !adreno_art_compiler_quirks(backend_ctx);
}

// Default on the X1E, X2E and A8X, GGML_OPENCL_Q8_R4_MC=0/1 forces it.
bool ggml_cl_q8_0_r4_mc(const ggml_backend_opencl_context * backend_ctx) {
    static const int env = ggml_cl_env_int("GGML_OPENCL_Q8_R4_MC", -1);
    return env >= 0 ? env != 0 : backend_ctx->adreno_gen == ADRENO_GPU_GEN::X1E ||
                                 backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E ||
                                 backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X;
}


// Same contract as ggml_cl_iq4xs_is_split: the conversion and every consumer
// share ONE predicate so they cannot disagree about the layout of a tensor.
// Default ON for X2-class only, for the same reason as IQ4_XS above: the prefill
// half is the q8_1 dp4a GEMM and dp4a does not carry across Adreno generations.
// GGML_OPENCL_IQ3S_SOA forces either way. Declined on E17, where its plane GEMV is wrong
// (m=1000, n=2, k=1024 at ERR 370).
static bool ggml_cl_iq3s_soa_on(const ggml_backend_opencl_context * backend_ctx) {
    static const char * const e = getenv("GGML_OPENCL_IQ3S_SOA");
    if (e && *e) {
        return atoi(e) != 0;
    }
    return ggml_cl_plane_split_gen_on(backend_ctx) && !adreno_art_compiler_quirks(backend_ctx);
}

// IQ1_M, same contract and the same per-generation gate.
static bool ggml_cl_iq1m_soa_on(const ggml_backend_opencl_context * backend_ctx) {
    static const char * const e = getenv("GGML_OPENCL_IQ1M_SOA");
    if (e && *e) {
        return atoi(e) != 0;
    }
    return ggml_cl_plane_split_gen_on(backend_ctx);
}

bool ggml_cl_iq1m_is_split(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t) {
    return t->type == GGML_TYPE_IQ1_M
        && ggml_cl_iq1m_soa_on(backend_ctx)
        && backend_ctx->repack.kernel_convert_block_iq1_m_ns != nullptr
        // the decode GEMV reads adjacent rows as one word; see the IQ3_S note
        && t->ne[1] % 2 == 0
        // MoE expert stacks stay AoS: kernel_mul_mv_id_*_f32 reads blocks.
        && t->ne[2] == 1 && t->ne[3] == 1
        && use_adreno_kernels(backend_ctx, t);
}

// IQ1_S, same contract and the same per-generation gate.
static bool ggml_cl_iq1s_soa_on(const ggml_backend_opencl_context * backend_ctx) {
    static const char * const e = getenv("GGML_OPENCL_IQ1S_SOA");
    if (e && *e) {
        return atoi(e) != 0;
    }
    return ggml_cl_plane_split_gen_on(backend_ctx);
}

// A tensor may be served by either fold, so the plane split has to satisfy the
// wider of the two.
static int ggml_cl_iq1s_mv_r_max() {
    return ggml_cl_iq1s_mv_r() > ggml_cl_iq1s_mv_r_glu()
         ? ggml_cl_iq1s_mv_r() : ggml_cl_iq1s_mv_r_glu();
}

bool ggml_cl_iq1s_is_split(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t) {
    return t->type == GGML_TYPE_IQ1_S
        && ggml_cl_iq1s_soa_on(backend_ctx)
        && backend_ctx->repack.kernel_convert_block_iq1_s_ns != nullptr
        // the decode GEMV reads IQ1S_MV_R adjacent rows as one word, so a row
        // count that is not a multiple of it is declined HERE rather than per
        // dispatch: a tensor that gets split but that some path cannot read is
        // silent garbage. See the IQ3_S note.
        && t->ne[1] % ggml_cl_iq1s_mv_r_max() == 0
        && use_adreno_kernels(backend_ctx, t);
}

// IQ2_S, same contract and the same per-generation gate.
static bool ggml_cl_iq2s_soa_on(const ggml_backend_opencl_context * backend_ctx) {
    static const char * const e = getenv("GGML_OPENCL_IQ2S_SOA");
    if (e && *e) {
        return atoi(e) != 0;
    }
    return ggml_cl_plane_split_gen_on(backend_ctx);
}

bool ggml_cl_iq2s_is_split(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t) {
    return t->type == GGML_TYPE_IQ2_S
        && ggml_cl_iq2s_soa_on(backend_ctx)
        && backend_ctx->repack.kernel_convert_block_iq2_s_ns != nullptr
        // the decode GEMV reads adjacent rows as one word; see the IQ3_S note
        && t->ne[1] % 2 == 0
        // MoE expert stacks stay AoS: kernel_mul_mv_id_*_f32 reads blocks.
        && t->ne[2] == 1 && t->ne[3] == 1
        && use_adreno_kernels(backend_ctx, t);
}

// IQ2_XXS and IQ2_XS, same contract and the same per-generation gate.
static bool ggml_cl_iq2xxs_soa_on(const ggml_backend_opencl_context * backend_ctx) {
    static const char * const e = getenv("GGML_OPENCL_IQ2XXS_SOA");
    if (e && *e) {
        return atoi(e) != 0;
    }
    return ggml_cl_plane_split_gen_on(backend_ctx);
}

bool ggml_cl_iq2xxs_is_split(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t) {
    return t->type == GGML_TYPE_IQ2_XXS
        && ggml_cl_iq2xxs_soa_on(backend_ctx)
        && backend_ctx->repack.kernel_convert_block_iq2_xxs_ns != nullptr
        // the decode GEMV reads adjacent rows as one word; see the IQ3_S note
        && t->ne[1] % 2 == 0
        // MoE expert stacks stay AoS: kernel_mul_mv_id_*_f32 reads blocks.
        && t->ne[2] == 1 && t->ne[3] == 1
        && use_adreno_kernels(backend_ctx, t);
}

static bool ggml_cl_iq2xs_soa_on(const ggml_backend_opencl_context * backend_ctx) {
    static const char * const e = getenv("GGML_OPENCL_IQ2XS_SOA");
    if (e && *e) {
        return atoi(e) != 0;
    }
    return ggml_cl_plane_split_gen_on(backend_ctx);
}

bool ggml_cl_iq2xs_is_split(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t) {
    return t->type == GGML_TYPE_IQ2_XS
        && ggml_cl_iq2xs_soa_on(backend_ctx)
        && backend_ctx->repack.kernel_convert_block_iq2_xs_ns != nullptr
        // the decode GEMV reads adjacent rows as one word; see the IQ3_S note
        && t->ne[1] % 2 == 0
        // MoE expert stacks stay AoS: kernel_mul_mv_id_*_f32 reads blocks.
        && t->ne[2] == 1 && t->ne[3] == 1
        && use_adreno_kernels(backend_ctx, t);
}


// IQ3_XXS, same contract and the same per-generation gate.
static bool ggml_cl_iq3xxs_soa_on(const ggml_backend_opencl_context * backend_ctx) {
    static const char * const e = getenv("GGML_OPENCL_IQ3XXS_SOA");
    if (e && *e) {
        return atoi(e) != 0;
    }
    return ggml_cl_plane_split_gen_on(backend_ctx);
}

bool ggml_cl_iq3xxs_is_split(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t) {
    return t->type == GGML_TYPE_IQ3_XXS
        && t->ne[2] == 1 && t->ne[3] == 1  // MoE expert stacks stay AoS
        && ggml_cl_iq3xxs_soa_on(backend_ctx)
        && backend_ctx->repack.kernel_convert_block_iq3_xxs_ns != nullptr
        // the decode GEMV reads adjacent rows as one word; see the IQ3_S note
        && t->ne[1] % 2 == 0
        && use_adreno_kernels(backend_ctx, t);
}

bool ggml_cl_iq3s_is_split(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t) {
    return t->type == GGML_TYPE_IQ3_S
        && t->ne[2] == 1 && t->ne[3] == 1  // MoE expert stacks stay AoS
        && ggml_cl_iq3s_soa_on(backend_ctx)
        && backend_ctx->repack.kernel_convert_block_iq3_s_ns != nullptr
        // the decode GEMV pairs adjacent rows into one ushort load, so an odd
        // row count is declined HERE rather than per dispatch: a tensor that
        // gets split but that some path then cannot read is silent garbage.
        // (the plain kernel may fold FOUR, so this is the WIDEST fold in the file)
        && t->ne[1] % ggml_cl_iq3s_mv_r_max() == 0
        && use_adreno_kernels(backend_ctx, t);
}

bool ggml_cl_iq4xs_is_split(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t) {
    return t->type == GGML_TYPE_IQ4_XS
        && ggml_cl_iq4xs_soa_on(backend_ctx)
        && backend_ctx->repack.kernel_convert_block_iq4_xs_ns != nullptr
        // the decode GEMV pairs adjacent rows into one uint load, so an odd row
        // count is declined HERE rather than per dispatch: a tensor that gets
        // split but that some path then cannot read is silent garbage.
        && t->ne[1] % 2 == 0
        // MoE expert stacks stay AoS: kernel_mul_mv_id_iq4_xs_f32 reads blocks.
        && t->ne[2] == 1 && t->ne[3] == 1
        && use_adreno_kernels(backend_ctx, t);
}
// E17 before E17.52 (parsed as major 52); a changelist-only version (major < 0) is a later driver.
bool adreno_e17_plane_gemm_bad(const ggml_backend_opencl_context * backend_ctx) {
    const auto & v = backend_ctx->adreno_cl_compiler_version;
    return adreno_art_compiler_quirks(backend_ctx) && v.major >= 0 && v.major < 52;
}

bool adreno_art_compiler_quirks(const ggml_backend_opencl_context *backend_ctx) {
    if (!backend_ctx || backend_ctx->gpu_family != GPU_FAMILY::ADRENO ||
        backend_ctx->adreno_cl_compiler_version.type != ADRENO_CL_COMPILER_TYPE::E17) {
        return false;
    }
    const char * env = getenv("GGML_OPENCL_ART_QUIRKS");
    return !(env && env[0] == '0');
}

bool use_adreno_moe_kernels(const ggml_backend_opencl_context *backend_ctx, const ggml_tensor *tensor) {
    // The *_trans4_ns weight-convert kernels this MoE layout depends on are miscompiled on
    // the A7X (740, E031.41) and on art.api37 / E17 (850) — they alias a private ushort8
    // through a uchar* — so every expert weight routed through the layout is garbage there.
    // Decline the layout wholesale on both: quants with a general mul_mat_id kernel fall back
    // to it, and the rest are declined to CPU by ggml_opencl_supports_op. Both the convert in
    // set_tensor and the dispatch in ggml_cl_mul_mat_id key off this predicate, so the buffer
    // layout and the kernel reading it stay in agreement.
    //
    // The byte-wise rewrite of those converts (the "UB fix") is REVERTED here and the decline
    // is wholesale. Do not re-land the rewrite: on the X2-90 it MISCOMPILES (gpt-oss-20b, an
    // mxfp4 MoE, degenerates to "conjug conjug conjug" while plain upstream answers "Paris" --
    // 48.65% of the converted weight words come out wrong), and it does NOT rescue the 740
    // either: three different convert formulations produce three DIFFERENT wrong answers there,
    // so the corruption on that part is not simply a miscompiled convert. Declining the layout
    // is the fix; rewriting the convert is not.
    //
    // A REAL MoE MODEL IS THE ONLY CHECK. test-backend-ops cannot see this bug class, and not
    // for a reason a new test case can fix: it seeds its reference backend FROM THE DEVICE
    // (graph_copy -> tensor_copy -> get_tensor -> the restore kernel), so it compares
    // GPU_gemm(convert(W)) against CPU_gemm(restore(convert(W))). The original W never enters
    // the comparison, and the convert is only ever checked against its own inverse. Overwrite
    // this buffer with 0xA5 and 73 of 74 mxfp4 MUL_MAT_ID cases still pass.
    //
    // WHO IS DECLINED, and why it is the union of two rules rather than either one:
    //   - A7X (740, E031.41) and A6X (642L, E031.38): measured garbage from every MoE model.
    //   - art.api37 / E17 (850): same, caught by the compiler-version quirk check.
    //   - ANY UNRECOGNISED Adreno: deliberate. A 642L reports "Adreno (TM) 642L" and an 850
    //     reports "Adreno850v2"; before the roster below learned those names they matched no
    //     pattern, fell to ADRENO_UNKNOWN, and were therefore treated as presumed-NEW parts --
    //     so the decline never fired on the two devices with the worst symptom.
    //     The two guesses do not cost the same: assume a chip is new and a bad compiler
    //     silently produces a wrong model; assume it is old and a good compiler merely loses a
    //     fast path. OPTIMISM IS RIGHT FOR A CAPABILITY GATE AND BACKWARDS FOR A SAFETY GATE.
    //
    // Keep both rules. The name roster and the compiler-version quirk catch different parts,
    // and an unknown part that neither recognises must still land on the safe side.
    //
    // E17 (Adreno 850), revisited: the converts are NOT miscompiled there on the current
    // driver -- the q4_0 and q4_1 trans4_ns converts are bit-exact against a host reference,
    // and every type below survives a set_tensor/get_tensor round trip byte for byte. The
    // garbage came from the MoE GEMMs reading wrong values from the start of their local
    // tiles, fixed by MOE_LM_PAD. Checked on the 850: MUL_MAT_ID and the fused GLU / weighted
    // cases for each type; granite-3.0-3B-A800M PPL against the CPU for Q4_0, Q4_K_M (q4_K +
    // q6_K experts) and MXFP4. q5_K too, once its qh pack was rewritten for E17
    // (GGML_CL_Q5K_QH_WA in cvt.cl; the original pack gave PPL ~11000).
    if (backend_ctx && (backend_ctx->adreno_gen == ADRENO_GPU_GEN::A6X ||
                        backend_ctx->adreno_gen == ADRENO_GPU_GEN::A7X ||
                        backend_ctx->adreno_gen == ADRENO_GPU_GEN::ADRENO_UNKNOWN)) {
        return false;
    }
    int ne01 = tensor->ne[1];
    return (((strstr(tensor->name, "ffn") != NULL) && (strstr(tensor->name, "exps") != NULL)) || (strstr(tensor->name, "as") != NULL)) && (ne01 % 32 == 0);
}

bool enable_adreno_trans_weight(const ggml_backend_opencl_context *backend_ctx, const ggml_tensor *tensor) {

    bool adreno_kernel = use_adreno_kernels(backend_ctx, tensor);

    size_t elem_num = tensor->ne[0] * tensor->ne[1] * tensor->ne[2] * tensor->ne[3];

    // The 2D weight transpose (transpose_2d_as_*) tiles rows by 4 over a 2D matrix,
    // so it requires K(ne0)%32==0, M(ne1)%4==0 and ne2==ne3==1. Every real
    // transformer weight (hidden/FFN/vocab dims, 2D) already satisfies this, so this
    // is a no-op for conforming weights — it only guards the rare non-conforming
    // shape (e.g. a full-Q8_0 model with a 2D weight whose ne1%4!=0) so it falls back
    // to the flat (un-transposed) path instead of hitting the set_tensor asserts. This
    // predicate is the single source of truth (set_tensor transpose, get_tensor /
    // restore_block_q8_0_trans, and the ggml_cl_mul_mat_q8_0_f32_adreno dispatch all
    // read it), so flat storage and flat dispatch stay in sync — no layout mismatch.
    const bool shape_ok = (tensor->ne[0] % 32 == 0) && (tensor->ne[1] % 4 == 0) &&
                          (tensor->ne[2] == 1) && (tensor->ne[3] == 1);

    return ((elem_num < 128 * 1024 * 1024) && adreno_kernel && shape_ok);  // max element num: 2**27
}

// q2_0 weights the Adreno path keeps transposed (q as [K/16][M] uint32, d as [K/64][M]) for the
// noshuffle GEMV. set_tensor, get_tensor and every q2_0 matmul read this one predicate, so the
// layout and its readers agree. GGML_OPENCL_Q2_0_TRANS=0 keeps the flat SOA layout.
// The 2^27-element cap of enable_adreno_trans_weight does not apply: it is sized for images of
// 8 weights per texel, while this GEMV binds 16 per texel (and Q2_ROWS rows per texel). The
// vocab head (248320 x 2048 on Ternary-Bonsai-2) is past that cap, and on the flat kernel it
// took 60 ms of a 2B decode token on the 840.
bool ggml_cl_q2_0_is_trans(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * tensor) {
    static const bool off = ggml_cl_env_flag_zero("GGML_OPENCL_Q2_0_TRANS");
    if (off || tensor->type != GGML_TYPE_Q2_0 || backend_ctx->mul_mat.kernel_gemv_noshuffle_q2_0_f32 == nullptr ||
        !use_adreno_kernels(backend_ctx, tensor)) {
        return false;
    }
    const bool shape_ok = (tensor->ne[0] % 64 == 0) && (tensor->ne[1] % 4 == 0) &&
                          (tensor->ne[2] == 1) && (tensor->ne[3] == 1);
    const size_t texels = (size_t)(tensor->ne[0] / 16) * tensor->ne[1] / ggml_cl_q2_0_gemv_rows();
    return shape_ok && texels <= backend_ctx->image_max_buffer_size;
}

// The two WEIGHT images the q5_K Adreno path binds (q at nelem/8 pixels, qh at nelem/16).
// Only the GEMV branch of ggml_cl_mul_mat_q5_K_f32_adreno creates them -- every GEMM
// branch, dp4a included, reads the same bytes as plain __global buffers and images only
// the (tiny) activations. So this limit is a property of ONE branch, not of the tensor.
bool q5_K_weight_images_fit(const ggml_backend_opencl_context *backend_ctx, const ggml_tensor *tensor) {
    const size_t elem_num = ggml_nelements(tensor);
    return elem_num / 8  <= backend_ctx->image_max_buffer_size &&
           elem_num / 16 <= backend_ctx->image_max_buffer_size;
}

// A vocab-scale q5_K output head overflows the weight-image width (muse-glimmer-30B:
// 202048 x 6656 needs 168.1 M pixels against the X2-90 limit of 134.2 M), and declining
// the whole specialisation over it drops the head onto the generic GEMM. That path is so
// slow the shipping recipe pins the head to the CPU instead -- where a DFlash round pays
// it TWICE at 16 rows, once for the target verify and once for the drafter block, since
// the DFlash drafter has no output projection of its own and borrows the target's.
//
// GGML_OPENCL_Q5K_BIG_HEAD_GPU=1 keeps such a weight in the transposed layout so the
// batched shapes reach the dp4a GEMM; the GEMV branch checks the images itself and takes
// the GEMM instead when they do not fit.
//
// ⛔ MEASURED AND KEPT OFF. muse-glimmer-30B DFlash on X2-90, 9-prompt agentic harness:
// 18.04 -> 11.83 t/s (-34%). It does reach the dp4a GEMM -- placement verified, the
// 881.74 MiB CPU_REPACK buffer disappears and the OpenCL one grows by exactly that --
// and it beats the generic GEMM this guard used to fall back to (9.80 t/s), but it is
// still far behind the CPU. The drafter's block decode goes 54.2 -> 149.4 ms per call,
// i.e. the head runs at ~7.3 GB/s against the ~30 GB/s the CPU repack path gets.
// Three compounding reasons, so this is not one bad constant:
//   * the CPU arm is not naive -- llama.cpp repacks the head (CPU_REPACK) for ARM;
//   * the TARGET's verify batch is only ~7.4 wide (mean draft 6.35 + 1), so its head
//     falls below this path's ne1 > 8 dp4a gate and takes the slow base GEMM anyway;
//   * with the head on the GPU the logits must be copied back to the host every round
//     (~13 MB for the drafter's 16 rows alone); a CPU head leaves them already there.
// Kept because the guard split is correct on its own terms and the knob documents the
// result. DEFAULT OFF.
inline bool q5_K_big_head_gpu_optin() {
    static const bool on = []{
        const char * e = getenv("GGML_OPENCL_Q5K_BIG_HEAD_GPU");
        return e && e[0] && e[0] != '0';
    }();
    return on;
}

// GGML_OPENCL_Q5K_HEAD_SOA=<rows>: keep a weight with at least that many rows OUT of
// the transposed layout, so it lands on the plane-split kernels instead. 0 = off.
// DEFAULT 65536 -- a row count only an output head reaches.
//
// MEASURED on X2-90, on top of the row-aware K-split: Llama-3.2-3B UD-IQ1_S tg64
// 23.91 -> 24.49 (+2.4%), UD-IQ2_M 22.94 -> 23.45 (+2.2%), and that is exactly what
// the head's share predicts (4.40 ms/call at 10.8% of GPU busy, 61.5 -> 87.7 GB/s
// => ~3%). pp512 is NEUTRAL on both (618 -> 621, 682 -> 680), which is the direct
// confirmation that the head really is a GEMV during prefill too. Decode PPL 9.8306
// -> 9.8307, i.e. float summation order only.
//
// 🔴 RESIDUAL RISK, not measurable with llama-bench: a head between this threshold
// and the image limit (~349K rows at K=3072) that IS evaluated batched -- a
// spec-decode or MTP verify projects several draft rows through it -- loses the dp4a
// GEMM this layout feeds. Set GGML_OPENCL_Q5K_HEAD_SOA=0 for such a run. The one
// batched-head case that has been measured, muse-glimmer's 202048-row head, is
// already off this path because its weight images do not fit at all.
//
// Why a vocab-scale head is the case for it: the transposed layout exists to feed the
// batched dp4a GEMM, but an output head is a GEMV even during prefill -- only the last
// token's logits are computed -- so it never reaches the batched shapes, and at head
// scale the tuned GEMV is the SLOWER of the two. Measured on Llama-3.2-3B UD-IQ1_S,
// whose q5_K head is 128256 x 3072, against the 27B whose 248320-row head does NOT fit
// the weight images and therefore already takes the plane-split kernel:
//   gemv_noshuffle_q5_k_f32   61.5 GB/s  (after the row-aware K-split fix)
//   mul_mv_q5_K_f32_flat      87.7 GB/s  (27B head, shape-matched by role)
// i.e. the "images fit" case is the slow one, which is the wrong way round.
inline bool q5_K_head_soa(const ggml_tensor *tensor) {
    static const long thr = []{
        const char * e = getenv("GGML_OPENCL_Q5K_HEAD_SOA");
        return (e && e[0]) ? atol(e) : 65536L;
    }();
    return thr > 0 && tensor->ne[1] >= thr;
}

// Device default for the tiled-wide lm_head/embed GEMV layout: ON for X2E and A8X.
//
// These kernels were previously off everywhere on the grounds that they compute
// wrong values at multi-superblock K. They do not: that NMSE ~2 came from the
// backend having no get_tensor restore path for the tiled layout, so
// test-backend-ops (which builds its CPU reference by copying the weights back
// out of the backend) compared a correct GPU result against a reference
// dequantized from tiled bytes. With the restore path added, MUL_MAT passes with
// the tiled kernels on, unmodified, on both devices.
//
// Perf, Qwen3-4B-Q4_K_M (q6_K lm_head 151936x2560), tg128, matched pairs with
// alternating lead, tiled vs o4:
//
//     A8X   +11.9%   6/6 pairs positive, order bias -0.06% (16.93 vs 15.14 tok/s)
//     X2E    +6.9%   4/4 pairs positive, order bias -0.03% (35.24 vs 32.87 tok/s)
//
// Measure this one on a COLD device. These kernels are far more clock-sensitive
// than the o4 route they replace: on a heat-soaked A8X (CPU cap at 1.5-1.9 GHz)
// tiled pins at ~14.2 tok/s while o4 still makes ~14.9, which reads as a 4-5%
// LOSS and inverts the ranking. The same box, after a reboot and a gate that
// waits for policy6 to return to 4396800, reports the +11.9% above with no
// order bias. A7X regresses hard on this layout and stays off.
// GGML_OPENCL_{Q4K,Q6K}_GEMV_TILED forces either way (=0 off, any other value on).
//
// BRANCH-LOCAL DIVERGENCE (x2ue, 2026-09-04 upstream sync). Upstream defaults this
// ON for X2E and A8X on the numbers above. This branch keeps it OFF, pending a
// measurement, because the comparison upstream made no longer describes this tree:
// its +6.9%/+11.9% is tiled vs the o4 route, and since then x2ue has landed the
// flat q6_K eight-column cok+dp4a GEMM lm_head (1c3c6d970 / 3952a146d), which is
// what serves the long-vocab head here. use_q6k_tiled takes precedence over the
// flat path (see use_flat_gemv_for_large_m_q6_K below), so switching this on would
// silently move the lm_head off that kernel on exactly the target device. Turn it
// on with GGML_OPENCL_Q6K_GEMV_TILED=1 to A/B against the flat head, and flip the
// default here once that is measured on a cold X2E and A8X.
//
// The correctness half of upstream's change IS adopted: the get_tensor restore path
// for the tiled layout, which is what actually caused the NMSE ~2 the old comment
// here blamed on an Adreno miscompile.
inline bool tiled_gemv_default_on(const ggml_backend_opencl_context *backend_ctx) {
    GGML_UNUSED(backend_ctx);
    return false;
}
inline bool q6k_gemv_tiled_enabled(const ggml_backend_opencl_context *backend_ctx) {
    static const char * e = std::getenv("GGML_OPENCL_Q6K_GEMV_TILED");
    if (e && e[0] != '\0') {
        return e[0] != '0';
    }
    return tiled_gemv_default_on(backend_ctx);
}
bool use_q6k_tiled(const ggml_backend_opencl_context *backend_ctx, const ggml_tensor *tensor) {
    return q6k_gemv_tiled_enabled(backend_ctx) && tensor->type == GGML_TYPE_Q6_K &&
           tensor->ne[1] >= 32768 && tensor->ne[1] % 64 == 0 &&
           use_adreno_kernels(backend_ctx, tensor);
}
// q4_K analog of the tiled-wide lm_head/embed GEMV (GGML_OPENCL_Q4K_GEMV_TILED forces
// either way: =0 off, else on). Same gate. On by default on X2E and X1E: unlike q6_K, there
// is no flat multi-column q4_K head kernel for it to displace. On X1E the flat q4_K GEMV
// runs a vocab head once per column (9.8 ms at ne1 = 1, 78 ms at 8 on gemma-4-E4B); the
// tiled path takes that to 5.2 / 22 ms and is what lets X1E keep the head on the GPU.
bool q4k_gemv_tiled_enabled(const ggml_backend_opencl_context *backend_ctx) {
    static const char * e = std::getenv("GGML_OPENCL_Q4K_GEMV_TILED");
    if (e && e[0] != '\0') {
        return e[0] != '0';
    }
    // Adreno 850 (driver 0891.17.1): the plain layout streams a 262144 x 2560 head at
    // ~64 GB/s against ~86 GB/s up to M = 20480 (the K-step stride grows with M); tiled
    // runs it at ~86 GB/s. gemma-4-E4B decode +0.3..1.5%, pp512 and PPL unchanged.
    return backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E ||
           backend_ctx->adreno_gen == ADRENO_GPU_GEN::X1E || backend_ctx->adreno_850 ||
           tiled_gemv_default_on(backend_ctx);
}
bool use_q4k_tiled(const ggml_backend_opencl_context *backend_ctx, const ggml_tensor *tensor) {
    return q4k_gemv_tiled_enabled(backend_ctx) && tensor->type == GGML_TYPE_Q4_K &&
           tensor->ne[1] >= 32768 && tensor->ne[1] % 64 == 0 &&
           use_adreno_kernels(backend_ctx, tensor);
}

static inline bool flat_large_m_enabled() {
    static const char * e = getenv("GGML_OPENCL_FLAT_LARGE_M");
    static const bool en = e != nullptr && atoi(e) != 0;
    return en;
}

// 🔴 BRANCH-LOCAL DIVERGENCE, q4_K ONLY (2026-09-07). The opt-in above is justified by a
// measurement on a **q6_K** head (Qwen3-4B-Q4_K_M, q6_K lm_head 151936x2560), but it also
// gates the **q4_K** predicate, and that shape behaves the opposite way.
//
// gemma-4-E4B-it-Q4_K_M ties its head to token_embd, which is q4_K [2560, 262144] -- a
// different type AND a different vocab from what upstream measured. Flat vs o4 there,
// tg32, 5 separate processes each (no overlap):
//
//     X2-90   o4 25.26-26.55 (med 25.45)  ->  flat 29.29-29.61 (med 29.54)   +16.1%
//     840     o4 13.19-15.62              ->  flat 15.58-15.61               neutral, tighter
//     X1-85   o4 med 18.79                ->  flat med 18.79                 neutral
//
// So keeping the q4_K path off cost 16% of decode on this model for a conclusion drawn from
// a q6_K head. q6_K KEEPS the opt-in (flat_large_m_enabled above) -- upstream's numbers do
// describe that type, and every q6_K-head model we have is unaffected by this.
// GGML_OPENCL_FLAT_LARGE_M forces either way for BOTH types (=0 off, any other value on).
static inline bool flat_large_m_q4k_enabled() {
    static const char * e = getenv("GGML_OPENCL_FLAT_LARGE_M");
    if (e && e[0] != '\0') {
        return e[0] != '0';
    }
    return true;
}
bool enable_adreno_trans_weight_q5_K(const ggml_backend_opencl_context *backend_ctx, const ggml_tensor *tensor) {
    if (!use_adreno_kernels(backend_ctx, tensor)) {
        return false;
    }

    // Checked before the image-fit test so the upload layout and every dispatch that
    // asks this question stay in agreement -- they all route through here.
    if (q5_K_head_soa(tensor)) {
        return false;
    }

    // Upstream #28402: the packed q5_K weight layout assumes these shape multiples, and a
    // weight that does not meet them must not take the transposed route at all. Kept as its
    // own early return rather than folded into the image-fit test below, because it is a
    // CORRECTNESS guard and must still hold when q5_K_big_head_gpu_optin() waives that test.
    if (tensor->ne[0] % 32 != 0 || tensor->ne[1] % 4 != 0 ||
        tensor->ne[2] != 1 || tensor->ne[3] != 1) {
        return false;
    }

    // Read once per process (a static env), so the set_tensor layout and the dispatch
    // below can never disagree about which layout the weight is in.
    return q5_K_weight_images_fit(backend_ctx, tensor) || q5_K_big_head_gpu_optin();
}

// Whether a bin weight layout is on: GGML_OPENCL_<type>_BIN=0 / =1 decides where set,
// otherwise it is on for the X2E, the generation its speculative-verify and decode paths
// were measured on, and for the X1E, where it is the only layout the prefill GEMMs read
// (X1-85: pp512 2.0-2.4x, tg128 -4..-17%), and off elsewhere.
static bool ggml_cl_bin_layout_on(const ggml_backend_opencl_context * backend_ctx, const char * env, bool coopmat = false,
                                  bool a8x = false) {
    const char * v = getenv(env);
    if (v != nullptr && v[0] != '\0') {
        return v[0] != '0';
    }
    // The 850's coopmat GEMM reads the bin layout. On the A8X parts (840) the bin layout is on
    // only for the types whose decode GEMV over it is measured there (q4_0, q4_K).
    return backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E || backend_ctx->adreno_gen == ADRENO_GPU_GEN::X1E ||
           coopmat || (a8x && backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X);
}

// The noshuffle q4_K GEMV binds the whole weight as one image1d_buffer of
// ne00*ne01/8 uint texels (two 4-bit weights per byte, four bytes per texel).
// A vocab-scale weight can exceed CL_DEVICE_IMAGE_MAX_BUFFER_SIZE, and that
// clCreateImage sits under CL_CHECK, so it aborts the process rather than
// falling back.
static inline bool q4_K_weight_image_fits(const ggml_backend_opencl_context *backend_ctx, const ggml_tensor *tensor) {
    const size_t texels = (size_t) ggml_nelements(tensor) / 8;
    return texels != 0 && texels <= backend_ctx->image_max_buffer_size;
}

bool use_flat_gemv_for_large_m_q4_K(const ggml_backend_opencl_context *backend_ctx, const ggml_tensor *tensor) {
    // Upstream #28402: the noshuffle/packed route cannot represent a weight whose ne1 is
    // not a multiple of 4, so the flat GEMV is the only correct option there. A CORRECTNESS
    // escape, so it sits above the large-M perf gate -- the same ordering rule the
    // image-fit check below is documented with.
    if (tensor->ne[1] % 4 != 0 && tensor->ne[2] == 1 && tensor->ne[3] == 1) {
        return true;
    }

    // gemv_noshuffle variant perf drops for large M, use flat variant for large M.
    // threshold is well above typical hidden/FFN dims, but below typical vocab sizes.
    // note that this forces large M weights to use LM GEMM.
    // EXCEPT when this branch's tiled-canonical lm_head/embed layout is active: the
    // weight is converted to the 64-row tiled layout, which the flat gemv would
    // misread as garbage. use_q4k_tiled owns these large-M weights, so defer to it.
    const bool large_m = tensor->ne[1] >= 32768 && tensor->ne[2] == 1 && tensor->ne[3] == 1
                         && !use_q4k_tiled(backend_ctx, tensor);
    if (!large_m) {
        return false;
    }
    // NOTE on ordering, as in use_flat_gemv_for_large_m_q6_K: the image-fit escape is a
    // CORRECTNESS guard, not a performance one, so it must be reachable regardless of
    // the perf gate. It therefore sits before it. A weight whose image does not fit has
    // no working noshuffle route at all -- the GEMV's clCreateImage fails and CL_CHECK
    // aborts -- so the flat path is the only option.
    if (!q4_K_weight_image_fits(backend_ctx, tensor)) {
        return true;
    }
    // q4_K uses its OWN default (ON); q6_K keeps upstream's opt-in. See
    // flat_large_m_q4k_enabled() for the measurement that separates them.
    return flat_large_m_q4k_enabled();
}

bool use_flat_gemv_for_large_m_q6_K(const ggml_backend_opencl_context *backend_ctx, const ggml_tensor *tensor) {
    // NOTE on ordering: the ne01 % 128 escape below is a CORRECTNESS guard, not a
    // performance one, so it must be reachable regardless of flat_large_m_enabled().
    // The opt-in gate therefore sits after it, and after the tiled deferral.
    // gemv_noshuffle variant perf drops for large M, use flat variant for large M.
    // threshold is well above typical hidden/FFN dims, but below typical vocab sizes.
    // q6_K flat gemv is worse for smaller K; 2048 seems to be a reasonable threshold.
    // note that this forces large M weights to use LM GEMM.
    // When this branch's tiled-canonical lm_head/embed layout is active, the weight is
    // converted to the 64-row tiled layout, which the flat gemv would misread as
    // garbage. use_q6k_tiled owns these large-M weights (it requires ne01 % 64 == 0,
    // so it never claims an odd-vocab weight), so defer to it first.
    if (use_q6k_tiled(backend_ctx, tensor)) {
        return false;
    }
    // The noshuffle (transposed-weight) layout packs 2 rows per 32-bit texel and the
    // gemv reads it with a ne01/2 texel stride and an exact-cover dispatch of
    // ceil(ne01/2 / 64)*64 work-items with no store guard; the gemm uses 4-row tiles.
    // It is therefore only correct for ne01 % 128 == 0: an odd ne01 (e.g. granitemoe
    // lm_head [1536, 49155] -- odd vocab) truncates the texel stride, misaligning every
    // odd column of the transposed layout (gross garbage) and dropping the last row;
    // other non-multiples over-dispatch and write past the end of dst. Route such
    // tensors to the flat GEMV + regular convert; the matching GEMM (ne1>1) falls back
    // to CPU (see supports_op). All standard even-vocab/hidden dims are multiples of
    // 128 and keep the noshuffle path.
    if ((tensor->ne[1] % 128 != 0) && tensor->ne[2] == 1 && tensor->ne[3] == 1) {
        return true;
    }

    // GGML_OPENCL_Q6K_LMHEAD_NOSHUFFLE=1 keeps the vocab-scale weight in the noshuffle
    // layout. Kept as an A/B switch: the flat layout has its own eight-column cok+dp4a
    // GEMM for the speculative verify width, so the switch now only costs the batch-1
    // flat GEMV.
    static const bool lmhead_noshuffle = []{
        const char * e = getenv("GGML_OPENCL_Q6K_LMHEAD_NOSHUFFLE");
        return e && atoi(e) != 0;
    }();
    if (lmhead_noshuffle) {
        return false;
    }

    // A6X: the 8-output noshuffle GEMV takes the vocab-scale weight
    if (backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_o8 != nullptr) {
        return false;
    }

    // The gemv_noshuffle slowdown tracks TOTAL weight size, not ne0 alone; ne0 >= 2048 is a
    // proxy for "large weight" that misses a narrow-hidden vocab-scale lm_head.
    // Add a direct size escape so such weights also take the flat path, without changing
    // which weights ne0 >= 2048 already routes there.
    // The size escape is not taken on the A7X since its compiler miscompiles the flat K-quant GEMV
    return tensor->ne[1] >= 32768
        && (tensor->ne[0] >= 2048 || (backend_ctx->adreno_gen != ADRENO_GPU_GEN::A7X && ggml_nbytes(tensor) >= (256ull << 20)))
        && tensor->ne[2] == 1 && tensor->ne[3] == 1;
}

bool ggml_cl_top_k_plan_for(ggml_backend_opencl_context * backend_ctx,
                                   int ncols, int k, ggml_cl_top_k_plan * out) {
    if (backend_ctx->argsort.kernel_top_k_unmap == nullptr) {
        return false;
    }
    // Widest row the stage-2 argsort can rank in one workgroup.
    const int sort_cap = (int)backend_ctx->get_kernel_workgroup_size(backend_ctx->argsort.kernel_argsort_f32_i32);
    if (sort_cap <= 0) {
        return false;
    }

    const std::pair<cl_kernel, int> variants[2] = {
        { backend_ctx->argsort.kernel_top_k_tile_16, 16 },
        { backend_ctx->argsort.kernel_top_k_tile_32, 32 },
    };

    for (const auto & v : variants) {
        if (v.first == nullptr) {
            continue;
        }
        int block = (int)backend_ctx->get_kernel_workgroup_size(v.first);
        if (block <= 0) {
            continue;
        }
        // Power of two: the stage-1 reduction halves the workgroup.
        int b = 1;
        while (b * 2 <= block && b < 256) { b *= 2; }
        block = b;

        const long tile_w = (long)block * v.second;
        const int  ntiles = (int)((ncols + tile_w - 1) / tile_w);
        const long ncand  = (long)ntiles * k;

        // Stage 2 pads to a power of two, so that is what has to fit.
        long padded = 1;
        while (padded < ncand) { padded *= 2; }
        if (padded > sort_cap) {
            continue;
        }
        out->tile_kernel    = v.first;
        out->items_per_lane = v.second;
        out->block          = block;
        out->ntiles         = ntiles;
        out->ncand          = (int)ncand;
        return true;
    }
    return false;
}

bool use_q4_0_bin_kernels(const ggml_backend_opencl_context *backend_ctx, const ggml_tensor *tensor) {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    // Default ON on the X2E where the bin kernels load (see ggml_cl_bin_layout_on); =0 keeps the
    // noshuffle layout.
    // The bin GEMM wins prefill (gemma-4-E4B q4_0 pp512 +48% on the X2-90), and decode and the
    // speculative verify widths run this backend's own kernels over the bin plane, at or above
    // the noshuffle layout's speed. Read once: set_tensor and the dispatch must agree.
    static const bool enabled = ggml_cl_bin_layout_on(backend_ctx, "GGML_OPENCL_Q4_0_BIN",
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_coopmat != nullptr, /*a8x=*/true);
    if (!enabled) {
        return false;
    }
    // The fusion and megakernel guards ask this of weights of any type.
    if (tensor->type != GGML_TYPE_Q4_0) {
        return false;
    }
    if (!backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_32b_trans ||
        !(backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_32b_trans_ila_a8_bin ||
          backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_32b_trans_ila_a7_bin ||
          (backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_coopmat && !backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_coopmat_q16))) {
        return false;
    }
    // The bin kernels transpose and multiply one 2-D matrix; a stacked weight keeps the
    // regular layout.
    return tensor->ne[2] == 1 && tensor->ne[3] == 1 &&
           (tensor->ne[0] % 32 == 0) && (tensor->ne[1] % 64 == 0);
#else
    GGML_UNUSED(backend_ctx);
    GGML_UNUSED(tensor);
    return false;
#endif
}

bool use_q4_k_bin_kernels(const ggml_backend_opencl_context *backend_ctx, const ggml_tensor *tensor) {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    // Default ON on the X2E where the bin kernels load (see ggml_cl_bin_layout_on); =0 keeps the
    // noshuffle layout.
    // The bin GEMM wins prefill by 40%+ on gemma-4-E4B Q4_K_M (X2-90), and the speculative
    // verify widths run this backend's cooperative-K GEMMs over the bin plane rather than the
    // bin GEMM padded to its tile (MTP k=7 52.6 -> 53.9 t/s). Read once: set_tensor and the
    // dispatch must agree on the layout.
    static const bool enabled = ggml_cl_bin_layout_on(backend_ctx, "GGML_OPENCL_Q4_K_BIN",
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_coopmat != nullptr, /*a8x=*/true);
    if (!enabled) {
        return false;
    }
    // The fusion and megakernel guards ask this of weights of any type.
    if (tensor->type != GGML_TYPE_Q4_K) {
        return false;
    }
    if (!backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_32b_trans ||
        !(backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_32b_trans_ila_a8_bin ||
          backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_32b_trans_ila_a7_bin ||
          (backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_coopmat && !backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_coopmat_q16))) {
        return false;
    }
    // The bin kernels transpose and multiply one 2-D matrix; a stacked weight keeps the
    // regular layout.
    return tensor->ne[2] == 1 && tensor->ne[3] == 1 &&
           (tensor->ne[0] % 256 == 0) && (tensor->ne[1] % 64 == 0) &&
           !use_q4k_tiled(backend_ctx, tensor) && !use_flat_gemv_for_large_m_q4_K(backend_ctx, tensor);
#else
    GGML_UNUSED(backend_ctx);
    GGML_UNUSED(tensor);
    return false;
#endif
}

bool use_q5_k_bin_kernels(const ggml_backend_opencl_context *backend_ctx, const ggml_tensor *tensor) {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    // Default ON on the X2E where the bin kernels load (see ggml_cl_bin_layout_on), and where
    // the 850's coopmat GEMM loaded (it reads the bin layout); =0 keeps the noshuffle layout.
    // The bin GEMM wins prefill (Qwen3.5-4B Q4_K_M pp512 +18% on the X2-90); the verify widths
    // run this backend's eight-column cooperative-K kernel over the bin plane.
    // Read once: set_tensor and the dispatch must agree.
    static const bool enabled = ggml_cl_bin_layout_on(backend_ctx, "GGML_OPENCL_Q5_K_BIN",
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_coopmat != nullptr);
    if (!enabled) {
        return false;
    }
    if (tensor->type != GGML_TYPE_Q5_K) {
        return false;
    }
    if (!backend_ctx->mul_mat.kernel_gemv_noshuffle_q5_k_f32_32b_trans ||
        !(backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_32b_trans_ila_a8_bin ||
          backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_32b_trans_ila_a7_bin ||
          backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_coopmat)) {
        return false;
    }
    return (tensor->ne[0] % 256 == 0) && (tensor->ne[1] % 64 == 0) &&
           tensor->ne[2] == 1 && tensor->ne[3] == 1;
#else
    GGML_UNUSED(backend_ctx);
    GGML_UNUSED(tensor);
    return false;
#endif
}

cl_kernel ggml_cl_fa_kq_p8_dk512(ggml_backend_opencl_context * backend_ctx);

bool use_q6_k_bin_kernels(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * tensor) {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    // Default ON on the X2E where the bin kernels load (see ggml_cl_bin_layout_on); =0 keeps the
    // noshuffle layout.
    // As for q4_K above: the bin GEMM for prefill, this backend's eight-column dp4a GEMM over
    // the bin plane for the verify widths. Read once: set_tensor and the dispatch must agree.
    static const bool enabled = ggml_cl_bin_layout_on(backend_ctx, "GGML_OPENCL_Q6_K_BIN",
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_f32_coopmat != nullptr);
    if (!enabled) {
        return false;
    }
    // The fusion and megakernel guards ask this of weights of any type.
    if (tensor->type != GGML_TYPE_Q6_K) {
        return false;
    }
    if (!backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_k_f32_32b_trans ||
        !(backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_f32_32b_trans_ila_a8_bin ||
          backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_f32_32b_trans_ila_a7_bin ||
          backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_f32_coopmat)) {
        return false;
    }
    // The bin kernels transpose and multiply one 2-D matrix; a stacked weight keeps the
    // regular layout.
    return tensor->ne[2] == 1 && tensor->ne[3] == 1 &&
           (tensor->ne[0] % 256 == 0) && (tensor->ne[1] % 64 == 0) &&
           !use_q6k_tiled(backend_ctx, tensor) && !use_flat_gemv_for_large_m_q6_K(backend_ctx, tensor);
#else
    GGML_UNUSED(backend_ctx);
    GGML_UNUSED(tensor);
    return false;
#endif
}

bool ggml_cl_is_q8_0_soa(const ggml_tensor * tensor) {
    if (tensor == nullptr || tensor->type != GGML_TYPE_Q8_0 || tensor->buffer == nullptr) {
        return false;
    }
    auto * ctx = (ggml_backend_opencl_buffer_context *) tensor->buffer->context;
    if (ctx == nullptr) {
        return false;
    }
    const ggml_tensor * key = tensor->view_src != nullptr ? tensor->view_src : tensor;
    return ctx->q8_0_soa_tensors.count(key) > 0;
}

// check if a Q4_0 tensor has been SOA'ed in set_tensor
// we store SOA'ed tensors in a map in set_tensor, check against that map
// MoE expert stacks (3-D / 4-D) of the IQ types MUL_MAT_ID serves stay AoS blocks: the expert
// GEMV and GEMM read ggml's block layout. 2-D weights keep the flat layout. A view resolves to
// the tensor it views, so a slice of an expert stack is AoS too.
bool ggml_cl_iq_moe_aos(const ggml_tensor * tensor) {
    if (tensor->view_src) {
        tensor = tensor->view_src;
    }
    switch (tensor->type) {
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
            return tensor->ne[2] > 1 || tensor->ne[3] > 1;
        default:
            return false;
    }
}

bool ggml_cl_is_q4_0_soa(const ggml_tensor * tensor) {
    if (tensor == nullptr || tensor->type != GGML_TYPE_Q4_0 || tensor->buffer == nullptr) {
        return false;
    }
    auto * ctx = (ggml_backend_opencl_buffer_context *) tensor->buffer->context;
    if (ctx == nullptr) {
        return false;
    }
    const ggml_tensor * key = tensor->view_src != nullptr ? tensor->view_src : tensor;
    return ctx->q4_0_soa_tensors.count(key) > 0;
}

// The AoS decode GEMVs read their quant bytes one uchar at a time, which costs
// more than the arithmetic around them. IQ_MV_VEC=1 reads them through vloadn.
// GGML_OPENCL_IQ_MV_VEC=0 restores the scalar loads for an A/B from one binary.
static int ggml_cl_iq_mv_vec() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ_MV_VEC", 1);
    return v;
}

// The quantized l4_lm GEMM stages both tiles in local memory as float. It is
// occupancy bound on local-memory CAPACITY (that is what BK 32->16 bought,
// +24.6%), so staging them as half halves the footprint again.
//
// X2-class only, and for the same reason as the IQ4_XS plane split: measured on
// Llama-3.2-3B, an X2-90 gains 13-15% (Q2_K 217->250, Q3_K_M 294->334, IQ3_M
// 240->273) while an X1 LOSES 11% (IQ4_XS 99.9 -> 88.9). Occupancy headroom is
// not a portable property. PPL is unmoved on X2 (10.4207 -> 10.4149).
static bool ggml_cl_lm_half(const ggml_backend_opencl_context * backend_ctx) {
    static const char * const e = getenv("GGML_OPENCL_LM_HALF");
    if (e && *e) {
        return atoi(e) != 0;
    }
    return backend_ctx->adreno_x2_class();
}


std::string ggml_opencl_make_compile_opts(ggml_backend_opencl_context *backend_ctx, bool fast_math) {
    auto opencl_c_std =
        std::string("CL") + std::to_string(backend_ctx->opencl_c_version.major) + "." + std::to_string(backend_ctx->opencl_c_version.minor);
    std::string compile_opts = std::string("-cl-std=") + opencl_c_std;

    // GGML_OPENCL_NO_FAST_MATH=1 keeps the math flags off. -cl-finite-math-only in
    // particular lets the compiler assume no inf or NaN, so an inf result under it
    // is undefined - worth being able to take out when chasing one.
    static const bool no_fast_math = getenv("GGML_OPENCL_NO_FAST_MATH") != nullptr;
    if (fast_math && !no_fast_math) {
        compile_opts += " -cl-mad-enable -cl-unsafe-math-optimizations"
                        " -cl-finite-math-only -cl-fast-relaxed-math";
    }

    // The AoS decode GEMVs read their quant bytes through vloadn rather than one
    // uchar at a time; GGML_OPENCL_IQ_MV_VEC=0 puts the scalar loads back so the
    // two can be A/B'd from one binary.
    compile_opts += " -DIQ_MV_VEC=" + std::to_string(ggml_cl_iq_mv_vec());
    compile_opts += " -DLM_HALF="   + std::to_string(ggml_cl_lm_half(backend_ctx) ? 1 : 0);

    // GGML_OPENCL_OPT_DISABLE=1 builds every kernel unoptimised. Slow; for telling a
    // codegen bug apart from a source bug.
    static const bool opt_disable = getenv("GGML_OPENCL_OPT_DISABLE") != nullptr;
    if (opt_disable) {
        compile_opts += " -cl-opt-disable";
    }

    if (backend_ctx->adreno_use_large_buffer) {
        compile_opts += " -qcom-enable-large-buffer ";
    }
    // Adreno compilers before E031.38 take get_group_id() as 16 bits in 64-bit address math
    if (backend_ctx->gpu_family == GPU_FAMILY::ADRENO &&
        backend_ctx->adreno_cl_compiler_version.type == E031 &&
        !backend_ctx->adreno_cl_compiler_version.newer_than_or_same(E031, 38, 0, 0)) {
        compile_opts += " -Dget_group_id(d)=(get_group_id(d)+get_global_offset(d))";
    }

    // The older Adreno compilers (A7X / E031.41, and the A6X / E031.38) do not declare the
    // KHR-name sub_group_shuffle_xor, so the kernels that use it remap to the qcom builtin.
    // Newer Adreno compilers do declare it and must build the original source.
    //
    // The A6X is included deliberately: this file's kernels call sub_group_shuffle_xor in
    // several places, and without the remap those programs fail to COMPILE on that part.
    if (backend_ctx->adreno_gen == ADRENO_GPU_GEN::A7X ||
        backend_ctx->adreno_gen == ADRENO_GPU_GEN::A6X) {
        compile_opts += " -DADRENO_OLD_COMPILER=1";
    }

    return compile_opts;
}

// Not every device exposes every channel order for an image1d_buffer, and
// clCreateImage failing inside CL_CHECK would abort the process at init. Ask
// first, once, and let the caller decline instead.
// An image1d_buffer view of an activation tensor, for the decode GEMVs whose
// activation read is wave-uniform (every lane of a subgroup reads the same
// address). One CL_RGBA/CL_FLOAT texel is exactly the float4 those kernels load,
// and the view is over src1's OWN buffer, so there is no copy and no pre-pass.
//
// Returns nullptr when the shape cannot be expressed as whole texels; callers
// pass their grid image instead, since the kernel argument must be a valid image
// either way, and the kernel ignores it when its AIMG define is 0.
// *tex_off receives the texel index of the tensor's first element.
cl_mem ggml_cl_activation_image(ggml_backend_opencl_context * backend_ctx,
                                       cl_mem buf, cl_ulong offset1,
                                       int ne10, int ne11, cl_uint * tex_off) {
    *tex_off = 0;
    if ((offset1 % 16) != 0 || (ne10 % 4) != 0) {
        return nullptr;
    }
    const size_t texels = (size_t)(offset1 / 16) + (size_t)ne11 * (size_t)(ne10 / 4);
    if (texels == 0 || texels > backend_ctx->image_max_buffer_size) {
        return nullptr;
    }
    cl_image_format fmt = { CL_RGBA, CL_FLOAT };
    cl_image_desc   desc;
    memset(&desc, 0, sizeof(desc));
    desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    desc.image_width = texels;
    desc.buffer      = buf;
    cl_int err = CL_SUCCESS;
    cl_mem img = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &fmt, &desc, NULL, &err);
    if (err != CL_SUCCESS) {
        return nullptr;
    }
    *tex_off = (cl_uint)(offset1 / 16);
    return img;
}

void load_cl_kernels(ggml_backend_opencl_context * backend_ctx) {
    if (backend_ctx->kernels_loaded) {
        return;
    }


    // compiler options for general kernels (normally already set by ggml_cl_init)
    if (backend_ctx->kernel_compile_opts.empty()) {
        backend_ctx->kernel_compile_opts = ggml_opencl_make_compile_opts(backend_ctx);
    }
    const std::string compile_opts = backend_ctx->kernel_compile_opts;

    GGML_LOG_INFO("ggml_opencl: loading OpenCL kernels");
    ggml_cl_load_kernels_add(backend_ctx);
    ggml_cl_load_kernels_add_id(backend_ctx);
    ggml_cl_load_kernels_tri(backend_ctx);
    ggml_cl_load_kernels_fill(backend_ctx);
    ggml_cl_load_kernels_arange(backend_ctx);
    ggml_cl_load_kernels_clamp(backend_ctx);
    ggml_cl_load_kernels_cpy(backend_ctx);
    ggml_cl_load_kernels_repack(backend_ctx);
    ggml_cl_load_kernels_diag(backend_ctx);
    ggml_cl_load_kernels_gelu(backend_ctx);
    ggml_cl_load_kernels_glu(backend_ctx);
    ggml_cl_load_kernels_get_rows(backend_ctx);
    ggml_cl_load_kernels_solve_tri(backend_ctx);
    ggml_cl_load_kernels_im2col(backend_ctx);
    ggml_cl_load_kernels_im2col_3d(backend_ctx);
    ggml_cl_load_kernels_col2im_1d(backend_ctx);
    ggml_cl_load_kernels_pool_1d(backend_ctx);
    ggml_cl_load_kernels_conv_transpose_1d(backend_ctx);
    ggml_cl_load_kernels_pool_2d(backend_ctx);
    ggml_cl_load_kernels_roll(backend_ctx);
    ggml_cl_load_kernels_mul_mat(backend_ctx);
    ggml_cl_load_kernels_mul(backend_ctx);
    ggml_cl_load_kernels_norm(backend_ctx);
    ggml_cl_load_kernels_relu(backend_ctx);
    ggml_cl_load_kernels_rms_norm(backend_ctx);
    ggml_cl_load_kernels_l2_norm(backend_ctx);
    ggml_cl_load_kernels_rope(backend_ctx);
    ggml_cl_load_kernels_scale(backend_ctx);
    ggml_cl_load_kernels_silu(backend_ctx);
    ggml_cl_load_kernels_soft_max(backend_ctx);
    ggml_cl_load_kernels_div(backend_ctx);
    ggml_cl_load_kernels_sqr(backend_ctx);
    ggml_cl_load_kernels_sqrt(backend_ctx);
    ggml_cl_load_kernels_mean(backend_ctx);
    ggml_cl_load_kernels_sub(backend_ctx);
    ggml_cl_load_kernels_dsv4_hc(backend_ctx);
    ggml_cl_load_kernels_sum_rows(backend_ctx);
    ggml_cl_load_kernels_sum(backend_ctx);
    ggml_cl_load_kernels_cumsum(backend_ctx);
    ggml_cl_load_kernels_sigmoid(backend_ctx);
    ggml_cl_load_kernels_group_norm(backend_ctx);
    ggml_cl_load_kernels_repeat(backend_ctx);
    ggml_cl_load_kernels_pad(backend_ctx);
    ggml_cl_load_kernels_tanh(backend_ctx);
    ggml_cl_load_kernels_neg(backend_ctx);
    ggml_cl_load_kernels_exp(backend_ctx);
    ggml_cl_load_kernels_expm1(backend_ctx);
    ggml_cl_load_kernels_abs(backend_ctx);
    ggml_cl_load_kernels_xielu(backend_ctx);
    ggml_cl_load_kernels_softplus(backend_ctx);
    ggml_cl_load_kernels_upscale(backend_ctx);
    ggml_cl_load_kernels_concat(backend_ctx);
    ggml_cl_load_kernels_timestep_embedding(backend_ctx);
    ggml_cl_load_kernels_set_rows(backend_ctx);
    ggml_cl_load_kernels_conv_2d(backend_ctx);
    ggml_cl_load_kernels_conv_2d_dw(backend_ctx);
    ggml_cl_load_kernels_conv_3d(backend_ctx);
    ggml_cl_load_kernels_ssm_conv(backend_ctx);
    ggml_cl_load_kernels_ssm_scan(backend_ctx);
    ggml_cl_load_kernels_gated_delta_net(backend_ctx);
    ggml_cl_load_kernels_lightning_indexer(backend_ctx);
    ggml_cl_load_kernels_top_k(backend_ctx);
    ggml_cl_load_kernels_top_k_mask(backend_ctx);
    ggml_cl_load_kernels_mul_mat_id(backend_ctx);
    ggml_cl_load_kernels_mul_mat_adreno(backend_ctx);
    ggml_cl_load_kernels_unary_ext(backend_ctx);
    ggml_cl_load_kernels_nop(backend_ctx);
    ggml_cl_load_kernels_dup(backend_ctx);
    ggml_cl_load_kernels_cont(backend_ctx);
    ggml_cl_load_kernels_reshape(backend_ctx);
    ggml_cl_load_kernels_view(backend_ctx);
    ggml_cl_load_kernels_permute(backend_ctx);
    ggml_cl_load_kernels_transpose(backend_ctx);
    ggml_cl_load_kernels_set(backend_ctx);
    ggml_cl_load_kernels_flash_attn(backend_ctx);
    ggml_cl_load_kernels_unpack(backend_ctx);
    GGML_LOG_CONT("\n");
    backend_ctx->kernels_loaded = true;
}
