#include "../cl-common.h"
#include "../ops.h"

#include <climits>

// Build one of the plane-split decode-GEMV programs and narrow its NSG until
// every GEMV it exports accepts a 64*NSG workgroup on this device.
//
// NSG is a compile-time define -- it sizes the local reduction array -- so a
// CL_INVALID_WORK_GROUP_SIZE refusal cannot be repaired at dispatch; the program
// has to be built again. Probe EVERY "kernel_mul_mv_*" the program exports and
// take the narrowest fit: they share the define but not the register count, so
// the plain kernel fitting says nothing about the texture, fused or split-K
// ones. Kernels that are not GEMVs (the grid exporters) are dispatched at their
// own size and are deliberately skipped -- narrowing on them would be
// pessimistic for no reason.
//
// The result goes on the context, and every dispatch site reads it from there
// rather than the requested value; see ggml_cl_nsg_fit for what this cost when
// only one site did.
static cl_program ggml_cl_build_mv_program_nsg(ggml_backend_opencl_context * backend_ctx,
                                               const char * kernel_src,
                                               const std::string & opts_base,
                                               const char * nsg_define,
                                               int nsg_req,
                                               int * nsg_eff_out) {
    int nsg_eff = nsg_req < 1 ? 1 : nsg_req;
    for (;;) {
        const std::string opts =
            opts_base + " -D" + nsg_define + "=" + std::to_string(nsg_eff);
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
            // The returned length counts the terminator; drop it so the last
            // name does not come back with a trailing NUL attached.
            while (!names.empty() && names.back() == 0) { names.pop_back(); }
        }

        int fit = nsg_eff;
        for (size_t b = 0, e; b < names.size(); b = e + 1) {
            e = names.find(';', b);
            if (e == std::string::npos) { e = names.size(); }
            const std::string kn = names.substr(b, e - b);
            if (kn.compare(0, 14, "kernel_mul_mv_") != 0) {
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

// Row-split decode KQ (kernel_mul_mat_f16_f32_l4_x8_gqa8_rs_img) in place of _x8_gqa4_img.
// Measured on the Adreno 850 only: 2.3x at n_kv 4096 and 2.4x at 8192. The 840 loses with
// it (up to -50% at n_kv 2048), so it stays off elsewhere. GGML_OPENCL_KQ_ROWSPLIT=0/1
// overrides.
bool ggml_cl_kq_rowsplit_on(const ggml_backend_opencl_context * backend_ctx) {
    static const char * env = getenv("GGML_OPENCL_KQ_ROWSPLIT");
    if (env && env[0]) {
        return env[0] != '0';
    }
    return adreno_art_compiler_quirks(backend_ctx);
}


// Fill a device buffer from a grid table compiled into `prog` and wrap it in an
// image1d_buffer. Running an export kernel rather than duplicating the table on the
// host means the image can never drift from what the GEMV compiles against.
static void ggml_cl_make_grid_image(ggml_backend_opencl_context * backend_ctx,
                                    cl_program prog, const char * export_name,
                                    size_t n_uints, cl_mem * out_buf, cl_mem * out_img) {
    if (*out_img) {
        return;
    }
    cl_int err;
    cl_kernel k;
    CL_CHECK((k = clCreateKernel(prog, export_name, &err), err));
    CL_CHECK((*out_buf = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE,
                                        n_uints * sizeof(cl_uint), NULL, &err), err));
    CL_CHECK(clSetKernelArg(k, 0, sizeof(cl_mem), out_buf));
    size_t gws = n_uints;
    size_t lws = 64;
    CL_CHECK(clEnqueueNDRangeKernel(backend_ctx->queue, k, 1, NULL, &gws, &lws, 0, NULL, NULL));
    CL_CHECK(clFinish(backend_ctx->queue));
    CL_CHECK(clReleaseKernel(k));

    cl_image_format fmt = { CL_R, CL_UNSIGNED_INT32 };
    cl_image_desc   desc;
    memset(&desc, 0, sizeof(desc));
    desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    desc.image_width = n_uints;
    desc.buffer      = *out_buf;
    CL_CHECK((*out_img = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY,
                                       &fmt, &desc, NULL, &err), err));
}

// Read the IQ2_S qs and signs planes through those images in the split-K decode
// GEMV. Off by default until measured.
static int ggml_cl_iq2s_mv_wimg(void) {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ2S_MV_WIMG", 0);
    return v;
}

void ggml_cl_load_kernels_mul_mat(ggml_backend_opencl_context * backend_ctx) {
    cl_int err;
    const std::string & compile_opts = backend_ctx->kernel_compile_opts;

    // GGML_OPENCL_IQ_OPT_DISABLE=1 builds only the IQ grid GEMVs unoptimised.
    // Applying -cl-opt-disable to every program segfaults the Adreno compiler.
    static const bool iq_opt_disable = getenv("GGML_OPENCL_IQ_OPT_DISABLE") != nullptr;
    const std::string compile_opts_iq = iq_opt_disable ? (compile_opts + " -cl-opt-disable") : compile_opts;


    // The quantized l4_lm tile is overridable so the register/LDS trade can be
    // swept without a rebuild, the way the f32 kernel already takes -DTN=4 on
    // A8X. The host local size has to track it: (BM*BN)/(TM*TN).
    std::string lm_opts = compile_opts;

    // mul_mv_tq2_0_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_tq2_0_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_tq2_0_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_tq2_0_f32 = clCreateKernel(prog, "kernel_mul_mv_tq2_0_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q4_0_f32_v
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q4_0_f32_v.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q4_0_f32_v.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_v = clCreateKernel(prog, "kernel_mul_mat_q4_0_f32_v", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q4_0_f32_8x_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q4_0_f32_8x_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q4_0_f32_8x_flat.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_8x_flat = clCreateKernel(prog, "kernel_mul_mat_q4_0_f32_8x_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q4_0_f32_1d_8x_flat
    // This kernel does not compiler on Adreno cl compiler 38.01. Skip it for
    // those compiler versions since it is anyway not used for Adreno.
    if (backend_ctx->gpu_family != ADRENO ||
        backend_ctx->adreno_cl_compiler_version.newer_than_or_same(E031, 38, 11, 0) ||
        backend_ctx->adreno_cl_compiler_version.type == E17 ||
        backend_ctx->adreno_cl_compiler_version.type == DX) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q4_0_f32_1d_8x_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q4_0_f32_1d_8x_flat.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_1d_8x_flat = clCreateKernel(prog, "kernel_mul_mat_q4_0_f32_1d_8x_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q4_0_f32_1d_16x_flat
    // This kernel does not compiler on Adreno cl compiler 38.01. Skip it for
    // those compiler versions since it is anyway not used for Adreno.
    if (backend_ctx->gpu_family != ADRENO ||
        backend_ctx->adreno_cl_compiler_version.newer_than_or_same(E031, 38, 11, 0) ||
    backend_ctx->adreno_cl_compiler_version.type == DX) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q4_0_f32_1d_16x_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q4_0_f32_1d_16x_flat.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_1d_16x_flat = clCreateKernel(prog, "kernel_mul_mat_q4_0_f32_1d_16x_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q4_1_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q4_1_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q4_1_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q4_1_f32 = clCreateKernel(prog, "kernel_mul_mv_q4_1_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q4_1_f32_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q4_1_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q4_1_f32_flat.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q4_1_f32_flat = clCreateKernel(prog, "kernel_mul_mv_q4_1_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q4_k_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q4_k_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q4_k_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q4_K_f32 = clCreateKernel(prog, "kernel_mul_mv_q4_K_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q4_k_f32_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q4_k_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q4_k_f32_flat.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q4_K_f32_flat = clCreateKernel(prog, "kernel_mul_mv_q4_K_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");

        // Small-m variant (Intel only): N_DST=8 doubles the subgroup count so
        // small-output GEMVs (K/V-cur m=1024 = 64 subgroups @ N_DST=16 = ~10% of
        // the 672 HW threads) fill more of the GPU. Measured +38% at m=1024 vs
        // N_DST=16; the big FFN GEMVs (m>=4096, already ~90% occupancy) keep
        // N_DST=16 for activation reuse. Dispatch picks by ne01.
        if (backend_ctx->gpu_family == INTEL) {
            const std::string q4k_ndst8_opts = compile_opts + " -D Q4K_N_DST_OVERRIDE=8";
            cl_program prog8 =
                build_program_from_source(backend_ctx, kernel_src.c_str(), q4k_ndst8_opts);
            backend_ctx->mul_mat.kernel_mul_mv_q4_K_f32_flat_ndst8 = clCreateKernel(prog8, "kernel_mul_mv_q4_K_f32_flat", &err);
            if (err != CL_SUCCESS) backend_ctx->mul_mat.kernel_mul_mv_q4_K_f32_flat_ndst8 = nullptr;
            CL_CHECK(clReleaseProgram(prog8));
        }
        // Few-row variant (Adreno): with N_DST=16 a weight of a handful of rows is one
        // subgroup computing 16 rows serially over K; the qwen4exp hyper-connection
        // inject (10240 x 4) took 74 us that way.
        if (backend_ctx->gpu_family == ADRENO) {
            const std::string q4k_ndst4_opts = compile_opts + " -D Q4K_N_DST_OVERRIDE=4";
            cl_program prog4 =
                build_program_from_source(backend_ctx, kernel_src.c_str(), q4k_ndst4_opts);
            backend_ctx->mul_mat.kernel_mul_mv_q4_K_f32_flat_ndst4 = clCreateKernel(prog4, "kernel_mul_mv_q4_K_f32_flat", &err);
            if (err != CL_SUCCESS) backend_ctx->mul_mat.kernel_mul_mv_q4_K_f32_flat_ndst4 = nullptr;
            CL_CHECK(clReleaseProgram(prog4));
        }
    }

    // mul_mv_q4_k_q8_1 (int8 q8_1 decode GEMV, Intel small-m) — SYCL-style MMVQ.
    if (backend_ctx->gpu_family == INTEL) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q4_k_q8_1.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q4_k_q8_1.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        backend_ctx->mul_mat.kernel_mul_mv_q4_k_q8_1 = clCreateKernel(prog, "kernel_mul_mv_q4_k_q8_1", &err);
        if (err != CL_SUCCESS) backend_ctx->mul_mat.kernel_mul_mv_q4_k_q8_1 = nullptr;
        CL_CHECK(clReleaseProgram(prog));

        // Activation q8_1 quantizer (Intel; the Adreno one is behind USE_ADRENO_KERNELS).
        {
#ifdef GGML_OPENCL_EMBED_KERNELS
            const std::string qsrc {
                #include "quant_a_q8_1.cl.h"
            };
#else
            const std::string qsrc = read_file("quant_a_q8_1.cl");
#endif
            cl_program qprog =
                build_program_from_source(backend_ctx, qsrc.c_str(), compile_opts);
            backend_ctx->mul_mat.kernel_quant_a_q8_1_i = clCreateKernel(qprog, "kernel_quant_a_q8_1", &err);
            if (err != CL_SUCCESS) backend_ctx->mul_mat.kernel_quant_a_q8_1_i = nullptr;
            CL_CHECK(clReleaseProgram(qprog));
        }
        GGML_LOG_CONT(".");
    }

    // mul_mv_q5_0_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q5_0_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q5_0_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q5_0_f32 = clCreateKernel(prog, "kernel_mul_mv_q5_0_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q5_0_f32_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q5_0_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q5_0_f32_flat.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q5_0_f32_flat = clCreateKernel(prog, "kernel_mul_mv_q5_0_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q5_1_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q5_1_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q5_1_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q5_1_f32 = clCreateKernel(prog, "kernel_mul_mv_q5_1_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q5_1_f32_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q5_1_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q5_1_f32_flat.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q5_1_f32_flat = clCreateKernel(prog, "kernel_mul_mv_q5_1_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q2_k_f32_flat / mul_mv_q3_k_f32_flat -- decode GEMVs over the planes
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q2_k_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q2_k_f32_flat.cl");
#endif
        std::string opts = compile_opts + " -DQ2K_MV_R=" + std::to_string(ggml_cl_q2k_mv_r());
        cl_program prog = ggml_cl_build_mv_program_nsg(
            backend_ctx, kernel_src.c_str(), opts, "Q2K_MV_NSG",
            ggml_cl_q2k_mv_nsg(), &backend_ctx->q2k_mv_nsg_eff);
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q2_k_f32_flat = clCreateKernel(prog, "kernel_mul_mv_q2_k_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_q2_k_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_q2_k_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_q2_k_f32_l4_lm.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), lm_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_q2_k_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_q2_k_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q2_k_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q2_k_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q2_k_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q2_K_f32 = clCreateKernel(prog, "kernel_mul_mv_q2_K_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q3_k_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q3_k_f32_flat.cl");
#endif
        std::string opts = compile_opts + " -DQ3K_MV_R=" + std::to_string(ggml_cl_q3k_mv_r(backend_ctx));
        cl_program prog = ggml_cl_build_mv_program_nsg(
            backend_ctx, kernel_src.c_str(), opts, "Q3K_MV_NSG",
            ggml_cl_q3k_mv_nsg(backend_ctx), &backend_ctx->q3k_mv_nsg_eff);
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q3_k_f32_flat = clCreateKernel(prog, "kernel_mul_mv_q3_k_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_iq2_s_f32_flat -- decode GEMV over the plane split
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq2_s_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq2_s_f32_flat.cl");
#endif
        std::string opts = compile_opts;
        opts += " -DIQ2S_MV_R2="  + std::to_string(ggml_cl_iq2s_mv_r2());
        opts += " -DIQ2S_MV_LDSGRID=" + std::to_string(ggml_cl_iq2s_mv_ldsgrid());
        opts += " -DIQ2S_MV_GRIDIMG=" + std::to_string(ggml_cl_iq2s_mv_gridimg(backend_ctx));
        opts += " -DIQ2S_MV_SIGNXOR=" + std::to_string(ggml_cl_iq2s_mv_signxor());
        opts += " -DIQ2S_MV_ABL=" + std::to_string(ggml_cl_env_int("GGML_OPENCL_IQ2S_MV_ABL", 0));
        opts += " -DIQ2S_MV_WORK=" + std::to_string(ggml_cl_env_int("GGML_OPENCL_IQ2S_MV_WORK", 0));
        opts += " -DIQ2S_MV_WIMG=" + std::to_string(ggml_cl_iq2s_mv_wimg());
        opts += " -DIQ2S_MV_AIMG=" + std::to_string(ggml_cl_iq2s_mv_aimg(backend_ctx));
        opts += " -DIQ2S_MV_NC=2";
        cl_program prog = ggml_cl_build_mv_program_nsg(
            backend_ctx, kernel_src.c_str(), opts, "IQ2S_MV_NSG",
            ggml_cl_iq2s_mv_nsg(), &backend_ctx->iq2s_mv_nsg_eff);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq2_s_f32_flat = clCreateKernel(prog, "kernel_mul_mv_iq2_s_f32_flat", &err), err));
        if (ggml_cl_iq2s_mv_r2()) {
            backend_ctx->mul_mat.kernel_mul_mv_iq2_s_f32_flat_mc =
                clCreateKernel(prog, "kernel_mul_mv_iq2_s_f32_flat_mc", &err);
            if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_mul_mv_iq2_s_f32_flat_mc = nullptr; }

            // Second build of the same source at four columns; the host then
            // dispatches whichever width divides ne11, so neither kernel
            // computes a column it discards. See the IQ1_M twin for why this is
            // two entry points and not one kernel branching on the width.
            if (ggml_cl_iq2s_mv_nc() == 4) {
                std::string opts4 = opts;
                const std::string two = " -DIQ2S_MV_NC=2";
                opts4.replace(opts4.find(two), two.size(), " -DIQ2S_MV_NC=4");
                cl_program prog4 = ggml_cl_build_mv_program_nsg(
                    backend_ctx, kernel_src.c_str(), opts4, "IQ2S_MV_NSG",
                    ggml_cl_iq2s_mv_mc4_nsg(), &backend_ctx->iq2s_mc4_nsg_eff);
                backend_ctx->mul_mat.kernel_mul_mv_iq2_s_f32_flat_mc4 =
                    clCreateKernel(prog4, "kernel_mul_mv_iq2_s_f32_flat_mc", &err);
                if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_mul_mv_iq2_s_f32_flat_mc4 = nullptr; }
                CL_CHECK(clReleaseProgram(prog4));
            }
            // R2 only; neither variant has a scalar-row form
            backend_ctx->mul_mat.kernel_mul_mv_iq2_s_f32_flat_glu =
                clCreateKernel(prog, "kernel_mul_mv_iq2_s_f32_flat_glu", &err);
            if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_mul_mv_iq2_s_f32_flat_glu = nullptr; }
            backend_ctx->mul_mat.kernel_mul_mv_iq2_s_f32_flat_splitk =
                clCreateKernel(prog, "kernel_mul_mv_iq2_s_f32_flat_splitk", &err);
            if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_mul_mv_iq2_s_f32_flat_splitk = nullptr; }
        }
        ggml_cl_make_grid_image(backend_ctx, prog, "kernel_iq2s_grid_export", 2048,
                                &backend_ctx->iq2s_grid_buf, &backend_ctx->iq2s_grid_img);
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_iq1_s_f32_flat -- decode GEMV over the plane split
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq1_s_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq1_s_f32_flat.cl");
#endif
        std::string opts = compile_opts;
        opts += " -DIQ1S_MV_R="   + std::to_string(ggml_cl_iq1s_mv_r());
        opts += " -DIQ1S_MV_R_GLU=" + std::to_string(ggml_cl_iq1s_mv_r_glu());
        opts += " -DIQ1S_MV_LDSGRID=" + std::to_string(ggml_cl_iq1s_mv_ldsgrid());
        opts += " -DIQ1S_MV_GRIDIMG=" + std::to_string(ggml_cl_iq1s_mv_gridimg(backend_ctx));
        opts += " -DIQ1S_MV_AIMG=" + std::to_string(ggml_cl_iq1s_mv_aimg(backend_ctx));
        opts += " -DMV_WORK2=" + std::to_string(ggml_cl_mv_work2());
        opts += " -DIQ1S_MV_ABL=" + std::to_string(ggml_cl_iq1s_mv_abl());
        opts += " -DIQ1S_MV_G2=" + std::to_string(ggml_cl_iq1s_mv_g2());
        opts += " -DIQ1S_MV_PF=" + std::to_string(ggml_cl_iq1s_mv_pf());
        opts += " -DIQ1S_MV_NC=2";
        cl_program prog = ggml_cl_build_mv_program_nsg(
            backend_ctx, kernel_src.c_str(), opts, "IQ1S_MV_NSG",
            ggml_cl_iq1s_mv_nsg(), &backend_ctx->iq1s_mv_nsg_eff);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq1_s_f32_flat = clCreateKernel(prog, "kernel_mul_mv_iq1_s_f32_flat", &err), err));
        // The multi-column kernel is written for the 2-row fold only.
        if (ggml_cl_iq1s_mv_r() == 2) {
            backend_ctx->mul_mat.kernel_mul_mv_iq1_s_f32_flat_mc =
                clCreateKernel(prog, "kernel_mul_mv_iq1_s_f32_flat_mc", &err);
            if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_mul_mv_iq1_s_f32_flat_mc = nullptr; }

            // Second build at four columns; the host dispatches whichever width
            // divides ne11, so neither kernel computes a column it discards.
            if (ggml_cl_iq1s_mv_nc() == 4) {
                std::string opts4 = opts;
                const std::string two = " -DIQ1S_MV_NC=2";
                opts4.replace(opts4.find(two), two.size(), " -DIQ1S_MV_NC=4");
                cl_program prog4 = ggml_cl_build_mv_program_nsg(
                    backend_ctx, kernel_src.c_str(), opts4, "IQ1S_MV_NSG",
                    ggml_cl_iq1s_mv_nsg(), &backend_ctx->iq1s_mc4_nsg_eff);
                backend_ctx->mul_mat.kernel_mul_mv_iq1_s_f32_flat_mc4 =
                    clCreateKernel(prog4, "kernel_mul_mv_iq1_s_f32_flat_mc", &err);
                if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_mul_mv_iq1_s_f32_flat_mc4 = nullptr; }
                CL_CHECK(clReleaseProgram(prog4));
            }
        }

        // The fused-GLU and split-K twins carry a 4-row and a 2-row path only;
        // at R=1 they are not built and the plain GEMV serves those shapes.
        if (ggml_cl_iq1s_mv_r() >= 2) {
            backend_ctx->mul_mat.kernel_mul_mv_iq1_s_f32_flat_glu =
                clCreateKernel(prog, "kernel_mul_mv_iq1_s_f32_flat_glu", &err);
            if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_mul_mv_iq1_s_f32_flat_glu = nullptr; }
            backend_ctx->mul_mat.kernel_mul_mv_iq1_s_f32_flat_splitk =
                clCreateKernel(prog, "kernel_mul_mv_iq1_s_f32_flat_splitk", &err);
            if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_mul_mv_iq1_s_f32_flat_splitk = nullptr; }
        }
        ggml_cl_make_grid_image(backend_ctx, prog, "kernel_iq1s_grid_export", 2048,
                                &backend_ctx->iq1s_grid_buf, &backend_ctx->iq1s_grid_img);
        // 1024 texels, two entries each. Built even when off: it is 4 KB and it
        // keeps the enable path free of a first-dispatch allocation.
        ggml_cl_make_grid_image(backend_ctx, prog, "kernel_iq1s_grid2_export", 1024,
                                &backend_ctx->iq1s_grid2_buf, &backend_ctx->iq1s_grid2_img);
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_iq1_m_f32_flat -- decode GEMV over the plane split
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq1_m_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq1_m_f32_flat.cl");
#endif
        std::string opts = compile_opts;
        opts += " -DIQ1M_MV_NC=2";
        opts += " -DIQ1M_MV_R2="  + std::to_string(ggml_cl_iq1m_mv_r2());
        opts += " -DIQ1M_MV_LDSGRID=" + std::to_string(ggml_cl_iq1m_mv_ldsgrid());
        opts += " -DIQ1M_MV_GRIDIMG=" + std::to_string(ggml_cl_iq1m_mv_gridimg(backend_ctx));
        opts += " -DIQ1M_MV_AIMG=" + std::to_string(ggml_cl_iq1m_mv_aimg(backend_ctx));
        cl_program prog = ggml_cl_build_mv_program_nsg(
            backend_ctx, kernel_src.c_str(), opts, "IQ1M_MV_NSG",
            ggml_cl_iq1m_mv_nsg(), &backend_ctx->iq1m_mv_nsg_eff);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq1_m_f32_flat = clCreateKernel(prog, "kernel_mul_mv_iq1_m_f32_flat", &err), err));
        if (ggml_cl_iq1m_mv_r2()) {
            backend_ctx->mul_mat.kernel_mul_mv_iq1_m_f32_flat_mc =
                clCreateKernel(prog, "kernel_mul_mv_iq1_m_f32_flat_mc", &err);
            if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_mul_mv_iq1_m_f32_flat_mc = nullptr; }

            // Second build of the same source at four columns. Two entry points
            // rather than one kernel branching on the width: guarding the
            // trailing columns at runtime cost 7-9% where there was no tail
            // (pp8 120.4 -> 111.3), because the branch blocks the scheduling of
            // the loop body. The host then dispatches whichever width divides
            // ne11, so neither kernel ever computes a column it discards.
            if (ggml_cl_iq1m_mv_nc() == 4) {
                std::string opts4 = opts;
                const std::string two = " -DIQ1M_MV_NC=2";
                opts4.replace(opts4.find(two), two.size(), " -DIQ1M_MV_NC=4");
                cl_program prog4 = ggml_cl_build_mv_program_nsg(
                    backend_ctx, kernel_src.c_str(), opts4, "IQ1M_MV_NSG",
                    ggml_cl_iq1m_mv_nsg(), &backend_ctx->iq1m_mc4_nsg_eff);
                backend_ctx->mul_mat.kernel_mul_mv_iq1_m_f32_flat_mc4 =
                    clCreateKernel(prog4, "kernel_mul_mv_iq1_m_f32_flat_mc", &err);
                if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_mul_mv_iq1_m_f32_flat_mc4 = nullptr; }
                CL_CHECK(clReleaseProgram(prog4));
            }
        }
        if (ggml_cl_iq1m_mv_r2()) {
            backend_ctx->mul_mat.kernel_mul_mv_iq1_m_f32_flat_splitk =
                clCreateKernel(prog, "kernel_mul_mv_iq1_m_f32_flat_splitk", &err);
            if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_mul_mv_iq1_m_f32_flat_splitk = nullptr; }
            backend_ctx->mul_mat.kernel_mul_mv_iq1_m_f32_flat_glu =
                clCreateKernel(prog, "kernel_mul_mv_iq1_m_f32_flat_glu", &err);
            if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_mul_mv_iq1_m_f32_flat_glu = nullptr; }
        }
        ggml_cl_make_grid_image(backend_ctx, prog, "kernel_iq1m_grid_export", 2048,
                                &backend_ctx->iq1m_grid_buf, &backend_ctx->iq1m_grid_img);
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_q3_k_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_q3_k_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_q3_k_f32_l4_lm.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), lm_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_q3_k_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_q3_k_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q3_k_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q3_k_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q3_k_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q3_K_f32 = clCreateKernel(prog, "kernel_mul_mv_q3_K_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q5_k_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q5_k_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q5_k_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q5_K_f32 = clCreateKernel(prog, "kernel_mul_mv_q5_K_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q5_k_f32_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q5_k_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q5_k_f32_flat.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q5_K_f32_flat = clCreateKernel(prog, "kernel_mul_mv_q5_K_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
    }

    // mul_mv_q6_k_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q6_k_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q6_k_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q6_K_f32 = clCreateKernel(prog, "kernel_mul_mv_q6_K_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q6_k_f32_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q6_k_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q6_k_f32_flat.cl");
#endif
        // The ne1==1 tile is sweepable: this kernel carries the whole vocab-scale
        // lm_head at decode. 16x2 is the shipped shape; GGML_OPENCL_Q6K_FLAT_N_DST
        // and _NSG retune it without a rebuild. Host and kernel must agree, so the
        // dispatch reads them back from the context.
        //
        // SWEPT on X2-90 (n=1, m=32768, k=2816; x8 for the real 262144-row head):
        //   N_DST  NSG=1    NSG=2    NSG=4      GB/s @NSG=2   head ms
        //     8    604.6    607.0    604.0         124.7        4.86
        //    16    635.7    622.4    627.7         121.6        4.98   <- shipped
        //    32    661.2    661.8    660.8         114.4        5.29
        // N_DST=8 is ~2.8% faster at the kernel, but it does NOT survive end to end:
        // palindromed 16-8-16-8 tg128 gave 16 -> 37.11 (37.28/36.94) and 8 -> 36.95
        // (36.76/37.14), i.e. fully overlapping, because the predicted gain (0.14 ms
        // of a 27 ms token, ~0.5%) sits under this harness's ~0.9% spread. Default
        // stays 16. ⛔ Do not re-sweep this expecting decode to move: the head runs
        // at 122-125 of a measured 130.6 GB/s ceiling, so the whole envelope left in
        // this kernel is ~1.2% of tg -- see the placement note below for why that
        // cannot close the 3.5% gap to the CPU head.
        std::string compile_opts_local = compile_opts;
        {
            int n_dst = backend_ctx->gpu_family == INTEL ? 4 : 16;
            int nsg   = 2;
            if (const char * e = std::getenv("GGML_OPENCL_Q6K_FLAT_N_DST")) {
                const int v = atoi(e);
                if (v >= 1 && v <= 32) { n_dst = v; }
            }
            if (const char * e = std::getenv("GGML_OPENCL_Q6K_FLAT_NSG")) {
                const int v = atoi(e);
                if (v >= 1 && v <= 8) { nsg = v; }
            }
            backend_ctx->q6k_flat_ndst = n_dst;
            backend_ctx->q6k_flat_nsg  = nsg;
            compile_opts_local = compile_opts +
                " -DQ6K_FLAT_N_DST=" + std::to_string(n_dst) +
                " -DQ6K_FLAT_NSG="   + std::to_string(nsg) +
                " -DMV_WORK2="       + std::to_string(ggml_cl_mv_work2());
        }

        // The codegen workarounds in this kernel are a measured 13-20% loss on
        // compilers that do not need them, so only the affected ones build them;
        // everyone else gets the original source.
        if (backend_ctx->q6_k_flat_old_compiler) {
            compile_opts_local += " -DADRENO_OLD_COMPILER=1";
        }
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts_local);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q6_K_f32_flat = clCreateKernel(prog, "kernel_mul_mv_q6_K_f32_flat", &err), err));
        {   // The optimizer-barrier argument exists only when this program was built
            // with ADRENO_OLD_COMPILER. Two INDEPENDENT conditions add that define -- the
            // generation test in the shared compile options (A7X/A6X, for the
            // sub_group_shuffle_xor remap) and the compiler-version test below -- so
            // re-deriving it at dispatch is wrong wherever they disagree. The Adreno 619
            // is exactly that device: A6X generation, but an E031.45 compiler. Ask the
            // built kernel how many arguments it has instead.
            cl_uint na = 0;
            clGetKernelInfo(backend_ctx->mul_mat.kernel_mul_mv_q6_K_f32_flat, CL_KERNEL_NUM_ARGS,
                            sizeof(na), &na, NULL);
            backend_ctx->q6k_flat_num_args = (int)na;
        }
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q6_k_f32_flat_mc -- multi-column flat q6_K GEMV (ne1 > 1), built
    // twice: 2 columns x 8 rows per subgroup, and 4 columns x 4 rows.
    //
    // The tile is limited by the N_DST*N_COLS accumulator block plus the 4*N_COLS
    // cached activation vectors, and the widths are not interchangeable. Measured
    // on X2-90 (test-backend-ops perf, m=32768, k=2816, us/run, single-column
    // kernel for reference; the n=1 column is the same kernel in every row and
    // held at 610-618 us, which is what makes the rows comparable):
    //
    //   N_DST x N_COLS      n=2     n=3     n=4     n=8
    //   single-column      1201    1781    2319    4617
    //   8 x 2               702    1394    1384    2754
    //   4 x 4              1183    1208    1215    2405
    //   8 x 4              1831    1826    1839    3669   <- accumulators spill
    //   * x 8               >5e5 (register-starved to the point of uselessness)
    //
    // so ne1 == 2 takes the 2-column build and everything above it the 4-column
    // build. Separate programs, not appended to the flat one: the A6X (642L/619)
    // compiler miscompiles any kernel defined after a subgroup-builtin kernel in
    // the same program. Opt out of both with GGML_OPENCL_Q6K_FLAT_MC=0; retune
    // with GGML_OPENCL_Q6K_MC2_N_DST / GGML_OPENCL_Q6K_MC4_N_DST.
    {
        const char * mc_env = std::getenv("GGML_OPENCL_Q6K_FLAT_MC");
        const bool   mc_on  = !mc_env || mc_env[0] == '\0' || mc_env[0] != '0';
        if (mc_on) {
#ifdef GGML_OPENCL_EMBED_KERNELS
            const std::string kernel_src {
                #include "mul_mv_q6_k_f32_flat_mc.cl.h"
            };
#else
            const std::string kernel_src = read_file("mul_mv_q6_k_f32_flat_mc.cl");
#endif
            const bool intel = backend_ctx->gpu_family == INTEL;

            struct { int n_cols; int n_dst; const char * env; cl_kernel * dst_k; int * dst_n; } variants[] = {
                { 2, intel ? 4 : 8, "GGML_OPENCL_Q6K_MC2_N_DST",
                  &backend_ctx->mul_mat.kernel_mul_mv_q6_K_f32_flat_mc2, &backend_ctx->q6k_mc2_ndst },
                { 4, intel ? 2 : 4, "GGML_OPENCL_Q6K_MC4_N_DST",
                  &backend_ctx->mul_mat.kernel_mul_mv_q6_K_f32_flat_mc4, &backend_ctx->q6k_mc4_ndst },
                // 3 columns = a 2-draft MTP verify batch; mc4 there spends a quarter of its
                // accumulators and activation registers on a clamped padding column
                { 3, intel ? 2 : 4, "GGML_OPENCL_Q6K_MC3_N_DST",
                  &backend_ctx->mul_mat.kernel_mul_mv_q6_K_f32_flat_mc3, &backend_ctx->q6k_mc3_ndst },
            };

            for (auto & v : variants) {
                int n_dst = v.n_dst;
                if (const char * e = std::getenv(v.env)) {
                    const int n = atoi(e);
                    if (n >= 1 && n <= 32) {
                        n_dst = n;
                    }
                }

                // Whether the column tile's activations stay in registers across
                // the row loop; 0 frees 16*N_COLS registers at the cost of N_DST
                // times the load issue. See the kernel.
                int y_cache = 1;
                if (const char * e = std::getenv("GGML_OPENCL_Q6K_MC_Y_CACHE")) {
                    y_cache = atoi(e) != 0;
                }

                const std::string mc_opts = compile_opts +
                    " -DQ6K_MC_N_COLS="  + std::to_string(v.n_cols) +
                    " -DQ6K_MC_N_DST="   + std::to_string(n_dst) +
                    " -DQ6K_MC_Y_CACHE=" + std::to_string(y_cache);

                // Non-fatal: this is a pure optimisation over a kernel that stays in
                // the tree, and the program is built at init on every device the
                // backend supports -- several of which have compilers that miscompile
                // or refuse K-quant kernels the others build. A variant that does not
                // build leaves its handle null and the dispatch falls back to the
                // single-column GEMV, rather than taking the whole backend down.
                cl_program prog_mc = build_program_from_source_ex_cached(
                    backend_ctx, kernel_src.c_str(), mc_opts, /*fatal=*/false,
                    "mul_mv_q6_k_f32_flat_mc");
                if (prog_mc == nullptr) {
                    GGML_LOG_WARN("ggml_opencl: q6_K multi-column GEMV (N_COLS=%d) did not build; "
                                  "batched q6_K falls back to the single-column kernel\n", v.n_cols);
                    continue;
                }

                *v.dst_k = clCreateKernel(prog_mc, "kernel_mul_mv_q6_K_f32_flat_mc", &err);
                CL_CHECK(clReleaseProgram(prog_mc));
                if (err != CL_SUCCESS) {
                    *v.dst_k = nullptr;
                    continue;
                }

                *v.dst_n = n_dst;
                GGML_LOG_CONT(".");
            }
        }
    }

    // mul_mv_q8_0_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q8_0_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q8_0_f32.cl");
#endif
        backend_ctx->program_mul_mv_q8_0_f32 = nullptr;

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q8_0_f32 = clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, backend_ctx->program_mul_mv_q8_0_f32, 1), "kernel_mul_mv_q8_0_f32", &err), err));
        // Generic decode KQ for a q8_0 K-cache: any GQA ratio, any DK <= 512.
        // Catches the shapes the GQA-coalesced table below misses (e.g. Gemma-4).
        cl_int err_q8gen = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_q8_0_f32_kq_gen =
            clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, backend_ctx->program_mul_mv_q8_0_f32, 10), "kernel_mul_mat_q8_0_f32_kq_gen", &err_q8gen);
        if (err_q8gen != CL_SUCCESS) backend_ctx->mul_mat.kernel_mul_mat_q8_0_f32_kq_gen = nullptr;
        // GQA-coalesced decode KQ for a q8_0 K-cache (DK=128, r2=8). Same program.
        // nullptr-on-failure so an old driver that can't compile it just falls back.
        cl_int err_q8gqa = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_q8_0_f32_gqa8_dk128 =
            clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, backend_ctx->program_mul_mv_q8_0_f32, 2), "kernel_mul_mat_q8_0_f32_gqa8_dk128", &err_q8gqa);
        if (err_q8gqa != CL_SUCCESS) backend_ctx->mul_mat.kernel_mul_mat_q8_0_f32_gqa8_dk128 = nullptr;
        cl_int err_q8gqai = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_q8_0_f32_gqa8_dk128_img =
            clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, backend_ctx->program_mul_mv_q8_0_f32, 3), "kernel_mul_mat_q8_0_f32_gqa8_dk128_img", &err_q8gqai);
        if (err_q8gqai != CL_SUCCESS) backend_ctx->mul_mat.kernel_mul_mat_q8_0_f32_gqa8_dk128_img = nullptr;
        // r2=4 variants for Llama-3-8B (DK=128, n_head_kv=8).
        cl_int err_q8gqa_r4 = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_q8_0_f32_gqa_r4_dk128 =
            clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, backend_ctx->program_mul_mv_q8_0_f32, 8), "kernel_mul_mat_q8_0_f32_gqa_r4_dk128", &err_q8gqa_r4);
        if (err_q8gqa_r4 != CL_SUCCESS) backend_ctx->mul_mat.kernel_mul_mat_q8_0_f32_gqa_r4_dk128 = nullptr;
        cl_int err_q8gqa_r4i = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_q8_0_f32_gqa_r4_dk128_img =
            clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, backend_ctx->program_mul_mv_q8_0_f32, 9), "kernel_mul_mat_q8_0_f32_gqa_r4_dk128_img", &err_q8gqa_r4i);
        if (err_q8gqa_r4i != CL_SUCCESS) backend_ctx->mul_mat.kernel_mul_mat_q8_0_f32_gqa_r4_dk128_img = nullptr;
        // r2=8 DK=256 variants for Qwen3.6-35B-A3B (n_head_kv=2, head_dim=256).
        cl_int err_q8gqa256 = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_q8_0_f32_gqa8_dk256 =
            clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, backend_ctx->program_mul_mv_q8_0_f32, 4), "kernel_mul_mat_q8_0_f32_gqa8_dk256", &err_q8gqa256);
        if (err_q8gqa256 != CL_SUCCESS) backend_ctx->mul_mat.kernel_mul_mat_q8_0_f32_gqa8_dk256 = nullptr;
        cl_int err_q8gqa256i = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_q8_0_f32_gqa8_dk256_img =
            clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, backend_ctx->program_mul_mv_q8_0_f32, 5), "kernel_mul_mat_q8_0_f32_gqa8_dk256_img", &err_q8gqa256i);
        if (err_q8gqa256i != CL_SUCCESS) backend_ctx->mul_mat.kernel_mul_mat_q8_0_f32_gqa8_dk256_img = nullptr;
        // r2=4 DK=256 variants for Qwen3.5-9B (n_head_kv=4, head_dim=256) -- memory-footprint.
        cl_int err_q8gqar4256 = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_q8_0_f32_gqa_r4_dk256 =
            clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, backend_ctx->program_mul_mv_q8_0_f32, 6), "kernel_mul_mat_q8_0_f32_gqa_r4_dk256", &err_q8gqar4256);
        if (err_q8gqar4256 != CL_SUCCESS) backend_ctx->mul_mat.kernel_mul_mat_q8_0_f32_gqa_r4_dk256 = nullptr;
        cl_int err_q8gqar4256i = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_q8_0_f32_gqa_r4_dk256_img =
            clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, backend_ctx->program_mul_mv_q8_0_f32, 7), "kernel_mul_mat_q8_0_f32_gqa_r4_dk256_img", &err_q8gqar4256i);
        if (err_q8gqar4256i != CL_SUCCESS) backend_ctx->mul_mat.kernel_mul_mat_q8_0_f32_gqa_r4_dk256_img = nullptr;
        GGML_LOG_CONT(".");
    }

    // mul_mv_nvfp4_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_nvfp4_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_nvfp4_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_nvfp4_f32 = clCreateKernel(prog, "kernel_mul_mv_nvfp4_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q8_0_f32_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q8_0_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q8_0_f32_flat.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q8_0_f32_flat = clCreateKernel(prog, "kernel_mul_mv_q8_0_f32_flat", &err), err));
        backend_ctx->mul_mat.kernel_mul_mv_q8_0_f32_flat_r4 = clCreateKernel(prog, "kernel_mul_mv_q8_0_f32_flat_r4", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_mul_mv_q8_0_f32_flat_r4 = nullptr; }
        backend_ctx->mul_mat.kernel_mul_mv_q8_0_f32_flat_r4_silu = clCreateKernel(prog, "kernel_mul_mv_q8_0_f32_flat_r4_silu", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_mul_mv_q8_0_f32_flat_r4_silu = nullptr; }
        for (int n = 2; n <= 4; ++n) {
            const std::string name = "kernel_mul_mv_q8_0_f32_flat_r4_mc" + std::to_string(n);
            cl_kernel k = clCreateKernel(prog, name.c_str(), &err);
            backend_ctx->mul_mat.kernel_mul_mv_q8_0_f32_flat_r4_mc[n] = err == CL_SUCCESS ? k : nullptr;
            const std::string name_silu = "kernel_mul_mv_q8_0_f32_flat_r4_silu_mc" + std::to_string(n);
            k = clCreateKernel(prog, name_silu.c_str(), &err);
            backend_ctx->mul_mat.kernel_mul_mv_q8_0_f32_flat_r4_silu_mc[n] = err == CL_SUCCESS ? k : nullptr;
        }
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q8_0_f32_flat_mc: multi-column twin of the flat q8_0 GEMV, for ne1 2..8 on
    // the q8_0 weights that stay in the flat layout (a vocab-scale lm_head is past the
    // transposed layout's element limit). The single-column kernel re-reads the weight once
    // per output column. Built for 2 and 4 columns, as separate programs for the same A6X
    // reason as the q6_K twin above. Non-fatal: a variant that does not build leaves its
    // handle null and the dispatch keeps the single-column kernel. Opt out with
    // GGML_OPENCL_Q8_FLAT_MC=0.
    if (!ggml_cl_env_flag_zero("GGML_OPENCL_Q8_FLAT_MC")) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q8_0_f32_flat_mc.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q8_0_f32_flat_mc.cl");
#endif
        struct { int n_cols; cl_kernel * dst_k; } variants[] = {
            { 2, &backend_ctx->mul_mat.kernel_mul_mv_q8_0_f32_flat_mc2 },
            { 4, &backend_ctx->mul_mat.kernel_mul_mv_q8_0_f32_flat_mc4 },
        };
        for (auto & v : variants) {
            const std::string mc_opts = compile_opts + " -DQ8_MC_N_COLS=" + std::to_string(v.n_cols);
            cl_program prog_mc = build_program_from_source_ex_cached(
                backend_ctx, kernel_src.c_str(), mc_opts, /*fatal=*/false, "mul_mv_q8_0_f32_flat_mc");
            if (prog_mc == nullptr) {
                GGML_LOG_WARN("ggml_opencl: q8_0 multi-column GEMV (N_COLS=%d) did not build; "
                              "batched flat q8_0 falls back to the single-column kernel\n", v.n_cols);
                continue;
            }
            *v.dst_k = clCreateKernel(prog_mc, "kernel_mul_mv_q8_0_f32_flat_mc", &err);
            CL_CHECK(clReleaseProgram(prog_mc));
            if (err != CL_SUCCESS) {
                *v.dst_k = nullptr;
                continue;
            }
            GGML_LOG_CONT(".");
        }
    }

    // mul_mv_q1_0_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q1_0_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q1_0_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q1_0_f32 = clCreateKernel(prog, "kernel_mul_mv_q1_0_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q1_0_f32_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q1_0_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q1_0_f32_flat.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q1_0_f32_flat = clCreateKernel(prog, "kernel_mul_mv_q1_0_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_iq4_nl_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq4_nl_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq4_nl_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq4_nl_f32 = clCreateKernel(prog, "kernel_mul_mv_iq4_nl_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_iq4_nl_f32_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq4_nl_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq4_nl_f32_flat.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq4_nl_f32_flat = clCreateKernel(prog, "kernel_mul_mv_iq4_nl_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_mxfp4_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_mxfp4_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_mxfp4_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_mxfp4_f32 = clCreateKernel(prog, "kernel_mul_mv_mxfp4_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_mxfp4_f32_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_mxfp4_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_mxfp4_f32_flat.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_mxfp4_f32_flat = clCreateKernel(prog, "kernel_mul_mv_mxfp4_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_f16_f16
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_f16_f16.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_f16_f16.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_f16_f16 = clCreateKernel(prog, "kernel_mul_mat_f16_f16", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_f16_f32_1row
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_f16_f32_1row.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_f16_f32_1row.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_f16_f32_1row = clCreateKernel(prog, "kernel_mul_mat_f16_f32_1row", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_f16_f32_mrow (multi-row decode GEMV)
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_f16_f32_mrow.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_f16_f32_mrow.cl");
#endif
        backend_ctx->program_mul_mv_f16_f32_mrow = nullptr;

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow = clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, backend_ctx->program_mul_mv_f16_f32_mrow, 1), "kernel_mul_mat_f16_f32_mrow", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow_r2 = clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, backend_ctx->program_mul_mv_f16_f32_mrow, 4), "kernel_mul_mat_f16_f32_mrow_r2", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow_r4 = clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, backend_ctx->program_mul_mv_f16_f32_mrow, 5), "kernel_mul_mat_f16_f32_mrow_r4", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow_h8 = clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, backend_ctx->program_mul_mv_f16_f32_mrow, 2), "kernel_mul_mat_f16_f32_mrow_h8", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow_h8r2 = clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, backend_ctx->program_mul_mv_f16_f32_mrow, 3), "kernel_mul_mat_f16_f32_mrow_h8r2", &err), err));

        // The mrow kernels launch a fixed 64 x MROW (=1024) workgroup. Where the compiler
        // caps a kernel below that (896 on the A6X compilers) the enqueue is refused with
        // -54, so drop the variant here; the dispatch null-checks each one and a missing
        // base kernel sends decode to the _1row kernel.
        for (cl_kernel * k : { &backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow, &backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow_r2,
                               &backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow_r4, &backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow_h8,
                               &backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow_h8r2 }) {
            if (*k != nullptr && backend_ctx->get_kernel_workgroup_size(*k) < 64 * 16) {
                CL_CHECK(clReleaseKernel(*k));
                *k = nullptr;
            }
        }
        GGML_LOG_CONT(".");
    }

    // mul_mv_f16_f32_pl (small-matrix f16 decode GEMV, gemma-4 per-layer shapes)
    if ((backend_ctx->adreno_850 || backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E) &&
        !ggml_cl_env_flag_zero("GGML_OPENCL_F16_PL")) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_f16_f32_pl.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_f16_f32_pl.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        const char * names[2][3] = {
            { "kernel_mul_mv_f16_f32_pl_l64_rb1", "kernel_mul_mv_f16_f32_pl_l64_rb2", "kernel_mul_mv_f16_f32_pl_l64_rb4" },
            { "kernel_mul_mv_f16_f32_pl_l32_rb2", "kernel_mul_mv_f16_f32_pl_l32_rb4", "kernel_mul_mv_f16_f32_pl_l32_rb8" } };
        for (int l = 0; l < 2; ++l) {
            for (int i = 0; i < 3; ++i) {
                CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_f16_f32_pl[l][i] = clCreateKernel(prog, names[l][i], &err), err));
            }
        }
        for (int n = 2; n <= 4; ++n) {
            const std::string name = "kernel_mul_mv_f16_f32_pl_mc" + std::to_string(n);
            CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_f16_f32_pl_mc[n] = clCreateKernel(prog, name.c_str(), &err), err));
        }
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_f16_f32_l4
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_f16_f32_l4.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_f16_f32_l4.cl");
#endif
        cl_program shared_l4 = nullptr;

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4   = clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, shared_l4, 1), "kernel_mul_mat_f16_f32_l4", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_dr = clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, shared_l4, 2), "kernel_mul_mat_f16_f32_l4_dr", &err), err));
        if (backend_ctx->gpu_family == ADRENO) {
            CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_dr_ls = clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, shared_l4, 3), "kernel_mul_mat_f16_f32_l4_dr_ls", &err), err));
            CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_dr_lq = clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, shared_l4, 4), "kernel_mul_mat_f16_f32_l4_dr_lq", &err), err));
            CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_col   = clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, shared_l4, 17), "kernel_mul_mat_f16_f32_l4_col", &err), err));
        }

        cl_int err_x8 = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8 =
            clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, shared_l4, 5), "kernel_mul_mat_f16_f32_l4_x8", &err_x8);
        if (err_x8 != CL_SUCCESS) backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8 = nullptr;
        // Paired K-row variant of _x8: doubles per-wave-cycle memory-issue
        // parallelism at DK in [128, 256] by using both halves of the 64-lane
        // warp on adjacent K-rows. Best-effort.
        cl_int err_x8p = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_pair =
            clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, shared_l4, 7), "kernel_mul_mat_f16_f32_l4_x8_pair", &err_x8p);
        if (err_x8p != CL_SUCCESS) backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_pair = nullptr;
        // GQA-coalesced variant of _x8 for DK=128, r2=4: one WG per K-head,
        // 64-lane warp partitioned across 4 Q-heads so each K-row is read
        // once and contributes to 4 outputs. Targets long-context KQ where
        // the 4× K replay dominates. Best-effort.
        cl_int err_x8g = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa4 =
            clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, shared_l4, 8), "kernel_mul_mat_f16_f32_l4_x8_gqa4", &err_x8g);
        if (err_x8g != CL_SUCCESS) backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa4 = nullptr;
        // image1d_buffer_t (texture-cache) variant of _x8_gqa4. Same kernel
        // body but K is bound as a read-only image1d_buffer over a sub-buffer
        // covering the K cache. Host creates the sub-buffer + image per call.
        // Targets the long-ctx KQ BW gap (effective K-read 7.3 GB/s vs 76
        // GB/s coalesced peak on Adreno X2). Best-effort.
        cl_int err_x8gi = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa4_img =
            clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, shared_l4, 10), "kernel_mul_mat_f16_f32_l4_x8_gqa4_img", &err_x8gi);
        if (err_x8gi != CL_SUCCESS) backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa4_img = nullptr;
        if (ggml_cl_kq_rowsplit_on(backend_ctx)) {
            cl_int err_rs;
            backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa8_rs_img =
                clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, shared_l4, 16), "kernel_mul_mat_f16_f32_l4_x8_gqa8_rs_img", &err_rs);
            if (err_rs != CL_SUCCESS) backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa8_rs_img = nullptr;
        }
        // r2=4 specialization (Llama-3.x / Qwen3-4B/8B / Qwen3.5-4B / etc.).
        // A compiler that needs split programs also miscompiles this one: permuted
        // n=1 nr=[4,1] f16/bf16 comes out wrong. It is an optional variant and the
        // dispatch null-checks it, so it is simply not built there.
        cl_int err_x8gi_r4 = CL_SUCCESS;
        if (!backend_ctx->split_kernel_programs) {
            backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa_r4_img =
                clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, shared_l4, 12), "kernel_mul_mat_f16_f32_l4_x8_gqa_r4_img", &err_x8gi_r4);
        }
        if (err_x8gi_r4 != CL_SUCCESS) backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa_r4_img = nullptr;
        // DK=256, r2=2 specialization for Gemma-3-4B.
        cl_int err_r2dk256 = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa_r2_dk256_img =
            clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, shared_l4, 13), "kernel_mul_mat_f16_f32_l4_x8_gqa_r2_dk256_img", &err_r2dk256);
        if (err_r2dk256 != CL_SUCCESS) backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa_r2_dk256_img = nullptr;
        // DK=256, r2=8 specialization for Qwen3.6-35B-A3B (image/texture-cache KQ).
        cl_int err_r8dk256 = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa_r8_dk256_img =
            clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, shared_l4, 14), "kernel_mul_mat_f16_f32_l4_x8_gqa_r8_dk256_img", &err_r8dk256);
        if (err_r8dk256 != CL_SUCCESS) backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa_r8_dk256_img = nullptr;
        // DK=512, r2=8 specialization for Gemma-4 global-attention layers.
        cl_int err_r8dk512 = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa_r8_dk512_img =
            clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, shared_l4, 15), "kernel_mul_mat_f16_f32_l4_x8_gqa_r8_dk512_img", &err_r8dk512);
        if (err_r8dk512 != CL_SUCCESS) backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa_r8_dk512_img = nullptr;
        // Streaming-Q multi-output variant for KQV-shaped matmul (ne00 large,
        // ne01 small). Best-effort.
        cl_int err_y8 = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_y8 =
            clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, shared_l4, 6), "kernel_mul_mat_f16_f32_l4_y8", &err_y8);
        if (err_y8 != CL_SUCCESS) backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_y8 = nullptr;
        // GQA-coalesced KQV variant: one WG per K-head emits 8 DV-rows × 8
        // Q-heads = 64 outputs. Reduces V replay by r2=8. Best-effort.
        cl_int err_y8g = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_y8_gqa =
            clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, shared_l4, 9), "kernel_mul_mat_f16_f32_l4_y8_gqa", &err_y8g);
        if (err_y8g != CL_SUCCESS) backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_y8_gqa = nullptr;
        // image1d_buffer_t (texture-cache) variant of _y8_gqa. V bound as
        // read-only image; same generic k_bytes formula handles the V
        // (transposed n_kv-fast) layout.
        cl_int err_y8gi = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_y8_gqa_img =
            clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, shared_l4, 11), "kernel_mul_mat_f16_f32_l4_y8_gqa_img", &err_y8gi);
        if (err_y8gi != CL_SUCCESS) backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_y8_gqa_img = nullptr;
        GGML_LOG_CONT(".");
    }

    // mul_mv_f16_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_f16_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_f16_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_f16_f32 = clCreateKernel(prog, "kernel_mul_mat_f16_f32", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_f16_f32_tinyk = clCreateKernel(prog, "kernel_mul_mat_f16_f32_tinyk", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_f32_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_f32_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_f32_f32.cl");
#endif
        backend_ctx->program_mul_mv_f32_f32 = nullptr;

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_f32_f32 = clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, backend_ctx->program_mul_mv_f32_f32, 1), "kernel_mul_mat_f32_f32", &err), err));
        CL_CHECK((backend_ctx->rms_norm.kernel_mul_mat_f32_f32_gelu = clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, backend_ctx->program_mul_mv_f32_f32, 2), "kernel_mul_mat_f32_f32_gelu", &err), err));
        // 2-row f32 GEMV for small f32 matrices on A8X (#31577); kept only with a 64-wide work-group.
        if (backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X) {
            cl_kernel k = clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, backend_ctx->program_mul_mv_f32_f32, 3), "kernel_mul_mv_f32_f32_r2", &err);
            size_t max_wg = 0;
            if (err == CL_SUCCESS) {
                CL_CHECK(clGetKernelWorkGroupInfo(k, backend_ctx->device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(max_wg), &max_wg, nullptr));
            }
            if (err == CL_SUCCESS && max_wg >= 64) {
                backend_ctx->mul_mat.kernel_mul_mv_f32_f32_r2 = k;
            } else if (err == CL_SUCCESS) {
                CL_CHECK(clReleaseKernel(k));
            }
        }
        GGML_LOG_CONT(".");
    }

    // mul_mat_f16_f32_tiled
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mat_f16_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mat_f16_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_f16_f32_tiled = clCreateKernel(prog, "mul_mat_f16_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_f32_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_f32_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_f32_f32_l4_lm.cl");
#endif
        // A8X: the shipped TM4xTN8 tile (32 f32 accumulators) is past the allocator's
        // sweet spot -- E031.50 holds 304 B/WI and caps residency at 768. TN=4 (16
        // accumulators, 224 B/WI, cap 1024) measures +36% on the batched f32 GEMM
        // (56.4 -> 77.0 GFLOPS, m=4096 n=512 k=14336) and improves every small-n
        // shape too (n=2: 1.7 -> 2.8 GFLOPS). A8X-only: unmeasured on X1/X2/850, and
        // the A7X never reaches this kernel at batch (dispatch bypass above). The
        // host must dispatch with the matching local size -- f32_lm_nth0 below.
        // Override with GGML_OPENCL_A8X_F32_LM_TN4=0.
        static const char * a8x_tn4_env = getenv("GGML_OPENCL_A8X_F32_LM_TN4");
        static const bool   a8x_tn4_on  = (a8x_tn4_env == nullptr || a8x_tn4_env[0] != '0');
        // f32 x f32 keeps its tiles in float: LM_HALF is for the quantized l4_lm GEMMs, and
        // half-staged f32 operands keep only half's 11-bit significand (LOOP_CTRL T>1 failed on the 850).
        std::string f32_lm_opts = compile_opts;
        {
            const size_t p = f32_lm_opts.find(" -DLM_HALF=1");
            if (p != std::string::npos) { f32_lm_opts.replace(p, 12, " -DLM_HALF=0"); }
        }
        if (a8x_tn4_on && backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X) {
            f32_lm_opts += " -DTN=4";
            backend_ctx->f32_lm_nth0 = 256;   // (BM*BN)/(TM*TN) = (64*64)/(4*4)
        } else {
            backend_ctx->f32_lm_nth0 = 128;   // (BM*BN)/(TM*TN) = (64*64)/(4*8)
        }
        backend_ctx->program_mul_mm_f32_f32_l4_lm =
            build_program_from_source(backend_ctx, kernel_src.c_str(), f32_lm_opts.c_str());

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_f32_f32_l4_lm = clCreateKernel(backend_ctx->program_mul_mm_f32_f32_l4_lm, "kernel_mul_mm_f32_f32_l4_lm", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_f32_f32_mc = clCreateKernel(backend_ctx->program_mul_mm_f32_f32_l4_lm, "kernel_gemv_f32_f32_mc", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_f32_f32_mcr = clCreateKernel(backend_ctx->program_mul_mm_f32_f32_l4_lm, "kernel_gemv_f32_f32_mcr", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_f16_f32_mcr = clCreateKernel(backend_ctx->program_mul_mm_f32_f32_l4_lm, "kernel_gemv_f16_f32_mcr", &err), err));
        GGML_LOG_CONT(".");
    }

    // mul_mm_f16_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_f16_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_f16_f32_l4_lm.cl");
#endif
        backend_ctx->program_mul_mm_f16_f32_l4_lm =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_f16_f32_l4_lm = clCreateKernel(backend_ctx->program_mul_mm_f16_f32_l4_lm, "kernel_mul_mm_f16_f32_l4_lm", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_f16_f32_l4_lm_splitk_reduce = clCreateKernel(backend_ctx->program_mul_mm_f16_f32_l4_lm, "kernel_mul_mm_f16_f32_l4_lm_splitk_reduce", &err), err));

        // Second instance of the SAME source with a narrow N tile, for skinny-N
        // matmuls -- specifically the KQ/KQV of a speculative / MTP verify batch,
        // where ne11 is the verify width (2..8). The default BN=64 tiles N 64 wide,
        // so at ne11=4 seven of the eight column groups hold no valid column and the
        // eighth uses 4 of its TN=8 slots: 4/64 of the tile does useful work, and the
        // masked lanes still run every mad. BN=8/TN=1 keeps the same 128 threads and
        // the same BM=64 row tile, covering width<=8 in one column tile.
        {
            std::string narrow_opts = compile_opts +
                " -DBN=8 -DTN=1 -DKERNEL_NAME_LM=kernel_mul_mm_f16_f32_l4_lm_n8";
            backend_ctx->program_mul_mm_f16_f32_l4_lm_n8 =
                build_program_from_source(backend_ctx, kernel_src.c_str(), narrow_opts);

            cl_int err_n8 = CL_SUCCESS;
            backend_ctx->mul_mat.kernel_mul_mm_f16_f32_l4_lm_n8 =
                clCreateKernel(backend_ctx->program_mul_mm_f16_f32_l4_lm_n8, "kernel_mul_mm_f16_f32_l4_lm_n8", &err_n8);
            if (err_n8 != CL_SUCCESS) {
                backend_ctx->mul_mat.kernel_mul_mm_f16_f32_l4_lm_n8 = nullptr;
            }
        }
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        // skinny f16 GEMM for 2..10 columns, src1 through an image. Opt-in:
        // GGML_OPENCL_F16_SKINNY=1. A build failure leaves the entries null.
        if (ggml_cl_env_int("GGML_OPENCL_F16_SKINNY", 0) != 0 &&
            (backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E || backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X)) {
            cl_program sk_prog = build_program_from_source_ex_cached(backend_ctx, kernel_src.c_str(),
                compile_opts + " -DF16_SKINNY_DIRECT", /*fatal=*/false, "f16 skinny direct_img");
            for (int n = 2; n <= 10 && sk_prog != nullptr; ++n) {
                const std::string kn = "kernel_mul_mm_f16_f32_skinny_n" + std::to_string(n) + "_direct_img";
                cl_int kerr = CL_SUCCESS;
                cl_kernel k = clCreateKernel(sk_prog, kn.c_str(), &kerr);
                if (kerr != CL_SUCCESS) {
                    k = nullptr;
                } else if (backend_ctx->get_kernel_workgroup_size(k) < 256) {
                    CL_CHECK(clReleaseKernel(k));
                    k = nullptr;
                }
                backend_ctx->mul_mat.kernel_mul_mm_f16_f32_skinny_direct_img[n] = k;
            }
            if (sk_prog != nullptr) {
                CL_CHECK(clReleaseProgram(sk_prog));
            }
        }
#endif
        GGML_LOG_CONT(".");
    }

    // mul_mm_f16_f32_skinny
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_f16_f32_skinny.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_f16_f32_skinny.cl");
#endif
        // GGML_OPENCL_MM_SKINNY_TILE=TR,TC,KL,CR overrides the thread tile
        // for tuning; the defaults are the measured optimum on Adreno X2.
        const char * tile_env = getenv("GGML_OPENCL_MM_SKINNY_TILE");
        if (tile_env) {
            int tr = 0, tc = 0, kl = 0, cr = 0;
            if (sscanf(tile_env, "%d,%d,%d,%d", &tr, &tc, &kl, &cr) == 4 &&
                tr > 0 && tc > 0 && kl > 0 && (kl & (kl - 1)) == 0 && cr > 0) {
                backend_ctx->mm_skinny_tr = tr;
                backend_ctx->mm_skinny_tc = tc;
                backend_ctx->mm_skinny_kl = kl;
                backend_ctx->mm_skinny_cr = cr;
            }
        }
        std::string skinny_opts = compile_opts +
            " -DTR=" + std::to_string(backend_ctx->mm_skinny_tr) +
            " -DTC=" + std::to_string(backend_ctx->mm_skinny_tc) +
            " -DKL=" + std::to_string(backend_ctx->mm_skinny_kl) +
            " -DCR=" + std::to_string(backend_ctx->mm_skinny_cr) +
            " -DBN_MAX=" + std::to_string(backend_ctx->mm_skinny_bn_max);
        // The cluster reduce uses subgroup shuffles where the device has them
        // (the compiler does not predefine the extension macro).
        if (backend_ctx->has_subgroup_shuffle) {
            skinny_opts += backend_ctx->has_qcom_subgroup_shuffle
                ? " -D cl_qcom_subgroup_shuffle=1"
                : " -D cl_khr_subgroup_shuffle=1";
        }
        backend_ctx->program_mul_mm_f16_f32_skinny =
            build_program_from_source(backend_ctx, kernel_src.c_str(), skinny_opts);

        cl_int err_sk = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mm_f16_f32_skinny =
            clCreateKernel(backend_ctx->program_mul_mm_f16_f32_skinny, "kernel_mul_mm_f16_f32_skinny", &err_sk);
        if (err_sk != CL_SUCCESS) {
            backend_ctx->mul_mat.kernel_mul_mm_f16_f32_skinny = nullptr;
        }
        GGML_LOG_CONT(".");
    }
    {
        const char * e_tm = getenv("GGML_OPENCL_LM_TM");
        const char * e_tn = getenv("GGML_OPENCL_LM_TN");
        const char * e_bk = getenv("GGML_OPENCL_LM_BK");
        const int lm_tm = e_tm ? atoi(e_tm) : 4;
        const int lm_tn = e_tn ? atoi(e_tn) : 8;
        const int lm_bk = e_bk ? atoi(e_bk) : 32;
        // Emit whenever the variable is set: the kernels carry their own
        // defaults (BK=16 for the block-reading ones, 32 for the five that
        // split nibbles across a 32-wide tile), so comparing against a
        // hardcoded default here would silently drop the override.
        if (e_tm) { lm_opts += " -DTM=" + std::to_string(lm_tm); }
        if (e_tn) { lm_opts += " -DTN=" + std::to_string(lm_tn); }
        // BK=16 is not portable. It halves local memory per workgroup and doubles
        // the resident workgroup count, which an X2-90 gains ~29% of prefill from
        // and the E17 compiler LOSES about a third to, measured against its own
        // BK=32 baseline: an Adreno 850 runs llama3-8b-Q2_K pp512 at 48.8 t/s with
        // 16 against 74.5 with 32. The generation does not separate the two parts
        // -- the 850 is A8X, so adreno_x2_class() admits it -- the compiler does,
        // which is why this names E17 the way the plane-split decline above does.
        //
        // Only 32 is ever emitted here, and only on E17. The five kernels that
        // split a 32-element block across a 32-wide tile define BK 32 unguarded,
        // so this matches what they already compile with and changes nothing for
        // them; every other device keeps the kernels' own defaults exactly as
        // before.
        if (e_bk) {
            lm_opts += " -DBK=" + std::to_string(lm_bk);
        } else if (adreno_art_compiler_quirks(backend_ctx)) {
            lm_opts += " -DBK=32";
        }
        backend_ctx->quant_lm_nth0 = (64 * 64) / (lm_tm * lm_tn);
        if (e_tm || e_tn || e_bk) {
            GGML_LOG_INFO("ggml_opencl: l4_lm tile TM=%d TN=%d BK=%d -> local size %d\n",
                          lm_tm, lm_tn, lm_bk, backend_ctx->quant_lm_nth0);
        }
    }

    // mul_mm_q4_0_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_q4_0_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_q4_0_f32_l4_lm.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), lm_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_q4_0_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_q4_0_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_q4_1_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_q4_1_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_q4_1_f32_l4_lm.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), lm_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_q4_1_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_q4_1_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_q5_0_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_q5_0_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_q5_0_f32_l4_lm.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), lm_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_q5_0_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_q5_0_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_q5_1_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_q5_1_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_q5_1_f32_l4_lm.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), lm_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_q5_1_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_q5_1_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_q8_0_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_q8_0_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_q8_0_f32_l4_lm.cl");
#endif
        backend_ctx->program_mul_mm_q8_0_f32_l4_lm =
            build_program_from_source(backend_ctx, kernel_src.c_str(), lm_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_q8_0_f32_l4_lm = clCreateKernel(backend_ctx->program_mul_mm_q8_0_f32_l4_lm, "kernel_mul_mm_q8_0_f32_l4_lm", &err), err));
        GGML_LOG_CONT(".");
    }

    // mul_mm_q1_0_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_q1_0_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_q1_0_f32_l4_lm.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), lm_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_q1_0_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_q1_0_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_iq4_nl_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_iq4_nl_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_iq4_nl_f32_l4_lm.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), lm_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_iq4_nl_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_iq4_nl_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_q4_k_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_q4_k_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_q4_k_f32_l4_lm.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), lm_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_q4_k_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_q4_k_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_q6_k_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_q6_k_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_q6_k_f32_l4_lm.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), lm_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_q6_k_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_q6_k_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_q5_k_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_q5_k_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_q5_k_f32_l4_lm.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), lm_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_q5_k_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_q5_k_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

#ifdef GGML_OPENCL_EMBED_KERNELS
#else
#endif

    // mul_mm_iq2_s_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_iq2_s_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_iq2_s_f32_l4_lm.cl");
#endif
        std::string opts_lm_iq2s = lm_opts
            + " -DIQ2S_LM_GRIDIMG=" + std::to_string(ggml_cl_iq2s_lm_gridimg(backend_ctx));
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), opts_lm_iq2s);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_iq2_s_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_iq2_s_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

#ifdef GGML_OPENCL_EMBED_KERNELS
#else
#endif

    // mul_mv_iq2_xs_f32_flat -- decode GEMV over the plane split
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq2_xs_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq2_xs_f32_flat.cl");
#endif
        std::string opts = compile_opts;
        opts += " -DIQ2XS_MV_GRIDIMG=" + std::to_string(ggml_cl_iq2xs_flat_gridimg(backend_ctx));
        opts += " -DIQ2XS_MV_AIMG=" + std::to_string(ggml_cl_iq2xs_mv_aimg(backend_ctx));
        opts += " -DIQ2XS_MV_SIGNXOR=" + std::to_string(ggml_cl_iq2xs_mv_signxor());
        opts += " -DIQ2XS_MV_R2=" + std::to_string(ggml_cl_iq2xs_mv_r2());
        cl_program prog = ggml_cl_build_mv_program_nsg(
            backend_ctx, kernel_src.c_str(), opts, "IQ2XS_MV_NSG",
            ggml_cl_iq2xs_mv_nsg(), &backend_ctx->iq2xs_mv_nsg_eff);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq2_xs_f32_flat = clCreateKernel(prog, "kernel_mul_mv_iq2_xs_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_iq2_xs_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_iq2_xs_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_iq2_xs_f32_l4_lm.cl");
#endif
        std::string opts_lm_iq2xs = lm_opts
            + " -DIQ2XS_LM_GRIDIMG=" + std::to_string(ggml_cl_iq2xs_lm_gridimg(backend_ctx));
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), opts_lm_iq2xs);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_iq2_xs_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_iq2_xs_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

#ifdef GGML_OPENCL_EMBED_KERNELS
#else
#endif

    // mul_mm_iq2_xxs_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_iq2_xxs_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_iq2_xxs_f32_l4_lm.cl");
#endif
        std::string opts_lm_iq2xxs = lm_opts
            + " -DIQ2XXS_LM_GRIDIMG=" + std::to_string(ggml_cl_iq2xxs_lm_gridimg(backend_ctx));
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), opts_lm_iq2xxs);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_iq2_xxs_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_iq2_xxs_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_iq2_xxs_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq2_xxs_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq2_xxs_f32.cl");
#endif
        std::string opts_iq2xxs = compile_opts + " -DIQ2XXS_MV_GRIDIMG=" + std::to_string(ggml_cl_iq2xxs_mv_gridimg());
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), opts_iq2xxs);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq2_xxs_f32 = clCreateKernel(prog, "kernel_mul_mv_iq2_xxs_f32", &err), err));
        CL_CHECK((backend_ctx->mul_mat_id.kernel_mul_mv_id_iq2_xxs_f32 = clCreateKernel(prog, "kernel_mul_mv_id_iq2_xxs_f32", &err), err));
        backend_ctx->mul_mat_id.kernel_gemm_moe_iq2_xxs_f32_aos = clCreateKernel(prog, "kernel_gemm_moe_iq2_xxs_f32_aos", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat_id.kernel_gemm_moe_iq2_xxs_f32_aos = nullptr; }
        // 🔴 Created UNCONDITIONALLY even though the knob defaults off and the image is
        // a measured null here. clSetKernelArg accepts a null cl_mem for a BUFFER
        // argument but NOT for an IMAGE one -- making this conditional aborted every
        // model carrying an iq2_xxs tensor (caught on Llama-3.2-3B UD-IQ1_M). The
        // image is 2-4 KB; creating it always is the cheap, correct option.
        ggml_cl_make_grid_image(backend_ctx, prog, "kernel_iq2xxs_grid_export", 512,
                                &backend_ctx->iq2xxs_grid_buf, &backend_ctx->iq2xxs_grid_img);
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_iq2_xs_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq2_xs_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq2_xs_f32.cl");
#endif
        std::string opts_iq2xs = compile_opts + " -DIQ2XS_MV_GRIDIMG=" + std::to_string(ggml_cl_iq2xs_mv_gridimg());
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), opts_iq2xs);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq2_xs_f32 = clCreateKernel(prog, "kernel_mul_mv_iq2_xs_f32", &err), err));
        CL_CHECK((backend_ctx->mul_mat_id.kernel_mul_mv_id_iq2_xs_f32 = clCreateKernel(prog, "kernel_mul_mv_id_iq2_xs_f32", &err), err));
        backend_ctx->mul_mat_id.kernel_gemm_moe_iq2_xs_f32_aos = clCreateKernel(prog, "kernel_gemm_moe_iq2_xs_f32_aos", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat_id.kernel_gemm_moe_iq2_xs_f32_aos = nullptr; }
        // 🔴 Created UNCONDITIONALLY even though the knob defaults off and the image is
        // a measured null here. clSetKernelArg accepts a null cl_mem for a BUFFER
        // argument but NOT for an IMAGE one -- making this conditional aborted every
        // model carrying an iq2_xxs tensor (caught on Llama-3.2-3B UD-IQ1_M). The
        // image is 2-4 KB; creating it always is the cheap, correct option.
        ggml_cl_make_grid_image(backend_ctx, prog, "kernel_iq2xs_grid_export", 1024,
                                &backend_ctx->iq2xs_grid_buf, &backend_ctx->iq2xs_grid_img);
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_iq2_s_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq2_s_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq2_s_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq2_s_f32 = clCreateKernel(prog, "kernel_mul_mv_iq2_s_f32", &err), err));
        CL_CHECK((backend_ctx->mul_mat_id.kernel_mul_mv_id_iq2_s_f32 = clCreateKernel(prog, "kernel_mul_mv_id_iq2_s_f32", &err), err));
        backend_ctx->mul_mat_id.kernel_gemm_moe_iq2_s_f32_aos = clCreateKernel(prog, "kernel_gemm_moe_iq2_s_f32_aos", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat_id.kernel_gemm_moe_iq2_s_f32_aos = nullptr; }
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // fwht
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "fwht.cl.h"
        };
#else
        const std::string kernel_src = read_file("fwht.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_fwht_f32 = clCreateKernel(prog, "kernel_fwht_f32", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_fwht_f32_wide = clCreateKernel(prog, "kernel_fwht_f32_wide", &err), err));
        size_t fwht_wide_max_wg = 0;
        CL_CHECK(clGetKernelWorkGroupInfo(backend_ctx->mul_mat.kernel_fwht_f32_wide, backend_ctx->device,
                                          CL_KERNEL_WORK_GROUP_SIZE, sizeof(size_t), &fwht_wide_max_wg, NULL));
        if (fwht_wide_max_wg < 256) {
            // the wide kernel needs 256 lanes; without them n 1024..4096 stays on the matmul
            CL_CHECK(clReleaseKernel(backend_ctx->mul_mat.kernel_fwht_f32_wide));
            backend_ctx->mul_mat.kernel_fwht_f32_wide = nullptr;
        }
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

#ifdef GGML_OPENCL_EMBED_KERNELS
#else
#endif
    // mul_mm_iq1_s_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_iq1_s_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_iq1_s_f32_l4_lm.cl");
#endif
        std::string opts_lm_iq1s = lm_opts
            + " -DIQ1S_LM_GRIDIMG=" + std::to_string(ggml_cl_iq1s_lm_gridimg(backend_ctx));
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), opts_lm_iq1s);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_iq1_s_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_iq1_s_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }
    // mul_mv_iq1_s_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq1_s_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq1_s_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq1_s_f32 = clCreateKernel(prog, "kernel_mul_mv_iq1_s_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_iq1_m_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_iq1_m_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_iq1_m_f32_l4_lm.cl");
#endif
        std::string opts_lm_iq1m = lm_opts
            + " -DIQ1M_LM_GRIDIMG=" + std::to_string(ggml_cl_iq1m_lm_gridimg(backend_ctx));
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), opts_lm_iq1m);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_iq1_m_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_iq1_m_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_tq1_0_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_tq1_0_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_tq1_0_f32_l4_lm.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), lm_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_tq1_0_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_tq1_0_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_iq1_m_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq1_m_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq1_m_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq1_m_f32 = clCreateKernel(prog, "kernel_mul_mv_iq1_m_f32", &err), err));
        CL_CHECK((backend_ctx->mul_mat_id.kernel_mul_mv_id_iq1_m_f32 = clCreateKernel(prog, "kernel_mul_mv_id_iq1_m_f32", &err), err));
        backend_ctx->mul_mat_id.kernel_gemm_moe_iq1_m_f32_aos = clCreateKernel(prog, "kernel_gemm_moe_iq1_m_f32_aos", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat_id.kernel_gemm_moe_iq1_m_f32_aos = nullptr; }
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_tq1_0_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_tq1_0_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_tq1_0_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_tq1_0_f32 = clCreateKernel(prog, "kernel_mul_mv_tq1_0_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

#ifdef GGML_OPENCL_EMBED_KERNELS
#else
#endif
    // mul_mm_iq3_s_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_iq3_s_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_iq3_s_f32_l4_lm.cl");
#endif
        std::string opts_lm_iq3s = lm_opts
            + " -DIQ3S_LM_GRIDIMG=" + std::to_string(ggml_cl_iq3s_lm_gridimg(backend_ctx));
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), opts_lm_iq3s);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_iq3_s_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_iq3_s_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }
    // mul_mv_iq3_s_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq3_s_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq3_s_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq3_s_f32 = clCreateKernel(prog, "kernel_mul_mv_iq3_s_f32", &err), err));
        backend_ctx->mul_mat_id.kernel_mul_mv_id_iq3_s_f32 = clCreateKernel(prog, "kernel_mul_mv_id_iq3_s_f32", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat_id.kernel_mul_mv_id_iq3_s_f32 = nullptr; }
        backend_ctx->mul_mat_id.kernel_gemm_moe_iq3_s_f32_aos = clCreateKernel(prog, "kernel_gemm_moe_iq3_s_f32_aos", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat_id.kernel_gemm_moe_iq3_s_f32_aos = nullptr; }
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

#ifdef GGML_OPENCL_EMBED_KERNELS
#else
#endif
    // mul_mm_iq3_xxs_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_iq3_xxs_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_iq3_xxs_f32_l4_lm.cl");
#endif
        std::string opts_lm_iq3xxs = lm_opts
            + " -DIQ3XXS_LM_GRIDIMG=" + std::to_string(ggml_cl_iq3xxs_lm_gridimg(backend_ctx));
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), opts_lm_iq3xxs);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_iq3_xxs_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_iq3_xxs_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }
    // mul_mv_iq3_xxs_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq3_xxs_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq3_xxs_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts_iq);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq3_xxs_f32 = clCreateKernel(prog, "kernel_mul_mv_iq3_xxs_f32", &err), err));
        backend_ctx->mul_mat_id.kernel_mul_mv_id_iq3_xxs_f32 = clCreateKernel(prog, "kernel_mul_mv_id_iq3_xxs_f32", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat_id.kernel_mul_mv_id_iq3_xxs_f32 = nullptr; }
        backend_ctx->mul_mat_id.kernel_gemm_moe_iq3_xxs_f32_aos = clCreateKernel(prog, "kernel_gemm_moe_iq3_xxs_f32_aos", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat_id.kernel_gemm_moe_iq3_xxs_f32_aos = nullptr; }
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

#ifdef GGML_OPENCL_EMBED_KERNELS
#else
#endif
    // mul_mm_iq4_xs_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_iq4_xs_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_iq4_xs_f32_l4_lm.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), lm_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_iq4_xs_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_iq4_xs_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }
    // mul_mv_iq4_xs_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq4_xs_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq4_xs_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq4_xs_f32 = clCreateKernel(prog, "kernel_mul_mv_iq4_xs_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }
    // mul_mv_iq4_xs_f32_flat -- decode GEMV over the plane split
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq4_xs_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq4_xs_f32_flat.cl");
#endif
        std::string opts = compile_opts;
        opts += " -DIQ4XS_MV_R2="  + std::to_string(ggml_cl_iq4xs_mv_r2());
        opts += " -DIQ4XS_MV_R4="  + std::to_string(ggml_cl_iq4xs_mv_r4());
        opts += " -DIQ4XS_MV_ABL=" + std::to_string(ggml_cl_iq4xs_mv_abl());
        opts += " -DIQ4XS_MV_CB=" + std::to_string(ggml_cl_iq4xs_mv_cb());
        opts += " -DIQ4XS_MV_AIMG=" + std::to_string(ggml_cl_iq4xs_mv_aimg(backend_ctx));
        cl_program prog = ggml_cl_build_mv_program_nsg(
            backend_ctx, kernel_src.c_str(), opts, "IQ4XS_MV_NSG",
            ggml_cl_iq4xs_mv_nsg(), &backend_ctx->iq4xs_mv_nsg_eff);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq4_xs_f32_flat = clCreateKernel(prog, "kernel_mul_mv_iq4_xs_f32_flat", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq4_xs_f32_flat_wimg = clCreateKernel(prog, "kernel_mul_mv_iq4_xs_f32_flat_wimg", &err), err));
        if (ggml_cl_iq4xs_mv_r2() && !ggml_cl_iq4xs_mv_r4()) {
            backend_ctx->mul_mat.kernel_mul_mv_iq4_xs_f32_flat_glu =
                clCreateKernel(prog, "kernel_mul_mv_iq4_xs_f32_flat_glu", &err);
            if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_mul_mv_iq4_xs_f32_flat_glu = nullptr; }
            backend_ctx->mul_mat.kernel_mul_mv_iq4_xs_f32_flat_splitk =
                clCreateKernel(prog, "kernel_mul_mv_iq4_xs_f32_flat_splitk", &err);
            if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_mul_mv_iq4_xs_f32_flat_splitk = nullptr; }
        }
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_iq3_s_f32_flat -- decode GEMV over the plane split
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq3_s_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq3_s_f32_flat.cl");
#endif
        std::string opts = compile_opts;
        opts += " -DIQ3S_MV_AIMG=" + std::to_string(ggml_cl_iq3s_mv_aimg(backend_ctx));
        opts += " -DIQ3S_MV_LDSGRID=" + std::to_string(ggml_cl_iq3s_mv_ldsgrid());
        opts += " -DIQ3S_MV_GRIDIMG=" + std::to_string(ggml_cl_iq3s_mv_gridimg(backend_ctx));
        opts += " -DIQ3S_MV_SGRID=" + std::to_string(ggml_cl_iq3s_mv_sgrid(backend_ctx));
        opts += " -DIQ3S_MV_SGNMUL=" + std::to_string(ggml_cl_iq3s_mv_sgnmul());
        opts += " -DIQ3S_MV_DP4A_FASTPACK=" + std::to_string(ggml_cl_iq3s_mv_dp4a_fastpack());
        opts += " -DIQ3S_MV_SIGNXOR=" + std::to_string(ggml_cl_iq3s_mv_signxor());
        opts += " -DIQ3S_MV_ABL=" + std::to_string(ggml_cl_iq3s_mv_abl());
        opts += " -DIQ3S_MV_GRIDSRC=" + std::to_string(ggml_cl_iq3s_mv_gridsrc());
        opts += " -DIQ3S_MV_WORK=" + std::to_string(ggml_cl_iq3s_mv_work());
        opts += " -DIQ3S_MV_R2="  + std::to_string(ggml_cl_iq3s_mv_r2());
        opts += " -DIQ3S_MV_R4="  + std::to_string(ggml_cl_iq3s_mv_r4());
        cl_program prog = ggml_cl_build_mv_program_nsg(
            backend_ctx, kernel_src.c_str(), opts, "IQ3S_MV_NSG",
            ggml_cl_iq3s_mv_nsg(), &backend_ctx->iq3s_mv_nsg_eff);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq3_s_f32_flat = clCreateKernel(prog, "kernel_mul_mv_iq3_s_f32_flat", &err), err));
        if (ggml_cl_iq3s_mv_r2()) {
            backend_ctx->mul_mat.kernel_mul_mv_iq3_s_f32_flat_mc =
                clCreateKernel(prog, "kernel_mul_mv_iq3_s_f32_flat_mc", &err);
            if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_mul_mv_iq3_s_f32_flat_mc = nullptr; }
        }
        if (ggml_cl_iq3s_mv_r2()) {
            backend_ctx->mul_mat.kernel_mul_mv_iq3_s_f32_flat_glu =
                clCreateKernel(prog, "kernel_mul_mv_iq3_s_f32_flat_glu", &err);
            if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_mul_mv_iq3_s_f32_flat_glu = nullptr; }
            backend_ctx->mul_mat.kernel_mul_mv_iq3_s_f32_flat_splitk =
                clCreateKernel(prog, "kernel_mul_mv_iq3_s_f32_flat_splitk", &err);
            if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_mul_mv_iq3_s_f32_flat_splitk = nullptr; }
        }
        backend_ctx->mul_mat.kernel_mul_mv_iq3_s_f32_flat_dp4a =
            clCreateKernel(prog, "kernel_mul_mv_iq3_s_f32_flat_dp4a", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_mul_mv_iq3_s_f32_flat_dp4a = nullptr; }
        ggml_cl_make_grid_image(backend_ctx, prog, "kernel_iq3s_grid_export", 512,
                                &backend_ctx->iq3s_grid_buf, &backend_ctx->iq3s_grid_img);
        if (ggml_cl_iq3s_mv_sgrid(backend_ctx)) {
            ggml_cl_make_grid_image(backend_ctx, prog, "kernel_iq3s_signed_grid_export", 8192,
                                    &backend_ctx->iq3s_sgrid_buf, &backend_ctx->iq3s_sgrid_img);
            GGML_LOG_INFO("ggml_opencl: iq3_s pre-signed weight table active (8192 entries, 32 KB)\n");
        }
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_iq3_xxs_f32_flat -- decode GEMV over the plane split
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq3_xxs_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq3_xxs_f32_flat.cl");
#endif
        std::string opts = compile_opts;
        opts += " -DIQ3XXS_MV_LDSGRID=" + std::to_string(ggml_cl_iq3xxs_mv_ldsgrid());
        opts += " -DIQ3XXS_MV_GRIDIMG=" + std::to_string(ggml_cl_iq3xxs_mv_gridimg(backend_ctx));
        opts += " -DIQ3XXS_MV_AIMG=" + std::to_string(ggml_cl_iq3xxs_mv_aimg(backend_ctx));
        opts += " -DIQ3XXS_MV_SIGNXOR=" + std::to_string(ggml_cl_iq3xxs_mv_signxor());
        opts += " -DIQ3XXS_MV_R2="  + std::to_string(ggml_cl_iq3xxs_mv_r2());
        cl_program prog = ggml_cl_build_mv_program_nsg(
            backend_ctx, kernel_src.c_str(), opts, "IQ3XXS_MV_NSG",
            ggml_cl_iq3xxs_mv_nsg(), &backend_ctx->iq3xxs_mv_nsg_eff);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq3_xxs_f32_flat = clCreateKernel(prog, "kernel_mul_mv_iq3_xxs_f32_flat", &err), err));
        ggml_cl_make_grid_image(backend_ctx, prog, "kernel_iq3xxs_grid_export", 256,
                                &backend_ctx->iq3xxs_grid_buf, &backend_ctx->iq3xxs_grid_img);
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_iq2_xxs_f32_flat -- decode GEMV over the plane split
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq2_xxs_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq2_xxs_f32_flat.cl");
#endif
        std::string opts = compile_opts;
        opts += " -DIQ2XXS_MV_GRIDIMG=" + std::to_string(ggml_cl_iq2xxs_flat_gridimg(backend_ctx));
        opts += " -DIQ2XXS_MV_AIMG=" + std::to_string(ggml_cl_iq2xxs_mv_aimg(backend_ctx));
        opts += " -DIQ2XXS_MV_SIGNXOR=" + std::to_string(ggml_cl_iq2xxs_mv_signxor());
        opts += " -DIQ2XXS_MV_R2=" + std::to_string(ggml_cl_iq2xxs_mv_r2());
        opts += " -DIQ2XXS_MV_ABL=" + std::to_string(ggml_cl_iq2xxs_mv_abl());
        opts += " -DIQ2XXS_MV_NC=2";
        cl_program prog = ggml_cl_build_mv_program_nsg(
            backend_ctx, kernel_src.c_str(), opts, "IQ2XXS_MV_NSG",
            ggml_cl_iq2xxs_mv_nsg(), &backend_ctx->iq2xxs_mv_nsg_eff);

        // The grid image is the one the AoS program already created -- same table,
        // and both kernels index it as uint pairs.
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq2_xxs_f32_flat = clCreateKernel(prog, "kernel_mul_mv_iq2_xxs_f32_flat", &err), err));
        if (ggml_cl_iq2xxs_mv_r2()) {
            backend_ctx->mul_mat.kernel_mul_mv_iq2_xxs_f32_flat_mc =
                clCreateKernel(prog, "kernel_mul_mv_iq2_xxs_f32_flat_mc", &err);
            if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_mul_mv_iq2_xxs_f32_flat_mc = nullptr; }

            if (ggml_cl_iq2xxs_mv_nc() == 4) {
                std::string opts4 = opts;
                const std::string nc2 = " -DIQ2XXS_MV_NC=2";
                opts4.replace(opts4.find(nc2), nc2.size(), " -DIQ2XXS_MV_NC=4");
                cl_program prog4 = ggml_cl_build_mv_program_nsg(
                    backend_ctx, kernel_src.c_str(), opts4, "IQ2XXS_MV_NSG",
                    ggml_cl_iq2xxs_mv_mc4_nsg(), &backend_ctx->iq2xxs_mc4_nsg_eff);
                backend_ctx->mul_mat.kernel_mul_mv_iq2_xxs_f32_flat_mc4 =
                    clCreateKernel(prog4, "kernel_mul_mv_iq2_xxs_f32_flat_mc", &err);
                if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_mul_mv_iq2_xxs_f32_flat_mc4 = nullptr; }
                CL_CHECK(clReleaseProgram(prog4));
            }
        }
        if (ggml_cl_iq2xxs_mv_r2()) {
            backend_ctx->mul_mat.kernel_mul_mv_iq2_xxs_f32_flat_splitk =
                clCreateKernel(prog, "kernel_mul_mv_iq2_xxs_f32_flat_splitk", &err);
            if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_mul_mv_iq2_xxs_f32_flat_splitk = nullptr; }
        }
        if (ggml_cl_iq2xxs_mv_r2()) {
            backend_ctx->mul_mat.kernel_mul_mv_iq2_xxs_f32_flat_glu =
                clCreateKernel(prog, "kernel_mul_mv_iq2_xxs_f32_flat_glu", &err);
            if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_mul_mv_iq2_xxs_f32_flat_glu = nullptr; }
        }
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q2_0_f32_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q2_0_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q2_0_f32_flat.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q2_0_f32_flat = clCreateKernel(prog, "kernel_mul_mv_q2_0_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_q2_0_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_q2_0_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_q2_0_f32_l4_lm.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), lm_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_q2_0_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_q2_0_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_tq2_0_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_tq2_0_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_tq2_0_f32_l4_lm.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), lm_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_tq2_0_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_tq2_0_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_nvfp4_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_nvfp4_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_nvfp4_f32_l4_lm.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), lm_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_nvfp4_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_nvfp4_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q2_0_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q2_0_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q2_0_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q2_0_f32 = clCreateKernel(prog, "kernel_mul_mv_q2_0_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }
}

// Copy a noncontiguous tensor to contiguous tensor. ne[] remains the same but
// nb[] is recalculated such that tensor is contiguous.
void ggml_cl_copy_to_contiguous(ggml_backend_t backend, const ggml_tensor * src, cl_mem dst,
                                       cl_ulong &nb0, cl_ulong &nb1, cl_ulong &nb2, cl_ulong &nb3) {
    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    const int tensor_type_size = ggml_type_size(src->type);

    const int ne00 = src->ne[0];
    const int ne01 = src->ne[1];
    const int ne02 = src->ne[2];
    const int ne03 = src->ne[3];

    const cl_ulong nb00 = src->nb[0];
    const cl_ulong nb01 = src->nb[1];
    const cl_ulong nb02 = src->nb[2];
    const cl_ulong nb03 = src->nb[3];

    const int ne0 = src->ne[0];
    const int ne1 = src->ne[1];
    const int ne2 = src->ne[2];
    const int ne3 = src->ne[3];

    nb0 = tensor_type_size;
    nb1 = tensor_type_size*ne00;
    nb2 = tensor_type_size*ne00*ne01;
    nb3 = tensor_type_size*ne00*ne01*ne02;

    ggml_tensor_extra_cl * extra = (ggml_tensor_extra_cl *)src->extra;

    cl_ulong offset0 = extra->offset + src->view_offs;
    cl_ulong offsetd = 0;

    cl_kernel kernel;

    switch (src->type) {
        case GGML_TYPE_F32:
            kernel = backend_ctx->cpy.kernel_cpy_f32_f32;
            break;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16: // stored as f16 on device
            kernel = backend_ctx->cpy.kernel_cpy_f16_f16;
            break;
        default:
            GGML_ASSERT(false && "not implemented");
    }

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &dst));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne03));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb00));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne2));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne3));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong), &nb0));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(cl_ulong), &nb1));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(cl_ulong), &nb2));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(cl_ulong), &nb3));

    const int nth = MIN(64, ne00);

    size_t global_work_size[] = {(size_t)ne01*nth, (size_t)ne02, (size_t)ne03};
    size_t local_work_size[] = {(size_t)nth, 1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, src);
}

// Dequant a possibly-strided q4_0/q8_0 tensor to tight-packed f16. Returns a
// temp cl_mem the caller must release. SoA inputs are reconstructed into a
// temp AoS buffer reported via *extra_reconstruct (also caller-released).
// this is for quantized K cache without FA.
static cl_mem ggml_cl_mul_mat_dequant_quant_to_f16(
        ggml_backend_opencl_context * backend_ctx,
        const ggml_tensor *           tensor,
        cl_mem *                      extra_reconstruct /* out, may be NULL */
) {
    GGML_ASSERT(tensor->type == GGML_TYPE_Q4_0 || tensor->type == GGML_TYPE_Q8_0);

    if (extra_reconstruct) {
        *extra_reconstruct = NULL;
    }

    cl_mem   src_buf;
    cl_ulong src_offset;
    cl_ulong src_nb1;
    cl_ulong src_nb2;
    cl_ulong src_nb3;

    // Reconstructed AoS scratch that this call owns and must free AFTER the dequant
    // kernel below is enqueued (src_buf aliases it). Releasing it before the enqueue
    // invalidates the kernel arg on strict drivers (Intel NEO -> CL_INVALID_MEM_OBJECT).
    cl_mem owned_scratch = NULL;

    // Stable identity of this KV-cache view for the dequant_f16_pool (survives the
    // per-step graph rebuild because the underlying cache device buffer persists).
    uintptr_t pool_key_buf = 0;
    cl_ulong  pool_key_off = (cl_ulong) tensor->view_offs;

    const bool is_soa = tensor->type == GGML_TYPE_Q4_0
        ? ggml_cl_is_q4_0_soa(tensor)
        : ggml_cl_is_q8_0_soa(tensor);

    cl_mem aos = nullptr;
    if (is_soa) {
        // Reconstruct full parent AoS; view's own nb[] then index it correctly.
        const ggml_tensor * parent = tensor->view_src ? tensor->view_src : tensor;
        const ggml_tensor * soa_src = parent;
        const size_t block_bytes = (size_t) ggml_type_size(tensor->type);
        const size_t blck_size   = (size_t) ggml_blck_size(tensor->type);
        const size_t parent_row_blocks = (size_t) parent->ne[0] / blck_size;
        const size_t parent_row_bytes  = parent_row_blocks * block_bytes;
        const size_t parent_nbytes = (size_t) ggml_nelements(parent) / blck_size * block_bytes;

        cl_int err;
        aos = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE, parent_nbytes, NULL, &err);
        CL_CHECK(err);

        // Large q4_0/q8_0 WEIGHTS are stored transposed (Adreno trans-weight format,
        // gated by use_adreno_kernels / enable_adreno_trans_weight at set_tensor). The
        // plain restore_block kernels assume the un-transposed SoA layout and would
        // produce scrambled AoS for those weights — pick the trans-aware restore to
        // match how the weight was actually stored (mirrors get_tensor). Small weights
        // (and the AoS KV-cache, handled in the else branch above) are not transposed.
        bool restored = false;
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        const int p_ne00 = (int) parent->ne[0];
        const int p_ne01 = (int) parent->ne[1];
        if (tensor->type == GGML_TYPE_Q8_0 && enable_adreno_trans_weight(backend_ctx, parent)) {
            auto * extra = (ggml_tensor_extra_cl_q8_0 *) soa_src->extra;
            pool_key_buf = (uintptr_t) extra->q;
            cl_kernel kernel = backend_ctx->repack.kernel_restore_block_q8_0_trans;
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &extra->q));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &extra->d));
            CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &aos));
            CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_int), &p_ne00));
            CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_int), &p_ne01));
            size_t gws[] = { (size_t)(((p_ne01 + 63) / 64) * 64), 1, 1 };
            size_t lws[] = { 64, 1, 1 };
            CL_CHECK(clEnqueueNDRangeKernel(backend_ctx->queue, kernel, 3, NULL, gws, lws, 0, NULL, NULL));
            restored = true;
        } else if (tensor->type == GGML_TYPE_Q4_0 &&
                   use_adreno_kernels(backend_ctx, parent) &&
                   !use_adreno_moe_kernels(backend_ctx, parent)) {
            // Dense q4_0 weight: stored noshuffle + transposed. Transpose q/d back into
            // scratch, then reconstruct AoS via the noshuffle restore.
            auto * extra = (ggml_tensor_extra_cl_q4_0 *) soa_src->extra;
            pool_key_buf = (uintptr_t) extra->q;
            const size_t size_q = (size_t) ggml_nelements(parent) / blck_size * (blck_size / 2);
            const size_t size_d = (size_t) ggml_nelements(parent) / blck_size * sizeof(ggml_fp16_t);

            cl_int err;
            cl_mem buf_tq = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE, size_q, NULL, &err);
            CL_CHECK(err);

            cl_mem buf_td = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE, size_d, NULL, &err);
            CL_CHECK(err);
            if (use_q4_0_bin_kernels(backend_ctx, parent)) {
                transpose_2d_as_32b(backend_ctx, extra->q, buf_tq, size_q, p_ne01, p_ne00 / 8);
            } else {
                transpose_2d_as_16b(backend_ctx, extra->q, buf_tq, size_q, p_ne01, p_ne00 / 4);
            }
            transpose_2d_as_16b(backend_ctx, extra->d, buf_td, size_d, p_ne01, p_ne00 / 32);

            cl_uchar mask_0F = 0x0F;
            cl_uchar mask_F0 = 0xF0;
            cl_kernel kernel = backend_ctx->repack.kernel_restore_block_q4_0_noshuffle;
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &buf_tq));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &buf_td));
            CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &aos));
            CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_uchar), &mask_0F));
            CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_uchar), &mask_F0));

            const size_t n_blk = parent_nbytes / block_bytes;
            size_t gws[] = { n_blk, 1, 1 };
            size_t lws[] = { 1, 1, 1 };
            CL_CHECK(clEnqueueNDRangeKernel(backend_ctx->queue, kernel, 3, NULL, gws, lws, 0, NULL, NULL));
            // Retained by the runtime while the restore kernel is queued.
            CL_CHECK(clReleaseMemObject(buf_tq));
            CL_CHECK(clReleaseMemObject(buf_td));
            restored = true;
        }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

        if (!restored) {
            cl_kernel kernel;
            if (tensor->type == GGML_TYPE_Q8_0) {
                auto * extra = (ggml_tensor_extra_cl_q8_0 *) soa_src->extra;
                kernel = backend_ctx->repack.kernel_restore_block_q8_0;
                CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &extra->q));
                CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &extra->d));
                CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &aos));
                pool_key_buf = (uintptr_t) extra->q;
            } else {
                auto * extra = (ggml_tensor_extra_cl_q4_0 *) soa_src->extra;
                kernel = backend_ctx->repack.kernel_restore_block_q4_0;
                CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &extra->q));
                CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &extra->d));
                CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &aos));
                pool_key_buf = (uintptr_t) extra->q;
            }

            const size_t n_blocks = parent_nbytes / block_bytes;
            size_t gws_rec[] = { n_blocks, 1, 1 };
            size_t lws_rec[] = { 1, 1, 1 };
            CL_CHECK(clEnqueueNDRangeKernel(backend_ctx->queue, kernel, 3, NULL, gws_rec, lws_rec, 0, NULL, NULL));
        }

        (void) parent_row_blocks;
        (void) parent_row_bytes;
        src_buf    = aos;
        src_offset = tensor->view_offs;
        src_nb1    = tensor->nb[1];
        src_nb2    = tensor->nb[2];
        src_nb3    = tensor->nb[3];

        if (extra_reconstruct) {
            *extra_reconstruct = aos;
        } else {
            // src_buf aliases aos and is still consumed by the dequant kernel below;
            // defer the release until after that enqueue (OpenCL retains the memobj
            // while the queued kernel references it).
            owned_scratch = aos;
        }
    } else {
        auto * extra = (ggml_tensor_extra_cl *) tensor->extra;
        GGML_ASSERT(extra && extra->data_device);
        src_buf    = extra->data_device;
        src_offset = extra->offset + tensor->view_offs;
        src_nb1    = tensor->nb[1];
        src_nb2    = tensor->nb[2];
        src_nb3    = tensor->nb[3];
        pool_key_buf = (uintptr_t) extra->data_device;
        pool_key_off = (cl_ulong) src_offset;
    }

    const cl_int nblk0 = (cl_int) (tensor->ne[0] / ggml_blck_size(tensor->type));
    const cl_int ne1_  = (cl_int) tensor->ne[1];
    const cl_int ne2_  = (cl_int) tensor->ne[2];
    const cl_int ne3_  = (cl_int) tensor->ne[3];

    const size_t out_bytes = (size_t) ggml_nelements(tensor) * sizeof(ggml_fp16_t);

    // Reuse a pooled f16 buffer for this KV-cache view across decode steps instead of
    // allocating one per attention op — the per-op alloc/free churn exhausts the
    // allocator on deep-context 20 GB MoE decode. The pool owns the buffer (released at
    // teardown); the caller must NOT release the returned cl_mem.
    cl_mem out = nullptr;
    {
        auto & pool = backend_ctx->dequant_f16_pool;
        ggml_backend_opencl_context::ImagePoolKey key{pool_key_buf, (uint64_t) pool_key_off};
        auto it = pool.find(key);
        if (it != pool.end() && it->second.k_bytes >= out_bytes && it->second.image) {
            out = it->second.image;
        } else {
            if (it != pool.end()) {
                if (it->second.image) CL_CHECK(clReleaseMemObject(it->second.image));
                pool.erase(it);
            }
            cl_int err = CL_SUCCESS;
            out = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE, out_bytes, NULL, &err);
            CL_CHECK(err);
            ggml_backend_opencl_context::ImagePoolEntry entry;
            entry.image   = out;
            entry.k_bytes = out_bytes;
            pool[key]     = entry;
        }
    }

    cl_kernel dq_kernel = tensor->type == GGML_TYPE_Q8_0
        ? backend_ctx->repack.kernel_dequant_q8_0_f16_view_aos
        : backend_ctx->repack.kernel_dequant_q4_0_f16_view_aos;

    CL_CHECK(clSetKernelArg(dq_kernel, 0, sizeof(cl_mem),   &src_buf));
    CL_CHECK(clSetKernelArg(dq_kernel, 1, sizeof(cl_ulong), &src_offset));
    CL_CHECK(clSetKernelArg(dq_kernel, 2, sizeof(cl_ulong), &src_nb1));
    CL_CHECK(clSetKernelArg(dq_kernel, 3, sizeof(cl_ulong), &src_nb2));
    CL_CHECK(clSetKernelArg(dq_kernel, 4, sizeof(cl_ulong), &src_nb3));
    CL_CHECK(clSetKernelArg(dq_kernel, 5, sizeof(cl_int),   &nblk0));
    CL_CHECK(clSetKernelArg(dq_kernel, 6, sizeof(cl_int),   &ne1_));
    CL_CHECK(clSetKernelArg(dq_kernel, 7, sizeof(cl_int),   &ne2_));
    CL_CHECK(clSetKernelArg(dq_kernel, 8, sizeof(cl_int),   &ne3_));
    CL_CHECK(clSetKernelArg(dq_kernel, 9, sizeof(cl_mem),   &out));

    size_t gws[3] = { (size_t) nblk0, (size_t) ne1_, (size_t) (ne2_ * ne3_) };
    size_t lws[3] = { 1, 1, 1 };
    CL_CHECK(clEnqueueNDRangeKernel(backend_ctx->queue, dq_kernel, 3, NULL, gws, lws, 0, NULL, NULL));

    // Safe to drop our reference now: the enqueue above holds it until the kernel runs.
    if (owned_scratch) {
        CL_CHECK(clReleaseMemObject(owned_scratch));
    }

    return out;
}

// Look up or create a pooled image1d_buffer over a KV-cache view (parent
// buffer + offset). Reuse across decode steps avoids per-call sub-buffer +
// image churn that catastrophically slows down 64-layer / 20 GB models. The
// pool grows the image if a later dispatch sees a larger byte-span; the
// entry is released only at backend teardown.
cl_mem ggml_cl_img_pool_get_or_create(
    ggml_backend_opencl_context * backend_ctx,
    std::map<ggml_backend_opencl_context::ImagePoolKey,
             ggml_backend_opencl_context::ImagePoolEntry> & pool,
    cl_mem data_device,
    cl_ulong offset0,
    size_t required_bytes,
    cl_channel_type channel_data_type)
{
    ggml_backend_opencl_context::ImagePoolKey key{(uintptr_t)data_device, (uint64_t)offset0};
    auto it = pool.find(key);
    if (it != pool.end()
        && it->second.k_bytes >= required_bytes
        && it->second.channel_data_type == channel_data_type
        && it->second.image != nullptr) {
        return it->second.image;
    }

    // Need to create or recreate. Release any stale entry first.
    if (it != pool.end()) {
        if (it->second.image)      CL_CHECK(clReleaseMemObject(it->second.image));
        if (it->second.sub_buffer) CL_CHECK(clReleaseMemObject(it->second.sub_buffer));
        pool.erase(it);
    }

    cl_int status = CL_SUCCESS;
    cl_buffer_region region = {};
    region.origin = (size_t)offset0;
    region.size   = required_bytes;
    cl_mem sub = clCreateSubBuffer(data_device, 0,
                                   CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
    if (status != CL_SUCCESS) {
        return nullptr;
    }

    const size_t pixel_size = (channel_data_type == CL_HALF_FLOAT) ? 8 : 16;
    cl_image_format fmt = {CL_RGBA, channel_data_type};
    cl_image_desc   desc = {};
    desc.image_type   = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    desc.image_width  = required_bytes / pixel_size;
    desc.buffer       = sub;
    cl_mem img = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY,
                               &fmt, &desc, NULL, &status);
    if (status != CL_SUCCESS) {
        CL_CHECK(clReleaseMemObject(sub));
        return nullptr;
    }

    ggml_backend_opencl_context::ImagePoolEntry entry;
    entry.sub_buffer = sub;
    entry.image      = img;
    entry.k_bytes    = required_bytes;
    entry.channel_data_type = channel_data_type;
    pool[key] = entry;
    return img;
}

// CL_R/CL_UNSIGNED_INT32 (4-byte pixel) image1d_buffer over a quantized K cache,
// pooled like the f16 KQ image. Used by the q8_0 GQA-coalesced KQ image kernel so
// the q8_0 K reads go through the texture-cache lane (the f16 KQ win that a plain
// buffer kernel can't get). required_bytes must be a multiple of 4.
static cl_mem ggml_cl_img_pool_get_or_create_r32(
    ggml_backend_opencl_context * backend_ctx,
    std::map<ggml_backend_opencl_context::ImagePoolKey,
             ggml_backend_opencl_context::ImagePoolEntry> & pool,
    cl_mem data_device,
    cl_ulong offset0,
    size_t required_bytes)
{
    ggml_backend_opencl_context::ImagePoolKey key{(uintptr_t)data_device, (uint64_t)offset0};
    auto it = pool.find(key);
    if (it != pool.end()
        && it->second.k_bytes >= required_bytes
        && it->second.channel_data_type == CL_UNSIGNED_INT32
        && it->second.image != nullptr) {
        return it->second.image;
    }
    if (it != pool.end()) {
        if (it->second.image)      CL_CHECK(clReleaseMemObject(it->second.image));
        if (it->second.sub_buffer) CL_CHECK(clReleaseMemObject(it->second.sub_buffer));
        pool.erase(it);
    }

    cl_int status = CL_SUCCESS;
    cl_buffer_region region = {};
    region.origin = (size_t)offset0;
    region.size   = required_bytes;
    cl_mem sub = clCreateSubBuffer(data_device, 0,
                                   CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
    if (status != CL_SUCCESS) {
        return nullptr;
    }

    cl_image_format fmt = {CL_R, CL_UNSIGNED_INT32};
    cl_image_desc   desc = {};
    desc.image_type   = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    desc.image_width  = required_bytes / 4;   // 4-byte pixels
    desc.buffer       = sub;
    cl_mem img = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY,
                               &fmt, &desc, NULL, &status);
    if (status != CL_SUCCESS) {
        CL_CHECK(clReleaseMemObject(sub));
        return nullptr;
    }

    ggml_backend_opencl_context::ImagePoolEntry entry;
    entry.sub_buffer = sub;
    entry.image      = img;
    entry.k_bytes    = required_bytes;
    entry.channel_data_type = CL_UNSIGNED_INT32;
    pool[key] = entry;
    return img;
}

// smallest ne11 the GEMM is used for at all
static int ggml_cl_kquant_plane_gemm_min_n() {
    return ggml_cl_env_int("GGML_OPENCL_KQUANT_PLANE_GEMM_MIN_N", 3);
}

// largest ne11 served by the narrow tile
static int ggml_cl_kquant_plane_gemm_narrow_max_n() {
    return ggml_cl_env_int("GGML_OPENCL_KQUANT_PLANE_GEMM_NARROW_MAX_N", 16);
}

// Gated on the generation and not on a chip name, following the other A7X
// compiler carve-outs here: the bug belongs to that compiler generation and
// older, so a part reporting an older generation should decline too.
//
// E17.51 (Adreno 850) failed the same cases (n = 16, 32, 512 at ERR 0.02..0.35);
// E17.52 passes them all, and the GEMM is 6x (q2_K) and 9.5x (q3_K) the l4_lm.
static bool ggml_cl_kquant_plane_dp4a_gemm_on(const ggml_backend_opencl_context * backend_ctx) {
    if (const char * e = getenv("GGML_OPENCL_KQUANT_PLANE_DP4A_GEMM")) {
        if (e[0]) {
            return atoi(e) != 0;
        }
    }
    if (adreno_e17_plane_gemm_bad(backend_ctx)) {
        return false;
    }
    return !(backend_ctx->gpu_family == GPU_FAMILY::ADRENO
             && backend_ctx->adreno_gen <= ADRENO_GPU_GEN::A7X);
}


// Plane-split Q2_K / Q3_K matmul. A split weight cannot be read by any of the
// AoS kernels, so every dispatch that can see one of these types has to come
// through here first and take the answer.
//
// Two kernels: the dp4a prefill GEMM when the shape and the device support it,
// and otherwise the plane GEMV, which handles any ne11 (it just loses to the
// GEMM once there are enough columns to fill a tile).
static bool ggml_cl_mul_mat_kquant_plane(
        ggml_backend_opencl_context * backend_ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        ggml_tensor_extra_cl * extra1, ggml_tensor_extra_cl * extrad,
        cl_ulong offset1, cl_ulong offsetd,
        int ne00, int ne01, int ne02, int ne03,
        int ne10, int ne11, int ne12, int ne13, int ne0, int ne1) {
    const bool is_q2k = ggml_cl_q2k_is_split(backend_ctx, src0);
    const bool is_q3k = ggml_cl_q3k_is_split(backend_ctx, src0);
    if (!is_q2k && !is_q3k) {
        return false;
    }
    // The planes are laid out for a 2D (row, super-block) read, so batched and
    // broadcast shapes are not expressible in them. ggml_backend_opencl_supports_op
    // declines those for a split weight, which is what keeps this from firing --
    // and there is deliberately no fallback here, because every fallback would be
    // an AoS kernel reading the planes as blocks.
    GGML_ASSERT(ne00 % 256 == 0 && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
                "q2_K/q3_K plane split reached a shape supports_op should have declined");

    // Narrow tile for the verify band, wide for prefill. A batch narrower than
    // the tile pays the whole tile, so this boundary is worth a lot: on an X2-90
    // ne11 = 8 through the narrow tile is +78% against the GEMV it replaces.
    const bool use_narrow_tile = ne11 <= ggml_cl_kquant_plane_gemm_narrow_max_n();
    const int  gemm_ts = use_narrow_tile ? backend_ctx->kquant_plane_gemm_ts_narrow
                                         : backend_ctx->kquant_plane_gemm_ts_wide;
    cl_kernel gemm = is_q2k
        ? (use_narrow_tile ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q2_k_q8_1_dp4a_narrow
                           : backend_ctx->mul_mat.kernel_gemm_noshuffle_q2_k_q8_1_dp4a)
        : (use_narrow_tile ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q3_k_q8_1_dp4a_narrow
                           : backend_ctx->mul_mat.kernel_gemm_noshuffle_q3_k_q8_1_dp4a);

    // dp4a prefill GEMM: needs the integer dot product, a compiler that does not
    // miscompile it, a full row tile, and enough columns to be worth the q8_1
    // pre-pass. When it is declined the GEMV below serves prefill too.
    if (gemm && backend_ctx->has_integer_dot_product
            && ggml_cl_kquant_plane_dp4a_gemm_on(backend_ctx)
            && ne11 > ggml_cl_kquant_plane_gemm_min_n() && ne01 % 64 == 0) {
        const int M = ne01, N = ne11, K = ne00;
        cl_context context = backend_ctx->context;
        cl_int err = CL_SUCCESS;

        cl_buffer_region areg;
        areg.origin = offset1;
        areg.size   = (size_t)K * N * sizeof(float);
        cl_mem a_sub = nullptr;
        CL_CHECK((a_sub = clCreateSubBuffer(extra1->data_device, 0,
            CL_BUFFER_CREATE_TYPE_REGION, &areg, &err), err));

        const size_t n_blocks = (size_t)N * (K / 32);
        backend_ctx->prealloc_moe_qa.allocate(context, (size_t)N * K * sizeof(cl_char));
        backend_ctx->prealloc_moe_da.allocate(context, n_blocks * sizeof(cl_half));
        backend_ctx->prealloc_moe_sa.allocate(context, n_blocks * sizeof(cl_half));

        cl_int tb = (cl_int)n_blocks;
        cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
        CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &a_sub));
        CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
        CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
        CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
        CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
        size_t q_local[1]  = { 64 };
        size_t q_global[1] = { (size_t)(((n_blocks + 63) / 64) * 64) };
        backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

        int ai = 0;
        if (is_q2k) {
            ggml_tensor_extra_cl_q2_K_ns * ex0 = (ggml_tensor_extra_cl_q2_K_ns *)src0->extra;
            CL_CHECK(clSetKernelArg(gemm, ai++, sizeof(cl_mem), &ex0->qs));
            CL_CHECK(clSetKernelArg(gemm, ai++, sizeof(cl_mem), &ex0->sc));
            CL_CHECK(clSetKernelArg(gemm, ai++, sizeof(cl_mem), &ex0->dm));
        } else {
            ggml_tensor_extra_cl_q3_K_ns * ex0 = (ggml_tensor_extra_cl_q3_K_ns *)src0->extra;
            CL_CHECK(clSetKernelArg(gemm, ai++, sizeof(cl_mem), &ex0->qs));
            CL_CHECK(clSetKernelArg(gemm, ai++, sizeof(cl_mem), &ex0->hm));
            CL_CHECK(clSetKernelArg(gemm, ai++, sizeof(cl_mem), &ex0->sc));
            CL_CHECK(clSetKernelArg(gemm, ai++, sizeof(cl_mem), &ex0->d));
        }
        CL_CHECK(clSetKernelArg(gemm, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
        CL_CHECK(clSetKernelArg(gemm, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
        CL_CHECK(clSetKernelArg(gemm, ai++, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(gemm, ai++, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(gemm, ai++, sizeof(cl_int),   &M));
        CL_CHECK(clSetKernelArg(gemm, ai++, sizeof(cl_int),   &N));
        CL_CHECK(clSetKernelArg(gemm, ai++, sizeof(cl_int),   &K));

        size_t d_local[3]  = { 64, 1, 1 };
        // columns per workgroup == the tile the program was COMPILED with; a
        // literal here silently under-launches when that tile is narrowed
        size_t d_global[3] = { 64, (size_t)CEIL_DIV(M, 64), (size_t)CEIL_DIV(N, gemm_ts) };
        backend_ctx->enqueue_ndrange_kernel(gemm, 3, d_global, d_local, dst);

        CL_CHECK(clReleaseMemObject(a_sub));
        return true;
    }

    // Plane GEMV, for every shape the GEMM above declines.
    cl_kernel fk = is_q2k ? backend_ctx->mul_mat.kernel_mul_mv_q2_k_f32_flat
                          : backend_ctx->mul_mat.kernel_mul_mv_q3_k_f32_flat;
    GGML_ASSERT(fk != nullptr && "q2_K/q3_K plane GEMV missing");
    const int nsg = is_q2k ? backend_ctx->q2k_mv_nsg_eff : backend_ctx->q3k_mv_nsg_eff;
    const size_t rows_wg = 64u * (size_t)(is_q2k ? ggml_cl_q2k_mv_r()
                                                 : ggml_cl_q3k_mv_r(backend_ctx));

    cl_int ai = 0;
    if (is_q2k) {
        ggml_tensor_extra_cl_q2_K_ns * ex0 = (ggml_tensor_extra_cl_q2_K_ns *)src0->extra;
        CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem), &ex0->qs));
        CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem), &ex0->sc));
        CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem), &ex0->dm));
    } else {
        ggml_tensor_extra_cl_q3_K_ns * ex0 = (ggml_tensor_extra_cl_q3_K_ns *)src0->extra;
        CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem), &ex0->qs));
        CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem), &ex0->hm));
        CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem), &ex0->sc));
        CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem), &ex0->d));
    }
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne10));
    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne0));

    size_t f_global[3] = { CEIL_DIV((size_t)ne01, rows_wg) * 64,
                           (size_t)ne11 * (size_t)nsg, 1 };
    size_t f_local[3]  = { 64, (size_t)nsg, 1 };
    backend_ctx->enqueue_ndrange_kernel(fk, 3, f_global, f_local, dst);

    GGML_UNUSED(src1);
    GGML_UNUSED(ne1);
    return true;
}

// Lanes per row (as a log2) for kernel_gemv_{f32,f16}_f32_mcr: the widest power of two that
// still gives each lane at least four float4 of K (64 at K=2560, 16 at K=256), never under 4.
static int ggml_cl_mcr_lpr_log2(int ne00) {
    int lpr_log2 = 6;
    while (lpr_log2 > 2 && ((ne00 / 4) >> lpr_log2) < 4) {
        lpr_log2--;
    }
    return lpr_log2;
}

// The row-shared GEMV launches one work-group per (64 >> lpr_log2) rows, so a skinny weight
// gets too few to fill the part: Qwen3.8's 48-row ssm_alpha/ssm_beta run 52.7 us there against
// 29.5 us on the per-(row, column) kernel at width 8 on the X2-90, while gemma-4's 256-row
// inp_gate runs 40.8 against 130.7. Take it from 256 work-groups, or past the 512 rows the
// per-(row, column) kernel stops at.
// Default for the row-shared small-N GEMV: measured on the X2-90 and the Adreno 840 (gemma-4-E4B MTP
// verify GPU time -7% and -11..-14%) and the 850 (E17 compiler; E4B MTP +17..23%).
static bool ggml_cl_mcr_default_on(const ggml_backend_opencl_context * backend_ctx) {
    return backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E || backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X ||
           backend_ctx->adreno_gen == ADRENO_GPU_GEN::X1E;
}

static bool ggml_cl_mcr_wide_enough(int ne00, int ne01) {
    const int rows_per_wg = 64 >> ggml_cl_mcr_lpr_log2(ne00);
    return ne01 > 512 || (ne01 + rows_per_wg - 1) / rows_per_wg >= 256;
}

// Subgroups the IQ4_XS plane-split decode GEMV splits K across. One row per
// lane alone leaves only M work items, which is 2.5x slower than the AoS
// kernel; the K-split is what puts the wave count back.
// Read the IQ4_XS quant plane through an image1d_buffer in the prefill GEMM.
// q4_K ships the equivalent by default and so does this now: measured on X2-90,
// 3B pp512 776.7 -> 843.4 (+8.6%) and Qwen3.8-27B 79.78 -> 83.25 (+4.3%), with
// perplexity identical to four decimals. Gated with the rest of the X2 defaults
// because a texture path is a per-generation question, not a portable win.
static bool ggml_cl_iq4xs_wimg_on(const ggml_backend_opencl_context * backend_ctx) {
    static const char * const e = getenv("GGML_OPENCL_IQ4XS_WIMG");
    if (e && *e) {
        return atoi(e) != 0;
    }
    return backend_ctx->adreno_x2_class();
}

// Weights through the texture in the DECODE GEMV. Separate knob from the prefill
// one: the two kernels have different lane-to-texel mappings, and the standing
// rule that a texture pays only when a lane takes a whole texel is satisfied here
// (a lane owns a row pair == one uint) but not there.
// Measured on X2-90: 3B tg32 27.66 -> 29.50 (+7%), Qwen3.8-27B 4.30 -> 4.44
// (+3.3%), decode-path perplexity identical. Gated with the rest of the X2
// defaults -- a texture path is a per-generation question.
static bool ggml_cl_iq4xs_mv_wimg_on(const ggml_backend_opencl_context * backend_ctx) {
    static const char * const e = getenv("GGML_OPENCL_IQ4XS_MV_WIMG");
    if (e && *e) {
        return atoi(e) != 0;
    }
    return backend_ctx->adreno_x2_class();
}

// How a nibble becomes its codebook value -- the kernel's dominant cost. The
// modes and their measurements are in the kernel header. 3 holds the table as
// immediates behind a select chain so it never reaches memory at all.
int ggml_cl_iq4xs_mv_cb() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ4XS_MV_CB", 3);
    return v;
}

// Cost probe only, wrong math -- see the kernel header.
int ggml_cl_iq4xs_mv_abl() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ4XS_MV_ABL", 0);
    return v;
}

// A plane-split GEMV's workgroup is 64 * NSG and NSG is a compile-time -D, so the
// same source builds at any width -- what varies is what the DEVICE will launch.
// CL_KERNEL_WORK_GROUP_SIZE is PER-KERNEL and shrinks as register pressure grows,
// so it cannot be predicted from the shape or from another device.
//
// 🔴 This was not hypothetical. kernel_mul_mv_iq4_xs_f32_flat at the default
// NSG=8 (512 work items) is REFUSED on an Adreno 850 -- clEnqueueNDRangeKernel
// returns -54 CL_INVALID_WORK_GROUP_SIZE and the backend's GGML_ASSERT kills the
// process. The same kernel and binary launch fine on the 840 and the X2-90; it is
// the 850's E17.51 compiler spending more registers. It went unnoticed because no
// MUL_MAT test reached this kernel until the IQ types were added to the large
// decode-GEMV case, and because a model would simply crash rather than run slowly.
//
// Same shape of fix as ggml_opencl_try_fa_mq_narrow: ask the device, then narrow.
// Returns the largest w <= nsg with 64*w within the kernel's ceiling.
int ggml_cl_nsg_fit(ggml_backend_opencl_context * backend_ctx, cl_kernel k,
                           int nsg, const char * what) {
    size_t cap = 0;
    if (k == nullptr ||
        clGetKernelWorkGroupInfo(k, backend_ctx->device, CL_KERNEL_WORK_GROUP_SIZE,
                                 sizeof(cap), &cap, NULL) != CL_SUCCESS || cap == 0) {
        return nsg;   // cannot tell: leave the preference alone
    }
    int w = nsg;
    while (w > 1 && (size_t) 64 * w > cap) {
        w >>= 1;
    }
    if (w != nsg) {
        GGML_LOG_WARN("ggml_opencl: %s workgroup %d refused (kernel max %zu), using %d\n",
                      what, 64 * nsg, cap, 64 * w);
    }
    return w;
}

int ggml_cl_iq4xs_mv_nsg() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ4XS_MV_NSG", 8);
    return v;
}

// One work item per row pair, reading both rows' ushorts as one uint, so a wave
// moves 256 bytes per weight load instead of 128.
int ggml_cl_iq4xs_mv_r2() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ4XS_MV_R2", 1);
    return v;
}

// Four rows per lane instead of two -- a uint2 weight load rather than a uint.
// Measured +1.5% on a 3B and -3.0% on a 27B, so it stays off; see the kernel
// header, including why turning it on needs more than this flag.
int ggml_cl_iq4xs_mv_r4() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ4XS_MV_R4", 0);
    return v;
}

// Same two knobs for the IQ3_S plane-split decode GEMV. Its quant plane is one
// uchar per 4 weights rather than a ushort, so the row pairing only gets a wave
// to 128 bytes per weight load where IQ4_XS reaches 256.
// Read the ACTIVATION through an image in the IQ3_S decode GEMV. The kernel's own
// cost probe says the codebook gather is 0.2% of that loop while the activation
// load is 13.2%, and the load is 64x redundant (every lane of a subgroup reads the
// same address). A wave-uniform image read is established free on this part.
// MEASURED, arms repeated, and it clears the per-dispatch image creation easily:
//     3B IQ3_M      tg64  32.408 / 32.310  ->  35.758 / 35.778   +10.5%
//     27B UD-IQ3_S  tg32   5.106 /  5.097  ->   5.242 /  5.246    +2.8%
// wikitext PPL 7.3619 either way, prefill unchanged (887.7 -> 884.8, noise).
// +10.5% against a 13.2% ceiling means the image creation costs little even at
// ~100 dispatches per token. Default follows the per-generation texture gate,
// like every other texture path here.
int ggml_cl_gridimg_default(const ggml_backend_opencl_context * backend_ctx, const char * env);

// The IQ2_S twin. Same wave-uniform activation read, and applied to all three
// kernels in that file -- its fused GLU is default ON and serves ffn_gate+ffn_up,
// so texturing only the plain GEMV would leave most of the decode frame alone.
// MEASURED NEGATIVE on IQ4_XS: -3.7%, arms repeated.
//     3B IQ4_XS tg64  39.961 / 39.877  ->  38.322 / 38.452
// PPL 7.2534 either way, prefill unchanged. DEFAULT OFF.
//
// 🔑 This is where the activation texture stops paying, and the boundary is the
// weight of the kernel per weight, not the redundancy of the read -- which is
// identical in all of them. IQ2_S (+20.0%) and IQ3_S (+10.5%) spend a codebook
// gather, a sign table and several float ops per 8 weights, so the activation
// load is a large share and hiding it behind the texture unit wins. IQ4_XS is a
// LINEAR quant with none of that: it is the fastest IQ decode in the roster at
// 40.0, the activation is a correspondingly bigger fraction of a much smaller
// total, and the texture path's own latency plus the per-dispatch image no longer
// clears it.
//
// ⇒ Try this on the heavy codebook types; do not assume it for the light ones.
int ggml_cl_iq4xs_mv_aimg(const ggml_backend_opencl_context * backend_ctx) {
    GGML_UNUSED(backend_ctx);
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ4XS_MV_AIMG", 0);
    return v;
}

// The IQ1S twin. Codebook gather plus a delta term per 8 weights puts it on the
// paying side of the boundary IQ4_XS drew; applied to every kernel in its file.
int ggml_cl_iq1s_mv_aimg(const ggml_backend_opencl_context * backend_ctx) {
    return ggml_cl_gridimg_default(backend_ctx, "GGML_OPENCL_IQ1S_MV_AIMG");
}

// The IQ1M twin. Codebook gather plus a delta term per 8 weights puts it on the
// paying side of the boundary IQ4_XS drew; applied to every kernel in its file.
int ggml_cl_iq1m_mv_aimg(const ggml_backend_opencl_context * backend_ctx) {
    return ggml_cl_gridimg_default(backend_ctx, "GGML_OPENCL_IQ1M_MV_AIMG");
}

// The IQ2XXS twin. Codebook gather plus a delta term per 8 weights puts it on the
// paying side of the boundary IQ4_XS drew; applied to every kernel in its file.
int ggml_cl_iq2xxs_mv_aimg(const ggml_backend_opencl_context * backend_ctx) {
    return ggml_cl_gridimg_default(backend_ctx, "GGML_OPENCL_IQ2XXS_MV_AIMG");
}

// The IQ2XS twin. Codebook gather plus a delta term per 8 weights puts it on the
// paying side of the boundary IQ4_XS drew; applied to every kernel in its file.
int ggml_cl_iq2xs_mv_aimg(const ggml_backend_opencl_context * backend_ctx) {
    return ggml_cl_gridimg_default(backend_ctx, "GGML_OPENCL_IQ2XS_MV_AIMG");
}

// The IQ3XXS twin. Codebook gather plus a delta term per 8 weights puts it on the
// paying side of the boundary IQ4_XS drew; applied to every kernel in its file.
int ggml_cl_iq3xxs_mv_aimg(const ggml_backend_opencl_context * backend_ctx) {
    return ggml_cl_gridimg_default(backend_ctx, "GGML_OPENCL_IQ3XXS_MV_AIMG");
}

int ggml_cl_iq2s_mv_aimg(const ggml_backend_opencl_context * backend_ctx) {
    return ggml_cl_gridimg_default(backend_ctx, "GGML_OPENCL_IQ2S_MV_AIMG");
}

int ggml_cl_iq3s_mv_aimg(const ggml_backend_opencl_context * backend_ctx) {
    return ggml_cl_gridimg_default(backend_ctx, "GGML_OPENCL_IQ3S_MV_AIMG");
}

// The IQ3_S twin of ggml_cl_iq1s_mv_mc -- same band and same shape, but DEFAULT
// OFF, because on this type there is nothing to amortise.
//
// 3B IQ3_M, prompt t/s, sharing the sign-applied values: n=2 -0.3%, n=4 +2.3%,
// n=8 +0.1%, n=16 -0.9%. A wash. Sharing only the GATHER (what the siblings do)
// was -4 to -7%, because the per-column iq3s_vals then doubles the sign work.
//
// The size of this win tracks how much per-step WEIGHT work a type has to
// amortise, which its own ablation already reports:
//   IQ2_S   four gathers per step        +26.7% .. +50.2%
//   IQ1_S   two gathers, no signs         +8.5% .. +17.3%
//   IQ3_S   gather is 0.2% of decode      wash
// IQ3_S is the one type in the family that is COMPUTE bound -- it loses 33%
// under doubled arithmetic at fixed loads where IQ1_S is flat -- so halving its
// weight traffic buys almost nothing. Kept reachable so the boundary is recorded.
static int ggml_cl_iq3s_mv_mc() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ3S_MC", 0);
    return v ? 1 : 0;
}

int ggml_cl_iq3s_mv_nsg() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ3S_MV_NSG", 8);
    return v;
}

int ggml_cl_iq3s_mv_r2() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ3S_MV_R2", 1);
    return v;
}

// Four rows per lane for the PLAIN IQ3_S decode GEMV only. Per kernel on purpose:
// the fold is bounded by the ~512 B/WI spill cliff and IQ1_S showed that one
// kernel crossing it takes a whole type negative. The plain kernel is also the
// only one that matters here -- it is 100% of the iq3_s time in a 3B IQ3_M
// decode, because the fusion is default off for this type and the split-K
// heuristic leaves that shape at ksplit=1.
int ggml_cl_iq3s_mv_r4() {
    return ggml_cl_env_int("GGML_OPENCL_IQ3S_MV_R4", 0) ? 1 : 0;
}

// Rows the widest IQ3_S fold reads as one word; the plane split has to satisfy it.
int ggml_cl_iq3s_mv_r_max() {
    return ggml_cl_iq3s_mv_r4() ? 4 : (ggml_cl_iq3s_mv_r2() ? 2 : 1);
}

// Stage the 2 KB iq3s_grid in local memory rather than reading it from
// __constant at a divergent index, as the IQ2_S GEMV does with its 8 KB table.
// Measured at -16.5% and left off; see the kernel header.
// Apply the per-weight signs with one XOR of the float sign bit rather than four
// conditional negations. The three grid GEMVs share the helper verbatim, but the
// change does NOT share a sign: +4.6% on IQ3_XXS and +1.6% on IQ2_S, but -4.7% on
// IQ3_S. One knob per kernel, each set by its own measurement.
int ggml_cl_iq3s_mv_signxor() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ3S_MV_SIGNXOR", 0);
    return v;
}

int ggml_cl_iq3xxs_mv_signxor() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ3XXS_MV_SIGNXOR", 1);
    return v;
}

int ggml_cl_iq2s_mv_signxor() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ2S_MV_SIGNXOR", 1);
    return v;
}

// Address space for the 512-entry iq3s grid: 0 __constant, 1 program-scope
// __global. Measured at -7.5% and left off -- a 2 KB table does not pay for the
// __constant path the way the 16-entry IQ4_XS codebook did. See the kernel header.
int ggml_cl_iq3s_mv_gridsrc() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ3S_MV_GRIDSRC", 0);
    return v;
}

// Read the grid through an image1d_buffer instead of staging it in local memory.
// The staged grid is worth +20-25% over __constant, so the divergent grid read is
// what these kernels cost; the texture path is the remaining tier that serves a
// gather. See the kernel headers.
// Measured X2-90, bracketed, output byte-identical (same table, different tier):
// UD-IQ1_S tg64 24.50 -> 25.11 (+2.5%), UD-IQ2_M 23.46 -> 24.52 (+4.4%). It also
// takes the kernels' local memory from 12288 to 4096 B/WG. Gated with the other
// texture paths -- which tier wins is a per-generation question.
int ggml_cl_gridimg_default(const ggml_backend_opencl_context * backend_ctx,
                                   const char * env) {
    if (const char * e = getenv(env)) {
        if (e[0]) {
            return atoi(e);
        }
    }
    return backend_ctx->adreno_x2_class() ? 1 : 0;
}

int ggml_cl_iq1s_mv_gridimg(const ggml_backend_opencl_context * backend_ctx) {
    return ggml_cl_gridimg_default(backend_ctx, "GGML_OPENCL_IQ1S_MV_GRIDIMG");
}

// Fuse ffn_gate + ffn_up + GLU for IQ2_S decode. Both GEMVs read the same
// activation and are 31.1% of a UD-IQ2_M decode frame between them; the q4_0
// equivalent is worth +10.2%. Coherent but not byte-identical, like that one.
// Same fusion for IQ1_S, where gate+up are an even larger share: 717 ms of a
// 2138 ms UD-IQ1_S decode frame, 33.5%.
// Workgroup-level K split for the IQ decode GEMVs. These launch ceil(M/128)
// workgroups because their K split is internal, so a low-M projection runs a short
// tail on a half-idle device. Profiled on a UD-IQ2_M decode frame after the gate/up
// fusion, 52% of the frame sits at 50-75% occupancy on this 16-CU part.
// The IQ3_S twin. Note this is an OCCUPANCY change, so the reason the GLU
// fusion regressed on IQ3_S (it doubled that kernel's dominant codebook gather)
// does not apply here: splitting K leaves gathers per unit of work unchanged.
// MEASURED and it does not pay: +0.6% on a 3B (noise) and -1.5% on the 27B where
// IQ3_S is the whole model. DEFAULT OFF. The prediction written here beforehand --
// that split-K would behave unlike the GLU fusion because it is an occupancy change
// and leaves gathers per unit of work alone -- was WRONG for this kernel too.
static int ggml_cl_iq3s_splitk_on(const ggml_backend_opencl_context * backend_ctx) {
    GGML_UNUSED(backend_ctx);
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ3S_SPLITK", 0);
    return v;
}

static int ggml_cl_iq2s_splitk_on(const ggml_backend_opencl_context * backend_ctx) {
    static const char * const e = getenv("GGML_OPENCL_IQ2S_SPLITK");
    if (e && *e) {
        return atoi(e) != 0;
    }
    return backend_ctx->adreno_x2_class();
}

// The IQ1_S twin. IQ2_S pays (+7.1% on a 3B, +1.1% on a 27B) and IQ3_S does not
// (-1.5%), and no model separates them, so this one is measured rather than
// argued from either. Default follows whatever that measurement said.
// IQ2_XXS never had a K split, and a decode profile says that is now its whole
// problem: it runs at 8 or 24 workgroups on a 16-CU part and reaches 21% of the
// bandwidth this device can deliver, against 52% for the fully-occupied lm_head
// and 37-39% for the types that do have one. Third largest consumer of decode
// time in Llama-3.2-3B-UD-IQ1_S and the largest with an untried lever.
static int ggml_cl_iq2xxs_splitk_on(const ggml_backend_opencl_context * backend_ctx) {
    static const char * const e = getenv("GGML_OPENCL_IQ2XXS_SPLITK");
    if (e && *e) {
        return atoi(e) != 0;
    }
    return backend_ctx->adreno_x2_class();
}

static int ggml_cl_iq1s_splitk_on(const ggml_backend_opencl_context * backend_ctx) {
    static const char * const e = getenv("GGML_OPENCL_IQ1S_SPLITK");
    if (e && *e) {
        return atoi(e) != 0;
    }
    return backend_ctx->adreno_x2_class();
}

static int ggml_cl_iq4xs_splitk_on(const ggml_backend_opencl_context * backend_ctx) {
    GGML_UNUSED(backend_ctx);
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ4XS_SPLITK", 0);
    return v;
}

static int ggml_cl_iq1m_splitk_on(const ggml_backend_opencl_context * backend_ctx) {
    static const char * const e = getenv("GGML_OPENCL_IQ1M_SPLITK");
    if (e && *e) {
        return atoi(e) != 0;
    }
    return backend_ctx->adreno_x2_class();
}


// Same objective as ggml_opencl_cok_ksplit: maximise wg / (ceil(wg/CU) * CU), and
// prefer the SMALLER ksplit unless a larger one buys real occupancy, because the
// partial write and the reduce pass cost ksplit*M and one extra dispatch.
static int ggml_cl_iq_mv_ksplit(const ggml_backend_opencl_context * backend_ctx,
                                int base_wg, int nsb) {
    static const int pin = []{
        const char * e = getenv("GGML_OPENCL_IQ_MV_SPLITK_K"); return e ? atoi(e) : 0;
    }();
    int ksplit = 1;
    if (pin > 0) {
        ksplit = pin;
    } else {
        const int cu = backend_ctx->compute_units > 0 ? (int) backend_ctx->compute_units : 16;
        float best_eff = -1.0f;
        for (int kk = 1; kk <= 8; ++kk) {
            const int   wg    = base_wg * kk;
            const int   waves = (wg + cu - 1) / cu;
            const float eff   = (float) wg / (float) (waves * cu);
            if (eff > best_eff + 0.06f) { best_eff = eff; ksplit = kk; }
        }
    }
    ksplit = ksplit < 1 ? 1 : (ksplit > 8 ? 8 : ksplit);
    // every slice needs at least one super-block, and at least one per subgroup
    if (ksplit > nsb) { ksplit = nsb > 0 ? nsb : 1; }
    return ksplit;
}

int ggml_cl_iq2s_mv_gridimg(const ggml_backend_opencl_context * backend_ctx) {
    return ggml_cl_gridimg_default(backend_ctx, "GGML_OPENCL_IQ2S_MV_GRIDIMG");
}

// These two kept their grids in __constant because LOCAL memory lost on them
// (-16.5% and -5.3%; the tables are 2 KB and 1 KB, too small to earn the traffic).
// The image is a third tier and it beats both: q4b-IQ3_S tg64 19.59 -> 21.61
// (+10.4%), q4b-IQ3_XXS 18.92 -> 22.46 (+18.8%).
// 🔑 So "local memory lost" did NOT imply "__constant is the best available" --
// the three tiers had to be measured separately, per kernel.
int ggml_cl_iq1m_mv_gridimg(const ggml_backend_opencl_context * backend_ctx) {
    return ggml_cl_gridimg_default(backend_ctx, "GGML_OPENCL_IQ1M_MV_GRIDIMG");
}

// These two are the AoS IQ2_XXS / IQ2_XS kernels, which still run wherever the
// plane split declines (any non-X2 generation, or an odd row count). They run on
// EVERY device, so the image is off by default until each gen is measured.
// MEASURED A NULL on both AoS kernels: UD-IQ1_S 26.05 -> 26.06 (iq2_xxs) and
// Qwen3.8-27B 5.635 -> 5.653 (iq2_xs). The image wins on all five PLANE-SPLIT grid
// GEMVs (+2.5 to +18.8%) and does nothing on these two -- a different kernel family
// with a different access pattern. Left off. The image itself is created either
// way: clSetKernelArg accepts a null cl_mem for a buffer but not for an image, and
// the flat kernels below share these two singletons.
int ggml_cl_iq2xxs_mv_gridimg() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ2XXS_MV_GRIDIMG", 0);
    return v;
}

int ggml_cl_iq2xs_mv_gridimg() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ2XS_MV_GRIDIMG", 0);
    return v;
}

// The same three knobs as the other split grid types, for the IQ2_XXS and IQ2_XS
// plane GEMVs. Both quant planes are one unit per 8 weights, so both take the row
// pairing; the grid image is on by default because it won on all five split grid
// GEMVs that came before.
// The IQ2_XXS twin of ggml_cl_iq1s_mv_mc. This type gathers four times per step
// like IQ2_S, where the same change was +26.3% at ne11 2 and +59.2% at 8.
static int ggml_cl_iq2xxs_mv_mc() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ2XXS_MC", 1);
    return v ? 1 : 0;
}

// Columns per workgroup: 2 or 4.
int ggml_cl_iq2xxs_mv_nc() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ2XXS_NC", 4);
    return (v == 2 || v == 4) ? v : 4;
}

// The 4-column kernel does not fit a 512-work-item group, exactly as on IQ2_S,
// so its program is built and launched at four subgroups. The reduction array is
// sized by the compile-time count, so launch width must match build width.
int ggml_cl_iq2xxs_mv_mc4_nsg() {
    return 4;
}

int ggml_cl_iq2xxs_mv_nsg() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ2XXS_MV_NSG", 8);
    return v;
}

int ggml_cl_iq2xxs_mv_r2() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ2XXS_MV_R2", 1);
    return v;
}

int ggml_cl_iq2xxs_mv_signxor() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ2XXS_MV_SIGNXOR", 1);
    return v;
}

int ggml_cl_iq2xxs_flat_gridimg(const ggml_backend_opencl_context * backend_ctx) {
    return ggml_cl_gridimg_default(backend_ctx, "GGML_OPENCL_IQ2XXS_FLAT_GRIDIMG");
}

// Cost probe only, wrong math: 1 removes the codebook gather, 2 also removes the
// sign application. See the kernel header for why the probe has to consume the
// index. Bounds the payoff of a codebook rework before one gets built.
int ggml_cl_iq2xxs_mv_abl() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ2XXS_MV_ABL", 0);
    return v;
}

int ggml_cl_iq2xs_mv_nsg() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ2XS_MV_NSG", 8);
    return v;
}

int ggml_cl_iq2xs_mv_r2() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ2XS_MV_R2", 1);
    return v;
}

int ggml_cl_iq2xs_mv_signxor() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ2XS_MV_SIGNXOR", 1);
    return v;
}

int ggml_cl_iq2xs_flat_gridimg(const ggml_backend_opencl_context * backend_ctx) {
    return ggml_cl_gridimg_default(backend_ctx, "GGML_OPENCL_IQ2XS_FLAT_GRIDIMG");
}

// dp4a (int8) decode GEMV for IQ3_S. Justified by the additive work probe: this
// kernel loses 33% of its throughput when its arithmetic is doubled with the
// loads held fixed, and still 33% after the grid became an image, so the ALU is a
// large independent term. IQ1_S is +-0.0% under the same probe, which is why this
// is IQ3_S-only. Needs an activation q8_1 pre-pass, so it costs one extra
// dispatch per GEMV -- off until that trade is measured.
static int ggml_cl_iq3s_mv_dp4a() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ3S_MV_DP4A", 0);
    return v;
}

// Packed two's-complement negate instead of iq3s_pack's four branches; see the
// kernel header for why it is safe here and nowhere the grid can hold a zero.
int ggml_cl_iq3s_mv_dp4a_fastpack() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ3S_MV_DP4A_FASTPACK", 1);
    return v;
}

// IQ1_M is the only member of the family whose delta correction is per EIGHT
// weights, so its prefill GEMM spends about twice as many float ops per column
// as dp4a ops. Its scale is per sixteen though, so two of the four terms were
// multiplied by a value they already had. Folding the pairs costs nothing and
// is not a texture question, so it is not on the per-generation gate.
// The pre-biased operand table: deletes IQ1_M's delta correction from the prefill
// GEMM outright rather than making it cheaper. See the kernel header for why the
// table is CL_RG. Measured before the default stands.
static bool ggml_cl_has_rg_uint32_image(ggml_backend_opencl_context * backend_ctx);

int ggml_cl_iq1m_lm_gridimg(const ggml_backend_opencl_context * backend_ctx) {
    return ggml_cl_gridimg_default(backend_ctx, "GGML_OPENCL_IQ1M_LM_GRIDIMG");
}

int ggml_cl_iq1s_lm_gridimg(const ggml_backend_opencl_context * backend_ctx) {
    return ggml_cl_gridimg_default(backend_ctx, "GGML_OPENCL_IQ1S_LM_GRIDIMG");
}

int ggml_cl_iq2s_lm_gridimg(const ggml_backend_opencl_context * backend_ctx) {
    return ggml_cl_gridimg_default(backend_ctx, "GGML_OPENCL_IQ2S_LM_GRIDIMG");
}

int ggml_cl_iq2xs_lm_gridimg(const ggml_backend_opencl_context * backend_ctx) {
    return ggml_cl_gridimg_default(backend_ctx, "GGML_OPENCL_IQ2XS_LM_GRIDIMG");
}

int ggml_cl_iq2xxs_lm_gridimg(const ggml_backend_opencl_context * backend_ctx) {
    return ggml_cl_gridimg_default(backend_ctx, "GGML_OPENCL_IQ2XXS_LM_GRIDIMG");
}

int ggml_cl_iq3s_lm_gridimg(const ggml_backend_opencl_context * backend_ctx) {
    return ggml_cl_gridimg_default(backend_ctx, "GGML_OPENCL_IQ3S_LM_GRIDIMG");
}

int ggml_cl_iq3xxs_lm_gridimg(const ggml_backend_opencl_context * backend_ctx) {
    return ggml_cl_gridimg_default(backend_ctx, "GGML_OPENCL_IQ3XXS_LM_GRIDIMG");
}

int ggml_cl_iq3s_mv_gridimg(const ggml_backend_opencl_context * backend_ctx) {
    return ggml_cl_gridimg_default(backend_ctx, "GGML_OPENCL_IQ3S_MV_GRIDIMG");
}

// Read the IQ3_S weights with their signs already applied, out of a 32 KB
// pre-signed table, instead of applying the signs in the inner loop. IQ3_S is
// the one type in this family that is COMPUTE-bound (doubling its arithmetic
// costs 33%, against 0.6-1.1% on IQ1_S/Q2_K), and its own cost probe prices the
// sign application at 14.2% against 0.2% for the grid gather -- so trading table
// size for sign arithmetic is the right direction here and only here.
// Requires the image tier: 32 KB is well past the __constant cache cliff.
int ggml_cl_iq3s_mv_sgrid(const ggml_backend_opencl_context * backend_ctx) {
    int v = 0;
    if (const char * e = getenv("GGML_OPENCL_IQ3S_MV_SGRID")) {
        if (e[0]) {
            v = atoi(e);
        }
    }
    return (v && ggml_cl_iq3s_mv_gridimg(backend_ctx)) ? 1 : 0;
}

// The image the IQ3_S decode GEMVs bind for their weight quads. The kernel
// argument must be a valid image either way, so the plain grid stands in when the
// signed table is off (the kernel then ignores it).
cl_mem ggml_cl_iq3s_mv_grid_arg(ggml_backend_opencl_context * backend_ctx) {
    return ggml_cl_iq3s_mv_sgrid(backend_ctx) ? backend_ctx->iq3s_sgrid_img
                                              : backend_ctx->iq3s_grid_img;
}

// Apply the IQ3_S signs as one multiply by a +-1 float4 from a 256-byte table,
// rather than four conditional negations. Same target as the pre-signed table but
// without growing the hot table, which is why that one was a wash.
int ggml_cl_iq3s_mv_sgnmul(void) {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ3S_MV_SGNMUL", 0);
    return v;
}

int ggml_cl_iq3xxs_mv_gridimg(const ggml_backend_opencl_context * backend_ctx) {
    return ggml_cl_gridimg_default(backend_ctx, "GGML_OPENCL_IQ3XXS_MV_GRIDIMG");
}

// Cost probe only, wrong math: repeat a kernel's per-operand ARITHMETIC on data
// already in registers, adding no loads. Shared by the q6_K, q2_K and IQ1_S decode
// GEMVs so one bit-width sweep can be run with a high-bandwidth positive control.
int ggml_cl_mv_work2() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_MV_WORK2", 0);
    return v;
}

// Cost probe only, wrong math: vary the WORK with the LOADS held fixed, to tell
// compute-bound from memory-bound. See the kernel header.
int ggml_cl_iq3s_mv_work() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ3S_MV_WORK", 0);
    return v;
}

// Cost probe only, wrong math -- see the kernel header.
int ggml_cl_iq3s_mv_abl() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ3S_MV_ABL", 0);
    return v;
}

int ggml_cl_iq3s_mv_ldsgrid() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ3S_MV_LDSGRID", 0);
    return v;
}

// Same two knobs again for IQ3_XXS. Its quant plane is also one uchar per 4
// weights, so it takes the same row pairing; do NOT try four rows, that was
// measured on IQ3_S and LOSES (it quarters the grid).
int ggml_cl_iq3xxs_mv_nsg() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ3XXS_MV_NSG", 8);
    return v;
}

// Same for IQ3_XXS, whose grid is 1 KB. Measured at -5.3% and left off.
int ggml_cl_iq3xxs_mv_ldsgrid() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ3XXS_MV_LDSGRID", 0);
    return v;
}

int ggml_cl_iq3xxs_mv_r2() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ3XXS_MV_R2", 1);
    return v;
}


// Four subgroups, not eight, and this only became right once the row fold moved.
// The two are ONE decision: at two rows per lane eight wins (four measured -2.9%
// on Q3_K_M), at four rows per lane four wins on every model tried. Sweeping them
// independently picks the wrong corner.
// It is also the safer width off X2: 64*4 = 256 work items, which the A7X accepts
// where 512 aborts with CL_INVALID_WORK_GROUP_SIZE.
int ggml_cl_q3k_mv_nsg(const ggml_backend_opencl_context * backend_ctx) {
    if (const char * e = getenv("GGML_OPENCL_Q3K_MV_NSG")) {
        if (e[0]) {
            return atoi(e);
        }
    }
    return backend_ctx->adreno_x2_class() ? 4 : 8;
}

// Rows per lane for the Q3_K decode GEMV: 1, 2 or 4. Q2_K -- a linear quant like
// this one -- ships 4 and measures 2 as 18-23% worse; the "four rows loses" note
// this kernel used to carry was measured on IQ3_S, a codebook type, and its
// occupancy argument expired when this kernel gained a workgroup K split.
// GGML_OPENCL_Q3K_MV_R2=0 is still honoured and means one row per lane.
//
// 🔴 Four rows means ggml_cl_q3k_is_split declines ne01 % 4 != 0, so a tensor
// with a row count that is even but not a multiple of four now keeps the AoS
// path instead of the plane split. Q2_K carries exactly the same trade and every
// row count in the models measured here is a multiple of 64.
int ggml_cl_q3k_mv_r(const ggml_backend_opencl_context * backend_ctx) {
    const int v = ggml_cl_env_int("GGML_OPENCL_Q3K_MV_R", 0);
    if (v == 1 || v == 2 || v == 4) {
        return v;
    }
    const int legacy = ggml_cl_env_int("GGML_OPENCL_Q3K_MV_R2", -1);
    if (legacy == 0) {
        return 1;
    }
    if (legacy > 0) {
        return 2;
    }
    return backend_ctx->adreno_x2_class() ? 4 : 2;
}


// And again for Q2_K.
// Four subgroups, not eight. The K loop strides by the subgroup count, so the
// fit against nsb = K/256 is what matters: a 3072-wide weight gives nsb = 12,
// and at eight subgroups four of them sit idle through the second half of every
// such tensor -- which on a 3B is attn_q/k/v/output and both ffn projections.
// Four divides 12 and 32 exactly.
//
// Llama-3.2-3B-Q2_K tg64, sweeping both this and the row fold:
//     NSG  R=2      R=4
//       2  30.14    35.95
//       4  31.99   *41.38*
//       8  31.68    39.05   (was shipped)
// So +6.0% at R=4, and R=2 is 18-23% worse everywhere -- four rows per lane is
// right, and the kernel is not carrying too much work per item; carrying less is
// far worse.
//
// 🔴 An earlier round measured this at -2.1% and left it at 8. That was taken on
// a model where q2_K is 17.7 MiB of 862 -- about 2% of the bytes. Sweep a
// per-type width on a model the type actually dominates.
//
// 🔴 Does NOT transfer to q3_K, which has the same nsb=12 misfit and measures
// -12.8% at four. Per type, always.
int ggml_cl_q2k_mv_nsg() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_Q2K_MV_NSG", 4);
    return v;
}


// Q2_K wants FOUR rows per lane where the other split types want two: its min
// term needs a per-16 activation sum that does not depend on the row, so more
// rows per lane amortise it. The AoS kernel this replaces reuses that sum across
// N_DST = 4 rows, and at 2 the flat kernel lost 12% of decode.
// The IQ1_M twin of ggml_cl_iq1s_mv_mc. This type routes its codebook through a
// texture for +17.1% against IQ1_S's +2.5%, i.e. the grid read is its dominant
// term, so it should amortise best of the family.
// Columns per workgroup for the IQ1_M multi-column GEMV: 2 or 4.
int ggml_cl_iq1m_mv_nc() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ1M_NC", 4);
    return (v == 2 || v == 4) ? v : 2;
}

static int ggml_cl_iq1m_mv_mc() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ1M_MC", 1);
    return v ? 1 : 0;
}

int ggml_cl_iq1m_mv_nsg() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ1M_MV_NSG", 4);
    return v;
}

int ggml_cl_iq1m_mv_r2() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ1M_MV_R2", 1);
    return v;
}

int ggml_cl_iq1m_mv_ldsgrid() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ1M_MV_LDSGRID", 1);
    return v;
}

// FOUR, not the 8 every other split type uses, and it is measured rather than
// inherited. These two kernels do the most work per weight in the family and have
// the largest per-lane footprint, so a 512-work-item group costs more in
// occupancy than the extra wave buys in latency hiding.
//
// MEASURED on X2-90, tg64/tg32, arms repeated:
//                     NSG=1    NSG=2    NSG=4    NSG=8
//     3B UD-IQ1_M     30.11    33.77    35.01    34.30
//     3B UD-IQ1_S     31.81    35.09    36.20    35.24
//     27B UD-IQ1_M                       4.144    4.094   (3 bracketed pairs)
//     27B UD-IQ1_S                       4.423    4.088
//
// 🔴 It does NOT generalise -- every other decode GEMV is WORSE at 4, and one of
// them badly: IQ4_XS 39.87 -> 32.93 (-17.4%), IQ3_M -12.3%, Q3_K -5.5%,
// UD-IQ2_M -6.0%, Q2_K -2.1%. This is a per-type constant, not a family rule.
//
// The split-K boundary was re-checked at the new width and still pays
// (+8.0% IQ1_M, +5.6% IQ1_S at NSG=4), and prefill is untouched: 1012.4 either way.
int ggml_cl_iq1s_mv_r();
int ggml_cl_iq1s_mv_r_glu();

int ggml_cl_iq1s_mv_nsg() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ1S_MV_NSG", 4);
    // The 4-row kernels do not fit a 512-work-item group: the X2-90 driver
    // refuses the enqueue outright with CL_INVALID_WORK_GROUP_SIZE rather than
    // failing the build, so the cap has to be applied here or the first decode
    // dispatch aborts. Measured, not defensive.
    // It is the FUSED GLU kernel that forces this: at four rows it is the one
    // that crosses the spill cliff and its cap falls to 384, below the 512 work
    // items eight subgroups ask for. With that kernel left at two rows the cap
    // does not apply, so key it on the fold that kernel actually uses.
    if (ggml_cl_iq1s_mv_r_glu() == 4 && v > 4) {
        return 4;
    }
    return v;
}

// Rows folded into one work item by the decode GEMVs: 1, 2 or 4. The activation
// read and the per-block activation SUM are both row-independent, so a wider
// fold divides that traffic by the fold. Every other backend already folds
// wider than two (Metal N_R0_IQ1_S=4, Vulkan rm_iq=4..8, CUDA 1..8 by arch) and
// Q2_K's own 2 -> 4 step on this part was +22%.
//
// 2 is still the default: IQ1_S has the largest per-lane footprint in the family
// (it is why NSG=4 beats 8 here and nowhere else), so 4 has to be measured, not
// argued. GGML_OPENCL_IQ1S_MV_R forces either way.
// Wrong-math cost probe for the IQ1_S decode GEMVs; see the kernel header.
// 1 prices the codebook gather, 2 the activation load. Never non-zero in a
// shipped configuration -- the numbers it produces are wrong on purpose.
// Two columns per workgroup for the ne11 = 2..31 band, so one codebook gather
// and one pass over the weights serve a pair of columns instead of one. Nothing
// else covers that band: split-K is gated ne11 == 1 and the prefill GEMM starts
// at ne11 >= 32, so it used to run as N stacked decode GEMVs.
//
// DEFAULT ON. Prompt t/s, both arms repeated, 27B order-balanced:
//   3B  Llama-3.2 UD-IQ1_S  n=2 +8.7%  n=4 +9.8%  n=8 +14.3%  n=16 +15.1%
//   27B Qwen3.8   UD-IQ1_S  n=2 +8.0%  n=4 +15.3% n=8 +17.3%
//
// Unlike the row fold and the codebook prefetch, this one does NOT invert on the
// larger model -- it gains MORE there. Those two bought their win with registers
// and lost it again wherever the shape already filled the device; this removes
// redundant weight READS instead, so there is nothing for a full device to give
// back. Correctness: wikitext PPL at -b 4 -ub 4, so every token goes through this
// kernel, 64.4432 vs 64.4424.
//
// n=3 is excluded at the dispatch; see the note there.
// Columns per workgroup for the IQ1_S multi-column GEMV: 2 or 4. DEFAULT 2 --
// the wider fold is a measured negative on this type, which is not what its
// siblings do.
//
//   3B UD-IQ1_S, prompt t/s, one column -> two -> four
//     ne11=4    85.86 ->  94.99 (+10.6%) ->  93.63 (+9.0%)
//     ne11=8   102.34 -> 117.85 (+15.2%) -> 116.84 (+14.2%)
//     ne11=16  111.08 -> 129.30 (+16.4%) -> 127.32 (+14.6%)
//
// IQ1_M went +14.0% -> +34.2% on the same change and IQ2_S +50.2% -> +59.2%, so
// this was expected to gain and did not. It fits the group -- this type already
// runs four subgroups, so unlike IQ2_S there is no enqueue refusal and no K-split
// to give up -- it simply does not pay. IQ1_S does the least weight work per step
// of the three (two gathers, no sign table, a nibble unpack), so it has the least
// left to amortise once the first halving is done, and the extra accumulators
// cost more than the second halving returns.
int ggml_cl_iq1s_mv_nc() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ1S_NC", 2);
    return (v == 2 || v == 4) ? v : 2;
}

static int ggml_cl_iq1s_mv_mc() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ1S_MC", 1);
    return v ? 1 : 0;
}

// IQ1S_MV_PF: hoist a sub-block's loads ahead of its dot products in the IQ1_S
// decode GEMVs, so the codebook gathers overlap instead of serialising behind
// one another. 1 = plain and split-K kernels, worth +4.0% of decode where they
// carry the frame. 2 additionally applies it to the fused gate+up kernel, which
// measured -3.3% on its own -- kept reachable, not reached by 1. See the kernel
// header.
int ggml_cl_iq1s_mv_pf() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ1S_PF", 0);
    return (v >= 0 && v <= 2) ? v : 0;
}

// IQ1S_MV_G2: read the IQ1_S codebook as 2 bits per weight rather than 4,
// halving the hot table to 4 KB. Aimed at the term IQ1S_MV_ABL prices at 11.5%
// of decode. Off until measured; GGML_OPENCL_IQ1S_G2 forces either way.
int ggml_cl_iq1s_mv_g2() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ1S_G2", 0);
    return v ? 1 : 0;
}

// Which codebook encoding the IQ1_S flat GEMVs were compiled to read. The
// prefill dp4a GEMM and the AoS kernel always want the 4-bit table -- they hand
// its nibbles straight to dp4a -- so they keep using iq1s_grid_img directly.
cl_mem ggml_cl_iq1s_mv_grid_img(const ggml_backend_opencl_context * backend_ctx) {
    return ggml_cl_iq1s_mv_g2() ? backend_ctx->iq1s_grid2_img : backend_ctx->iq1s_grid_img;
}

int ggml_cl_iq1s_mv_abl() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ1S_MV_ABL", 0);
    return (v >= 0 && v <= 2) ? v : 0;
}

int ggml_cl_iq1s_mv_r() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ1S_MV_R", 2);
    return (v == 1 || v == 2 || v == 4) ? v : 2;
}

// Rows per lane for the FUSED GLU kernel only. The fold is a per-KERNEL decision
// because the boundary is the ~512 B/WI spill cliff, not the type: at four rows
// this kernel goes 408 -> 648 B/WI and its workgroup cap 640 -> 384, while the
// plain and split-K kernels go 272 -> 400/384 and stay under. Measured on 3B
// UD-IQ1_S tg64 with the fusion off, so the frame runs through those two, the
// fold is worth +9.9%; with the fusion on and this kernel folded too it reads
// -2.6%, which is how the fold came to be recorded as refuted for the type.
int ggml_cl_iq1s_mv_r_glu() {
    const int v = ggml_cl_env_int("GGML_OPENCL_IQ1S_MV_R_GLU", 2);
    return (v == 1 || v == 2 || v == 4) ? v : 2;
}

// iq1s_grid_gpu is 8 KB, the same size as iq2s_grid, so it gets the same LDS
// staging by default -- see the IQ2_S kernels for the measurement.
int ggml_cl_iq1s_mv_ldsgrid() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ1S_MV_LDSGRID", 1);
    return v;
}

// The IQ2_S twin of ggml_cl_iq1s_mv_mc; same band, same shape, same reason.
// Default on -- see the IQ1_S knob for the numbers that justify it.
// Subgroups in the 4-column IQ2_S kernel. It does not fit a 512-work-item group
// -- the driver refuses the enqueue outright, the same ceiling the 4-row fold hit
// on IQ1_S -- so its program is built at 4 rather than the 8 the narrow kernels
// use. The reduction array is sized by the compile-time constant, so the launch
// width must match the build width; that is why this is a separate program and
// not just a smaller launch.
int ggml_cl_iq2s_mv_mc4_nsg() {
    return 4;
}

// Columns per workgroup for the IQ2_S multi-column GEMV: 2 or 4.
int ggml_cl_iq2s_mv_nc() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ2S_NC", 4);
    return (v == 2 || v == 4) ? v : 4;
}

static int ggml_cl_iq2s_mv_mc() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ2S_MC", 1);
    return v ? 1 : 0;
}

int ggml_cl_iq2s_mv_nsg() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ2S_MV_NSG", 8);
    return v;
}

// IQ2_S has no min term, so nothing row-independent to amortise: two rows, like
// the other grid types, not four.
int ggml_cl_iq2s_mv_r2() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ2S_MV_R2", 1);
    return v;
}

// Stage the 8 KB iq2s_grid in local memory rather than reading it from
// __constant at a divergent index; see the kernel header for the measurement.
int ggml_cl_iq2s_mv_ldsgrid() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ2S_MV_LDSGRID", 1);
    return v;
}




int ggml_cl_q2k_mv_r() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_Q2K_MV_R", 4);
    return (v == 1 || v == 2 || v == 4) ? v : 4;
}


// How many SOURCE-COMPILED programs this backend has built or loaded from the source cache,
// ever. Every source build funnels through build_program_from_source_ex, so this covers the
// eager load_cl_kernels path and the lazy FA / cok paths alike. Precompiled QPM/ILA blob
// programs are deliberately excluded -- they have fixed codegen and take no compile options,
// so they are unaffected by the option this counter governs.
//
// It exists for one decision: -qcom-enable-large-buffer is baked into the option string of
// EVERY program compiled from source (see ggml_opencl_make_compile_opts), and those programs
// are released as soon as their kernels are created, so the option can never be retrofitted.
// Turning it on once one exists would leave a mixed build -- some kernels addressing the same
// buffer with narrow arithmetic and some with wide -- which is a correctness hazard, not a
// slow path. So the auto-enable below is only legal while this is still zero.
int g_cl_programs_built = 0;

// Set during device init; read by every program build. Override with
// GGML_OPENCL_SG_ARITH_COMPAT=0/1.
bool g_cl_sg_arith_compat = false;

static void ggml_cl_mul_mat_f16_f32_tiled(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset0 = extra0->offset + src0->view_offs;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int M = src0->ne[1];
    const int N = src1->ne[1];
    const int K = src0->ne[0];

    cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_tiled;

    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(int),      &M));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(int),      &N));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int),      &K));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_ulong), &offsetd));

    // Tiling parameters. These need to be tuned for optimal performance.
    // They must match the #defines in the kernel mul_mat_f16_f32.cl.
    //
    // OPWM / OPWN: Output tile size per Work-Group. A work-group computes a tile of size OPWM x OPWN.
    // TPWM / TPWN: Threads per Work-group. This is the work-group size.
    // OPTM / OPTN: Output elements per Thread. Each thread computes OPTM x OPTN elements.
    //
    // The following relationships must hold:
    //   OPWM = TPWM * OPTM
    //   OPWN = TPWN * OPTN
    //
    const int OPWM = 64;
    const int OPWN = 64;
    const int TPWM = 16;
    const int TPWN = 8;

    size_t local_work_size[2] = { TPWM, TPWN };
    size_t global_work_size[2] = {
        (size_t) ((M + OPWM - 1) / OPWM) * TPWM,
        (size_t) ((N + OPWN - 1) / OPWN) * TPWN,
    };

    backend_ctx->enqueue_ndrange_kernel(kernel, 2, global_work_size, local_work_size, dst);
}

// MUL_MAT tagged GGML_HINT_SRC0_IS_HADAMARD: src0 is the orthonormal n x n Walsh-Hadamard matrix
// llama.cpp rotates Q/K/V (and the attention output) by when the KV cache is quantized, so the
// product is a fast Walsh-Hadamard transform of each src1 row and src0 need not be read. As a
// dense f32 GEMM it was 4 matmuls per layer: 3.0 ms of every gemma-4-26B q8_0-KV decode token at
// depth 16384 on the X2-90 (6% of the step). Returns false (-> the ordinary matmul) for shapes
// the kernel does not take. GGML_OPENCL_FWHT=0 opts out.
static bool ggml_cl_fwht(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    static const bool off = ggml_cl_env_flag_zero("GGML_OPENCL_FWHT");
    if (off) {
        return false;
    }
    if (src->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || !ggml_are_same_shape(src, dst) ||
        !ggml_is_contiguous(src) || !ggml_is_contiguous(dst)) {
        return false;
    }
    // n 1024..4096 is the prism.hadamard block of Ternary-Bonsai-2-9B (4096): as a dense f32 GEMM
    // it was 150 of the 245 ms of every decode token on the Adreno 840.
    const int n = (int) src->ne[0];
    const bool wide = n == 1024 || n == 2048 || n == 4096;
    if (!wide && n != 64 && n != 128 && n != 256 && n != 512) {
        return false;
    }
    cl_kernel kernel = wide ? backend_ctx->mul_mat.kernel_fwht_f32_wide : backend_ctx->mul_mat.kernel_fwht_f32;
    if (kernel == nullptr) {
        return false;
    }
    const size_t wg = wide ? 256 : 64;
    const int64_t rows = ggml_nrows(src);

    ggml_tensor_extra_cl * extra_s = (ggml_tensor_extra_cl *)src->extra;
    ggml_tensor_extra_cl * extra_d = (ggml_tensor_extra_cl *)dst->extra;
    const cl_ulong off_s = extra_s->offset + src->view_offs;
    const cl_ulong off_d = extra_d->offset + dst->view_offs;
    const float scale = 1.0f / sqrtf((float) n);

    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extra_s->data_device));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_ulong), &off_s));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra_d->data_device));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_ulong), &off_d));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int),      &n));
    CL_CHECK(clSetKernelArg(kernel, 5, sizeof(float),    &scale));

    size_t gws[3] = { (size_t) rows * wg, 1, 1 };
    size_t lws[3] = { wg, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 1, gws, lws, dst);
    return true;
}

// Single-token f16 GEMV for small matrices (kernel_mul_mv_f16_f32_pl): one row split over
// min(64, K/8) lanes, so short rows (K = 256) still fill a subgroup's 16-byte loads.
// Measured on the Adreno 850 and X2 for the gemma-4 per-layer-embedding shapes, which reach it
// through the f16 copy of their f32 weights. gate != nullptr applies GELU * gate[r].
// Returns false (nothing enqueued) when the shape is not one it serves.
bool ggml_cl_mul_mv_f16_pl(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1,
                                  ggml_tensor * dst, const ggml_tensor * gate) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    static const int env = []{ const char * e = getenv("GGML_OPENCL_F16_PL"); return (e && e[0]) ? atoi(e) : -1; }();
    if (env == 0 || backend_ctx->mul_mat.kernel_mul_mv_f16_f32_pl[0][0] == nullptr) { return false; }
    // bf16 is stored as f16
    if (src0->type != GGML_TYPE_F16 && !(src0->type == GGML_TYPE_BF16 && src1->ne[1] > 1)) { return false; }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) { return false; }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[1] > 4 || src1->ne[2] != 1 || src1->ne[3] != 1) { return false; }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) { return false; }
    const int K = (int) src0->ne[0];
    const int M = (int) src0->ne[1];
    if (K % 8 != 0) { return false; }
    if (src1->ne[1] > 1) {
        // 2..4 columns, 4 rows per subgroup. GGML_OPENCL_F16_PL_MC=0 turns it off.
        static const bool mc_on = ggml_cl_env_int("GGML_OPENCL_F16_PL_MC", 1) != 0;
        if (gate || K < 512 || M < 64 || !mc_on) { return false; }
        cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mv_f16_f32_pl_mc[src1->ne[1]];

        ggml_tensor_extra_cl * ex0 = (ggml_tensor_extra_cl *) src0->extra;
        ggml_tensor_extra_cl * ex1 = (ggml_tensor_extra_cl *) src1->extra;
        ggml_tensor_extra_cl * exd = (ggml_tensor_extra_cl *) dst->extra;
        const cl_ulong off0 = ex0->offset + src0->view_offs;
        const cl_ulong off1 = ex1->offset + src1->view_offs;
        const cl_ulong offd = exd->offset + dst->view_offs;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &ex0->data_device));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_ulong), &off0));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &ex1->data_device));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_ulong), &off1));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &exd->data_device));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_ulong), &offd));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_int),   &K));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &M));
        size_t lws[1] = { 64 };
        size_t gws[1] = { (size_t) CEIL_DIV(M, 4) * 64 };
        backend_ctx->enqueue_ndrange_kernel(kernel, 1, gws, lws, dst);
        return true;
    }
    int lpr_log2;
    if (K % 512 == 0) {
        lpr_log2 = 6;
    } else if (K == 256) {
        lpr_log2 = 5;
    } else {
        return false;
    }
    // the measured shapes: short rows, or few rows
    if (env < 0 && !((K <= 512 && M <= 4096) || (M <= 512 && K <= 4096))) { return false; }

    static const int rb_env = []{ const char * e = getenv("GGML_OPENCL_F16_PL_RB"); return (e && e[0]) ? atoi(e) : 0; }();
    // RB index 0/1/2 = 1/2/4 rows (LPR 64) or 2/4/8 row pairs (LPR 32)
    const int ki = rb_env ? std::min(std::max(rb_env - 1, 0), 2) : 0;   // GGML_OPENCL_F16_PL_RB=1..3
    const int rb = lpr_log2 == 6 ? (1 << ki) : (2 << ki);
    cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mv_f16_f32_pl[lpr_log2 == 6 ? 0 : 1][ki];

    ggml_tensor_extra_cl * ex0 = (ggml_tensor_extra_cl *) src0->extra;
    ggml_tensor_extra_cl * ex1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * exd = (ggml_tensor_extra_cl *) dst->extra;
    const cl_ulong off0 = ex0->offset + src0->view_offs;
    const cl_ulong off1 = ex1->offset + src1->view_offs;
    const cl_ulong offd = exd->offset + dst->view_offs;
    cl_mem   gmem = ex1->data_device;
    cl_ulong offg = off1;
    cl_int   mode = 0;
    if (gate) {
        ggml_tensor_extra_cl * exg = (ggml_tensor_extra_cl *) gate->extra;
        gmem = exg->data_device;
        offg = exg->offset + gate->view_offs;
        mode = 1;
    }

    int a = 0;
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &ex0->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &off0));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &ex1->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &off1));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &gmem));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &offg));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &exd->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &offd));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_int),   &K));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_int),   &M));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_int),   &mode));

    const int rows_per_sg = rb * (64 >> lpr_log2);
    const int nsg         = 4;
    size_t lws[1] = { (size_t) 64 * nsg };
    size_t gws[1] = { (size_t) CEIL_DIV(M, rows_per_sg * nsg) * 64 * nsg };
    backend_ctx->enqueue_ndrange_kernel(kernel, 1, gws, lws, dst);
    return true;
}

// The same gate for q6_K weights kept in the flat layout: a subgroup covers 16 rows, so
// rows must be a multiple of 16 (151936 = 16 * 9496). GGML_OPENCL_Q6K_FCOK8_DP4A=0 restores
// the four-column flat GEMV pair.
static bool ggml_cl_q6k_fcok8_dp4a_on(const ggml_backend_opencl_context * backend_ctx,
                                      int64_t ne1, int64_t ne01, int64_t ne00) {
    static const char * const e = getenv("GGML_OPENCL_Q6K_FCOK8_DP4A");
    if (e && *e && atoi(e) == 0) {
        return false;
    }
    return backend_ctx->has_integer_dot_product
        && !(backend_ctx->gpu_family == GPU_FAMILY::ADRENO
             && backend_ctx->gen_level <= GEN_LEVEL_A7X)
        && !adreno_art_compiler_quirks(backend_ctx)
        && ne1 >= 5 && ne1 <= 8
        && (ne01 % 16) == 0
        && (ne00 % 256) == 0;
}

// gemm_cok8_q6_k_flat_q8_1_dp4a: the eight-column q6_K kernel for weights kept in the flat
// layout (vocab-scale lm_head). Lanes are spread over K, so COK_NSG here is only the number
// of 16-row subgroups per workgroup; GGML_OPENCL_Q6K_FCOK8_NSG sets it (2..4: 2 is 4%
// faster than 4 on the X2-90 head; 1 and 6 hang the device).
static void ggml_cl_cok_build_q6k_fcok8(ggml_backend_opencl_context * backend_ctx) {
    cl_int err;
    std::string compile_opts = ggml_opencl_make_compile_opts(backend_ctx);
#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string kernel_src {
        #include "gemm_cok8_q6_k_flat_q8_1_dp4a.cl.h"
    };
#else
    const std::string kernel_src = read_file("gemm_cok8_q6_k_flat_q8_1_dp4a.cl");
#endif
    int nsg = 2;
    if (const char * e = getenv("GGML_OPENCL_Q6K_FCOK8_NSG")) { nsg = atoi(e); }
    nsg = std::max(2, std::min(4, nsg));
    int nsg_eff = nsg;
    cl_program prog = ggml_cl_build_cok_program(backend_ctx, kernel_src.c_str(), compile_opts, nsg, &nsg_eff);
    if (prog == nullptr) { return; }
    cl_kernel kk = clCreateKernel(prog, "kernel_gemm_cok8_q6_k_flat_q8_1_dp4a", &err);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "[COK8-DP4A-q6k-flat] clCreateKernel FAILED err=%d\n", err);
        kk = nullptr;
    }
    cl_kernel kq = clCreateKernel(prog, "kernel_quant_a_q8_1_k8n", &err);
    if (err != CL_SUCCESS) { kq = nullptr; }
    if (kk && kq) {
        cl_ulong pmc = 0, lmc = 0; size_t wgc = 0;
        clGetKernelWorkGroupInfo(kk, backend_ctx->device, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof(pmc), &pmc, NULL);
        clGetKernelWorkGroupInfo(kk, backend_ctx->device, CL_KERNEL_LOCAL_MEM_SIZE,   sizeof(lmc), &lmc, NULL);
        clGetKernelWorkGroupInfo(kk, backend_ctx->device, CL_KERNEL_WORK_GROUP_SIZE,  sizeof(wgc), &wgc, NULL);
        fprintf(stderr, "[COK8-DP4A-q6k-flat] nsg=%d  private=%5llu (spill) local=%6llu wg_cap=%4zu\n",
                nsg_eff, (unsigned long long)pmc, (unsigned long long)lmc, wgc);
        fflush(stderr);
    }
    backend_ctx->mul_mat.kernel_gemm_cok8_q6_k_flat_q8_1_dp4a = (kk && kq) ? kk : nullptr;
    backend_ctx->mul_mat.kernel_quant_a_q8_1_k8n              = (kk && kq) ? kq : nullptr;
    backend_ctx->q6k_fcok8_nsg     = nsg_eff;
    CL_CHECK(clReleaseProgram(prog));
    GGML_LOG_INFO("ggml_opencl: q6_K flat cok8+dp4a GEMM %s (COK_NSG=%d)\n",
                  backend_ctx->mul_mat.kernel_gemm_cok8_q6_k_flat_q8_1_dp4a ? "loaded" : "UNAVAILABLE", nsg_eff);
}

static bool ggml_cl_cok_have_q6k_fcok8(ggml_backend_opencl_context * backend_ctx) {
    if (!backend_ctx->q6k_fcok8_built) {
        backend_ctx->q6k_fcok8_built = true;
        if (backend_ctx->has_integer_dot_product && ggml_cl_cok_dp4a_build_on()) {
            ggml_cl_cok_build_q6k_fcok8(backend_ctx);
        }
    }
    return backend_ctx->mul_mat.kernel_gemm_cok8_q6_k_flat_q8_1_dp4a != nullptr;
}

// A CL_R/CL_UNSIGNED_INT16 image1d_buffer view over a weight PLANE, for the decode
// GEMVs whose lane owns a row pair and therefore reads exactly one ushort: one
// texel IS the load, which is the precondition the cok weight texture failed.
// The plane's own buffer backs it, so there is no copy. Returns nullptr when the
// plane does not fit the device's image1d_buffer limit; the caller then declines
// the textured path rather than reading the wrong thing.
static cl_mem ggml_cl_plane_image_u16(ggml_backend_opencl_context * backend_ctx, cl_mem plane) {
    // Cached, and deliberately so: creating this per dispatch costs more than the
    // texture path saves. The split-K GEMV runs ~1000 dispatches per token on a 3B,
    // so a per-dispatch clCreateImage pair is ~2000 driver calls per token.
    auto it = backend_ctx->plane_img_u16.find(plane);
    if (it != backend_ctx->plane_img_u16.end()) {
        return it->second;
    }
    size_t bytes = 0;
    if (clGetMemObjectInfo(plane, CL_MEM_SIZE, sizeof(bytes), &bytes, NULL) != CL_SUCCESS) {
        return nullptr;
    }
    const size_t texels = bytes / sizeof(cl_ushort);
    if (texels == 0 || texels > backend_ctx->image_max_buffer_size) {
        return nullptr;
    }
    cl_image_format fmt = { CL_R, CL_UNSIGNED_INT16 };
    cl_image_desc   desc;
    memset(&desc, 0, sizeof(desc));
    desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    desc.image_width = texels;
    desc.buffer      = plane;
    cl_int err = CL_SUCCESS;
    cl_mem img = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &fmt, &desc, NULL, &err);
    if (err != CL_SUCCESS) {
        return nullptr;
    }
    backend_ctx->plane_img_u16[plane] = img;
    GGML_LOG_INFO("ggml_opencl: plane image u16 created (%zu texels, %zu cached)\n",
                   texels, backend_ctx->plane_img_u16.size());
    return img;
}

// fa=0 prefill KQ with a q8_0 K cache, consumed in place via dp4a.
//
// The stock path for a quantized K at prefill is: dequantize the whole K view to a
// scratch f16 buffer, then run the f32 KQ GEMM on it. That pass is pure overhead --
// it is why a q8_0 K cache currently COSTS ~11% of pp4096 rather than saving anything.
// Here K is read as q8_0 in place and Q is quantized to int8 once, so the pass is gone
// and the inner product runs on dp4a.
//
// Default on except on X1E, where the int8 Q moves a greedy token on a short prompt for
// a 0-3% prefill gain. GGML_OPENCL_KQ_DP4A=1 forces it on, =0 restores the
// dequantize-then-GEMM path everywhere.
static bool ggml_cl_kq_dp4a_on(const ggml_backend_opencl_context * backend_ctx) {
    static const char * env = getenv("GGML_OPENCL_KQ_DP4A");
    if (env != nullptr) {
        return env[0] != '0';
    }
    return backend_ctx->adreno_gen != ADRENO_GPU_GEN::X1E;
}

static void ggml_cl_mul_mat_kq_q8_0_dp4a_adreno(
        ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    // src0 (K) is a view into the KV cache; view_offs is what selects this sequence's
    // stream inside it (see the f16 KQ path -- dropping it reads stream 0 for everyone).
    ggml_tensor_extra_cl * extra0 =
        src0->view_src ? (ggml_tensor_extra_cl *)src0->view_src->extra
                       : (ggml_tensor_extra_cl *)src0->extra;

    const int M = src0->ne[1];   // n_kv
    const int K = src0->ne[0];   // head dim
    const int N = dst->ne[1];    // n_q
    const int D_A = src0->ne[2]; // KV heads
    const int D_B = src1->ne[2]; // query heads

    const cl_int nb01 = (cl_int) src0->nb[1];
    const cl_int nb02 = (cl_int) src0->nb[2];

    const cl_int offset0 = (cl_int)(extra0->offset + src0->view_offs);
    const cl_int offsetd = (cl_int)(extrad->offset + dst->view_offs);

    const int n_blk = K / 32;

    // Quantize Q to int8 once for this op (also shrinks every re-read of Q by 4x --
    // the GEMM streams the Q tile once per m-block).
    const size_t qq_bytes = (size_t) D_B * N * K;
    const size_t qd_bytes = (size_t) D_B * N * n_blk * sizeof(cl_half);
    const size_t qs_bytes = (size_t) D_B * N * n_blk * sizeof(cl_float);
    backend_ctx->prealloc_kq_qq.allocate(backend_ctx->context, qq_bytes);
    backend_ctx->prealloc_kq_qd.allocate(backend_ctx->context, qd_bytes);
    backend_ctx->prealloc_kq_qs.allocate(backend_ctx->context, qs_bytes);

    // The pre-pass indexes Q as floats from the start of its buffer; src1 is f32 and
    // its offset is a whole number of floats.
    const cl_int offset1_words = (cl_int)((extra1->offset + src1->view_offs) / sizeof(float));

    {
        cl_kernel kq = backend_ctx->mul_mat.kernel_kq_quant_q_i8;
        cl_uint a = 0;
        CL_CHECK(clSetKernelArg(kq, a++, sizeof(cl_mem), &extra1->data_device));
        CL_CHECK(clSetKernelArg(kq, a++, sizeof(cl_int), &offset1_words));
        CL_CHECK(clSetKernelArg(kq, a++, sizeof(cl_mem), &backend_ctx->prealloc_kq_qq.buffer));
        CL_CHECK(clSetKernelArg(kq, a++, sizeof(cl_mem), &backend_ctx->prealloc_kq_qd.buffer));
        CL_CHECK(clSetKernelArg(kq, a++, sizeof(cl_mem), &backend_ctx->prealloc_kq_qs.buffer));
        CL_CHECK(clSetKernelArg(kq, a++, sizeof(cl_int), &K));
        CL_CHECK(clSetKernelArg(kq, a++, sizeof(cl_int), &N));
        CL_CHECK(clSetKernelArg(kq, a++, sizeof(cl_int), &D_B));

        size_t gws[3] = { (size_t) n_blk, (size_t) N, (size_t) D_B };
        backend_ctx->enqueue_ndrange_kernel(kq, 3, gws, NULL, dst);
    }

    cl_kernel kernel = (src0->type == GGML_TYPE_Q4_0)
        ? backend_ctx->mul_mat.kernel_mul_mm_q4_0_f32_kq_dp4a
        : backend_ctx->mul_mat.kernel_mul_mm_q8_0_f32_kq_dp4a;
    cl_uint a = 0;
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem), &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_int), &offset0));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem), &backend_ctx->prealloc_kq_qq.buffer));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem), &backend_ctx->prealloc_kq_qd.buffer));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem), &backend_ctx->prealloc_kq_qs.buffer));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem), &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_int), &offsetd));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_int), &M));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_int), &K));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_int), &N));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_int), &D_A));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_int), &D_B));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_int), &nb01));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_int), &nb02));

    const int tile_m   = 64 * backend_ctx->kq_dp4a_rows;
    const int tile_n   = backend_ctx->kq_dp4a_cols;
    const int n_tiles  = (N + tile_n - 1) / tile_n;
    const int m_blocks = (M + tile_m - 1) / tile_m;

    // n-tiles on the fast axis, m-blocks on the slow one (same reason as the f16 KQ:
    // it keeps the m-block's K panel cache-hot across every n-tile).
    const int n_tiles_per_wg = (n_tiles % 2) == 0 ? 2 : 1;

    size_t global_work_size[3] = { 64, (size_t) n_tiles, (size_t)(m_blocks * D_B) };
    size_t local_work_size[3]  = { 64, (size_t) n_tiles_per_wg, 1 };

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

// Attention KQ / KQV (f16 cache x f32, batched over heads with GQA broadcast) on the coopmat GEMM.
// src0 [K, M, ne02] f16 with k contiguous, src1 [K, N, ne12] f32 with k contiguous, dst [M, N, ne12] f32 contiguous.
static bool ggml_cl_mul_mat_attn_coopmat(ggml_backend_opencl_context * backend_ctx,
                                         const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (backend_ctx->mul_mat.kernel_mul_mm_f16_f32_attn_coopmat == nullptr ||
        src0->type != GGML_TYPE_F16 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int K    = src0->ne[0];
    const int M    = src0->ne[1];
    const int ne02 = src0->ne[2];
    const int N    = src1->ne[1];
    const int ne12 = src1->ne[2];
    if (K % 16 != 0 || M % 64 != 0 || N < 2 || ne02 == 0 || ne12 % ne02 != 0 ||
        src0->ne[3] != 1 || src1->ne[3] != 1 ||
        src0->nb[0] != sizeof(ggml_fp16_t) || src1->nb[0] != sizeof(float) ||
        (src0->nb[1] % 2) != 0 || (src1->nb[1] % 16) != 0 || (src1->nb[2] % 16) != 0 ||
        !ggml_is_contiguous(dst)) {
        return false;
    }
    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    cl_ulong offset0 = extra0->offset + src0->view_offs;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    if ((offset1 % 16) != 0 || (offset0 % 2) != 0) {
        return false;
    }
    cl_ulong nb01 = src0->nb[1], nb02 = src0->nb[2];
    cl_ulong nb11 = src1->nb[1], nb12 = src1->nb[2];
    const int r2 = ne12 / ne02;

    const int n_tiles = CEIL_DIV(N, 64);
    backend_ctx->prealloc_act_trans.allocate(backend_ctx->context, (size_t)ne12 * n_tiles * 64 * K * sizeof(cl_half));

    cl_kernel pk = backend_ctx->mul_mat.kernel_pack_b_f16_attn_coopmat;
    CL_CHECK(clSetKernelArg(pk, 0, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(pk, 1, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(pk, 2, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(pk, 3, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(pk, 4, sizeof(cl_mem),   &backend_ctx->prealloc_act_trans.buffer));
    CL_CHECK(clSetKernelArg(pk, 5, sizeof(int),      &K));
    CL_CHECK(clSetKernelArg(pk, 6, sizeof(int),      &N));
    size_t p_local[3]  = { 64, 4, 1 };
    size_t p_global[3] = { (size_t)n_tiles * 64, (size_t)CEIL_DIV(K, 64) * 4, (size_t)ne12 };
    backend_ctx->enqueue_ndrange_kernel(pk, 3, p_global, p_local, dst);

    cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mm_f16_f32_attn_coopmat;
    cl_uint ka = 0;
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(cl_mem),   &backend_ctx->prealloc_act_trans.buffer));
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(int),      &K));
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(int),      &M));
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(int),      &N));
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(int),      &r2));

    const int n_z = n_tiles * ne12;
    size_t c_local[3]  = { 64, 1, 4 };
    size_t c_global[3] = { 64, (size_t)(M / 64), (size_t)CEIL_DIV(n_z, 4) * 4 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, c_global, c_local, dst);
    return true;
}

// A q8_0 weight the Adreno layout declines (qwen4exp's 260-row hc_*_down_inject, K = 8192: not a
// multiple of 64 rows) ran the generic l4_lm GEMM at ~1 TFLOP/s on the 850, 10% of the
// Qwen4-35B-A3B UD-IQ1_M pp512 GPU time. Here it is rewritten per call into the transposed q8_0
// layout padded to a multiple of 64 rows, run through the q8_0 cooperative-matrix GEMM into a
// scratch, and the padded rows are dropped on the copy out. The rewrite moves 1.06x the weight
// bytes once per call. GGML_OPENCL_Q8_FLAT_COOPMAT: 0 = off, 1 = on (default on the 850).
// The X2E runs the dp4a GEMM on the padded weight instead (8192x260, n = 512: 1.88 -> 0.61 ms).
// GGML_OPENCL_Q8_FLAT_DP4A: 0 = off, 1 = on (default on the X2E).
static bool ggml_cl_mul_mat_q8_0_flat_pad(ggml_backend_t backend,
                                          const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                                          const ggml_tensor_extra_cl_q8_0 * extra0) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;

    static const int env = ggml_cl_env_int("GGML_OPENCL_Q8_FLAT_COOPMAT", -1);
    static const int env_dp4a = ggml_cl_env_int("GGML_OPENCL_Q8_FLAT_DP4A", -1);
    const bool coopmat = (env < 0 ? backend_ctx->adreno_850 : env != 0) &&
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_coopmat != nullptr &&
        backend_ctx->mul_mat.kernel_pack_b_f16_coopmat != nullptr;
    const bool dp4a = !coopmat && backend_ctx->has_integer_dot_product &&
        (env_dp4a < 0 ? backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E : env_dp4a != 0);
    if ((!coopmat && !dp4a) || backend_ctx->mul_mat.kernel_q8_0_flat_to_ns_pad == nullptr) {
        return false;
    }
    const int K = src0->ne[0];
    const int M = src0->ne[1];
    const int N = src1->ne[1];
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
        N < (dp4a ? 128 : 64) || K % 256 != 0 || !ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) ||
        !ggml_is_contiguous(dst) || dst->ne[0] != M || src0->view_offs != 0) {
        return false;
    }
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    const cl_ulong offset1 = extra1->offset + src1->view_offs;
    const cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int Mp      = (int)CEIL_DIV(M, 64) * 64;
    const int n_tiles = (int)CEIL_DIV(N, 64);
    cl_context context = backend_ctx->context;

    // the dp4a GEMM keeps its int8 activations in prealloc_moe_qa / da
    ggml_cl_buffer & qb = dp4a ? backend_ctx->prealloc_moe_qa_trans : backend_ctx->prealloc_moe_qa;
    ggml_cl_buffer & db = dp4a ? backend_ctx->prealloc_moe_da_trans : backend_ctx->prealloc_moe_da;
    qb.allocate(context, (size_t)Mp * K);
    db.allocate(context, (size_t)Mp * (K / 32) * sizeof(cl_half));
    cl_mem qn = qb.buffer;
    cl_mem dn = db.buffer;
    {
        cl_kernel k = backend_ctx->mul_mat.kernel_q8_0_flat_to_ns_pad;
        CL_CHECK(clSetKernelArg(k, 0, sizeof(cl_mem), &extra0->q));
        CL_CHECK(clSetKernelArg(k, 1, sizeof(cl_mem), &qn));
        CL_CHECK(clSetKernelArg(k, 2, sizeof(int),    &K));
        CL_CHECK(clSetKernelArg(k, 3, sizeof(int),    &M));
        CL_CHECK(clSetKernelArg(k, 4, sizeof(int),    &Mp));
        size_t lws[2] = { 64, 4 };
        size_t gws[2] = { (size_t)Mp, (size_t)(K / 4 / 64) * 4 };
        backend_ctx->enqueue_ndrange_kernel(k, 2, gws, lws, dst);

        cl_kernel kd = backend_ctx->mul_mat.kernel_q8_0_flat_to_ns_pad_d;
        CL_CHECK(clSetKernelArg(kd, 0, sizeof(cl_mem), &extra0->d));
        CL_CHECK(clSetKernelArg(kd, 1, sizeof(cl_mem), &dn));
        CL_CHECK(clSetKernelArg(kd, 2, sizeof(int),    &K));
        CL_CHECK(clSetKernelArg(kd, 3, sizeof(int),    &M));
        CL_CHECK(clSetKernelArg(kd, 4, sizeof(int),    &Mp));
        size_t lwd[2] = { 64, 1 };
        size_t gwd[2] = { (size_t)Mp, (size_t)(K / 32) };
        backend_ctx->enqueue_ndrange_kernel(kd, 2, gwd, lwd, dst);
    }

    backend_ctx->prealloc_splitk_partial.allocate(context, (size_t)Mp * N * sizeof(float));
    cl_mem cs = backend_ctx->prealloc_splitk_partial.buffer;
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    if (dp4a) {
        ggml_tensor_extra_cl_q8_0 extra_p;
        extra_p.q = qn;
        extra_p.d = dn;
        ggml_tensor src0_p = *src0;
        src0_p.ne[1]    = Mp;
        src0_p.nb[2]    = src0_p.nb[1] * Mp;
        src0_p.nb[3]    = src0_p.nb[2];
        src0_p.view_src = nullptr;
        src0_p.extra    = &extra_p;

        ggml_tensor_extra_cl extra_s = *extrad;
        extra_s.data_device = cs;
        extra_s.offset      = 0;
        ggml_tensor dst_p = *dst;
        dst_p.ne[0]     = Mp;
        dst_p.nb[1]     = dst_p.nb[0] * Mp;
        dst_p.nb[2]     = dst_p.nb[1] * N;
        dst_p.nb[3]     = dst_p.nb[2];
        dst_p.view_src  = nullptr;
        dst_p.view_offs = 0;
        dst_p.extra     = &extra_s;

        ggml_cl_mul_mat_q8_0_f32_adreno(backend, &src0_p, src1, &dst_p);
        // not owned: the destructor would release them
        extra_p.q = nullptr;
        extra_p.d = nullptr;
    }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS
    if (coopmat) {
        backend_ctx->prealloc_act_trans.allocate(context, (size_t)n_tiles * 64 * K * sizeof(cl_half));
        cl_kernel pk = backend_ctx->mul_mat.kernel_pack_b_f16_coopmat;
        CL_CHECK(clSetKernelArg(pk, 0, sizeof(cl_mem),   &extra1->data_device));
        CL_CHECK(clSetKernelArg(pk, 1, sizeof(cl_ulong), &offset1));
        CL_CHECK(clSetKernelArg(pk, 2, sizeof(cl_mem),   &backend_ctx->prealloc_act_trans.buffer));
        CL_CHECK(clSetKernelArg(pk, 3, sizeof(int),      &K));
        CL_CHECK(clSetKernelArg(pk, 4, sizeof(int),      &N));
        size_t p_local[2]  = { 64, 4 };
        size_t p_global[2] = { (size_t)n_tiles * 64, (size_t)CEIL_DIV(K, 64) * 4 };
        backend_ctx->enqueue_ndrange_kernel(pk, 2, p_global, p_local, dst);
    }

    if (coopmat) {
        cl_kernel kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_coopmat;
        const cl_ulong zero = 0;
        cl_uint ka = 0;
        CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(cl_mem),   &qn));
        CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(cl_mem),   &dn));
        CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(cl_mem),   &backend_ctx->prealloc_act_trans.buffer));
        CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(cl_mem),   &cs));
        CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(cl_ulong), &zero));
        CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(int),      &K));
        CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(int),      &Mp));
        CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(int),      &N));
        size_t c_local[3]  = { 64, 1, 4 };
        size_t c_global[3] = { 64, (size_t)(Mp / 64), (size_t)CEIL_DIV(n_tiles, 4) * 4 };
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, c_global, c_local, dst);
    }
    {
        cl_kernel kc = backend_ctx->mul_mat.kernel_copy_rows_unpad_f32;
        CL_CHECK(clSetKernelArg(kc, 0, sizeof(cl_mem),   &cs));
        CL_CHECK(clSetKernelArg(kc, 1, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kc, 2, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kc, 3, sizeof(int),      &M));
        CL_CHECK(clSetKernelArg(kc, 4, sizeof(int),      &Mp));
        CL_CHECK(clSetKernelArg(kc, 5, sizeof(int),      &N));
        size_t lc[2] = { 64, 1 };
        size_t gc[2] = { (size_t)CEIL_DIV(M, 64) * 64, (size_t)N };
        backend_ctx->enqueue_ndrange_kernel(kc, 2, gc, lc, dst);
    }
    return true;
}

// Eight-column q6_K GEMM (ne1 = 5..8, the DFlash2 verify width) on a weight kept in the
// FLAT layout -- the vocab-scale lm_head that use_flat_gemv_for_large_m_q6_K keeps out of
// the transposed layout because the batch-1 flat GEMV is the fastest head kernel. Without
// this the width ran the four-column flat GEMV twice (18.6 ms at 151936x5120 on X2-90),
// slower than the CPU head. One kernel, no K-split: a subgroup owns 16 rows and its
// lanes are spread over K. The activation is q8_1 like the other cok8 paths, so greedy
// output can diverge from the f32 path by a token.
static void ggml_cl_mul_mat_q6_K_f32_flat_cok8(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl_q6_K * extra0_q6_K = (ggml_tensor_extra_cl_q6_K *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    const cl_ulong offset1 = extra1->offset + src1->view_offs;
    const cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];
    const int ne1  = dst->ne[1];
    const int kb   = ne00 / 32;
    const int nsg  = backend_ctx->q6k_fcok8_nsg;

    cl_context context = backend_ctx->context;
    cl_int err;

    cl_buffer_region region;
    region.origin = offset1;
    region.size   = (size_t)ne00 * ne1 * sizeof(float);
    cl_mem b_sub_buf;
    CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

    // Allocated at the kernel's width of 8 columns; the surplus columns compute on whatever
    // the buffer holds and are dropped at the store.
    backend_ctx->prealloc_moe_qa.allocate(context, (size_t)8 * ne00 * sizeof(cl_char));
    backend_ctx->prealloc_moe_da.allocate(context, (size_t)8 * kb * sizeof(cl_half));

    const cl_int tbq = (cl_int)(ne1 * kb);
    const cl_int kb_arg = (cl_int)kb;
    cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1_k8n;
    CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &b_sub_buf));
    CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
    CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
    CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_int), &tbq));
    CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &kb_arg));
    size_t q_local[1]  = { 64 };
    size_t q_global[1] = { (size_t)((((size_t)tbq + 63) / 64) * 64) };
    backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

    if (getenv("GGML_OPENCL_Q40_COK_PROBE")) {
        static int n_probe = 0;
        if (n_probe < 24) {
            n_probe++;
            fprintf(stderr, "[Q6K-COK-PROBE] M=%d N=%d K=%d -> q6k_flat_cok8_dp4a (nsg=%d) %s\n",
                    ne01, ne1, ne00, nsg, src0->name);
            fflush(stderr);
        }
    }

    const cl_int m_arg = ne01, k_arg = ne00, n_arg = ne1;
    cl_kernel ck = backend_ctx->mul_mat.kernel_gemm_cok8_q6_k_flat_q8_1_dp4a;
    int ai = 0;
    CL_CHECK(clSetKernelArg(ck, ai++, sizeof(cl_mem),   &extra0_q6_K->ql));
    CL_CHECK(clSetKernelArg(ck, ai++, sizeof(cl_mem),   &extra0_q6_K->qh));
    CL_CHECK(clSetKernelArg(ck, ai++, sizeof(cl_mem),   &extra0_q6_K->s));
    CL_CHECK(clSetKernelArg(ck, ai++, sizeof(cl_mem),   &extra0_q6_K->d));
    CL_CHECK(clSetKernelArg(ck, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
    CL_CHECK(clSetKernelArg(ck, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
    CL_CHECK(clSetKernelArg(ck, ai++, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(ck, ai++, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(ck, ai++, sizeof(cl_int),   &m_arg));
    CL_CHECK(clSetKernelArg(ck, ai++, sizeof(cl_int),   &k_arg));
    CL_CHECK(clSetKernelArg(ck, ai++, sizeof(cl_int),   &n_arg));

    // One subgroup per 16 rows, nsg subgroups per workgroup.
    const size_t n_wg = CEIL_DIV(ne01 / 16, nsg);
    size_t c_local[2]  = { 64, (size_t)nsg };
    size_t c_global[2] = { 64 * n_wg, (size_t)nsg };
    backend_ctx->enqueue_ndrange_kernel(ck, 2, c_global, c_local, dst);

    CL_CHECK(clReleaseMemObject(b_sub_buf));
}


// K split for the generic l4_lm GEMMs (q4_0 / q4_1 / q8_0) on a narrow output. A weight that the
// Adreno layout declines for having few rows (qwen4exp's 260-row hc_*_down_inject, K = 8192) gets
// ceil(M/64) * ceil(N/64) workgroups -- 40 at pp512 -- each walking all of K: 18% of the X2-90
// Qwen4-35B-A3B Q4_0 pp512 GPU time and 10% on the 850. Each K chunk runs as one "batch" of the
// same kernel (chunk offset = batch stride, full row as the row stride) into the split-K scratch,
// and kernel_gemv_splitk_reduce_f32 sums the chunks over the M*N outputs.
// a = index of the dst cl_mem argument; the kernel's next 14 arguments follow the l4_lm layout.
// GGML_OPENCL_LM_KSPLIT: 0/1 = off, N = force N chunks.
static bool ggml_cl_lm_splitk(ggml_backend_opencl_context * backend_ctx, cl_kernel kernel, int a, int nth0,
                              int ne00, int ne01, int ne10, int ne11, int ne02, int ne12, int ne13,
                              ggml_tensor_extra_cl * extrad, cl_ulong offsetd, ggml_tensor * dst) {
    static const int env = ggml_cl_env_int("GGML_OPENCL_LM_KSPLIT", -1);
    if (env == 0 || env == 1) {
        return false;
    }
    if (ne02 != 1 || ne12 != 1 || ne13 != 1 || !backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32) {
        return false;
    }
    if (!ggml_is_contiguous(dst) || dst->ne[0] != ne01) {
        return false;
    }
    const int base = (int)(CEIL_DIV(ne01, 64) * CEIL_DIV(ne11, 64));
    int s = 1;
    if (env > 1) {
        s = env;
        if (ne00 % (32 * s) != 0) {
            return false;
        }
    } else {
        if (base >= 64) {
            return false;
        }
        while (base * s * 2 <= 384 && ne00 % (32 * s * 2) == 0 && ne00 / (s * 2) >= 1024) {
            s *= 2;
        }
    }
    if (s < 2) {
        return false;
    }

    const size_t mn = (size_t)ne01 * (size_t)ne11;
    backend_ctx->prealloc_splitk_partial.allocate(backend_ctx->context, (size_t)s * mn * sizeof(float));

    const int      kc   = ne00 / s;
    const int      bsd  = (int)mn;
    const int      one  = 1;
    const cl_ulong zero = 0;
    CL_CHECK(clSetKernelArg(kernel, a +  0, sizeof(cl_mem),   &backend_ctx->prealloc_splitk_partial.buffer));
    CL_CHECK(clSetKernelArg(kernel, a +  1, sizeof(cl_ulong), &zero));
    CL_CHECK(clSetKernelArg(kernel, a +  2, sizeof(int),      &kc));   // ne00: the K extent of a chunk
    CL_CHECK(clSetKernelArg(kernel, a +  6, sizeof(int),      &s));    // ne12: one batch per chunk
    CL_CHECK(clSetKernelArg(kernel, a +  7, sizeof(int),      &ne10)); // stride_a: the full row
    CL_CHECK(clSetKernelArg(kernel, a +  8, sizeof(int),      &ne10)); // stride_b
    CL_CHECK(clSetKernelArg(kernel, a + 10, sizeof(int),      &kc));   // batch_stride_a: chunk offset
    CL_CHECK(clSetKernelArg(kernel, a + 11, sizeof(int),      &kc));   // batch_stride_b
    CL_CHECK(clSetKernelArg(kernel, a + 12, sizeof(int),      &bsd));  // batch_stride_d: one slice per chunk
    CL_CHECK(clSetKernelArg(kernel, a + 13, sizeof(int),      &one));  // r2
    CL_CHECK(clSetKernelArg(kernel, a + 14, sizeof(int),      &one));  // r3
    size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)s};
    size_t local_work_size[]  = {(size_t)nth0, 1, 1};
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

    cl_kernel rk = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
    const int nr = (int)mn;
    CL_CHECK(clSetKernelArg(rk, 0, sizeof(cl_mem),   &backend_ctx->prealloc_splitk_partial.buffer));
    CL_CHECK(clSetKernelArg(rk, 1, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(rk, 2, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(rk, 3, sizeof(int),      &nr));
    CL_CHECK(clSetKernelArg(rk, 4, sizeof(int),      &s));
    size_t r_global[1] = { CEIL_DIV(mn, (size_t)64) * 64 };
    size_t r_local[1]  = { 64 };
    backend_ctx->enqueue_ndrange_kernel(rk, 1, r_global, r_local, dst);
    return true;
}

// MUL_MAT over an IQ expert stack kept as ggml blocks (ggml_cl_iq_moe_aos): the dense AoS GEMV of
// the type, one column per work row. Only batched shapes reach it; model weights are 2-D.
static void ggml_cl_mv_iq_aos_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *) src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    // these kernels take 32-bit offsets
    const cl_ulong off0 = extra0->offset + src0->view_offs;
    const cl_ulong off1 = extra1->offset + src1->view_offs;
    const cl_ulong offd = extrad->offset + dst->view_offs;
    GGML_ASSERT(off0 <= INT_MAX && off1 <= INT_MAX && offd <= INT_MAX);
    const int offset0 = (int) off0;
    const int offset1 = (int) off1;
    const int offsetd = (int) offd;

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);
    GGML_TENSOR_LOCALS(int,      ne,  dst,  ne);

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    int nth0 = 32;
    int nth1 = 1;
    int ndst = 4;
    if (backend_ctx->gpu_family == INTEL) {
        nth0 = 16;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

    cl_kernel kernel = nullptr;
    cl_mem    grid   = nullptr;   // iq2_xxs / iq2_xs read their grid as an image
    switch (src0->type) {
        case GGML_TYPE_IQ4_XS:  kernel = backend_ctx->mul_mat.kernel_mul_mv_iq4_xs_f32;  break;
        case GGML_TYPE_IQ2_XXS: kernel = backend_ctx->mul_mat.kernel_mul_mv_iq2_xxs_f32; grid = backend_ctx->iq2xxs_grid_img; break;
        case GGML_TYPE_IQ2_XS:  kernel = backend_ctx->mul_mat.kernel_mul_mv_iq2_xs_f32;  grid = backend_ctx->iq2xs_grid_img;  break;
        case GGML_TYPE_IQ2_S:   kernel = backend_ctx->mul_mat.kernel_mul_mv_iq2_s_f32;   break;
        case GGML_TYPE_IQ1_M:   kernel = backend_ctx->mul_mat.kernel_mul_mv_iq1_m_f32;   break;
        case GGML_TYPE_IQ3_XXS: kernel = backend_ctx->mul_mat.kernel_mul_mv_iq3_xxs_f32; break;
        case GGML_TYPE_IQ3_S:   kernel = backend_ctx->mul_mat.kernel_mul_mv_iq3_s_f32;   break;
        default: GGML_ABORT("not an IQ expert type");
    }

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(int),      &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(int),      &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(int),      &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
    if (grid != nullptr) {
        CL_CHECK(clSetKernelArg(kernel, 19, sizeof(cl_mem), &grid));
    }

    size_t global_work_size[] = {(size_t)(ne01 + ndst-1)/ndst*nth0, (size_t)ne11*nth1, (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, (size_t)nth1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

#ifdef GGML_OPENCL_SOA_Q
// GEMV of 1..4 columns on a flat q8_0 weight, activation read through an image.
// With silu, dst is the SCALE of the product and silu the SILU over its first rows.
static bool ggml_cl_mv_q8_0_flat_r4(ggml_backend_opencl_context * backend_ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                                    ggml_tensor * dst, ggml_tensor_extra_cl_q8_0 * extra0_q8_0, const ggml_tensor * silu = nullptr) {
    const int n_cols = src1->ne[1];
    if (n_cols > 4) {
        return false;
    }
    cl_kernel kernel;
    if (n_cols > 1) {
        kernel = silu ? backend_ctx->mul_mat.kernel_mul_mv_q8_0_f32_flat_r4_silu_mc[n_cols] : backend_ctx->mul_mat.kernel_mul_mv_q8_0_f32_flat_r4_mc[n_cols];
    } else {
        kernel = silu ? backend_ctx->mul_mat.kernel_mul_mv_q8_0_f32_flat_r4_silu : backend_ctx->mul_mat.kernel_mul_mv_q8_0_f32_flat_r4;
    }
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    const cl_ulong offset1 = extra1->offset + src1->view_offs;
    const cl_ulong offsetd = extrad->offset + dst->view_offs;
    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];

    if (kernel == nullptr || src1->type != GGML_TYPE_F32 || src1->nb[0] != sizeof(float) ||
        ggml_nelements(src1) != (int64_t)ne00*n_cols || !ggml_is_contiguous(src1) || src0->ne[2] != 1 || src0->ne[3] != 1 || ne01 < 4 ||
        offset1 % backend_ctx->alignment != 0 || (size_t)ne00*n_cols/4 > backend_ctx->image_max_buffer_size) {
        return false;
    }

    cl_int err;
    cl_buffer_region region = { (size_t)offset1, ne00*n_cols*sizeof(float) };
    cl_mem src1_sub = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);
    cl_image_format format = { CL_RGBA, CL_FLOAT };
    cl_image_desc desc = {};
    desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    desc.image_width = (size_t)ne00*n_cols/4;
    desc.buffer      = src1_sub;
    cl_mem src1_img = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &format, &desc, NULL, &err);
    CL_CHECK(err);

    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extra0_q8_0->q));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q8_0->d));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &src1_img));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_ulong), &offsetd));
    cl_uint arg = 5;
    if (silu) {
        ggml_tensor_extra_cl * extrau = (ggml_tensor_extra_cl *)silu->extra;
        const cl_ulong offsetu = extrau->offset + silu->view_offs;
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &extrau->data_device));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &offsetu));
    }
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int), &ne00));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int), &ne01));
    if (silu) {
        const int   n_u   = silu->ne[0];
        const float scale = ggml_get_op_params_f32(dst, 0);
        const float bias  = ggml_get_op_params_f32(dst, 1);
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),   &n_u));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(float), &scale));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(float), &bias));
    }

    size_t global_work_size[] = {(size_t)CEIL_DIV(ne01, 4)*64, 1, 1};
    size_t local_work_size[]  = {64, 1, 1};
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

    CL_CHECK(clReleaseMemObject(src1_img));
    CL_CHECK(clReleaseMemObject(src1_sub));
    return true;
}

// mul_mat + scale + silu over the first rows of the scale, for up to 4 tokens on a flat q8_0 weight
bool ggml_cl_mul_mat_q8_0_scale_silu_fused(ggml_backend_t backend, const ggml_tensor * mm, ggml_tensor * scale, const ggml_tensor * silu) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    const ggml_tensor * src0 = mm->src[0];
    if (backend_ctx->adreno_gen != ADRENO_GPU_GEN::X2E || src0->type != GGML_TYPE_Q8_0 || src0->ne[1] % 4 != 0) {
        return false;
    }
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    if (enable_adreno_trans_weight(backend_ctx, src0)) {
        return false;
    }
#endif
    return ggml_cl_mv_q8_0_flat_r4(backend_ctx, src0, mm->src[1], scale, (ggml_tensor_extra_cl_q8_0 *)src0->extra, silu);
}
#endif // GGML_OPENCL_SOA_Q

void ggml_cl_mul_mat(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    // bf16 is stored as f16 on device
    const enum ggml_type src0t = (src0->type == GGML_TYPE_BF16) ? GGML_TYPE_F16 : src0->type;
    const enum ggml_type src1t = src1->type;

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    if (ggml_cl_iq_moe_aos(src0)) {
        ggml_cl_mv_iq_aos_f32(backend, src0, src1, dst);
        return;
    }

    // GEMV of 1..4 tokens over an f32 weight that has an f16 copy (see set_tensor)
    if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && src1->ne[1] <= 4 &&
        src1->ne[2] == 1 && src1->ne[3] == 1) {
        ggml_tensor          f16_src0;
        ggml_tensor_extra_cl f16_extra;
        const ggml_tensor *  w = ggml_cl_f16_shadow_view(src0, &f16_src0, &f16_extra);
        if (w != src0 && src1->ne[1] == 1) {
            ggml_cl_mul_mat(backend, w, src1, dst);
            return;
        }
        if (w != src0 && ggml_cl_mul_mv_f16_pl(backend, w, src1, dst, nullptr)) {
            return;
        }
    }

    if (ggml_cl_mul_mv_f16_pl(backend, src0, src1, dst, nullptr)) {
        return;
    }

    // A one-row f16 weight per batch with a short K (qwen4exp's PLE depthwise conv, im2col +
    // mul_mat: K = 4, 8192 batches) leaves the row-reduction kernels one useful lane per
    // workgroup. One work-item per output instead. GGML_OPENCL_MM_TINYK=0 turns it off.
    {
        static const bool tinyk_on = [] { const char * e = getenv("GGML_OPENCL_MM_TINYK"); return !(e && e[0] == '0'); }();
        if (tinyk_on && src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
            src0->ne[0] <= 16 && src0->ne[1] == 1 && src0->nb[0] == sizeof(ggml_fp16_t) &&
            src1->ne[2] % src0->ne[2] == 0 && src1->ne[3] % src0->ne[3] == 0 &&
            src1->ne[1]*src1->ne[2]*src1->ne[3] >= 256 &&
            backend_ctx->mul_mat.kernel_mul_mat_f16_f32_tinyk != nullptr) {
            ggml_tensor_extra_cl * e0 = (ggml_tensor_extra_cl *) src0->extra;
            ggml_tensor_extra_cl * e1 = (ggml_tensor_extra_cl *) src1->extra;
            ggml_tensor_extra_cl * ed = (ggml_tensor_extra_cl *) dst->extra;
            const cl_ulong o0 = e0->offset + src0->view_offs;
            const cl_ulong o1 = e1->offset + src1->view_offs;
            const cl_ulong od = ed->offset + dst->view_offs;
            const int ne00 = (int) src0->ne[0];
            const int ne11 = (int) src1->ne[1];
            const int ne12 = (int) src1->ne[2];
            const int ne13 = (int) src1->ne[3];
            const int r2 = (int) (src1->ne[2] / src0->ne[2]);
            const int r3 = (int) (src1->ne[3] / src0->ne[3]);
            cl_kernel k = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_tinyk;
            CL_CHECK(clSetKernelArg(k,  0, sizeof(cl_mem),   &e0->data_device));
            CL_CHECK(clSetKernelArg(k,  1, sizeof(cl_ulong), &o0));
            CL_CHECK(clSetKernelArg(k,  2, sizeof(cl_mem),   &e1->data_device));
            CL_CHECK(clSetKernelArg(k,  3, sizeof(cl_ulong), &o1));
            CL_CHECK(clSetKernelArg(k,  4, sizeof(cl_mem),   &ed->data_device));
            CL_CHECK(clSetKernelArg(k,  5, sizeof(cl_ulong), &od));
            CL_CHECK(clSetKernelArg(k,  6, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(k,  7, sizeof(int),      &ne11));
            CL_CHECK(clSetKernelArg(k,  8, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(k,  9, sizeof(int),      &ne13));
            CL_CHECK(clSetKernelArg(k, 10, sizeof(cl_ulong), &src0->nb[2]));
            CL_CHECK(clSetKernelArg(k, 11, sizeof(cl_ulong), &src0->nb[3]));
            CL_CHECK(clSetKernelArg(k, 12, sizeof(cl_ulong), &src1->nb[0]));
            CL_CHECK(clSetKernelArg(k, 13, sizeof(cl_ulong), &src1->nb[1]));
            CL_CHECK(clSetKernelArg(k, 14, sizeof(cl_ulong), &src1->nb[2]));
            CL_CHECK(clSetKernelArg(k, 15, sizeof(cl_ulong), &src1->nb[3]));
            CL_CHECK(clSetKernelArg(k, 16, sizeof(cl_ulong), &dst->nb[1]));
            CL_CHECK(clSetKernelArg(k, 17, sizeof(cl_ulong), &dst->nb[2]));
            CL_CHECK(clSetKernelArg(k, 18, sizeof(cl_ulong), &dst->nb[3]));
            CL_CHECK(clSetKernelArg(k, 19, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(k, 20, sizeof(int),      &r3));
            const size_t n = (size_t) ne11 * ne12 * ne13;
            size_t lws[] = { 64, 1, 1 };
            size_t gws[] = { CEIL_DIV(n, 64) * 64, 1, 1 };
            backend_ctx->enqueue_ndrange_kernel(k, 3, gws, lws, dst);
            return;
        }
    }

    if (ggml_get_op_params_i32(dst, 1) == GGML_HINT_SRC0_IS_HADAMARD && ggml_cl_fwht(backend, src1, dst)) {
        return;
    }

    // Which batch widths does the real workload actually run at?
    //
    // The narrow dp4a kernels serve ne1 2..4, and that is only worth having if the
    // workload lands there. A speculative-decode verify step runs at the accepted draft
    // width, and this backend has previously tuned a dp4a tile for ne1 9..16 -- so the
    // answer is an open question, not an assumption. GGML_OPENCL_NE1_HIST=1 counts every
    // matmul by width and quant, and prints at exit.
    if (getenv("GGML_OPENCL_NE1_HIST")) {
        struct ne1_hist {
            // [0]=1, [1]=2, [2]=3, [3]=4, [4]=5..8, [5]=9..16, [6]=17..64, [7]=>64
            unsigned long long n[8]  = {0};
            unsigned long long q4[8] = {0};
            unsigned long long q6[8] = {0};
            void dump() {
                static const char * lbl[8] = {"1","2","3","4","5-8","9-16","17-64",">64"};
                unsigned long long tot = 0;
                for (int i = 0; i < 8; i++) { tot += n[i]; }
                if (!tot) { return; }
                fprintf(stderr, "[NE1-HIST] matmul dispatches by batch width (total %llu)\n", tot);
                for (int i = 0; i < 8; i++) {
                    fprintf(stderr, "[NE1-HIST] %-6s %10llu  %5.1f%%   q4_K %8llu  q6_K %8llu\n",
                            lbl[i], n[i], 100.0 * (double)n[i] / (double)tot, q4[i], q6[i]);
                }
                fflush(stderr);
            }
        };
        static ne1_hist H;
        static unsigned long long seen = 0;
        const int64_t w = dst->ne[1];
        const int b = (w <= 4) ? (int)(w - 1)
                    : (w <= 8) ? 4 : (w <= 16) ? 5 : (w <= 64) ? 6 : 7;
        if (b >= 0 && b < 8) {
            H.n[b]++;
            if (src0->type == GGML_TYPE_Q4_K) { H.q4[b]++; }
            if (src0->type == GGML_TYPE_Q6_K) { H.q6[b]++; }
            // Periodic, not a destructor: llama-cli's exit path does not run it, and a run
            // that produced the answer but printed nothing wasted a whole cycle.
            if (++seen % 20000 == 0) { H.dump(); }
        }
    }

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    // GQA-coalesced decode KQ for a q8_0 K-cache (DK=128, r2=8, ne11==1) -- the
    // fa=0 quant-K analog of the f16 _x8_gqa4 image coalesce. The K cache is an
    // AoS block_q8_0 runtime tensor (never set_tensor'd, so never SoA; see
    // ggml_cl_is_q8_0_soa). Read each K-row once per K-head from extra0->data_device
    // and fan it to 8 Q-heads. This must run BEFORE the non-contig dequant-to-f16
    // interception below (the decode K view is non-contiguous, n_kv<n_ctx), which it
    // would otherwise fall into -- doing a full f16 dequant pass every step and, at
    // depth, crashing. Default-on; opt out with GGML_OPENCL_MM_KQ_GQA_Q8_0=0.
    // r2=8 (Qwen3-30B-A3B) and r2=4 (Llama-3-8B) select different kernels with the
    // same args/grid; the r4 lane geometry (4 Q-heads x 16 lanes) is baked into the
    // kernel. Both default-on; opt out with GGML_OPENCL_MM_KQ_GQA_Q8_0=0.
    if (src0t == GGML_TYPE_Q8_0 && src1t == GGML_TYPE_F32 &&
        (backend_ctx->mul_mat.kernel_mul_mat_q8_0_f32_gqa8_dk128 != nullptr ||
         backend_ctx->mul_mat.kernel_mul_mat_q8_0_f32_gqa_r4_dk128 != nullptr)) {
        static const char * q8gqa_env = getenv("GGML_OPENCL_MM_KQ_GQA_Q8_0");
        static const bool   q8gqa_on  = (q8gqa_env == nullptr || q8gqa_env[0] != '0');

        const int ne00 = src0->ne[0];
        const int ne01 = src0->ne[1];
        const int ne02 = src0->ne[2];
        const int ne03 = src0->ne[3];
        const int ne11 = src1->ne[1];
        const int ne12 = src1->ne[2];
        const int ne13 = src1->ne[3];
        const int rr   = (ne02 > 0 && (ne12 % ne02) == 0) ? (ne12 / ne02) : 0;
        cl_kernel kbuf = (ne00 == 256 && rr == 8) ? backend_ctx->mul_mat.kernel_mul_mat_q8_0_f32_gqa8_dk256
                       : (ne00 == 256 && rr == 4) ? backend_ctx->mul_mat.kernel_mul_mat_q8_0_f32_gqa_r4_dk256
                       : (ne00 == 128 && rr == 8) ? backend_ctx->mul_mat.kernel_mul_mat_q8_0_f32_gqa8_dk128
                       : (ne00 == 128 && rr == 4) ? backend_ctx->mul_mat.kernel_mul_mat_q8_0_f32_gqa_r4_dk128
                       : nullptr;
        cl_kernel kimg = (ne00 == 256 && rr == 8) ? backend_ctx->mul_mat.kernel_mul_mat_q8_0_f32_gqa8_dk256_img
                       : (ne00 == 256 && rr == 4) ? backend_ctx->mul_mat.kernel_mul_mat_q8_0_f32_gqa_r4_dk256_img
                       : (ne00 == 128 && rr == 8) ? backend_ctx->mul_mat.kernel_mul_mat_q8_0_f32_gqa8_dk128_img
                       : (ne00 == 128 && rr == 4) ? backend_ctx->mul_mat.kernel_mul_mat_q8_0_f32_gqa_r4_dk128_img
                       : nullptr;

        if (q8gqa_on && kbuf != nullptr && (ne00 == 128 || ne00 == 256) && ne11 == 1 && ne01 >= 64 &&
            (ne01 % 16) == 0 && ne02 > 0 && (ne13 / ne03) == 1 && !ggml_cl_is_q8_0_soa(src0)) {
            ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *)src0->extra;
            ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
            ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

            cl_ulong offset0 = extra0->offset + src0->view_offs;
            cl_ulong offset1 = extra1->offset + src1->view_offs;
            cl_ulong offsetd = extrad->offset + dst->view_offs;

            const cl_ulong nb01 = src0->nb[1];
            const cl_ulong nb02 = src0->nb[2];
            const cl_ulong nb03 = src0->nb[3];
            const int      ne10 = src1->ne[0];
            const cl_ulong nb10 = src1->nb[0];
            const cl_ulong nb11 = src1->nb[1];
            const cl_ulong nb12 = src1->nb[2];
            const cl_ulong nb13 = src1->nb[3];
            const int      ne0  = dst->ne[0];
            const int      ne1  = dst->ne[1];
            const int      r2   = ne12 / ne02;
            const int      r3   = ne13 / ne03;

            // Texture-cache (image1d_buffer) variant: read the q8_0 K through a
            // CL_R/CL_UNSIGNED_INT32 image so K uses the texture-cache BW lane
            // (the lever the plain buffer kernel below can't reach). Default-on --
            // Qwen3-30B-A3B tg64 @16k 8.16->16.81 (+106% vs buffer, +11% vs f16 KV
            // at -23% KV DDR); @4k 17.54->24.66 (~f16 parity). Buffer kernel below
            // is the fallback when the image can't be created (e.g. k_pixels over
            // image_max_buffer_size). Opt out with GGML_OPENCL_MM_KQ_GQA_Q8_0_IMG=0.
            static const char * q8gqai_env = getenv("GGML_OPENCL_MM_KQ_GQA_Q8_0_IMG");
            static const bool   q8gqai_on  = (q8gqai_env == nullptr || q8gqai_env[0] != '0');
            if (q8gqai_on && kimg != nullptr) {
                // Byte span of K read, rounded up to a 4-byte pixel boundary.
                const size_t span =
                    (size_t)(ne01 - 1) * (size_t)nb01 +
                    (size_t)(ne02 - 1) * (size_t)nb02 +
                    (size_t)(ne03 - 1) * (size_t)nb03 +
                    (size_t)nb01;
                const size_t k_bytes  = (span + 3) & ~(size_t)3;
                const size_t k_pixels = k_bytes >> 2;
                if (k_pixels > 0 && k_pixels <= backend_ctx->image_max_buffer_size) {
                    cl_mem K_img = ggml_cl_img_pool_get_or_create_r32(
                        backend_ctx, backend_ctx->kq_img_pool_q8,
                        extra0->data_device, offset0, k_bytes);
                    if (K_img != nullptr) {
                        cl_kernel kernel = kimg;
                        cl_uint a = 0;
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &K_img));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &extra1->data_device));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &offset1));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &extrad->data_device));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &offsetd));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne00));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne01));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne02));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb01));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb02));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb03));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne10));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne11));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne12));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb10));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb11));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb12));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb13));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne0));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne1));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &r2));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &r3));

                        const int nth0 = 64;
                        const int64_t n_wg_x = ne01 / 16;
                        size_t gws[] = {(size_t)n_wg_x * nth0, (size_t)1, (size_t)ne02 * ne13};
                        size_t lws[] = {(size_t)nth0, (size_t)1, 1};
                        backend_ctx->enqueue_ndrange_kernel(kernel, 3, gws, lws, dst);
                        return;
                    }
                }
            }

            cl_kernel kernel = kbuf;
            cl_uint a = 0;
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &offset0));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne02));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb03));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne10));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne11));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb10));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb13));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &r3));

            const int nth0 = 64;
            const int64_t n_wg_x = ne01 / 16;
            size_t global_work_size[] = {(size_t)n_wg_x * nth0, (size_t)1, (size_t)ne02 * ne13};
            size_t local_work_size[]  = {(size_t)nth0, (size_t)1, 1};
            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
            return;
        }
    }

    // Generic q8_0 decode KQ: any GQA ratio, any DK <= 512 (multiple of 32).
    // The GQA-coalesced kernels above only cover DK in {128,256} x r2 in {4,8};
    // a model outside that table (Gemma-4: SWA layers DK=256/r2=2, global layers
    // DK=512/r2=8) misses every entry and falls into the dequant-to-f16 path below,
    // which reconstructs the whole K view in f16 on every attention op. This catches
    // those shapes so K stays q8_0. Slower per row than the coalesced kernels (K is
    // re-read once per Q-head), hence it runs only after they miss.
    // Opt out with GGML_OPENCL_MM_KQ_GEN_Q8_0=0.
    if (src0t == GGML_TYPE_Q8_0 && src1t == GGML_TYPE_F32 &&
        backend_ctx->mul_mat.kernel_mul_mat_q8_0_f32_kq_gen != nullptr) {
        static const char * q8gen_env = getenv("GGML_OPENCL_MM_KQ_GEN_Q8_0");
        static const bool   q8gen_on  = (q8gen_env == nullptr || q8gen_env[0] != '0');

        const int ne00 = src0->ne[0];
        const int ne01 = src0->ne[1];
        const int ne02 = src0->ne[2];
        const int ne03 = src0->ne[3];
        const int ne11 = src1->ne[1];
        const int ne12 = src1->ne[2];
        const int ne13 = src1->ne[3];

        // src0 must be a KV-cache K view, not a model weight: quantized weights are
        // converted to the SOA layout at set_tensor time and do NOT hold AoS
        // block_q8_0, which this kernel reads directly. The coalesced gates above
        // exclude weights implicitly (a weight has r2 == 1, never 4 or 8); this one
        // must say so explicitly -- requiring a view into the cache buffer and a
        // real GQA ratio. Without it, test-backend-ops MUL_MAT(q8_0) reads the SOA
        // buffer as AoS blocks and returns NaN. A broadcast view of a weight passes
        // both, so check the layout too.
        const bool is_kv_view = (src0->view_src != nullptr) && (ne02 > 0) &&
                                (ne12 % ne02) == 0 && (ne12 / ne02) >= 2 &&
                                !ggml_cl_is_q8_0_soa(src0);

        if (q8gen_on && is_kv_view && ne11 == 1 && ne00 >= 32 && ne00 <= 512 && (ne00 % 32) == 0 &&
            ne03 > 0 && (ne13 % ne03) == 0) {
            ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *)src0->extra;
            ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
            ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

            cl_ulong offset0 = extra0->offset + src0->view_offs;
            cl_ulong offset1 = extra1->offset + src1->view_offs;
            cl_ulong offsetd = extrad->offset + dst->view_offs;

            const cl_ulong nb01 = src0->nb[1];
            const cl_ulong nb02 = src0->nb[2];
            const cl_ulong nb03 = src0->nb[3];
            const int      ne10 = src1->ne[0];
            const cl_ulong nb10 = src1->nb[0];
            const cl_ulong nb11 = src1->nb[1];
            const cl_ulong nb12 = src1->nb[2];
            const cl_ulong nb13 = src1->nb[3];
            const int      ne0  = dst->ne[0];
            const int      ne1  = dst->ne[1];
            const int      r2   = ne12 / ne02;
            const int      r3   = ne13 / ne03;

            cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mat_q8_0_f32_kq_gen;
            cl_uint a = 0;
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &offset0));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne02));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb03));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne10));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne11));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb10));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb13));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &r3));

            const int     nth0   = 64;
            const int64_t n_wg_x = (ne01 + 3) / 4;   // N_ROWS_Q8GEN = 4
            size_t global_work_size[] = {(size_t)n_wg_x * nth0, (size_t)1, (size_t)ne12 * ne13};
            size_t local_work_size[]  = {(size_t)nth0, (size_t)1, 1};
            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
            return;
        }
    }

    // q4_0 K-cache analog of the q8_0 GQA-coalesced decode KQ above (-36% KV DDR
    // vs f16, lossier than q8). Same AoS/non-contig reasoning; must run before the
    // dequant-to-f16 interception below. Default-on; opt out GGML_OPENCL_MM_KQ_GQA_Q4_0=0.
    if (src0t == GGML_TYPE_Q4_0 && src1t == GGML_TYPE_F32 &&
        (backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_gqa8_dk128 != nullptr ||
         backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_gqa_r4_dk128 != nullptr)) {
        static const char * q4gqa_env = getenv("GGML_OPENCL_MM_KQ_GQA_Q4_0");
        static const bool   q4gqa_on  = (q4gqa_env == nullptr || q4gqa_env[0] != '0');

        const int ne00 = src0->ne[0];
        const int ne01 = src0->ne[1];
        const int ne02 = src0->ne[2];
        const int ne03 = src0->ne[3];
        const int ne11 = src1->ne[1];
        const int ne12 = src1->ne[2];
        const int ne13 = src1->ne[3];
        const int rr   = (ne02 > 0 && (ne12 % ne02) == 0) ? (ne12 / ne02) : 0;
        cl_kernel kbuf = (ne00 == 256 && rr == 8) ? backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_gqa8_dk256
                       : (ne00 == 256 && rr == 4) ? backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_gqa_r4_dk256
                       : (ne00 == 128 && rr == 8) ? backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_gqa8_dk128
                       : (ne00 == 128 && rr == 4) ? backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_gqa_r4_dk128
                       : nullptr;
        cl_kernel kimg = (ne00 == 256 && rr == 8) ? backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_gqa8_dk256_img
                       : (ne00 == 256 && rr == 4) ? backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_gqa_r4_dk256_img
                       : (ne00 == 128 && rr == 8) ? backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_gqa8_dk128_img
                       : (ne00 == 128 && rr == 4) ? backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_gqa_r4_dk128_img
                       : nullptr;

        if (q4gqa_on && kbuf != nullptr && (ne00 == 128 || ne00 == 256) && ne11 == 1 && ne01 >= 64 &&
            (ne01 % 16) == 0 && ne02 > 0 && (ne13 / ne03) == 1 && !ggml_cl_is_q4_0_soa(src0)) {
            ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *)src0->extra;
            ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
            ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

            cl_ulong offset0 = extra0->offset + src0->view_offs;
            cl_ulong offset1 = extra1->offset + src1->view_offs;
            cl_ulong offsetd = extrad->offset + dst->view_offs;

            const cl_ulong nb01 = src0->nb[1];
            const cl_ulong nb02 = src0->nb[2];
            const cl_ulong nb03 = src0->nb[3];
            const int      ne10 = src1->ne[0];
            const cl_ulong nb10 = src1->nb[0];
            const cl_ulong nb11 = src1->nb[1];
            const cl_ulong nb12 = src1->nb[2];
            const cl_ulong nb13 = src1->nb[3];
            const int      ne0  = dst->ne[0];
            const int      ne1  = dst->ne[1];
            const int      r2   = ne12 / ne02;
            const int      r3   = ne13 / ne03;

            // Texture-cache image variant (default-on, opt out _IMG=0). q4_0 row =
            // 72 B = 18 px; falls through to the buffer kernel if the image fails.
            static const char * q4gqai_env = getenv("GGML_OPENCL_MM_KQ_GQA_Q4_0_IMG");
            static const bool   q4gqai_on  = (q4gqai_env == nullptr || q4gqai_env[0] != '0');
            if (q4gqai_on && kimg != nullptr) {
                const size_t span =
                    (size_t)(ne01 - 1) * (size_t)nb01 +
                    (size_t)(ne02 - 1) * (size_t)nb02 +
                    (size_t)(ne03 - 1) * (size_t)nb03 +
                    (size_t)nb01;
                const size_t k_bytes  = (span + 3) & ~(size_t)3;
                const size_t k_pixels = k_bytes >> 2;
                if (k_pixels > 0 && k_pixels <= backend_ctx->image_max_buffer_size) {
                    cl_mem K_img = ggml_cl_img_pool_get_or_create_r32(
                        backend_ctx, backend_ctx->kq_img_pool_q8,
                        extra0->data_device, offset0, k_bytes);
                    if (K_img != nullptr) {
                        cl_kernel kernel = kimg;
                        cl_uint a = 0;
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &K_img));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &extra1->data_device));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &offset1));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &extrad->data_device));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &offsetd));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne00));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne01));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne02));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb01));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb02));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb03));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne10));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne11));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne12));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb10));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb11));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb12));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb13));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne0));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne1));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &r2));
                        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &r3));

                        const int nth0 = 64;
                        const int64_t n_wg_x = ne01 / 16;
                        size_t gws[] = {(size_t)n_wg_x * nth0, (size_t)1, (size_t)ne02 * ne13};
                        size_t lws[] = {(size_t)nth0, (size_t)1, 1};
                        backend_ctx->enqueue_ndrange_kernel(kernel, 3, gws, lws, dst);
                        return;
                    }
                }
            }

            cl_kernel kernel = kbuf;
            cl_uint a = 0;
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &offset0));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne02));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb03));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne10));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne11));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb10));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb13));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &r3));

            const int nth0 = 64;
            const int64_t n_wg_x = ne01 / 16;
            size_t gws[] = {(size_t)n_wg_x * nth0, (size_t)1, (size_t)ne02 * ne13};
            size_t lws[] = {(size_t)nth0, (size_t)1, 1};
            backend_ctx->enqueue_ndrange_kernel(kernel, 3, gws, lws, dst);
            return;
        }
    }
    // Batched-prefill KQ against a q8_0 K cache: read K in place with dp4a instead of
    // dequantizing the whole view to f16 first (the branch below). Same shape gate as
    // the f16 KQ kernel, plus q8_0's 32-element blocking and the 64-row m-block.
    //
    // kq_dp4a_rerun makes the KQ_DP4A_VERIFY oracle below re-enter and land on the stock
    // path, so the same op can be run through both and compared.
    static bool kq_dp4a_rerun = false;

    const bool kq_kt_ok =
        (src0t == GGML_TYPE_Q8_0 && !ggml_cl_is_q8_0_soa(src0) &&
         backend_ctx->mul_mat.kernel_mul_mm_q8_0_f32_kq_dp4a != nullptr) ||
        (src0t == GGML_TYPE_Q4_0 && !ggml_cl_is_q4_0_soa(src0) &&
         backend_ctx->mul_mat.kernel_mul_mm_q4_0_f32_kq_dp4a != nullptr);

    const bool kq_dp4a_shape =
        kq_kt_ok && src1t == GGML_TYPE_F32 &&
        ggml_is_permuted(src0) && ggml_is_permuted(src1) &&
        src0->ne[3] == 1 && src1->ne[3] == 1 &&
        src0->ne[1] >= 64 && dst->ne[1] >= backend_ctx->kq_dp4a_cols &&
        (src0->ne[0] % 32) == 0 &&
        (src0->ne[1] % (64 * backend_ctx->kq_dp4a_rows)) == 0 &&
        src1->ne[2] >= src0->ne[2] && (src1->ne[2] % src0->ne[2]) == 0 &&
        src0->nb[1] > src0->nb[2];   // KQ (not KQV)

    // Numeric oracle, CPU reference. The stock-path compare (KQ_DP4A_VERIFY below) mixes two
    // things: this kernel's arithmetic AND the int8 loss on Q, which the stock f32 path does
    // not have -- so a mismatch there proves nothing on its own. This reference applies the
    // SAME int8 quantization to Q, which isolates indexing/arithmetic from quantization loss:
    // against it the kernel must agree to fp noise (1e-6), not merely "closely".
    //
    // Indices come from ggml's tensor semantics (nb[] strides + view_offs), NOT from the
    // kernel's own index math -- a reference that mirrors the kernel's assumptions is
    // self-consistent and blind to exactly the bug class worth catching.
    static const bool kq_dp4a_cpuref_on = getenv("KQ_DP4A_CPUREF") != nullptr;
    if (kq_dp4a_cpuref_on && !kq_dp4a_rerun && kq_dp4a_shape) {
        ggml_cl_mul_mat_kq_q8_0_dp4a_adreno(backend, src0, src1, dst);
        CL_CHECK(clFinish(backend_ctx->queue));

        ggml_tensor_extra_cl * e0 = src0->view_src ? (ggml_tensor_extra_cl *)src0->view_src->extra
                                                   : (ggml_tensor_extra_cl *)src0->extra;
        ggml_tensor_extra_cl * e1 = (ggml_tensor_extra_cl *)src1->extra;
        ggml_tensor_extra_cl * ed = (ggml_tensor_extra_cl *)dst->extra;

        const int M   = src0->ne[1], K = src0->ne[0], N = dst->ne[1];
        const int D_A = src0->ne[2], D_B = src1->ne[2];
        const int r2  = D_B / D_A;

        // Pull the raw operands and the GPU result back.
        const size_t k_bytes = (size_t) M * src0->nb[1];
        std::vector<uint8_t> kbuf(k_bytes);
        CL_CHECK(clEnqueueReadBuffer(backend_ctx->queue, e0->data_device, CL_TRUE,
                                     e0->offset + src0->view_offs, k_bytes, kbuf.data(), 0, NULL, NULL));

        const size_t q_bytes = (size_t) N * src1->nb[1];
        std::vector<uint8_t> qbuf(q_bytes);
        CL_CHECK(clEnqueueReadBuffer(backend_ctx->queue, e1->data_device, CL_TRUE,
                                     e1->offset + src1->view_offs, q_bytes, qbuf.data(), 0, NULL, NULL));

        const size_t d_bytes = ggml_nbytes(dst);
        std::vector<float> gpu(d_bytes / 4);
        CL_CHECK(clEnqueueReadBuffer(backend_ctx->queue, ed->data_device, CL_TRUE,
                                     ed->offset + dst->view_offs, d_bytes, gpu.data(), 0, NULL, NULL));

        double max_abs = 0.0, max_rel = 0.0, scale = 0.0;
        size_t bad = 0;
        const int n_blk = K / 32;

        // Compare the pre-pass's int8 codes against a CPU quantization of the same Q. The
        // kernel builds with -cl-fast-relaxed-math, so 127/amax uses a fast reciprocal; a
        // value sitting on a .5 boundary can round the other way and land one code apart.
        // That is benign (one step, well inside int8 noise) -- but it must be ONLY that.
        {
            std::vector<int8_t> gq((size_t) D_B * N * K);
            CL_CHECK(clEnqueueReadBuffer(backend_ctx->queue, backend_ctx->prealloc_kq_qq.buffer,
                                         CL_TRUE, 0, gq.size(), gq.data(), 0, NULL, NULL));
            size_t diff = 0, worst = 0;
            for (int h = 0; h < D_B; ++h) {
            for (int n = 0; n < N; ++n) {
                for (int b = 0; b < n_blk; ++b) {
                    float amax = 0.0f;
                    for (int i = 0; i < 32; ++i) {
                        const float v = *(const float *)(qbuf.data() + (size_t) n * src1->nb[1] +
                                            (size_t) h * src1->nb[2] + (size_t)(b*32+i) * src1->nb[0]);
                        amax = std::max(amax, std::fabs(v));
                    }
                    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    for (int i = 0; i < 32; ++i) {
                        const float v = *(const float *)(qbuf.data() + (size_t) n * src1->nb[1] +
                                            (size_t) h * src1->nb[2] + (size_t)(b*32+i) * src1->nb[0]);
                        const int cpu = (int) lrintf(v * id);
                        const int gpu_c = (int) gq[((size_t)(h * N + n) * K) + b*32 + i];
                        const size_t dd = (size_t) std::abs(cpu - gpu_c);
                        if (dd) { diff++; worst = std::max(worst, dd); }
                    }
                }
            }
            }
            fprintf(stderr, "[KQ_DP4A_CPUREF]   int8 codes: %zu/%zu differ, worst delta=%zu code(s)%s\n",
                    diff, gq.size(), worst,
                    worst <= 1 ? "  (rounding ties only -- benign)" : "  <<<< NOT a rounding tie");
        }

        for (int h = 0; h < D_B; ++h) {
        for (int n = 0; n < N; ++n) {
            // int8-quantize this (head, token) row of Q, per 32-block, exactly as the pre-pass does
            std::vector<int8_t> q8(K);
            std::vector<float>  qd(n_blk);
            for (int b = 0; b < n_blk; ++b) {
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    const float v = *(const float *)(qbuf.data() + (size_t) n * src1->nb[1] +
                                                     (size_t) h * src1->nb[2] + (size_t)(b*32+i) * src1->nb[0]);
                    amax = std::max(amax, std::fabs(v));
                }
                const float d  = amax / 127.0f;
                const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                // the pre-pass stores the Q scale as half; model that or the reference is
                // more precise than the kernel and reports a phantom ~1e-4 residual
                qd[b] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(d));
                for (int i = 0; i < 32; ++i) {
                    const float v = *(const float *)(qbuf.data() + (size_t) n * src1->nb[1] +
                                                     (size_t) h * src1->nb[2] + (size_t)(b*32+i) * src1->nb[0]);
                    q8[b*32+i] = (int8_t) lrintf(v * id);
                }
            }

            const bool  is_q4  = (src0t == GGML_TYPE_Q4_0);
            const size_t blksz = is_q4 ? 18 : 34;

            for (int m = 0; m < M; ++m) {
                const uint8_t * krow = kbuf.data() + (size_t) m * src0->nb[1] + (size_t)(h / r2) * src0->nb[2];
                float ref = 0.0f;
                for (int b = 0; b < n_blk; ++b) {
                    const uint8_t * blk = krow + (size_t) b * blksz;   // f16 d, then the quants
                    ggml_fp16_t dh;
                    memcpy(&dh, blk, sizeof(dh));
                    const float dk = ggml_fp16_to_fp32(dh);
                    int acc = 0;
                    for (int i = 0; i < 32; ++i) {
                        // q4_0 stores element i<16 in the low nibble of byte i and i+16 in
                        // the high nibble, both biased by +8
                        const int kc = is_q4
                            ? ((i < 16) ? ((int)(blk[2 + i]      & 0x0F) - 8)
                                        : ((int)(blk[2 + i - 16] >>   4) - 8))
                            : (int)(int8_t) blk[2 + i];
                        acc += kc * (int) q8[b*32 + i];
                    }
                    ref += (float) acc * dk * qd[b];
                }

                const float got = gpu[(size_t) h * N * M + (size_t) n * M + m];
                const double d = std::fabs((double) got - (double) ref);
                const double r = d / (std::fabs((double) ref) + 1e-6);
                if (d > max_abs) { max_abs = d; }
                if (r > max_rel && std::fabs((double) ref) > 1e-3) { max_rel = r; }
                scale = std::max(scale, (double) std::fabs(ref));
                if (r > 1e-4 && d > 1e-3) { bad++; }
            }
        }
        }

        fprintf(stderr,
            "[KQ_DP4A_CPUREF] KQ M=%d N=%d K=%d D_A=%d D_B=%d voff=%zu :: bad=%zu/%zu max_abs=%.3e "
            "max_rel=%.3e (|v|max=%.3e)%s\n",
            M, N, K, D_A, D_B, (size_t) src0->view_offs, bad, (size_t) M * N * D_B,
            max_abs, max_rel, scale, bad ? "  <<<< MISMATCH" : "  OK");
        return;
    }

    // Numeric oracle vs the stock path. NOTE: this compares int8-Q math against f32-Q math, so
    // a nonzero delta is EXPECTED (it is the quantization loss, ~0.2% of score magnitude). Use
    // KQ_DP4A_CPUREF above to judge correctness; use this one to size the accuracy cost.
    static const bool kq_dp4a_verify_on = getenv("KQ_DP4A_VERIFY") != nullptr;
    if (kq_dp4a_verify_on && !kq_dp4a_rerun && kq_dp4a_shape) {
        const size_t nb_dst = ggml_nbytes(dst);
        std::vector<float> a(nb_dst / 4), b(nb_dst / 4);
        ggml_tensor_extra_cl * ed = (ggml_tensor_extra_cl *)dst->extra;

        ggml_cl_mul_mat_kq_q8_0_dp4a_adreno(backend, src0, src1, dst);
        CL_CHECK(clFinish(backend_ctx->queue));
        CL_CHECK(clEnqueueReadBuffer(backend_ctx->queue, ed->data_device, CL_TRUE,
                                     ed->offset + dst->view_offs, nb_dst, a.data(), 0, NULL, NULL));

        kq_dp4a_rerun = true;
        ggml_cl_mul_mat(backend, src0, src1, dst);
        kq_dp4a_rerun = false;
        CL_CHECK(clFinish(backend_ctx->queue));
        CL_CHECK(clEnqueueReadBuffer(backend_ctx->queue, ed->data_device, CL_TRUE,
                                     ed->offset + dst->view_offs, nb_dst, b.data(), 0, NULL, NULL));

        // No threshold: report the true worst difference. int8-Q quantization shows up as a
        // small relative error on every element; an indexing/stream bug shows up as O(1).
        size_t bad = 0, nan_c = 0;
        double max_rel = 0.0, max_abs = 0.0, sum_abs = 0.0, mag = 0.0;
        for (size_t i = 0; i < a.size(); i++) {
            if (isnan(a[i]) || isinf(a[i])) { nan_c++; }
            const double d = fabs((double)a[i] - (double)b[i]);
            const double r = d / (fabs((double)b[i]) + 1e-6);
            if (r > 5e-2 && d > 5e-2) { bad++; }   // int8 Q is ~1e-2 relative; a bug is O(1)
            if (d > max_abs) { max_abs = d; }
            if (r > max_rel && fabs((double)b[i]) > 1e-3) { max_rel = r; }
            sum_abs += d;
            mag     += fabs((double)b[i]);
        }

        static std::set<std::string> seen;
        char key[160];
        snprintf(key, sizeof(key), "KQ M=%d N=%d K=%d D_A=%d D_B=%d voff=%zu",
                 (int)src0->ne[1], (int)dst->ne[1], (int)src0->ne[0],
                 (int)src0->ne[2], (int)src1->ne[2], (size_t)src0->view_offs);
        if (bad > 0 || seen.insert(key).second) {
            fprintf(stderr,
                "[KQ_DP4A_VERIFY] %-46s bad=%zu/%zu max_abs=%.3e max_rel=%.3e mean_abs=%.3e (mean|v|=%.3e) nan=%zu%s\n",
                key, bad, a.size(), max_abs, max_rel, sum_abs / a.size(), mag / a.size(), nan_c,
                bad ? "  <<<< MISMATCH" : "");
        }
        return;
    }

    if (ggml_cl_kq_dp4a_on(backend_ctx) && !kq_dp4a_rerun && kq_dp4a_shape) {
        ggml_cl_mul_mat_kq_q8_0_dp4a_adreno(backend, src0, src1, dst);
        return;
    }

    // Generic q4_0 decode KQ: the q4_0 analog of the generic q8_0 kernel above.
    // Same reasoning, and the same weights-vs-KV-cache guard (quantized weights are
    // SOA-converted at set_tensor time and do not hold AoS block_q4_0). Runs only
    // after the coalesced table misses, and before the dequant-to-f16 fallback.
    // Opt out with GGML_OPENCL_MM_KQ_GEN_Q4_0=0.
    if (src0t == GGML_TYPE_Q4_0 && src1t == GGML_TYPE_F32 &&
        backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_kq_gen != nullptr) {
        static const char * q4gen_env = getenv("GGML_OPENCL_MM_KQ_GEN_Q4_0");
        static const bool   q4gen_on  = (q4gen_env == nullptr || q4gen_env[0] != '0');

        const int ne00 = src0->ne[0];
        const int ne01 = src0->ne[1];
        const int ne02 = src0->ne[2];
        const int ne03 = src0->ne[3];
        const int ne11 = src1->ne[1];
        const int ne12 = src1->ne[2];
        const int ne13 = src1->ne[3];

        const bool is_kv_view = (src0->view_src != nullptr) && (ne02 > 0) &&
                                (ne12 % ne02) == 0 && (ne12 / ne02) >= 2 &&
                                !ggml_cl_is_q4_0_soa(src0);

        if (q4gen_on && is_kv_view && ne11 == 1 && ne00 >= 32 && ne00 <= 512 && (ne00 % 32) == 0 &&
            ne03 > 0 && (ne13 % ne03) == 0) {
            ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *)src0->extra;
            ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
            ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

            cl_ulong offset0 = extra0->offset + src0->view_offs;
            cl_ulong offset1 = extra1->offset + src1->view_offs;
            cl_ulong offsetd = extrad->offset + dst->view_offs;

            const cl_ulong nb01 = src0->nb[1];
            const cl_ulong nb02 = src0->nb[2];
            const cl_ulong nb03 = src0->nb[3];
            const int      ne10 = src1->ne[0];
            const cl_ulong nb10 = src1->nb[0];
            const cl_ulong nb11 = src1->nb[1];
            const cl_ulong nb12 = src1->nb[2];
            const cl_ulong nb13 = src1->nb[3];
            const int      ne0  = dst->ne[0];
            const int      ne1  = dst->ne[1];
            const int      r2   = ne12 / ne02;
            const int      r3   = ne13 / ne03;

            cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_kq_gen;
            cl_uint a = 0;
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &offset0));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne02));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb03));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne10));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne11));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb10));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb13));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &r3));

            const int     nth0   = 64;
            const int64_t n_wg_x = (ne01 + 3) / 4;   // N_ROWS_Q4GEN = 4
            size_t global_work_size[] = {(size_t)n_wg_x * nth0, (size_t)1, (size_t)ne12 * ne13};
            size_t local_work_size[]  = {(size_t)nth0, (size_t)1, 1};
            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
            return;
        }
    }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

    // Quant KV-cache read (fa=0 attention K/V): on-device dequant to f16 then
    // native f16 MUL_MAT. Triggered for non-contiguous src0 (the usual head-major
    // permuted K view when n_head_kv>1) AND for the contiguous case that occurs
    // when n_head_kv==1 (e.g. Gemma-4 E2B, GQA 8:1) — there the K view is dense so
    // !ggml_is_contiguous is false, but it still broadcasts over heads
    // (src1->ne[2] > src0->ne[2]) and must NOT fall into the generic weight GEMV
    // (which assumes no head broadcast and SIGSEGVs). Head broadcast (r2>1) is a
    // weight-free signal: model weights never broadcast over ne2.
    //
    // A q4_0 weight that set_tensor put in the bin (ILA) layout is excluded: the restore
    // below only knows the noshuffle transposed layout and would scramble it, and the
    // per-slice broadcast loop further down already serves a 2-D weight against a
    // batched activation (the GatedDeltaNet ssm_out case) with the bin GEMM.
    bool q4_0_bin_layout = false;
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    q4_0_bin_layout = src0t == GGML_TYPE_Q4_0 && src0->view_src == nullptr &&
                      ggml_is_contiguous(src0) && src0->ne[2] == 1 && src0->ne[3] == 1 &&
                      use_adreno_kernels(backend_ctx, src0) &&
                      !use_adreno_moe_kernels(backend_ctx, src0) &&
                      use_q4_0_bin_kernels(backend_ctx, src0);
#endif
    // Route views through dequant-to-f16 so layout checks and view_offs use the parent tensor.
    if ((src0t == GGML_TYPE_Q4_0 || src0t == GGML_TYPE_Q8_0) && !q4_0_bin_layout &&
        (!ggml_is_contiguous(src0) || src0->view_src != nullptr || src1->ne[2] > src0->ne[2])) {
        cl_mem f16_buf = ggml_cl_mul_mat_dequant_quant_to_f16(backend_ctx, src0, nullptr);

        ggml_tensor         fake_src0 = *src0;
        ggml_tensor_extra_cl fake_extra = {};
        fake_extra.data_device = f16_buf;
        fake_extra.offset      = 0;
        fake_extra.dequant_scratch = true;
        fake_src0.type     = GGML_TYPE_F16;
        fake_src0.extra    = &fake_extra;
        fake_src0.view_src = nullptr;
        fake_src0.view_offs = 0;
        fake_src0.nb[0] = sizeof(ggml_fp16_t);
        fake_src0.nb[1] = fake_src0.nb[0] * src0->ne[0];
        fake_src0.nb[2] = fake_src0.nb[1] * src0->ne[1];
        fake_src0.nb[3] = fake_src0.nb[2] * src0->ne[2];

        ggml_cl_mul_mat(backend, &fake_src0, src1, dst);

        // f16_buf is owned by backend_ctx->dequant_f16_pool and reused across decode
        // steps — do NOT release it here (it is freed at backend teardown).
        return;
    }

    // The kernels below read src1 as contiguous; a permuted src1 (the MLA absorbed
    // q and FA output) is copied first.
    if (src1t == GGML_TYPE_F32 && !ggml_is_contiguous(src1) &&
        (src0t == GGML_TYPE_Q4_1 || src0t == GGML_TYPE_Q5_0 || src0t == GGML_TYPE_Q5_1 ||
         src0t == GGML_TYPE_MXFP4 || src0t == GGML_TYPE_IQ4_NL || src0t == GGML_TYPE_Q4_K ||
         src0t == GGML_TYPE_Q5_K || src0t == GGML_TYPE_Q6_K || src0t == GGML_TYPE_Q4_0)) {
        ggml_tensor          fake_src1 = *src1;
        ggml_tensor_extra_cl fake_extra = {};
        cl_ulong nb[4];
        backend_ctx->prealloc_src1_cont.allocate(backend_ctx->context, ggml_nbytes(src1));
        ggml_cl_copy_to_contiguous(backend, src1, backend_ctx->prealloc_src1_cont.buffer,
            nb[0], nb[1], nb[2], nb[3]);
        fake_extra.data_device = backend_ctx->prealloc_src1_cont.buffer;
        fake_extra.offset      = 0;
        fake_src1.extra     = &fake_extra;
        fake_src1.view_src  = nullptr;
        fake_src1.view_offs = 0;
        for (int i = 0; i < 4; i++) {
            fake_src1.nb[i] = nb[i];
        }
        ggml_tensor d = *dst;
        d.src[1] = &fake_src1;
        ggml_cl_mul_mat(backend, src0, &fake_src1, &d);
        return;
    }

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset0 = extra0->offset + src0->view_offs;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

#ifdef GGML_OPENCL_SOA_Q
    // view->extra stays pre-SoA; cast to the SoA struct would SIGSEGV.
    // Follow view_src to reach the real SoA extra.
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_q1_0 * extra0_q1_0 = (ggml_tensor_extra_cl_q1_0 *)src0->extra;
    ggml_tensor_extra_cl_q4_0 * extra0_q4_0 = (ggml_tensor_extra_cl_q4_0 *)soa0_src->extra;
    ggml_tensor_extra_cl_q4_1 * extra0_q4_1 = (ggml_tensor_extra_cl_q4_1 *)soa0_src->extra;
    ggml_tensor_extra_cl_q5_0 * extra0_q5_0 = (ggml_tensor_extra_cl_q5_0 *)soa0_src->extra;
    ggml_tensor_extra_cl_q5_1 * extra0_q5_1 = (ggml_tensor_extra_cl_q5_1 *)soa0_src->extra;
    ggml_tensor_extra_cl_mxfp4 * extra0_mxfp4 = (ggml_tensor_extra_cl_mxfp4 *)soa0_src->extra;
    ggml_tensor_extra_cl_q8_0 * extra0_q8_0 = (ggml_tensor_extra_cl_q8_0 *)soa0_src->extra;
    ggml_tensor_extra_cl_iq4_nl * extra0_iq4_nl = (ggml_tensor_extra_cl_iq4_nl *)soa0_src->extra;
    ggml_tensor_extra_cl_q4_K * extra0_q4_K = (ggml_tensor_extra_cl_q4_K *)soa0_src->extra;
    ggml_tensor_extra_cl_q5_K * extra0_q5_K = (ggml_tensor_extra_cl_q5_K *)soa0_src->extra;
    ggml_tensor_extra_cl_q6_K * extra0_q6_K = (ggml_tensor_extra_cl_q6_K *)soa0_src->extra;
#endif

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);
    GGML_TENSOR_LOCALS(int,      ne,  dst,  ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb,  dst,  nb);

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    GGML_ASSERT(ne00 == ne10);

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    // The Adreno trans-weight quant GEMM/GEMV (and the generic mul_mm) compute a
    // single 2D matmul and ignore the src1 batch dims (ne12/ne13). For a broadcast
    // quant matmul -- one weight (ne02==ne03==1) applied to a batched activation,
    // e.g. the GatedDeltaNet ssm_out projection in chunked prefill where ne12 is the
    // number of chunks -- run each 2D batch slice on the GPU, reusing the weight.
    // Without this the kernels computed batch 0 and left the rest garbage, corrupting
    // batched prefill / perplexity on the Qwen3.5/3.6 hybrids. f16/f32 paths broadcast
    // correctly and are left untouched; decode (ne12==1) takes the fast path below.
    if ((ne12 > 1 || ne13 > 1) && ne02 == 1 && ne03 == 1 &&
        src0t != GGML_TYPE_F16 && src0t != GGML_TYPE_F32) {
        for (int i13 = 0; i13 < ne13; ++i13) {
            for (int i12 = 0; i12 < ne12; ++i12) {
                ggml_tensor s1 = *src1;
                s1.ne[2] = 1; s1.ne[3] = 1;
                s1.view_offs = src1->view_offs + (size_t)i12*nb12 + (size_t)i13*nb13;
                ggml_tensor d = *dst;
                d.ne[2] = 1; d.ne[3] = 1;
                d.view_offs = dst->view_offs + (size_t)i12*nb2 + (size_t)i13*nb3;
                ggml_cl_mul_mat(backend, src0, &s1, &d);
            }
        }
        return;
    }

#endif
    int nth0 = 32;
    int nth1 = 1;
    int nrows = 1;
    // The number of values produced by each subgroup
    int ndst = 4;
    // Output columns handled by one workgroup. 1 for every kernel that takes its
    // column from get_group_id(1); raised by the multi-column GEMV variants.
    int ncols_per_wg = 1;

    cl_kernel kernel;

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    // Adreno f16 attention GEMMs. Two disjoint paths share this block:
    //   - batched prefill KQ/KQV (ne1 >= 32), the view_offs-fixed kernels;
    //   - decode-only GQA-coalesced KQ through the texture cache (ne11 == 1).
    // They cannot both match: one requires ne1 >= 32, the other ne11 == 1.
    if (src0t == GGML_TYPE_F16 && src1t == GGML_TYPE_F32) {
        // Two tiling assumptions these kernels make but never enforced:
        //
        //   ne00 % TILESIZE_K(16): the K loop has no tail, so a K that does not
        //   divide folds 1-15 rows of whatever follows the operands into every
        //   output.
        //
        //   ne01 % TILESIZE_M(64): mm_store_c_N guards the n direction with its
        //   `mask` argument but nothing guards m -- the store walks all 64 rows
        //   of the tile at a stride of M. When M does not divide, the last tile
        //   does not run off the end of the buffer, it writes 64 - (M % 64)
        //   values ON TOP OF the next column, so the result is wrong and no
        //   amount of allocation slack helps. Reachable for any head size that
        //   is >= 64 and not a multiple of it (80, 96, 112) on the KQV side.
        //
        // Attention shapes in the graph satisfy both (head sizes are multiples
        // of 64 there and n_kv is padded to 256), which is why this has stayed
        // latent; declining keeps those shapes on the generic GEMM.
        //
        // The dequantized scratch copy of a q8_0/q4_0 K (non-FA prefill with
        // -ctk q8_0) is declined as well. It is contiguous [dk, n_kv, n_head_kv],
        // so it fails the KQ packed-layout check below and then satisfies the
        // KQV one (nb01 <= nb02, nb02 == nb01*ne01): a KQ served by the KQV
        // kernel, garbage for every ubatch of 32+ tokens. The generic GEMM is
        // what X1E already runs it on, correctly.
        const ggml_tensor_extra_cl * extra0_f16 = (const ggml_tensor_extra_cl *) src0->extra;
        if (!backend_ctx->fa_decompose_generic_gemm &&
            !(extra0_f16 != nullptr && extra0_f16->dequant_scratch) &&
            ne01 >= 64 && ne1 >= 32 && ne00 >= 16 &&
            (ne00 % 16) == 0 && (ne01 % 64) == 0 && (ne12 % ne02) == 0  &&
            // the kq/kqv kernels and their dispatch are 3D only: dim 3 is never indexed,
            // so a multi-stream batched attention op (ne03 > 1, several sequences in one
            // ubatch) would leave streams 1.. of dst unwritten while stream 0 computes
            ne03 == 1 && ne13 == 1 &&
            // These kernels are correct on every Adreno, but they are not faster on every
            // Adreno. Measured against the generic mul_mm path at prefill:
            //
            //   Adreno 740   +75% @pp512, +289% @pp2048   (the generic f16 mul_mm is
            //                                              pathological there: 94% of GPU time)
            //   Adreno 840   +2.6% .. +10%
            //   Adreno X2    +4% / +9% / +11% @pp512/2048/4096
            //   Adreno X1E   -2.8% / -8.5% / -18.4%       <-- loses, and worse with depth
            //
            // So decline them on X1E and let it keep the generic path. This is a carve-out
            // for one part, not a capability level: X1E sits between two generations that
            // both win, so there is no ordering of "capability" that expresses it.
            backend_ctx->adreno_gen != ADRENO_GPU_GEN::X1E &&
            // dst is wrapped with image1d_buffer, the size limit applies, also src0
            (ne0 * ne1 * dst->ne[2] * dst->nb[0] / 4 <= backend_ctx->image_max_buffer_size)) {
            // For KQ.
            //
            // Layout admission, mirroring the KQV arm below. The KQ kernel takes no
            // stride arguments for A or B: it derives them as K*D_A*2 and K*D_B*4,
            // i.e. it assumes both operands pack exactly D heads of K elements per
            // row. Every real KV-cache view and permuted-Q view does, but a view
            // that spans only part of a wider allocation does not, and the kernel
            // then walks the wrong rows -- silently, since there is nothing to
            // range-check. Require the packed layout instead of inferring it from
            // the stride ORDERING, which a wider parent satisfies just as well.
            const bool kq_packed_a = (nb01 == (cl_ulong)ne00 * ne02 * ggml_type_size(src0t)) &&
                                     (nb02 == (cl_ulong)ne00 * ggml_type_size(src0t));
            const bool kq_packed_b = (nb11 == (cl_ulong)ne10 * ne12 * ggml_type_size(src1t)) &&
                                     (nb12 == (cl_ulong)ne10 * ggml_type_size(src1t));
            //
            // ggml_is_permuted(src0) stood in for "K is head-major", but it is
            // only a proxy and it COLLAPSES at n_head_kv == 1: with a single
            // head there is no head stride to be out of order, so nb01 == nb02
            // and the view reports itself unpermuted (gemma-4 E2B). The packed
            // check above is the actual contract the kernel needs -- it pins
            // both strides exactly -- so require permutedness only where there
            // is more than one head for it to mean anything.
            //
            // Default on; GGML_OPENCL_KQ_NHEAD_KV1=0 restores the old proxy so
            // the two routings can be compared in one binary.
            static const char * kq_nhkv1_env = getenv("GGML_OPENCL_KQ_NHEAD_KV1");
            static const bool   kq_nhkv1_on  =
                (kq_nhkv1_env == nullptr || kq_nhkv1_env[0] != '0');
            if ((ggml_is_permuted(src0) || (ne02 == 1 && kq_nhkv1_on)) && ggml_is_permuted(src1) &&
                kq_packed_a && kq_packed_b &&
                ((nb01 * ne01 / 4)/4 <= backend_ctx->image_max_buffer_size) &&
                nb00 <= nb02 &&
                nb02 <= nb01 &&
                nb01 <= nb03 &&
                nb10 <= nb12 &&
                nb12 <= nb11 &&
                nb11 <= nb13) {
                if (ggml_cl_mul_mat_attn_coopmat(backend_ctx, src0, src1, dst)) {
                    return;
                }
                ggml_cl_mul_mat_kq_kqv_adreno(backend, src0, src1, dst, /*is_kq =*/ true);
                return;
            }
            // For KQV. The bespoke image KQV kernel addresses A (V) through the actual
            // nb01/nb02 strides, so a contiguous V (nb01 < nb02, e.g. Qwen3) is handled
            // identically to a permuted view -- gate on the KQV shape (nb01 <= nb02), not
            // on non-contiguity, so the contiguous case stops falling to the pathological
            // generic f16 mul_mm. Reaching this arm is what makes the op a KQV; the callee
            // is told so explicitly rather than re-deriving it from the same strides.
            //
            // Layout admission: the KQV kernel receives only nb01 and walks A with a
            // per-head stride of nb01*ne01, so only layouts where that walk is correct
            // may route: packed heads (nb02 == nb01*ne01, every transposed-V cache
            // view) or a single head (ne02 == 1, gemma -- whose degenerate view stride
            // nb02 == nb01 is also why the A span must be nb01*ne01*ne02, never
            // nb02*ne02).
            //
            // The kernel reads B as a fully packed [D_B,N,K] buffer, so a
            // non-contiguous src1 (gemma's permuted probs view feeding KQV) is packed
            // into scratch by the dispatch first -- a copy the generic l4_lm fallback
            // pays anyway. That routing is guarded by GGML_OPENCL_KQV_SRC1_COPY
            // (default on) so an A/B can restore the old "contiguous-src1 only"
            // routing in one binary. The KQ path (the sibling gate above) is NOT
            // affected: its kernel wants the raw physical buffer of the permuted Q
            // view, and the dispatch never repacks B for it.
            static const char * kqv_src1_copy_env = getenv("GGML_OPENCL_KQV_SRC1_COPY");
            static const bool   kqv_src1_copy_on  =
                (kqv_src1_copy_env == nullptr || kqv_src1_copy_env[0] != '0');
            // A plain 2D f16 weight also satisfies nb01 <= nb02 (gpt-oss attention projections,
            // gemma-4 per-layer input projection); it is not a KQV and the weight GEMMs below
            // serve it 3x faster. Setting GGML_OPENCL_KQV_WEIGHTS restores the old routing.
            static const bool kqv_weights_on = ggml_cl_env_flag("GGML_OPENCL_KQV_WEIGHTS");
            const bool src0_is_weight = src0->buffer != nullptr &&
                ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
            if (nb01 <= nb02 && (ggml_is_contiguous(src1) || kqv_src1_copy_on) &&
                (kqv_weights_on || !src0_is_weight) &&
                (ne02 == 1 || nb02 == nb01 * ne01) &&
                ((nb01 * ne01 * ne02 / 4)/4 <= backend_ctx->image_max_buffer_size)) {
                // the coopmat GEMM is validated on the upstream KQV layout: transposed V, packed probs
                if (!ggml_is_contiguous(src0) && ggml_is_contiguous(src1) &&
                    ggml_cl_mul_mat_attn_coopmat(backend_ctx, src0, src1, dst)) {
                    return;
                }
                ggml_cl_mul_mat_kq_kqv_adreno(backend, src0, src1, dst, /*is_kq =*/ false);
                return;
            }
        }

        // Decode-only GQA-coalesced KQ via image1d_buffer_t (texture cache) for the
        // r2=8 GQA shapes: DK=256 (Qwen3.6/Next) and DK=128 (Qwen3-30B-A3B). Reads
        // K once per K-head and fans 8 Q-heads; the texture-cache K read is a
        // separate BW lane from L1 (a plain-buffer coalesce lost -9% at DK=256).
        // Dispatched ONLY at ne11==1 decode, so it cannot collide with the prefill
        // dispatch above. Default-on; opt out per shape with
        // GGML_OPENCL_MM_KQ_GQA_DK256_IMG=0 / GGML_OPENCL_MM_KQ_GQA_DK128_IMG=0.
        // Qwen3.6 tg128 fa=0 +49% @16k (with KQV); Qwen3-30B-A3B DK=128 +244% @16k.
        static const char * mm_kq_dk256_env = getenv("GGML_OPENCL_MM_KQ_GQA_DK256_IMG");
        static const bool mm_kq_dk256_on = (mm_kq_dk256_env == nullptr || mm_kq_dk256_env[0] != '0');
        static const char * mm_kq_dk128_env = getenv("GGML_OPENCL_MM_KQ_GQA_DK128_IMG");
        static const bool mm_kq_dk128_on = (mm_kq_dk128_env == nullptr || mm_kq_dk128_env[0] != '0');
        cl_kernel kq_img_kernel = nullptr;
        if (ne11 == 1 && ne01 >= 64 && (ne01 % 16) == 0 &&
            backend_ctx->adreno_gen != ADRENO_GPU_GEN::A6X && // wrong results on the 650
            (ne12 % ne02) == 0 && (ne12 / ne02) == 8 && (ne13 / ne03) == 1) {
            if (ne00 == 256 && mm_kq_dk256_on) {
                kq_img_kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa_r8_dk256_img;
            } else if (ne00 == 128 && mm_kq_dk128_on) {
                kq_img_kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa4_img;
            }
        }
        // The row-split kernel takes n_it 8-row groups per workgroup, sized so the grid
        // stays near 192 workgroups (16 per CU on the 850) at any KV length.
        int64_t kq_rows_per_wg = 16;
        int     kq_rs_n_it     = 0;
        if (kq_img_kernel != nullptr &&
            kq_img_kernel == backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa4_img &&
            backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa8_rs_img != nullptr) {
            const int64_t wg_per_head = std::max<int64_t>(1, 192 / (ne02 * ne13));
            kq_rs_n_it     = (int)CEIL_DIV(CEIL_DIV(ne01, 8), wg_per_head);
            kq_rows_per_wg = 8 * (int64_t)kq_rs_n_it;
            kq_img_kernel  = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa8_rs_img;
        }
        if (kq_img_kernel != nullptr) {
            const size_t nb00_bytes = sizeof(uint16_t);
            const size_t k_bytes_span =
                (size_t)(ne01 > 0 ? ne01 - 1 : 0) * (size_t)nb01 +
                (size_t)(ne02 > 0 ? ne02 - 1 : 0) * (size_t)nb02 +
                (size_t)(ne03 > 0 ? ne03 - 1 : 0) * (size_t)nb03 +
                (size_t)ne00 * nb00_bytes;
            const size_t k_bytes = (k_bytes_span + 15) & ~(size_t)15;
            const size_t k_pixels = k_bytes >> 4;
            if (k_pixels > 0 && k_pixels <= backend_ctx->image_max_buffer_size) {
                cl_kernel kernel = kq_img_kernel;
                cl_mem K_img = ggml_cl_img_pool_get_or_create(
                    backend_ctx, backend_ctx->kq_img_pool,
                    extra0->data_device, offset0, k_bytes, CL_FLOAT);
                if (K_img != nullptr) {
                    cl_uint k_arg = 0;
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),   &K_img));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),   &extra1->data_device));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &offset1));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),   &extrad->data_device));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &offsetd));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne00));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne01));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne02));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb01));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb02));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb03));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne10));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne11));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne12));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb10));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb11));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb12));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb13));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne0));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne1));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &r2));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &r3));

                    if (kq_rs_n_it > 0) {
                        CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int), &kq_rs_n_it));
                    }

                    const int nth0_d = 64;
                    const int64_t n_wg_x = CEIL_DIV(ne01, kq_rows_per_wg);
                    size_t global_work_size[] = {(size_t)n_wg_x * nth0_d, (size_t)1, (size_t)ne02 * ne13};
                    size_t local_work_size[]  = {(size_t)nth0_d, (size_t)1, 1};
                    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
                    return;
                }
            }
        }
    }
    // Remaining opt-in decode KQ image specializations (r2=4, and the DK=256/r2=2
    // Gemma-3 shape). The batched-prefill KQ/KQV dispatch that used to head this block
    // is gone: it lived behind GGML_OPENCL_KQKV_KERNEL because those kernels were
    // believed to miscompute batched prefill. They do not -- the dispatch had simply
    // dropped src0->view_offs, so it always read KV stream 0. That is fixed above, and
    // the fixed kernels now run by default, so the opt-in duplicate would only be a
    // second, worse copy of the same dispatch.
    if (src0t == GGML_TYPE_F16 && src1t == GGML_TYPE_F32) {
        // Decode-time GQA-coalesced KQ via image1d_buffer_t (texture cache).
        // Same shape gate as _x8_gqa4 (DK=128, r2=8, r3=1, ne01%16==0, ne11=1)
        // plus enough K-cache bytes (must fit image_max_buffer_size in pixels).
        // Opt-in via GGML_OPENCL_MM_KQ_GQA_IMG=1.
        // r2=4 variant: GGML_OPENCL_MM_KQ_GQA_R4_IMG=1 enables the r2=4
        // specialization (Llama-3.x / Qwen3-4B/8B / etc.).
        // Default ON; set the env var to "0" to disable as a kill-switch.
        // All test-backend-ops MUL_MAT type_a=f16 cases pass with these gates
        // enabled. Promoted to default after validation on Qwen3-30B-A3B,
        // Qwen3.6-35B-A3B, Qwen3-4B, Qwen3-8B, Llama-3-8B.
        static const char * mm_kq_gqa_img_env = getenv("GGML_OPENCL_MM_KQ_GQA_IMG");
        static const bool mm_kq_gqa_img_on = (mm_kq_gqa_img_env == nullptr || mm_kq_gqa_img_env[0] != '0');
        static const char * mm_kq_gqa_r4_img_env = getenv("GGML_OPENCL_MM_KQ_GQA_R4_IMG");
        static const bool mm_kq_gqa_r4_img_on = (mm_kq_gqa_r4_img_env == nullptr || mm_kq_gqa_r4_img_env[0] != '0');
        const bool img_r4_gate =
            mm_kq_gqa_r4_img_on &&
            backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa_r4_img != nullptr &&
            ne11 == 1 && ne01 >= 64 && (ne01 % 16) == 0 && ne00 == 128 &&
            (ne12 % ne02) == 0 && (ne12 / ne02) == 4 && (ne13 / ne03) == 1;
        if (mm_kq_gqa_img_on &&
            backend_ctx->adreno_gen != ADRENO_GPU_GEN::A6X && // wrong results on the 650
            backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa4_img != nullptr &&
            ne11 == 1 && ne01 >= 64 && (ne01 % 16) == 0 && ne00 == 128 &&
            (ne12 % ne02) == 0 && (ne12 / ne02) == 8 && (ne13 / ne03) == 1) {
            // K cache byte-span the image must cover. The K view at decode
            // KQ is often PERMUTED on Adreno (nb01 > nb02 — head-major), so
            // compute the actual byte-span generically: max byte touched =
            // (ne01-1)*nb01 + (ne02-1)*nb02 + (ne03-1)*nb03 + ne00*sizeof(half).
            // Image pixel = 16 bytes (CL_RGBA, CL_FLOAT — mirrors prefill kq).
            const size_t nb00_bytes = sizeof(uint16_t);
            const size_t k_bytes_span =
                (size_t)(ne01 > 0 ? ne01 - 1 : 0) * (size_t)nb01 +
                (size_t)(ne02 > 0 ? ne02 - 1 : 0) * (size_t)nb02 +
                (size_t)(ne03 > 0 ? ne03 - 1 : 0) * (size_t)nb03 +
                (size_t)ne00 * nb00_bytes;
            // Round up to a multiple of 16 (pixel size) so image_width covers it.
            const size_t k_bytes = (k_bytes_span + 15) & ~(size_t)15;
            const size_t k_pixels = k_bytes >> 4;
            if (k_pixels > 0 && k_pixels <= backend_ctx->image_max_buffer_size) {
                cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa4_img;
                // Persistent pool: reuse the same image1d_buffer across decode
                // steps for the same (parent buffer, offset) view.
                cl_mem K_img = ggml_cl_img_pool_get_or_create(
                    backend_ctx, backend_ctx->kq_img_pool,
                    extra0->data_device, offset0, k_bytes, CL_FLOAT);
                if (K_img != nullptr) {
                    cl_uint k_arg = 0;
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),   &K_img));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),   &extra1->data_device));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &offset1));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),   &extrad->data_device));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &offsetd));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne00));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne01));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne02));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb01));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb02));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb03));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne10));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne11));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne12));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb10));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb11));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb12));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb13));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne0));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne1));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &r2));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &r3));

                    const int nth0_d = 64;
                    const int64_t n_wg_x = ne01 / 16;
                    size_t global_work_size[] = {(size_t)n_wg_x * nth0_d, (size_t)1, (size_t)ne02 * ne13};
                    size_t local_work_size[]  = {(size_t)nth0_d, (size_t)1, 1};
                    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
                    return;
                }
                // Fall through on pool creation failure (rare; image_max etc).
            }
        }

        // r2=4 specialization: Llama-3.x / Qwen3-4B/8B / etc.
        // Uses the same pool (kq_img_pool) as the r2=8 path; different kernel.
        if (img_r4_gate) {
            const size_t nb00_bytes = sizeof(uint16_t);
            const size_t k_bytes_span =
                (size_t)(ne01 > 0 ? ne01 - 1 : 0) * (size_t)nb01 +
                (size_t)(ne02 > 0 ? ne02 - 1 : 0) * (size_t)nb02 +
                (size_t)(ne03 > 0 ? ne03 - 1 : 0) * (size_t)nb03 +
                (size_t)ne00 * nb00_bytes;
            const size_t k_bytes = (k_bytes_span + 15) & ~(size_t)15;
            const size_t k_pixels = k_bytes >> 4;
            if (k_pixels > 0 && k_pixels <= backend_ctx->image_max_buffer_size) {
                cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa_r4_img;
                cl_mem K_img = ggml_cl_img_pool_get_or_create(
                    backend_ctx, backend_ctx->kq_img_pool,
                    extra0->data_device, offset0, k_bytes, CL_FLOAT);
                if (K_img != nullptr) {
                    cl_uint k_arg = 0;
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),   &K_img));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),   &extra1->data_device));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &offset1));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),   &extrad->data_device));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &offsetd));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne00));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne01));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne02));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb01));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb02));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb03));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne10));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne11));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne12));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb10));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb11));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb12));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb13));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne0));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne1));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &r2));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &r3));

                    const int nth0_d = 64;
                    const int64_t n_wg_x = ne01 / 16;
                    size_t global_work_size[] = {(size_t)n_wg_x * nth0_d, (size_t)1, (size_t)ne02 * ne13};
                    size_t local_work_size[]  = {(size_t)nth0_d, (size_t)1, 1};
                    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
                    return;
                }
            }
        }

        // DK=256, r2=2 specialization (Gemma-3-4B: n_head=8, n_head_kv=4, head_dim=256).
        // Opt-in via GGML_OPENCL_MM_KQ_GQA_R2_DK256_IMG=1. NOTE: measured NEUTRAL on
        // Gemma-3-4B (tg64 @4k/16k 31.86/27.29 vs 32.32/27.10 off, within noise) --
        // r2=2 is only 2x K-reuse and Gemma is SWA + small (dispatch-bound), so the
        // KQ coalesce that won +106% on Qwen3-30B-A3B (r2=8, all-global) does nothing
        // here. Kept opt-in; do not promote without a win on a larger r2=2/DK256 model.
        static const char * mm_kq_r2_dk256_env = getenv("GGML_OPENCL_MM_KQ_GQA_R2_DK256_IMG");
        static const bool mm_kq_r2_dk256_on = (mm_kq_r2_dk256_env != nullptr && mm_kq_r2_dk256_env[0] != '0');
        if (mm_kq_r2_dk256_on &&
            backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa_r2_dk256_img != nullptr &&
            ne11 == 1 && ne01 >= 64 && (ne01 % 16) == 0 && ne00 == 256 &&
            (ne12 % ne02) == 0 && (ne12 / ne02) == 2 && (ne13 / ne03) == 1) {
            const size_t nb00_bytes = sizeof(uint16_t);
            const size_t k_bytes_span =
                (size_t)(ne01 > 0 ? ne01 - 1 : 0) * (size_t)nb01 +
                (size_t)(ne02 > 0 ? ne02 - 1 : 0) * (size_t)nb02 +
                (size_t)(ne03 > 0 ? ne03 - 1 : 0) * (size_t)nb03 +
                (size_t)ne00 * nb00_bytes;
            const size_t k_bytes = (k_bytes_span + 15) & ~(size_t)15;
            const size_t k_pixels = k_bytes >> 4;
            if (k_pixels > 0 && k_pixels <= backend_ctx->image_max_buffer_size) {
                cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa_r2_dk256_img;
                cl_mem K_img = ggml_cl_img_pool_get_or_create(
                    backend_ctx, backend_ctx->kq_img_pool,
                    extra0->data_device, offset0, k_bytes, CL_FLOAT);
                if (K_img != nullptr) {
                    cl_uint k_arg = 0;
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),   &K_img));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),   &extra1->data_device));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &offset1));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),   &extrad->data_device));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &offsetd));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne00));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne01));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne02));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb01));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb02));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb03));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne10));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne11));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne12));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb10));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb11));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb12));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb13));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne0));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne1));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &r2));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &r3));

                    const int nth0_d = 64;
                    const int64_t n_wg_x = ne01 / 16;
                    size_t global_work_size[] = {(size_t)n_wg_x * nth0_d, (size_t)1, (size_t)ne02 * ne13};
                    size_t local_work_size[]  = {(size_t)nth0_d, (size_t)1, 1};
                    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
                    return;
                }
            }
        }

        // DK=512, r2=8 specialization for the Gemma-4 global-attention layers
        // (gemma-4-26B-A4B: the 1-in-6 full-attention layers, n_head=16/kv=2,
        // head_dim=512). Opt-in via GGML_OPENCL_MM_KQ_GQA_R8_DK512_IMG=1. NOTE:
        // measured NEUTRAL on gemma-4-26B-A4B (tg64 @4k/16k 21.61/14.74 on vs
        // 21.54/14.98 off). Even though these layers are r2=8 and the only ones
        // whose K grows with context, they're just 1-in-6, KQ is a small slice of
        // the MoE/projection-dominated decode, and only KQ (not KQV/DV=512) is
        // coalesced -- so the Qwen3-30B KQ win doesn't transfer. Kept opt-in.
        static const char * mm_kq_r8_dk512_env = getenv("GGML_OPENCL_MM_KQ_GQA_R8_DK512_IMG");
        static const bool mm_kq_r8_dk512_on = (mm_kq_r8_dk512_env != nullptr && mm_kq_r8_dk512_env[0] != '0');
        if (mm_kq_r8_dk512_on &&
            backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa_r8_dk512_img != nullptr &&
            ne11 == 1 && ne01 >= 64 && (ne01 % 16) == 0 && ne00 == 512 &&
            (ne12 % ne02) == 0 && (ne12 / ne02) == 8 && (ne13 / ne03) == 1) {
            const size_t nb00_bytes = sizeof(uint16_t);
            const size_t k_bytes_span =
                (size_t)(ne01 > 0 ? ne01 - 1 : 0) * (size_t)nb01 +
                (size_t)(ne02 > 0 ? ne02 - 1 : 0) * (size_t)nb02 +
                (size_t)(ne03 > 0 ? ne03 - 1 : 0) * (size_t)nb03 +
                (size_t)ne00 * nb00_bytes;
            const size_t k_bytes = (k_bytes_span + 15) & ~(size_t)15;
            const size_t k_pixels = k_bytes >> 4;
            if (k_pixels > 0 && k_pixels <= backend_ctx->image_max_buffer_size) {
                cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa_r8_dk512_img;
                cl_mem K_img = ggml_cl_img_pool_get_or_create(
                    backend_ctx, backend_ctx->kq_img_pool,
                    extra0->data_device, offset0, k_bytes, CL_FLOAT);
                if (K_img != nullptr) {
                    cl_uint k_arg = 0;
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),   &K_img));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),   &extra1->data_device));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &offset1));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),   &extrad->data_device));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &offsetd));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne00));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne01));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne02));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb01));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb02));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb03));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne10));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne11));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne12));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb10));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb11));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb12));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb13));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne0));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne1));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &r2));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &r3));

                    const int nth0_d = 64;
                    const int64_t n_wg_x = ne01 / 16;
                    size_t global_work_size[] = {(size_t)n_wg_x * nth0_d, (size_t)1, (size_t)ne02 * ne13};
                    size_t local_work_size[]  = {(size_t)nth0_d, (size_t)1, 1};
                    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
                    return;
                }
            }
        }

        // Decode-time GQA-coalesced KQV via image1d_buffer_t (texture cache).
        // Companion to KQ image dispatch above. Gate matches _y8_gqa:
        //   src0=V (ne00=n_kv, ne01=DV=128, ne02=n_head_kv), src1=softmax(KQ).
        //   r2 = ne12/ne02 = 8 for Qwen3-30B-A3B family.
        // Same generic k_bytes formula handles V's transposed (n_kv-fast) layout.
        // Opt-in via GGML_OPENCL_MM_KQV_GQA_IMG=1.
        static const char * mm_kqv_gqa_img_env = getenv("GGML_OPENCL_MM_KQV_GQA_IMG");
        static const bool mm_kqv_gqa_img_on = (mm_kqv_gqa_img_env != nullptr && mm_kqv_gqa_img_env[0] != '0');
        if (mm_kqv_gqa_img_on &&
            backend_ctx->adreno_gen != ADRENO_GPU_GEN::A7X && // wrong results on the 740, as _y8_gqa
            backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_y8_gqa_img != nullptr &&
            ne11 == 1 && ne01 == 128 &&
            (ne12 % ne02) == 0 && (ne12 / ne02) == 8 && (ne13 / ne03) == 1) {
            const size_t nb00_bytes = sizeof(uint16_t);
            const size_t v_bytes_span =
                (size_t)(ne01 > 0 ? ne01 - 1 : 0) * (size_t)nb01 +
                (size_t)(ne02 > 0 ? ne02 - 1 : 0) * (size_t)nb02 +
                (size_t)(ne03 > 0 ? ne03 - 1 : 0) * (size_t)nb03 +
                (size_t)ne00 * nb00_bytes;
            // CL_RGBA/CL_HALF_FLOAT: 8-byte pixels (= 1 half4). Same per-iter
            // access pattern as _y8_gqa, kept register-equivalent.
            const size_t v_bytes = (v_bytes_span + 7) & ~(size_t)7;
            const size_t v_pixels = v_bytes >> 3;
            if (v_pixels > 0 && v_pixels <= backend_ctx->image_max_buffer_size) {
                cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_y8_gqa_img;
                cl_mem V_img = ggml_cl_img_pool_get_or_create(
                    backend_ctx, backend_ctx->kqv_img_pool,
                    extra0->data_device, offset0, v_bytes, CL_HALF_FLOAT);
                if (V_img != nullptr) {
                    cl_uint k_arg = 0;
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),   &V_img));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),   &extra1->data_device));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &offset1));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),   &extrad->data_device));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &offsetd));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne00));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne01));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne02));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb01));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb02));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb03));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne10));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne11));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne12));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb10));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb11));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb12));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb13));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne0));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne1));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &r2));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &r3));

                    const int nth0_d = 64;
                    const int64_t n_wg_x = ne01 / 8;
                    size_t global_work_size[] = {(size_t)n_wg_x * nth0_d, (size_t)1, (size_t)ne02 * ne13};
                    size_t local_work_size[]  = {(size_t)nth0_d, (size_t)1, 1};
                    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
                    return;
                }
            }
        }
    }

    if (ne01 && ne1 && use_adreno_kernels(backend_ctx, src0)) {
        // NOTE: Kernels using image1d_buffer_t (e.g., src0_q) would normally require
        // a limit check, but q4_0 / q4_1 tensors are very unlikely to exceed that
        // limit, so the check is omitted.

        // q2_0 x fp32, ne1 1..31 (ne1 >= 32 takes the tiled GEMM, which reads the same layout)
        if (src0t == GGML_TYPE_Q2_0 && src1t == GGML_TYPE_F32 && ne11 < 32 &&
            ggml_is_contiguous(src1) && src1->ne[2] == 1 && src1->ne[3] == 1 && src1->view_offs == 0 &&
            ggml_cl_q2_0_is_trans(backend_ctx, src0)) {
                ggml_cl_mul_mat_q2_0_f32_adreno(backend, src0, src1, dst);
                return;
        }

        // q1_0 x fp32
        if (src0t == GGML_TYPE_Q1_0 && src1t == GGML_TYPE_F32 &&
            enable_adreno_trans_weight(backend_ctx, src0)) {
                ggml_cl_mul_mat_q1_0_f32_adreno(backend, src0, src1, dst);
                return;
        }

        // q4_0 x fp32
        if(src0t == GGML_TYPE_Q4_0 && src1t == GGML_TYPE_F32) {
            ggml_cl_mul_mat_q4_0_f32_adreno(backend, src0, src1, dst);
            return;
        }

        // q4_1 x fp32
        if (src0t == GGML_TYPE_Q4_1 && src1t == GGML_TYPE_F32) {
            ggml_cl_mul_mat_q4_1_f32_adreno(backend, src0, src1, dst);
            return;
        }

        // q5_0 x fp32
        if (src0t == GGML_TYPE_Q5_0 && src1t == GGML_TYPE_F32) {
            ggml_cl_mul_mat_q5_0_f32_adreno(backend, src0, src1, dst);
            return;
        }

        // q5_1 x fp32
        if (src0t == GGML_TYPE_Q5_1 && src1t == GGML_TYPE_F32) {
            ggml_cl_mul_mat_q5_1_f32_adreno(backend, src0, src1, dst);
            return;
        }

        // iq4_nl x fp32
        if (src0t == GGML_TYPE_IQ4_NL && src1t == GGML_TYPE_F32) {
            ggml_cl_mul_mat_iq4_nl_f32_adreno(backend, src0, src1, dst);
            return;
        }

        // q8_0 x fp32
        if (src0t == GGML_TYPE_Q8_0 && src1t == GGML_TYPE_F32 &&
            enable_adreno_trans_weight(backend_ctx, src0)) {
                ggml_cl_mul_mat_q8_0_f32_adreno(backend, src0, src1, dst);
                return;
        }

        // q4_k x fp32
        if (src0t == GGML_TYPE_Q4_K && src1t == GGML_TYPE_F32 && !use_flat_gemv_for_large_m_q4_K(backend_ctx, src0)) {
            ggml_cl_mul_mat_q4_K_f32_adreno(backend, src0, src1, dst);
            return;
        }

        // q6_K x fp32
        if (src0t == GGML_TYPE_Q6_K && src1t == GGML_TYPE_F32 && !use_flat_gemv_for_large_m_q6_K(backend_ctx, src0)) {
            ggml_cl_mul_mat_q6_K_f32_adreno(backend, src0, src1, dst);
            return;
        }

        // q6_K x fp32 in the flat layout at the verify width: the lm_head of a batched
        // speculative verify. Everything else flat stays on the GEMV pair below.
        if (src0t == GGML_TYPE_Q6_K && src1t == GGML_TYPE_F32 &&
            ne02 == 1 && ne12 == 1 && ne13 == 1 && ggml_is_contiguous(src1) &&
            ggml_cl_q6k_fcok8_dp4a_on(backend_ctx, ne1, ne01, ne00) &&
            ggml_cl_cok_have_q6k_fcok8(backend_ctx)) {
            ggml_cl_mul_mat_q6_K_f32_flat_cok8(backend, src0, src1, dst);
            return;
        }

        // q5_K x fp32
        if (src0t == GGML_TYPE_Q5_K && src1t == GGML_TYPE_F32 &&
            enable_adreno_trans_weight_q5_K(backend_ctx, src0)) {
            ggml_cl_mul_mat_q5_K_f32_adreno(backend, src0, src1, dst);
            return;
        }
    } // if (ne01 && ne1)
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

    // GEMM using local memory
    // Current BK = 16, so ne00 % 16 == 0
    // The A7X (E031.41) compiler executes kernel_mul_mm_f32_f32_l4_lm at ~5.6 GFLOPS --
    // ~10x below the same silicon's f16/q4_K kernels (57-113 GFLOPS) and ~75x below the
    // A8X on the identical dispatch (98 vs 1.3 ms; register footprint 488 vs 304 B/WI).
    // gemma-4's per-layer LAUREL pair (inp_gate [2560x256] + proj [256x2560], kept F32 by
    // the quantizer) lands exactly there and eats 65% of E4B prefill GPU time on the 740.
    // Bypass the tiled path for batched f32 on the A7X and fall through to the legacy
    // f32 kernel below; the small-N mc GEMV (ne11 <= 8) is healthy there and keeps its
    // route. Weights stay resident on the GPU, so decode placement is untouched (a
    // supports_op decline measured +48% prefill but -37% decode from per-layer CPU
    // round-trips). Override with GGML_OPENCL_A7X_F32_LM_BYPASS=0.
    static const char * a7x_f32lm_env    = getenv("GGML_OPENCL_A7X_F32_LM_BYPASS");
    static const bool   a7x_f32lm_bypass = (a7x_f32lm_env == nullptr || a7x_f32lm_env[0] != '0');
    // Small f32 matrices (block rotations) past the small-N GEMVs below (ne11 9..16) waste most
    // of the 64-column tile; take the GEMV path instead (#31577). X2E uses the legacy f32 GEMV,
    // A8X the 2-row one. GGML_OPENCL_F32_SMALL_MV=0 opts out.
    static const bool f32_small_mv_env = !ggml_cl_env_flag_zero("GGML_OPENCL_F32_SMALL_MV");
    const bool f32_use_mv = f32_small_mv_env &&
                            (backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E ||
                             (backend_ctx->mul_mat.kernel_mul_mv_f32_f32_r2 != nullptr && ne00 <= 512)) &&
                            src0t == GGML_TYPE_F32 && src1t == GGML_TYPE_F32 &&
                            ne00 >= 256 && ne00 <= 1024 && ne00 % 16 == 0 && ne01 <= 512 && ne11 > 8 && ne11 <= 16 &&
                            ne02 == 1 && ne12 == 1 && ne13 == 1 &&
                            ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && (offset0 | offset1) % 16 == 0;
    if (src1t == GGML_TYPE_F32 &&
        ne00 % 16 == 0 &&
        ne11 > 1 && !f32_use_mv &&
        !(a7x_f32lm_bypass && src0t == GGML_TYPE_F32 && ne11 > 8 &&
          backend_ctx->adreno_gen == ADRENO_GPU_GEN::A7X)) {
        switch(src0t) {
            case GGML_TYPE_F32: {
                // Small-N f32 GEMV for the spec/MTP verify batch: the tiled GEMM
                // below always computes a full 64x64 tile, so at ne11=3 with a
                // skinny f32 weight (GDN ssm_alpha/ssm_beta, M=32) it launches one
                // under-occupied WG at ~2.3% tile utilization. Route to a per-output
                // (m,n) GEMV (64-thread WG, K-split + __local reduce) instead.
                // 2D contiguous, small N + skinny M only. Default on.
                //
                // The MoE router (ffn_moe_logits = mul_mat of the F32 ffn_gate_inp)
                // lands here on every MoE layer, and the tiled GEMM below computes a
                // full 64x64 tile for a <=128-wide output: at ne11=4 that is a
                // 256x1x1 launch, i.e. 1-2 workgroups on a 16-CU part, ~3-6% tile
                // utilisation. Routing it to the per-output GEMV takes the launch to
                // 64x512x1 and cuts the router's GPU time ~90%.
                //
                // Measured (granite-3b-a800m Q4_K_M, -p 2/4/8, interleaved arms):
                //   X2-90  +36.1/+28.9/+25.3%   740 (A7X) +38.7/+34.0/+30.5%
                //   840    +23.4/+20.9/+14.0%   (840 quoted as medians: its ON arm
                //                                collapses under thermal load)
                // Also +8.9..19.4% on multi-slot serving (-np 2..8, no speculation)
                // and +17.0% on gemma-4-26B-A4B MTP, output byte-identical.
                //
                // The Adreno 850 (E17 compiler) was once excluded as unmeasurable; in
                // performance mode it measures cleanly, and gemma-4's per-layer
                // inp_gate (2560 x 256, F32) at verify widths took 16% of an E4B MTP
                // run's GPU time on the tiled GEMM there (422 us per call).
                //
                // GGML_OPENCL_F32_MC=0 forces off.
                static const int f32_mc_env = []{
                    static const char * const e = std::getenv("GGML_OPENCL_F32_MC");
                    return e ? atoi(e) : -1;
                }();
                const bool f32_mc = (f32_mc_env >= 0) ? (f32_mc_env != 0) : true;
                // Row-shared variant (kernel_gemv_f32_f32_mcr): reads each weight row once for
                // all N columns and takes any M, so gemma-4's per-layer proj (2560 x 256) leaves
                // the tiled GEMM too. On by default on the X2-90, the A8X and the X1E (see ggml_cl_mcr_default_on);
                // GGML_OPENCL_F32_MCR=0/1 forces it.
                static const bool f32_mcr = ggml_cl_env_int("GGML_OPENCL_F32_MCR",
                    ggml_cl_mcr_default_on(backend_ctx) ? 1 : 0) != 0;
                if (f32_mc && f32_mcr && backend_ctx->mul_mat.kernel_gemv_f32_f32_mcr != nullptr &&
                    ne11 >= 2 && ne11 <= 8 && (ne00 % 4 == 0) && ggml_cl_mcr_wide_enough(ne00, ne01) &&
                    ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
                    ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
                    offset0 % 16 == 0 && offset1 % 16 == 0) {
                    cl_kernel kr = backend_ctx->mul_mat.kernel_gemv_f32_f32_mcr;
                    int lpr_log2 = ggml_cl_mcr_lpr_log2(ne00);
                    const int rows_per_wg = 64 >> lpr_log2;
                    int stride_a = ne00, stride_b = ne00, stride_d = ne01;
                    CL_CHECK(clSetKernelArg(kr,  0, sizeof(cl_mem),   &extra0->data_device));
                    CL_CHECK(clSetKernelArg(kr,  1, sizeof(cl_ulong), &offset0));
                    CL_CHECK(clSetKernelArg(kr,  2, sizeof(cl_mem),   &extra1->data_device));
                    CL_CHECK(clSetKernelArg(kr,  3, sizeof(cl_ulong), &offset1));
                    CL_CHECK(clSetKernelArg(kr,  4, sizeof(cl_mem),   &extrad->data_device));
                    CL_CHECK(clSetKernelArg(kr,  5, sizeof(cl_ulong), &offsetd));
                    CL_CHECK(clSetKernelArg(kr,  6, sizeof(int),      &ne00));
                    CL_CHECK(clSetKernelArg(kr,  7, sizeof(int),      &ne01));
                    CL_CHECK(clSetKernelArg(kr,  8, sizeof(int),      &ne11));
                    CL_CHECK(clSetKernelArg(kr,  9, sizeof(int),      &stride_a));
                    CL_CHECK(clSetKernelArg(kr, 10, sizeof(int),      &stride_b));
                    CL_CHECK(clSetKernelArg(kr, 11, sizeof(int),      &stride_d));
                    CL_CHECK(clSetKernelArg(kr, 12, sizeof(int),      &lpr_log2));
                    size_t gws[3] = {(size_t)CEIL_DIV(ne01, rows_per_wg) * 64, 1, 1};
                    size_t lws[3] = {64, 1, 1};
                    backend_ctx->enqueue_ndrange_kernel(kr, 3, gws, lws, dst);
                    return;
                }
                // A 1-4 row output at any batch width (Qwen4-Turbo's shared_expert_gate, [2048] x
                // [2048, n_tokens]) wastes 60+ of the tiled GEMM's 64 rows and its grid is only
                // ceil(N/64) workgroups; one workgroup per output gives ne01*ne11 of them.
                const bool f32_skinny = ne01 <= 4 && ne11 > 8;
                if (f32_mc && ((ne11 >= 2 && ne11 <= 8 && ne01 <= 512) || f32_skinny) && (ne00 % 4 == 0) &&
                    ne02 == 1 && ne12 == 1 && ne13 == 1 &&
                    ggml_is_contiguous(src0) && ggml_is_contiguous(src1)) {
                    cl_kernel kmc = backend_ctx->mul_mat.kernel_gemv_f32_f32_mc;
                    int stride_a = ne00, stride_b = ne00, stride_d = ne01;
                    CL_CHECK(clSetKernelArg(kmc,  0, sizeof(cl_mem),   &extra0->data_device));
                    CL_CHECK(clSetKernelArg(kmc,  1, sizeof(cl_ulong), &offset0));
                    CL_CHECK(clSetKernelArg(kmc,  2, sizeof(cl_mem),   &extra1->data_device));
                    CL_CHECK(clSetKernelArg(kmc,  3, sizeof(cl_ulong), &offset1));
                    CL_CHECK(clSetKernelArg(kmc,  4, sizeof(cl_mem),   &extrad->data_device));
                    CL_CHECK(clSetKernelArg(kmc,  5, sizeof(cl_ulong), &offsetd));
                    CL_CHECK(clSetKernelArg(kmc,  6, sizeof(int),      &ne00));
                    CL_CHECK(clSetKernelArg(kmc,  7, sizeof(int),      &ne01));
                    CL_CHECK(clSetKernelArg(kmc,  8, sizeof(int),      &ne11));
                    CL_CHECK(clSetKernelArg(kmc,  9, sizeof(int),      &stride_a));
                    CL_CHECK(clSetKernelArg(kmc, 10, sizeof(int),      &stride_b));
                    CL_CHECK(clSetKernelArg(kmc, 11, sizeof(int),      &stride_d));
                    size_t gws[3] = {64, (size_t)ne01 * (size_t)ne11, 1};
                    size_t lws[3] = {64, 1, 1};
                    backend_ctx->enqueue_ndrange_kernel(kmc, 3, gws, lws, dst);
                    return;
                }
                kernel = backend_ctx->mul_mat.kernel_mul_mm_f32_f32_l4_lm;
                nth0 = backend_ctx->f32_lm_nth0; // (BM*BN)/(TM*TN); 256 when A8X builds -DTN=4

                // Split K across extra z-batches when the tile grid is small, as the f16 tiled
                // GEMM does. The MoE router (ffn_gate_inp, F32 [2048, 256]) is a 4 x ceil(N/64)
                // grid: 4 workgroups for a 17-token ubatch, 32 for 512. X2E only (measured
                // there); GGML_OPENCL_F32_MM_SPLITK_WGS sets the target workgroup count
                // (0 disables; a positive value also enables it on other GPUs).
                static const int f32_splitk_env = ggml_cl_env_int("GGML_OPENCL_F32_MM_SPLITK_WGS", -1);
                const int f32_splitk_wgs = f32_splitk_env >= 0 ? f32_splitk_env
                    : (backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E ? 64 : 0);
                int f32_nsplit = 1;
                int f32_kslice = ne00;
                {
                    const size_t n_wg = (size_t)CEIL_DIV(ne01, 64) * (size_t)CEIL_DIV(ne11, 64) * (size_t)ne12 * (size_t)ne13;
                    if (f32_splitk_wgs > 0 && n_wg < (size_t)f32_splitk_wgs && ne00 >= 512 && ne00 % 16 == 0 &&
                        ggml_is_contiguous(dst) && ggml_nelements(dst) % 4 == 0 && offsetd % 16 == 0 &&
                        backend_ctx->mul_mat.kernel_mul_mm_f16_f32_l4_lm_splitk_reduce != nullptr) {
                        int want = (int)CEIL_DIV((size_t)f32_splitk_wgs, n_wg);
                        if (want > ne00 / 256) { want = ne00 / 256; }
                        if (want > 1) {
                            f32_kslice = CEIL_DIV(CEIL_DIV(ne00, want), 16) * 16;
                            f32_nsplit = CEIL_DIV(ne00, f32_kslice);
                        }
                    }
                }

                int batch_stride_a = ne00*ne01;
                int batch_stride_b = ne10*ne11;
                int batch_stride_d = ne0*ne1;

                cl_mem mem_src0 = extra0->data_device;
                cl_mem mem_src1 = extra1->data_device;

                cl_ulong nb00_cont = nb00;
                cl_ulong nb01_cont = nb01;
                cl_ulong nb02_cont = nb02;
                cl_ulong nb03_cont = nb03;

                cl_ulong nb10_cont = nb10;
                cl_ulong nb11_cont = nb11;
                cl_ulong nb12_cont = nb12;
                cl_ulong nb13_cont = nb13;

                cl_ulong offset0_cont = offset0;
                cl_ulong offset1_cont = offset1;

                if (!ggml_is_contiguous(src0)) {
                    backend_ctx->prealloc_src0.allocate(backend_ctx->context, ggml_nbytes(src0));
                    ggml_cl_copy_to_contiguous(backend, src0, backend_ctx->prealloc_src0.buffer,
                        nb00_cont, nb01_cont, nb02_cont, nb03_cont);
                    mem_src0 = backend_ctx->prealloc_src0.buffer;
                    offset0_cont = 0;
                }

                if (!ggml_is_contiguous(src1)) {
                    backend_ctx->prealloc_src1.allocate(backend_ctx->context, ggml_nbytes(src1));
                    ggml_cl_copy_to_contiguous(backend, src1, backend_ctx->prealloc_src1.buffer,
                        nb10_cont, nb11_cont, nb12_cont, nb13_cont);
                    mem_src1 = backend_ctx->prealloc_src1.buffer;
                    offset1_cont = 0;
                }

                CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &mem_src0));
                CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0_cont));
                CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &mem_src1));
                CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1_cont));
                CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
                CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne11));
                CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
                CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne10)); // stride_a
                CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne10)); // stride_b
                CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne01)); // stride_d
                CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &batch_stride_a));
                CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &batch_stride_b));
                CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_d));
                CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
                CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
                CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &f32_nsplit));
                CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),      &f32_kslice));
                if (f32_nsplit > 1) {
                    backend_ctx->prealloc_splitk_partial.allocate(backend_ctx->context, (size_t)f32_nsplit * ggml_nbytes(dst));
                    const cl_ulong zero = 0;
                    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &backend_ctx->prealloc_splitk_partial.buffer));
                    CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_ulong), &zero));
                }

                // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
                size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13*f32_nsplit};
                size_t local_work_size[] = {(size_t)nth0, 1, 1};

                backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

                if (f32_nsplit > 1) {
                    cl_kernel rk = backend_ctx->mul_mat.kernel_mul_mm_f16_f32_l4_lm_splitk_reduce;
                    const int tot4 = (int)(ggml_nelements(dst) / 4);
                    CL_CHECK(clSetKernelArg(rk, 0, sizeof(cl_mem),   &backend_ctx->prealloc_splitk_partial.buffer));
                    CL_CHECK(clSetKernelArg(rk, 1, sizeof(cl_mem),   &extrad->data_device));
                    CL_CHECK(clSetKernelArg(rk, 2, sizeof(cl_ulong), &offsetd));
                    CL_CHECK(clSetKernelArg(rk, 3, sizeof(int),      &tot4));
                    CL_CHECK(clSetKernelArg(rk, 4, sizeof(int),      &f32_nsplit));
                    size_t r_global[] = {(size_t)CEIL_DIV(tot4, 64) * 64};
                    size_t r_local[]  = {64};
                    backend_ctx->enqueue_ndrange_kernel(rk, 1, r_global, r_local, dst);
                }
                return;
            }
            case GGML_TYPE_F16: {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
                if (ggml_cl_can_use_adreno_xmem_gemm_f16_f32(backend_ctx, src0, src1, dst)) {
                    ggml_cl_mul_mat_f16_f32_adreno_xmem(backend, src0, src1, dst);
                    return;
                }
#endif
                // A plain 2D f16 weight at verify widths (gemma-4's per_layer_model_proj): the
                // row-shared GEMV reads it once for all columns, where the narrow-N tile below
                // runs it at a fraction of the bandwidth. KQ/KQV (ne02 > 1, strided views) keep
                // the tile. On by default as F32_MCR is; GGML_OPENCL_F16_MCR=0/1 forces it.
                static const bool f16_mcr = ggml_cl_env_int("GGML_OPENCL_F16_MCR",
                    ggml_cl_mcr_default_on(backend_ctx) ? 1 : 0) != 0;
                if (f16_mcr && backend_ctx->mul_mat.kernel_gemv_f16_f32_mcr != nullptr &&
                    src1t == GGML_TYPE_F32 && ne11 >= 2 && ne11 <= 8 && (ne00 % 4 == 0) && ggml_cl_mcr_wide_enough(ne00, ne01) &&
                    ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
                    ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)) {
                    cl_kernel kr = backend_ctx->mul_mat.kernel_gemv_f16_f32_mcr;
                    int lpr_log2 = ggml_cl_mcr_lpr_log2(ne00);
                    const int rows_per_wg = 64 >> lpr_log2;
                    int stride_a = ne00, stride_b = ne10, stride_d = ne01;
                    CL_CHECK(clSetKernelArg(kr,  0, sizeof(cl_mem),   &extra0->data_device));
                    CL_CHECK(clSetKernelArg(kr,  1, sizeof(cl_ulong), &offset0));
                    CL_CHECK(clSetKernelArg(kr,  2, sizeof(cl_mem),   &extra1->data_device));
                    CL_CHECK(clSetKernelArg(kr,  3, sizeof(cl_ulong), &offset1));
                    CL_CHECK(clSetKernelArg(kr,  4, sizeof(cl_mem),   &extrad->data_device));
                    CL_CHECK(clSetKernelArg(kr,  5, sizeof(cl_ulong), &offsetd));
                    CL_CHECK(clSetKernelArg(kr,  6, sizeof(int),      &ne00));
                    CL_CHECK(clSetKernelArg(kr,  7, sizeof(int),      &ne01));
                    CL_CHECK(clSetKernelArg(kr,  8, sizeof(int),      &ne11));
                    CL_CHECK(clSetKernelArg(kr,  9, sizeof(int),      &stride_a));
                    CL_CHECK(clSetKernelArg(kr, 10, sizeof(int),      &stride_b));
                    CL_CHECK(clSetKernelArg(kr, 11, sizeof(int),      &stride_d));
                    CL_CHECK(clSetKernelArg(kr, 12, sizeof(int),      &lpr_log2));
                    size_t gws[3] = {(size_t)CEIL_DIV(ne01, rows_per_wg) * 64, 1, 1};
                    size_t lws[3] = {64, 1, 1};
                    backend_ctx->enqueue_ndrange_kernel(kr, 3, gws, lws, dst);
                    return;
                }
                // Skinny f16 GEMM for a plain 2D weight at 2..10 columns, after the
                // row-shared GEMV above. Loaded only with GGML_OPENCL_F16_SKINNY=1.
                {
                    cl_kernel skinny = ne11 >= 2 && ne11 <= 10 ?
                        backend_ctx->mul_mat.kernel_mul_mm_f16_f32_skinny_direct_img[ne11] : nullptr;
                    const size_t src1_bytes = ggml_nbytes(src1);
                    if (skinny != nullptr && src1t == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
                        ne00 >= 256 && ne01 >= 64 && ne00 % 128 == 0 &&
                        ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 && dst->ne[2] == 1 && dst->ne[3] == 1 &&
                        ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
                        offset0 % sizeof(cl_half4) == 0 && offset1 % backend_ctx->alignment == 0 && offsetd % sizeof(cl_float) == 0 &&
                        src1_bytes > 0 && src1_bytes % sizeof(cl_float4) == 0 &&
                        src1_bytes / sizeof(cl_float4) <= backend_ctx->image_max_buffer_size) {
                        cl_int ierr = CL_SUCCESS;
                        cl_buffer_region region = { (size_t) offset1, src1_bytes };
                        cl_mem src1_sub = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &ierr);
                        cl_mem src1_img = nullptr;
                        if (ierr == CL_SUCCESS) {
                            cl_image_format format = { CL_RGBA, CL_FLOAT };
                            cl_image_desc desc = {};
                            desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
                            desc.image_width = src1_bytes / sizeof(cl_float4);
                            desc.buffer = src1_sub;
                            src1_img = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &format, &desc, nullptr, &ierr);
                        }
                        if (ierr == CL_SUCCESS) {
                            const cl_ulong image_offset = 0;
                            const int stride_a = ne00;
                            const int stride_b = ne00;
                            const int stride_d = ne01;
                            CL_CHECK(clSetKernelArg(skinny,  0, sizeof(cl_mem),   &extra0->data_device));
                            CL_CHECK(clSetKernelArg(skinny,  1, sizeof(cl_ulong), &offset0));
                            CL_CHECK(clSetKernelArg(skinny,  2, sizeof(cl_mem),   &src1_img));
                            CL_CHECK(clSetKernelArg(skinny,  3, sizeof(cl_ulong), &image_offset));
                            CL_CHECK(clSetKernelArg(skinny,  4, sizeof(cl_mem),   &extrad->data_device));
                            CL_CHECK(clSetKernelArg(skinny,  5, sizeof(cl_ulong), &offsetd));
                            CL_CHECK(clSetKernelArg(skinny,  6, sizeof(int),      &ne00));
                            CL_CHECK(clSetKernelArg(skinny,  7, sizeof(int),      &ne01));
                            CL_CHECK(clSetKernelArg(skinny,  8, sizeof(int),      &ne11));
                            CL_CHECK(clSetKernelArg(skinny,  9, sizeof(int),      &stride_a));
                            CL_CHECK(clSetKernelArg(skinny, 10, sizeof(int),      &stride_b));
                            CL_CHECK(clSetKernelArg(skinny, 11, sizeof(int),      &stride_d));
                            size_t gws[3] = { (size_t) CEIL_DIV(ne01, 16) * 256, 1, 1 };
                            size_t lws[3] = { 256, 1, 1 };
                            backend_ctx->enqueue_ndrange_kernel(skinny, 3, gws, lws, dst);
                            CL_CHECK(clReleaseMemObject(src1_img));
                            CL_CHECK(clReleaseMemObject(src1_sub));
                            return;
                        }
                        if (src1_img != nullptr) { CL_CHECK(clReleaseMemObject(src1_img)); }
                        if (src1_sub != nullptr) { CL_CHECK(clReleaseMemObject(src1_sub)); }
                    }
                }
                // Narrow-N tile for skinny-N f16 matmuls -- the KQ/KQV of a
                // speculative / MTP verify batch. Every ne11 == 1 attention
                // specialization is gated off for ne11 >= 2, so verify lands here on a
                // kernel whose N tile is 64 wide; at ne11 = 4 that wastes 15/16 of the
                // threads. Opt out with GGML_OPENCL_MM_NARROW_N=0.
                static const char * mm_narrow_n_env = getenv("GGML_OPENCL_MM_NARROW_N");
                const bool mm_narrow_n_off = (mm_narrow_n_env != nullptr && mm_narrow_n_env[0] == '0');

                // GQA fold. A KQ / KQV matmul broadcasts one K (or V) head over
                // r2 query heads, and the batch loop above dispatches those r2
                // heads as separate batches that each stream the same src0 tile.
                // The src1 columns of the r2 heads sharing a src0 head are
                // adjacent in memory (batch i12 starts at column i12*ne11, and
                // the heads of one group are consecutive i12), and so are the
                // dst columns, so the same matmul can be dispatched as ne02
                // batches of ne11*r2 columns with r2 = 1: src0 is read once per
                // group instead of r2 times. At the verify width of a Qwen3.8
                // DFlash batch (ne11 = 8, r2 = 6) that is 48 columns in one
                // 64-wide tile in place of six 8-wide tiles each re-reading K.
                // Needs both operands contiguous in ne order (true after the
                // copies below) and a contiguous dst. GGML_OPENCL_MM_GQA_FOLD=0
                // restores the per-head dispatch.
                static const char * mm_gqa_fold_env = getenv("GGML_OPENCL_MM_GQA_FOLD");
                const bool mm_gqa_fold_off = (mm_gqa_fold_env != nullptr && mm_gqa_fold_env[0] == '0');
                const bool gqa_fold = !mm_gqa_fold_off && r2 > 1 && r3 == 1 && ne11 >= 2 &&
                                      ggml_is_contiguous(dst);
                const int ne11_mm = gqa_fold ? ne11 * r2 : ne11;
                const int ne12_mm = gqa_fold ? ne02       : ne12;
                const int r2_mm   = gqa_fold ? 1          : r2;

                const bool use_narrow_n = !mm_narrow_n_off && ne11_mm >= 2 && ne11_mm <= 8 &&
                                          backend_ctx->mul_mat.kernel_mul_mm_f16_f32_l4_lm_n8 != nullptr;

                kernel = use_narrow_n ? backend_ctx->mul_mat.kernel_mul_mm_f16_f32_l4_lm_n8
                                      : backend_ctx->mul_mat.kernel_mul_mm_f16_f32_l4_lm;
                nth0 = 128; // calculated as (BM*BN)/(TM*TN) -- 64*64/(4*8) == 64*8/(4*1)

                // The kernel walks src0 rows as half4 along ne00 and takes the row
                // and head strides as arguments, so a K cache view (permuted, rows
                // strided by the GQA width) or a transposed V cache view (rows
                // strided by the context length) can be read in place: unit element
                // stride, half4-aligned row and head strides, and a ne02-multiple
                // (or absent) ne03 stride are all it needs. That drops the
                // copy-to-contiguous of K and V that ran before every KQ / KQV of
                // the verify batch. GGML_OPENCL_MM_STRIDED_A=0 restores the copy.
                static const char * mm_strided_a_env = getenv("GGML_OPENCL_MM_STRIDED_A");
                const bool mm_strided_a_off = (mm_strided_a_env != nullptr && mm_strided_a_env[0] == '0');
                // The kernel steps src0 batches by (i03*ne02 + i02)*batch_stride_a. The stride of
                // a size-1 dim is arbitrary (ggml_is_contiguous ignores it), so with ne02 == 1 --
                // the per-stream K/V views of a multi-stream KV cache -- take it from ne03.
                const cl_ulong nb02_a = (ne02 == 1 && ne03 > 1) ? nb03 : nb02;
                const bool src0_in_place = ggml_is_contiguous(src0) ||
                    (!mm_strided_a_off && nb00 == sizeof(ggml_fp16_t) && nb01 % 8 == 0 && nb02_a % 8 == 0 &&
                     (ne03 == 1 || nb03 == nb02_a*(cl_ulong)ne02) &&
                     nb02_a/2*(cl_ulong)ne02*(cl_ulong)ne03 + nb01/2*(cl_ulong)ne01 < (cl_ulong)INT_MAX);

                int stride_a       = src0_in_place ? (int)(nb01/2) : ne00;
                int batch_stride_a = src0_in_place ? (int)(nb02_a/2) : ne00*ne01;
                int batch_stride_b = ne10*ne11_mm;
                int batch_stride_d = ne0*ne11_mm;

                cl_mem mem_src0 = extra0->data_device;
                cl_mem mem_src1 = extra1->data_device;

                cl_ulong nb00_cont = nb00;
                cl_ulong nb01_cont = nb01;
                cl_ulong nb02_cont = nb02;
                cl_ulong nb03_cont = nb03;

                cl_ulong nb10_cont = nb10;
                cl_ulong nb11_cont = nb11;
                cl_ulong nb12_cont = nb12;
                cl_ulong nb13_cont = nb13;

                cl_ulong offset0_cont = offset0;
                cl_ulong offset1_cont = offset1;

                if (!src0_in_place) {
                    backend_ctx->prealloc_src0.allocate(backend_ctx->context, ggml_nbytes(src0));
                    ggml_cl_copy_to_contiguous(backend, src0, backend_ctx->prealloc_src0.buffer,
                        nb00_cont, nb01_cont, nb02_cont, nb03_cont);
                    mem_src0 = backend_ctx->prealloc_src0.buffer;
                    offset0_cont = 0;
                }

                if (!ggml_is_contiguous(src1)) {
                    backend_ctx->prealloc_src1.allocate(backend_ctx->context, ggml_nbytes(src1));
                    ggml_cl_copy_to_contiguous(backend, src1, backend_ctx->prealloc_src1.buffer,
                            nb10_cont, nb11_cont, nb12_cont, nb13_cont);
                    mem_src1 = backend_ctx->prealloc_src1.buffer;
                    offset1_cont = 0;
                }

                // Skinny-N kernel for the folded verify shapes (8 < ne11 <= 64):
                // src0 rows streamed from global memory by clusters of KL lanes
                // splitting K, src1 staged in local memory, one column tile of
                // ceil(ne11 / TC) groups. It reads src1 as float4 and steps K by
                // 8 * KL. GGML_OPENCL_MM_SKINNY=0 keeps the 64x64 tile.
                static const char * mm_skinny_env = getenv("GGML_OPENCL_MM_SKINNY");
                const bool mm_skinny_off = (mm_skinny_env != nullptr && mm_skinny_env[0] == '0');
                const bool use_skinny = !mm_skinny_off && !use_narrow_n &&
                    ne11_mm > 8 && ne11_mm <= backend_ctx->mm_skinny_bn_max &&
                    backend_ctx->mul_mat.kernel_mul_mm_f16_f32_skinny != nullptr &&
                    ne00 % 8 == 0 && ne10 % 4 == 0 && offset1_cont % 16 == 0;
                const int skinny_bm = backend_ctx->mm_skinny_cr * backend_ctx->mm_skinny_tr;
                const int skinny_kc = 8 * backend_ctx->mm_skinny_kl;
                if (use_skinny) {
                    kernel = backend_ctx->mul_mat.kernel_mul_mm_f16_f32_skinny;
                    nth0   = backend_ctx->mm_skinny_kl * backend_ctx->mm_skinny_cr *
                             CEIL_DIV(ne11_mm, backend_ctx->mm_skinny_tc);
                }

                // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
                // The narrow-N instance is compiled with BN=8, so its N grid must be
                // tiled by 8 to match -- tiling by 64 would compute only the first 8
                // columns and silently drop the rest.
                const int bn_f16 = use_narrow_n ? 8 : 64;
                const int bm_f16 = use_skinny ? skinny_bm : 64;
                const int n_col_tiles = use_skinny ? 1 : CEIL_DIV(ne11_mm, bn_f16);
                const size_t n_wg_mm = (size_t)CEIL_DIV(ne01, bm_f16) * (size_t)n_col_tiles * (size_t)ne12_mm*ne13;

                // Split-K. The folded KQV of a verify batch is M = head dim (256),
                // N = width * gqa, K = context: 4 row tiles per KV head, 16 workgroups
                // on the whole GPU, each walking the full context 16 K at a time. Cut
                // K into slices dispatched as extra batches, each writing a partial
                // sum, and fold the partials in a second pass; the slice count is
                // chosen to reach a target workgroup count and the slice length is
                // kept a multiple of the kernel's K step. Only worth it when the grid
                // is small and K is long. GGML_OPENCL_MM_SPLITK_WGS sets the target
                // (0 disables).
                static const char * mm_splitk_env = getenv("GGML_OPENCL_MM_SPLITK_WGS");
                const int mm_splitk_wgs = mm_splitk_env ? atoi(mm_splitk_env) : 64;
                int nsplit = 1;
                int kslice = ne00;
                // The skinny kernel's K step is its staging depth KC, and its
                // per-slice cost is low enough that a 128-deep slice pays.
                const int k_step   = use_skinny ? skinny_kc : 16;
                const int k_min    = use_skinny ? 256 : 512;
                const int k_slice_min = use_skinny ? 128 : 256;
                if (mm_splitk_wgs > 0 && n_wg_mm < (size_t)mm_splitk_wgs && ne00 >= k_min &&
                    ggml_is_contiguous(dst) && ggml_nelements(dst) % 4 == 0 && offsetd % 16 == 0 &&
                    backend_ctx->mul_mat.kernel_mul_mm_f16_f32_l4_lm_splitk_reduce != nullptr) {
                    int want = (int)CEIL_DIV((size_t)mm_splitk_wgs, n_wg_mm);
                    if (want > ne00 / k_slice_min) { want = ne00 / k_slice_min; }
                    if (want > 1) {
                        kslice = CEIL_DIV(CEIL_DIV(ne00, want), k_step) * k_step;
                        nsplit = CEIL_DIV(ne00, kslice);
                    }
                }
                const bool use_splitk = nsplit > 1;

                cl_mem   mem_dst    = extrad->data_device;
                cl_ulong offsetd_mm = offsetd;
                if (use_splitk) {
                    backend_ctx->prealloc_splitk_partial.allocate(backend_ctx->context,
                        (size_t)nsplit * ggml_nbytes(dst));
                    mem_dst    = backend_ctx->prealloc_splitk_partial.buffer;
                    offsetd_mm = 0;
                }

                CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &mem_src0));
                CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0_cont));
                CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &mem_src1));
                CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1_cont));
                CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &mem_dst));
                CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd_mm));
                CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
                CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne11_mm));
                CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12_mm));
                CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &stride_a));
                CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne10)); // stride_b
                CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne01)); // stride_d
                CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &batch_stride_a));
                CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &batch_stride_b));
                CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_d));
                CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2_mm));
                CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
                CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &nsplit));
                CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),      &kslice));

                size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, bm_f16)*nth0), (size_t)n_col_tiles, (size_t)ne12_mm*ne13*nsplit};
                size_t local_work_size[] = {(size_t)nth0, 1, 1};

                backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

                if (use_splitk) {
                    cl_kernel rk = backend_ctx->mul_mat.kernel_mul_mm_f16_f32_l4_lm_splitk_reduce;
                    const int tot4 = (int)(ggml_nelements(dst) / 4);
                    CL_CHECK(clSetKernelArg(rk, 0, sizeof(cl_mem),   &backend_ctx->prealloc_splitk_partial.buffer));
                    CL_CHECK(clSetKernelArg(rk, 1, sizeof(cl_mem),   &extrad->data_device));
                    CL_CHECK(clSetKernelArg(rk, 2, sizeof(cl_ulong), &offsetd));
                    CL_CHECK(clSetKernelArg(rk, 3, sizeof(int),      &tot4));
                    CL_CHECK(clSetKernelArg(rk, 4, sizeof(int),      &nsplit));
                    size_t r_global[] = {(size_t)CEIL_DIV(tot4, 64) * 64};
                    size_t r_local[]  = {64};
                    backend_ctx->enqueue_ndrange_kernel(rk, 1, r_global, r_local, dst);
                }
                return;
            }
            case GGML_TYPE_Q1_0: {
                if (ne11 < 32) {
                    break;
                }
                if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
                    break;
                }

                kernel = backend_ctx->mul_mat.kernel_mul_mm_q1_0_f32_l4_lm;
                nth0 = backend_ctx->quant_lm_nth0; // (BM*BN)/(TM*TN), see GGML_OPENCL_LM_*

                int batch_stride_a = ne00*ne01;
                int batch_stride_b = ne10*ne11;
                int batch_stride_d = ne0*ne1;

                CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q1_0->q));
                CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q1_0->d));
                CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
                CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne11));
                CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
                CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne10)); // stride_a
                CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne10)); // stride_b
                CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne01)); // stride_d
                CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &batch_stride_a));
                CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &batch_stride_b));
                CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_d));
                CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
                CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));

                // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
                size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
                size_t local_work_size[] = {(size_t)nth0, 1, 1};

                backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
                return;
            }
            case GGML_TYPE_Q4_0: {
                if (ne11 < 32) {
                    break;
                }
                if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
                    break;
                }

                kernel = backend_ctx->mul_mat.kernel_mul_mm_q4_0_f32_l4_lm;
                nth0 = backend_ctx->quant_lm_nth0; // (BM*BN)/(TM*TN), see GGML_OPENCL_LM_*

                int batch_stride_a = ne00*ne01;
                int batch_stride_b = ne10*ne11;
                int batch_stride_d = ne0*ne1;

                CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q4_0->q));
                CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q4_0->d));
                CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
                CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne11));
                CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
                CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne10)); // stride_a
                CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne10)); // stride_b
                CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne01)); // stride_d
                CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &batch_stride_a));
                CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &batch_stride_b));
                CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_d));
                CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
                CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));

                if (ggml_cl_lm_splitk(backend_ctx, kernel, 4, nth0, ne00, ne01, ne10, ne11, ne02, ne12, ne13, extrad, offsetd, dst)) {
                    return;
                }
                // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
                size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
                size_t local_work_size[] = {(size_t)nth0, 1, 1};

                backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
                return;
            }
            case GGML_TYPE_Q4_1: {
                if (ne11 < 32) {
                    break;
                }
                if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
                    break;
                }

                kernel = backend_ctx->mul_mat.kernel_mul_mm_q4_1_f32_l4_lm;
                nth0 = backend_ctx->quant_lm_nth0; // (BM*BN)/(TM*TN), see GGML_OPENCL_LM_*

                int batch_stride_a = ne00*ne01;
                int batch_stride_b = ne10*ne11;
                int batch_stride_d = ne0*ne1;

                CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q4_1->q));
                CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q4_1->d));
                CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0_q4_1->m));
                CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne02));
                CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne11));
                CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
                CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne10)); // stride_a
                CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne10)); // stride_b
                CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne01)); // stride_d
                CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &batch_stride_a));
                CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_b));
                CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &batch_stride_d));
                CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r2));
                CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &r3));

                if (ggml_cl_lm_splitk(backend_ctx, kernel, 5, nth0, ne00, ne01, ne10, ne11, ne02, ne12, ne13, extrad, offsetd, dst)) {
                    return;
                }
                // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
                size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
                size_t local_work_size[] = {(size_t)nth0, 1, 1};

                backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
                return;
            }
            case GGML_TYPE_Q5_0: {
                if (ne11 < 32) {
                    break;
                }
                if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
                    break;
                }

                kernel = backend_ctx->mul_mat.kernel_mul_mm_q5_0_f32_l4_lm;
                nth0 = backend_ctx->quant_lm_nth0; // (BM*BN)/(TM*TN), see GGML_OPENCL_LM_*

                int batch_stride_a = ne00*ne01;
                int batch_stride_b = ne10*ne11;
                int batch_stride_d = ne0*ne1;

                CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q5_0->qs));
                CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q5_0->qh));
                CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0_q5_0->d));
                CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne02));
                CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne11));
                CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
                CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne10)); // stride_a
                CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne10)); // stride_b
                CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne01)); // stride_d
                CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &batch_stride_a));
                CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_b));
                CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &batch_stride_d));
                CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r2));
                CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &r3));

                // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
                size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
                size_t local_work_size[] = {(size_t)nth0, 1, 1};

                backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
                return;
            }
            case GGML_TYPE_Q5_1: {
                if (ne11 < 32) {
                    break;
                }
                if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
                    break;
                }

                kernel = backend_ctx->mul_mat.kernel_mul_mm_q5_1_f32_l4_lm;
                nth0 = backend_ctx->quant_lm_nth0; // (BM*BN)/(TM*TN), see GGML_OPENCL_LM_*

                int batch_stride_a = ne00*ne01;
                int batch_stride_b = ne10*ne11;
                int batch_stride_d = ne0*ne1;

                CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q5_1->qs));
                CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q5_1->qh));
                CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0_q5_1->d));
                CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra0_q5_1->m));
                CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne02));
                CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne11));
                CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne12));
                CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne10)); // stride_a
                CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne10)); // stride_b
                CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne01)); // stride_d
                CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_a));
                CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &batch_stride_b));
                CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &batch_stride_d));
                CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &r2));
                CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),      &r3));

                // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
                size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
                size_t local_work_size[] = {(size_t)nth0, 1, 1};

                backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
                return;
            }
            case GGML_TYPE_Q8_0: {
                if (ne11 < 32) {
                    break;
                }
                if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
                    break;
                }

                if (ggml_cl_mul_mat_q8_0_flat_pad(backend, src0, src1, dst, extra0_q8_0)) {
                    return;
                }

                kernel = backend_ctx->mul_mat.kernel_mul_mm_q8_0_f32_l4_lm;
                nth0 = backend_ctx->quant_lm_nth0; // (BM*BN)/(TM*TN), see GGML_OPENCL_LM_*

                int batch_stride_a = ne00*ne01;
                int batch_stride_b = ne10*ne11;
                int batch_stride_d = ne0*ne1;

                CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q8_0->q));
                CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q8_0->d));
                CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
                CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne11));
                CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
                CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne10)); // stride_a
                CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne10)); // stride_b
                CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne01)); // stride_d
                CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &batch_stride_a));
                CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &batch_stride_b));
                CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_d));
                CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
                CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));

                if (ggml_cl_lm_splitk(backend_ctx, kernel, 4, nth0, ne00, ne01, ne10, ne11, ne02, ne12, ne13, extrad, offsetd, dst)) {
                    return;
                }
                // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
                size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
                size_t local_work_size[] = {(size_t)nth0, 1, 1};

                backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
                return;
            }
            case GGML_TYPE_IQ4_NL: {
                if (ne11 < 32) {
                    break;
                }
                if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
                    break;
                }

                kernel = backend_ctx->mul_mat.kernel_mul_mm_iq4_nl_f32_l4_lm;
                nth0 = backend_ctx->quant_lm_nth0; // (BM*BN)/(TM*TN), see GGML_OPENCL_LM_*

                int batch_stride_a = ne00*ne01;
                int batch_stride_b = ne10*ne11;
                int batch_stride_d = ne0*ne1;

                CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_iq4_nl->q));
                CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_iq4_nl->d));
                CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
                CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne11));
                CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
                CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne10)); // stride_a
                CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne10)); // stride_b
                CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne01)); // stride_d
                CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &batch_stride_a));
                CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &batch_stride_b));
                CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_d));
                CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
                CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));

                // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
                size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
                size_t local_work_size[] = {(size_t)nth0, 1, 1};

                backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
                return;
            }
            case GGML_TYPE_Q2_0: {
                if (ne11 < 32) {
                    break;
                }
                if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
                    break;
                }

                kernel = backend_ctx->mul_mat.kernel_mul_mm_q2_0_f32_l4_lm;
                nth0 = (backend_ctx->gpu_family == INTEL) ? 64 : backend_ctx->quant_lm_nth0; // Intel 8x8 microtile

                int batch_stride_a = ne00*ne01;
                int batch_stride_b = ne10*ne11;
                int batch_stride_d = ne0*ne1;

                CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q1_0->q));
                CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q1_0->d));
                CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
                CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne11));
                CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
                CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne10)); // stride_a
                CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne10)); // stride_b
                CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne01)); // stride_d
                CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &batch_stride_a));
                CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &batch_stride_b));
                CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_d));
                CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
                CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
                const int q2_trans = ggml_cl_q2_0_is_trans(backend_ctx, src0) ? 1 : 0;
                CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &q2_trans));

                // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
                size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
                size_t local_work_size[] = {(size_t)nth0, 1, 1};

                backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
                return;
            }
            case GGML_TYPE_TQ2_0: {
                if (ne11 < 32) {
                    break;
                }
                if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
                    break;
                }

                kernel = backend_ctx->mul_mat.kernel_mul_mm_tq2_0_f32_l4_lm;
                nth0 = (backend_ctx->gpu_family == INTEL) ? 64 : backend_ctx->quant_lm_nth0; // Intel 8x8 microtile

                int batch_stride_a = ne00*ne01;
                int batch_stride_b = ne10*ne11;
                int batch_stride_d = ne0*ne1;

                CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
                CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
                CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
                CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne11));
                CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
                CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne10)); // stride_a
                CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne10)); // stride_b
                CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne01)); // stride_d
                CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &batch_stride_a));
                CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &batch_stride_b));
                CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_d));
                CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
                CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));

                // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
                size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
                size_t local_work_size[] = {(size_t)nth0, 1, 1};

                backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
                return;
            }
            case GGML_TYPE_NVFP4: {
                if (ne11 < 32) {
                    break;
                }
                if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
                    break;
                }

                kernel = backend_ctx->mul_mat.kernel_mul_mm_nvfp4_f32_l4_lm;
                nth0 = (backend_ctx->gpu_family == INTEL) ? 64 : backend_ctx->quant_lm_nth0; // Intel 8x8 microtile

                int batch_stride_a = ne00*ne01;
                int batch_stride_b = ne10*ne11;
                int batch_stride_d = ne0*ne1;

                CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
                CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
                CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
                CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne11));
                CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
                CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne10)); // stride_a
                CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne10)); // stride_b
                CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne01)); // stride_d
                CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &batch_stride_a));
                CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &batch_stride_b));
                CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_d));
                CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
                CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));

                // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
                size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
                size_t local_work_size[] = {(size_t)nth0, 1, 1};

                backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
                return;
            }
            case GGML_TYPE_IQ3_XXS: {
                if (ne11 < 32) {
                    break;
                }
                if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
                    break;
                }

                // Plane-split dp4a path (GGML_OPENCL_IQ3XXS_SOA), the IQ3_S
                // treatment again: one iq3xxs_grid entry is four values and so
                // exactly one dp4a operand, and the sign byte is computed from
                // the 7-bit code rather than read out of ksigns_iq2xs.
                {
                    if (ggml_cl_iq3xxs_is_split(backend_ctx, src0)
                            && backend_ctx->mul_mat.kernel_gemm_noshuffle_iq3_xxs_q8_1_dp4a
                            && ne00 % 256 == 0
                            && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                        ggml_tensor_extra_cl_iq3_xxs * ex0 =
                            (ggml_tensor_extra_cl_iq3_xxs *)src0->extra;
                        const int M = ne01, N = ne11, K = ne00;
                        cl_context ctx_cl = backend_ctx->context;
                        cl_int err = CL_SUCCESS;

                        cl_buffer_region areg;
                        areg.origin = offset1;
                        areg.size   = (size_t)K * N * sizeof(float);
                        cl_mem a_sub = nullptr;
                        CL_CHECK((a_sub = clCreateSubBuffer(extra1->data_device, 0,
                            CL_BUFFER_CREATE_TYPE_REGION, &areg, &err), err));

                        const size_t n_blocks = (size_t)N * (K / 32);
                        backend_ctx->prealloc_moe_qa.allocate(ctx_cl, (size_t)N * K * sizeof(cl_char));
                        backend_ctx->prealloc_moe_da.allocate(ctx_cl, n_blocks * sizeof(cl_half));
                        backend_ctx->prealloc_moe_sa.allocate(ctx_cl, n_blocks * sizeof(cl_half));

                        cl_int tb = (cl_int)n_blocks;
                        cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
                        CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &a_sub));
                        CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
                        CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
                        CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
                        CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
                        size_t q_local[1]  = { 64 };
                        size_t q_global[1] = { (size_t)(((n_blocks + 63) / 64) * 64) };
                        backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

                        cl_kernel dk = backend_ctx->mul_mat.kernel_gemm_noshuffle_iq3_xxs_q8_1_dp4a;
                        int ai = 0;
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->iq3xxs_grid_img));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &ex0->qs));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &ex0->sas));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &ex0->d));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extrad->data_device));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_ulong), &offsetd));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &M));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &N));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &K));
                        size_t d_local[3]  = { 64, 1, 1 };
                        // columns per workgroup == the tile the program was COMPILED with;
                        // a literal here silently under-launches when that tile is narrowed
                        size_t d_global[3] = { 64, (size_t)CEIL_DIV(M, 64),
                                               (size_t)CEIL_DIV(N, backend_ctx->lowbit_dp4a_ts) };
                        backend_ctx->enqueue_ndrange_kernel(dk, 3, d_global, d_local, dst);

                        CL_CHECK(clReleaseMemObject(a_sub));
                        return;
                    }
                }

                // Plane-split GEMV, for every ne11 the dp4a GEMM above declines.
                // The l4_lm kernel below would read the planes as AoS blocks.
                if (ggml_cl_iq3xxs_is_split(backend_ctx, src0)
                        && backend_ctx->mul_mat.kernel_mul_mv_iq3_xxs_f32_flat
                        && ne00 % 256 == 0
                        && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                    ggml_tensor_extra_cl_iq3_xxs * ex0 =
                        (ggml_tensor_extra_cl_iq3_xxs *)src0->extra;
                    cl_kernel fk = backend_ctx->mul_mat.kernel_mul_mv_iq3_xxs_f32_flat;
                    const int nsg = backend_ctx->iq3xxs_mv_nsg_eff;
                    cl_int ai = 0;
                    cl_uint iq3xxs_y_off = 0;
                    cl_mem  iq3xxs_y_img = ggml_cl_iq3xxs_mv_aimg(backend_ctx)
                        ? ggml_cl_activation_image(backend_ctx, extra1->data_device, offset1, ne10, ne11, &iq3xxs_y_off)
                        : nullptr;
                    cl_mem  iq3xxs_y_arg = iq3xxs_y_img ? iq3xxs_y_img : backend_ctx->iq3xxs_grid_img;
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &backend_ctx->iq3xxs_grid_img));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),  &iq3xxs_y_arg));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_uint), &iq3xxs_y_off));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->qs));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->sas));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->d));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extra1->data_device));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offset1));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extrad->data_device));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offsetd));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne00));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne01));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne10));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne0));

                    const size_t rows_wg = ggml_cl_iq3xxs_mv_r2() ? 128 : 64;
                    size_t f_global[3] = { CEIL_DIV((size_t)ne01, rows_wg) * 64,
                                           (size_t)ne11 * (size_t)nsg, 1 };
                    size_t f_local[3]  = { 64, (size_t)nsg, 1 };
                    backend_ctx->enqueue_ndrange_kernel(fk, 3, f_global, f_local, dst);
                    if (iq3xxs_y_img) { CL_CHECK(clReleaseMemObject(iq3xxs_y_img)); }
                    return;
                }

                kernel = backend_ctx->mul_mat.kernel_mul_mm_iq3_xxs_f32_l4_lm;
                nth0 = (backend_ctx->gpu_family == INTEL) ? 64 : backend_ctx->quant_lm_nth0; // Intel 8x8 microtile

                int batch_stride_a = ne00*ne01;
                int batch_stride_b = ne10*ne11;
                int batch_stride_d = ne0*ne1;

                CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
                CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
                CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
                CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne11));
                CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
                CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne10)); // stride_a
                CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne10)); // stride_b
                CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne01)); // stride_d
                CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &batch_stride_a));
                CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &batch_stride_b));
                CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_d));
                CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
                CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
                CL_CHECK(clSetKernelArg(kernel, 19, sizeof(cl_mem),   &backend_ctx->iq3xxs_grid_img));

                // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
                size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
                size_t local_work_size[] = {(size_t)nth0, 1, 1};

                backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
                return;
            }
            case GGML_TYPE_IQ3_S: {
                if (ne11 < 32) {
                    break;
                }
                if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
                    break;
                }

                // Plane-split dp4a path (GGML_OPENCL_IQ3S_SOA=1), the IQ4_XS
                // treatment applied to IQ3_S: one iq3s_grid entry is four values
                // and therefore exactly one dp4a operand, so the tile loader's
                // grid+sign unpack produces int8 directly. Same predicate as the
                // conversion, so the two cannot disagree about the layout.
                {
                    if (ggml_cl_iq3s_is_split(backend_ctx, src0)
                            && backend_ctx->mul_mat.kernel_gemm_noshuffle_iq3_s_q8_1_dp4a
                            && ne00 % 256 == 0
                            && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                        ggml_tensor_extra_cl_iq3_s * ex0 =
                            (ggml_tensor_extra_cl_iq3_s *)src0->extra;
                        const int M = ne01, N = ne11, K = ne00;
                        cl_context ctx_cl = backend_ctx->context;
                        cl_int err = CL_SUCCESS;

                        cl_buffer_region areg;
                        areg.origin = offset1;
                        areg.size   = (size_t)K * N * sizeof(float);
                        cl_mem a_sub = nullptr;
                        CL_CHECK((a_sub = clCreateSubBuffer(extra1->data_device, 0,
                            CL_BUFFER_CREATE_TYPE_REGION, &areg, &err), err));

                        const size_t n_blocks = (size_t)N * (K / 32);
                        backend_ctx->prealloc_moe_qa.allocate(ctx_cl, (size_t)N * K * sizeof(cl_char));
                        backend_ctx->prealloc_moe_da.allocate(ctx_cl, n_blocks * sizeof(cl_half));
                        backend_ctx->prealloc_moe_sa.allocate(ctx_cl, n_blocks * sizeof(cl_half));

                        cl_int tb = (cl_int)n_blocks;
                        cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
                        CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &a_sub));
                        CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
                        CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
                        CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
                        CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
                        size_t q_local[1]  = { 64 };
                        size_t q_global[1] = { (size_t)(((n_blocks + 63) / 64) * 64) };
                        backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

                        cl_kernel dk = backend_ctx->mul_mat.kernel_gemm_noshuffle_iq3_s_q8_1_dp4a;
                        int ai = 0;
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->iq3s_grid_img));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &ex0->qs));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &ex0->qh));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &ex0->sg));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &ex0->sc));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &ex0->d));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extrad->data_device));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_ulong), &offsetd));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &M));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &N));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &K));
                        size_t d_local[3]  = { 64, 1, 1 };
                        // columns per workgroup == the tile the program was COMPILED with;
                        // a literal here silently under-launches when that tile is narrowed
                        size_t d_global[3] = { 64, (size_t)CEIL_DIV(M, 64),
                                               (size_t)CEIL_DIV(N, backend_ctx->lowbit_dp4a_ts) };
                        backend_ctx->enqueue_ndrange_kernel(dk, 3, d_global, d_local, dst);

                        CL_CHECK(clReleaseMemObject(a_sub));
                        return;
                    }
                }

                // dp4a twin: quantise the activation to q8_1 first, then run the int8
                // GEMV. One sub-block of that kernel is 32 K-values == one q8_1 block,
                // so the per-block activation scale lands without interpolation.
                if (ggml_cl_iq3s_mv_dp4a()
                        && backend_ctx->mul_mat.kernel_mul_mv_iq3_s_f32_flat_dp4a
                        && backend_ctx->has_integer_dot_product
                        && ggml_cl_iq3s_is_split(backend_ctx, src0)
                        && ne00 % 256 == 0
                        && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                    ggml_tensor_extra_cl_iq3_s * exq =
                        (ggml_tensor_extra_cl_iq3_s *)src0->extra;
                    const size_t nblk = (size_t)ne11 * ((size_t)ne00 / 32);
                    cl_mem a_sub = nullptr;
                    cl_buffer_region reg;
                    reg.origin = offset1;
                    reg.size   = (size_t)ne00 * (size_t)ne11 * sizeof(float);
                    cl_int qerr = CL_SUCCESS;
                    CL_CHECK((a_sub = clCreateSubBuffer(extra1->data_device, 0,
                        CL_BUFFER_CREATE_TYPE_REGION, &reg, &qerr), qerr));
                    backend_ctx->prealloc_moe_qa.allocate(backend_ctx->context,
                        (size_t)ne00 * (size_t)ne11 * sizeof(cl_char));
                    backend_ctx->prealloc_moe_da.allocate(backend_ctx->context, nblk * sizeof(cl_half));
                    backend_ctx->prealloc_moe_sa.allocate(backend_ctx->context, nblk * sizeof(cl_half));

                    cl_int tb = (cl_int)nblk;
                    cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
                    CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &a_sub));
                    CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
                    CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
                    CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
                    CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
                    size_t ql[1] = { 64 };
                    size_t qg[1] = { (size_t)(((nblk + 63) / 64) * 64) };
                    backend_ctx->enqueue_ndrange_kernel(qk, 1, qg, ql, dst);

                    cl_kernel dk = backend_ctx->mul_mat.kernel_mul_mv_iq3_s_f32_flat_dp4a;
                    const int nsgd = backend_ctx->iq3s_mv_nsg_eff;
                    cl_int di = 0;
                    CL_CHECK(clSetKernelArg(dk, di++, sizeof(cl_mem),   &backend_ctx->iq3s_grid_img));
                    CL_CHECK(clSetKernelArg(dk, di++, sizeof(cl_mem),   &exq->qs));
                    CL_CHECK(clSetKernelArg(dk, di++, sizeof(cl_mem),   &exq->qh));
                    CL_CHECK(clSetKernelArg(dk, di++, sizeof(cl_mem),   &exq->sg));
                    CL_CHECK(clSetKernelArg(dk, di++, sizeof(cl_mem),   &exq->sc));
                    CL_CHECK(clSetKernelArg(dk, di++, sizeof(cl_mem),   &exq->d));
                    CL_CHECK(clSetKernelArg(dk, di++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
                    CL_CHECK(clSetKernelArg(dk, di++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
                    CL_CHECK(clSetKernelArg(dk, di++, sizeof(cl_mem),   &extrad->data_device));
                    CL_CHECK(clSetKernelArg(dk, di++, sizeof(cl_ulong), &offsetd));
                    CL_CHECK(clSetKernelArg(dk, di++, sizeof(int),      &ne00));
                    CL_CHECK(clSetKernelArg(dk, di++, sizeof(int),      &ne01));
                    CL_CHECK(clSetKernelArg(dk, di++, sizeof(int),      &ne0));

                    size_t dg[3] = { CEIL_DIV((size_t)ne01, (size_t)128) * 64,
                                     (size_t)ne11 * (size_t)nsgd, 1 };
                    size_t dl[3] = { 64, (size_t)nsgd, 1 };
                    backend_ctx->enqueue_ndrange_kernel(dk, 3, dg, dl, dst);
                    CL_CHECK(clReleaseMemObject(a_sub));
                    return;
                }

                // Plane-split GEMV, for every ne11 the dp4a GEMM above declines.
                // The l4_lm kernel below would read the planes as AoS blocks.
                if (ggml_cl_iq3s_is_split(backend_ctx, src0)
                        && backend_ctx->mul_mat.kernel_mul_mv_iq3_s_f32_flat
                        && ne00 % 256 == 0
                        && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                    ggml_tensor_extra_cl_iq3_s * ex0 =
                        (ggml_tensor_extra_cl_iq3_s *)src0->extra;
                    cl_kernel fk = backend_ctx->mul_mat.kernel_mul_mv_iq3_s_f32_flat;
                    const int nsg = backend_ctx->iq3s_mv_nsg_eff;
                    cl_int ai = 0;
                    cl_uint iq3s_y_off = 0;
                    cl_mem  iq3s_y_img = ggml_cl_iq3s_mv_aimg(backend_ctx)
                        ? ggml_cl_activation_image(backend_ctx, extra1->data_device, offset1, ne10, ne11, &iq3s_y_off)
                        : nullptr;
                    cl_mem  iq3s_y_arg = iq3s_y_img ? iq3s_y_img : backend_ctx->iq3s_grid_img;
                    cl_mem iq3s_sgrid_arg = ggml_cl_iq3s_mv_grid_arg(backend_ctx);
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &backend_ctx->iq3s_grid_img));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &iq3s_y_arg));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->qs));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->qh));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->sg));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->sc));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->d));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extra1->data_device));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offset1));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extrad->data_device));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offsetd));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne00));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne01));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne10));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne0));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_uint),  &iq3s_y_off));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &iq3s_sgrid_arg));

                    const size_t rows_wg = 64u * (size_t)ggml_cl_iq3s_mv_r_max();
                    size_t f_global[3] = { CEIL_DIV((size_t)ne01, rows_wg) * 64,
                                           (size_t)ne11 * (size_t)nsg, 1 };
                    size_t f_local[3]  = { 64, (size_t)nsg, 1 };
                    backend_ctx->enqueue_ndrange_kernel(fk, 3, f_global, f_local, dst);
                    if (iq3s_y_img) { CL_CHECK(clReleaseMemObject(iq3s_y_img)); }
                    return;
                }

                kernel = backend_ctx->mul_mat.kernel_mul_mm_iq3_s_f32_l4_lm;
                nth0 = (backend_ctx->gpu_family == INTEL) ? 64 : backend_ctx->quant_lm_nth0; // Intel 8x8 microtile

                int batch_stride_a = ne00*ne01;
                int batch_stride_b = ne10*ne11;
                int batch_stride_d = ne0*ne1;

                CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
                CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
                CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
                CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne11));
                CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
                CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne10)); // stride_a
                CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne10)); // stride_b
                CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne01)); // stride_d
                CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &batch_stride_a));
                CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &batch_stride_b));
                CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_d));
                CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
                CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
                CL_CHECK(clSetKernelArg(kernel, 19, sizeof(cl_mem),   &backend_ctx->iq3s_grid_img));

                // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
                size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
                size_t local_work_size[] = {(size_t)nth0, 1, 1};

                backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
                return;
            }
            case GGML_TYPE_IQ2_XXS: {

                if (ne11 < 32) {
                    break;
                }
                if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
                    break;
                }


                // Plane-split dp4a path (GGML_OPENCL_IQ2XXS_SOA), the same
                // treatment as the other grid types: one grid entry is eight
                // values and so two dp4a operands, and the sign byte is computed
                // from the 7-bit code rather than read out of ksigns_iq2xs.
                {
                    if (ggml_cl_iq2xxs_is_split(backend_ctx, src0)
                            && backend_ctx->mul_mat.kernel_gemm_noshuffle_iq2_xxs_q8_1_dp4a
                            && ne00 % 256 == 0
                            && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                        ggml_tensor_extra_cl_iq2_xxs * ex0 =
                            (ggml_tensor_extra_cl_iq2_xxs *)src0->extra;
                        const int M = ne01, N = ne11, K = ne00;
                        cl_context ctx_cl = backend_ctx->context;
                        cl_int err = CL_SUCCESS;

                        cl_buffer_region areg;
                        areg.origin = offset1;
                        areg.size   = (size_t)K * N * sizeof(float);
                        cl_mem a_sub = nullptr;
                        CL_CHECK((a_sub = clCreateSubBuffer(extra1->data_device, 0,
                            CL_BUFFER_CREATE_TYPE_REGION, &areg, &err), err));

                        const size_t n_blocks = (size_t)N * (K / 32);
                        backend_ctx->prealloc_moe_qa.allocate(ctx_cl, (size_t)N * K * sizeof(cl_char));
                        backend_ctx->prealloc_moe_da.allocate(ctx_cl, n_blocks * sizeof(cl_half));
                        backend_ctx->prealloc_moe_sa.allocate(ctx_cl, n_blocks * sizeof(cl_half));

                        cl_int tb = (cl_int)n_blocks;
                        cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
                        CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &a_sub));
                        CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
                        CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
                        CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
                        CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
                        size_t q_local[1]  = { 64 };
                        size_t q_global[1] = { (size_t)(((n_blocks + 63) / 64) * 64) };
                        backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

                        cl_kernel dk = backend_ctx->mul_mat.kernel_gemm_noshuffle_iq2_xxs_q8_1_dp4a;
                        int ai = 0;
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->iq2xxs_grid_img));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &ex0->qs));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &ex0->sas));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &ex0->d));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extrad->data_device));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_ulong), &offsetd));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &M));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &N));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &K));
                        size_t d_local[3]  = { 64, 1, 1 };
                        // columns per workgroup == the tile the program was COMPILED with;
                        // a literal here silently under-launches when that tile is narrowed
                        size_t d_global[3] = { 64, (size_t)CEIL_DIV(M, 64),
                                               (size_t)CEIL_DIV(N, backend_ctx->lowbit_dp4a_ts) };
                        backend_ctx->enqueue_ndrange_kernel(dk, 3, d_global, d_local, dst);

                        CL_CHECK(clReleaseMemObject(a_sub));
                        return;
                    }
                }

                // Plane-split decode GEMV (GGML_OPENCL_IQ2XXS_SOA). Must fire for
                // EVERY ne11 that reaches here -- the l4_lm kernel below would read the planes as AoS blocks.
                if (ggml_cl_iq2xxs_is_split(backend_ctx, src0)
                        && backend_ctx->mul_mat.kernel_mul_mv_iq2_xxs_f32_flat
                        && ne00 % 256 == 0
                        && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                    ggml_tensor_extra_cl_iq2_xxs * ex0 =
                        (ggml_tensor_extra_cl_iq2_xxs *)src0->extra;
                    cl_kernel fk = backend_ctx->mul_mat.kernel_mul_mv_iq2_xxs_f32_flat;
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
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->qs));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->sas));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->d));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extra1->data_device));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offset1));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extrad->data_device));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offsetd));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne00));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne01));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne10));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne0));
                
                    const size_t rows_wg = ggml_cl_iq2xxs_mv_r2() ? 128 : 64;
                    size_t f_global[3] = { CEIL_DIV((size_t)ne01, rows_wg) * 64,
                                           (size_t)ne11 * (size_t)nsg, 1 };
                    size_t f_local[3]  = { 64, (size_t)nsg, 1 };
                    backend_ctx->enqueue_ndrange_kernel(fk, 3, f_global, f_local, dst);
                    if (iq2xxs_y_img) { CL_CHECK(clReleaseMemObject(iq2xxs_y_img)); }
                    return;
                }

                kernel = backend_ctx->mul_mat.kernel_mul_mm_iq2_xxs_f32_l4_lm;
                nth0 = (backend_ctx->gpu_family == INTEL) ? 64 : backend_ctx->quant_lm_nth0; // Intel 8x8 microtile

                int batch_stride_a = ne00*ne01;
                int batch_stride_b = ne10*ne11;
                int batch_stride_d = ne0*ne1;

                CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
                CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
                CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
                CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne11));
                CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
                CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne10)); // stride_a
                CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne10)); // stride_b
                CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne01)); // stride_d
                CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &batch_stride_a));
                CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &batch_stride_b));
                CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_d));
                CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
                CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
                CL_CHECK(clSetKernelArg(kernel, 19, sizeof(cl_mem),   &backend_ctx->iq2xxs_grid_img));

                // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
                size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
                size_t local_work_size[] = {(size_t)nth0, 1, 1};

                backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
                return;
            }
            case GGML_TYPE_IQ2_XS: {
                if (ne11 < 32) {
                    break;
                }
                if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
                    break;
                }


                // Plane-split dp4a path (GGML_OPENCL_IQ2XS_SOA), the same
                // treatment as the other grid types: one grid entry is eight
                // values and so two dp4a operands, and the sign byte is computed
                // from the 7-bit code rather than read out of ksigns_iq2xs.
                {
                    if (ggml_cl_iq2xs_is_split(backend_ctx, src0)
                            && backend_ctx->mul_mat.kernel_gemm_noshuffle_iq2_xs_q8_1_dp4a
                            && ne00 % 256 == 0
                            && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                        ggml_tensor_extra_cl_iq2_xs * ex0 =
                            (ggml_tensor_extra_cl_iq2_xs *)src0->extra;
                        const int M = ne01, N = ne11, K = ne00;
                        cl_context ctx_cl = backend_ctx->context;
                        cl_int err = CL_SUCCESS;

                        cl_buffer_region areg;
                        areg.origin = offset1;
                        areg.size   = (size_t)K * N * sizeof(float);
                        cl_mem a_sub = nullptr;
                        CL_CHECK((a_sub = clCreateSubBuffer(extra1->data_device, 0,
                            CL_BUFFER_CREATE_TYPE_REGION, &areg, &err), err));

                        const size_t n_blocks = (size_t)N * (K / 32);
                        backend_ctx->prealloc_moe_qa.allocate(ctx_cl, (size_t)N * K * sizeof(cl_char));
                        backend_ctx->prealloc_moe_da.allocate(ctx_cl, n_blocks * sizeof(cl_half));
                        backend_ctx->prealloc_moe_sa.allocate(ctx_cl, n_blocks * sizeof(cl_half));

                        cl_int tb = (cl_int)n_blocks;
                        cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
                        CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &a_sub));
                        CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
                        CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
                        CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
                        CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
                        size_t q_local[1]  = { 64 };
                        size_t q_global[1] = { (size_t)(((n_blocks + 63) / 64) * 64) };
                        backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

                        cl_kernel dk = backend_ctx->mul_mat.kernel_gemm_noshuffle_iq2_xs_q8_1_dp4a;
                        int ai = 0;
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->iq2xs_grid_img));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &ex0->qs));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &ex0->sc));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &ex0->d));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extrad->data_device));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_ulong), &offsetd));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &M));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &N));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &K));
                        size_t d_local[3]  = { 64, 1, 1 };
                        // columns per workgroup == the tile the program was COMPILED with;
                        // a literal here silently under-launches when that tile is narrowed
                        size_t d_global[3] = { 64, (size_t)CEIL_DIV(M, 64),
                                               (size_t)CEIL_DIV(N, backend_ctx->lowbit_dp4a_ts) };
                        backend_ctx->enqueue_ndrange_kernel(dk, 3, d_global, d_local, dst);

                        CL_CHECK(clReleaseMemObject(a_sub));
                        return;
                    }
                }

                // Plane-split decode GEMV (GGML_OPENCL_IQ2XS_SOA). Must fire for
                // EVERY ne11 that reaches here -- the l4_lm kernel below would read the planes as AoS blocks.
                if (ggml_cl_iq2xs_is_split(backend_ctx, src0)
                        && backend_ctx->mul_mat.kernel_mul_mv_iq2_xs_f32_flat
                        && ne00 % 256 == 0
                        && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                    ggml_tensor_extra_cl_iq2_xs * ex0 =
                        (ggml_tensor_extra_cl_iq2_xs *)src0->extra;
                    cl_kernel fk = backend_ctx->mul_mat.kernel_mul_mv_iq2_xs_f32_flat;
                    const int nsg = backend_ctx->iq2xs_mv_nsg_eff;
                    cl_int ai = 0;
                    cl_uint iq2xs_y_off = 0;
                    cl_mem  iq2xs_y_img = ggml_cl_iq2xs_mv_aimg(backend_ctx)
                        ? ggml_cl_activation_image(backend_ctx, extra1->data_device, offset1, ne10, ne11, &iq2xs_y_off)
                        : nullptr;
                    cl_mem  iq2xs_y_arg = iq2xs_y_img ? iq2xs_y_img : backend_ctx->iq2xs_grid_img;
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &backend_ctx->iq2xs_grid_img));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),  &iq2xs_y_arg));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_uint), &iq2xs_y_off));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->qs));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->sc));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->d));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extra1->data_device));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offset1));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extrad->data_device));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offsetd));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne00));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne01));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne10));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne0));
                
                    const size_t rows_wg = ggml_cl_iq2xs_mv_r2() ? 128 : 64;
                    size_t f_global[3] = { CEIL_DIV((size_t)ne01, rows_wg) * 64,
                                           (size_t)ne11 * (size_t)nsg, 1 };
                    size_t f_local[3]  = { 64, (size_t)nsg, 1 };
                    backend_ctx->enqueue_ndrange_kernel(fk, 3, f_global, f_local, dst);
                    if (iq2xs_y_img) { CL_CHECK(clReleaseMemObject(iq2xs_y_img)); }
                    return;
                }

                kernel = backend_ctx->mul_mat.kernel_mul_mm_iq2_xs_f32_l4_lm;
                nth0 = (backend_ctx->gpu_family == INTEL) ? 64 : backend_ctx->quant_lm_nth0; // Intel 8x8 microtile

                int batch_stride_a = ne00*ne01;
                int batch_stride_b = ne10*ne11;
                int batch_stride_d = ne0*ne1;

                CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
                CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
                CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
                CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne11));
                CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
                CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne10)); // stride_a
                CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne10)); // stride_b
                CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne01)); // stride_d
                CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &batch_stride_a));
                CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &batch_stride_b));
                CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_d));
                CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
                CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
                CL_CHECK(clSetKernelArg(kernel, 19, sizeof(cl_mem),   &backend_ctx->iq2xs_grid_img));

                // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
                size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
                size_t local_work_size[] = {(size_t)nth0, 1, 1};

                backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
                return;
            }
            case GGML_TYPE_IQ2_S: {
                if (ne11 < 32) {
                    break;
                }
                if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
                    break;
                }

                // Plane-split dp4a path (GGML_OPENCL_IQ2S_SOA). One iq2s_grid
                // entry is EIGHT values, so it is two dp4a operands and a
                // 32-block needs only four lookups.
                {
                    if (ggml_cl_iq2s_is_split(backend_ctx, src0)
                            && backend_ctx->mul_mat.kernel_gemm_noshuffle_iq2_s_q8_1_dp4a
                            && ne00 % 256 == 0
                            && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                        ggml_tensor_extra_cl_iq2_s * ex0 =
                            (ggml_tensor_extra_cl_iq2_s *)src0->extra;
                        const int M = ne01, N = ne11, K = ne00;
                        cl_context ctx_cl = backend_ctx->context;
                        cl_int err = CL_SUCCESS;

                        cl_buffer_region areg;
                        areg.origin = offset1;
                        areg.size   = (size_t)K * N * sizeof(float);
                        cl_mem a_sub = nullptr;
                        CL_CHECK((a_sub = clCreateSubBuffer(extra1->data_device, 0,
                            CL_BUFFER_CREATE_TYPE_REGION, &areg, &err), err));

                        const size_t n_blocks = (size_t)N * (K / 32);
                        backend_ctx->prealloc_moe_qa.allocate(ctx_cl, (size_t)N * K * sizeof(cl_char));
                        backend_ctx->prealloc_moe_da.allocate(ctx_cl, n_blocks * sizeof(cl_half));
                        backend_ctx->prealloc_moe_sa.allocate(ctx_cl, n_blocks * sizeof(cl_half));

                        cl_int tb = (cl_int)n_blocks;
                        cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
                        CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &a_sub));
                        CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
                        CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
                        CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
                        CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
                        size_t q_local[1]  = { 64 };
                        size_t q_global[1] = { (size_t)(((n_blocks + 63) / 64) * 64) };
                        backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

                        cl_kernel dk = backend_ctx->mul_mat.kernel_gemm_noshuffle_iq2_s_q8_1_dp4a;
                        int ai = 0;
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->iq2s_grid_img));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &ex0->qs));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &ex0->sg));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &ex0->qh));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &ex0->sc));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &ex0->d));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extrad->data_device));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_ulong), &offsetd));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &M));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &N));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &K));
                        size_t d_local[3]  = { 64, 1, 1 };
                        // columns per workgroup == the tile the program was COMPILED with;
                        // a literal here silently under-launches when that tile is narrowed
                        size_t d_global[3] = { 64, (size_t)CEIL_DIV(M, 64),
                                               (size_t)CEIL_DIV(N, backend_ctx->lowbit_dp4a_ts) };
                        backend_ctx->enqueue_ndrange_kernel(dk, 3, d_global, d_local, dst);

                        CL_CHECK(clReleaseMemObject(a_sub));
                        return;
                    }
                }

                // Plane-split GEMV, for every ne11 the dp4a GEMM above declines.
                if (ggml_cl_iq2s_is_split(backend_ctx, src0)
                        && backend_ctx->mul_mat.kernel_mul_mv_iq2_s_f32_flat
                        && ne00 % 256 == 0
                        && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                    ggml_tensor_extra_cl_iq2_s * ex0 =
                        (ggml_tensor_extra_cl_iq2_s *)src0->extra;
                    cl_kernel fk = backend_ctx->mul_mat.kernel_mul_mv_iq2_s_f32_flat;
                    const int nsg = backend_ctx->iq2s_mv_nsg_eff;
                    cl_int ai = 0;
                    cl_uint iq2s_y_off = 0;
                    cl_mem  iq2s_y_img = ggml_cl_iq2s_mv_aimg(backend_ctx)
                        ? ggml_cl_activation_image(backend_ctx, extra1->data_device, offset1, ne10, ne11, &iq2s_y_off)
                        : nullptr;
                    cl_mem  iq2s_y_arg = iq2s_y_img ? iq2s_y_img : backend_ctx->iq2s_grid_img;
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &backend_ctx->iq2s_grid_img));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &iq2s_y_arg));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->qs));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->sg));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->qh));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->sc));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->d));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extra1->data_device));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offset1));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extrad->data_device));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offsetd));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne00));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne01));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne10));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne0));

                    const size_t rows_wg = ggml_cl_iq2s_mv_r2() ? 128 : 64;
                    size_t f_global[3] = { CEIL_DIV((size_t)ne01, rows_wg) * 64,
                                           (size_t)ne11 * (size_t)nsg, 1 };
                    size_t f_local[3]  = { 64, (size_t)nsg, 1 };
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_uint), &iq2s_y_off));
                    backend_ctx->enqueue_ndrange_kernel(fk, 3, f_global, f_local, dst);
                    if (iq2s_y_img) { CL_CHECK(clReleaseMemObject(iq2s_y_img)); }
                    return;
                }

                kernel = backend_ctx->mul_mat.kernel_mul_mm_iq2_s_f32_l4_lm;
                nth0 = (backend_ctx->gpu_family == INTEL) ? 64 : backend_ctx->quant_lm_nth0; // Intel 8x8 microtile

                int batch_stride_a = ne00*ne01;
                int batch_stride_b = ne10*ne11;
                int batch_stride_d = ne0*ne1;

                CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
                CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
                CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
                CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne11));
                CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
                CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne10)); // stride_a
                CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne10)); // stride_b
                CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne01)); // stride_d
                CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &batch_stride_a));
                CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &batch_stride_b));
                CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_d));
                CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
                CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
                CL_CHECK(clSetKernelArg(kernel, 19, sizeof(cl_mem),   &backend_ctx->iq2s_grid_img));

                // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
                size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
                size_t local_work_size[] = {(size_t)nth0, 1, 1};

                backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
                return;
            }
            case GGML_TYPE_IQ1_S: {
                if (ne11 < 32) {
                    break;
                }
                if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
                    break;
                }

                // Plane-split dp4a path (GGML_OPENCL_IQ1S_SOA). IQ1_S is the one
                // type whose non-integer term lines up with q8_1's own per-32
                // activation sums, so the GEMM takes prealloc_moe_sa directly.
                {
                    if (ggml_cl_iq1s_is_split(backend_ctx, src0)
                            && backend_ctx->mul_mat.kernel_gemm_noshuffle_iq1_s_q8_1_dp4a
                            && ne00 % 256 == 0
                            && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                        ggml_tensor_extra_cl_iq1_s * ex0 =
                            (ggml_tensor_extra_cl_iq1_s *)src0->extra;
                        const int M = ne01, N = ne11, K = ne00;
                        cl_context ctx_cl = backend_ctx->context;
                        cl_int err = CL_SUCCESS;

                        cl_buffer_region areg;
                        areg.origin = offset1;
                        areg.size   = (size_t)K * N * sizeof(float);
                        cl_mem a_sub = nullptr;
                        CL_CHECK((a_sub = clCreateSubBuffer(extra1->data_device, 0,
                            CL_BUFFER_CREATE_TYPE_REGION, &areg, &err), err));

                        const size_t n_blocks = (size_t)N * (K / 32);
                        backend_ctx->prealloc_moe_qa.allocate(ctx_cl, (size_t)N * K * sizeof(cl_char));
                        backend_ctx->prealloc_moe_da.allocate(ctx_cl, n_blocks * sizeof(cl_half));
                        backend_ctx->prealloc_moe_sa.allocate(ctx_cl, n_blocks * sizeof(cl_half));

                        cl_int tb = (cl_int)n_blocks;
                        cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
                        CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &a_sub));
                        CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
                        CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
                        CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
                        CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
                        size_t q_local[1]  = { 64 };
                        size_t q_global[1] = { (size_t)(((n_blocks + 63) / 64) * 64) };
                        backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

                        cl_kernel dk = backend_ctx->mul_mat.kernel_gemm_noshuffle_iq1_s_q8_1_dp4a;
                        int ai = 0;
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->iq1s_grid_img));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &ex0->qs));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &ex0->qh));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &ex0->d));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_sa.buffer));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extrad->data_device));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_ulong), &offsetd));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &M));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &N));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &K));
                        size_t d_local[3]  = { 64, 1, 1 };
                        // columns per workgroup == the tile the program was COMPILED with;
                        // a literal here silently under-launches when that tile is narrowed
                        size_t d_global[3] = { 64, (size_t)CEIL_DIV(M, 64),
                                               (size_t)CEIL_DIV(N, backend_ctx->lowbit_dp4a_ts) };
                        backend_ctx->enqueue_ndrange_kernel(dk, 3, d_global, d_local, dst);

                        CL_CHECK(clReleaseMemObject(a_sub));
                        return;
                    }
                }

                // Plane-split GEMV, for every ne11 the dp4a GEMM above declines.

                if (ggml_cl_iq1s_is_split(backend_ctx, src0)
                        && backend_ctx->mul_mat.kernel_mul_mv_iq1_s_f32_flat
                        && ne00 % 256 == 0
                        && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                    ggml_tensor_extra_cl_iq1_s * ex0 =
                        (ggml_tensor_extra_cl_iq1_s *)src0->extra;
                    cl_kernel fk = backend_ctx->mul_mat.kernel_mul_mv_iq1_s_f32_flat;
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
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->qs));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->qh));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->d));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extra1->data_device));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offset1));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extrad->data_device));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offsetd));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne00));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne01));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne10));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne0));

                    const size_t rows_wg = 64u * (size_t)ggml_cl_iq1s_mv_r();
                    size_t f_global[3] = { CEIL_DIV((size_t)ne01, rows_wg) * 64,
                                           (size_t)ne11 * (size_t)nsg, 1 };
                    size_t f_local[3]  = { 64, (size_t)nsg, 1 };
                    backend_ctx->enqueue_ndrange_kernel(fk, 3, f_global, f_local, dst);
                    if (iq1s_y_img) { CL_CHECK(clReleaseMemObject(iq1s_y_img)); }
                    return;
                }

                kernel = backend_ctx->mul_mat.kernel_mul_mm_iq1_s_f32_l4_lm;
                nth0 = (backend_ctx->gpu_family == INTEL) ? 64 : backend_ctx->quant_lm_nth0; // Intel 8x8 microtile

                int batch_stride_a = ne00*ne01;
                int batch_stride_b = ne10*ne11;
                int batch_stride_d = ne0*ne1;

                CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
                CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
                CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
                CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne11));
                CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
                CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne10)); // stride_a
                CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne10)); // stride_b
                CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne01)); // stride_d
                CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &batch_stride_a));
                CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &batch_stride_b));
                CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_d));
                CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
                CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
                CL_CHECK(clSetKernelArg(kernel, 19, sizeof(cl_mem),   &backend_ctx->iq1s_grid_img));

                // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
                size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
                size_t local_work_size[] = {(size_t)nth0, 1, 1};

                backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
                return;
            }
            case GGML_TYPE_IQ1_M: {
                if (ne11 < 32) {
                    break;
                }
                if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
                    break;
                }

                // Plane-split dp4a path (GGML_OPENCL_IQ1M_SOA). IQ1_M's delta is
                // per EIGHT weights, so unlike IQ1_S the q8_1 sums plane cannot
                // supply the sum(a) term; the GEMM builds per-8 sums during LDS
                // staging instead, the way q2_K builds per-16 ones.
                {
                    if (ggml_cl_iq1m_is_split(backend_ctx, src0)
                            && backend_ctx->mul_mat.kernel_gemm_noshuffle_iq1_m_q8_1_dp4a
                            && ne00 % 256 == 0
                            && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                        ggml_tensor_extra_cl_iq1_m * ex0 =
                            (ggml_tensor_extra_cl_iq1_m *)src0->extra;
                        const int M = ne01, N = ne11, K = ne00;
                        cl_context ctx_cl = backend_ctx->context;
                        cl_int err = CL_SUCCESS;

                        cl_buffer_region areg;
                        areg.origin = offset1;
                        areg.size   = (size_t)K * N * sizeof(float);
                        cl_mem a_sub = nullptr;
                        CL_CHECK((a_sub = clCreateSubBuffer(extra1->data_device, 0,
                            CL_BUFFER_CREATE_TYPE_REGION, &areg, &err), err));

                        const size_t n_blocks = (size_t)N * (K / 32);
                        backend_ctx->prealloc_moe_qa.allocate(ctx_cl, (size_t)N * K * sizeof(cl_char));
                        backend_ctx->prealloc_moe_da.allocate(ctx_cl, n_blocks * sizeof(cl_half));
                        backend_ctx->prealloc_moe_sa.allocate(ctx_cl, n_blocks * sizeof(cl_half));

                        cl_int tb = (cl_int)n_blocks;
                        cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
                        CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &a_sub));
                        CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
                        CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
                        CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
                        CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
                        size_t q_local[1]  = { 64 };
                        size_t q_global[1] = { (size_t)(((n_blocks + 63) / 64) * 64) };
                        backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

                        cl_kernel dk = backend_ctx->mul_mat.kernel_gemm_noshuffle_iq1_m_q8_1_dp4a;
                        int ai = 0;
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->iq1m_grid_img));
                        // when the biased path is off the kernel ignores this arg, but it
                        // still has to be a valid object
                        cl_mem bias_arg = backend_ctx->iq1m_bias_img
                                        ? backend_ctx->iq1m_bias_img : backend_ctx->iq1m_grid_img;
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &bias_arg));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &ex0->qs));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &ex0->qh));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &ex0->sc));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extrad->data_device));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_ulong), &offsetd));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &M));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &N));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &K));
                        size_t d_local[3]  = { 64, 1, 1 };
                        // columns per workgroup == the tile the program was COMPILED with;
                        // a literal here silently under-launches when that tile is narrowed
                        size_t d_global[3] = { 64, (size_t)CEIL_DIV(M, 64),
                                               (size_t)CEIL_DIV(N, backend_ctx->lowbit_dp4a_ts) };
                        backend_ctx->enqueue_ndrange_kernel(dk, 3, d_global, d_local, dst);

                        CL_CHECK(clReleaseMemObject(a_sub));
                        return;
                    }
                }

                // Plane-split GEMV, for every ne11 the dp4a GEMM above declines.
                if (ggml_cl_iq1m_is_split(backend_ctx, src0)
                        && backend_ctx->mul_mat.kernel_mul_mv_iq1_m_f32_flat
                        && ne00 % 256 == 0
                        && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                    ggml_tensor_extra_cl_iq1_m * ex0 =
                        (ggml_tensor_extra_cl_iq1_m *)src0->extra;
                    cl_kernel fk = backend_ctx->mul_mat.kernel_mul_mv_iq1_m_f32_flat;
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
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->qs));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->qh));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->sc));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extra1->data_device));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offset1));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extrad->data_device));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offsetd));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne00));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne01));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne10));
                    CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne0));

                    const size_t rows_wg = ggml_cl_iq1m_mv_r2() ? 128 : 64;
                    size_t f_global[3] = { CEIL_DIV((size_t)ne01, rows_wg) * 64,
                                           (size_t)ne11 * (size_t)nsg, 1 };
                    size_t f_local[3]  = { 64, (size_t)nsg, 1 };
                    backend_ctx->enqueue_ndrange_kernel(fk, 3, f_global, f_local, dst);
                    if (iq1m_y_img) { CL_CHECK(clReleaseMemObject(iq1m_y_img)); }
                    return;
                }

                kernel = backend_ctx->mul_mat.kernel_mul_mm_iq1_m_f32_l4_lm;
                nth0 = (backend_ctx->gpu_family == INTEL) ? 64 : backend_ctx->quant_lm_nth0; // Intel 8x8 microtile

                int batch_stride_a = ne00*ne01;
                int batch_stride_b = ne10*ne11;
                int batch_stride_d = ne0*ne1;

                CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
                CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
                CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
                CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne11));
                CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
                CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne10)); // stride_a
                CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne10)); // stride_b
                CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne01)); // stride_d
                CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &batch_stride_a));
                CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &batch_stride_b));
                CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_d));
                CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
                CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
                CL_CHECK(clSetKernelArg(kernel, 19, sizeof(cl_mem),   &backend_ctx->iq1m_grid_img));

                // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
                size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
                size_t local_work_size[] = {(size_t)nth0, 1, 1};

                backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
                return;
            }
            case GGML_TYPE_TQ1_0: {
                if (ne11 < 32) {
                    break;
                }
                if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
                    break;
                }

                kernel = backend_ctx->mul_mat.kernel_mul_mm_tq1_0_f32_l4_lm;
                nth0 = (backend_ctx->gpu_family == INTEL) ? 64 : backend_ctx->quant_lm_nth0; // Intel 8x8 microtile

                int batch_stride_a = ne00*ne01;
                int batch_stride_b = ne10*ne11;
                int batch_stride_d = ne0*ne1;

                CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
                CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
                CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
                CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne11));
                CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
                CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne10)); // stride_a
                CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne10)); // stride_b
                CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne01)); // stride_d
                CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &batch_stride_a));
                CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &batch_stride_b));
                CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_d));
                CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
                CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));

                // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
                size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
                size_t local_work_size[] = {(size_t)nth0, 1, 1};

                backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
                return;
            }
            case GGML_TYPE_IQ4_XS: {
                if (ne11 < 32) {
                    break;
                }
                if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
                    break;
                }

                // Plane-split dp4a path (GGML_OPENCL_IQ4XS_SOA=1). The weights were
                // converted to feature-major planes at upload, so the reads coalesce
                // across the 64 lanes -- which is what the AoS attempt below could not
                // do. Same predicate as the conversion, so the two cannot disagree.
                {
                    if (ggml_cl_iq4xs_is_split(backend_ctx, src0)
                            && backend_ctx->mul_mat.kernel_gemm_noshuffle_iq4_xs_q8_1_dp4a
                            && ne00 % 256 == 0
                            && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                        ggml_tensor_extra_cl_iq4_xs * ex0 =
                            (ggml_tensor_extra_cl_iq4_xs *)src0->extra;
                        const int M = ne01, N = ne11, K = ne00;
                        cl_context ctx_cl = backend_ctx->context;
                        cl_int err = CL_SUCCESS;

                        cl_buffer_region areg;
                        areg.origin = offset1;
                        areg.size   = (size_t)K * N * sizeof(float);
                        cl_mem a_sub = nullptr;
                        CL_CHECK((a_sub = clCreateSubBuffer(extra1->data_device, 0,
                            CL_BUFFER_CREATE_TYPE_REGION, &areg, &err), err));

                        const size_t n_blocks = (size_t)N * (K / 32);
                        backend_ctx->prealloc_moe_qa.allocate(ctx_cl, (size_t)N * K * sizeof(cl_char));
                        backend_ctx->prealloc_moe_da.allocate(ctx_cl, n_blocks * sizeof(cl_half));
                        backend_ctx->prealloc_moe_sa.allocate(ctx_cl, n_blocks * sizeof(cl_half));

                        cl_int tb = (cl_int)n_blocks;
                        cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
                        CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &a_sub));
                        CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
                        CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
                        CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
                        CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
                        size_t q_local[1]  = { 64 };
                        size_t q_global[1] = { (size_t)(((n_blocks + 63) / 64) * 64) };
                        backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

                        const bool use_wimg = ggml_cl_iq4xs_wimg_on(backend_ctx)
                            && ex0->q_img != nullptr
                            && backend_ctx->mul_mat.kernel_gemm_noshuffle_iq4_xs_q8_1_dp4a_wimg;
                        cl_kernel dk = use_wimg
                            ? backend_ctx->mul_mat.kernel_gemm_noshuffle_iq4_xs_q8_1_dp4a_wimg
                            : backend_ctx->mul_mat.kernel_gemm_noshuffle_iq4_xs_q8_1_dp4a;
                        int ai = 0;
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   use_wimg ? &ex0->q_img : &ex0->q));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &ex0->d));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &ex0->sh));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &ex0->sl));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extrad->data_device));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_ulong), &offsetd));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &M));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &N));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &K));
                        size_t d_local[3]  = { 64, 1, 1 };
                        // columns per workgroup == the tile the program was COMPILED with;
                        // a literal here silently under-launches when that tile is narrowed
                        size_t d_global[3] = { 64, (size_t)CEIL_DIV(M, 64),
                                               (size_t)CEIL_DIV(N, backend_ctx->lowbit_dp4a_ts) };
                        backend_ctx->enqueue_ndrange_kernel(dk, 3, d_global, d_local, dst);

                        CL_CHECK(clReleaseMemObject(a_sub));
                        return;
                    }
                }

                // dp4a (int8) path, OFF by default: measured slower than the
                // l4_lm kernel below and kept only as a correctness reference
                // for the SoA version that should replace it.
                //
                // It keeps the weights quantized (about 1.1 KB of local memory
                // for the q8_1 activations) instead of expanding them to f32
                // (16 KB), which is the right idea -- shape-matched on X2-90 the
                // SoA dp4a GEMMs beat l4_lm by 3-8x (out=17408x512: q4_K dp4a
                // 13.66 ms/call, q5_K 24.72, iq4_xs l4_lm 73.81).
                //
                // But reading the weights in their AoS block layout, the way the
                // CUDA MMQ loader does, does NOT carry over to Adreno: every lane
                // owns one row and strides by nb01, so the weight reads never
                // coalesce. Measured 67.29 ms/call against 53.42 for l4_lm on the
                // same tensors, i.e. 26% slower and ~5-10x off the SoA kernels.
                // That feature-major SoA layout is exactly what the noshuffle
                // upload path exists to provide; IQ4_XS needs one of its own
                // (its SoA form is 144 bytes per 256 weights against 136 packed,
                // so it cannot reuse the in-place subbuffer trick).
                //
                // Enable with GGML_OPENCL_IQ4XS_DENSE_DP4A=1 to re-measure.
                {
                    static const char * iq4xs_dp4a_env = getenv("GGML_OPENCL_IQ4XS_DENSE_DP4A");
                    const bool iq4xs_dp4a_on = iq4xs_dp4a_env && atoi(iq4xs_dp4a_env) != 0;
                    if (iq4xs_dp4a_on && backend_ctx->mul_mat.kernel_mul_mm_iq4_xs_q8_1_dp4a
                            && ne00 % 256 == 0
                            && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                        const int M = ne01, N = ne11, K = ne00;
                        cl_context ctx_cl = backend_ctx->context;
                        cl_int err = CL_SUCCESS;

                        cl_buffer_region areg;
                        areg.origin = offset1;
                        areg.size   = (size_t)K * N * sizeof(float);
                        cl_mem a_sub = nullptr;
                        CL_CHECK((a_sub = clCreateSubBuffer(extra1->data_device, 0,
                            CL_BUFFER_CREATE_TYPE_REGION, &areg, &err), err));

                        const size_t n_blocks = (size_t)N * (K / 32);
                        backend_ctx->prealloc_moe_qa.allocate(ctx_cl, (size_t)N * K * sizeof(cl_char));
                        backend_ctx->prealloc_moe_da.allocate(ctx_cl, n_blocks * sizeof(cl_half));
                        backend_ctx->prealloc_moe_sa.allocate(ctx_cl, n_blocks * sizeof(cl_half));

                        cl_int tb = (cl_int)n_blocks;
                        cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
                        CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &a_sub));
                        CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
                        CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
                        CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
                        CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
                        size_t q_local[1]  = { 64 };
                        size_t q_global[1] = { (size_t)(((n_blocks + 63) / 64) * 64) };
                        backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

                        const cl_ulong nb01_dp = src0->nb[1];
                        cl_kernel dk = backend_ctx->mul_mat.kernel_mul_mm_iq4_xs_q8_1_dp4a;
                        int ai = 0;
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0->data_device));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_ulong), &offset0));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extrad->data_device));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_ulong), &offsetd));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &M));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &N));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &K));
                        CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_ulong), &nb01_dp));
                        size_t d_local[3]  = { 64, 1, 1 };
                        // columns per workgroup == the tile the program was COMPILED with;
                        // a literal here silently under-launches when that tile is narrowed
                        size_t d_global[3] = { 64, (size_t)CEIL_DIV(M, 64),
                                               (size_t)CEIL_DIV(N, backend_ctx->lowbit_dp4a_ts) };
                        backend_ctx->enqueue_ndrange_kernel(dk, 3, d_global, d_local, dst);

                        CL_CHECK(clReleaseMemObject(a_sub));
                        return;
                    }
                }

                    // Plane-split decode GEMV (GGML_OPENCL_IQ4XS_SOA=1). The weights are
                    // feature-major, so one work item per output row makes a wave's read
                    // one contiguous run. Must fire for EVERY ne11 the dp4a GEMM declines
                    // -- the AoS kernels below would read the planes as blocks.
                    if (ggml_cl_iq4xs_is_split(backend_ctx, src0)
                            && backend_ctx->mul_mat.kernel_mul_mv_iq4_xs_f32_flat
                            && ne00 % 256 == 0
                            && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                        ggml_tensor_extra_cl_iq4_xs * ex0 =
                            (ggml_tensor_extra_cl_iq4_xs *)src0->extra;
                        const bool mv_wimg = ggml_cl_iq4xs_mv_wimg_on(backend_ctx)
                            && ex0->q_img != nullptr
                            && backend_ctx->mul_mat.kernel_mul_mv_iq4_xs_f32_flat_wimg;
                        cl_kernel fk = mv_wimg
                            ? backend_ctx->mul_mat.kernel_mul_mv_iq4_xs_f32_flat_wimg
                            : backend_ctx->mul_mat.kernel_mul_mv_iq4_xs_f32_flat;
                        const int nsg = backend_ctx->iq4xs_mv_nsg_eff;
                        cl_int ai = 0;
                        cl_uint iq4xs_y_off = 0;
                        cl_mem  iq4xs_y_img = ggml_cl_iq4xs_mv_aimg(backend_ctx)
                            ? ggml_cl_activation_image(backend_ctx, extra1->data_device, offset1, ne10, ne11, &iq4xs_y_off)
                            : nullptr;
                        cl_mem  iq4xs_y_arg = iq4xs_y_img ? iq4xs_y_img : backend_ctx->iq1s_grid_img;
                        CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),  &iq4xs_y_arg));
                        CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_uint), &iq4xs_y_off));
                        CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   mv_wimg ? &ex0->q_img : &ex0->q));
                        CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->d));
                        CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->sh));
                        CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->sl));
                        CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extra1->data_device));
                        CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offset1));
                        CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extrad->data_device));
                        CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offsetd));
                        CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne00));
                        CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne01));
                        CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne10));
                        CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne0));

                        const size_t rows_wg = ggml_cl_iq4xs_mv_r4() ? 256
                                             : ggml_cl_iq4xs_mv_r2() ? 128 : 64;
                        size_t f_global[3] = { CEIL_DIV((size_t)ne01, rows_wg) * 64,
                                               (size_t)ne11 * (size_t)nsg, 1 };
                        size_t f_local[3]  = { 64, (size_t)nsg, 1 };
                        backend_ctx->enqueue_ndrange_kernel(fk, 3, f_global, f_local, dst);
                        if (iq4xs_y_img) { CL_CHECK(clReleaseMemObject(iq4xs_y_img)); }
                        return;
                    }

                kernel = backend_ctx->mul_mat.kernel_mul_mm_iq4_xs_f32_l4_lm;
                nth0 = (backend_ctx->gpu_family == INTEL) ? 64 : backend_ctx->quant_lm_nth0; // Intel 8x8 microtile

                int batch_stride_a = ne00*ne01;
                int batch_stride_b = ne10*ne11;
                int batch_stride_d = ne0*ne1;

                CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
                CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
                CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
                CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne11));
                CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
                CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne10)); // stride_a
                CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne10)); // stride_b
                CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne01)); // stride_d
                CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &batch_stride_a));
                CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &batch_stride_b));
                CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_d));
                CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
                CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));

                // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
                size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
                size_t local_work_size[] = {(size_t)nth0, 1, 1};

                backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
                return;
            }
            case GGML_TYPE_Q2_K: {
                // a split weight cannot be read as AoS blocks by the kernel below
                if (ggml_cl_mul_mat_kquant_plane(backend_ctx, src0, src1, dst,
                        extra1, extrad, offset1, offsetd,
                        ne00, ne01, ne02, ne03, ne10, ne11, ne12, ne13, ne0, ne1)) {
                    return;
                }
                if (ne11 < 32) {
                    break;
                }
                if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
                    break;
                }

                kernel = backend_ctx->mul_mat.kernel_mul_mm_q2_k_f32_l4_lm;
                nth0 = (backend_ctx->gpu_family == INTEL) ? 64 : backend_ctx->quant_lm_nth0; // Intel 8x8 microtile

                int batch_stride_a = ne00*ne01;
                int batch_stride_b = ne10*ne11;
                int batch_stride_d = ne0*ne1;

                CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
                CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
                CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
                CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne11));
                CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
                CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne10)); // stride_a
                CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne10)); // stride_b
                CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne01)); // stride_d
                CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &batch_stride_a));
                CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &batch_stride_b));
                CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_d));
                CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
                CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));

                // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
                size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
                size_t local_work_size[] = {(size_t)nth0, 1, 1};

                backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
                return;
            }
            case GGML_TYPE_Q3_K: {
                // a split weight cannot be read as AoS blocks by the kernel below
                if (ggml_cl_mul_mat_kquant_plane(backend_ctx, src0, src1, dst,
                        extra1, extrad, offset1, offsetd,
                        ne00, ne01, ne02, ne03, ne10, ne11, ne12, ne13, ne0, ne1)) {
                    return;
                }
                if (ne11 < 32) {
                    break;
                }
                if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
                    break;
                }

                kernel = backend_ctx->mul_mat.kernel_mul_mm_q3_k_f32_l4_lm;
                nth0 = (backend_ctx->gpu_family == INTEL) ? 64 : backend_ctx->quant_lm_nth0; // Intel 8x8 microtile

                int batch_stride_a = ne00*ne01;
                int batch_stride_b = ne10*ne11;
                int batch_stride_d = ne0*ne1;

                CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
                CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
                CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
                CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne11));
                CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
                CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne10)); // stride_a
                CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne10)); // stride_b
                CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne01)); // stride_d
                CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &batch_stride_a));
                CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &batch_stride_b));
                CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_d));
                CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
                CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));

                // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
                size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
                size_t local_work_size[] = {(size_t)nth0, 1, 1};

                backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
                return;
            }
            case GGML_TYPE_Q4_K: {
                if (ne11 < 32) {
                    break;
                }
                if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
                    break;
                }

                kernel = backend_ctx->mul_mat.kernel_mul_mm_q4_k_f32_l4_lm;
                // (BM*BN)/(TM*TN): Intel uses an 8x8 microtile (WG=64), others 4x8 (WG=128)
                nth0 = (backend_ctx->gpu_family == INTEL) ? 64 : backend_ctx->quant_lm_nth0;

                int batch_stride_a = ne00*ne01;
                int batch_stride_b = ne10*ne11;
                int batch_stride_d = ne0*ne1;

                CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q4_K->q));
                CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q4_K->s));
                CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0_q4_K->d));
                CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra0_q4_K->dm));
                CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne02));
                CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne11));
                CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne12));
                CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne10)); // stride_a
                CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne10)); // stride_b
                CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne01)); // stride_d
                CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_a));
                CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &batch_stride_b));
                CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &batch_stride_d));
                CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &r2));
                CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),      &r3));

                // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
                size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
                size_t local_work_size[] = {(size_t)nth0, 1, 1};

                backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
                return;
            }
            case GGML_TYPE_Q5_K: {
                if (ne11 < 32) {
                    break;
                }
                if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
                    break;
                }

                kernel = backend_ctx->mul_mat.kernel_mul_mm_q5_k_f32_l4_lm;
                nth0 = (backend_ctx->gpu_family == INTEL) ? 64 : backend_ctx->quant_lm_nth0; // Intel 8x8 microtile

                int batch_stride_a = ne00*ne01;
                int batch_stride_b = ne10*ne11;
                int batch_stride_d = ne0*ne1;

                CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q5_K->q));
                CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q5_K->qh));
                CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0_q5_K->s));
                CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra0_q5_K->d));
                CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra0_q5_K->dm));
                CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne02));
                CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne11));
                CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne12));
                CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne10)); // stride_a
                CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne10)); // stride_b
                CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne01)); // stride_d
                CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &batch_stride_a));
                CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &batch_stride_b));
                CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &batch_stride_d));
                CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),      &r2));
                CL_CHECK(clSetKernelArg(kernel, 21, sizeof(int),      &r3));

                // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
                size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
                size_t local_work_size[] = {(size_t)nth0, 1, 1};

                backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
                return;
            }
            case GGML_TYPE_Q6_K: {
                if (ne11 < 32) {
                    break;
                }
                if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
                    break;
                }

                kernel = backend_ctx->mul_mat.kernel_mul_mm_q6_k_f32_l4_lm;
                nth0 = backend_ctx->quant_lm_nth0; // (BM*BN)/(TM*TN), see GGML_OPENCL_LM_*

                int batch_stride_a = ne00*ne01;
                int batch_stride_b = ne10*ne11;
                int batch_stride_d = ne0*ne1;

                CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q6_K->ql));
                CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q6_K->qh));
                CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0_q6_K->s));
                CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra0_q6_K->d));
                CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne02));
                CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne11));
                CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne12));
                CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne10)); // stride_a
                CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne10)); // stride_b
                CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne01)); // stride_d
                CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_a));
                CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &batch_stride_b));
                CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &batch_stride_d));
                CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &r2));
                CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),      &r3));

                // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
                size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
                size_t local_work_size[] = {(size_t)nth0, 1, 1};

                backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
                return;
            }
            default:
                break;
        }
    }

    if (src0t == GGML_TYPE_F16 && src1t == GGML_TYPE_F32 &&
        src0->ne[1] > 32 &&   // M > 32
        src1->ne[1] > 32 &&   // N > 32
        src0->ne[0] > 32 &&   // K > 32
        src0->ne[2] == 1 && src0->ne[3] == 1 &&
        src1->ne[2] == 1 && src1->ne[3] == 1 &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(src1) &&
        backend_ctx->mul_mat.kernel_mul_mat_f16_f32_tiled != NULL) {
        ggml_cl_mul_mat_f16_f32_tiled(backend, src0, src1, dst);
        return;
    }

    // mul_mv_q4_0_f32_1d_{8x,16x}_flat do not build on Adreno compilers older than
    // E031.38.11 and are skipped at load, but this dispatch selected them regardless, so the
    // first q4_0 GEMM died with CL_INVALID_KERNEL. Fall through to the general path instead.
    const bool have_q4_0_flat_gemm =
        src0t != GGML_TYPE_Q4_0 ||
        (backend_ctx->gpu_family == ADRENO ? backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_1d_8x_flat  != nullptr :
         backend_ctx->gpu_family == INTEL  ? backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_1d_16x_flat != nullptr : true);

    if (!ggml_is_transposed(src0) &&
        !ggml_is_transposed(src1) &&
        src1t == GGML_TYPE_F32 &&
        ne00%32 == 0 &&
        have_q4_0_flat_gemm &&
        ne11 > 2) {
#ifdef GGML_OPENCL_SOA_Q
        // Set up kernel.
        switch(src0t) {
            case GGML_TYPE_Q4_0:
                // This should have been satisfied.
                GGML_ASSERT(ne11 == ne1);
                GGML_ASSERT(ne01 == ne0);

                if (backend_ctx->gpu_family == INTEL) {
                    nth0 = 16;
                    nth1 = 1;

                    kernel = backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_1d_16x_flat;
                } else if (backend_ctx->gpu_family == ADRENO) {
                    nth0 = 64;
                    nth1 = 1;

                    kernel = backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_1d_8x_flat;
                } else {
                    GGML_ASSERT(false && "TODO: Unknown GPU");
                }

                CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q4_0->q));
                CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q4_0->d));
                CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
                CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne10));
                CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
                CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne0));
                CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne1));
                CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &r2));
                CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &r3));
                break;
            default:
                break;
        }

        // Launch kernel.
        if (src0t == GGML_TYPE_Q4_0) {
            size_t global_work_size[] = {(size_t)(ne01 + 7)/8*nth0, (size_t)ne11*nth1, (size_t)ne12*ne13};
            size_t local_work_size[] = {(size_t)nth0, (size_t)nth1, 1};

            if (backend_ctx->gpu_family == INTEL) {
                // Set global size for Intel. It uses 16x output values.
                global_work_size[0] = (size_t)(ne01 + 15)/16*nth0;
                global_work_size[1] = (size_t)ne11*nth1;
                global_work_size[2] = (size_t)ne12*ne13;
            }

            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
            return;
        }
#else // GGML_OPENCL_SOA_Q
        // TODO: add block_q4_0 variant.
#endif // GGML_OPENCL_SOA_Q
    }

    // use custom matrix x vector kernel
    bool use_f16_mrow = false;
    switch (src0t) {
        case GGML_TYPE_F32:
            //GGML_ASSERT(ne02 == ne12);
            GGML_ASSERT(src1t == GGML_TYPE_F32);
            kernel = backend_ctx->mul_mat.kernel_mul_mat_f32_f32;
            if (f32_use_mv && backend_ctx->mul_mat.kernel_mul_mv_f32_f32_r2 != nullptr) {
                kernel = backend_ctx->mul_mat.kernel_mul_mv_f32_f32_r2;
            }
            nrows = 4;

            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 32;
                nth1 = 1;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 1;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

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
            break;
        case GGML_TYPE_F16:
            //GGML_ASSERT(ne02 == ne12);
            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 32;
                nth1 = 1;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 1;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            if (src1t == GGML_TYPE_F32) {
                // heuristic for packing more work for Adreno
                const bool adreno_use_lane_split =
                    backend_ctx->gpu_family == ADRENO &&
                    ne11 == 1 &&
                    ne01 >= 8 &&
                    ne00 % 4 == 0 &&
                    r3 == 1 && r2 >= 1 && r2 <= 8 &&
                    (ne12 % r2) == 0;

                // GGML_OPENCL_MM_F16_COL=0 goes back to the lane-split kernels
                // here it is on by default on A6X only, =1 turns it on for the other Adreno
                static const char * mm_f16_col_env = getenv("GGML_OPENCL_MM_F16_COL");
                const bool mm_f16_col_on = (mm_f16_col_env && mm_f16_col_env[0]) ? mm_f16_col_env[0] != '0' :
                                           backend_ctx->adreno_gen == ADRENO_GPU_GEN::A6X;

                if (ne11 * ne12 < 4) {
                    // Decode (single token): the legacy _1row runs one 64-lane
                    // subgroup per WG (one output row), which under-utilizes BW.
                    // Route the wide f16 weight matmuls (attn proj + lm_head) to the
                    // multi-row variant: MROW rows per WG -> more loads in flight +
                    // activation staged once in __local. ne00<=8192 bounds the LDS.
                    // The mrow kernels launch a 64-lane (Adreno subgroup) x MROW WG
                    // = 1024 work-items, over Intel's 512 max -> CL_INVALID_WORK_GROUP_SIZE.
                    // They also reduce within a 64-wide subgroup. Skip on Intel.
                    if (backend_ctx->f16_mrow && backend_ctx->gpu_family != INTEL &&
                        backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow != nullptr &&
                        ne00 >= 128 && ne01 >= 8 && ne00 % 4 == 0 && ne00 <= 8192) {
                        // The register-blocked / half8 variants cast the src0 row pointer to
                        // half4 / half8 (8- and 16-byte loads) with no scalar fallback inside
                        // the kernel. ne00 % 4 == 0 constrains the element count per row, NOT
                        // the byte stride between rows: a permuted or strided src0 (or a view
                        // at an odd offset) can leave nb01/nb02/nb03 unaligned. Only take them
                        // when every row this dispatch touches is aligned; the base mrow kernel
                        // re-checks per row and falls back to its scalar loop.
                        const cl_ulong row_addr_bits = offset0 | nb01 | nb02 | nb03;
                        const bool aligned8  = (row_addr_bits & 7)  == 0;
                        const bool aligned16 = (row_addr_bits & 15) == 0;

                        // Register-blocked variants: each subgroup does RPT rows (more
                        // weight loads in flight per lane -> higher streaming BW).
                        // 8/16 use half8 (128-bit) loads (gated on ne00 % 8 == 0).
                        const int rpt = backend_ctx->f16_mrow_rpt;
                        if (rpt == 16 && ne00 % 8 == 0 && aligned16 && backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow_h8r2 != nullptr) {
                            kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow_h8r2;
                        } else if (rpt == 8 && ne00 % 8 == 0 && aligned16 && backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow_h8 != nullptr) {
                            kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow_h8;
                        } else if (rpt == 4 && aligned8 && backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow_r4 != nullptr) {
                            kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow_r4;
                        } else if (rpt == 2 && aligned8 && backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow_r2 != nullptr) {
                            kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow_r2;
                        } else {
                            kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow;
                        }
                        use_f16_mrow = true;
                    } else {
                        kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_1row;
                    }
                } else if (mm_f16_col_on && adreno_use_lane_split && r2 == 2 && ne00 >= 64 && ne01 % 16 == 0 &&
                           ((offset0 | nb01 | nb02 | nb03) & 7) == 0 && ((offset1 | nb12 | nb13) & 15) == 0) {
                    kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_col;
                    nrows  = 1;
                } else if (adreno_use_lane_split && ne00 >= 64 && ne00 <= 128) {
                    kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_dr_lq;
                    nrows  = 1;
                } else if (adreno_use_lane_split && r2 >= 2 && ne00 > 128 && ne00 <= 256) {
                    kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_dr_ls;
                    nrows  = 1;
                } else if (ne00 >= 128 && ne01 >= 8 && ne00%4 == 0) {
                    // Multi-output decode variants when Q is a single row:
                    //   - x8 (Q cached in __local): fast path for KQ where
                    //     ne00 = DK <= nth0*4 fits the per-WG Q cache.
                    //   - y8 (streaming Q from global): fallback for KQV
                    //     where ne00 = n_kv is large (> 256). Adreno L1
                    //     absorbs the 8× Q-read redundancy across the 8
                    //     outputs in the WG.
                    // Biggest win at long context where the KQ/KQV launches
                    // ~262K WGs each with a single mad.
                    // Diagnostic: GGML_OPENCL_MM_F16_FORCE_L4=1 bypasses _x8/_y8 multi-output
                    // variants and forces the original _l4 kernel. Used to bisect Qwen3.6-35B-A3B
                    // baseline drift between 940c1ef5f and ff90e9a95 (11.13 → 8.38 t/s at d=16k).
                    static const char * mm_force_l4_env = getenv("GGML_OPENCL_MM_F16_FORCE_L4");
                    static const bool mm_force_l4_on = (mm_force_l4_env != nullptr && mm_force_l4_env[0] != '0');
                    const bool can_multi_out = !mm_force_l4_on && ne11 == 1 && ne01 >= 64 && ne01 % 8 == 0;
                    // Opt-in: GGML_OPENCL_MM_KQ_PAIR=1 swaps _x8 for the
                    // paired-K-row variant that doubles per-wave-cycle
                    // memory-issue parallelism at DK in [128, 256]. Held
                    // behind env var (no long-ctx win on Qwen3-30B-A3B).
                    static const char * mm_kq_pair_env = getenv("GGML_OPENCL_MM_KQ_PAIR");
                    static const bool mm_kq_pair_on = (mm_kq_pair_env != nullptr && mm_kq_pair_env[0] != '0');
                    // Opt-in: GGML_OPENCL_MM_KQ_GQA=1 swaps _x8 for the
                    // GQA-coalesced variant that reads each K-row once and
                    // emits gqa_ratio outputs. Specialized for DK=128, r2=8,
                    // r3=1 (Qwen3-30B-A3B / Qwen3-4B / Qwen3.6-A3B shape).
                    // +35% tg128 @ d=16k, +30% @ d=8k, +20% @ d=4k on Qwen3-30B-A3B.
                    static const char * mm_kq_gqa_env = getenv("GGML_OPENCL_MM_KQ_GQA");
                    static const bool mm_kq_gqa_on = (mm_kq_gqa_env != nullptr && mm_kq_gqa_env[0] != '0');
                    // GGML_OPENCL_MM_KQV_GQA swaps _y8 for the GQA-coalesced KQV
                    // (r2=8/r3=1) that reads each V slab once per K-head and emits
                    // all r2 Q-heads. y8_gqa is DV-agnostic. Default-on for the r2=8
                    // GQA shapes DV in {128,256}, paired with the decode KQ image
                    // above: Qwen3.6 (DV=256) +49% combined; Qwen3-30B-A3B (DV=128)
                    // +254% combined tg@16k. Opt out with =0.
                    static const char * mm_kqv_gqa_env = getenv("GGML_OPENCL_MM_KQV_GQA");
                    const bool mm_kqv_gqa_off = (mm_kqv_gqa_env != nullptr && mm_kqv_gqa_env[0] == '0');
                    // Minimum n_kv for the coalesced KQV to pay off (see the gate below).
                    // GGML_OPENCL_MM_KQV_GQA_MIN_KV retunes it per device.
                    // The Adreno 850 crosses over much earlier than the X2-90: per call,
                    // n_kv 1024 42 -> 36 us, 4096 170 -> 80 us (512 is 28 -> 30).
                    static const int mm_kqv_gqa_min_kv = [backend_ctx]{
                        static const char * const e = getenv("GGML_OPENCL_MM_KQV_GQA_MIN_KV");
                        const int v = (e && e[0]) ? atoi(e) : 0;
                        return v > 0 ? v : (adreno_art_compiler_quirks(backend_ctx) ? 1024 : 8192);
                    }();
                    if (can_multi_out && (ne01 % 16) == 0 && ne00 == 128 && r2 == 8 && r3 == 1 && mm_kq_gqa_on &&
                        backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa4 != nullptr) {
                        kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa4;
                        nrows = 1;
                    } else if (can_multi_out && ne00 <= 256 && mm_kq_pair_on &&
                        backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_pair != nullptr) {
                        kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_pair;
                        nrows = 1;
                    } else if (can_multi_out && ne00 <= nth0*4 &&
                        backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8 != nullptr) {
                        kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8;
                        nrows = 1;
                    } else if (can_multi_out && r2 == 8 && r3 == 1 &&
                        (ne01 == 128 || ne01 == 256) && !mm_kqv_gqa_off &&
                        backend_ctx->adreno_gen != ADRENO_GPU_GEN::A7X && // wrong results on the 740
                        ne00 >= mm_kqv_gqa_min_kv &&
                        backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_y8_gqa != nullptr) {
                        // y8_gqa is DV-agnostic (emits 8 DV-rows/WG over ne01/8
                        // WGs, streams ne00 = n_kv); DV in {128,256} (Qwen3-30B /
                        // Qwen3.6), paired with the decode KQ image.
                        //
                        // Depth-gated: coalescing V across the 8 Q-heads only pays
                        // once the V slab is large enough to amortize the wider
                        // per-WG footprint. Measured on Qwen3-30B-A3B (X2-90, fa=0,
                        // tg64) vs the stock y8 kernel: n_kv 2048 -7.6%, 4096 -5.2%,
                        // 8192 +0.6%, 16384 +7.3%. Enable from n_kv >= 8192.
                        kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_y8_gqa;
                        nrows = 1;
                    } else if (can_multi_out &&
                        backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_y8 != nullptr) {
                        kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_y8;
                        nrows = 1;
                    } else if (ne11 == 1) {
                        // Decode shapes that don't satisfy the x8/y8 row
                        // constraints (ne01 < 64 or ne01 % 8 != 0) fall back to
                        // upstream's 4-output _dr kernel.
                        kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_dr;
                        nrows  = 1; // not used by this kernel
                    } else {
                        kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4;
                        nrows = ne11;
                    }
                } else {
                    kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32;
                    nrows = 4;
                }
            } else {
                kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f16;
                nrows = 4;
            }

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
            if (use_f16_mrow) {
                const int MROW = 16; // must match MROW in mul_mv_f16_f32_mrow.cl
                // rows-per-subgroup multiplier for the selected variant:
                //   1/2/4 -> half4 register blocking; 8 -> half8(1 row); 16 -> half8(2 rows)
                const int rpt = backend_ctx->f16_mrow_rpt;
                int rmul;
                if (rpt == 16)      rmul = (ne00 % 8 == 0) ? 2 : 1;
                else if (rpt == 8)  rmul = 1;
                else                rmul = rpt; // 1,2,4
                const int rows_per_wg = MROW * rmul;
                // __local activation buffer: ne00 floats, rounded up for float4 access
                CL_CHECK(clSetKernelArg(kernel, 24, sizeof(float) * ((ne00 + 3) / 4 * 4), nullptr));
                size_t mrow_global[] = { (size_t)((ne01 + rows_per_wg - 1) / rows_per_wg) * 64, (size_t)ne11 * MROW, (size_t)ne12 * ne13 };
                size_t mrow_local[]  = { 64, (size_t)MROW, 1 };
                backend_ctx->enqueue_ndrange_kernel(kernel, 3, mrow_global, mrow_local, dst);
                return;
            }
            break;
        case GGML_TYPE_Q1_0: {
#ifdef GGML_OPENCL_SOA_Q
            kernel = backend_ctx->mul_mat.kernel_mul_mv_q1_0_f32_flat;

            // nth0 - subgroup size
            // nth1 - number of subgroups per workgroup
            // ndst - number of output values per workgroup = output per subgroup * number of subgroups
            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 2;
                ndst = nth1*4;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 2;
                ndst = nth1*4;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q1_0->q));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q1_0->d));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
#else
            kernel = backend_ctx->mul_mat.kernel_mul_mv_q1_0_f32;

            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 2;
                ndst = nth1*4;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 2;
                ndst = nth1*4;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
#endif // GGML_OPENCL_SOA_Q
            break;
        }
        case GGML_TYPE_Q4_0:
            // This should have been satisfied.
            GGML_ASSERT(ne11 == ne1);
            GGML_ASSERT(ne01 == ne0);

#ifdef GGML_OPENCL_SOA_Q
            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 1;

                kernel = backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_8x_flat;
                ndst = 8;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 1;

                kernel = backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_8x_flat;
                ndst =8;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q4_0->q));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q4_0->d));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne10));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &r3));
#else // GGML_OPENCL_SOA_Q
            if (backend_ctx->gpu_family == INTEL) {
                // Use 1D local size. Each workgroup is a SIMD group. Each SIMD
                // group produces N_DST (4 for Q4_0 kernel) values in the result.
                // The number of workgroups on dim 0 (the leading dimension) is
                // the nearest multiple of 4 that covers ne0 (equals ne01).
                nth0 = 16;
                nth1 = 1;

                kernel = backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32;
                ndst = 4;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 1;

                kernel = backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_v;
                ndst = 4;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne10));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &r3));
#endif // GGML_OPENCL_SOA_Q
            break;
        case GGML_TYPE_Q4_1: {
#ifdef GGML_OPENCL_SOA_Q
            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 1;
                ndst = 4;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 1;
                ndst = 4;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            kernel = backend_ctx->mul_mat.kernel_mul_mv_q4_1_f32_flat;

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q4_1->q));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q4_1->d));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0_q4_1->m));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne02));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne10));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &r3));
#else
            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 1;
                ndst = 4;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 1;
                ndst = 4;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            kernel = backend_ctx->mul_mat.kernel_mul_mv_q4_1_f32;

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne10));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &r3));
#endif // GGML_OPENCL_SOA_Q
            break;
        }
        case GGML_TYPE_Q5_0: {
#ifdef GGML_OPENCL_SOA_Q
            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 1;
                ndst = 4;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 1;
                ndst = 4;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            kernel = backend_ctx->mul_mat.kernel_mul_mv_q5_0_f32_flat;

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q5_0->qs));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q5_0->qh));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0_q5_0->d));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne02));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne10));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &r3));
#else
            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 1;
                ndst = 4;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 1;
                ndst = 4;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            kernel = backend_ctx->mul_mat.kernel_mul_mv_q5_0_f32;

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne10));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &r3));
#endif // GGML_OPENCL_SOA_Q
            break;
        }
        case GGML_TYPE_Q5_1: {
#ifdef GGML_OPENCL_SOA_Q
            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 1;
                ndst = 4;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 1;
                ndst = 4;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            kernel = backend_ctx->mul_mat.kernel_mul_mv_q5_1_f32_flat;

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q5_1->qs));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q5_1->qh));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0_q5_1->d));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra0_q5_1->m));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne02));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne10));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &r3));
#else
            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 1;
                ndst = 4;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 1;
                ndst = 4;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            kernel = backend_ctx->mul_mat.kernel_mul_mv_q5_1_f32;

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne10));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &r3));
#endif // GGML_OPENCL_SOA_Q
            break;
        }
        case GGML_TYPE_Q8_0: {
#ifdef GGML_OPENCL_SOA_Q
            kernel = backend_ctx->mul_mat.kernel_mul_mv_q8_0_f32_flat;

            // nth0 - subgroup size
            // nth1 - number of subgroups per workgroup
            // ndst - number of output values per workgroup = output per subgroup * number of subgroups
            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 2;
                ndst = nth1*4;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 2;
                ndst = nth1*4;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            // ne1 2..8 (speculative verify batch, multi-slot decode) on a flat q8_0 weight --
            // in practice a vocab-scale lm_head: the single-column kernel re-streams the whole
            // weight for every column, so take the multi-column twin, which reads it once per 2
            // or 4 columns. Same per-(row, column) arithmetic, same grid along x. Declined where
            // the multi-column GEMV family miscompiles (ggml_cl_mc_gemv_ok).
            if (backend_ctx->gpu_family == ADRENO && ne11 >= 2 && ne11 <= 8 && ggml_cl_mc_gemv_ok(backend_ctx)) {
                if (ne11 == 2 && backend_ctx->mul_mat.kernel_mul_mv_q8_0_f32_flat_mc2 != nullptr) {
                    kernel       = backend_ctx->mul_mat.kernel_mul_mv_q8_0_f32_flat_mc2;
                    ncols_per_wg = 2;
                } else if (backend_ctx->mul_mat.kernel_mul_mv_q8_0_f32_flat_mc4 != nullptr) {
                    kernel       = backend_ctx->mul_mat.kernel_mul_mv_q8_0_f32_flat_mc4;
                    ncols_per_wg = 4;
                }
            }

            // up to 4 columns: 4 rows per workgroup, activation through an image. One column: default on
            // the X2E, GGML_OPENCL_Q8_FLAT_R4=0/1 overrides; 2..4 columns: see ggml_cl_q8_0_r4_mc.
            static const bool q8_flat_r4 = ggml_cl_env_int("GGML_OPENCL_Q8_FLAT_R4",
                backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E ? 1 : 0) != 0;
            if ((ne11 == 1 ? q8_flat_r4 : ggml_cl_q8_0_r4_mc(backend_ctx)) && ggml_cl_mv_q8_0_flat_r4(backend_ctx, src0, src1, dst, extra0_q8_0)) {
                return;
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q8_0->q));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q8_0->d));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
#else
            kernel = backend_ctx->mul_mat.kernel_mul_mv_q8_0_f32;

            // nth0 - subgroup size
            // nth1 - number of subgroups per workgroup
            // ndst - number of output values per workgroup = output per subgroup * number of subgroups
            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 2;
                ndst = nth1*4;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 2;
                ndst = nth1*4;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
#endif // GGML_OPENCL_SOA_Q
            break;
        }
        case GGML_TYPE_IQ4_NL: {
#ifdef GGML_OPENCL_SOA_Q
            kernel = backend_ctx->mul_mat.kernel_mul_mv_iq4_nl_f32_flat;

            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 1;
                ndst = 8;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 1;
                ndst = 8;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_iq4_nl->q));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_iq4_nl->d));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne10));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &r3));
#else
            kernel = backend_ctx->mul_mat.kernel_mul_mv_iq4_nl_f32;

            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 1;
                ndst = 4;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 1;
                ndst = 4;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne10));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &r3));
#endif // GGML_OPENCL_SOA_Q
            break;
        }
        case GGML_TYPE_Q2_0: {
#ifdef GGML_OPENCL_SOA_Q
            kernel = backend_ctx->mul_mat.kernel_mul_mv_q2_0_f32_flat;

            // 2 subgroups x 4 rows per workgroup
            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 2;
                ndst = nth1*4;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 2;
                ndst = nth1*4;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q1_0->q));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q1_0->d));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
            {
                const int q2_trans = ggml_cl_q2_0_is_trans(backend_ctx, src0) ? 1 : 0;
                CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &q2_trans));
            }
#else
            kernel = backend_ctx->mul_mat.kernel_mul_mv_q2_0_f32;

            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 1;
                ndst = 4;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 1;
                ndst = 4;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(int),      &offset0));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(int),      &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(int),      &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
#endif // GGML_OPENCL_SOA_Q
            break;
        }
        case GGML_TYPE_TQ2_0: {
            kernel = backend_ctx->mul_mat.kernel_mul_mv_tq2_0_f32;

            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 1;
                ndst = 4;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 1;
                ndst = 4;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(int),      &offset0));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(int),      &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(int),      &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
            break;
        }
        case GGML_TYPE_NVFP4: {
            kernel = backend_ctx->mul_mat.kernel_mul_mv_nvfp4_f32;

            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 1;
                ndst = 4;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 1;
                ndst = 4;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(int),      &offset0));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(int),      &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(int),      &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
            break;
        }
        case GGML_TYPE_IQ3_XXS: {
            // Plane-split decode GEMV (GGML_OPENCL_IQ3XXS_SOA). Must fire for
            // EVERY ne11 that reaches here -- the AoS kernel below would read
            // the planes as blocks.
            if (ggml_cl_iq3xxs_is_split(backend_ctx, src0)
                    && backend_ctx->mul_mat.kernel_mul_mv_iq3_xxs_f32_flat
                    && ne00 % 256 == 0
                    && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                ggml_tensor_extra_cl_iq3_xxs * ex0 =
                    (ggml_tensor_extra_cl_iq3_xxs *)src0->extra;
                cl_kernel fk = backend_ctx->mul_mat.kernel_mul_mv_iq3_xxs_f32_flat;
                const int nsg = backend_ctx->iq3xxs_mv_nsg_eff;
                cl_int ai = 0;
                cl_uint iq3xxs_y_off = 0;
                cl_mem  iq3xxs_y_img = ggml_cl_iq3xxs_mv_aimg(backend_ctx)
                    ? ggml_cl_activation_image(backend_ctx, extra1->data_device, offset1, ne10, ne11, &iq3xxs_y_off)
                    : nullptr;
                cl_mem  iq3xxs_y_arg = iq3xxs_y_img ? iq3xxs_y_img : backend_ctx->iq3xxs_grid_img;
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &backend_ctx->iq3xxs_grid_img));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),  &iq3xxs_y_arg));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_uint), &iq3xxs_y_off));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->qs));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->sas));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->d));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne10));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne0));

                const size_t rows_wg = ggml_cl_iq3xxs_mv_r2() ? 128 : 64;
                size_t f_global[3] = { CEIL_DIV((size_t)ne01, rows_wg) * 64,
                                       (size_t)ne11 * (size_t)nsg, 1 };
                size_t f_local[3]  = { 64, (size_t)nsg, 1 };
                backend_ctx->enqueue_ndrange_kernel(fk, 3, f_global, f_local, dst);
                if (iq3xxs_y_img) { CL_CHECK(clReleaseMemObject(iq3xxs_y_img)); }
                return;
            }

            kernel = backend_ctx->mul_mat.kernel_mul_mv_iq3_xxs_f32;

            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 1;
                ndst = 4;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 1;
                ndst = 4;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(int),      &offset0));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(int),      &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(int),      &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
            break;
        }
        case GGML_TYPE_IQ3_S: {
            // dp4a twin; see the sibling site and the kernel header. This is the
            // dispatch DECODE actually reaches, so it must carry the branch too --
            // grafting it onto only one of the two made the whole A/B vacuous.
            if (ggml_cl_iq3s_mv_dp4a()
                    && backend_ctx->mul_mat.kernel_mul_mv_iq3_s_f32_flat_dp4a
                    && backend_ctx->has_integer_dot_product
                    && ggml_cl_iq3s_is_split(backend_ctx, src0)
                    && ne00 % 256 == 0
                    && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                ggml_tensor_extra_cl_iq3_s * exq =
                    (ggml_tensor_extra_cl_iq3_s *)src0->extra;
                const size_t nblk = (size_t)ne11 * ((size_t)ne00 / 32);
                cl_int qerr = CL_SUCCESS;
                cl_mem a_sub = nullptr;
                cl_buffer_region reg;
                reg.origin = offset1;
                reg.size   = (size_t)ne00 * (size_t)ne11 * sizeof(float);
                CL_CHECK((a_sub = clCreateSubBuffer(extra1->data_device, 0,
                    CL_BUFFER_CREATE_TYPE_REGION, &reg, &qerr), qerr));
                backend_ctx->prealloc_moe_qa.allocate(backend_ctx->context,
                    (size_t)ne00 * (size_t)ne11 * sizeof(cl_char));
                backend_ctx->prealloc_moe_da.allocate(backend_ctx->context, nblk * sizeof(cl_half));
                backend_ctx->prealloc_moe_sa.allocate(backend_ctx->context, nblk * sizeof(cl_half));

                cl_int tb = (cl_int)nblk;
                cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
                CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &a_sub));
                CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
                CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
                CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
                CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
                size_t ql[1] = { 64 };
                size_t qg[1] = { (size_t)(((nblk + 63) / 64) * 64) };
                backend_ctx->enqueue_ndrange_kernel(qk, 1, qg, ql, dst);

                cl_kernel dk = backend_ctx->mul_mat.kernel_mul_mv_iq3_s_f32_flat_dp4a;
                const int nsgd = backend_ctx->iq3s_mv_nsg_eff;
                cl_int di = 0;
                CL_CHECK(clSetKernelArg(dk, di++, sizeof(cl_mem),   &backend_ctx->iq3s_grid_img));
                CL_CHECK(clSetKernelArg(dk, di++, sizeof(cl_mem),   &exq->qs));
                CL_CHECK(clSetKernelArg(dk, di++, sizeof(cl_mem),   &exq->qh));
                CL_CHECK(clSetKernelArg(dk, di++, sizeof(cl_mem),   &exq->sg));
                CL_CHECK(clSetKernelArg(dk, di++, sizeof(cl_mem),   &exq->sc));
                CL_CHECK(clSetKernelArg(dk, di++, sizeof(cl_mem),   &exq->d));
                CL_CHECK(clSetKernelArg(dk, di++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
                CL_CHECK(clSetKernelArg(dk, di++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
                CL_CHECK(clSetKernelArg(dk, di++, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(dk, di++, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(dk, di++, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(dk, di++, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(dk, di++, sizeof(int),      &ne0));

                size_t dg[3] = { CEIL_DIV((size_t)ne01, (size_t)128) * 64,
                                 (size_t)ne11 * (size_t)nsgd, 1 };
                size_t dl[3] = { 64, (size_t)nsgd, 1 };
                backend_ctx->enqueue_ndrange_kernel(dk, 3, dg, dl, dst);
                CL_CHECK(clReleaseMemObject(a_sub));
                return;
            }

            // Plane-split decode GEMV (GGML_OPENCL_IQ3S_SOA=1). The weights are
            // feature-major, so one work item per row pair makes a wave's read
            // one contiguous run. Must fire for EVERY ne11 that reaches here --
            // the AoS kernel below would read the planes as blocks.
            // Workgroup-level K split; ksplit == 1 falls through unchanged.
            if (ggml_cl_iq3s_is_split(backend_ctx, src0)
                    && backend_ctx->mul_mat.kernel_mul_mv_iq3_s_f32_flat_splitk
                    && backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32
                    && ggml_cl_iq3s_splitk_on(backend_ctx)
                    && ne00 % 256 == 0 && ne11 == 1
                    && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                const int nsb     = ne00 / 256;
                const int base_wg = (int)CEIL_DIV((size_t)ne01, (size_t)128);
                const int ksplit  = ggml_cl_iq_mv_ksplit(backend_ctx, base_wg, nsb);
                if (ksplit > 1) {
                    ggml_tensor_extra_cl_iq3_s * ex0 =
                        (ggml_tensor_extra_cl_iq3_s *)src0->extra;
                    const int nsg = backend_ctx->iq3s_mv_nsg_eff;
                    backend_ctx->prealloc_splitk_partial.allocate(
                        backend_ctx->context, (size_t)ksplit * (size_t)ne01 * sizeof(float));

                    cl_kernel sk = backend_ctx->mul_mat.kernel_mul_mv_iq3_s_f32_flat_splitk;
                    cl_int ai = 0;
                    cl_mem iq3s_sgrid_arg = ggml_cl_iq3s_mv_grid_arg(backend_ctx);
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &backend_ctx->iq3s_grid_img));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &ex0->qs));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &ex0->qh));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &ex0->sg));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &ex0->sc));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &ex0->d));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &extra1->data_device));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_ulong), &offset1));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_splitk_partial.buffer));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(int),      &ne00));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(int),      &ne01));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(int),      &ne10));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &iq3s_sgrid_arg));
                    size_t s_global[3] = { (size_t)base_wg * 64, (size_t)nsg, (size_t)ksplit };
                    size_t s_local[3]  = { 64, (size_t)nsg, 1 };
                    backend_ctx->enqueue_ndrange_kernel(sk, 3, s_global, s_local, dst);

                    cl_kernel rk = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
                    cl_int ri = 0;
                    CL_CHECK(clSetKernelArg(rk, ri++, sizeof(cl_mem),   &backend_ctx->prealloc_splitk_partial.buffer));
                    CL_CHECK(clSetKernelArg(rk, ri++, sizeof(cl_mem),   &extrad->data_device));
                    CL_CHECK(clSetKernelArg(rk, ri++, sizeof(cl_ulong), &offsetd));
                    CL_CHECK(clSetKernelArg(rk, ri++, sizeof(int),      &ne01));
                    CL_CHECK(clSetKernelArg(rk, ri++, sizeof(int),      &ksplit));
                    size_t r_global[1] = { CEIL_DIV((size_t)ne01, (size_t)64) * 64 };
                    size_t r_local[1]  = { 64 };
                    backend_ctx->enqueue_ndrange_kernel(rk, 1, r_global, r_local, dst);
                    return;
                }
            }

            // Two columns per workgroup for ne11 >= 2: one grid gather and one
            // pass over the weights serve the pair. The IQ3_S twin of the IQ1_S
            // path; n=3 is declined because an odd width wastes one column of
            // 2*ceil(n/2), which only outweighs the saving there.
            //
            // This has to live HERE and not in the batched switch: that switch's
            // IQ3_S case opens with `if (ne11 < 32) break;`, so anything below it
            // is unreachable for exactly this band.
            if (ggml_cl_iq3s_mv_mc()
                    && ggml_cl_iq3s_is_split(backend_ctx, src0)
                    && backend_ctx->mul_mat.kernel_mul_mv_iq3_s_f32_flat_mc
                    && ne11 >= 2 && ne11 != 3
                    && ne00 % 256 == 0
                    && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                ggml_tensor_extra_cl_iq3_s * ex0 =
                    (ggml_tensor_extra_cl_iq3_s *)src0->extra;
                cl_kernel mk = backend_ctx->mul_mat.kernel_mul_mv_iq3_s_f32_flat_mc;
                const int nsg = backend_ctx->iq3s_mv_nsg_eff;
                cl_int ai = 0;
                cl_uint iq3s_y_off = 0;
                cl_mem  iq3s_y_img = ggml_cl_iq3s_mv_aimg(backend_ctx)
                    ? ggml_cl_activation_image(backend_ctx, extra1->data_device, offset1, ne10, ne11, &iq3s_y_off)
                    : nullptr;
                cl_mem  iq3s_y_arg = iq3s_y_img ? iq3s_y_img : backend_ctx->iq3s_grid_img;
                cl_mem iq3s_sgrid_arg = ggml_cl_iq3s_mv_grid_arg(backend_ctx);
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &backend_ctx->iq3s_grid_img));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &iq3s_y_arg));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &ex0->qs));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &ex0->qh));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &ex0->sg));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &ex0->sc));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &ex0->d));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(int),      &ne10));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(int),      &ne0));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_uint),  &iq3s_y_off));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(int),      &ne11));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &iq3s_sgrid_arg));

                static bool iq3s_mc_logged = false;
                if (!iq3s_mc_logged) {
                    iq3s_mc_logged = true;
                    GGML_LOG_INFO("ggml_opencl: iq3_s multi-column GEMV active (ne11=%d)\n", ne11);
                }

                const size_t rows_wg = ggml_cl_iq3s_mv_r2() ? 128 : 64;
                size_t m_global[3] = { CEIL_DIV((size_t)ne01, rows_wg) * 64,
                                       CEIL_DIV((size_t)ne11, (size_t)2) * (size_t)nsg, 1 };
                size_t m_local[3]  = { 64, (size_t)nsg, 1 };
                backend_ctx->enqueue_ndrange_kernel(mk, 3, m_global, m_local, dst);
                if (iq3s_y_img) { CL_CHECK(clReleaseMemObject(iq3s_y_img)); }
                return;
            }

            if (ggml_cl_iq3s_is_split(backend_ctx, src0)
                    && backend_ctx->mul_mat.kernel_mul_mv_iq3_s_f32_flat
                    && ne00 % 256 == 0
                    && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                ggml_tensor_extra_cl_iq3_s * ex0 =
                    (ggml_tensor_extra_cl_iq3_s *)src0->extra;
                cl_kernel fk = backend_ctx->mul_mat.kernel_mul_mv_iq3_s_f32_flat;
                const int nsg = backend_ctx->iq3s_mv_nsg_eff;
                cl_int ai = 0;
                cl_uint iq3s_y_off = 0;
                cl_mem  iq3s_y_img = ggml_cl_iq3s_mv_aimg(backend_ctx)
                    ? ggml_cl_activation_image(backend_ctx, extra1->data_device, offset1, ne10, ne11, &iq3s_y_off)
                    : nullptr;
                cl_mem  iq3s_y_arg = iq3s_y_img ? iq3s_y_img : backend_ctx->iq3s_grid_img;
                cl_mem iq3s_sgrid_arg = ggml_cl_iq3s_mv_grid_arg(backend_ctx);
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &backend_ctx->iq3s_grid_img));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &iq3s_y_arg));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->qs));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->qh));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->sg));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->sc));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->d));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne10));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne0));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_uint),  &iq3s_y_off));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &iq3s_sgrid_arg));

                const size_t rows_wg = 64u * (size_t)ggml_cl_iq3s_mv_r_max();
                size_t f_global[3] = { CEIL_DIV((size_t)ne01, rows_wg) * 64,
                                       (size_t)ne11 * (size_t)nsg, 1 };
                size_t f_local[3]  = { 64, (size_t)nsg, 1 };
                backend_ctx->enqueue_ndrange_kernel(fk, 3, f_global, f_local, dst);
                if (iq3s_y_img) { CL_CHECK(clReleaseMemObject(iq3s_y_img)); }
                return;
            }

            kernel = backend_ctx->mul_mat.kernel_mul_mv_iq3_s_f32;

            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 1;
                ndst = 4;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 1;
                ndst = 4;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(int),      &offset0));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(int),      &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(int),      &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
            break;
        }
        case GGML_TYPE_IQ2_XXS: {
        // Workgroup-level K split, in front of the plain plane GEMV. Only for
        // shapes the occupancy heuristic says are under-filled; ksplit == 1 falls
        // through to the kernel below unchanged.
        if (ggml_cl_iq2xxs_is_split(backend_ctx, src0)
                && backend_ctx->mul_mat.kernel_mul_mv_iq2_xxs_f32_flat_splitk
                && backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32
                && ggml_cl_iq2xxs_splitk_on(backend_ctx)
                && ne00 % 256 == 0 && ne11 == 1
                && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
            const int nsb     = ne00 / 256;
            const int base_wg = (int)CEIL_DIV((size_t)ne01, (size_t)128);
            const int ksplit  = ggml_cl_iq_mv_ksplit(backend_ctx, base_wg, nsb);
            if (ksplit > 1) {
                ggml_tensor_extra_cl_iq2_xxs * ex0 =
                    (ggml_tensor_extra_cl_iq2_xxs *)src0->extra;
                const int nsg = backend_ctx->iq2xxs_mv_nsg_eff;
                backend_ctx->prealloc_splitk_partial.allocate(
                    backend_ctx->context, (size_t)ksplit * (size_t)ne01 * sizeof(float));

                cl_uint xxs_y_off = 0;
                cl_mem  xxs_y_img = ggml_cl_iq2xxs_mv_aimg(backend_ctx)
                    ? ggml_cl_activation_image(backend_ctx, extra1->data_device, offset1, ne10, ne11, &xxs_y_off)
                    : nullptr;
                cl_mem  xxs_y_arg = xxs_y_img ? xxs_y_img : backend_ctx->iq2xxs_grid_img;

                cl_kernel sk = backend_ctx->mul_mat.kernel_mul_mv_iq2_xxs_f32_flat_splitk;
                cl_int ai = 0;
                CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &backend_ctx->iq2xxs_grid_img));
                CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &xxs_y_arg));
                CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_uint),  &xxs_y_off));
                CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &ex0->qs));
                CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &ex0->sas));
                CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &ex0->d));
                CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_splitk_partial.buffer));
                CL_CHECK(clSetKernelArg(sk, ai++, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(sk, ai++, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(sk, ai++, sizeof(int),      &ne10));
                size_t s_global[3] = { (size_t)base_wg * 64, (size_t)nsg, (size_t)ksplit };
                size_t s_local[3]  = { 64, (size_t)nsg, 1 };
                backend_ctx->enqueue_ndrange_kernel(sk, 3, s_global, s_local, dst);
                if (xxs_y_img) { CL_CHECK(clReleaseMemObject(xxs_y_img)); }

                cl_kernel rk = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
                cl_int ri = 0;
                CL_CHECK(clSetKernelArg(rk, ri++, sizeof(cl_mem),   &backend_ctx->prealloc_splitk_partial.buffer));
                CL_CHECK(clSetKernelArg(rk, ri++, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(rk, ri++, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(rk, ri++, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(rk, ri++, sizeof(int),      &ksplit));
                size_t r_global[1] = { CEIL_DIV((size_t)ne01, (size_t)64) * 64 };
                size_t r_local[1]  = { 64 };
                backend_ctx->enqueue_ndrange_kernel(rk, 1, r_global, r_local, dst);
                return;
            }
        }
            // Plane-split decode GEMV (GGML_OPENCL_IQ2XXS_SOA). Must fire for
            // EVERY ne11 that reaches here -- the AoS kernel below would read the planes as blocks.
            // Two or four columns per workgroup for ne11 >= 2: the grid gather
            // and the pass over the weights serve every column of the group.
            // n=3 is declined because an odd width would waste one column of
            // 2*ceil(n/2). This lives HERE and not in the batched switch: that
            // switch's IQ2_XXS case opens with `if (ne11 < 32) break;`.
            if (ggml_cl_iq2xxs_mv_mc()
                    && ggml_cl_iq2xxs_is_split(backend_ctx, src0)
                    && backend_ctx->mul_mat.kernel_mul_mv_iq2_xxs_f32_flat_mc
                    && ne11 >= 2 && ne11 != 3
                    && ne00 % 256 == 0
                    && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                ggml_tensor_extra_cl_iq2_xxs * ex0 =
                    (ggml_tensor_extra_cl_iq2_xxs *)src0->extra;
                const bool use4 = backend_ctx->mul_mat.kernel_mul_mv_iq2_xxs_f32_flat_mc4 != nullptr
                                  && (ne11 % 4) == 0;
                const size_t ncol = use4 ? 4u : 2u;
                cl_kernel mk = use4 ? backend_ctx->mul_mat.kernel_mul_mv_iq2_xxs_f32_flat_mc4
                                    : backend_ctx->mul_mat.kernel_mul_mv_iq2_xxs_f32_flat_mc;
                // must match the width its program was built at
                const int nsg = use4 ? backend_ctx->iq2xxs_mc4_nsg_eff : backend_ctx->iq2xxs_mv_nsg_eff;
                cl_int ai = 0;
                cl_uint iq2xxs_y_off = 0;
                cl_mem  iq2xxs_y_img = ggml_cl_iq2xxs_mv_aimg(backend_ctx)
                    ? ggml_cl_activation_image(backend_ctx, extra1->data_device, offset1, ne10, ne11, &iq2xxs_y_off)
                    : nullptr;
                cl_mem  iq2xxs_y_arg = iq2xxs_y_img ? iq2xxs_y_img : backend_ctx->iq2xxs_grid_img;
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &backend_ctx->iq2xxs_grid_img));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &iq2xxs_y_arg));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_uint),  &iq2xxs_y_off));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &ex0->qs));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &ex0->sas));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &ex0->d));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(int),      &ne10));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(int),      &ne0));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(int),      &ne11));

                // keyed on the column width, not just the type: a one-shot per
                // type logs whichever width happens to dispatch first and leaves
                // the other looking untested
                static bool iq2xxs_mc_logged[2] = { false, false };
                if (!iq2xxs_mc_logged[use4 ? 1 : 0]) {
                    iq2xxs_mc_logged[use4 ? 1 : 0] = true;
                    GGML_LOG_INFO("ggml_opencl: iq2_xxs multi-column GEMV active (ne11=%d, %d cols)\n", ne11, (int)ncol);
                }

                const size_t rows_wg = ggml_cl_iq2xxs_mv_r2() ? 128 : 64;
                size_t m_global[3] = { CEIL_DIV((size_t)ne01, rows_wg) * 64,
                                       CEIL_DIV((size_t)ne11, ncol) * (size_t)nsg, 1 };
                size_t m_local[3]  = { 64, (size_t)nsg, 1 };
                backend_ctx->enqueue_ndrange_kernel(mk, 3, m_global, m_local, dst);
                if (iq2xxs_y_img) { CL_CHECK(clReleaseMemObject(iq2xxs_y_img)); }
                return;
            }

            if (ggml_cl_iq2xxs_is_split(backend_ctx, src0)
                    && backend_ctx->mul_mat.kernel_mul_mv_iq2_xxs_f32_flat
                    && ne00 % 256 == 0
                    && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                ggml_tensor_extra_cl_iq2_xxs * ex0 =
                    (ggml_tensor_extra_cl_iq2_xxs *)src0->extra;
                cl_kernel fk = backend_ctx->mul_mat.kernel_mul_mv_iq2_xxs_f32_flat;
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
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->qs));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->sas));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->d));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne10));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne0));
            
                const size_t rows_wg = ggml_cl_iq2xxs_mv_r2() ? 128 : 64;
                size_t f_global[3] = { CEIL_DIV((size_t)ne01, rows_wg) * 64,
                                       (size_t)ne11 * (size_t)nsg, 1 };
                size_t f_local[3]  = { 64, (size_t)nsg, 1 };
                backend_ctx->enqueue_ndrange_kernel(fk, 3, f_global, f_local, dst);
                if (iq2xxs_y_img) { CL_CHECK(clReleaseMemObject(iq2xxs_y_img)); }
                return;
            }

            kernel = backend_ctx->mul_mat.kernel_mul_mv_iq2_xxs_f32;

            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 1;
                ndst = 4;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 1;
                ndst = 4;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(int),      &offset0));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(int),      &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(int),      &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
            CL_CHECK(clSetKernelArg(kernel, 19, sizeof(cl_mem),   &backend_ctx->iq2xxs_grid_img));
            break;
        }
        case GGML_TYPE_IQ2_XS: {
            // Plane-split decode GEMV (GGML_OPENCL_IQ2XS_SOA). Must fire for
            // EVERY ne11 that reaches here -- the AoS kernel below would read the planes as blocks.
            if (ggml_cl_iq2xs_is_split(backend_ctx, src0)
                    && backend_ctx->mul_mat.kernel_mul_mv_iq2_xs_f32_flat
                    && ne00 % 256 == 0
                    && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                ggml_tensor_extra_cl_iq2_xs * ex0 =
                    (ggml_tensor_extra_cl_iq2_xs *)src0->extra;
                cl_kernel fk = backend_ctx->mul_mat.kernel_mul_mv_iq2_xs_f32_flat;
                const int nsg = backend_ctx->iq2xs_mv_nsg_eff;
                cl_int ai = 0;
                cl_uint iq2xs_y_off = 0;
                cl_mem  iq2xs_y_img = ggml_cl_iq2xs_mv_aimg(backend_ctx)
                    ? ggml_cl_activation_image(backend_ctx, extra1->data_device, offset1, ne10, ne11, &iq2xs_y_off)
                    : nullptr;
                cl_mem  iq2xs_y_arg = iq2xs_y_img ? iq2xs_y_img : backend_ctx->iq2xs_grid_img;
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &backend_ctx->iq2xs_grid_img));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),  &iq2xs_y_arg));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_uint), &iq2xs_y_off));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->qs));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->sc));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->d));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne10));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne0));
            
                const size_t rows_wg = ggml_cl_iq2xs_mv_r2() ? 128 : 64;
                size_t f_global[3] = { CEIL_DIV((size_t)ne01, rows_wg) * 64,
                                       (size_t)ne11 * (size_t)nsg, 1 };
                size_t f_local[3]  = { 64, (size_t)nsg, 1 };
                backend_ctx->enqueue_ndrange_kernel(fk, 3, f_global, f_local, dst);
                if (iq2xs_y_img) { CL_CHECK(clReleaseMemObject(iq2xs_y_img)); }
                return;
            }

            kernel = backend_ctx->mul_mat.kernel_mul_mv_iq2_xs_f32;

            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 1;
                ndst = 4;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 1;
                ndst = 4;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(int),      &offset0));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(int),      &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(int),      &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
            CL_CHECK(clSetKernelArg(kernel, 19, sizeof(cl_mem),   &backend_ctx->iq2xs_grid_img));
            break;
        }
        case GGML_TYPE_IQ2_S: {
            // Plane-split decode GEMV (GGML_OPENCL_IQ2S_SOA). Must fire for EVERY
            // ne11 that reaches here -- the AoS kernel below would read the
            // planes as blocks.
            // Workgroup-level K split, in front of the plain plane GEMV. Only for
            // shapes the occupancy heuristic says are under-filled; ksplit == 1 falls
            // through to the kernel below unchanged.
            if (ggml_cl_iq2s_is_split(backend_ctx, src0)
                    && backend_ctx->mul_mat.kernel_mul_mv_iq2_s_f32_flat_splitk
                    && backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32
                    && ggml_cl_iq2s_splitk_on(backend_ctx)
                    && ne00 % 256 == 0 && ne11 == 1
                    && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                const int nsb     = ne00 / 256;
                const int base_wg = (int)CEIL_DIV((size_t)ne01, (size_t)128);
                const int ksplit  = ggml_cl_iq_mv_ksplit(backend_ctx, base_wg, nsb);
                if (ksplit > 1) {
                    ggml_tensor_extra_cl_iq2_s * ex0 =
                        (ggml_tensor_extra_cl_iq2_s *)src0->extra;
                    const int nsg = backend_ctx->iq2s_mv_nsg_eff;
                    backend_ctx->prealloc_splitk_partial.allocate(
                        backend_ctx->context, (size_t)ksplit * (size_t)ne01 * sizeof(float));

                    cl_kernel sk = backend_ctx->mul_mat.kernel_mul_mv_iq2_s_f32_flat_splitk;
                    cl_int ai = 0;
                    cl_uint iq2s_y_off = 0;
                    cl_mem  iq2s_y_img = ggml_cl_iq2s_mv_aimg(backend_ctx)
                        ? ggml_cl_activation_image(backend_ctx, extra1->data_device, offset1, ne10, ne11, &iq2s_y_off)
                        : nullptr;
                    cl_mem  iq2s_y_arg = iq2s_y_img ? iq2s_y_img : backend_ctx->iq2s_grid_img;
                    // Plane textures. The kernel argument has to be a valid image
                    // either way, so the grid image stands in when the mode is off
                    // or a plane does not fit the device's image limit -- and when
                    // it does not fit, the mode is skipped rather than mis-read.
                    cl_mem iq2s_qs_img = nullptr, iq2s_sg_img = nullptr;
                    if (ggml_cl_iq2s_mv_wimg()) {
                        // cached on the context; not owned here
                        iq2s_qs_img = ggml_cl_plane_image_u16(backend_ctx, ex0->qs);
                        iq2s_sg_img = ggml_cl_plane_image_u16(backend_ctx, ex0->sg);
                        if (!iq2s_qs_img || !iq2s_sg_img) {
                            iq2s_qs_img = nullptr;
                            iq2s_sg_img = nullptr;
                        }
                    }
                    cl_mem iq2s_qs_arg = iq2s_qs_img ? iq2s_qs_img : backend_ctx->iq2s_grid_img;
                    cl_mem iq2s_sg_arg = iq2s_sg_img ? iq2s_sg_img : backend_ctx->iq2s_grid_img;
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &iq2s_qs_arg));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &iq2s_sg_arg));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &backend_ctx->iq2s_grid_img));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &iq2s_y_arg));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &ex0->qs));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &ex0->sg));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &ex0->qh));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &ex0->sc));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &ex0->d));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &extra1->data_device));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_ulong), &offset1));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_splitk_partial.buffer));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(int),      &ne00));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(int),      &ne01));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(int),      &ne10));
                    size_t s_global[3] = { (size_t)base_wg * 64, (size_t)nsg, (size_t)ksplit };
                    size_t s_local[3]  = { 64, (size_t)nsg, 1 };
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_uint), &iq2s_y_off));
                    backend_ctx->enqueue_ndrange_kernel(sk, 3, s_global, s_local, dst);
                    if (iq2s_y_img)  { CL_CHECK(clReleaseMemObject(iq2s_y_img)); }

                    cl_kernel rk = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
                    cl_int ri = 0;
                    CL_CHECK(clSetKernelArg(rk, ri++, sizeof(cl_mem),   &backend_ctx->prealloc_splitk_partial.buffer));
                    CL_CHECK(clSetKernelArg(rk, ri++, sizeof(cl_mem),   &extrad->data_device));
                    CL_CHECK(clSetKernelArg(rk, ri++, sizeof(cl_ulong), &offsetd));
                    CL_CHECK(clSetKernelArg(rk, ri++, sizeof(int),      &ne01));
                    CL_CHECK(clSetKernelArg(rk, ri++, sizeof(int),      &ksplit));
                    size_t r_global[1] = { CEIL_DIV((size_t)ne01, (size_t)64) * 64 };
                    size_t r_local[1]  = { 64 };
                    backend_ctx->enqueue_ndrange_kernel(rk, 1, r_global, r_local, dst);
                    return;
                }
            }

            // Two columns per workgroup for ne11 >= 2: one grid gather and one
            // pass over the weights serve the pair. The IQ2_S twin of the IQ1_S
            // path; n=3 is declined because an odd width wastes one column of
            // 2*ceil(n/2), which only outweighs the saving there.
            //
            // This has to live HERE and not in the batched switch: that switch's
            // IQ2_S case opens with `if (ne11 < 32) break;`, so anything below it
            // is unreachable for exactly this band.
            if (ggml_cl_iq2s_mv_mc()
                    && ggml_cl_iq2s_is_split(backend_ctx, src0)
                    && backend_ctx->mul_mat.kernel_mul_mv_iq2_s_f32_flat_mc
                    && ne11 >= 2 && ne11 != 3
                    && ne00 % 256 == 0
                    && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                ggml_tensor_extra_cl_iq2_s * ex0 =
                    (ggml_tensor_extra_cl_iq2_s *)src0->extra;
                // widest fold that divides ne11 exactly
                const bool use4 = backend_ctx->mul_mat.kernel_mul_mv_iq2_s_f32_flat_mc4 != nullptr
                                  && (ne11 % 4) == 0;
                const size_t ncol = use4 ? 4u : 2u;
                cl_kernel mk = use4 ? backend_ctx->mul_mat.kernel_mul_mv_iq2_s_f32_flat_mc4
                                    : backend_ctx->mul_mat.kernel_mul_mv_iq2_s_f32_flat_mc;
                // must match the width its program was built at
                const int nsg = use4 ? backend_ctx->iq2s_mc4_nsg_eff : backend_ctx->iq2s_mv_nsg_eff;
                cl_int ai = 0;
                cl_uint iq2s_y_off = 0;
                cl_mem  iq2s_y_img = ggml_cl_iq2s_mv_aimg(backend_ctx)
                    ? ggml_cl_activation_image(backend_ctx, extra1->data_device, offset1, ne10, ne11, &iq2s_y_off)
                    : nullptr;
                cl_mem  iq2s_y_arg = iq2s_y_img ? iq2s_y_img : backend_ctx->iq2s_grid_img;
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &backend_ctx->iq2s_grid_img));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &iq2s_y_arg));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &ex0->qs));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &ex0->sg));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &ex0->qh));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &ex0->sc));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &ex0->d));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(int),      &ne10));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(int),      &ne0));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_uint),  &iq2s_y_off));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(int),      &ne11));

                // keyed on the column width, not just the type: a one-shot per
                // type logs whichever width happens to dispatch first and leaves
                // the other looking untested
                static bool iq2s_mc_logged[2] = { false, false };
                if (!iq2s_mc_logged[use4 ? 1 : 0]) {
                    iq2s_mc_logged[use4 ? 1 : 0] = true;
                    GGML_LOG_INFO("ggml_opencl: iq2_s multi-column GEMV active (ne11=%d, %d cols)\n", ne11, (int)ncol);
                }

                const size_t rows_wg = ggml_cl_iq2s_mv_r2() ? 128 : 64;
                size_t m_global[3] = { CEIL_DIV((size_t)ne01, rows_wg) * 64,
                                       CEIL_DIV((size_t)ne11, ncol) * (size_t)nsg, 1 };
                size_t m_local[3]  = { 64, (size_t)nsg, 1 };
                backend_ctx->enqueue_ndrange_kernel(mk, 3, m_global, m_local, dst);
                if (iq2s_y_img) { CL_CHECK(clReleaseMemObject(iq2s_y_img)); }
                return;
            }

            if (ggml_cl_iq2s_is_split(backend_ctx, src0)
                    && backend_ctx->mul_mat.kernel_mul_mv_iq2_s_f32_flat
                    && ne00 % 256 == 0
                    && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                ggml_tensor_extra_cl_iq2_s * ex0 =
                    (ggml_tensor_extra_cl_iq2_s *)src0->extra;
                cl_kernel fk = backend_ctx->mul_mat.kernel_mul_mv_iq2_s_f32_flat;
                const int nsg = backend_ctx->iq2s_mv_nsg_eff;
                cl_int ai = 0;
                cl_uint iq2s_y_off = 0;
                cl_mem  iq2s_y_img = ggml_cl_iq2s_mv_aimg(backend_ctx)
                    ? ggml_cl_activation_image(backend_ctx, extra1->data_device, offset1, ne10, ne11, &iq2s_y_off)
                    : nullptr;
                cl_mem  iq2s_y_arg = iq2s_y_img ? iq2s_y_img : backend_ctx->iq2s_grid_img;
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &backend_ctx->iq2s_grid_img));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &iq2s_y_arg));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->qs));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->sg));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->qh));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->sc));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->d));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne10));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne0));

                const size_t rows_wg = ggml_cl_iq2s_mv_r2() ? 128 : 64;
                size_t f_global[3] = { CEIL_DIV((size_t)ne01, rows_wg) * 64,
                                       (size_t)ne11 * (size_t)nsg, 1 };
                size_t f_local[3]  = { 64, (size_t)nsg, 1 };
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_uint), &iq2s_y_off));
                backend_ctx->enqueue_ndrange_kernel(fk, 3, f_global, f_local, dst);
                if (iq2s_y_img) { CL_CHECK(clReleaseMemObject(iq2s_y_img)); }
                return;
            }

            kernel = backend_ctx->mul_mat.kernel_mul_mv_iq2_s_f32;

            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 1;
                ndst = 4;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 1;
                ndst = 4;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(int),      &offset0));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(int),      &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(int),      &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
            break;
        }
        case GGML_TYPE_IQ1_S: {
            // Plane-split decode GEMV (GGML_OPENCL_IQ1S_SOA). Must fire for EVERY
            // ne11 that reaches here -- the AoS kernel below would read the
            // planes as blocks.
            // Workgroup-level K split, in front of the plain plane GEMV. Only for
            // shapes the occupancy heuristic says are under-filled; ksplit == 1 falls
            // through to the kernel below unchanged.
            if (ggml_cl_iq1s_is_split(backend_ctx, src0)
                    && backend_ctx->mul_mat.kernel_mul_mv_iq1_s_f32_flat_splitk
                    && backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32
                    && ggml_cl_iq1s_splitk_on(backend_ctx)
                    && ne00 % 256 == 0 && ne11 == 1
                    && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                const int nsb     = ne00 / 256;
                const int base_wg = (int)CEIL_DIV((size_t)ne01, 64u * (size_t)ggml_cl_iq1s_mv_r());
                const int ksplit  = ggml_cl_iq_mv_ksplit(backend_ctx, base_wg, nsb);
                if (ksplit > 1) {
                    ggml_tensor_extra_cl_iq1_s * ex0 =
                        (ggml_tensor_extra_cl_iq1_s *)src0->extra;
                    const int nsg = backend_ctx->iq1s_mv_nsg_eff;
                    backend_ctx->prealloc_splitk_partial.allocate(
                        backend_ctx->context, (size_t)ksplit * (size_t)ne01 * sizeof(float));

                    cl_kernel sk = backend_ctx->mul_mat.kernel_mul_mv_iq1_s_f32_flat_splitk;
                    cl_int ai = 0;
                    cl_uint iq1s_y_off = 0;
                    cl_mem  iq1s_y_img = ggml_cl_iq1s_mv_aimg(backend_ctx)
                        ? ggml_cl_activation_image(backend_ctx, extra1->data_device, offset1, ne10, ne11, &iq1s_y_off)
                        : nullptr;
                    cl_mem  iq1s_y_arg = iq1s_y_img ? iq1s_y_img : ggml_cl_iq1s_mv_grid_img(backend_ctx);
                    cl_mem  iq1s_grid_arg = ggml_cl_iq1s_mv_grid_img(backend_ctx);
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &iq1s_grid_arg));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),  &iq1s_y_arg));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_uint), &iq1s_y_off));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &ex0->qs));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &ex0->qh));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &ex0->d));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &extra1->data_device));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_ulong), &offset1));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_splitk_partial.buffer));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(int),      &ne00));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(int),      &ne01));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(int),      &ne10));
                    size_t s_global[3] = { (size_t)base_wg * 64, (size_t)nsg, (size_t)ksplit };
                    size_t s_local[3]  = { 64, (size_t)nsg, 1 };
                    backend_ctx->enqueue_ndrange_kernel(sk, 3, s_global, s_local, dst);
                    if (iq1s_y_img) { CL_CHECK(clReleaseMemObject(iq1s_y_img)); }

                    cl_kernel rk = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
                    cl_int ri = 0;
                    CL_CHECK(clSetKernelArg(rk, ri++, sizeof(cl_mem),   &backend_ctx->prealloc_splitk_partial.buffer));
                    CL_CHECK(clSetKernelArg(rk, ri++, sizeof(cl_mem),   &extrad->data_device));
                    CL_CHECK(clSetKernelArg(rk, ri++, sizeof(cl_ulong), &offsetd));
                    CL_CHECK(clSetKernelArg(rk, ri++, sizeof(int),      &ne01));
                    CL_CHECK(clSetKernelArg(rk, ri++, sizeof(int),      &ksplit));
                    size_t r_global[1] = { CEIL_DIV((size_t)ne01, (size_t)64) * 64 };
                    size_t r_local[1]  = { 64 };
                    backend_ctx->enqueue_ndrange_kernel(rk, 1, r_global, r_local, dst);
                    return;
                }
            }

            // Two columns per workgroup for ne11 >= 2: one codebook gather
            // and one pass over the weights serve the pair, where the
            // single-column kernel below reads the whole matrix once per
            // column.
            //
            // This has to live HERE and not in the batched switch: that
            // switch's IQ1_S case opens with `if (ne11 < 32) break;`, so
            // anything below it is unreachable for exactly this band.
            if (ggml_cl_iq1s_mv_mc()
                    && ggml_cl_iq1s_is_split(backend_ctx, src0)
                    && backend_ctx->mul_mat.kernel_mul_mv_iq1_s_f32_flat_mc
                    // An odd width computes one duplicate column and throws it
                    // away, which is 1 of 2*ceil(n/2) columns of work. That is
                    // 25% at n=3 and shrinks from there, and 3 is the only width
                    // where it outweighs the saving. Measured on a 3B, prompt t/s:
                    //   n     2     3     4     5     6     7     8    12    16
                    //   d  +8.7  -1.5  +9.8  +4.2 +10.3  +8.3 +14.3 +16.0 +15.1
                    && ne11 >= 2 && ne11 != 3
                    && ne00 % 256 == 0
                    && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                ggml_tensor_extra_cl_iq1_s * ex0 =
                    (ggml_tensor_extra_cl_iq1_s *)src0->extra;
                // widest fold that divides ne11 exactly
                const bool use4 = backend_ctx->mul_mat.kernel_mul_mv_iq1_s_f32_flat_mc4 != nullptr
                                  && (ne11 % 4) == 0;
                const size_t ncol = use4 ? 4u : 2u;
                cl_kernel mk = use4 ? backend_ctx->mul_mat.kernel_mul_mv_iq1_s_f32_flat_mc4
                                    : backend_ctx->mul_mat.kernel_mul_mv_iq1_s_f32_flat_mc;
                const int nsg = use4 ? backend_ctx->iq1s_mc4_nsg_eff : backend_ctx->iq1s_mv_nsg_eff;
                cl_int ai = 0;
                cl_uint iq1s_y_off = 0;
                cl_mem  iq1s_y_img = ggml_cl_iq1s_mv_aimg(backend_ctx)
                    ? ggml_cl_activation_image(backend_ctx, extra1->data_device, offset1, ne10, ne11, &iq1s_y_off)
                    : nullptr;
                cl_mem  iq1s_y_arg = iq1s_y_img ? iq1s_y_img : ggml_cl_iq1s_mv_grid_img(backend_ctx);
                cl_mem  iq1s_grid_arg = ggml_cl_iq1s_mv_grid_img(backend_ctx);
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &iq1s_grid_arg));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &iq1s_y_arg));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_uint),  &iq1s_y_off));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &ex0->qs));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &ex0->qh));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &ex0->d));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(int),      &ne10));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(int),      &ne0));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(int),      &ne11));

                // One-shot proof that this fired. A wash is the signature of a
                // gate that never ran, and the first placement of this block was
                // exactly that -- below an `if (ne11 < 32) break;`.
                static bool iq1s_mc_logged = false;
                if (!iq1s_mc_logged) {
                    iq1s_mc_logged = true;
                    GGML_LOG_INFO("ggml_opencl: iq1_s multi-column GEMV active (ne11=%d, %d cols)\n", ne11, (int)ncol);
                }

                const size_t rows_wg = 64u * (size_t)ggml_cl_iq1s_mv_r();
                size_t m_global[3] = { CEIL_DIV((size_t)ne01, rows_wg) * 64,
                                       CEIL_DIV((size_t)ne11, ncol) * (size_t)nsg, 1 };
                size_t m_local[3]  = { 64, (size_t)nsg, 1 };
                backend_ctx->enqueue_ndrange_kernel(mk, 3, m_global, m_local, dst);
                if (iq1s_y_img) { CL_CHECK(clReleaseMemObject(iq1s_y_img)); }
                return;
            }

            if (ggml_cl_iq1s_is_split(backend_ctx, src0)
                    && backend_ctx->mul_mat.kernel_mul_mv_iq1_s_f32_flat
                    && ne00 % 256 == 0
                    && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                ggml_tensor_extra_cl_iq1_s * ex0 =
                    (ggml_tensor_extra_cl_iq1_s *)src0->extra;
                cl_kernel fk = backend_ctx->mul_mat.kernel_mul_mv_iq1_s_f32_flat;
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
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->qs));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->qh));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->d));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne10));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne0));

                const size_t rows_wg = 64u * (size_t)ggml_cl_iq1s_mv_r();
                size_t f_global[3] = { CEIL_DIV((size_t)ne01, rows_wg) * 64,
                                       (size_t)ne11 * (size_t)nsg, 1 };
                size_t f_local[3]  = { 64, (size_t)nsg, 1 };
                backend_ctx->enqueue_ndrange_kernel(fk, 3, f_global, f_local, dst);
                if (iq1s_y_img) { CL_CHECK(clReleaseMemObject(iq1s_y_img)); }
                return;
            }

            kernel = backend_ctx->mul_mat.kernel_mul_mv_iq1_s_f32;

            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 1;
                ndst = 4;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 1;
                ndst = 4;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(int),      &offset0));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(int),      &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(int),      &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
            break;
        }
        case GGML_TYPE_IQ1_M: {
            // Plane-split decode GEMV (GGML_OPENCL_IQ1M_SOA). Must fire for EVERY
            // ne11 that reaches here -- the AoS kernel below would read the
            // planes as blocks.
            // Workgroup-level K split, in front of the plain plane GEMV. Only for
            // shapes the occupancy heuristic says are under-filled; ksplit == 1 falls
            // through to the kernel below unchanged.
            if (ggml_cl_iq1m_is_split(backend_ctx, src0)
                    && backend_ctx->mul_mat.kernel_mul_mv_iq1_m_f32_flat_splitk
                    && backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32
                    && ggml_cl_iq1m_splitk_on(backend_ctx)
                    && ne00 % 256 == 0 && ne11 == 1
                    && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                const int nsb     = ne00 / 256;
                const int base_wg = (int)CEIL_DIV((size_t)ne01, (size_t)128);
                const int ksplit  = ggml_cl_iq_mv_ksplit(backend_ctx, base_wg, nsb);
                if (ksplit > 1) {
                    ggml_tensor_extra_cl_iq1_m * ex0 =
                        (ggml_tensor_extra_cl_iq1_m *)src0->extra;
                    const int nsg = backend_ctx->iq1m_mv_nsg_eff;
                    backend_ctx->prealloc_splitk_partial.allocate(
                        backend_ctx->context, (size_t)ksplit * (size_t)ne01 * sizeof(float));

                    cl_kernel sk = backend_ctx->mul_mat.kernel_mul_mv_iq1_m_f32_flat_splitk;
                    cl_int ai = 0;
                    cl_uint iq1m_y_off = 0;
                    cl_mem  iq1m_y_img = ggml_cl_iq1m_mv_aimg(backend_ctx)
                        ? ggml_cl_activation_image(backend_ctx, extra1->data_device, offset1, ne10, ne11, &iq1m_y_off)
                        : nullptr;
                    cl_mem  iq1m_y_arg = iq1m_y_img ? iq1m_y_img : backend_ctx->iq1m_grid_img;
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &backend_ctx->iq1m_grid_img));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),  &iq1m_y_arg));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_uint), &iq1m_y_off));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &ex0->qs));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &ex0->qh));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &ex0->sc));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &extra1->data_device));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_ulong), &offset1));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_splitk_partial.buffer));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(int),      &ne00));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(int),      &ne01));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(int),      &ne10));
                    size_t s_global[3] = { (size_t)base_wg * 64, (size_t)nsg, (size_t)ksplit };
                    size_t s_local[3]  = { 64, (size_t)nsg, 1 };
                    backend_ctx->enqueue_ndrange_kernel(sk, 3, s_global, s_local, dst);
                    if (iq1m_y_img) { CL_CHECK(clReleaseMemObject(iq1m_y_img)); }

                    cl_kernel rk = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
                    cl_int ri = 0;
                    CL_CHECK(clSetKernelArg(rk, ri++, sizeof(cl_mem),   &backend_ctx->prealloc_splitk_partial.buffer));
                    CL_CHECK(clSetKernelArg(rk, ri++, sizeof(cl_mem),   &extrad->data_device));
                    CL_CHECK(clSetKernelArg(rk, ri++, sizeof(cl_ulong), &offsetd));
                    CL_CHECK(clSetKernelArg(rk, ri++, sizeof(int),      &ne01));
                    CL_CHECK(clSetKernelArg(rk, ri++, sizeof(int),      &ksplit));
                    size_t r_global[1] = { CEIL_DIV((size_t)ne01, (size_t)64) * 64 };
                    size_t r_local[1]  = { 64 };
                    backend_ctx->enqueue_ndrange_kernel(rk, 1, r_global, r_local, dst);
                    return;
                }
            }

            // Two columns per workgroup for ne11 >= 2: one codebook gather and
            // one pass over the weights serve the pair. The IQ1_M twin of the
            // IQ1_S path; n=3 is declined because an odd width wastes one column
            // of 2*ceil(n/2), which only outweighs the saving there.
            //
            // This has to live HERE and not in the batched switch: that switch's
            // IQ1_M case opens with `if (ne11 < 32) break;`, so anything below it
            // is unreachable for exactly this band.
            if (ggml_cl_iq1m_mv_mc()
                    && ggml_cl_iq1m_is_split(backend_ctx, src0)
                    && backend_ctx->mul_mat.kernel_mul_mv_iq1_m_f32_flat_mc
                    // an odd tail duplicates columns it then discards; decline
                    // the widths where that waste outweighs the saving
                    && ne11 >= 2 && ne11 != 3
                    && ne00 % 256 == 0
                    && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                ggml_tensor_extra_cl_iq1_m * ex0 =
                    (ggml_tensor_extra_cl_iq1_m *)src0->extra;
                // widest fold that divides ne11 exactly -- a group that runs
                // past the last column would compute one it then discards
                const bool use4 = backend_ctx->mul_mat.kernel_mul_mv_iq1_m_f32_flat_mc4 != nullptr
                                  && (ne11 % 4) == 0;
                const size_t ncol = use4 ? 4u : 2u;
                cl_kernel mk = use4 ? backend_ctx->mul_mat.kernel_mul_mv_iq1_m_f32_flat_mc4
                                    : backend_ctx->mul_mat.kernel_mul_mv_iq1_m_f32_flat_mc;
                const int nsg = use4 ? backend_ctx->iq1m_mc4_nsg_eff : backend_ctx->iq1m_mv_nsg_eff;
                cl_int ai = 0;
                cl_uint iq1m_y_off = 0;
                cl_mem  iq1m_y_img = ggml_cl_iq1m_mv_aimg(backend_ctx)
                    ? ggml_cl_activation_image(backend_ctx, extra1->data_device, offset1, ne10, ne11, &iq1m_y_off)
                    : nullptr;
                cl_mem  iq1m_y_arg = iq1m_y_img ? iq1m_y_img : backend_ctx->iq1m_grid_img;
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &backend_ctx->iq1m_grid_img));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &iq1m_y_arg));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_uint),  &iq1m_y_off));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &ex0->qs));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &ex0->qh));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &ex0->sc));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(int),      &ne10));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(int),      &ne0));
                CL_CHECK(clSetKernelArg(mk, ai++, sizeof(int),      &ne11));

                // keyed on the column width, not just the type: a one-shot per
                // type logs whichever width happens to dispatch first and leaves
                // the other looking untested
                static bool iq1m_mc_logged[2] = { false, false };
                if (!iq1m_mc_logged[use4 ? 1 : 0]) {
                    iq1m_mc_logged[use4 ? 1 : 0] = true;
                    GGML_LOG_INFO("ggml_opencl: iq1_m multi-column GEMV active (ne11=%d, %d cols)\n", ne11, (int)ncol);
                }

                const size_t rows_wg = ggml_cl_iq1m_mv_r2() ? 128 : 64;
                size_t m_global[3] = { CEIL_DIV((size_t)ne01, rows_wg) * 64,
                                       CEIL_DIV((size_t)ne11, ncol) * (size_t)nsg, 1 };
                size_t m_local[3]  = { 64, (size_t)nsg, 1 };
                backend_ctx->enqueue_ndrange_kernel(mk, 3, m_global, m_local, dst);
                if (iq1m_y_img) { CL_CHECK(clReleaseMemObject(iq1m_y_img)); }
                return;
            }

            if (ggml_cl_iq1m_is_split(backend_ctx, src0)
                    && backend_ctx->mul_mat.kernel_mul_mv_iq1_m_f32_flat
                    && ne00 % 256 == 0
                    && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                ggml_tensor_extra_cl_iq1_m * ex0 =
                    (ggml_tensor_extra_cl_iq1_m *)src0->extra;
                cl_kernel fk = backend_ctx->mul_mat.kernel_mul_mv_iq1_m_f32_flat;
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
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->qs));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->qh));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->sc));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne10));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne0));

                const size_t rows_wg = ggml_cl_iq1m_mv_r2() ? 128 : 64;
                size_t f_global[3] = { CEIL_DIV((size_t)ne01, rows_wg) * 64,
                                       (size_t)ne11 * (size_t)nsg, 1 };
                size_t f_local[3]  = { 64, (size_t)nsg, 1 };
                backend_ctx->enqueue_ndrange_kernel(fk, 3, f_global, f_local, dst);
                if (iq1m_y_img) { CL_CHECK(clReleaseMemObject(iq1m_y_img)); }
                return;
            }

            kernel = backend_ctx->mul_mat.kernel_mul_mv_iq1_m_f32;

            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 1;
                ndst = 4;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 1;
                ndst = 4;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(int),      &offset0));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(int),      &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(int),      &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
            break;
        }
        case GGML_TYPE_TQ1_0: {
            kernel = backend_ctx->mul_mat.kernel_mul_mv_tq1_0_f32;

            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 1;
                ndst = 4;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 1;
                ndst = 4;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(int),      &offset0));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(int),      &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(int),      &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
            break;
        }
        case GGML_TYPE_IQ4_XS: {
            // Workgroup-level K split, in front of the plain plane GEMV. Only for
            // shapes the occupancy heuristic says are under-filled; ksplit == 1 falls
            // through to the kernel below unchanged.
            if (ggml_cl_iq4xs_is_split(backend_ctx, src0)
                    && backend_ctx->mul_mat.kernel_mul_mv_iq4_xs_f32_flat_splitk
                    && backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32
                    && ggml_cl_iq4xs_splitk_on(backend_ctx)
                    && ne00 % 256 == 0 && ne11 == 1
                    && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                const int nsb     = ne00 / 256;
                const int base_wg = (int)CEIL_DIV((size_t)ne01, (size_t)128);
                const int ksplit  = ggml_cl_iq_mv_ksplit(backend_ctx, base_wg, nsb);
                if (ksplit > 1) {
                    ggml_tensor_extra_cl_iq4_xs * ex0 =
                        (ggml_tensor_extra_cl_iq4_xs *)src0->extra;
                    const int nsg = backend_ctx->iq4xs_mv_nsg_eff;
                    backend_ctx->prealloc_splitk_partial.allocate(
                        backend_ctx->context, (size_t)ksplit * (size_t)ne01 * sizeof(float));

                    cl_kernel sk = backend_ctx->mul_mat.kernel_mul_mv_iq4_xs_f32_flat_splitk;
                    cl_int ai = 0;
                    cl_uint iq4xs_y_off = 0;
                    cl_mem  iq4xs_y_img = ggml_cl_iq4xs_mv_aimg(backend_ctx)
                        ? ggml_cl_activation_image(backend_ctx, extra1->data_device, offset1, ne10, ne11, &iq4xs_y_off)
                        : nullptr;
                    cl_mem  iq4xs_y_arg = iq4xs_y_img ? iq4xs_y_img : backend_ctx->iq1s_grid_img;
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),  &iq4xs_y_arg));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_uint), &iq4xs_y_off));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &ex0->q));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &ex0->d));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &ex0->sh));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &ex0->sl));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &extra1->data_device));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_ulong), &offset1));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_splitk_partial.buffer));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(int),      &ne00));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(int),      &ne01));
                    CL_CHECK(clSetKernelArg(sk, ai++, sizeof(int),      &ne10));
                    size_t s_global[3] = { (size_t)base_wg * 64, (size_t)nsg, (size_t)ksplit };
                    size_t s_local[3]  = { 64, (size_t)nsg, 1 };
                    backend_ctx->enqueue_ndrange_kernel(sk, 3, s_global, s_local, dst);
                    if (iq4xs_y_img) { CL_CHECK(clReleaseMemObject(iq4xs_y_img)); }

                    cl_kernel rk = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
                    cl_int ri = 0;
                    CL_CHECK(clSetKernelArg(rk, ri++, sizeof(cl_mem),   &backend_ctx->prealloc_splitk_partial.buffer));
                    CL_CHECK(clSetKernelArg(rk, ri++, sizeof(cl_mem),   &extrad->data_device));
                    CL_CHECK(clSetKernelArg(rk, ri++, sizeof(cl_ulong), &offsetd));
                    CL_CHECK(clSetKernelArg(rk, ri++, sizeof(int),      &ne01));
                    CL_CHECK(clSetKernelArg(rk, ri++, sizeof(int),      &ksplit));
                    size_t r_global[1] = { CEIL_DIV((size_t)ne01, (size_t)64) * 64 };
                    size_t r_local[1]  = { 64 };
                    backend_ctx->enqueue_ndrange_kernel(rk, 1, r_global, r_local, dst);
                    return;
                }
            }

            // Plane-split decode GEMV (GGML_OPENCL_IQ4XS_SOA=1). The weights are
            // feature-major, so one work item per output row makes a wave's read
            // one contiguous run. Must fire for EVERY ne11 the dp4a GEMM declines
            // -- the AoS kernels below would read the planes as blocks.
            if (ggml_cl_iq4xs_is_split(backend_ctx, src0)
                    && backend_ctx->mul_mat.kernel_mul_mv_iq4_xs_f32_flat
                    && ne00 % 256 == 0
                    && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
                ggml_tensor_extra_cl_iq4_xs * ex0 =
                    (ggml_tensor_extra_cl_iq4_xs *)src0->extra;
                const bool mv_wimg = ggml_cl_iq4xs_mv_wimg_on(backend_ctx)
                    && ex0->q_img != nullptr
                    && backend_ctx->mul_mat.kernel_mul_mv_iq4_xs_f32_flat_wimg;
                cl_kernel fk = mv_wimg
                    ? backend_ctx->mul_mat.kernel_mul_mv_iq4_xs_f32_flat_wimg
                    : backend_ctx->mul_mat.kernel_mul_mv_iq4_xs_f32_flat;
                const int nsg = backend_ctx->iq4xs_mv_nsg_eff;
                cl_int ai = 0;
                cl_uint iq4xs_y_off = 0;
                cl_mem  iq4xs_y_img = ggml_cl_iq4xs_mv_aimg(backend_ctx)
                    ? ggml_cl_activation_image(backend_ctx, extra1->data_device, offset1, ne10, ne11, &iq4xs_y_off)
                    : nullptr;
                cl_mem  iq4xs_y_arg = iq4xs_y_img ? iq4xs_y_img : backend_ctx->iq1s_grid_img;
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),  &iq4xs_y_arg));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_uint), &iq4xs_y_off));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   mv_wimg ? &ex0->q_img : &ex0->q));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->d));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->sh));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &ex0->sl));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne10));
                CL_CHECK(clSetKernelArg(fk, ai++, sizeof(int),      &ne0));

                const size_t rows_wg = ggml_cl_iq4xs_mv_r4() ? 256
                                     : ggml_cl_iq4xs_mv_r2() ? 128 : 64;
                size_t f_global[3] = { CEIL_DIV((size_t)ne01, rows_wg) * 64,
                               (size_t)ne11 * (size_t)nsg, 1 };
                size_t f_local[3]  = { 64, (size_t)nsg, 1 };
                backend_ctx->enqueue_ndrange_kernel(fk, 3, f_global, f_local, dst);
                if (iq4xs_y_img) { CL_CHECK(clReleaseMemObject(iq4xs_y_img)); }
                return;
            }

            kernel = backend_ctx->mul_mat.kernel_mul_mv_iq4_xs_f32;

            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 1;
                ndst = 4;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 1;
                ndst = 4;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(int),      &offset0));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(int),      &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(int),      &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
            break;
        }
        case GGML_TYPE_Q2_K: {
            if (ggml_cl_mul_mat_kquant_plane(backend_ctx, src0, src1, dst,
                    extra1, extrad, offset1, offsetd,
                    ne00, ne01, ne02, ne03, ne10, ne11, ne12, ne13, ne0, ne1)) {
                return;
            }
            kernel = backend_ctx->mul_mat.kernel_mul_mv_q2_K_f32;

            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 1;
                ndst = 4;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 1;
                ndst = 4;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(int),      &offset0));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(int),      &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(int),      &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
            break;
        }
        case GGML_TYPE_Q3_K: {
            if (ggml_cl_mul_mat_kquant_plane(backend_ctx, src0, src1, dst,
                    extra1, extrad, offset1, offsetd,
                    ne00, ne01, ne02, ne03, ne10, ne11, ne12, ne13, ne0, ne1)) {
                return;
            }
            kernel = backend_ctx->mul_mat.kernel_mul_mv_q3_K_f32;

            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 1;
                ndst = 2;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 1;
                ndst = 2;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(int),      &offset0));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(int),      &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(int),      &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
            break;
        }
        case GGML_TYPE_Q4_K: {
#ifdef GGML_OPENCL_SOA_Q
            // Intel int8 q8_1 decode GEMV (SYCL-style MMVQ): quantize the single
            // activation column to q8_1, then 1-row-per-subgroup int8 dot against
            // the noshuffle weight. Only when the noshuffle copy exists (small-m
            // weights) and this is a pure n_q==1 decode. kernel=nullptr sentinel
            // makes the shared Q4_K launch below skip.
            if (backend_ctx->gpu_family == INTEL && ne11 == 1 && ne12 == 1 && ne13 == 1 &&
                extra0_q4_K->q_ns != nullptr && backend_ctx->mul_mat.kernel_mul_mv_q4_k_q8_1 != nullptr &&
                backend_ctx->mul_mat.kernel_quant_a_q8_1_i != nullptr) {
                // q_ns is only populated when GGML_OPENCL_Q4K_INT8 is set (load path),
                // so this whole branch is opt-in / default-off.
                cl_int err = CL_SUCCESS;
                cl_buffer_region areg;
                areg.origin = (size_t) offset1;
                areg.size   = (size_t) ne00 * sizeof(float);
                cl_mem a_sub = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &areg, &err);
                CL_CHECK(err);

                const size_t n_blocks = (size_t) ne00 / 32;
                // Persistent activation scratch, grown on demand to the largest K seen.
                // Reused across decode ops so the common case does zero allocation.
                if (backend_ctx->q4k_i8_cap_k < ne00) {
                    if (backend_ctx->q4k_i8_qa) CL_CHECK(clReleaseMemObject(backend_ctx->q4k_i8_qa));
                    if (backend_ctx->q4k_i8_da) CL_CHECK(clReleaseMemObject(backend_ctx->q4k_i8_da));
                    if (backend_ctx->q4k_i8_sa) CL_CHECK(clReleaseMemObject(backend_ctx->q4k_i8_sa));
                    backend_ctx->q4k_i8_qa = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE, (size_t) ne00 * sizeof(cl_char),   NULL, &err); CL_CHECK(err);
                    backend_ctx->q4k_i8_da = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE, n_blocks * sizeof(cl_half),        NULL, &err); CL_CHECK(err);
                    backend_ctx->q4k_i8_sa = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE, n_blocks * sizeof(cl_half),        NULL, &err); CL_CHECK(err);
                    backend_ctx->q4k_i8_cap_k = (int) ne00;
                }
                cl_mem qa = backend_ctx->q4k_i8_qa;
                cl_mem da = backend_ctx->q4k_i8_da;
                cl_mem sa = backend_ctx->q4k_i8_sa;

                cl_int tb = (cl_int) n_blocks;
                cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1_i;
                CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &a_sub));
                CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &qa));
                CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &da));
                CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &sa));
                CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
                size_t q_local[1]  = { 64 };
                size_t q_global[1] = { ((n_blocks + 63) / 64) * 64 };
                backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

                cl_kernel ik = backend_ctx->mul_mat.kernel_mul_mv_q4_k_q8_1;
                int ai = 0;
                CL_CHECK(clSetKernelArg(ik, ai++, sizeof(cl_mem), &extra0_q4_K->q_ns));
                CL_CHECK(clSetKernelArg(ik, ai++, sizeof(cl_mem), &extra0_q4_K->s_ns));
                CL_CHECK(clSetKernelArg(ik, ai++, sizeof(cl_mem), &extra0_q4_K->d_ns));
                CL_CHECK(clSetKernelArg(ik, ai++, sizeof(cl_mem), &extra0_q4_K->dm_ns));
                CL_CHECK(clSetKernelArg(ik, ai++, sizeof(cl_mem), &qa));
                CL_CHECK(clSetKernelArg(ik, ai++, sizeof(cl_mem), &da));
                CL_CHECK(clSetKernelArg(ik, ai++, sizeof(cl_mem), &sa));
                CL_CHECK(clSetKernelArg(ik, ai++, sizeof(cl_mem), &extrad->data_device));
                CL_CHECK(clSetKernelArg(ik, ai++, sizeof(int),    &offsetd));
                CL_CHECK(clSetKernelArg(ik, ai++, sizeof(int),    &ne01));
                CL_CHECK(clSetKernelArg(ik, ai++, sizeof(int),    &ne00));
                size_t g_local[1]  = { 16 };
                size_t g_global[1] = { (size_t) ne01 * 16 };
                backend_ctx->enqueue_ndrange_kernel(ik, 1, g_global, g_local, dst);

                // qa/da/sa persist in backend_ctx; only the activation view is per-call.
                CL_CHECK(clReleaseMemObject(a_sub));
                // Done: return outright rather than falling through to the shared
                // terminal dispatch chain. A kernel=nullptr sentinel is unsafe there —
                // the chain's `else if (kernel == backend_ctx->kernel_mul_mat_f16_*)`
                // comparisons match when that member is also null, dispatching a null
                // kernel (CL_INVALID_KERNEL).
                return;
            }

            kernel = backend_ctx->mul_mat.kernel_mul_mv_q4_K_f32_flat;

            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 1;
                ndst = 16; // 8->16 rows per subgroup — matches N_DST in mul_mv_q4_k_f32_flat.cl (32 spills)
                // Small-output GEMV (e.g. K/V-cur m=1024): N_DST=16 gives only
                // ne01/16 subgroups, starving the EUs. Switch to the N_DST=8
                // variant below ~2560 rows to double occupancy (+38% at m=1024).
                if (ne01 <= 2560 && backend_ctx->mul_mat.kernel_mul_mv_q4_K_f32_flat_ndst8 != nullptr) {
                    kernel = backend_ctx->mul_mat.kernel_mul_mv_q4_K_f32_flat_ndst8;
                    ndst = 8;
                }
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 2;
                ndst = 16;
                static const int ndst4_max_rows = []{
                    const char * e = getenv("GGML_OPENCL_Q4K_NDST4_MAX_ROWS");
                    return (e && e[0]) ? atoi(e) : 512;
                }();
                if (ne01 <= ndst4_max_rows && backend_ctx->mul_mat.kernel_mul_mv_q4_K_f32_flat_ndst4 != nullptr) {
                    kernel = backend_ctx->mul_mat.kernel_mul_mv_q4_K_f32_flat_ndst4;
                    ndst = 4;
                }
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q4_K->q));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q4_K->s));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0_q4_K->d));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra0_q4_K->dm));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(int),      &offset1));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb03));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong), &nb13));
            CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),      &r3));
#else
            kernel = backend_ctx->mul_mat.kernel_mul_mv_q4_K_f32;

            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 1;
                ndst = 4;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 1;
                ndst = 4;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),     &extra0->data_device));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(int),        &offset0));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),     &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(int),        &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),     &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(int),        &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),        &ne00));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),        &ne01));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong),   &nb01));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong),   &nb02));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong),   &nb03));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),        &ne12));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong),   &nb11));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong),   &nb12));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong),   &nb13));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),        &ne0));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),        &ne1));
            CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),        &r2));
            CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),        &r3));
#endif // GGML_OPENCL_SOA_Q
            break;
        }
        case GGML_TYPE_Q5_K: {
#ifdef GGML_OPENCL_SOA_Q
                kernel = backend_ctx->mul_mat.kernel_mul_mv_q5_K_f32_flat;

            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 1;
                ndst = 8; // 4->8 rows per subgroup (2x activation reuse)
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 2;
                ndst = 16;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q5_K->q));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q5_K->qh));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0_q5_K->s));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra0_q5_K->d));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra0_q5_K->dm));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int), &offset1));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int), &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb03));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, 17, sizeof(cl_ulong), &nb13));
            CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 21, sizeof(int),      &r3));
#else
            kernel = backend_ctx->mul_mat.kernel_mul_mv_q5_K_f32;

            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 1;
                ndst = 4;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 1;
                ndst = 4;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(int),      &offset0));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(int),      &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(int),      &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
#endif // GGML_OPENCL_SOA_Q
            break;
        }
        case GGML_TYPE_Q6_K:
#ifdef GGML_OPENCL_SOA_Q
            kernel = backend_ctx->mul_mat.kernel_mul_mv_q6_K_f32_flat;

            // Tile comes from the values the program was built with, so host and
            // kernel cannot drift apart when it is retuned.
            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = backend_ctx->q6k_flat_nsg;
                ndst = backend_ctx->q6k_flat_ndst;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = backend_ctx->q6k_flat_nsg;
                ndst = backend_ctx->q6k_flat_ndst;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            // ne1 > 1 (speculative-decode verify batch, multi-slot serving,
            // perplexity): the single-column kernel re-streams the entire weight
            // for every output column, which for a vocab-scale lm_head means ne1
            // full passes over hundreds of MB. Switch to the multi-column twin,
            // which reads the weight once per N_COLS columns. Same arithmetic per
            // (row, column), so the result is bit-identical.
            //
            // NOT on the old E031 compilers. The multi-column twins are x2ue-only and
            // upstream never had to consider them: they carry their own copy of the
            // vectorised vload4/convert_float4/dot() dequant, which is exactly the idiom
            // ADRENO_OLD_COMPILER exists to avoid, and they have no -D variant and no
            // optimizer-barrier argument. Selecting one here both miscompiles and then
            // trips the arg-17 set below with CL_INVALID_ARG_INDEX. Fall back to the
            // single-column flat kernel, which does carry the workaround.
            if (backend_ctx->q6_k_flat_old_compiler) {
                // keep the single-column kernel selected above
            } else if (ne11 == 2 && ggml_cl_mc_gemv_ok(backend_ctx) &&
                       backend_ctx->mul_mat.kernel_mul_mv_q6_K_f32_flat_mc2 != nullptr) {
                kernel        = backend_ctx->mul_mat.kernel_mul_mv_q6_K_f32_flat_mc2;
                ndst          = backend_ctx->q6k_mc2_ndst;
                ncols_per_wg  = 2;
            } else if (ne11 == 3 && ggml_cl_mc_gemv_ok(backend_ctx) && ggml_cl_env_flag("GGML_OPENCL_Q6K_MC3") &&
                       backend_ctx->mul_mat.kernel_mul_mv_q6_K_f32_flat_mc3 != nullptr) {
                kernel        = backend_ctx->mul_mat.kernel_mul_mv_q6_K_f32_flat_mc3;
                ndst          = backend_ctx->q6k_mc3_ndst;
                ncols_per_wg  = 3;
            } else if (ne11 > 1 && ggml_cl_mc_gemv_ok(backend_ctx) &&
                       backend_ctx->mul_mat.kernel_mul_mv_q6_K_f32_flat_mc4 != nullptr) {
                kernel        = backend_ctx->mul_mat.kernel_mul_mv_q6_K_f32_flat_mc4;
                ndst          = backend_ctx->q6k_mc4_ndst;
                ncols_per_wg  = 4;
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q6_K->ql));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q6_K->qh));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0_q6_K->s));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra0_q6_K->d));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne02));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne10));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &r3));
            // The optimizer-barrier arg exists only in the ADRENO_OLD_COMPILER build of
            // this kernel; conformant compilers get the original 17-arg signature.
            if (kernel == backend_ctx->mul_mat.kernel_mul_mv_q6_K_f32_flat &&
                backend_ctx->q6k_flat_num_args > 17) {
                cl_uchar q6k_mask = 0xFF;   // never 0xFE in prod; see the kernel note
                CL_CHECK(clSetKernelArg(kernel, 17, sizeof(cl_uchar), &q6k_mask));
            }
#else
            kernel = backend_ctx->mul_mat.kernel_mul_mv_q6_K_f32;

            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 2;
                ndst = 1;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 2;
                ndst = 1;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne10));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &r3));
#endif // GGML_OPENCL_SOA_Q
            break;
        case GGML_TYPE_MXFP4: {
#ifdef GGML_OPENCL_SOA_Q
            kernel = backend_ctx->mul_mat.kernel_mul_mv_mxfp4_f32_flat;

            cl_mem q;
            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 2;
                ndst = nth1*2;

                q = extra0_mxfp4->q;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 2;
                ndst = nth1*2;

                q = extra0_mxfp4->q_img;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &q));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_mxfp4->e));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb03));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb13));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r3));
#else
            kernel = backend_ctx->mul_mat.kernel_mul_mv_mxfp4_f32;

            if (backend_ctx->gpu_family == INTEL) {
                nth0 = 16;
                nth1 = 2;
                ndst = nth1*2;
            } else if (backend_ctx->gpu_family == ADRENO) {
                nth0 = 64;
                nth1 = 2;
                ndst = nth1*2;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb03));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb13));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r3));
            CL_CHECK(clSetKernelArg(kernel, 18, sizeof(float)*nth0,nullptr));
#endif
            break;
        }
        default:
            GGML_ASSERT(false && "not implemented");
    }

    if (src0t == GGML_TYPE_Q4_0 || src0t == GGML_TYPE_MXFP4 ||
        src0t == GGML_TYPE_Q4_1 ||
        src0t == GGML_TYPE_Q5_0 ||
        src0t == GGML_TYPE_Q5_1 ||
        src0t == GGML_TYPE_Q8_0 ||
        src0t == GGML_TYPE_Q1_0 ||
        src0t == GGML_TYPE_IQ4_NL ||
        src0t == GGML_TYPE_Q2_K ||
        src0t == GGML_TYPE_Q3_K ||
        src0t == GGML_TYPE_Q2_0 ||
        src0t == GGML_TYPE_TQ2_0 ||
        src0t == GGML_TYPE_NVFP4 ||
        src0t == GGML_TYPE_IQ3_XXS ||
        src0t == GGML_TYPE_IQ3_S ||
        src0t == GGML_TYPE_IQ2_XXS ||
        src0t == GGML_TYPE_IQ2_XS ||
        src0t == GGML_TYPE_IQ2_S ||
        src0t == GGML_TYPE_IQ1_S ||
        src0t == GGML_TYPE_IQ1_M ||
        src0t == GGML_TYPE_TQ1_0 ||
        src0t == GGML_TYPE_IQ4_XS) {
        // Each SIMD group produces N_DST values in the result. Assuming each
        // workgroup has N_SIMDGROUP SIMD groups, then each workgroup will
        // produce N_DST*N_SIMDGROUP values in the result. Hence, the grid size
        // (number of workgroups) will be a nearest multiple of
        // N_DST*N_SIMDGROUP to cover the size of the dimension. Below, 4 is
        // N_DST*N_SIMDGROUP (see the kernel for Q4_0 matmul). ncols_per_wg > 1 only for
        // the multi-column flat q8_0 GEMV, whose workgroup row covers that many columns.
        const size_t n_col_tiles = (size_t)(ne11 + ncols_per_wg - 1)/ncols_per_wg;
        size_t global_work_size[] = {(size_t)(ne01 + ndst-1)/ndst*nth0, n_col_tiles*nth1, (size_t)ne12*ne13};
        size_t local_work_size[] = {(size_t)nth0, (size_t)nth1, 1};

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    } else if (src0t == GGML_TYPE_Q4_K && kernel != nullptr) {
        // kernel == nullptr => the int8 q8_1 decode GEMV already launched above.
        size_t global_work_size[] = {(size_t)(ne01+ndst*nth1-1)/(ndst*nth1)*nth0, (size_t)ne11*nth1, (size_t)ne12*ne13};
        size_t local_work_size[] = {(size_t)nth0, (size_t)nth1, 1};

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    } else if (src0t == GGML_TYPE_Q5_K) {
        size_t global_work_size[] = {(size_t)(ne01+ndst*nth1-1)/(ndst*nth1)*nth0, (size_t)ne11*nth1, (size_t)ne12*ne13};
        size_t local_work_size[] = {(size_t)nth0, (size_t)nth1, 1};

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    } else if (src0t == GGML_TYPE_Q6_K) {
        // ncols_per_wg > 1 only for the multi-column flat GEMV: one workgroup row
        // then covers ncols_per_wg output columns instead of one.
        const size_t n_col_tiles = (size_t)(ne11 + ncols_per_wg - 1)/ncols_per_wg;
        size_t global_work_size[] = {(size_t)(ne01+ndst*nth1-1)/(ndst*nth1)*nth0, n_col_tiles*nth1, (size_t)ne12*ne13};
        size_t local_work_size[] = {(size_t)nth0, (size_t)nth1, 1};

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    } else if (kernel == backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8 ||
               kernel == backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_pair ||
               kernel == backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_y8) {
        // Multi-output decode variants: each WG processes 8 outputs along
        // ne01; ne11 == 1. Same grid shape for both x8 (Q cached) and y8
        // (streaming Q).
        const int64_t n_wg_x = ne01 / 8;
        size_t global_work_size[] = {(size_t)n_wg_x*nth0, (size_t)nth1, (size_t)ne12*ne13};
        size_t local_work_size[]  = {(size_t)nth0, (size_t)nth1, 1};
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    } else if (kernel == backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa4) {
        // GQA-coalesced KQ: one WG per K-head emits N_K_ROWS_GQA=16 K-rows ×
        // r2 Q-heads. Widens the per-WG latency-hiding window vs the original
        // N=8 (post-profile: KQ was 70% of decode at d=16k due to memory-stall
        // serialization on K-row fetches). N=32 regressed 9-11% at long ctx,
        // likely due to I-cache pressure from the unrolled outer loop.
        const int64_t n_wg_x = ne01 / 16;
        size_t global_work_size[] = {(size_t)n_wg_x*nth0, (size_t)nth1, (size_t)ne02*ne13};
        size_t local_work_size[]  = {(size_t)nth0, (size_t)nth1, 1};
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    } else if (kernel == backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_y8_gqa) {
        // GQA-coalesced KQV: one WG per K-head emits 8 DV-rows × r2 Q-heads.
        const int64_t n_wg_x = ne01 / 8;
        size_t global_work_size[] = {(size_t)n_wg_x*nth0, (size_t)nth1, (size_t)ne02*ne13};
        size_t local_work_size[]  = {(size_t)nth0, (size_t)nth1, 1};
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    } else {
        if (kernel == backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_dr) {
            const int NDST_DR = 4;
            size_t global_work_size[] = {(size_t)CEIL_DIV(ne01, NDST_DR)*nth0, (size_t)nth1, (size_t)ne12*ne13};
            size_t local_work_size[]  = {(size_t)nth0, (size_t)nth1, 1};

            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
        } else if (kernel == backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_dr_ls) {
            size_t global_work_size[] = {(size_t)CEIL_DIV(ne01, 2)*nth0, (size_t)nth1, (size_t)ne02*ne03};
            size_t local_work_size[]  = {(size_t)nth0, (size_t)nth1, 1};

            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
        } else if (kernel == backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_col) {
            const int nrows_wg = ne00 <= 128 ? 16 : 8;
            size_t global_work_size[] = {(size_t)(ne01/nrows_wg)*nth0, (size_t)nth1, (size_t)ne02*ne03};
            size_t local_work_size[]  = {(size_t)nth0, (size_t)nth1, 1};

            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
        } else if (kernel == backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_dr_lq) {
            size_t global_work_size[] = {(size_t)CEIL_DIV(ne01, 4)*nth0, (size_t)nth1, (size_t)ne02*ne03};
            size_t local_work_size[]  = {(size_t)nth0, (size_t)nth1, 1};

            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
        } else {
            int64_t ny = (ne11 + nrows - 1)/nrows;
            int64_t nx = kernel == backend_ctx->mul_mat.kernel_mul_mv_f32_f32_r2 ? CEIL_DIV(ne01, 2) : ne01;

            size_t global_work_size[] = {(size_t)nx*nth0, (size_t)ny*nth1, (size_t)ne12*ne13};
            size_t local_work_size[] = {(size_t)nth0, (size_t)nth1, 1};

            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
        }
    }
}

void ggml_cl_mul_mat_ext(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const ggml_tensor * ids = dst->op == GGML_OP_MUL_MAT_ID ? dst->src[2] : nullptr;
    if (ids) {
        ggml_cl_mul_mat_id(backend, src0, src1, dst);
    } else {
        ggml_cl_mul_mat(backend, src0, src1, dst);
    }

    const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
    if (!scale) {
        return;
    }
    GGML_ASSERT(ggml_is_contiguous(dst) && dst->type == GGML_TYPE_F32 && scale->type == GGML_TYPE_F32);

    cl_ulong channel_stride = 0;
    cl_ulong expert_stride  = 0;
    if (!ggml_is_scalar(scale)) {
        if (ids && ggml_is_vector(scale) && scale->ne[0] == src0->ne[2]) {
            expert_stride = scale->nb[0];
        } else {
            channel_stride = scale->nb[0];
            expert_stride  = ids ? scale->nb[1] : 0;
        }
    }

    auto * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    auto * ed = (ggml_tensor_extra_cl *) dst->extra;
    auto * es = (ggml_tensor_extra_cl *) scale->extra;
    auto * ei = ids ? (ggml_tensor_extra_cl *) ids->extra : nullptr;
    const cl_ulong offsetd = ed->offset + dst->view_offs;
    const cl_ulong offsets = es->offset + scale->view_offs;
    const cl_mem   ids_buf = ids ? ei->data_device : nullptr;
    const cl_ulong offseti = ids ? ei->offset + ids->view_offs : 0;
    const cl_ulong ids_nb0 = ids ? ids->nb[0] : 0;
    const cl_ulong ids_nb1 = ids ? ids->nb[1] : 0;
    const cl_long n_expert = src0->ne[2];
    const int ne0 = dst->ne[0];
    const int ne1 = dst->ne[1];

    cl_kernel kernel = backend_ctx->mul.kernel_mul_mat_scale;
    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &ed->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &es->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offsets));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_ulong), &channel_stride));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &expert_stride));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &ids_buf));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offseti));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &ids_nb0));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &ids_nb1));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_long),  &n_expert));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne1));

    // few rows (decode): 1 element per work-item to keep enough work-items, else 8
    const size_t nth   = 128;
    const size_t nrows = (size_t) ne1*dst->ne[2]*dst->ne[3];
    const size_t elems_per_item = nrows < 32 ? 1 : 8;
    const size_t nwg   = CEIL_DIV((size_t) ne0, nth*elems_per_item);
    size_t global_work_size[] = { nwg*nth, (size_t) ne1, (size_t) (dst->ne[2]*dst->ne[3]) };
    size_t local_work_size[]  = { nth, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}
