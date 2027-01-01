#include "../cl-common.h"
#include "../ops.h"

void ggml_cl_load_kernels_soft_max(ggml_backend_opencl_context * backend_ctx) {
    cl_int err;
    const std::string & compile_opts = backend_ctx->kernel_compile_opts;
    // softmax_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "softmax_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("softmax_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->soft_max.kernel_soft_max = clCreateKernel(prog, "kernel_soft_max", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // softmax_f16
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "softmax_f16.cl.h"
        };
#else
        const std::string kernel_src = read_file("softmax_f16.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->soft_max.kernel_soft_max_f16 = clCreateKernel(prog, "kernel_soft_max_f16", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // softmax_4_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "softmax_4_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("softmax_4_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->soft_max.kernel_soft_max_4 = clCreateKernel(prog, "kernel_soft_max_4", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // softmax_4_f16
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "softmax_4_f16.cl.h"
        };
#else
        const std::string kernel_src = read_file("softmax_4_f16.cl");
#endif
        backend_ctx->program_softmax_4_f16 =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->soft_max.kernel_soft_max_4_f16 = clCreateKernel(backend_ctx->program_softmax_4_f16, "kernel_soft_max_4_f16", &err), err));
        CL_CHECK((backend_ctx->soft_max.kernel_soft_max_4_f16_nonorm = clCreateKernel(backend_ctx->program_softmax_4_f16, "kernel_soft_max_4_f16_nonorm", &err), err));
        CL_CHECK((backend_ctx->fa.kernel_fa_scale_rows_f32 = clCreateKernel(backend_ctx->program_softmax_4_f16, "kernel_fa_scale_rows_f32", &err), err));
        CL_CHECK((backend_ctx->soft_max.kernel_soft_max_4_f16_q8 = clCreateKernel(backend_ctx->program_softmax_4_f16, "kernel_soft_max_4_f16_q8", &err), err));
        CL_CHECK((backend_ctx->fa.kernel_fa_p8_fixup = clCreateKernel(backend_ctx->program_softmax_4_f16, "kernel_fa_p8_fixup", &err), err));
        CL_CHECK((backend_ctx->fa.kernel_fa_kqv_direct_f16 = clCreateKernel(backend_ctx->program_softmax_4_f16, "kernel_fa_kqv_direct_f16", &err), err));
        CL_CHECK((backend_ctx->fa.kernel_fa_kqv_direct_reduce = clCreateKernel(backend_ctx->program_softmax_4_f16, "kernel_fa_kqv_direct_reduce", &err), err));
        // The E17 compiler (Adreno 850) runs decode attention through the direct KQV (see
        // ggml_cl_flash_attn_decompose). Sized for 32 columns, its accumulators spill there;
        // a decode batch has at most 8 (n_q x GQA), so build a narrow copy as well.
        if (adreno_art_compiler_quirks(backend_ctx)) {
            cl_program prog_c8 = build_program_from_source(backend_ctx, kernel_src.c_str(),
                                                           compile_opts + " -DFA_KQVD_MAXC=8");
            CL_CHECK((backend_ctx->fa.kernel_fa_kqv_direct_f16_c8 = clCreateKernel(prog_c8, "kernel_fa_kqv_direct_f16", &err), err));
            CL_CHECK(clReleaseProgram(prog_c8));
        } else if (backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E || backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X ||
                   backend_ctx->adreno_gen == ADRENO_GPU_GEN::X1E) {
            // the direct KQV over a q8_0 cache, on the generations that take the int8 KQ
            cl_program prog_q8 = build_program_from_source(backend_ctx, kernel_src.c_str(),
                                                           compile_opts + " -DFA_KQVD_V_Q8_0");
            CL_CHECK((backend_ctx->fa.kernel_fa_kqv_direct_q8_0 = clCreateKernel(prog_q8, "kernel_fa_kqv_direct_f16", &err), err));
            CL_CHECK(clReleaseProgram(prog_q8));
        }
        GGML_LOG_CONT(".");
    }

    // mul_mm_q8_kqv
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_q8_kqv.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_q8_kqv.cl");
#endif
        // Tile sweep knobs, read once: the kernel's KQV_TN / KQV_NB defaults are the shipped
        // values, and the dispatch below must agree with KQV_TN.
        auto env_pow2 = [](const char * name, int def, int lo, int hi) {
            const char * e = getenv(name);
            const int v = (e && e[0]) ? atoi(e) : def;
            return (v >= lo && v <= hi && (v & (v - 1)) == 0) ? v : def;
        };
        backend_ctx->fa_kqv_tn = env_pow2("GGML_OPENCL_FA_KQV_TN", 32, 8, 64);
        backend_ctx->fa_kqv_nb = env_pow2("GGML_OPENCL_FA_KQV_NB", 8, 1, 16);
        const std::string kqv_opts = compile_opts +
            " -DKQV_TN=" + std::to_string(backend_ctx->fa_kqv_tn) +
            " -DKQV_NB=" + std::to_string(backend_ctx->fa_kqv_nb);
        // Non-fatal: the int8 attention GEMMs need dp4a, which compilers without
        // cl_khr_integer_dot_product reject outright, and they are only dispatched on the
        // generations kqv_int8_gen admits. A device that cannot build them keeps the handle
        // null and the decomposed prefill declines to the fused tile.
        backend_ctx->program_mul_mm_q8_kqv = !backend_ctx->has_integer_dot_product ? nullptr :
            build_program_from_source_ex_cached(
                backend_ctx, kernel_src.c_str(), kqv_opts, /*fatal=*/false, "mul_mm_q8_kqv");
        if (backend_ctx->program_mul_mm_q8_kqv != nullptr) {
            CL_CHECK((backend_ctx->fa.kernel_mul_mm_q8_kqv = clCreateKernel(backend_ctx->program_mul_mm_q8_kqv, "kernel_mul_mm_q8_kqv", &err), err));
        }
        GGML_LOG_CONT(".");
    }
}

void ggml_cl_soft_max(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_cl_soft_max_ex(backend, src0, src1, dst, nullptr);
}

void ggml_cl_soft_max_ex(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, cl_mem sums, cl_mem qp, cl_mem dp, int qp_pitch, int use_quantized_v) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    // Softmax can now fuse KQ mask and KQ scale, which used to be two additional
    // ops before softmax. It now also fuses alibi if `max_bias > 0`. For llama,
    // alibi is not used; however, for some other models, it is used.
    // KQ_mask
    if (src1) {
        GGML_ASSERT(src1);
        GGML_ASSERT(src1->extra);
    }

    const ggml_tensor * src2 = dst->src[2];
    if (src2) {
        GGML_ASSERT(src2->extra);
    }

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *)src0->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    ggml_tensor_extra_cl * extra1 = src1 ? (ggml_tensor_extra_cl *)src1->extra : nullptr;
    ggml_tensor_extra_cl * extra2 = src2 ? (ggml_tensor_extra_cl *)src2->extra : nullptr;

    cl_ulong offset0 = extra0->offset + src0->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    cl_ulong offset1 = extra1 ? extra1->offset + src1->view_offs : offset0;
    cl_ulong offset2 = extra2 ? extra2->offset + src2->view_offs : offset0;

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];
    const int ne02 = src0->ne[2];
    const int ne03 = src0->ne[3];

    const cl_long nb01 = src0->nb[1];
    const cl_long nb02 = src0->nb[2];
    const cl_long nb03 = src0->nb[3];

    const int ne12 = src1 ? src1->ne[2] : 0;
    const int ne13 = src1 ? src1->ne[3] : 0;

    const cl_long nb11 = src1 ? src1->nb[1] : 0;
    const cl_long nb12 = src1 ? src1->nb[2] : 0;
    const cl_long nb13 = src1 ? src1->nb[3] : 0;

    const cl_long nb1 = dst->nb[1];
    const cl_long nb2 = dst->nb[2];
    const cl_long nb3 = dst->nb[3];

    float scale, max_bias;
    memcpy(&scale,    dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, dst->op_params + 1, sizeof(float));

    const int n_head      = src0->ne[2];
    const int n_head_log2 = 1u << (uint32_t) floorf(log2f((float) n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    const bool use_f16 = (src1 && src1->type == GGML_TYPE_F16);

    // Local size must be wave size. Each workgroup is a wave, working on a row,
    // where a row corresponds to leading dimension.
    int nth = MIN(32, ne00);

    if (backend_ctx->gpu_family == INTEL) {
        // This is the same as the initial value.
        nth = MIN(32, ne00);
    }
    else if (backend_ctx->gpu_family == ADRENO) {
        nth = 64;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

    cl_kernel kernel;

    if (ne00%4 == 0) {
        if (use_f16) {
            // With a sums buffer the caller wants the normalisation deferred: this variant leaves
            // exp(x - max) in dst and publishes the row sums for the consumer to fold in.
            // qp/dp additionally ask for P as u8 + per-32-block scale, for the dp4a KQV.
            kernel = (sums && qp && dp) ? backend_ctx->soft_max.kernel_soft_max_4_f16_q8
                   : sums               ? backend_ctx->soft_max.kernel_soft_max_4_f16_nonorm
                                        : backend_ctx->soft_max.kernel_soft_max_4_f16;
        } else {
            kernel = backend_ctx->soft_max.kernel_soft_max_4;
        }
    } else {
        if (use_f16) {
            kernel = backend_ctx->soft_max.kernel_soft_max_f16;
        } else {
            kernel = backend_ctx->soft_max.kernel_soft_max;
        }
    }

    cl_uint a = 0;
    const cl_ulong offset_zero = 0;
    if (sums && qp && dp) {
        const int qp_pitch_i = qp_pitch > 0 ? qp_pitch : ne00;
        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &qp));
        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &offset_zero));
        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &dp));
        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &offset_zero));
        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &qp_pitch_i));
    }
    if (sums) {
        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &sums));
        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &offset_zero));
    }
    CL_CHECK(clSetKernelArg(kernel, a+0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel, a+1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel, a+2, sizeof(cl_mem),   extra1 ? &extra1->data_device : &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel, a+3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel, a+4, sizeof(cl_mem),   extra2 ? &extra2->data_device : &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel, a+5, sizeof(cl_ulong), &offset2));
    CL_CHECK(clSetKernelArg(kernel, a+6, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel, a+7, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel, a+8, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel, a+9, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel, a+10, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, a+11, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, a+12, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, a+13, sizeof(int),      &ne13));
    CL_CHECK(clSetKernelArg(kernel, a+14, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, a+15, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, a+16, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(kernel, a+17, sizeof(cl_ulong), &nb1));
    CL_CHECK(clSetKernelArg(kernel, a+18, sizeof(cl_ulong), &nb2));
    CL_CHECK(clSetKernelArg(kernel, a+19, sizeof(cl_ulong), &nb3));
    CL_CHECK(clSetKernelArg(kernel, a+20, sizeof(float),    &scale));
    CL_CHECK(clSetKernelArg(kernel, a+21, sizeof(float),    &max_bias));
    CL_CHECK(clSetKernelArg(kernel, a+22, sizeof(float),    &m0));
    CL_CHECK(clSetKernelArg(kernel, a+23, sizeof(float),    &m1));
    CL_CHECK(clSetKernelArg(kernel, a+24, sizeof(int),      &n_head_log2));
    if (sums && qp && dp) {
        CL_CHECK(clSetKernelArg(kernel, a+25, sizeof(int),  &use_quantized_v));
    }

    size_t global_work_size[] = {(size_t)ne01*nth, (size_t)ne02, (size_t)ne03};
    size_t local_work_size[] = {(size_t)nth, 1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}
