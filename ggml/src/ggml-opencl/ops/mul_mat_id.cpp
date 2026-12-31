#include "../cl-common.h"
#include "../ops.h"

#include <climits>
#include <initializer_list>


// Copy bytes into a scratch buffer as a kernel, so the copy is ordered with the rest of the graph
// in a recording (a recording captures NDRange kernels only; clEnqueueCopyBuffer would run at
// capture time instead of at replay). Falls back to clEnqueueCopyBuffer when the flat copy kernel
// is unavailable or the size is not a whole number of floats.
static void ggml_cl_copy_to_scratch(ggml_backend_opencl_context * backend_ctx, cl_mem src, cl_ulong src_off,
                                    cl_mem dst, size_t bytes) {
    cl_kernel k = backend_ctx->cpy.kernel_cpy_f32_f32_flat;
    if (k == nullptr || bytes % sizeof(float) != 0) {
        CL_CHECK(clEnqueueCopyBuffer(backend_ctx->queue, src, dst, src_off, 0, bytes, 0, NULL, NULL));
        return;
    }
    const cl_ulong nelem   = (cl_ulong) (bytes / sizeof(float));
    const cl_ulong n4      = nelem / 4;
    const cl_ulong dst_off = 0;
    CL_CHECK(clSetKernelArg(k, 0, sizeof(cl_mem),   &src));
    CL_CHECK(clSetKernelArg(k, 1, sizeof(cl_ulong), &src_off));
    CL_CHECK(clSetKernelArg(k, 2, sizeof(cl_mem),   &dst));
    CL_CHECK(clSetKernelArg(k, 3, sizeof(cl_ulong), &dst_off));
    CL_CHECK(clSetKernelArg(k, 4, sizeof(cl_ulong), &nelem));
    CL_CHECK(clSetKernelArg(k, 5, sizeof(cl_ulong), &n4));
    const size_t items = (size_t) n4 + ((nelem % 4) ? 1 : 0);
    const size_t lsz   = MIN((size_t) 64, backend_ctx->max_workgroup_size);
    size_t global_work_size[] = { ((items + lsz - 1) / lsz) * lsz, 1, 1 };
    size_t local_work_size[]  = { lsz, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(k, 1, global_work_size, local_work_size, nullptr);
}

void ggml_cl_moe_combine_fused(ggml_backend_t backend, const ggml_tensor * mul, const ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    const ggml_tensor * experts = mul->src[0];
    const ggml_tensor * weights = mul->src[1];

    ggml_tensor_extra_cl * ee = (ggml_tensor_extra_cl *)experts->extra;
    ggml_tensor_extra_cl * ew = (ggml_tensor_extra_cl *)weights->extra;
    ggml_tensor_extra_cl * ed = (ggml_tensor_extra_cl *)dst->extra;
    cl_ulong off_e = ee->offset + experts->view_offs;
    cl_ulong off_w = ew->offset + weights->view_offs;
    cl_ulong off_d = ed->offset + dst->view_offs;

    const int n_embd4 = (int)(experts->ne[0] / 4);
    const int k       = (int)experts->ne[1];
    const int nt      = (int)experts->ne[2];
    const cl_uint e1 = (cl_uint)(experts->nb[1] / sizeof(float));
    const cl_uint e2 = (cl_uint)(experts->nb[2] / sizeof(float));
    const cl_uint w1 = (cl_uint)(weights->nb[1] / sizeof(float));
    const cl_uint w2 = (cl_uint)(weights->nb[2] / sizeof(float));
    const cl_uint d1 = (cl_uint)(dst->nb[1] / sizeof(float));

    // The router weights are tiny ([1,k,nt]) and may share a pool buffer with the output;
    // copy them into a private scratch so the fused kernel never reads aliased memory.
    const size_t w_bytes = ggml_nbytes(weights);
    backend_ctx->prealloc_moe_combine_w.allocate(backend_ctx->context, w_bytes);
    ggml_cl_copy_to_scratch(backend_ctx, ew->data_device, off_w, backend_ctx->prealloc_moe_combine_w.buffer, w_bytes);
    cl_mem   w_dev = backend_ctx->prealloc_moe_combine_w.buffer;
    cl_ulong w_off = 0;

    cl_kernel kernel = backend_ctx->mul_mat_id.kernel_moe_combine_f32;
    int a = 0;
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &ee->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &off_e));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &w_dev));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &w_off));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &ed->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &off_d));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &n_embd4));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &k));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &nt));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_uint),  &e1));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_uint),  &e2));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_uint),  &w1));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_uint),  &w2));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_uint),  &d1));

    size_t lws[2] = { 64, 1 };
    size_t gws[2] = { (size_t)(((n_embd4 + 63) / 64) * 64), (size_t)nt };
    backend_ctx->enqueue_ndrange_kernel(kernel, 2, gws, lws, (ggml_tensor *)dst);
}

bool use_q4_0_bin_kernels(const ggml_backend_opencl_context *backend_ctx, const ggml_tensor *tensor);

void ggml_cl_moe_bias_glu_fused(ggml_backend_t backend, ggml_tensor * gate_mm, const ggml_tensor * gate_add,
                                ggml_tensor * up_mm, const ggml_tensor * up_add, const ggml_tensor * glu) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

    ggml_cl_mul_mat_ext(backend, gate_mm->src[0], gate_mm->src[1], gate_mm);
    ggml_cl_mul_mat_ext(backend, up_mm->src[0], up_mm->src[1], up_mm);

    const ggml_tensor * gbias = gate_add->src[1];
    const ggml_tensor * ubias = up_add->src[1];
    const ggml_tensor * ids   = gate_add->src[2];

    ggml_tensor_extra_cl * eg  = (ggml_tensor_extra_cl *) gate_mm->extra;
    ggml_tensor_extra_cl * egb = (ggml_tensor_extra_cl *) gbias->extra;
    ggml_tensor_extra_cl * eu  = (ggml_tensor_extra_cl *) up_mm->extra;
    ggml_tensor_extra_cl * eub = (ggml_tensor_extra_cl *) ubias->extra;
    ggml_tensor_extra_cl * ei  = (ggml_tensor_extra_cl *) ids->extra;
    ggml_tensor_extra_cl * ed  = (ggml_tensor_extra_cl *) glu->extra;

    cl_ulong off_g  = eg->offset  + gate_mm->view_offs;
    cl_ulong off_gb = egb->offset + gbias->view_offs;
    cl_ulong off_u  = eu->offset  + up_mm->view_offs;
    cl_ulong off_ub = eub->offset + ubias->view_offs;
    cl_ulong off_i  = ei->offset  + ids->view_offs;
    cl_ulong off_d  = ed->offset  + glu->view_offs;

    const cl_ulong nb01_g = gate_mm->nb[1];
    const cl_ulong nb02_g = gate_mm->nb[2];
    const cl_ulong nb01_u = up_mm->nb[1];
    const cl_ulong nb02_u = up_mm->nb[2];
    const cl_ulong nb11_g = gbias->nb[1];
    const cl_ulong nb11_u = ubias->nb[1];
    const cl_ulong nb21   = ids->nb[1];
    const cl_ulong nbd1   = glu->nb[1];
    const cl_ulong nbd2   = glu->nb[2];

    const int ne0 = (int) glu->ne[0];
    const float alpha = ggml_get_op_params_f32(glu, 2);
    const float limit = ggml_get_op_params_f32(glu, 3);

    cl_kernel kernel = backend_ctx->mul_mat_id.kernel_add_id_add_id_swiglu_oai;

    int i = 0;
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &eg->data_device));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &off_g));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &egb->data_device));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &off_gb));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &eu->data_device));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &off_u));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &eub->data_device));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &off_ub));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &ei->data_device));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &off_i));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &ed->data_device));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &off_d));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &nb01_g));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &nb02_g));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &nb01_u));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &nb02_u));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &nb11_g));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &nb11_u));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &nb21));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &nbd1));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &nbd2));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(float),    &limit));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(float),    &alpha));

    const int nth = MIN(ne0, (int) backend_ctx->get_kernel_workgroup_size(kernel));
    size_t global_work_size[] = { (size_t) glu->ne[1] * nth, (size_t) glu->ne[2], 1 };
    size_t local_work_size[]  = { (size_t) nth, 1, 1 };

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, glu);
}

// Fusion B dispatch: the combine, reading the RAW matmul output and adding the
// per-expert bias row inline. See ggml_opencl_can_fuse_moe_bias_combine.
void ggml_cl_moe_bias_combine_fused(ggml_backend_t backend, const ggml_tensor * add,
                                           const ggml_tensor * mul, const ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;

    const ggml_tensor * experts = add->src[0];   // raw matmul output, bias not yet applied
    const ggml_tensor * bias    = add->src[1];
    const ggml_tensor * ids     = add->src[2];
    const ggml_tensor * weights = mul->src[1];

    ggml_tensor_extra_cl * ee = (ggml_tensor_extra_cl *)experts->extra;
    ggml_tensor_extra_cl * eb = (ggml_tensor_extra_cl *)bias->extra;
    ggml_tensor_extra_cl * ei = (ggml_tensor_extra_cl *)ids->extra;
    ggml_tensor_extra_cl * ew = (ggml_tensor_extra_cl *)weights->extra;
    ggml_tensor_extra_cl * ed = (ggml_tensor_extra_cl *)dst->extra;
    cl_ulong off_e = ee->offset + experts->view_offs;
    cl_ulong off_b = eb->offset + bias->view_offs;
    cl_ulong off_i = ei->offset + ids->view_offs;
    cl_ulong off_w = ew->offset + weights->view_offs;
    cl_ulong off_d = ed->offset + dst->view_offs;

    const int n_embd4 = (int)(experts->ne[0] / 4);
    const int k       = (int)experts->ne[1];
    const int nt      = (int)experts->ne[2];
    const cl_uint e1 = (cl_uint)(experts->nb[1] / sizeof(float));
    const cl_uint e2 = (cl_uint)(experts->nb[2] / sizeof(float));
    const cl_uint w1 = (cl_uint)(weights->nb[1] / sizeof(float));
    const cl_uint w2 = (cl_uint)(weights->nb[2] / sizeof(float));
    const cl_uint d1 = (cl_uint)(dst->nb[1] / sizeof(float));
    const cl_ulong nb_b1 = bias->nb[1];
    const cl_ulong nb_i1 = ids->nb[1];

    const size_t w_bytes = ggml_nbytes(weights);
    backend_ctx->prealloc_moe_combine_w.allocate(backend_ctx->context, w_bytes);
    ggml_cl_copy_to_scratch(backend_ctx, ew->data_device, off_w, backend_ctx->prealloc_moe_combine_w.buffer, w_bytes);
    cl_mem   w_dev = backend_ctx->prealloc_moe_combine_w.buffer;
    cl_ulong w_off = 0;

    cl_kernel kernel = backend_ctx->mul_mat_id.kernel_moe_combine_bias_f32;
    int a = 0;
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &ee->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &off_e));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &w_dev));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &w_off));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &eb->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &off_b));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &ei->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &off_i));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &ed->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &off_d));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &n_embd4));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &k));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &nt));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_uint),  &e1));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_uint),  &e2));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_uint),  &w1));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_uint),  &w2));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_uint),  &d1));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb_b1));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb_i1));

    size_t lws[2] = { 64, 1 };
    size_t gws[2] = { (size_t)(((n_embd4 + 63) / 64) * 64), (size_t)nt };
    backend_ctx->enqueue_ndrange_kernel(kernel, 2, gws, lws, dst);
}

void ggml_cl_load_kernels_mul_mat_id(ggml_backend_opencl_context * backend_ctx) {
    cl_int err;
    const std::string & compile_opts = backend_ctx->kernel_compile_opts;

    // the per-program option strings built further down start from the std alone
    auto opencl_c_std =
        std::string("CL") + std::to_string(backend_ctx->opencl_c_version.major) + "." + std::to_string(backend_ctx->opencl_c_version.minor);

    std::string CL_moe_compile_opts = std::string("-cl-std=") + opencl_c_std +
            " -cl-mad-enable "
            " -cl-fast-relaxed-math";

    // mul_mat_id_utils
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mat_id_utils.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mat_id_utils.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat_id.kernel_moe_zero_dst = clCreateKernel(prog, "kernel_moe_zero_dst", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // moe_add_id_glu
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "moe_add_id_glu.cl.h"
        };
#else
        const std::string kernel_src = read_file("moe_add_id_glu.cl");
#endif
        backend_ctx->program_moe_add_id_glu =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_add_id_add_id_swiglu_oai =
            clCreateKernel(backend_ctx->program_moe_add_id_glu, "kernel_add_id_add_id_swiglu_oai", &err), err));
        GGML_LOG_CONT(".");
    }

    // moe_sort_by_expert
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "moe_sort_by_expert.cl.h"
        };
#else
        const std::string kernel_src = read_file("moe_sort_by_expert.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_moe_histogram = clCreateKernel(prog, "kernel_moe_histogram", &err), err));
        CL_CHECK((backend_ctx->mul_mat_id.kernel_moe_scan = clCreateKernel(prog, "kernel_moe_scan", &err), err));
        CL_CHECK((backend_ctx->mul_mat_id.kernel_moe_fill = clCreateKernel(prog, "kernel_moe_fill", &err), err));
        CL_CHECK((backend_ctx->mul_mat_id.kernel_moe_scatter = clCreateKernel(prog, "kernel_moe_scatter", &err), err));
        CL_CHECK((backend_ctx->mul_mat_id.kernel_moe_scatter_det = clCreateKernel(prog, "kernel_moe_scatter_det", &err), err));
        CL_CHECK((backend_ctx->mul_mat_id.kernel_moe_scatter_stable = clCreateKernel(prog, "kernel_moe_scatter_stable", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // moe_combine (fused router-weight mul + cross-expert sum)
    {
    #ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "moe_combine.cl.h"
        };
    #else
        const std::string kernel_src = read_file("moe_combine.cl");
    #endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat_id.kernel_moe_combine_f32 =
                    clCreateKernel(prog, "kernel_moe_combine_f32", &err), err));
        CL_CHECK((backend_ctx->mul_mat_id.kernel_moe_combine_bias_f32 =
                    clCreateKernel(prog, "kernel_moe_combine_bias_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_id_f32_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_id_f32_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_id_f32_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat_id.kernel_mul_mv_id_f32_f32 = clCreateKernel(prog, "kernel_mul_mv_id_f32_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_id_f32_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_id_f32_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_id_f32_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat_id.kernel_mul_mm_id_f32_f32 = clCreateKernel(prog, "kernel_mul_mm_id_f32_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_id_q4_0_f32_8x_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_id_q4_0_f32_8x_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_id_q4_0_f32_8x_flat.cl");
#endif
        // Rows per subgroup: 4 on the E17 compiler (Adreno 850), where it is measured faster,
        // 8 elsewhere. GGML_OPENCL_MOE_FLAT_NDST overrides (2, 4, 8 or 16).
        backend_ctx->moe_flat_ndst = adreno_art_compiler_quirks(backend_ctx) ? 4 : 8;
        if (const char * e = getenv("GGML_OPENCL_MOE_FLAT_NDST")) {
            const int v = atoi(e);
            if (v == 2 || v == 4 || v == 8 || v == 16) {
                backend_ctx->moe_flat_ndst = v;
            }
        }
        const std::string flat_opts = backend_ctx->moe_flat_ndst == 8 ? compile_opts
            : compile_opts + " -DMOE_NDST=" + std::to_string(backend_ctx->moe_flat_ndst);
        backend_ctx->program_mul_mv_id_q4_0_f32_8x_flat =
            build_program_from_source(backend_ctx, kernel_src.c_str(), flat_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_mul_mv_id_q4_0_f32_8x_flat = clCreateKernel(backend_ctx->program_mul_mv_id_q4_0_f32_8x_flat, "kernel_mul_mv_id_q4_0_f32_8x_flat", &err), err));
        GGML_LOG_CONT(".");
    }

    // mul_mv_id_q8_0_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_id_q8_0_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_id_q8_0_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_mul_mv_id_q8_0_f32 = clCreateKernel(prog, "kernel_mul_mv_id_q8_0_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_id_iq4_xs_f32 (AoS experts)
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_id_iq4_xs_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_id_iq4_xs_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_mul_mv_id_iq4_xs_f32 = clCreateKernel(prog, "kernel_mul_mv_id_iq4_xs_f32", &err), err));
        backend_ctx->mul_mat_id.kernel_gemm_moe_iq4_xs_f32_aos = clCreateKernel(prog, "kernel_gemm_moe_iq4_xs_f32_aos", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat_id.kernel_gemm_moe_iq4_xs_f32_aos = nullptr; }
        backend_ctx->mul_mat_id.kernel_mul_mv_id_iq4_xs_f32_glu2 = clCreateKernel(prog, "kernel_mul_mv_id_iq4_xs_f32_glu2", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat_id.kernel_mul_mv_id_iq4_xs_f32_glu2 = nullptr; }
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_id_f16_f32 (f16 and bf16 MoE experts; bf16 is stored as f16 on the device)
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_id_f16_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_id_f16_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat_id.kernel_mul_mv_id_f16_f32 = clCreateKernel(prog, "kernel_mul_mv_id_f16_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_id_q8_0_f32_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_id_q8_0_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_id_q8_0_f32_flat.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_mul_mv_id_q8_0_f32_flat = clCreateKernel(prog, "kernel_mul_mv_id_q8_0_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_id_mxfp4_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_id_mxfp4_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_id_mxfp4_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_mul_mv_id_mxfp4_f32 = clCreateKernel(prog, "kernel_mul_mv_id_mxfp4_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_id_mxfp4_f32_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_id_mxfp4_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_id_mxfp4_f32_flat.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_mul_mv_id_mxfp4_f32_flat = clCreateKernel(prog, "kernel_mul_mv_id_mxfp4_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }
}

// The router ids of a MoE GEMV as a sub-buffer. A sub-buffer origin must be aligned to
// CL_DEVICE_MEM_BASE_ADDR_ALIGN; ids viewed at another offset are copied to an aligned buffer first.
static cl_mem ggml_cl_moe_gemv_ids(ggml_backend_opencl_context * backend_ctx, cl_mem buf, cl_ulong offset, size_t size, cl_int * status) {
    cl_buffer_region region;
    region.origin = offset;
    region.size   = size;
    if (offset % backend_ctx->alignment != 0) {
        backend_ctx->prealloc_router_ids.allocate(backend_ctx->context, size);
        CL_CHECK(clEnqueueCopyBuffer(backend_ctx->queue, buf, backend_ctx->prealloc_router_ids.buffer, offset, 0, size, 0, NULL, NULL));
        buf = backend_ctx->prealloc_router_ids.buffer;
        region.origin = 0;
    }
    return clCreateSubBuffer(buf, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, status);
}

static void moe_router_reoerder(ggml_backend_t backend, const ggml_tensor * src, int ne20) {
    cl_int err;
    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra = (ggml_tensor_extra_cl *)src->extra;
    cl_ulong offset = extra->offset + src->view_offs;

    const int ne21 = src->ne[1];
    const int nb21 = src->nb[1];
    const int ne02 = nb21 / src->nb[0];
    const int n_tile_size = 32;
    const int max_post_router_tile = (ne20 * ne21 / n_tile_size) + ne02;

    cl_buffer_region region;
    region.origin = offset;
    region.size = nb21 * ne21;
    cl_mem src_buf = extra->data_device;
    if (offset % backend_ctx->alignment != 0) {
        // A sub-buffer origin must be aligned to CL_DEVICE_MEM_BASE_ADDR_ALIGN; a router
        // table viewed at another offset is copied to an aligned buffer first.
        backend_ctx->prealloc_router_ids.allocate(backend_ctx->context, region.size);
        CL_CHECK(clEnqueueCopyBuffer(backend_ctx->queue, extra->data_device, backend_ctx->prealloc_router_ids.buffer,
                                     offset, 0, region.size, 0, NULL, NULL));
        src_buf = backend_ctx->prealloc_router_ids.buffer;
        region.origin = 0;
    }
    cl_mem original_router_buf = clCreateSubBuffer(src_buf, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);

    backend_ctx->prealloc_post_router.allocate(backend_ctx->context, sizeof(int) * max_post_router_tile * n_tile_size);
    backend_ctx->moe_reorder_ids = src;
    region.origin = 0;
    region.size = sizeof(int) * max_post_router_tile * n_tile_size;
    cl_mem post_router_buf = clCreateSubBuffer(backend_ctx->prealloc_post_router.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);

    backend_ctx->prealloc_emap.allocate(backend_ctx->context, sizeof(short) * max_post_router_tile);
    region.origin = 0;
    region.size = sizeof(short) * max_post_router_tile;
    cl_mem emap_buf = clCreateSubBuffer(backend_ctx->prealloc_emap.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);

    // kernel_moe_scan clears the histogram after reading it, so it only has to start zeroed:
    // clear it whenever the buffer is (re)created
    if (sizeof(int) * ne02 > backend_ctx->prealloc_hist.size) {
        backend_ctx->prealloc_hist.allocate(backend_ctx->context, sizeof(int) * ne02);
        const int zero = 0;
        CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, backend_ctx->prealloc_hist.buffer, &zero, sizeof(zero), 0, sizeof(int) * ne02, 0, nullptr, nullptr));
    }
    region.origin = 0;
    region.size = sizeof(int) * ne02;
    cl_mem hist_buf = clCreateSubBuffer(backend_ctx->prealloc_hist.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);

    backend_ctx->prealloc_tile_offset.allocate(backend_ctx->context, sizeof(int) * ne02);
    region.origin = 0;
    region.size = sizeof(int) * ne02;
    cl_mem tile_offset_buf = clCreateSubBuffer(backend_ctx->prealloc_tile_offset.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);

    backend_ctx->prealloc_slot_counter.allocate(backend_ctx->context, sizeof(int) * ne02);
    region.origin = 0;
    region.size = sizeof(int) * ne02;
    cl_mem slot_counter_buf = clCreateSubBuffer(backend_ctx->prealloc_slot_counter.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);

    backend_ctx->prealloc_total_tiles.allocate(backend_ctx->context, sizeof(int));
    region.origin = 0;
    region.size = sizeof(int);
    cl_mem total_tiles_buf = clCreateSubBuffer(backend_ctx->prealloc_total_tiles.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);

    // Histogram
    cl_kernel kernel = backend_ctx->mul_mat_id.kernel_moe_histogram;
    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &original_router_buf));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &hist_buf));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int), &ne21));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int), &ne20));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int), &ne02));

    size_t histogram_global_size[] = {(size_t)(((ne21 + 63) / 64) * 64), static_cast<size_t>(ne20), 1};
    size_t histogram_local_size[] = {64, 1, 1};
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, histogram_global_size, histogram_local_size, src);

    // Scan
    kernel = backend_ctx->mul_mat_id.kernel_moe_scan;
    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &hist_buf));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &tile_offset_buf));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &total_tiles_buf));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem), &slot_counter_buf));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int), &n_tile_size));
    CL_CHECK(clSetKernelArg(kernel, 5, sizeof(int), &ne02));

    size_t scan_global_size[] = {1};
    size_t scan_local_size[] = {1};
    backend_ctx->enqueue_ndrange_kernel(kernel, 1, scan_global_size, scan_local_size, src);

    // Fill
    kernel = backend_ctx->mul_mat_id.kernel_moe_fill;
    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &post_router_buf));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &total_tiles_buf));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int), &n_tile_size));

    size_t fill_global_size[] = {(size_t)(((max_post_router_tile + 63) / 64) * 64), n_tile_size, 1};
    size_t fill_local_size[] = {64, 1, 1};
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, fill_global_size, fill_local_size, src);

    // Scatter. GGML_OPENCL_MOE_DET_SCATTER=1 swaps in the deterministic-slot twin;
    // diagnostic only (O(N*topK) per work-item), for isolating whether a result
    // depends on the atomic_inc slot ordering.
    static const bool det_scatter = []{ const char * e = getenv("GGML_OPENCL_MOE_DET_SCATTER"); return e && e[0] != '0'; }();
    // GGML_OPENCL_MOE_STABLE_SCATTER=1 selects the production-shaped deterministic
    // scatter (one workgroup per expert, block-ranked) instead of the racy atomic one.
    static const bool stable_scatter = []{
        const char * e = getenv("GGML_OPENCL_MOE_STABLE_SCATTER");
        return !e || e[0] == '\0' || e[0] != '0';
    }();
    if (stable_scatter) {
        kernel = backend_ctx->mul_mat_id.kernel_moe_scatter_stable;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &original_router_buf));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &post_router_buf));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &emap_buf));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem), &tile_offset_buf));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int), &ne21));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(int), &ne20));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(int), &ne02));

    } else if (det_scatter) {
        kernel = backend_ctx->mul_mat_id.kernel_moe_scatter_det;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &original_router_buf));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &post_router_buf));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &emap_buf));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem), &tile_offset_buf));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int), &ne21));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(int), &ne20));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(int), &ne02));
    } else {
        kernel = backend_ctx->mul_mat_id.kernel_moe_scatter;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &original_router_buf));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &post_router_buf));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &emap_buf));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem), &tile_offset_buf));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem), &slot_counter_buf));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(int), &ne21));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(int), &ne20));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(int), &ne02));
    }

    if (stable_scatter) {
        // one workgroup (one wave) per expert; each ranks its own tokens
        size_t stable_gws[2] = { 64, (size_t)ne02 };
        size_t stable_lws[2] = { 64, 1 };
        backend_ctx->enqueue_ndrange_kernel(kernel, 2, stable_gws, stable_lws, src);
    } else {
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, histogram_global_size, histogram_local_size, src);
    }

    // [MOE_TILES] env-gated padding probe: read back total_tiles (= Sum_e
    // ceil(k_e/n_tile_size)) and compare to the ideal tile count for the real
    // routing count. Quantifies the per-expert tile-padding waste. Blocking
    // readback perturbs timing -> diagnostic only.
    if (getenv("GGML_OPENCL_MOE_TILES_DEBUG")) {
        int h_total = 0;
        clFinish(backend_ctx->queue);
        CL_CHECK(clEnqueueReadBuffer(backend_ctx->queue, total_tiles_buf, CL_TRUE, 0, sizeof(int), &h_total, 0, NULL, NULL));
        const int routings = ne20 * ne21;
        const int ideal    = (routings + n_tile_size - 1) / n_tile_size;
        const int slots     = h_total * n_tile_size;
        fprintf(stderr, "[MOE_TILES] routings=%d (ne20=%d ne21=%d nexp=%d) total_tiles=%d ideal=%d slots=%d pad=%.1f%%\n",
                routings, ne20, ne21, ne02, h_total, ideal, slots,
                routings > 0 ? 100.0 * (slots - routings) / routings : 0.0);
        fflush(stderr);
    }

    CL_CHECK(clReleaseMemObject(original_router_buf));
    CL_CHECK(clReleaseMemObject(hist_buf));
    CL_CHECK(clReleaseMemObject(tile_offset_buf));
    CL_CHECK(clReleaseMemObject(total_tiles_buf));
    CL_CHECK(clReleaseMemObject(slot_counter_buf));
    CL_CHECK(clReleaseMemObject(post_router_buf));
    CL_CHECK(clReleaseMemObject(emap_buf));
}

// Whether a kernel declares an argument at index idx (probe for optional
// trailing args whose presence depends on the prebuilt kernel-lib version).
static bool cl_kernel_has_arg(cl_kernel kernel, cl_uint idx) {
    cl_uint n_args = 0;
    if (clGetKernelInfo(kernel, CL_KERNEL_NUM_ARGS, sizeof(n_args), &n_args, NULL) != CL_SUCCESS) {
        return false;
    }
    return idx < n_args;
}

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
static void ggml_cl_moe_gemm_malu_bin(
        ggml_backend_opencl_context * backend_ctx, cl_kernel kernel, std::initializer_list<cl_mem> weights, bool use_sa,
        cl_mem sub_buf_src1_pre, cl_mem buf_src2, cl_mem buf_src2_emap,
        cl_mem dst_data, cl_ulong offsetd, size_t n_dst, const ggml_tensor * dst,
        int ne00, int ne01, unsigned short map_ratio, int max_post_router_tile, int n_tile_size) {
    cl_int status;

    const size_t tok_slots = (size_t)max_post_router_tile * n_tile_size;
    const size_t n_blocks  = tok_slots * (ne00 / 32);
    backend_ctx->prealloc_moe_qa.allocate(backend_ctx->context, tok_slots * ne00 * sizeof(cl_char));
    backend_ctx->prealloc_moe_da.allocate(backend_ctx->context, n_blocks * sizeof(cl_half));
    backend_ctx->prealloc_moe_sa.allocate(backend_ctx->context, n_blocks * sizeof(cl_half));

    const cl_uint n_kblocks = (cl_uint)(ne00 / 32);
    cl_uint ne00_u = ne00;
    cl_uint tile_u = n_tile_size;
    cl_kernel rq = backend_ctx->mul_mat_id.kernel_moe_reorder_quant_a_q8_1;
    CL_CHECK(clSetKernelArg(rq, 0, sizeof(cl_mem),         &sub_buf_src1_pre));
    CL_CHECK(clSetKernelArg(rq, 1, sizeof(cl_mem),         &buf_src2));
    CL_CHECK(clSetKernelArg(rq, 2, sizeof(cl_mem),         &backend_ctx->prealloc_moe_qa.buffer));
    CL_CHECK(clSetKernelArg(rq, 3, sizeof(cl_mem),         &backend_ctx->prealloc_moe_da.buffer));
    CL_CHECK(clSetKernelArg(rq, 4, sizeof(cl_mem),         &backend_ctx->prealloc_moe_sa.buffer));
    CL_CHECK(clSetKernelArg(rq, 5, sizeof(cl_mem),         &(backend_ctx->prealloc_total_tiles.buffer)));
    CL_CHECK(clSetKernelArg(rq, 6, sizeof(cl_uint),        &ne00_u));
    CL_CHECK(clSetKernelArg(rq, 7, sizeof(unsigned short), &map_ratio));
    CL_CHECK(clSetKernelArg(rq, 8, sizeof(cl_uint),        &tile_u));
    CL_CHECK(clSetKernelArg(rq, 9, sizeof(cl_uint),        &n_kblocks));
    size_t rq_local[2]  = { 32, 1 };
    size_t rq_global[2] = { (size_t)(((n_kblocks + 31) / 32) * 32), tok_slots };
    backend_ctx->enqueue_ndrange_kernel(rq, 2, rq_global, rq_local, dst);

    // dst as an image
    cl_buffer_region region;
    region.origin = offsetd;
    region.size = n_dst * sizeof(float);
    cl_mem sub_buf_dst = clCreateSubBuffer(dst_data, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
    CL_CHECK(status);
    cl_image_format image_format_buf_dst = {CL_R, CL_FLOAT};
    cl_image_desc image_desc_buf_dst = {CL_MEM_OBJECT_IMAGE1D_BUFFER, n_dst, 0,0,0,0,0,0,0, {sub_buf_dst}};
    cl_mem buf_dst_image = clCreateImage(backend_ctx->context, CL_MEM_WRITE_ONLY, &image_format_buf_dst, &image_desc_buf_dst, NULL, &status);
    CL_CHECK(status);

    int aidx = 0;
    for (cl_mem w : weights) {
        CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(cl_mem), &w));
    }
    CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
    CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
    if (use_sa) {
        CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
    }
    CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(cl_mem), &buf_src2));
    CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(cl_mem), &buf_src2_emap));
    CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(cl_mem), &buf_dst_image));
    CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(cl_mem), &(backend_ctx->prealloc_total_tiles.buffer)));
    CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(int),    &ne00));
    CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(int),    &ne01));
    CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(int),    &backend_ctx->adreno_use_moe_ragged_dp4));

    size_t dp_global[3] = { 64, (size_t)((ne01 + 63) / 64), (size_t)max_post_router_tile };
    size_t dp_local[3]  = { 64, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, dp_global, dp_local, dst);

    clReleaseMemObject(sub_buf_dst);
    clReleaseMemObject(buf_dst_image);
}

// Whether the register-A / packed-B build of a coopmat MoE GEMM will serve it (see ggml_cl_moe_gemm_coopmat).
static bool ggml_cl_moe_coopmat_rp_on(const ggml_backend_opencl_context * backend_ctx, cl_kernel kernel) {
    static const bool rp_on = [] { const char * e = getenv("GGML_OPENCL_MOE_COOPMAT_RP"); return !e || atoi(e) != 0; }();
    return rp_on && kernel != nullptr && backend_ctx->mul_mat_id.kernel_moe_reorder_b_f16_packed != nullptr &&
           backend_ctx->mul_mat.moe_coopmat_rp.count(kernel) != 0;
}

// Whether a coopmat MoE GEMM that outranks the dp4a one serves the type: its v2 build or its register-A build.
static bool ggml_cl_moe_coopmat_fast(const ggml_backend_opencl_context * backend_ctx, cl_kernel kernel) {
    return ggml_cl_moe_coopmat_rp_on(backend_ctx, kernel) ||
           (kernel != nullptr && backend_ctx->mul_mat.moe_coopmat_v2.count(kernel) != 0);
}

// Run a cl_qcom_kernel_cooperative_matrix MoE GEMM: f16 reorder of the activations, then the GEMM.
// The weight buffers come first in the kernel args, in the order of the ns kernel of the same type.
static void ggml_cl_moe_gemm_coopmat(
        ggml_backend_opencl_context * backend_ctx, cl_kernel kernel, std::initializer_list<cl_mem> weights,
        cl_mem sub_buf_src1_pre, cl_mem buf_src2, cl_mem buf_src2_emap,
        cl_mem dst_data, cl_ulong offsetd, size_t n_dst, const ggml_tensor * dst,
        int ne00, int ne01, unsigned short map_ratio, int max_post_router_tile, int n_tile_size) {
    cl_int status;

    // f16 reordered activations, read by the coopmat kernel as a buffer
    cl_buffer_region region;
    region.origin = 0;
    region.size = (size_t)ne00 * max_post_router_tile * n_tile_size * sizeof(cl_half);
    backend_ctx->prealloc_act_trans.allocate(backend_ctx->context, region.size);
    cl_mem buf_src1_reordered = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
    CL_CHECK(status);

    // the register-A / packed-B build where there is one; GGML_OPENCL_MOE_COOPMAT_RP=0 keeps the original
    const bool packed = ggml_cl_moe_coopmat_rp_on(backend_ctx, kernel);
    if (packed) {
        kernel = backend_ctx->mul_mat.moe_coopmat_rp.at(kernel);
    }

    cl_kernel rk = packed ? backend_ctx->mul_mat_id.kernel_moe_reorder_b_f16_packed : backend_ctx->mul_mat_id.kernel_moe_reorder_b_f16;
    unsigned int ne00_u = ne00;
    unsigned int tile_u = n_tile_size;
    CL_CHECK(clSetKernelArg(rk, 0, sizeof(cl_mem),         &sub_buf_src1_pre));
    CL_CHECK(clSetKernelArg(rk, 1, sizeof(cl_mem),         &buf_src2));
    CL_CHECK(clSetKernelArg(rk, 2, sizeof(cl_mem),         &buf_src1_reordered));
    CL_CHECK(clSetKernelArg(rk, 3, sizeof(cl_mem),         &(backend_ctx->prealloc_total_tiles.buffer)));
    CL_CHECK(clSetKernelArg(rk, 4, sizeof(unsigned int),   &ne00_u));
    CL_CHECK(clSetKernelArg(rk, 5, sizeof(unsigned short), &map_ratio));
    CL_CHECK(clSetKernelArg(rk, 6, sizeof(unsigned int),   &tile_u));

    size_t rk_local_size[3]  = {256, 1, 1};
    size_t rk_global_size[3] = {(size_t)(((ne00 / 8) + 255) / 256 * 256), (size_t)max_post_router_tile * n_tile_size, 1};
    backend_ctx->enqueue_ndrange_kernel(rk, 3, rk_global_size, rk_local_size, dst);

    // dst as an image
    region.origin = offsetd;
    region.size = n_dst * sizeof(float);
    cl_mem sub_buf_dst = clCreateSubBuffer(dst_data, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
    CL_CHECK(status);
    cl_image_format image_format_buf_dst = {CL_R, CL_FLOAT};
    cl_image_desc image_desc_buf_dst = {CL_MEM_OBJECT_IMAGE1D_BUFFER, n_dst, 0,0,0,0,0,0,0, {sub_buf_dst}};
    cl_mem buf_dst_image = clCreateImage(backend_ctx->context, CL_MEM_WRITE_ONLY, &image_format_buf_dst, &image_desc_buf_dst, NULL, &status);
    CL_CHECK(status);

    int arg_idx = 0;
    for (cl_mem w : weights) {
        CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem), &w));
    }
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),  &buf_src1_reordered));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),  &buf_src2));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),  &buf_src2_emap));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),  &buf_dst_image));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),  &(backend_ctx->prealloc_total_tiles.buffer)));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),     &ne00));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),     &ne01));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_uint), &backend_ctx->adreno_use_moe_ragged));
    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_uint), &backend_ctx->adreno_moe_ragged_skip_gran));

    // coopmat kernels need a uniform NDRange
    size_t global_size[3] = {64, (size_t)((ne01 + 63) / 64), (size_t)max_post_router_tile};
    size_t local_size[3]  = {64, 1, 1};
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_size, local_size, dst);

    clReleaseMemObject(buf_src1_reordered);
    clReleaseMemObject(sub_buf_dst);
    clReleaseMemObject(buf_dst_image);
}
#endif

static void ggml_cl_mul_mat_id_float(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    cl_kernel kernel = backend_ctx->mul_mat_id.kernel_mul_mv_id_f32_f32;
    const ggml_tensor * src2 = dst->src[2];
    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *) src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extra2 = (ggml_tensor_extra_cl *) src2->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    const cl_ulong offset0 = extra0->offset + src0->view_offs;
    const cl_ulong offset1 = extra1->offset + src1->view_offs;
    const cl_ulong offset2 = extra2->offset + src2->view_offs;
    const cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int ncols = src0->ne[0];
    const int ne11  = src1->ne[1];
    const int nrows = dst->ne[0];
    // BF16 tensors are stored as F16 on the device. Activations remain F32.
    const int src0_f16 = src0->type == GGML_TYPE_F32 ? 0 : 1;

    const cl_ulong nb01 = src0->nb[1];
    const cl_ulong nb02 = src0->nb[2];
    const cl_ulong nb11 = src1->nb[1];
    const cl_ulong nb12 = src1->nb[2];
    const cl_ulong nb20 = src2->nb[0];
    const cl_ulong nb21 = src2->nb[1];
    const cl_ulong nb1  = dst->nb[1];
    const cl_ulong nb2  = dst->nb[2];

    // The router uses the IDs row stride as its expert count.
    const size_t router_experts = src2->nb[1]/sizeof(int32_t);
    if (src1->ne[2] >= 16 && ncols >= 64 && nrows >= 32 && ggml_is_contiguous(dst) &&
        src2->nb[0] == sizeof(int32_t) && src2->nb[1] % sizeof(int32_t) == 0 &&
        router_experts >= (size_t) src0->ne[2] && router_experts <= 1024 &&
        dst->ne[1]*dst->ne[2] >= (int64_t) router_experts*4 &&
        dst->ne[1]*dst->ne[2] >= 16384/nrows &&
        dst->ne[1]*dst->ne[2] <= INT_MAX - 32*(int64_t) router_experts) {
        const int nused = dst->ne[1];
        const size_t max_tiles = (size_t) nused*dst->ne[2]/32 + router_experts;
        moe_router_reoerder(backend, src2, nused);
        backend_ctx->toggle_reorder = true;
        const float zero = 0.0f;
        CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, extrad->data_device, &zero, sizeof(zero), offsetd, ggml_nbytes(dst), 0, nullptr, nullptr));
        kernel = backend_ctx->mul_mat_id.kernel_mul_mm_id_f32_f32;
        CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
        CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
        CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
        CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
        CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &backend_ctx->prealloc_post_router.buffer));
        CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_mem),   &backend_ctx->prealloc_emap.buffer));
        CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &backend_ctx->prealloc_total_tiles.buffer));
        CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ncols));
        CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &nrows));
        CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne11));
        CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &nused));
        CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &src0_f16));
        CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb01));
        CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_ulong), &nb02));
        CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong), &nb11));
        CL_CHECK(clSetKernelArg(kernel, 17, sizeof(cl_ulong), &nb12));
        CL_CHECK(clSetKernelArg(kernel, 18, sizeof(cl_ulong), &nb1));
        CL_CHECK(clSetKernelArg(kernel, 19, sizeof(cl_ulong), &nb2));
        size_t global_work_size[] = {(size_t) ((nrows + 63)/64)*128, max_tiles};
        size_t local_work_size[] = {128, 1};
        backend_ctx->enqueue_ndrange_kernel(kernel, 2, global_work_size, local_work_size, dst);
        return;
    }

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra2->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offset2));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ncols));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne11));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &src0_f16));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_ulong), &nb20));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong), &nb21));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(cl_ulong), &nb1));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(cl_ulong), &nb2));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &nrows));

    size_t global_work_size[] = {(size_t) ((dst->ne[0] + 3)/4)*64, (size_t) dst->ne[1], (size_t) dst->ne[2]};
    size_t local_work_size[]  = {64, 1, 1};
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

// Should a MoE batch go to the per-token GEMV rather than the tiled GEMM? Each token costs
// one weight pass in the GEMV, while the GEMM pads every expert to a 32-token tile, so the
// GEMV wins while the experts see few tokens each. Measured on the Adreno 850 (E17): the
// GEMV wins while the batch averages up to ~2 tokens per expert (Qwen3-30B-A3B, 128 experts
// top 8: up to 16 tokens; granite-3.0-3B-A800M, 40 experts top 8: 8 yes, 16 no), up to
// max_tokens. On the other X2-class parts (X2-90, Adreno 840) the GEMV wins for the
// spec-decode verify batch and 2..4-way multi-slot decode while the experts see well under
// one token each -- 2 * tokens * used < experts -- and the GEMM wins once tokens start to
// share experts, since it reads each expert once for all of them (at 4 tokens: gpt-oss-20b,
// 32 experts top 4, -3.9% on the GEMV; granite-3.0-3b-a800m, 40 top 8, -10%; Qwen3-30B-A3B
// and gemma-4-26B-A4B, 128 top 8, +13% / +5%; Qwen3.6-35B-A3B, 256 top 8, +16%). Capped at
// 4 tokens. Elsewhere unmeasured, so decode only. GGML_OPENCL_MOE_GEMV_MAX_TOK overrides
// with a plain token limit.
bool ggml_cl_moe_small_batch(const ggml_backend_opencl_context * backend_ctx, int n_tokens, int n_used, int n_expert, int max_tokens) {
    if (n_tokens <= 1) {
        return true;
    }
    static const char * env = getenv("GGML_OPENCL_MOE_GEMV_MAX_TOK");
    if (env && env[0]) {
        return n_tokens <= std::max(1, atoi(env));
    }
    if (adreno_art_compiler_quirks(backend_ctx)) {
        return n_tokens <= max_tokens && (int64_t) n_tokens * n_used <= 2 * (int64_t) n_expert;
    }
    return backend_ctx->adreno_x2_class() && n_tokens <= 4 &&
           2 * (int64_t) n_tokens * n_used < (int64_t) n_expert;
}

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
// The post-router tables are rebuilt when an ARGSORT raised toggle_reorder, which only a graph
// that routes in the same graph does. Ids from anywhere else (a graph input, a test) would run
// on tables built for other ids, or on none at all: CL_INVALID_MEM_OBJECT on the 850, a hang on
// the X2. Also rebuild when the routing tensor is not the one the tables came from.
static bool ggml_cl_moe_reorder_needed(const ggml_backend_opencl_context * backend_ctx,
                                       const ggml_tensor * src0, const ggml_tensor * src2) {
    return strstr(src0->name, "as") != NULL || backend_ctx->toggle_reorder ||
           backend_ctx->moe_reorder_ids != src2 ||
           backend_ctx->prealloc_post_router.buffer == nullptr || backend_ctx->prealloc_emap.buffer == nullptr;
}

// Prefill over AoS IQ experts (iq4_xs / iq2_* / iq1_m): group the tokens by expert with the shared
// reorder pipeline and run the tiled GEMM, which reads each expert weight once per 32-token tile;
// the per-slot GEMV re-reads it for every token. Returns false (caller runs the GEMV) for small
// batches or an unsupported routing layout. Does not depend on the converted-weight MoE layout, so
// it also serves the parts use_adreno_moe_kernels declines. GGML_OPENCL_MOE_GEMM_IQ=0 opts out.
static bool ggml_cl_moe_gemm_iq_aos(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1,
                                    const ggml_tensor * src2, ggml_tensor * dst, cl_kernel kernel, cl_mem grid_img) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    static const bool on = !ggml_cl_env_flag_zero("GGML_OPENCL_MOE_GEMM_IQ");
    if (!on || kernel == nullptr || backend_ctx->gpu_family != ADRENO ||
        backend_ctx->mul_mat_id.kernel_moe_reorder_b == nullptr) {
        return false;
    }

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];
    const int ne02 = src0->ne[2];
    const int ne10 = src1->ne[0];
    const int ne11 = src1->ne[1];
    const int ne12 = src1->ne[2];
    const int ne20 = src2->ne[0];
    const int ne21 = src2->ne[1];
    const int ne0  = dst->ne[0];
    const int ne1  = dst->ne[1];
    const int ne2  = dst->ne[2];
    const cl_ulong nb01 = src0->nb[1];
    const cl_ulong nb02 = src0->nb[2];

    if (ggml_cl_moe_small_batch(backend_ctx, ne12, ne20, ne02, 32)) {
        return false;
    }
    const unsigned short map_ratio = (unsigned short) (ne20 / ne11);
    if (!((map_ratio == 1) || (map_ratio == ne20)) || ne00 % 256 != 0) {
        return false;
    }

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *) src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;
    const cl_ulong offset0 = extra0->offset + src0->view_offs;
    const cl_ulong offset1 = extra1->offset + src1->view_offs;
    const cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int n_tile_size = 32;
    const int max_post_router_tile = (ne20 * ne21 / n_tile_size) + ne02;
    cl_int status;

    if (ggml_cl_moe_reorder_needed(backend_ctx, src0, src2)) {
        moe_router_reoerder(backend, src2, ne20);
        backend_ctx->toggle_reorder = false;
    }

    cl_buffer_region region;
    region.origin = 0;
    region.size = sizeof(int) * max_post_router_tile * n_tile_size;
    cl_mem buf_src2 = clCreateSubBuffer(backend_ctx->prealloc_post_router.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
    CL_CHECK(status);

    region.origin = 0;
    region.size = sizeof(short) * max_post_router_tile;
    cl_mem buf_src2_emap = clCreateSubBuffer(backend_ctx->prealloc_emap.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
    CL_CHECK(status);

    // iq4_xs: the codes index a signed int8 table, so the experts run the int8 dot GEMM against
    // q8_1 activations (reorder and quantization fused). GGML_OPENCL_IQ4XS_MOE_DP4A=0 opts out.
    static const bool iq4xs_dp4a_on = [] {
        const char * e = getenv("GGML_OPENCL_IQ4XS_MOE_DP4A");
        return !(e && strcmp(e, "0") == 0);
    }();
    if (src0->type == GGML_TYPE_IQ4_XS && iq4xs_dp4a_on && backend_ctx->has_integer_dot_product &&
        backend_ctx->mul_mat_id.kernel_gemm_moe_iq4_xs_q8_1_dp4a != nullptr &&
        backend_ctx->mul_mat_id.kernel_moe_reorder_quant_a_q8_1 != nullptr) {
        region.origin = offset1;
        region.size = (size_t) ne10 * ne11 * ne12 * sizeof(float);
        cl_mem sub_buf_src1_pre = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
        CL_CHECK(status);

        const size_t tok_slots = (size_t) max_post_router_tile * n_tile_size;
        const size_t n_blocks  = tok_slots * (ne00 / 32);
        backend_ctx->prealloc_moe_qa.allocate(backend_ctx->context, tok_slots * ne00 * sizeof(cl_char));
        backend_ctx->prealloc_moe_da.allocate(backend_ctx->context, n_blocks * sizeof(cl_half));
        backend_ctx->prealloc_moe_sa.allocate(backend_ctx->context, n_blocks * sizeof(cl_half));

        const cl_uint n_kblocks = (cl_uint) (ne00 / 32);
        const cl_uint ne00_q    = (cl_uint) ne00;
        const cl_uint tile_q    = (cl_uint) n_tile_size;
        cl_kernel rq = backend_ctx->mul_mat_id.kernel_moe_reorder_quant_a_q8_1;
        CL_CHECK(clSetKernelArg(rq, 0, sizeof(cl_mem),         &sub_buf_src1_pre));
        CL_CHECK(clSetKernelArg(rq, 1, sizeof(cl_mem),         &buf_src2));
        CL_CHECK(clSetKernelArg(rq, 2, sizeof(cl_mem),         &backend_ctx->prealloc_moe_qa.buffer));
        CL_CHECK(clSetKernelArg(rq, 3, sizeof(cl_mem),         &backend_ctx->prealloc_moe_da.buffer));
        CL_CHECK(clSetKernelArg(rq, 4, sizeof(cl_mem),         &backend_ctx->prealloc_moe_sa.buffer));
        CL_CHECK(clSetKernelArg(rq, 5, sizeof(cl_mem),         &(backend_ctx->prealloc_total_tiles.buffer)));
        CL_CHECK(clSetKernelArg(rq, 6, sizeof(cl_uint),        &ne00_q));
        CL_CHECK(clSetKernelArg(rq, 7, sizeof(unsigned short), &map_ratio));
        CL_CHECK(clSetKernelArg(rq, 8, sizeof(cl_uint),        &tile_q));
        CL_CHECK(clSetKernelArg(rq, 9, sizeof(cl_uint),        &n_kblocks));
        size_t rq_local[2]  = { 32, 1 };
        size_t rq_global[2] = { (size_t) (((n_kblocks + 31) / 32) * 32), tok_slots };
        backend_ctx->enqueue_ndrange_kernel(rq, 2, rq_global, rq_local, dst);

        region.origin = offsetd;
        region.size = (size_t) ne0 * ne1 * ne2 * sizeof(float);
        cl_mem sub_buf_dst = clCreateSubBuffer(extrad->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
        CL_CHECK(status);
        cl_image_format ifd = {CL_R, CL_FLOAT};
        cl_image_desc idd = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>((size_t) ne0 * ne1 * ne2), 0,0,0,0,0,0,0, {sub_buf_dst}};
        cl_mem buf_dst_image = clCreateImage(backend_ctx->context, CL_MEM_WRITE_ONLY, &ifd, &idd, NULL, &status);
        CL_CHECK(status);

        const cl_uint ne01_q = (cl_uint) ne01;
        cl_kernel dk = backend_ctx->mul_mat_id.kernel_gemm_moe_iq4_xs_q8_1_dp4a;
        int a = 0;
        CL_CHECK(clSetKernelArg(dk, a++, sizeof(cl_mem),   &extra0->data_device));
        CL_CHECK(clSetKernelArg(dk, a++, sizeof(cl_ulong), &offset0));
        CL_CHECK(clSetKernelArg(dk, a++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
        CL_CHECK(clSetKernelArg(dk, a++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
        CL_CHECK(clSetKernelArg(dk, a++, sizeof(cl_mem),   &buf_src2));
        CL_CHECK(clSetKernelArg(dk, a++, sizeof(cl_mem),   &buf_src2_emap));
        CL_CHECK(clSetKernelArg(dk, a++, sizeof(cl_mem),   &buf_dst_image));
        CL_CHECK(clSetKernelArg(dk, a++, sizeof(cl_mem),   &(backend_ctx->prealloc_total_tiles.buffer)));
        CL_CHECK(clSetKernelArg(dk, a++, sizeof(cl_uint),  &ne00_q));
        CL_CHECK(clSetKernelArg(dk, a++, sizeof(cl_uint),  &ne01_q));
        CL_CHECK(clSetKernelArg(dk, a++, sizeof(cl_ulong), &nb01));
        CL_CHECK(clSetKernelArg(dk, a++, sizeof(cl_ulong), &nb02));
        CL_CHECK(clSetKernelArg(dk, a++, sizeof(int),      &backend_ctx->adreno_use_moe_ragged_dp4));

        size_t local_size[3]  = {64, 1, 1};
        size_t global_size[3] = {64, static_cast<size_t>((ne01 + 63) / 64), static_cast<size_t>(max_post_router_tile)};
        backend_ctx->enqueue_ndrange_kernel(dk, 3, global_size, local_size, dst);

        clReleaseMemObject(sub_buf_src1_pre);
        clReleaseMemObject(buf_src2);
        clReleaseMemObject(buf_src2_emap);
        clReleaseMemObject(sub_buf_dst);
        clReleaseMemObject(buf_dst_image);
        return true;
    }

    // reorder activations: tokens grouped by expert into tiles of 32
    region.origin = offset1;
    region.size = (size_t) ne10 * ne11 * ne12 * sizeof(float);
    cl_mem sub_buf_src1_pre = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
    CL_CHECK(status);

    region.origin = 0;
    region.size = (size_t) ne00 * max_post_router_tile * n_tile_size * sizeof(float);
    backend_ctx->prealloc_act_trans.allocate(backend_ctx->context, region.size);
    cl_mem buf_src1_reordered = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
    CL_CHECK(status);
    cl_image_format image_format_buf_src1 = {CL_RGBA, CL_FLOAT};
    cl_image_desc image_desc_buf_src1 = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>((size_t) ne00 * max_post_router_tile * n_tile_size / 4), 0,0,0,0,0,0,0, {buf_src1_reordered}};
    cl_mem image_src1_reordered = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &image_format_buf_src1, &image_desc_buf_src1, NULL, &status);
    CL_CHECK(status);

    const unsigned int ne00_u = (unsigned int) ne00;
    const unsigned int tile_u = (unsigned int) n_tile_size;
    cl_kernel rk = backend_ctx->mul_mat_id.kernel_moe_reorder_b;
    CL_CHECK(clSetKernelArg(rk, 0, sizeof(cl_mem),         &sub_buf_src1_pre));
    CL_CHECK(clSetKernelArg(rk, 1, sizeof(cl_mem),         &buf_src2));
    CL_CHECK(clSetKernelArg(rk, 2, sizeof(cl_mem),         &buf_src1_reordered));
    CL_CHECK(clSetKernelArg(rk, 3, sizeof(cl_mem),         &(backend_ctx->prealloc_total_tiles.buffer)));
    CL_CHECK(clSetKernelArg(rk, 4, sizeof(unsigned int),   &ne00_u));
    CL_CHECK(clSetKernelArg(rk, 5, sizeof(unsigned short), &map_ratio));
    CL_CHECK(clSetKernelArg(rk, 6, sizeof(unsigned int),   &tile_u));
    size_t reorder_b_local_size[3]  = {256, 1, 1};
    size_t reorder_b_global_size[3] = {static_cast<size_t>(((ne00 / 4) + 255) / 256 * 256), static_cast<size_t>(max_post_router_tile * n_tile_size), 1};
    backend_ctx->enqueue_ndrange_kernel(rk, 3, reorder_b_global_size, reorder_b_local_size, dst);

    region.origin = offsetd;
    region.size = (size_t) ne0 * ne1 * ne2 * sizeof(float);
    cl_mem sub_buf_dst = clCreateSubBuffer(extrad->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
    CL_CHECK(status);
    cl_image_format image_format_buf_dst = {CL_R, CL_FLOAT};
    cl_image_desc image_desc_buf_dst = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>((size_t) ne0 * ne1 * ne2), 0,0,0,0,0,0,0, {sub_buf_dst}};
    cl_mem buf_dst_image = clCreateImage(backend_ctx->context, CL_MEM_WRITE_ONLY, &image_format_buf_dst, &image_desc_buf_dst, NULL, &status);
    CL_CHECK(status);

    const unsigned int ne01_u = (unsigned int) ne01;
    int a = 0;
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),       &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong),     &offset0));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),       &image_src1_reordered));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),       &buf_src2));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),       &buf_src2_emap));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),       &buf_dst_image));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),       &(backend_ctx->prealloc_total_tiles.buffer)));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(unsigned int), &ne00_u));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(unsigned int), &ne01_u));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong),     &nb01));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong),     &nb02));
    if (grid_img != nullptr) {
        CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &grid_img));
    }

    size_t local_size[3]  = {64, 1, 1};
    size_t global_size[3] = {64, static_cast<size_t>((ne01 + 63) / 64), static_cast<size_t>(max_post_router_tile)};
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_size, local_size, dst);

    clReleaseMemObject(sub_buf_src1_pre);
    clReleaseMemObject(buf_src1_reordered);
    clReleaseMemObject(image_src1_reordered);
    clReleaseMemObject(buf_src2);
    clReleaseMemObject(buf_src2_emap);
    clReleaseMemObject(sub_buf_dst);
    clReleaseMemObject(buf_dst_image);
    return true;
}

// The same prefill over cl_qcom_kernel_cooperative_matrix (850): the expert weights are dequantized
// from their GGUF blocks into f16 tiles for the matrix unit (kernel_gemm_moe_iq_f32_coopmat). The f32
// tiled GEMM above reached ~0.9 TFLOP/s on iq2_xxs; the 850's coopmat q4_K GEMM runs ~12.
// GGML_OPENCL_MOE_IQ_COOPMAT=0 opts out.
static bool ggml_cl_moe_gemm_iq_coopmat(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1,
                                        const ggml_tensor * src2, ggml_tensor * dst, cl_kernel kernel, cl_mem grid_img) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    static const bool on = !ggml_cl_env_flag_zero("GGML_OPENCL_MOE_IQ_COOPMAT");
    if (!on || kernel == nullptr || grid_img == nullptr || backend_ctx->gpu_family != ADRENO ||
        backend_ctx->mul_mat_id.kernel_moe_reorder_b_f16 == nullptr) {
        return false;
    }

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];
    const int ne02 = src0->ne[2];
    const int ne11 = src1->ne[1];
    const int ne12 = src1->ne[2];
    const int ne20 = src2->ne[0];
    const int ne21 = src2->ne[1];
    const cl_ulong nb01 = src0->nb[1];
    const cl_ulong nb02 = src0->nb[2];

    if (ggml_cl_moe_small_batch(backend_ctx, ne12, ne20, ne02, 32)) {
        return false;
    }
    const unsigned short map_ratio = (unsigned short) (ne20 / ne11);
    if (!((map_ratio == 1) || (map_ratio == ne20)) || ne00 % 256 != 0 || ne01 % 64 != 0) {
        return false;
    }

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *) src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;
    const cl_ulong offset0 = extra0->offset + src0->view_offs;
    const cl_ulong offset1 = extra1->offset + src1->view_offs;
    const cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int n_tile_size = 32;
    const int max_post_router_tile = (ne20 * ne21 / n_tile_size) + ne02;
    cl_int status;

    if (ggml_cl_moe_reorder_needed(backend_ctx, src0, src2)) {
        moe_router_reoerder(backend, src2, ne20);
        backend_ctx->toggle_reorder = false;
    }

    cl_buffer_region region;
    region.origin = 0;
    region.size = sizeof(int) * max_post_router_tile * n_tile_size;
    cl_mem buf_src2 = clCreateSubBuffer(backend_ctx->prealloc_post_router.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
    CL_CHECK(status);

    region.origin = 0;
    region.size = sizeof(short) * max_post_router_tile;
    cl_mem buf_src2_emap = clCreateSubBuffer(backend_ctx->prealloc_emap.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
    CL_CHECK(status);

    region.origin = offset1;
    region.size = (size_t) src1->ne[0] * ne11 * ne12 * sizeof(float);
    cl_mem sub_buf_src1_pre = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
    CL_CHECK(status);

    // the arguments past the shared coopmat ones: where the AoS expert blocks are
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb02));
    ggml_cl_moe_gemm_coopmat(backend_ctx, kernel, { extra0->data_device, grid_img },
            sub_buf_src1_pre, buf_src2, buf_src2_emap, extrad->data_device, offsetd,
            (size_t) dst->ne[0] * dst->ne[1] * dst->ne[2], dst,
            ne00, ne01, map_ratio, max_post_router_tile, n_tile_size);

    clReleaseMemObject(sub_buf_src1_pre);
    clReleaseMemObject(buf_src2);
    clReleaseMemObject(buf_src2_emap);
    return true;
}
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

// The prebuilt q4_K / q6_K MoE dp4a GEMMs of kernel library 0.0.14+. On the X2-90 the
// q6_K one is faster than the f32 prebuilt GEMM q6_K MoE otherwise takes, so it is on by
// default; the q4_K one loses to the two-rows-per-lane source GEMM, so it is off.
// GGML_OPENCL_MOE_QK_DP4A_BIN=0/1 sets both; _Q4K_DP4A_BIN / _Q6K_DP4A_BIN override per type.
static bool ggml_cl_moe_qk_dp4a_bin_on(const char * type_env, bool def) {
    const char * t = getenv(type_env);
    if (t && *t) {
        return atoi(t) != 0;
    }
    static const char * e = getenv("GGML_OPENCL_MOE_QK_DP4A_BIN");
    if (e && *e) {
        return atoi(e) != 0;
    }
    return def;
}

void ggml_cl_mul_mat_id(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (src0->type == GGML_TYPE_F32) {
        ggml_cl_mul_mat_id_float(backend, src0, src1, dst);
        return;
    }

    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    const ggml_tensor * src2 = dst->src[2];
    GGML_ASSERT(src2);
    GGML_ASSERT(src2->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extra2 = (ggml_tensor_extra_cl *)src2->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset0 = extra0->offset + src0->view_offs;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offset2 = extra2->offset + src2->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    GGML_UNUSED(offset0);

#ifdef GGML_OPENCL_SOA_Q
    // SoA extra lives on view_src (view->extra is pre-SoA).
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_q4_0 * extra0_q4_0 = (ggml_tensor_extra_cl_q4_0 *)soa0_src->extra;
    ggml_tensor_extra_cl_q4_1 * extra0_q4_1 = (ggml_tensor_extra_cl_q4_1 *)soa0_src->extra;
    ggml_tensor_extra_cl_q5_0 * extra0_q5_0 = (ggml_tensor_extra_cl_q5_0 *)soa0_src->extra;
    ggml_tensor_extra_cl_q5_1 * extra0_q5_1 = (ggml_tensor_extra_cl_q5_1 *)soa0_src->extra;
    ggml_tensor_extra_cl_q4_K * extra0_q4_K = (ggml_tensor_extra_cl_q4_K *)soa0_src->extra;
    ggml_tensor_extra_cl_q5_K * extra0_q5_K = (ggml_tensor_extra_cl_q5_K *)soa0_src->extra;
    ggml_tensor_extra_cl_q6_K * extra0_q6_K = (ggml_tensor_extra_cl_q6_K *)soa0_src->extra;
    ggml_tensor_extra_cl_mxfp4 * extra0_mxfp4 = (ggml_tensor_extra_cl_mxfp4 *)soa0_src->extra;
    ggml_tensor_extra_cl_q8_0 * extra0_q8_0 = (ggml_tensor_extra_cl_q8_0 *)soa0_src->extra;

#endif

    // TODO: general MoE for the following types
    (void)extra0_q4_1;
    (void)extra0_q5_0;
    (void)extra0_q5_1;
    (void)extra0_q4_K;
    (void)extra0_q5_K;
    (void)extra0_q6_K;

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];
    const int ne02 = src0->ne[2];
    const int ne03 = src0->ne[3];

    const cl_ulong nb00 = src0->nb[0];
    const cl_ulong nb01 = src0->nb[1];
    const cl_ulong nb02 = src0->nb[2];
    const cl_ulong nb03 = src0->nb[3];

    const int ne10 = src1->ne[0];
    const int ne11 = src1->ne[1];
    const int ne12 = src1->ne[2];
    const int ne13 = src1->ne[3];

    const cl_ulong nb11 = src1->nb[1];
    const cl_ulong nb12 = src1->nb[2];
    const cl_ulong nb13 = src1->nb[3];

    const int ne20 = src2->ne[0];
    const int ne21 = src2->ne[1];

    const cl_ulong nb21 = src2->nb[1];
    const cl_ulong nb20 = src2->nb[0];

    UNUSED(nb20);

    const int ne0 = dst->ne[0];
    const int ne1 = dst->ne[1];
    const int ne2 = dst->ne[2];

    GGML_UNUSED(ne2);

    const int r2 = ne12/ne02;
    const int r3 = ne13/ne03;
    const int dst_rows = ne20*ne21; // ne20 = n_used_experts, ne21 = n_rows

    GGML_ASSERT(ne00 == ne10);

    // the matmul kernels only write the rows an expert owns, so zero the skipped rows here
    ggml_cl_moe_zero_skipped_rows(backend_ctx, src2, dst);

    int sgs   = 32; // subgroup size
    int nsg   = 1;  // number of subgroups
    int nrows = 1;  // number of row in src1
    int ndst  = 4;  // number of values produced by each subgroup

    const int n_tile_size = 32;
    const int max_post_router_tile = (ne20 * ne21 / n_tile_size) + ne02;

    GGML_UNUSED(max_post_router_tile);

    cl_kernel kernel;

    // subgroup mat vec
    switch (src0->type) {
        case GGML_TYPE_Q4_0: {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
            if (use_adreno_moe_kernels(backend_ctx, src0)) {
                cl_int status;

                size_t local_size[3] = {64, 2, 1};
                size_t global_size[3] = {64, 2, 1};

                if (ggml_cl_moe_small_batch(backend_ctx, ne12, ne20, ne02, 16)) { // for gemv
                    kernel = backend_ctx->mul_mat_id.kernel_gemv_moe_q4_0_f32_ns;

                    cl_mem src1_sub_buffer, buf_src1_image, buf_src2;

                    // create a sub_buffer for src2
                    cl_buffer_region region;
                    buf_src2 = ggml_cl_moe_gemv_ids(backend_ctx, extra2->data_device, offset2,
                        (size_t)nb21 * (ne21 - 1) + ne20 * sizeof(int), &status);
                    CL_CHECK(status);

                    // set thread grid
                    global_size[0] = static_cast<size_t>(((ne01 + 63) / 64) * 64);
                    global_size[1] = 4;
                    global_size[2] = static_cast<size_t>(ne20 * ne12);
                    local_size[1] = 4;

                    // create a sub_buffer for src1 (covers all ne12 tokens)
                    region.origin = offset1;
                    region.size = ne10 * ne11 * ne12 * sizeof(float);
                    src1_sub_buffer = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                    CL_CHECK(status);

                    // create image for src1 (ne10*ne11*ne12/4 vec4 elements)
                    cl_image_format image_format_buf_src1 = {CL_RGBA, CL_FLOAT};
                    cl_image_desc image_desc_buf_src1 = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>(ne10 * ne11 * ne12 / 4), 0,0,0,0,0,0,0, {src1_sub_buffer}};
                    buf_src1_image = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &image_format_buf_src1, &image_desc_buf_src1, NULL, &status);
                    CL_CHECK(status);

                    // Set kernel args
                    int arg_idx = 0;
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q4_0->q));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q4_0->d));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src1_image));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src2));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extrad->data_device));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_ulong),  &offsetd));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne00));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne01));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne11));
                    const int ids_stride = (int)(nb21 / sizeof(int));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne20));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ids_stride));

                    // launch kernel
                    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_size, local_size, dst);

                    // deallocate sub buffers and images
                    CL_CHECK(clReleaseMemObject(src1_sub_buffer));
                    CL_CHECK(clReleaseMemObject(buf_src1_image));
                    CL_CHECK(clReleaseMemObject(buf_src2));

                } else { // for gemm
                    // dp4a (int8) prefill GEMM variant (see the mxfp4/q4_K paths):
                    // fused reorder + q8_1 quant of activations, then the int8 dp4a
                    // inner-loop GEMM. Validated PPL byte-identical + ~60% prefill on
                    // gemma-4-26B-A4B. DEFAULT ON only on Adreno X2E (mirror q4_K dp4a;
                    // X1 stays opt-in). The explicit env forces either way.
                    //
                    // The prebuilt (kernel-lib) ILA GEMM wins on prefill-sized work, so
                    // it takes precedence there. It is tuned for those shapes only: at
                    // the size a speculative-decode verify step produces it loses to the
                    // dp4a GEMM, and simply being present used to switch dp4a off for
                    // every shape - which cost ~15% of speculative decode on q4_0 MoE.
                    // Gate it on size instead, so prefill keeps the ILA kernel and the
                    // verify batch keeps dp4a.
                    //
                    // The size that matters is the total routing count, ne20*ne21
                    // (n_expert_used * n_tokens) - the same quantity max_post_router_tile
                    // is derived from, and so the GEMM's real N. NOT ne11: for mul_mat_id
                    // src1 is [n_embd, n_expert_used, n_tokens], so ne11 is n_expert_used
                    // (or 1 for the down projection) and does not move with the batch at
                    // all.
                    static const char * q4_0_moe_dp4a_env = getenv("GGML_OPENCL_Q4_0_MOE_DP4A");
                    //
                    // Threshold measured on X2-90 by sweeping -ub with the kernel-lib
                    // loaded and only this env moving (gemma-4-26B-A4B-QAT-Q4_0 and
                    // Qwen3-30B-A3B-Q4_0, pp512, t/s, dp4a relative to ILA):
                    //   routings   32     64    128    256    512   1024   2048   4096
                    //   26B      +26%   +17%   +18%   +16%   +12%   +6%    +1%   -2.5%
                    //   30B      +31%   +18%   +16%   +14%   +12%   +7%    +1%   -0.8%
                    // The ILA kernel is ahead only at a full 512-token ubatch, so keep it
                    // exactly there and take dp4a everywhere below, where it leads by far
                    // more than the noise floor.
                    static const char * moe_bin_min_env   = getenv("GGML_OPENCL_MOE_BIN_MIN_ROUTINGS");
                    const int  moe_bin_min  = moe_bin_min_env ? atoi(moe_bin_min_env) : 4096;
                    const int  moe_routings = (int)(ne20 * ne21);
                    const bool bin_available = backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_f32_ns_bin != nullptr;
                    // A dp4a ILA kernel outranks the plain ILA bin kernel outright (upstream
                    // #27768); the routing threshold above only arbitrates between the SOURCE
                    // dp4a GEMM and the ILA bin kernel, which is what it was measured against.
                    const bool dp4a_bin_available = backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_q8_1_dp4a_bin != nullptr;
                    const bool use_moe_dp4a = q4_0_moe_dp4a_env
                        ? (atoi(q4_0_moe_dp4a_env) != 0)
                        : (backend_ctx->adreno_dp4a_moe()
                           // the v2 or register-A coopmat GEMM (Adreno 850) outranks dp4a: granite-3.0-3b-a800m Q4_0 pp512 +21%
                           && !ggml_cl_moe_coopmat_fast(backend_ctx, backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_f32_ns_coopmat)
                           && (dp4a_bin_available || !bin_available || moe_routings < moe_bin_min));
                    const bool use_bin_kernel = bin_available && !use_moe_dp4a;

                    // GGML_OPENCL_MOE_DISPATCH_LOG=1 names the kernel that actually
                    // fired, once per distinct size. Without it an env-gated A/B can
                    // silently run the same kernel in both arms and report a convincing
                    // "no difference" - which is what happens if the kernel-lib dll is
                    // not next to the exe, and it is also how gating on the wrong
                    // dimension goes unnoticed.
                    static const char * moe_dispatch_log_env = getenv("GGML_OPENCL_MOE_DISPATCH_LOG");
                    if (moe_dispatch_log_env && atoi(moe_dispatch_log_env) != 0) {
                        static int last_logged = -1;
                        if (moe_routings != last_logged) {
                            last_logged = moe_routings;
                            GGML_LOG_INFO("ggml_opencl: mul_mat_id q4_0 gemm routings=%d (ne11=%d) -> %s (bin_available=%d, min=%d)\n",
                                          moe_routings, ne11,
                                          use_moe_dp4a ? "dp4a" : (use_bin_kernel ? "ila-bin" : "source-ns"),
                                          bin_available ? 1 : 0, moe_bin_min);
                        }
                    }

                    kernel = use_bin_kernel
                        ? backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_f32_ns_bin
                        : backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_f32_ns;

                    // Reorder router if called from test-backend-ops or when new router is generated.
                    // Otherwise reuse the reordered result from previous mul_mat_id call.
                    if ((strstr(src0->name, "as") != NULL) || backend_ctx->toggle_reorder) {
                        moe_router_reoerder(backend, src2, ne20);
                        backend_ctx->toggle_reorder = false;
                    }

                    cl_mem sub_buf_src1_pre, sub_buf_dst, buf_dst_image;
                    cl_mem buf_src1_reordered = nullptr, image_src1_reordered = nullptr;
                    cl_mem buf_src2, buf_src2_emap;

                    cl_buffer_region region;
                    region.origin = 0;
                    region.size = sizeof(int) * max_post_router_tile * n_tile_size;
                    buf_src2 = clCreateSubBuffer(backend_ctx->prealloc_post_router.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                    CL_CHECK(status);

                    region.origin = 0;
                    region.size = sizeof(short) * max_post_router_tile;
                    buf_src2_emap = clCreateSubBuffer(backend_ctx->prealloc_emap.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                    CL_CHECK(status);

                    // Reorder activations
                    // create a sub_buffer for src1
                    region.origin = offset1;
                    region.size = ne10 * ne11 * ne12 * sizeof(float);
                    sub_buf_src1_pre = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                    CL_CHECK(status);

                    unsigned short map_ratio = ne20 / ne11;
                    GGML_ASSERT(((map_ratio == 1) || (map_ratio == ne20)) && "Map ratio not supported\n");

                    // binary malu int8 GEMM (A850), same enable rule as the ldck bin kernel: dp4a not disabled by the env var
                    {
                        static const char * q4_0_moe_malu_env = getenv("GGML_OPENCL_Q4_0_MOE_DP4A");
                        if (backend_ctx->has_integer_dot_product && (!q4_0_moe_malu_env || atoi(q4_0_moe_malu_env) != 0) &&
                                backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_q8_1_dp4a_malu_bin != nullptr) {
                            unsigned short malu_map_ratio = ne20 / ne11;
                            GGML_ASSERT(((malu_map_ratio == 1) || (malu_map_ratio == ne20)) && "Map ratio not supported\n");
                            ggml_cl_moe_gemm_malu_bin(backend_ctx, backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_q8_1_dp4a_malu_bin,
                                    { extra0_q4_0->q_img, extra0_q4_0->d }, true,
                                    sub_buf_src1_pre, buf_src2, buf_src2_emap, extrad->data_device, offsetd, (size_t)ne0 * ne1 * ne2, dst,
                                    ne00, ne01, malu_map_ratio, max_post_router_tile, n_tile_size);
                            clReleaseMemObject(sub_buf_src1_pre);
                            clReleaseMemObject(buf_src2);
                            clReleaseMemObject(buf_src2_emap);
                            return;
                        }
                    }

                    // cl_qcom_kernel_cooperative_matrix GEMM (A850 only) takes precedence over the bin and Adreno clc kernels
                    {
                        static const char * q4_0_moe_coopmat_env = getenv("GGML_OPENCL_Q4_0_MOE_COOPMAT");
                        if (!use_moe_dp4a && (q4_0_moe_coopmat_env ? (atoi(q4_0_moe_coopmat_env) != 0) : true) &&
                                backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_f32_ns_coopmat != nullptr) {
                            unsigned short cp_map_ratio = ne20 / ne11;
                            GGML_ASSERT(((cp_map_ratio == 1) || (cp_map_ratio == ne20)) && "Map ratio not supported\n");
                            ggml_cl_moe_gemm_coopmat(backend_ctx, backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_f32_ns_coopmat,
                                    { extra0_q4_0->q_img, extra0_q4_0->d },
                                    sub_buf_src1_pre, buf_src2, buf_src2_emap, extrad->data_device, offsetd, (size_t)ne0 * ne1 * ne2, dst,
                                    ne00, ne01, cp_map_ratio, max_post_router_tile, n_tile_size);
                            clReleaseMemObject(sub_buf_src1_pre);
                            clReleaseMemObject(buf_src2);
                            clReleaseMemObject(buf_src2_emap);
                            return;
                        }
                    }

                    if (!use_moe_dp4a) {
                        // Create image for reordered src1
                        // Use pre-allocated placeholder
                        region.origin = 0;
                        region.size = ne00 * max_post_router_tile * n_tile_size * sizeof(float);
                        backend_ctx->prealloc_act_trans.allocate(backend_ctx->context, region.size);
                        buf_src1_reordered = clCreateSubBuffer(
                            backend_ctx->prealloc_act_trans.buffer,
                            0,
                            CL_BUFFER_CREATE_TYPE_REGION,
                            &region,
                            &status);
                        CL_CHECK(status);
                        cl_image_format image_format_buf_src1;
                        cl_image_desc image_desc_buf_src1;
                        image_format_buf_src1 = {CL_RGBA, CL_FLOAT};
                        image_desc_buf_src1 = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>(ne00 * max_post_router_tile * n_tile_size / 4), 0,0,0,0,0,0,0, {buf_src1_reordered}};
                        if (use_bin_kernel) {
                            // bin kernel uses slightly different image format
                            image_format_buf_src1 = {CL_R, CL_FLOAT};
                            image_desc_buf_src1.image_width = static_cast<size_t>(ne00 * max_post_router_tile * n_tile_size);
                        }
                        image_src1_reordered = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &image_format_buf_src1, &image_desc_buf_src1, NULL, &status);
                        CL_CHECK(status);

                        CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 0, sizeof(cl_mem),        &sub_buf_src1_pre));
                        CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 1, sizeof(cl_mem),        &buf_src2));
                        CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 2, sizeof(cl_mem),        &buf_src1_reordered));
                        CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 3, sizeof(cl_mem),        &(backend_ctx->prealloc_total_tiles.buffer)));
                        CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 4, sizeof(unsigned int),  &ne00));
                        CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 5, sizeof(unsigned short),  &map_ratio));
                        CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 6, sizeof(unsigned int),  &n_tile_size));

                        size_t reorder_b_local_size[3] = {256, 1, 1};
                        size_t reorder_b_global_size[3] = {static_cast<size_t>(((ne00 / 4) + 255) / 256 * 256), static_cast<size_t>(max_post_router_tile * n_tile_size), 1};

                        // Dispatch reorder kernel
                        backend_ctx->enqueue_ndrange_kernel(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 3, reorder_b_global_size, reorder_b_local_size, dst);
                    }

                    // MoE kernel prepare
                    // Create sub buffer for dst
                    region.origin = offsetd;
                    region.size = ne0 * ne1 * ne2 * sizeof(float);
                    sub_buf_dst = clCreateSubBuffer(
                        extrad->data_device,
                        0,
                        CL_BUFFER_CREATE_TYPE_REGION,
                        &region,
                        &status);
                    CL_CHECK(status);
                    // Create image for dst
                    cl_image_format image_format_buf_dst = {CL_R, CL_FLOAT};
                    cl_image_desc image_desc_buf_dst = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>(ne0 * ne1 * ne2), 0,0,0,0,0,0,0, {sub_buf_dst}};
                    buf_dst_image = clCreateImage(backend_ctx->context, CL_MEM_WRITE_ONLY, &image_format_buf_dst, &image_desc_buf_dst, NULL, &status);
                    CL_CHECK(status);

                    if (use_moe_dp4a) {
                        const size_t tok_slots = (size_t)max_post_router_tile * n_tile_size;
                        const size_t n_blocks  = tok_slots * (ne00 / 32);
                        backend_ctx->prealloc_moe_qa.allocate(backend_ctx->context, tok_slots * ne00 * sizeof(cl_char));
                        backend_ctx->prealloc_moe_da.allocate(backend_ctx->context, n_blocks * sizeof(cl_half));
                        backend_ctx->prealloc_moe_sa.allocate(backend_ctx->context, n_blocks * sizeof(cl_half));

                        // fused reorder + q8_1 quant straight from the original activations
                        const cl_uint n_kblocks = (cl_uint)(ne00 / 32);
                        cl_kernel rq = backend_ctx->mul_mat_id.kernel_moe_reorder_quant_a_q8_1;
                        CL_CHECK(clSetKernelArg(rq, 0, sizeof(cl_mem),         &sub_buf_src1_pre));
                        CL_CHECK(clSetKernelArg(rq, 1, sizeof(cl_mem),         &buf_src2));
                        CL_CHECK(clSetKernelArg(rq, 2, sizeof(cl_mem),         &backend_ctx->prealloc_moe_qa.buffer));
                        CL_CHECK(clSetKernelArg(rq, 3, sizeof(cl_mem),         &backend_ctx->prealloc_moe_da.buffer));
                        CL_CHECK(clSetKernelArg(rq, 4, sizeof(cl_mem),         &backend_ctx->prealloc_moe_sa.buffer));
                        CL_CHECK(clSetKernelArg(rq, 5, sizeof(cl_mem),         &(backend_ctx->prealloc_total_tiles.buffer)));
                        CL_CHECK(clSetKernelArg(rq, 6, sizeof(cl_uint),        &ne00));
                        CL_CHECK(clSetKernelArg(rq, 7, sizeof(unsigned short), &map_ratio));
                        CL_CHECK(clSetKernelArg(rq, 8, sizeof(cl_uint),        &n_tile_size));
                        CL_CHECK(clSetKernelArg(rq, 9, sizeof(cl_uint),        &n_kblocks));
                        size_t rq_local[2]  = { 32, 1 };
                        size_t rq_global[2] = { (size_t)(((n_kblocks + 31) / 32) * 32), tok_slots };
                        backend_ctx->enqueue_ndrange_kernel(rq, 2, rq_global, rq_local, dst);

                        // dp4a GEMM
                        cl_kernel dk = backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_q8_1_dp4a;
                        if (backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_q8_1_dp4a_bin) {
                            dk = backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_q8_1_dp4a_bin;
                        }
                        const bool rb2 = backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_q8_1_dp4a_rb2 != nullptr &&
                                         !backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_q8_1_dp4a_bin && (ne01 % 128) == 0;
                        if (rb2) {
                            dk = backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_q8_1_dp4a_rb2;
                        }

                        int aidx = 0;
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &extra0_q4_0->q_img));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &extra0_q4_0->d));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &buf_src2));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &buf_src2_emap));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &buf_dst_image));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &(backend_ctx->prealloc_total_tiles.buffer)));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(int),    &ne00));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(int),    &ne01));
                        const int moe_ragged = backend_ctx->moe_gemm_ragged ? 1 : 0;
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(int),    &moe_ragged));

                        size_t dp_global[3] = { 64, (size_t)(rb2 ? ne01 / 128 : (ne01 + 63) / 64), (size_t)max_post_router_tile };
                        size_t dp_local[3]  = { 64, 1, 1 };
                        backend_ctx->enqueue_ndrange_kernel(dk, 3, dp_global, dp_local, dst);

                        clReleaseMemObject(sub_buf_src1_pre);
                        clReleaseMemObject(buf_src2);
                        clReleaseMemObject(buf_src2_emap);
                        clReleaseMemObject(sub_buf_dst);
                        clReleaseMemObject(buf_dst_image);
                        return;
                    }

                    // Set kernel args
                    int arg_idx = 0;
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q4_0->q_img));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q4_0->d));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &image_src1_reordered));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src2));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src2_emap));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_dst_image));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &(backend_ctx->prealloc_total_tiles.buffer)));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne00));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne01));
                    // prebuilt bin kernels take the ragged args only from kernel-lib
                    // 0.0.7 on; probe the selected kernel's signature (source kernels
                    // always have them)
                    if (!use_bin_kernel || cl_kernel_has_arg(kernel, arg_idx + 1)) {
                        CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_uint),   &backend_ctx->adreno_use_moe_ragged));
                        CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_uint),   &backend_ctx->adreno_moe_ragged_skip_gran));
                    }

                    // set thread grid
                    global_size[1] = static_cast<size_t>((ne01 + 63) / 64);
                    global_size[2] = static_cast<size_t>(max_post_router_tile);
                    local_size[1] = 1;
                    local_size[2] = 1;

                    // Dispatch kernel
                    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_size, local_size, dst);

                    clReleaseMemObject(sub_buf_src1_pre);
                    clReleaseMemObject(buf_src1_reordered);
                    clReleaseMemObject(image_src1_reordered);
                    clReleaseMemObject(buf_src2);
                    clReleaseMemObject(buf_src2_emap);
                    clReleaseMemObject(sub_buf_dst);
                    clReleaseMemObject(buf_dst_image);
                }
                return;
            } // fallback to generic Q4_0 MoE kernel

#endif // GGML_OPENCL_USE_ADRENO_KERNELS
            kernel = backend_ctx->mul_mat_id.kernel_mul_mv_id_q4_0_f32_8x_flat;

            if (backend_ctx->gpu_family == INTEL) {
                sgs  = 16;
                nsg  = 1;
                ndst = 8;
            } else if (backend_ctx->gpu_family == ADRENO) {
                sgs  = 64;
                nsg  = 1;
                ndst = backend_ctx->moe_flat_ndst;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q4_0->q));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q4_0->d));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra2->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offset2));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne02));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &nb00));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne10));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne11));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, 17, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &ne20));
            CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &ne21));
            CL_CHECK(clSetKernelArg(kernel, 20, sizeof(cl_ulong), &nb21));
            CL_CHECK(clSetKernelArg(kernel, 21, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 22, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 23, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 24, sizeof(int),      &r3));

            break;
        }
        case GGML_TYPE_Q4_1: {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
            if (use_adreno_moe_kernels(backend_ctx, src0)) {
                cl_int status;

                size_t local_size[3] = {64, 2, 1};
                size_t global_size[3] = {64, 2, 1};

                if (ggml_cl_moe_small_batch(backend_ctx, ne12, ne20, ne02, 16)) { // for gemv
                    kernel = backend_ctx->mul_mat_id.kernel_gemv_moe_q4_1_f32_ns;

                    cl_mem src1_sub_buffer, buf_src1_image, buf_src2;

                    // create a sub_buffer for src2
                    cl_buffer_region region;
                    buf_src2 = ggml_cl_moe_gemv_ids(backend_ctx, extra2->data_device, offset2,
                        (size_t)nb21 * (ne21 - 1) + ne20 * sizeof(int), &status);
                    CL_CHECK(status);

                    // set thread grid
                    global_size[0] = static_cast<size_t>(((ne01 + 63) / 64) * 64);
                    global_size[1] = 4;
                    global_size[2] = static_cast<size_t>(ne20 * ne12);
                    local_size[1] = 4;

                    // create a sub_buffer for src1
                    region.origin = offset1;
                    region.size = ne10 * ne11 * ne12 * sizeof(float);
                    src1_sub_buffer = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                    CL_CHECK(status);

                    // create image for src1
                    cl_image_format image_format_buf_src1 = {CL_RGBA, CL_FLOAT};
                    cl_image_desc image_desc_buf_src1 = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>(ne10 * ne11 * ne12 / 4), 0,0,0,0,0,0,0, {src1_sub_buffer}};
                    buf_src1_image = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &image_format_buf_src1, &image_desc_buf_src1, NULL, &status);
                    CL_CHECK(status);

                    // Set kernel args
                    int arg_idx = 0;
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q4_1->q));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q4_1->d));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q4_1->m));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src1_image));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src2));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extrad->data_device));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_ulong),  &offsetd));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne00));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne01));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne11));
                    const int ids_stride = (int)(nb21 / sizeof(int));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne20));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ids_stride));

                    // launch kernel
                    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_size, local_size, dst);

                    // deallocate sub buffers and images
                    CL_CHECK(clReleaseMemObject(src1_sub_buffer));
                    CL_CHECK(clReleaseMemObject(buf_src1_image));
                    CL_CHECK(clReleaseMemObject(buf_src2));

                } else { // for gemm
                    kernel = backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_f32_ns;
                    if (backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_f32_ns_bin) {
                        kernel = backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_f32_ns_bin;
                    }

                    // Reorder router if called from test-backend-ops or when new router is generated.
                    // Otherwise reuse the reordered result from previous mul_mat_id call.
                    if ((strstr(src0->name, "as") != NULL) || backend_ctx->toggle_reorder) {
                        moe_router_reoerder(backend, src2, ne20);
                        backend_ctx->toggle_reorder = false;
                    }

                    cl_mem sub_buf_src1_pre, buf_src1_reordered, image_src1_reordered, sub_buf_dst, buf_dst_image;
                    cl_mem buf_src2, buf_src2_emap;

                    cl_buffer_region region;
                    region.origin = 0;
                    region.size = sizeof(int) * max_post_router_tile * n_tile_size;
                    buf_src2 = clCreateSubBuffer(backend_ctx->prealloc_post_router.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                    CL_CHECK(status);

                    region.origin = 0;
                    region.size = sizeof(short) * max_post_router_tile;
                    buf_src2_emap = clCreateSubBuffer(backend_ctx->prealloc_emap.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                    CL_CHECK(status);

                    // Reorder activations
                    // create a sub_buffer for src1
                    region.origin = offset1;
                    region.size = ne10 * ne11 * ne12 * sizeof(float);
                    sub_buf_src1_pre = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                    CL_CHECK(status);

                    // binary dp4a ila GEMM (X2), used when the kernel lib has it and dp4a is not disabled by the env var
                    {
                        static const char * q4_1_moe_dp4a_bin_env = getenv("GGML_OPENCL_Q4_1_MOE_DP4A");
                        if (backend_ctx->has_integer_dot_product && (!q4_1_moe_dp4a_bin_env || atoi(q4_1_moe_dp4a_bin_env) != 0) &&
                                backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_q8_1_dp4a_bin != nullptr) {
                            unsigned short dp4a_map_ratio = ne20 / ne11;
                            GGML_ASSERT(((dp4a_map_ratio == 1) || (dp4a_map_ratio == ne20)) && "Map ratio not supported\n");
                            ggml_cl_moe_gemm_malu_bin(backend_ctx, backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_q8_1_dp4a_bin,
                                    { extra0_q4_1->q_img, extra0_q4_1->d, extra0_q4_1->m }, true,
                                    sub_buf_src1_pre, buf_src2, buf_src2_emap, extrad->data_device, offsetd, (size_t)ne0 * ne1 * ne2, dst,
                                    ne00, ne01, dp4a_map_ratio, max_post_router_tile, n_tile_size);
                            clReleaseMemObject(sub_buf_src1_pre);
                            clReleaseMemObject(buf_src2);
                            clReleaseMemObject(buf_src2_emap);
                            return;
                        }
                    }

                    // binary malu int8 GEMM (A850), same enable rule as the ldck bin kernel: dp4a not disabled by the env var
                    {
                        static const char * q4_1_moe_malu_env = getenv("GGML_OPENCL_Q4_1_MOE_DP4A");
                        if (backend_ctx->has_integer_dot_product && (!q4_1_moe_malu_env || atoi(q4_1_moe_malu_env) != 0) &&
                                backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_q8_1_dp4a_malu_bin != nullptr) {
                            unsigned short malu_map_ratio = ne20 / ne11;
                            GGML_ASSERT(((malu_map_ratio == 1) || (malu_map_ratio == ne20)) && "Map ratio not supported\n");
                            ggml_cl_moe_gemm_malu_bin(backend_ctx, backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_q8_1_dp4a_malu_bin,
                                    { extra0_q4_1->q_img, extra0_q4_1->d, extra0_q4_1->m }, true,
                                    sub_buf_src1_pre, buf_src2, buf_src2_emap, extrad->data_device, offsetd, (size_t)ne0 * ne1 * ne2, dst,
                                    ne00, ne01, malu_map_ratio, max_post_router_tile, n_tile_size);
                            clReleaseMemObject(sub_buf_src1_pre);
                            clReleaseMemObject(buf_src2);
                            clReleaseMemObject(buf_src2_emap);
                            return;
                        }
                    }

                    // cl_qcom_kernel_cooperative_matrix GEMM (A850 only) takes precedence over the bin and Adreno clc kernels
                    {
                        static const char * q4_1_moe_coopmat_env = getenv("GGML_OPENCL_Q4_1_MOE_COOPMAT");
                        if ((q4_1_moe_coopmat_env ? (atoi(q4_1_moe_coopmat_env) != 0) : true) &&
                                backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_f32_ns_coopmat != nullptr) {
                            unsigned short cp_map_ratio = ne20 / ne11;
                            GGML_ASSERT(((cp_map_ratio == 1) || (cp_map_ratio == ne20)) && "Map ratio not supported\n");
                            ggml_cl_moe_gemm_coopmat(backend_ctx, backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_f32_ns_coopmat,
                                    { extra0_q4_1->q_img, extra0_q4_1->d, extra0_q4_1->m },
                                    sub_buf_src1_pre, buf_src2, buf_src2_emap, extrad->data_device, offsetd, (size_t)ne0 * ne1 * ne2, dst,
                                    ne00, ne01, cp_map_ratio, max_post_router_tile, n_tile_size);
                            clReleaseMemObject(sub_buf_src1_pre);
                            clReleaseMemObject(buf_src2);
                            clReleaseMemObject(buf_src2_emap);
                            return;
                        }
                    }

                    // dp4a q4_1 GEMM (the q4_0 dp4a kernel built with -DMOE_Q41). q4_1 has no dp4a
                    // ILA kernel, so where the plain q4_1 ILA bin is loaded (X2 with the kernel lib)
                    // keep it; everywhere else -- every Android device, which has no kernel lib -- the
                    // alternative is the f32 source GEMM. Override with GGML_OPENCL_Q4_1_MOE_DP4A=0/1.
                    static const char * q4_1_moe_dp4a_env = getenv("GGML_OPENCL_Q4_1_MOE_DP4A");
                    const bool use_q41_dp4a = backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_q8_1_dp4a != nullptr &&
                        (q4_1_moe_dp4a_env
                            ? (atoi(q4_1_moe_dp4a_env) != 0)
                            : (backend_ctx->adreno_dp4a_moe() && !backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_f32_ns_bin));
                    static const char * q41_dispatch_log_env = getenv("GGML_OPENCL_MOE_DISPATCH_LOG");
                    if (q41_dispatch_log_env && atoi(q41_dispatch_log_env) != 0) {
                        static int last_logged = -1;
                        const int moe_routings = (int)(ne20 * ne21);
                        if (moe_routings != last_logged) {
                            last_logged = moe_routings;
                            GGML_LOG_INFO("ggml_opencl: mul_mat_id q4_1 gemm routings=%d (ne11=%d) -> %s\n",
                                          moe_routings, ne11,
                                          use_q41_dp4a ? "dp4a" : (backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_f32_ns_bin ? "ila-bin" : "source-ns"));
                        }
                    }
                    if (use_q41_dp4a) {
                        const unsigned short map_ratio_dp = ne20 / ne11;
                        GGML_ASSERT(((map_ratio_dp == 1) || (map_ratio_dp == ne20)) && "Map ratio not supported\n");

                        const size_t tok_slots = (size_t)max_post_router_tile * n_tile_size;
                        const size_t n_blocks  = tok_slots * (ne00 / 32);
                        backend_ctx->prealloc_moe_qa.allocate(backend_ctx->context, tok_slots * ne00 * sizeof(cl_char));
                        backend_ctx->prealloc_moe_da.allocate(backend_ctx->context, n_blocks * sizeof(cl_half));
                        backend_ctx->prealloc_moe_sa.allocate(backend_ctx->context, n_blocks * sizeof(cl_half));

                        const cl_uint n_kblocks = (cl_uint)(ne00 / 32);
                        cl_kernel rq = backend_ctx->mul_mat_id.kernel_moe_reorder_quant_a_q8_1;
                        CL_CHECK(clSetKernelArg(rq, 0, sizeof(cl_mem),         &sub_buf_src1_pre));
                        CL_CHECK(clSetKernelArg(rq, 1, sizeof(cl_mem),         &buf_src2));
                        CL_CHECK(clSetKernelArg(rq, 2, sizeof(cl_mem),         &backend_ctx->prealloc_moe_qa.buffer));
                        CL_CHECK(clSetKernelArg(rq, 3, sizeof(cl_mem),         &backend_ctx->prealloc_moe_da.buffer));
                        CL_CHECK(clSetKernelArg(rq, 4, sizeof(cl_mem),         &backend_ctx->prealloc_moe_sa.buffer));
                        CL_CHECK(clSetKernelArg(rq, 5, sizeof(cl_mem),         &(backend_ctx->prealloc_total_tiles.buffer)));
                        CL_CHECK(clSetKernelArg(rq, 6, sizeof(cl_uint),        &ne00));
                        CL_CHECK(clSetKernelArg(rq, 7, sizeof(unsigned short), &map_ratio_dp));
                        CL_CHECK(clSetKernelArg(rq, 8, sizeof(cl_uint),        &n_tile_size));
                        CL_CHECK(clSetKernelArg(rq, 9, sizeof(cl_uint),        &n_kblocks));
                        size_t rq_local[2]  = { 32, 1 };
                        size_t rq_global[2] = { (size_t)(((n_kblocks + 31) / 32) * 32), tok_slots };
                        backend_ctx->enqueue_ndrange_kernel(rq, 2, rq_global, rq_local, dst);

                        region.origin = offsetd;
                        region.size = ne0 * ne1 * ne2 * sizeof(float);
                        sub_buf_dst = clCreateSubBuffer(extrad->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                        CL_CHECK(status);
                        cl_image_format image_format_buf_dst = {CL_R, CL_FLOAT};
                        cl_image_desc image_desc_buf_dst = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>(ne0 * ne1 * ne2), 0,0,0,0,0,0,0, {sub_buf_dst}};
                        buf_dst_image = clCreateImage(backend_ctx->context, CL_MEM_WRITE_ONLY, &image_format_buf_dst, &image_desc_buf_dst, NULL, &status);
                        CL_CHECK(status);

                        const bool rb2 = backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_q8_1_dp4a_rb2 != nullptr && (ne01 % 128) == 0;
                        cl_kernel dk = rb2 ? backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_q8_1_dp4a_rb2 : backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_q8_1_dp4a;
                        int aidx = 0;
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &extra0_q4_1->q_img));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &extra0_q4_1->d));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &extra0_q4_1->m));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &buf_src2));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &buf_src2_emap));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &buf_dst_image));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &(backend_ctx->prealloc_total_tiles.buffer)));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(int),    &ne00));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(int),    &ne01));
                        const int moe_ragged = backend_ctx->moe_gemm_ragged ? 1 : 0;
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(int),    &moe_ragged));

                        size_t dp_global[3] = { 64, (size_t)(rb2 ? ne01 / 128 : (ne01 + 63) / 64), (size_t)max_post_router_tile };
                        size_t dp_local[3]  = { 64, 1, 1 };
                        backend_ctx->enqueue_ndrange_kernel(dk, 3, dp_global, dp_local, dst);

                        clReleaseMemObject(sub_buf_src1_pre);
                        clReleaseMemObject(buf_src2);
                        clReleaseMemObject(buf_src2_emap);
                        clReleaseMemObject(sub_buf_dst);
                        clReleaseMemObject(buf_dst_image);
                        return;
                    }

                    // Create image for reordered src1
                    // Use pre-allocated placeholder
                    region.origin = 0;
                    region.size = ne00 * max_post_router_tile * n_tile_size * sizeof(float);
                    backend_ctx->prealloc_act_trans.allocate(backend_ctx->context, region.size);
                    buf_src1_reordered = clCreateSubBuffer(
                        backend_ctx->prealloc_act_trans.buffer,
                        0,
                        CL_BUFFER_CREATE_TYPE_REGION,
                        &region,
                        &status);
                    CL_CHECK(status);
                    cl_image_format image_format_buf_src1;
                    cl_image_desc image_desc_buf_src1;
                    image_format_buf_src1 = {CL_RGBA, CL_FLOAT};
                    image_desc_buf_src1 = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>(ne00 * max_post_router_tile * n_tile_size / 4), 0,0,0,0,0,0,0, {buf_src1_reordered}};
                    if (backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_f32_ns_bin) {
                        // bin kernel uses slightly different image format
                        image_format_buf_src1 = {CL_R, CL_FLOAT};
                        image_desc_buf_src1.image_width = static_cast<size_t>(ne00 * max_post_router_tile * n_tile_size);
                    }
                    image_src1_reordered = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &image_format_buf_src1, &image_desc_buf_src1, NULL, &status);
                    CL_CHECK(status);

                    unsigned short map_ratio = ne20 / ne11;
                    GGML_ASSERT(((map_ratio == 1) || (map_ratio == ne20)) && "Map ratio not supported\n");
                    CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 0, sizeof(cl_mem),        &sub_buf_src1_pre));
                    CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 1, sizeof(cl_mem),        &buf_src2));
                    CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 2, sizeof(cl_mem),        &buf_src1_reordered));
                    CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 3, sizeof(cl_mem),        &(backend_ctx->prealloc_total_tiles.buffer)));
                    CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 4, sizeof(unsigned int),  &ne00));
                    CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 5, sizeof(unsigned short),  &map_ratio));
                    CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 6, sizeof(unsigned int),  &n_tile_size));

                    size_t reorder_b_local_size[3] = {256, 1, 1};
                    size_t reorder_b_global_size[3] = {static_cast<size_t>(((ne00 / 4) + 255) / 256 * 256), static_cast<size_t>(max_post_router_tile * n_tile_size), 1};

                    // Dispatch reorder kernel
                    backend_ctx->enqueue_ndrange_kernel(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 3, reorder_b_global_size, reorder_b_local_size, dst);

                    // MoE kernel prepare
                    // Create sub buffer for dst
                    region.origin = offsetd;
                    region.size = ne0 * ne1 * ne2 * sizeof(float);
                    sub_buf_dst = clCreateSubBuffer(
                        extrad->data_device,
                        0,
                        CL_BUFFER_CREATE_TYPE_REGION,
                        &region,
                        &status);
                    CL_CHECK(status);
                    // Create image for dst
                    cl_image_format image_format_buf_dst = {CL_R, CL_FLOAT};
                    cl_image_desc image_desc_buf_dst = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>(ne0 * ne1 * ne2), 0,0,0,0,0,0,0, {sub_buf_dst}};
                    buf_dst_image = clCreateImage(backend_ctx->context, CL_MEM_WRITE_ONLY, &image_format_buf_dst, &image_desc_buf_dst, NULL, &status);
                    CL_CHECK(status);

                    // Set kernel args
                    int arg_idx = 0;
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q4_1->q_img));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q4_1->d));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q4_1->m));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &image_src1_reordered));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src2));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src2_emap));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_dst_image));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &(backend_ctx->prealloc_total_tiles.buffer)));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne00));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne01));
                    // prebuilt bin kernels take the ragged args only from kernel-lib
                    // 0.0.7 on; probe the selected kernel's signature (source kernels
                    // always have them)
                    if (!backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_f32_ns_bin || cl_kernel_has_arg(kernel, arg_idx + 1)) {
                        CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_uint),   &backend_ctx->adreno_use_moe_ragged));
                        CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_uint),   &backend_ctx->adreno_moe_ragged_skip_gran));
                    }

                    // set thread grid
                    global_size[1] = static_cast<size_t>((ne01 + 63) / 64);
                    global_size[2] = static_cast<size_t>(max_post_router_tile);
                    local_size[1] = 1;
                    local_size[2] = 1;

                    // Dispatch kernel
                    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_size, local_size, dst);

                    clReleaseMemObject(sub_buf_src1_pre);
                    clReleaseMemObject(buf_src1_reordered);
                    clReleaseMemObject(image_src1_reordered);
                    clReleaseMemObject(buf_src2);
                    clReleaseMemObject(buf_src2_emap);
                    clReleaseMemObject(sub_buf_dst);
                    clReleaseMemObject(buf_dst_image);
                }
                return;
            }
#endif //GGML_OPENCL_USE_ADRENO_KERNELS
        }
        case GGML_TYPE_Q5_0: {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
            if (use_adreno_moe_kernels(backend_ctx, src0)) {
                cl_int status;

                size_t local_size[3] = {64, 2, 1};
                size_t global_size[3] = {64, 2, 1};

                if (ggml_cl_moe_small_batch(backend_ctx, ne12, ne20, ne02, 16)) { // for gemv
                    kernel = backend_ctx->mul_mat_id.kernel_gemv_moe_q5_0_f32_ns;

                    cl_mem src1_sub_buffer, buf_src1_image, buf_src2;

                    // create a sub_buffer for src2
                    cl_buffer_region region;
                    buf_src2 = ggml_cl_moe_gemv_ids(backend_ctx, extra2->data_device, offset2,
                        (size_t)nb21 * (ne21 - 1) + ne20 * sizeof(int), &status);
                    CL_CHECK(status);

                    // set thread grid
                    global_size[0] = static_cast<size_t>(((ne01 + 63) / 64) * 64);
                    global_size[1] = 4;
                    global_size[2] = static_cast<size_t>(ne20 * ne12);
                    local_size[1] = 4;

                    // create a sub_buffer for src1
                    region.origin = offset1;
                    region.size = ne10 * ne11 * ne12 * sizeof(float);
                    src1_sub_buffer = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                    CL_CHECK(status);

                    // create image for src1
                    cl_image_format image_format_buf_src1 = {CL_RGBA, CL_FLOAT};
                    cl_image_desc image_desc_buf_src1 = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>(ne10 * ne11 * ne12 / 4), 0,0,0,0,0,0,0, {src1_sub_buffer}};
                    buf_src1_image = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &image_format_buf_src1, &image_desc_buf_src1, NULL, &status);
                    CL_CHECK(status);

                    // Set kernel args
                    int arg_idx = 0;
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q5_0->qs));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q5_0->qh));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q5_0->d));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src1_image));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src2));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extrad->data_device));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_ulong),  &offsetd));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne00));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne01));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne11));
                    const int ids_stride = (int)(nb21 / sizeof(int));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne20));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ids_stride));

                    // launch kernel
                    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_size, local_size, dst);

                    // deallocate sub buffers and images
                    CL_CHECK(clReleaseMemObject(src1_sub_buffer));
                    CL_CHECK(clReleaseMemObject(buf_src1_image));
                    CL_CHECK(clReleaseMemObject(buf_src2));

                } else { // for gemm
                    kernel = backend_ctx->mul_mat_id.kernel_gemm_moe_q5_0_f32_ns;

                    // Reorder router if called from test-backend-ops or when new router is generated.
                    // Otherwise reuse the reordered result from previous mul_mat_id call.
                    if ((strstr(src0->name, "as") != NULL) || backend_ctx->toggle_reorder) {
                        moe_router_reoerder(backend, src2, ne20);
                        backend_ctx->toggle_reorder = false;
                    }

                    cl_mem sub_buf_src1_pre, buf_src1_reordered, image_src1_reordered, sub_buf_dst, buf_dst_image;
                    cl_mem buf_src2, buf_src2_emap;

                    cl_buffer_region region;
                    region.origin = 0;
                    region.size = sizeof(int) * max_post_router_tile * n_tile_size;
                    buf_src2 = clCreateSubBuffer(backend_ctx->prealloc_post_router.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                    CL_CHECK(status);

                    region.origin = 0;
                    region.size = sizeof(short) * max_post_router_tile;
                    buf_src2_emap = clCreateSubBuffer(backend_ctx->prealloc_emap.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                    CL_CHECK(status);

                    // Reorder activations
                    // create a sub_buffer for src1
                    region.origin = offset1;
                    region.size = ne10 * ne11 * ne12 * sizeof(float);
                    sub_buf_src1_pre = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                    CL_CHECK(status);

                    // binary dp4a ila GEMM (X2), used when the kernel lib has it and dp4a is not disabled by the env var
                    {
                        static const char * q5_0_moe_dp4a_bin_env = getenv("GGML_OPENCL_Q5_MOE_DP4A");
                        if (backend_ctx->has_integer_dot_product && (!q5_0_moe_dp4a_bin_env || atoi(q5_0_moe_dp4a_bin_env) != 0) &&
                                backend_ctx->mul_mat_id.kernel_gemm_moe_q5_0_q8_1_dp4a_bin != nullptr) {
                            unsigned short dp4a_map_ratio = ne20 / ne11;
                            GGML_ASSERT(((dp4a_map_ratio == 1) || (dp4a_map_ratio == ne20)) && "Map ratio not supported\n");
                            ggml_cl_moe_gemm_malu_bin(backend_ctx, backend_ctx->mul_mat_id.kernel_gemm_moe_q5_0_q8_1_dp4a_bin,
                                    { extra0_q5_0->qs_img, extra0_q5_0->qh, extra0_q5_0->d }, false,
                                    sub_buf_src1_pre, buf_src2, buf_src2_emap, extrad->data_device, offsetd, (size_t)ne0 * ne1 * ne2, dst,
                                    ne00, ne01, dp4a_map_ratio, max_post_router_tile, n_tile_size);
                            clReleaseMemObject(sub_buf_src1_pre);
                            clReleaseMemObject(buf_src2);
                            clReleaseMemObject(buf_src2_emap);
                            return;
                        }
                    }

                    // Generic dp4a MoE GEMM (opt-in GGML_OPENCL_Q5_MOE_DP4A): q8_1 reorder
                    // + int8 dp4a over the q5_0 expert (qs image + qh hi-plane), centering
                    // via min=d*16 (has_min=1). Reuses buf_src2/emap above.
                    {
                        static const char * q5mdp4a_env = getenv("GGML_OPENCL_Q5_MOE_DP4A");
                        const bool q5mdp4a_on = q5mdp4a_env ? (atoi(q5mdp4a_env) != 0)
                                                            : (backend_ctx->adreno_dp4a_moe()
                                                               && !ggml_cl_moe_coopmat_fast(backend_ctx, backend_ctx->mul_mat_id.kernel_gemm_moe_q5_0_f32_ns_coopmat));
                        const bool use_q5_moe_dp4a = q5mdp4a_on
                            && backend_ctx->mul_mat_id.kernel_gemm_moe_q8_1_dp4a_q50 != nullptr
                            && extra0_q5_0->scale != nullptr;
                        if (use_q5_moe_dp4a) {
                            const size_t tok_slots = (size_t)max_post_router_tile * n_tile_size;
                            const size_t n_blocks  = tok_slots * (ne00 / 32);
                            backend_ctx->prealloc_moe_qa.allocate(backend_ctx->context, tok_slots * ne00 * sizeof(cl_char));
                            backend_ctx->prealloc_moe_da.allocate(backend_ctx->context, n_blocks * sizeof(cl_half));
                            backend_ctx->prealloc_moe_sa.allocate(backend_ctx->context, n_blocks * sizeof(cl_half));

                            const cl_uint n_kblocks = (cl_uint)(ne00 / 32);
                            unsigned short map_ratio_q5 = ne20 / ne11;
                            cl_kernel rq = backend_ctx->mul_mat_id.kernel_moe_reorder_quant_a_q8_1;
                            CL_CHECK(clSetKernelArg(rq, 0, sizeof(cl_mem),         &sub_buf_src1_pre));
                            CL_CHECK(clSetKernelArg(rq, 1, sizeof(cl_mem),         &buf_src2));
                            CL_CHECK(clSetKernelArg(rq, 2, sizeof(cl_mem),         &backend_ctx->prealloc_moe_qa.buffer));
                            CL_CHECK(clSetKernelArg(rq, 3, sizeof(cl_mem),         &backend_ctx->prealloc_moe_da.buffer));
                            CL_CHECK(clSetKernelArg(rq, 4, sizeof(cl_mem),         &backend_ctx->prealloc_moe_sa.buffer));
                            CL_CHECK(clSetKernelArg(rq, 5, sizeof(cl_mem),         &(backend_ctx->prealloc_total_tiles.buffer)));
                            CL_CHECK(clSetKernelArg(rq, 6, sizeof(cl_uint),        &ne00));
                            CL_CHECK(clSetKernelArg(rq, 7, sizeof(unsigned short), &map_ratio_q5));
                            CL_CHECK(clSetKernelArg(rq, 8, sizeof(cl_uint),        &n_tile_size));
                            CL_CHECK(clSetKernelArg(rq, 9, sizeof(cl_uint),        &n_kblocks));
                            size_t rq_local[2]  = { 32, 1 };
                            size_t rq_global[2] = { (size_t)(((n_kblocks + 31) / 32) * 32), tok_slots };
                            backend_ctx->enqueue_ndrange_kernel(rq, 2, rq_global, rq_local, dst);

                            region.origin = offsetd;
                            region.size = ne0 * ne1 * ne2 * sizeof(float);
                            cl_mem dp_sub_buf_dst = clCreateSubBuffer(extrad->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                            CL_CHECK(status);
                            cl_image_format dp_ifd = {CL_R, CL_FLOAT};
                            cl_image_desc dp_idd = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>(ne0 * ne1 * ne2), 0,0,0,0,0,0,0, {dp_sub_buf_dst}};
                            cl_mem dp_buf_dst_image = clCreateImage(backend_ctx->context, CL_MEM_WRITE_ONLY, &dp_ifd, &dp_idd, NULL, &status);
                            CL_CHECK(status);

                            int ne00i = (int)ne00, ne01i = (int)ne01;
                            cl_kernel dk = backend_ctx->mul_mat_id.kernel_gemm_moe_q8_1_dp4a_q50;
                            int aidx = 0;
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &extra0_q5_0->qs_img));
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &extra0_q5_0->qh));
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &extra0_q5_0->scale));
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &extra0_q5_0->min));
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &buf_src2));
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &buf_src2_emap));
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &dp_buf_dst_image));
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &(backend_ctx->prealloc_total_tiles.buffer)));
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(int),    &ne00i));
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(int),    &ne01i));
                            const int moe_ragged_q5 = backend_ctx->moe_gemm_ragged ? 1 : 0;
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(int),    &moe_ragged_q5));
                            const int has_min_q5 = 1;
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(int),    &has_min_q5));

                            size_t dp_global[3] = { 64, (size_t)((ne01 + 63) / 64), (size_t)max_post_router_tile };
                            size_t dp_local[3]  = { 64, 1, 1 };
                            backend_ctx->enqueue_ndrange_kernel(dk, 3, dp_global, dp_local, dst);

                            clReleaseMemObject(sub_buf_src1_pre);
                            clReleaseMemObject(buf_src2);
                            clReleaseMemObject(buf_src2_emap);
                            clReleaseMemObject(dp_sub_buf_dst);
                            clReleaseMemObject(dp_buf_dst_image);
                            return;
                        }
                    }

                    // binary malu int8 GEMM (A850), same enable rule as the ldck bin kernel: dp4a not disabled by the env var
                    {
                        static const char * q5_0_moe_malu_env = getenv("GGML_OPENCL_Q5_MOE_DP4A");
                        if (backend_ctx->has_integer_dot_product && (!q5_0_moe_malu_env || atoi(q5_0_moe_malu_env) != 0) &&
                                backend_ctx->mul_mat_id.kernel_gemm_moe_q5_0_q8_1_dp4a_malu_bin != nullptr) {
                            unsigned short malu_map_ratio = ne20 / ne11;
                            GGML_ASSERT(((malu_map_ratio == 1) || (malu_map_ratio == ne20)) && "Map ratio not supported\n");
                            ggml_cl_moe_gemm_malu_bin(backend_ctx, backend_ctx->mul_mat_id.kernel_gemm_moe_q5_0_q8_1_dp4a_malu_bin,
                                    { extra0_q5_0->qs_img, extra0_q5_0->qh, extra0_q5_0->d }, false,
                                    sub_buf_src1_pre, buf_src2, buf_src2_emap, extrad->data_device, offsetd, (size_t)ne0 * ne1 * ne2, dst,
                                    ne00, ne01, malu_map_ratio, max_post_router_tile, n_tile_size);
                            clReleaseMemObject(sub_buf_src1_pre);
                            clReleaseMemObject(buf_src2);
                            clReleaseMemObject(buf_src2_emap);
                            return;
                        }
                    }

                    // cl_qcom_kernel_cooperative_matrix GEMM (A850 only) takes precedence over the bin and Adreno clc kernels
                    {
                        static const char * q5_0_moe_coopmat_env = getenv("GGML_OPENCL_Q5_0_MOE_COOPMAT");
                        if ((q5_0_moe_coopmat_env ? (atoi(q5_0_moe_coopmat_env) != 0) : true) &&
                                backend_ctx->mul_mat_id.kernel_gemm_moe_q5_0_f32_ns_coopmat != nullptr) {
                            unsigned short cp_map_ratio = ne20 / ne11;
                            GGML_ASSERT(((cp_map_ratio == 1) || (cp_map_ratio == ne20)) && "Map ratio not supported\n");
                            ggml_cl_moe_gemm_coopmat(backend_ctx, backend_ctx->mul_mat_id.kernel_gemm_moe_q5_0_f32_ns_coopmat,
                                    { extra0_q5_0->qs_img, extra0_q5_0->qh, extra0_q5_0->d },
                                    sub_buf_src1_pre, buf_src2, buf_src2_emap, extrad->data_device, offsetd, (size_t)ne0 * ne1 * ne2, dst,
                                    ne00, ne01, cp_map_ratio, max_post_router_tile, n_tile_size);
                            clReleaseMemObject(sub_buf_src1_pre);
                            clReleaseMemObject(buf_src2);
                            clReleaseMemObject(buf_src2_emap);
                            return;
                        }
                    }

                    // Create image for reordered src1
                    // Use pre-allocated placeholder
                    region.origin = 0;
                    region.size = ne00 * max_post_router_tile * n_tile_size * sizeof(float);
                    backend_ctx->prealloc_act_trans.allocate(backend_ctx->context, region.size);
                    buf_src1_reordered = clCreateSubBuffer(
                        backend_ctx->prealloc_act_trans.buffer,
                        0,
                        CL_BUFFER_CREATE_TYPE_REGION,
                        &region,
                        &status);
                    CL_CHECK(status);
                    cl_image_format image_format_buf_src1;
                    cl_image_desc image_desc_buf_src1;
                    image_format_buf_src1 = {CL_RGBA, CL_FLOAT};
                    image_desc_buf_src1 = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>(ne00 * max_post_router_tile * n_tile_size / 4), 0,0,0,0,0,0,0, {buf_src1_reordered}};
                    image_src1_reordered = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &image_format_buf_src1, &image_desc_buf_src1, NULL, &status);
                    CL_CHECK(status);

                    unsigned short map_ratio = ne20 / ne11;
                    GGML_ASSERT(((map_ratio == 1) || (map_ratio == ne20)) && "Map ratio not supported\n");
                    CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 0, sizeof(cl_mem),        &sub_buf_src1_pre));
                    CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 1, sizeof(cl_mem),        &buf_src2));
                    CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 2, sizeof(cl_mem),        &buf_src1_reordered));
                    CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 3, sizeof(cl_mem),        &(backend_ctx->prealloc_total_tiles.buffer)));
                    CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 4, sizeof(unsigned int),  &ne00));
                    CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 5, sizeof(unsigned short),  &map_ratio));
                    CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 6, sizeof(unsigned int),  &n_tile_size));

                    size_t reorder_b_local_size[3] = {256, 1, 1};
                    size_t reorder_b_global_size[3] = {static_cast<size_t>(((ne00 / 4) + 255) / 256 * 256), static_cast<size_t>(max_post_router_tile * n_tile_size), 1};

                    // Dispatch reorder kernel
                    backend_ctx->enqueue_ndrange_kernel(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 3, reorder_b_global_size, reorder_b_local_size, dst);

                    // MoE kernel prepare
                    // Create sub buffer for dst
                    region.origin = offsetd;
                    region.size = ne0 * ne1 * ne2 * sizeof(float);
                    sub_buf_dst = clCreateSubBuffer(
                        extrad->data_device,
                        0,
                        CL_BUFFER_CREATE_TYPE_REGION,
                        &region,
                        &status);
                    CL_CHECK(status);
                    // Create image for dst
                    cl_image_format image_format_buf_dst = {CL_R, CL_FLOAT};
                    cl_image_desc image_desc_buf_dst = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>(ne0 * ne1 * ne2), 0,0,0,0,0,0,0, {sub_buf_dst}};
                    buf_dst_image = clCreateImage(backend_ctx->context, CL_MEM_WRITE_ONLY, &image_format_buf_dst, &image_desc_buf_dst, NULL, &status);
                    CL_CHECK(status);

                    // Set kernel args
                    int arg_idx = 0;
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q5_0->qs_img));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q5_0->qh));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q5_0->d));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &image_src1_reordered));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src2));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src2_emap));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_dst_image));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &(backend_ctx->prealloc_total_tiles.buffer)));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne00));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne01));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_uint),   &backend_ctx->adreno_use_moe_ragged));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_uint),   &backend_ctx->adreno_moe_ragged_skip_gran));

                    // set thread grid
                    global_size[1] = static_cast<size_t>((ne01 + 63) / 64);
                    global_size[2] = static_cast<size_t>(max_post_router_tile);
                    local_size[1] = 1;
                    local_size[2] = 1;

                    // Dispatch kernel
                    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_size, local_size, dst);

                    clReleaseMemObject(sub_buf_src1_pre);
                    clReleaseMemObject(buf_src1_reordered);
                    clReleaseMemObject(image_src1_reordered);
                    clReleaseMemObject(buf_src2);
                    clReleaseMemObject(buf_src2_emap);
                    clReleaseMemObject(sub_buf_dst);
                    clReleaseMemObject(buf_dst_image);
                }
                return;
            }
#endif //GGML_OPENCL_USE_ADRENO_KERNELS
        }
        case GGML_TYPE_Q5_1: {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
            if (use_adreno_moe_kernels(backend_ctx, src0)) {
                cl_int status;

                size_t local_size[3] = {64, 2, 1};
                size_t global_size[3] = {64, 2, 1};

                if (ggml_cl_moe_small_batch(backend_ctx, ne12, ne20, ne02, 16)) { // for gemv
                    kernel = backend_ctx->mul_mat_id.kernel_gemv_moe_q5_1_f32_ns;

                    cl_mem src1_sub_buffer, buf_src1_image, buf_src2;

                    // create a sub_buffer for src2
                    cl_buffer_region region;
                    buf_src2 = ggml_cl_moe_gemv_ids(backend_ctx, extra2->data_device, offset2,
                        (size_t)nb21 * (ne21 - 1) + ne20 * sizeof(int), &status);
                    CL_CHECK(status);

                    // set thread grid
                    global_size[0] = static_cast<size_t>(((ne01 + 63) / 64) * 64);
                    global_size[1] = 4;
                    global_size[2] = static_cast<size_t>(ne20 * ne12);
                    local_size[1] = 4;

                    // create a sub_buffer for src1
                    region.origin = offset1;
                    region.size = ne10 * ne11 * ne12 * sizeof(float);
                    src1_sub_buffer = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                    CL_CHECK(status);

                    // create image for src1
                    cl_image_format image_format_buf_src1 = {CL_RGBA, CL_FLOAT};
                    cl_image_desc image_desc_buf_src1 = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>(ne10 * ne11 * ne12 / 4), 0,0,0,0,0,0,0, {src1_sub_buffer}};
                    buf_src1_image = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &image_format_buf_src1, &image_desc_buf_src1, NULL, &status);
                    CL_CHECK(status);

                    // Set kernel args
                    int arg_idx = 0;
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q5_1->qs));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q5_1->qh));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q5_1->d));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q5_1->m));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src1_image));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src2));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extrad->data_device));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_ulong),  &offsetd));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne00));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne01));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne11));
                    const int ids_stride = (int)(nb21 / sizeof(int));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne20));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ids_stride));

                    // launch kernel
                    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_size, local_size, dst);

                    // deallocate sub buffers and images
                    CL_CHECK(clReleaseMemObject(src1_sub_buffer));
                    CL_CHECK(clReleaseMemObject(buf_src1_image));
                    CL_CHECK(clReleaseMemObject(buf_src2));
                } else { // for gemm
                    kernel = backend_ctx->mul_mat_id.kernel_gemm_moe_q5_1_f32_ns;

                    // Reorder router if called from test-backend-ops or when new router is generated.
                    // Otherwise reuse the reordered result from previous mul_mat_id call.
                    if ((strstr(src0->name, "as") != NULL) || backend_ctx->toggle_reorder) {
                        moe_router_reoerder(backend, src2, ne20);
                        backend_ctx->toggle_reorder = false;
                    }

                    cl_mem sub_buf_src1_pre, buf_src1_reordered, image_src1_reordered, sub_buf_dst, buf_dst_image;
                    cl_mem buf_src2, buf_src2_emap;

                    cl_buffer_region region;
                    region.origin = 0;
                    region.size = sizeof(int) * max_post_router_tile * n_tile_size;
                    buf_src2 = clCreateSubBuffer(backend_ctx->prealloc_post_router.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                    CL_CHECK(status);

                    region.origin = 0;
                    region.size = sizeof(short) * max_post_router_tile;
                    buf_src2_emap = clCreateSubBuffer(backend_ctx->prealloc_emap.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                    CL_CHECK(status);

                    // Reorder activations
                    // create a sub_buffer for src1
                    region.origin = offset1;
                    region.size = ne10 * ne11 * ne12 * sizeof(float);
                    sub_buf_src1_pre = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                    CL_CHECK(status);

                    // binary dp4a ila GEMM (X2), used when the kernel lib has it and dp4a is not disabled by the env var
                    {
                        static const char * q5_1_moe_dp4a_bin_env = getenv("GGML_OPENCL_Q5_1_MOE_DP4A");
                        if (backend_ctx->has_integer_dot_product && (!q5_1_moe_dp4a_bin_env || atoi(q5_1_moe_dp4a_bin_env) != 0) &&
                                backend_ctx->mul_mat_id.kernel_gemm_moe_q5_1_q8_1_dp4a_bin != nullptr) {
                            unsigned short dp4a_map_ratio = ne20 / ne11;
                            GGML_ASSERT(((dp4a_map_ratio == 1) || (dp4a_map_ratio == ne20)) && "Map ratio not supported\n");
                            ggml_cl_moe_gemm_malu_bin(backend_ctx, backend_ctx->mul_mat_id.kernel_gemm_moe_q5_1_q8_1_dp4a_bin,
                                    { extra0_q5_1->qs_img, extra0_q5_1->qh, extra0_q5_1->d, extra0_q5_1->m }, true,
                                    sub_buf_src1_pre, buf_src2, buf_src2_emap, extrad->data_device, offsetd, (size_t)ne0 * ne1 * ne2, dst,
                                    ne00, ne01, dp4a_map_ratio, max_post_router_tile, n_tile_size);
                            clReleaseMemObject(sub_buf_src1_pre);
                            clReleaseMemObject(buf_src2);
                            clReleaseMemObject(buf_src2_emap);
                            return;
                        }
                    }

                    // binary malu int8 GEMM (A850), same enable rule as the ldck bin kernel: dp4a not disabled by the env var
                    {
                        static const char * q5_1_moe_malu_env = getenv("GGML_OPENCL_Q5_1_MOE_DP4A");
                        if (backend_ctx->has_integer_dot_product && (!q5_1_moe_malu_env || atoi(q5_1_moe_malu_env) != 0) &&
                                backend_ctx->mul_mat_id.kernel_gemm_moe_q5_1_q8_1_dp4a_malu_bin != nullptr) {
                            unsigned short malu_map_ratio = ne20 / ne11;
                            GGML_ASSERT(((malu_map_ratio == 1) || (malu_map_ratio == ne20)) && "Map ratio not supported\n");
                            ggml_cl_moe_gemm_malu_bin(backend_ctx, backend_ctx->mul_mat_id.kernel_gemm_moe_q5_1_q8_1_dp4a_malu_bin,
                                    { extra0_q5_1->qs_img, extra0_q5_1->qh, extra0_q5_1->d, extra0_q5_1->m }, true,
                                    sub_buf_src1_pre, buf_src2, buf_src2_emap, extrad->data_device, offsetd, (size_t)ne0 * ne1 * ne2, dst,
                                    ne00, ne01, malu_map_ratio, max_post_router_tile, n_tile_size);
                            clReleaseMemObject(sub_buf_src1_pre);
                            clReleaseMemObject(buf_src2);
                            clReleaseMemObject(buf_src2_emap);
                            return;
                        }
                    }

                    // cl_qcom_kernel_cooperative_matrix GEMM (A850 only) takes precedence over the bin and Adreno clc kernels
                    {
                        static const char * q5_1_moe_coopmat_env = getenv("GGML_OPENCL_Q5_1_MOE_COOPMAT");
                        if ((q5_1_moe_coopmat_env ? (atoi(q5_1_moe_coopmat_env) != 0) : true) &&
                                backend_ctx->mul_mat_id.kernel_gemm_moe_q5_1_f32_ns_coopmat != nullptr) {
                            unsigned short cp_map_ratio = ne20 / ne11;
                            GGML_ASSERT(((cp_map_ratio == 1) || (cp_map_ratio == ne20)) && "Map ratio not supported\n");
                            ggml_cl_moe_gemm_coopmat(backend_ctx, backend_ctx->mul_mat_id.kernel_gemm_moe_q5_1_f32_ns_coopmat,
                                    { extra0_q5_1->qs_img, extra0_q5_1->qh, extra0_q5_1->d, extra0_q5_1->m },
                                    sub_buf_src1_pre, buf_src2, buf_src2_emap, extrad->data_device, offsetd, (size_t)ne0 * ne1 * ne2, dst,
                                    ne00, ne01, cp_map_ratio, max_post_router_tile, n_tile_size);
                            clReleaseMemObject(sub_buf_src1_pre);
                            clReleaseMemObject(buf_src2);
                            clReleaseMemObject(buf_src2_emap);
                            return;
                        }
                    }

                    // Create image for reordered src1
                    // Use pre-allocated placeholder
                    region.origin = 0;
                    region.size = ne00 * max_post_router_tile * n_tile_size * sizeof(float);
                    backend_ctx->prealloc_act_trans.allocate(backend_ctx->context, region.size);
                    buf_src1_reordered = clCreateSubBuffer(
                        backend_ctx->prealloc_act_trans.buffer,
                        0,
                        CL_BUFFER_CREATE_TYPE_REGION,
                        &region,
                        &status);
                    CL_CHECK(status);
                    cl_image_format image_format_buf_src1;
                    cl_image_desc image_desc_buf_src1;
                    image_format_buf_src1 = {CL_RGBA, CL_FLOAT};
                    image_desc_buf_src1 = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>(ne00 * max_post_router_tile * n_tile_size / 4), 0,0,0,0,0,0,0, {buf_src1_reordered}};
                    image_src1_reordered = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &image_format_buf_src1, &image_desc_buf_src1, NULL, &status);
                    CL_CHECK(status);

                    unsigned short map_ratio = ne20 / ne11;
                    GGML_ASSERT(((map_ratio == 1) || (map_ratio == ne20)) && "Map ratio not supported\n");
                    CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 0, sizeof(cl_mem),        &sub_buf_src1_pre));
                    CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 1, sizeof(cl_mem),        &buf_src2));
                    CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 2, sizeof(cl_mem),        &buf_src1_reordered));
                    CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 3, sizeof(cl_mem),        &(backend_ctx->prealloc_total_tiles.buffer)));
                    CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 4, sizeof(unsigned int),  &ne00));
                    CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 5, sizeof(unsigned short),  &map_ratio));
                    CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 6, sizeof(unsigned int),  &n_tile_size));

                    size_t reorder_b_local_size[3] = {256, 1, 1};
                    size_t reorder_b_global_size[3] = {static_cast<size_t>(((ne00 / 4) + 255) / 256 * 256), static_cast<size_t>(max_post_router_tile * n_tile_size), 1};

                    // Dispatch reorder kernel
                    backend_ctx->enqueue_ndrange_kernel(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 3, reorder_b_global_size, reorder_b_local_size, dst);

                    // MoE kernel prepare
                    // Create sub buffer for dst
                    region.origin = offsetd;
                    region.size = ne0 * ne1 * ne2 * sizeof(float);
                    sub_buf_dst = clCreateSubBuffer(
                        extrad->data_device,
                        0,
                        CL_BUFFER_CREATE_TYPE_REGION,
                        &region,
                        &status);
                    CL_CHECK(status);
                    // Create image for dst
                    cl_image_format image_format_buf_dst = {CL_R, CL_FLOAT};
                    cl_image_desc image_desc_buf_dst = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>(ne0 * ne1 * ne2), 0,0,0,0,0,0,0, {sub_buf_dst}};
                    buf_dst_image = clCreateImage(backend_ctx->context, CL_MEM_WRITE_ONLY, &image_format_buf_dst, &image_desc_buf_dst, NULL, &status);
                    CL_CHECK(status);

                    // Set kernel args
                    int arg_idx = 0;
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q5_1->qs_img));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q5_1->qh));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q5_1->d));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q5_1->m));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &image_src1_reordered));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src2));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src2_emap));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_dst_image));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &(backend_ctx->prealloc_total_tiles.buffer)));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne00));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne01));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_uint),       &backend_ctx->adreno_use_moe_ragged));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_uint),       &backend_ctx->adreno_moe_ragged_skip_gran));

                    // set thread grid
                    global_size[1] = static_cast<size_t>((ne01 + 63) / 64);
                    global_size[2] = static_cast<size_t>(max_post_router_tile);
                    local_size[1] = 1;
                    local_size[2] = 1;

                    // Dispatch kernel
                    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_size, local_size, dst);

                    clReleaseMemObject(sub_buf_src1_pre);
                    clReleaseMemObject(buf_src1_reordered);
                    clReleaseMemObject(image_src1_reordered);
                    clReleaseMemObject(buf_src2);
                    clReleaseMemObject(buf_src2_emap);
                    clReleaseMemObject(sub_buf_dst);
                    clReleaseMemObject(buf_dst_image);
                }
                return;
            }
#endif //GGML_OPENCL_USE_ADRENO_KERNELS
        }
        case GGML_TYPE_Q8_0: {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
            // Batched MoE GEMM for q8_0 at prefill (ne12>1). q8_0 is the only quant
            // without a gemm_moe path, so prefill MoE otherwise falls to the per-token
            // GEMV (mul_mv_id_q8_0_f32_flat: re-streams each expert weight per token,
            // ~32x over-fetch). This groups tokens by expert (shared reorder pipeline)
            // and reuses each expert weight across its tile of 32 tokens. Reads the
            // EXISTING flat q8_0 weights (no transposed image / decode-path change).
            // HUGE prefill win: Gemma-4-26B-A4B Q4_K_M pp512 201->348 (+73%),
            // pp4096 181->286 (+59%); decode (ne12==1) unaffected.
            // DEFAULT ON for X2E. Correctness verified via test-backend-ops MUL_MAT_ID
            // q8_0: all 75 cases pass NMSE-vs-CPU (5e-4) with the batched kernel routed
            // (trace-confirmed firing on ne12={4,5,16,17,32,129}, ne01={64,512}); the
            // flat path passes the same bar. A reordered-reduction GEMM is NOT bit-id
            // to the flat GEMV (both within 5e-4 of CPU, ~1e-3 of each other), so greedy
            // generation diverges late but stays coherent — that is benign fp-reorder
            // cascade, not a kernel bug; wikitext PPL on the (reasoning-model) 26B was
            // the wrong yardstick. Held X1 off — like the dp4a prefill GEMMs, X1 keeps
            // the flat path until measured. Opt in/out anywhere with the env override.
            static const char * moe_gemm_q8_env = getenv("GGML_OPENCL_MOE_GEMM_Q8");
            const bool          moe_gemm_q8     = moe_gemm_q8_env
                ? (atoi(moe_gemm_q8_env) != 0)
                : backend_ctx->adreno_dp4a_moe();
            // On E17 (Adreno 850) this GEMM loses to the per-token flat GEMV for small batches
            // (Qwen3-30B-A3B shapes: n=4 1440-2350 us vs 530-600 us, n=32 5580-8490 vs 4200-4780).
            if (moe_gemm_q8 && use_adreno_moe_kernels(backend_ctx, src0) &&
                !ggml_cl_moe_small_batch(backend_ctx, ne12, ne20, ne02, 32)) {
                cl_int status;

                size_t local_size[3]  = {64, 2, 1};
                size_t global_size[3] = {64, 2, 1};

                kernel = backend_ctx->mul_mat_id.kernel_gemm_moe_q8_0_f32_ns;

                if ((strstr(src0->name, "as") != NULL) || backend_ctx->toggle_reorder) {
                    moe_router_reoerder(backend, src2, ne20);
                    backend_ctx->toggle_reorder = false;
                }

                cl_mem sub_buf_src1_pre, buf_src1_reordered, image_src1_reordered, sub_buf_dst, buf_dst_image;
                cl_mem buf_src2, buf_src2_emap;

                cl_buffer_region region;
                region.origin = 0;
                region.size = sizeof(int) * max_post_router_tile * n_tile_size;
                buf_src2 = clCreateSubBuffer(backend_ctx->prealloc_post_router.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                CL_CHECK(status);

                region.origin = 0;
                region.size = sizeof(short) * max_post_router_tile;
                buf_src2_emap = clCreateSubBuffer(backend_ctx->prealloc_emap.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                CL_CHECK(status);

                // Reorder activations (group tokens by expert into tiles of 32)
                region.origin = offset1;
                region.size = ne10 * ne11 * ne12 * sizeof(float);
                sub_buf_src1_pre = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                CL_CHECK(status);

                // Generic dp4a MoE GEMM (opt-in GGML_OPENCL_Q8_MOE_DP4A): fused reorder
                // + q8_1 quant of the activation, then int8 dp4a over the flat q8_0 expert
                // weight (kernel_gemm_moe_q8_1_dp4a, MOE_QT=80). Reuses buf_src2/emap from
                // above; the weight codes are extra0_q8_0->q, scale is the expanded buffer.
                {
                    static const char * q8mdp4a_env = getenv("GGML_OPENCL_Q8_MOE_DP4A");
                    const bool q8mdp4a_on = q8mdp4a_env ? (atoi(q8mdp4a_env) != 0)
                                                        : (backend_ctx->adreno_dp4a_moe()
                                                           && backend_ctx->mul_mat_id.kernel_gemm_moe_q8_0_f32_ns_coopmat == nullptr);
                    const bool use_q8_moe_dp4a = q8mdp4a_on
                        && backend_ctx->mul_mat_id.kernel_gemm_moe_q8_1_dp4a_q80 != nullptr
                        && extra0_q8_0->scale != nullptr;
                    if (use_q8_moe_dp4a) {
                        const size_t tok_slots = (size_t)max_post_router_tile * n_tile_size;
                        const size_t n_blocks  = tok_slots * (ne00 / 32);
                        backend_ctx->prealloc_moe_qa.allocate(backend_ctx->context, tok_slots * ne00 * sizeof(cl_char));
                        backend_ctx->prealloc_moe_da.allocate(backend_ctx->context, n_blocks * sizeof(cl_half));
                        backend_ctx->prealloc_moe_sa.allocate(backend_ctx->context, n_blocks * sizeof(cl_half));

                        const cl_uint n_kblocks = (cl_uint)(ne00 / 32);
                        unsigned short map_ratio_q8 = ne20 / ne11;
                        cl_kernel rq = backend_ctx->mul_mat_id.kernel_moe_reorder_quant_a_q8_1;
                        CL_CHECK(clSetKernelArg(rq, 0, sizeof(cl_mem),         &sub_buf_src1_pre));
                        CL_CHECK(clSetKernelArg(rq, 1, sizeof(cl_mem),         &buf_src2));
                        CL_CHECK(clSetKernelArg(rq, 2, sizeof(cl_mem),         &backend_ctx->prealloc_moe_qa.buffer));
                        CL_CHECK(clSetKernelArg(rq, 3, sizeof(cl_mem),         &backend_ctx->prealloc_moe_da.buffer));
                        CL_CHECK(clSetKernelArg(rq, 4, sizeof(cl_mem),         &backend_ctx->prealloc_moe_sa.buffer));
                        CL_CHECK(clSetKernelArg(rq, 5, sizeof(cl_mem),         &(backend_ctx->prealloc_total_tiles.buffer)));
                        CL_CHECK(clSetKernelArg(rq, 6, sizeof(cl_uint),        &ne00));
                        CL_CHECK(clSetKernelArg(rq, 7, sizeof(unsigned short), &map_ratio_q8));
                        CL_CHECK(clSetKernelArg(rq, 8, sizeof(cl_uint),        &n_tile_size));
                        CL_CHECK(clSetKernelArg(rq, 9, sizeof(cl_uint),        &n_kblocks));
                        size_t rq_local[2]  = { 32, 1 };
                        size_t rq_global[2] = { (size_t)(((n_kblocks + 31) / 32) * 32), tok_slots };
                        backend_ctx->enqueue_ndrange_kernel(rq, 2, rq_global, rq_local, dst);

                        // dst image
                        region.origin = offsetd;
                        region.size = ne0 * ne1 * ne2 * sizeof(float);
                        cl_mem dp_sub_buf_dst = clCreateSubBuffer(extrad->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                        CL_CHECK(status);
                        cl_image_format dp_ifd = {CL_R, CL_FLOAT};
                        cl_image_desc dp_idd = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>(ne0 * ne1 * ne2), 0,0,0,0,0,0,0, {dp_sub_buf_dst}};
                        cl_mem dp_buf_dst_image = clCreateImage(backend_ctx->context, CL_MEM_WRITE_ONLY, &dp_ifd, &dp_idd, NULL, &status);
                        CL_CHECK(status);

                        int ne00i = (int)ne00, ne01i = (int)ne01;
                        cl_kernel dk = backend_ctx->mul_mat_id.kernel_gemm_moe_q8_1_dp4a_q80;
                        int aidx = 0;
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &extra0_q8_0->q));      // flat int8 codes [expert][row][K]
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &extra0_q8_0->scale));  // uniform scale[16]
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &extra0_q8_0->scale));  // dummy min (has_min=0, unread)
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &buf_src2));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &buf_src2_emap));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &dp_buf_dst_image));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &(backend_ctx->prealloc_total_tiles.buffer)));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(int),    &ne00i));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(int),    &ne01i));
                        const int moe_ragged_q8 = backend_ctx->moe_gemm_ragged ? 1 : 0;
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(int),    &moe_ragged_q8));
                        const int has_min_q8 = 0;
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(int),    &has_min_q8));

                        size_t dp_global[3] = { 64, (size_t)((ne01 + 63) / 64), (size_t)max_post_router_tile };
                        size_t dp_local[3]  = { 64, 1, 1 };
                        backend_ctx->enqueue_ndrange_kernel(dk, 3, dp_global, dp_local, dst);

                        clReleaseMemObject(sub_buf_src1_pre);
                        clReleaseMemObject(buf_src2);
                        clReleaseMemObject(buf_src2_emap);
                        clReleaseMemObject(dp_sub_buf_dst);
                        clReleaseMemObject(dp_buf_dst_image);
                        return;
                    }
                }

                // coopmat GEMM (850)
                if (backend_ctx->mul_mat_id.kernel_gemm_moe_q8_0_f32_ns_coopmat != nullptr) {
                    unsigned short cp_map_ratio = ne20 / ne11;
                    GGML_ASSERT(((cp_map_ratio == 1) || (cp_map_ratio == ne20)) && "Map ratio not supported\n");
                    ggml_cl_moe_gemm_coopmat(backend_ctx, backend_ctx->mul_mat_id.kernel_gemm_moe_q8_0_f32_ns_coopmat,
                            { extra0_q8_0->q, extra0_q8_0->d },
                            sub_buf_src1_pre, buf_src2, buf_src2_emap, extrad->data_device, offsetd, (size_t)ne0 * ne1 * ne2, dst,
                            ne00, ne01, cp_map_ratio, max_post_router_tile, n_tile_size);
                    clReleaseMemObject(sub_buf_src1_pre);
                    clReleaseMemObject(buf_src2);
                    clReleaseMemObject(buf_src2_emap);
                    return;
                }

                region.origin = 0;
                region.size = ne00 * max_post_router_tile * n_tile_size * sizeof(float);
                backend_ctx->prealloc_act_trans.allocate(backend_ctx->context, region.size);
                buf_src1_reordered = clCreateSubBuffer(
                    backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                CL_CHECK(status);
                cl_image_format image_format_buf_src1 = {CL_RGBA, CL_FLOAT};
                cl_image_desc image_desc_buf_src1 = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>(ne00 * max_post_router_tile * n_tile_size / 4), 0,0,0,0,0,0,0, {buf_src1_reordered}};
                image_src1_reordered = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &image_format_buf_src1, &image_desc_buf_src1, NULL, &status);
                CL_CHECK(status);

                unsigned short map_ratio = ne20 / ne11;
                GGML_ASSERT(((map_ratio == 1) || (map_ratio == ne20)) && "Map ratio not supported\n");
                CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 0, sizeof(cl_mem),         &sub_buf_src1_pre));
                CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 1, sizeof(cl_mem),         &buf_src2));
                CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 2, sizeof(cl_mem),         &buf_src1_reordered));
                CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 3, sizeof(cl_mem),         &(backend_ctx->prealloc_total_tiles.buffer)));
                CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 4, sizeof(unsigned int),   &ne00));
                CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 5, sizeof(unsigned short), &map_ratio));
                CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 6, sizeof(unsigned int),   &n_tile_size));

                size_t reorder_b_local_size[3]  = {256, 1, 1};
                size_t reorder_b_global_size[3] = {static_cast<size_t>(((ne00 / 4) + 255) / 256 * 256), static_cast<size_t>(max_post_router_tile * n_tile_size), 1};
                backend_ctx->enqueue_ndrange_kernel(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 3, reorder_b_global_size, reorder_b_local_size, dst);

                // dst image
                region.origin = offsetd;
                region.size = ne0 * ne1 * ne2 * sizeof(float);
                sub_buf_dst = clCreateSubBuffer(extrad->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                CL_CHECK(status);
                cl_image_format image_format_buf_dst = {CL_R, CL_FLOAT};
                cl_image_desc image_desc_buf_dst = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>(ne0 * ne1 * ne2), 0,0,0,0,0,0,0, {sub_buf_dst}};
                buf_dst_image = clCreateImage(backend_ctx->context, CL_MEM_WRITE_ONLY, &image_format_buf_dst, &image_desc_buf_dst, NULL, &status);
                CL_CHECK(status);

                int arg_idx = 0;
                CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem), &extra0_q8_0->q));   // flat q8_0 quants
                CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem), &extra0_q8_0->d));   // flat q8_0 scales
                CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem), &image_src1_reordered));
                CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem), &buf_src2));
                CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem), &buf_src2_emap));
                CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem), &buf_dst_image));
                CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem), &(backend_ctx->prealloc_total_tiles.buffer)));
                CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),    &ne00));
                CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),    &ne01));

                global_size[1] = static_cast<size_t>((ne01 + 63) / 64);
                global_size[2] = static_cast<size_t>(max_post_router_tile);
                local_size[1]  = 1;
                local_size[2]  = 1;

                backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_size, local_size, dst);

                clReleaseMemObject(sub_buf_src1_pre);
                clReleaseMemObject(buf_src1_reordered);
                clReleaseMemObject(image_src1_reordered);
                clReleaseMemObject(buf_src2);
                clReleaseMemObject(buf_src2_emap);
                clReleaseMemObject(sub_buf_dst);
                clReleaseMemObject(buf_dst_image);
                return;
            }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS
#ifdef GGML_OPENCL_SOA_Q
            kernel = backend_ctx->mul_mat_id.kernel_mul_mv_id_q8_0_f32_flat;

            if (backend_ctx->gpu_family == INTEL) {
                sgs  = 16;
                nsg  = 2;
                ndst = 4;
            } else if (backend_ctx->gpu_family == ADRENO) {
                sgs  = 64;
                nsg  = 2;
                ndst = 4;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q8_0->q));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q8_0->d));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra2->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offset2));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne11));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne20));
            CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &ne21));
            CL_CHECK(clSetKernelArg(kernel, 18, sizeof(cl_ulong), &nb21));
            CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),      &ne1));
#else
            kernel = backend_ctx->mul_mat_id.kernel_mul_mv_id_q8_0_f32;

            if (backend_ctx->gpu_family == INTEL) {
                sgs  = 16;
                nsg  = 2;
                ndst = 4;
            } else if (backend_ctx->gpu_family == ADRENO) {
                sgs  = 64;
                nsg  = 2;
                ndst = 4;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra2->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offset2));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne11));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne20));
            CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &ne21));
            CL_CHECK(clSetKernelArg(kernel, 18, sizeof(cl_ulong), &nb21));
            CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),      &ne1));
#endif // GGML_OPENCL_SOA_Q
            break;
        }
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16: {   // bf16 weights are stored as f16 on the device
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
            // Prefill: group the tokens by expert (shared reorder pipeline) and run a tiled GEMM
            // that reads each expert weight once per 32-token tile; the per-token GEMV below
            // re-reads it for every token. Small batches stay on the GEMV, by the same rule as
            // the other MoE types. GGML_OPENCL_MOE_GEMM_F16=0 opts out.
            static const bool moe_gemm_f16 = !ggml_cl_env_flag_zero("GGML_OPENCL_MOE_GEMM_F16");
            if (moe_gemm_f16 && backend_ctx->mul_mat_id.kernel_gemm_moe_f16_f32_ns != nullptr &&
                use_adreno_moe_kernels(backend_ctx, src0) && ne00 % 32 == 0 &&
                !ggml_cl_moe_small_batch(backend_ctx, ne12, ne20, ne02, 32)) {
                cl_int status;

                if ((strstr(src0->name, "as") != NULL) || backend_ctx->toggle_reorder) {
                    moe_router_reoerder(backend, src2, ne20);
                    backend_ctx->toggle_reorder = false;
                }

                cl_buffer_region region;
                region.origin = 0;
                region.size = sizeof(int) * max_post_router_tile * n_tile_size;
                cl_mem buf_src2 = clCreateSubBuffer(backend_ctx->prealloc_post_router.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                CL_CHECK(status);

                region.origin = 0;
                region.size = sizeof(short) * max_post_router_tile;
                cl_mem buf_src2_emap = clCreateSubBuffer(backend_ctx->prealloc_emap.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                CL_CHECK(status);

                // reorder activations: tokens grouped by expert into tiles of 32
                region.origin = offset1;
                region.size = ne10 * ne11 * ne12 * sizeof(float);
                cl_mem sub_buf_src1_pre = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                CL_CHECK(status);

                region.origin = 0;
                region.size = ne00 * max_post_router_tile * n_tile_size * sizeof(float);
                backend_ctx->prealloc_act_trans.allocate(backend_ctx->context, region.size);
                cl_mem buf_src1_reordered = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                CL_CHECK(status);
                cl_image_format image_format_buf_src1 = {CL_RGBA, CL_FLOAT};
                cl_image_desc image_desc_buf_src1 = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>(ne00 * max_post_router_tile * n_tile_size / 4), 0,0,0,0,0,0,0, {buf_src1_reordered}};
                cl_mem image_src1_reordered = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &image_format_buf_src1, &image_desc_buf_src1, NULL, &status);
                CL_CHECK(status);

                unsigned short map_ratio = ne20 / ne11;
                GGML_ASSERT(((map_ratio == 1) || (map_ratio == ne20)) && "Map ratio not supported\n");
                CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 0, sizeof(cl_mem),         &sub_buf_src1_pre));
                CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 1, sizeof(cl_mem),         &buf_src2));
                CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 2, sizeof(cl_mem),         &buf_src1_reordered));
                CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 3, sizeof(cl_mem),         &(backend_ctx->prealloc_total_tiles.buffer)));
                CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 4, sizeof(unsigned int),   &ne00));
                CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 5, sizeof(unsigned short), &map_ratio));
                CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 6, sizeof(unsigned int),   &n_tile_size));
                size_t reorder_b_local_size[3]  = {256, 1, 1};
                size_t reorder_b_global_size[3] = {static_cast<size_t>(((ne00 / 4) + 255) / 256 * 256), static_cast<size_t>(max_post_router_tile * n_tile_size), 1};
                backend_ctx->enqueue_ndrange_kernel(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 3, reorder_b_global_size, reorder_b_local_size, dst);

                region.origin = offsetd;
                region.size = ne0 * ne1 * ne2 * sizeof(float);
                cl_mem sub_buf_dst = clCreateSubBuffer(extrad->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                CL_CHECK(status);
                cl_image_format image_format_buf_dst = {CL_R, CL_FLOAT};
                cl_image_desc image_desc_buf_dst = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>(ne0 * ne1 * ne2), 0,0,0,0,0,0,0, {sub_buf_dst}};
                cl_mem buf_dst_image = clCreateImage(backend_ctx->context, CL_MEM_WRITE_ONLY, &image_format_buf_dst, &image_desc_buf_dst, NULL, &status);
                CL_CHECK(status);

                kernel = backend_ctx->mul_mat_id.kernel_gemm_moe_f16_f32_ns;
                int arg_idx = 0;
                CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),   &extra0->data_device));
                CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_ulong), &offset0));
                CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),   &image_src1_reordered));
                CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),   &buf_src2));
                CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),   &buf_src2_emap));
                CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),   &buf_dst_image));
                CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),   &(backend_ctx->prealloc_total_tiles.buffer)));
                CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),      &ne01));

                size_t local_size[3]  = {64, 1, 1};
                size_t global_size[3] = {64, static_cast<size_t>((ne01 + 63) / 64), static_cast<size_t>(max_post_router_tile)};
                backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_size, local_size, dst);

                clReleaseMemObject(sub_buf_src1_pre);
                clReleaseMemObject(buf_src1_reordered);
                clReleaseMemObject(image_src1_reordered);
                clReleaseMemObject(buf_src2);
                clReleaseMemObject(buf_src2_emap);
                clReleaseMemObject(sub_buf_dst);
                clReleaseMemObject(buf_dst_image);
                return;
            }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS
            kernel = backend_ctx->mul_mat_id.kernel_mul_mv_id_f16_f32;

            if (backend_ctx->gpu_family == INTEL) {
                sgs  = 16;
                nsg  = 2;
                ndst = 4;
            } else if (backend_ctx->gpu_family == ADRENO) {
                sgs  = 64;
                nsg  = 2;
                ndst = 4;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra2->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offset2));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne11));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne20));
            CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &ne21));
            CL_CHECK(clSetKernelArg(kernel, 18, sizeof(cl_ulong), &nb21));
            CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),      &ne1));
            break;
        }
        case GGML_TYPE_Q4_K: {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
            if (use_adreno_moe_kernels(backend_ctx, src0)) {
                cl_int status;

                size_t local_size[3] = {64, 2, 1};
                size_t global_size[3] = {64, 2, 1};

                if (ggml_cl_moe_small_batch(backend_ctx, ne12, ne20, ne02, 16)) { // for gemv
                    kernel = backend_ctx->mul_mat_id.kernel_gemv_moe_q4_k_f32_ns;

                    // Weight-as-texture MoE decode GEMV: read expert weights through the
                    // q_img texture cache, like the dense decode GEMVs and the MoE prefill
                    // GEMMs already do (the MoE decode GEMV was the one weight-read still on a
                    // host buffer). Byte-identical; just passes q_img instead of the q buffer.
                    // Validated decode +5.8% (Qwen3-30B-A3B-Q4_K_M) / +1.4% (Qwen3.6-35B).
                    // DEFAULT ON X2E (mirror the dense-decode image-weight default); env forces.
                    static const char * moe_decode_wimg_env = getenv("GGML_OPENCL_MOE_DECODE_WIMG");
                    const bool moe_decode_wimg_on = moe_decode_wimg_env
                        ? (atoi(moe_decode_wimg_env) != 0)
                        : backend_ctx->adreno_x2_class();
                    const bool use_moe_decode_wimg = moe_decode_wimg_on
                        && backend_ctx->mul_mat_id.kernel_gemv_moe_q4_k_f32_ns_wimg != nullptr
                        && extra0_q4_K->q_img != nullptr;
                    if (use_moe_decode_wimg) {
                        kernel = backend_ctx->mul_mat_id.kernel_gemv_moe_q4_k_f32_ns_wimg;
                    }

                    cl_mem src1_sub_buffer, buf_src1_image, buf_src2;

                    // create a sub_buffer for src2
                    cl_buffer_region region;
                    buf_src2 = ggml_cl_moe_gemv_ids(backend_ctx, extra2->data_device, offset2,
                        (size_t)nb21 * (ne21 - 1) + ne20 * sizeof(int), &status);
                    CL_CHECK(status);

                    // set thread grid
                    global_size[0] = static_cast<size_t>(((ne01 + 63) / 64) * 64);
                    global_size[1] = 4;
                    global_size[2] = static_cast<size_t>(ne20 * ne12);
                    local_size[1] = 4;

                    // create a sub_buffer for src1
                    region.origin = offset1;
                    region.size = ne10 * ne11 * ne12 * sizeof(float);
                    src1_sub_buffer = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                    CL_CHECK(status);

                    // create image for src1
                    cl_image_format image_format_buf_src1 = {CL_RGBA, CL_FLOAT};
                    cl_image_desc image_desc_buf_src1 = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>(ne10 * ne11 * ne12 / 4), 0,0,0,0,0,0,0, {src1_sub_buffer}};
                    buf_src1_image = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &image_format_buf_src1, &image_desc_buf_src1, NULL, &status);
                    CL_CHECK(status);

                    // Set kernel args
                    int arg_idx = 0;
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    use_moe_decode_wimg ? &extra0_q4_K->q_img : &extra0_q4_K->q));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q4_K->d));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q4_K->dm));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q4_K->s));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src1_image));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src2));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extrad->data_device));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_ulong),  &offsetd));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne00));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne01));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne11));
                    const int ids_stride = (int)(nb21 / sizeof(int));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne20));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ids_stride));

                    // launch kernel
                    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_size, local_size, dst);

                    // deallocate sub buffers and images
                    CL_CHECK(clReleaseMemObject(src1_sub_buffer));
                    CL_CHECK(clReleaseMemObject(buf_src1_image));
                    CL_CHECK(clReleaseMemObject(buf_src2));

                } else { // for gemm
                    kernel = backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_f32_ns;
                    // the prebuilt kernel mishandles a partial last row tile (ne01 % 64 != 0)
                    const bool q4k_ila_bin = backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_f32_ns_bin != nullptr && (ne01 % 64) == 0;
                    if (q4k_ila_bin) {
                        kernel = backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_f32_ns_bin;
                    }

                    // Reorder router if called from test-backend-ops or when new router is generated.
                    // Otherwise reuse the reordered result from previous mul_mat_id call.
                    if ((strstr(src0->name, "as") != NULL) || backend_ctx->toggle_reorder) {
                        moe_router_reoerder(backend, src2, ne20);
                        backend_ctx->toggle_reorder = false;
                    }

                    cl_mem sub_buf_src1_pre, sub_buf_dst, buf_dst_image;
                    cl_mem buf_src1_reordered = nullptr, image_src1_reordered = nullptr;
                    cl_mem buf_src2, buf_src2_emap;

                    // dp4a (int8) prefill GEMM variant: fused reorder+q8_1 quant of
                    // activations, then the int8 dp4a inner-loop GEMM, in place of the
                    // f32 reorder + half-dot kernel. DEFAULT ON; opt out with
                    // GGML_OPENCL_Q4K_MOE_DP4A=0. Validated PPL-neutral + 18-31% prefill
                    // on Qwen3-30B / 3.5-35B / 3.6-35B-A3B and Granite-3.0-3b-a800m.
                    // DEFAULT ON for any dp4a-capable Adreno (the old "-14% on X1" predated
                    // the fa604e60e vec-acc rewrite; X1-85 re-measured +22-25% pp512/2048 on
                    // Granite-a800m). Dense dp4a stays X2-class-only. Env override forces either way.
                    // When the q4_k MoE bin (ILA) kernel is loaded (GGML_OPENCL_USE_ADRENO_BIN_KERNELS
                    // build + kernel lib present), the two-rows-per-lane dp4a build beats it on
                    // X2-90: Qwen3.5-35B-A3B Q4_K_M -ub 1024 pp512 +18.7%, pp2048 +14.3%. Where
                    // that build cannot run (ne01 % 128 != 0, or GGML_OPENCL_MOE_RB2=0) the bin
                    // kernel keeps the shape. GGML_OPENCL_Q4K_MOE_DP4A=0/1 forces either way.
                    static const char * q4k_moe_dp4a_env = getenv("GGML_OPENCL_Q4K_MOE_DP4A");
                    // prebuilt q4_K dp4a GEMM (kernel library 0.0.14+), GGML_OPENCL_MOE_QK_DP4A_BIN=1
                    const bool          q4k_dp4a_bin = backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_q8_1_dp4a_bin != nullptr && ggml_cl_moe_qk_dp4a_bin_on("GGML_OPENCL_MOE_Q4K_DP4A_BIN", false);
                    const bool          q4k_rb2_ok = !q4k_dp4a_bin && backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_q8_1_dp4a_rb2 != nullptr && (ne01 % 128) == 0;
                    const bool          use_moe_dp4a = q4k_moe_dp4a_env
                        ? (atoi(q4k_moe_dp4a_env) != 0)
                        : (backend_ctx->adreno_dp4a_moe()
                           // the v2 or register-A coopmat GEMM (Adreno 850) outranks dp4a: granite-3.0-3b-a800m Q4_K_M pp512 +17%
                           && !ggml_cl_moe_coopmat_fast(backend_ctx, backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_f32_ns_coopmat)
                           && (!q4k_ila_bin || q4k_rb2_ok || q4k_dp4a_bin));

                    // GGML_OPENCL_MOE_DISPATCH_LOG=1 names the kernel that fired, once per
                    // distinct (rows, routings).
                    static const char * q4k_dispatch_log_env = getenv("GGML_OPENCL_MOE_DISPATCH_LOG");
                    if (q4k_dispatch_log_env && atoi(q4k_dispatch_log_env) != 0) {
                        static long long last_logged = -1;
                        const long long key = (long long)ne01 * 1000000 + (long long)(ne20 * ne21);
                        if (key != last_logged) {
                            last_logged = key;
                            GGML_LOG_INFO("ggml_opencl: mul_mat_id q4_K gemm ne01=%d routings=%d -> %s\n",
                                          (int)ne01, (int)(ne20 * ne21),
                                          use_moe_dp4a ? (q4k_dp4a_bin ? "dp4a-bin" : q4k_rb2_ok ? "dp4a-rb2" : "dp4a")
                                                       : (q4k_ila_bin ? "ila-bin" : "source-ns"));
                        }
                    }

                    cl_buffer_region region;
                    region.origin = 0;
                    region.size = sizeof(int) * max_post_router_tile * n_tile_size;
                    buf_src2 = clCreateSubBuffer(backend_ctx->prealloc_post_router.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                    CL_CHECK(status);

                    region.origin = 0;
                    region.size = sizeof(short) * max_post_router_tile;
                    buf_src2_emap = clCreateSubBuffer(backend_ctx->prealloc_emap.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                    CL_CHECK(status);

                    // Reorder activations
                    region.origin = offset1;
                    region.size = ne10 * ne11 * ne12 * sizeof(float);
                    sub_buf_src1_pre = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                    CL_CHECK(status);

                    unsigned short map_ratio = ne20 / ne11;
                    GGML_ASSERT(((map_ratio == 1) || (map_ratio == ne20)) && "Map ratio not supported\n");

                    // binary malu int8 GEMM (A850), same enable rule as the ldck bin kernel: dp4a not disabled by the env var
                    {
                        static const char * q4_k_moe_malu_env = getenv("GGML_OPENCL_Q4K_MOE_DP4A");
                        if (backend_ctx->has_integer_dot_product && (!q4_k_moe_malu_env || atoi(q4_k_moe_malu_env) != 0) &&
                                backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_q8_1_dp4a_malu_bin != nullptr) {
                            unsigned short malu_map_ratio = ne20 / ne11;
                            GGML_ASSERT(((malu_map_ratio == 1) || (malu_map_ratio == ne20)) && "Map ratio not supported\n");
                            ggml_cl_moe_gemm_malu_bin(backend_ctx, backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_q8_1_dp4a_malu_bin,
                                    { extra0_q4_K->q_img, extra0_q4_K->d, extra0_q4_K->dm, extra0_q4_K->s }, true,
                                    sub_buf_src1_pre, buf_src2, buf_src2_emap, extrad->data_device, offsetd, (size_t)ne0 * ne1 * ne2, dst,
                                    ne00, ne01, malu_map_ratio, max_post_router_tile, n_tile_size);
                            clReleaseMemObject(sub_buf_src1_pre);
                            clReleaseMemObject(buf_src2);
                            clReleaseMemObject(buf_src2_emap);
                            return;
                        }
                    }

                    // cl_qcom_kernel_cooperative_matrix GEMM (A850 only) takes precedence over the bin and Adreno clc kernels
                    {
                        static const char * q4_k_moe_coopmat_env = getenv("GGML_OPENCL_Q4K_MOE_COOPMAT");
                        if (!use_moe_dp4a && (q4_k_moe_coopmat_env ? (atoi(q4_k_moe_coopmat_env) != 0) : true) &&
                                backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_f32_ns_coopmat != nullptr) {
                            unsigned short cp_map_ratio = ne20 / ne11;
                            GGML_ASSERT(((cp_map_ratio == 1) || (cp_map_ratio == ne20)) && "Map ratio not supported\n");
                            ggml_cl_moe_gemm_coopmat(backend_ctx, backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_f32_ns_coopmat,
                                    { extra0_q4_K->q_img, extra0_q4_K->d, extra0_q4_K->dm, extra0_q4_K->s },
                                    sub_buf_src1_pre, buf_src2, buf_src2_emap, extrad->data_device, offsetd, (size_t)ne0 * ne1 * ne2, dst,
                                    ne00, ne01, cp_map_ratio, max_post_router_tile, n_tile_size);
                            clReleaseMemObject(sub_buf_src1_pre);
                            clReleaseMemObject(buf_src2);
                            clReleaseMemObject(buf_src2_emap);
                            return;
                        }
                    }

                    if (!use_moe_dp4a) {
                        // Create image for reordered src1
                        region.origin = 0;
                        region.size = ne00 * max_post_router_tile * n_tile_size * sizeof(float);
                        backend_ctx->prealloc_act_trans.allocate(backend_ctx->context, region.size);
                        buf_src1_reordered = clCreateSubBuffer(
                            backend_ctx->prealloc_act_trans.buffer,
                            0,
                            CL_BUFFER_CREATE_TYPE_REGION,
                            &region,
                            &status);
                        CL_CHECK(status);
                        cl_image_format image_format_buf_src1 = {CL_RGBA, CL_FLOAT};
                        cl_image_desc image_desc_buf_src1 = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>(ne00 * max_post_router_tile * n_tile_size / 4), 0,0,0,0,0,0,0, {buf_src1_reordered}};
                        if (q4k_ila_bin) {
                            // bin kernel uses slightly different image format
                            image_format_buf_src1 = {CL_R, CL_FLOAT};
                            image_desc_buf_src1.image_width = static_cast<size_t>(ne00 * max_post_router_tile * n_tile_size);
                        }
                        image_src1_reordered = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &image_format_buf_src1, &image_desc_buf_src1, NULL, &status);
                        CL_CHECK(status);

                        CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 0, sizeof(cl_mem),        &sub_buf_src1_pre));
                        CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 1, sizeof(cl_mem),        &buf_src2));
                        CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 2, sizeof(cl_mem),        &buf_src1_reordered));
                        CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 3, sizeof(cl_mem),        &(backend_ctx->prealloc_total_tiles.buffer)));
                        CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 4, sizeof(unsigned int),  &ne00));
                        CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 5, sizeof(unsigned short),  &map_ratio));
                        CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 6, sizeof(unsigned int),  &n_tile_size));

                        size_t reorder_b_local_size[3] = {256, 1, 1};
                        size_t reorder_b_global_size[3] = {static_cast<size_t>(((ne00 / 4) + 255) / 256 * 256), static_cast<size_t>(max_post_router_tile * n_tile_size), 1};

                        // Dispatch reorder kernel
                        backend_ctx->enqueue_ndrange_kernel(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 3, reorder_b_global_size, reorder_b_local_size, dst);
                    }

                    // MoE kernel prepare
                    region.origin = offsetd;
                    region.size = ne0 * ne1 * ne2 * sizeof(float);
                    sub_buf_dst = clCreateSubBuffer(
                        extrad->data_device,
                        0,
                        CL_BUFFER_CREATE_TYPE_REGION,
                        &region,
                        &status);
                    CL_CHECK(status);
                    // Create image for dst
                    cl_image_format image_format_buf_dst = {CL_R, CL_FLOAT};
                    cl_image_desc image_desc_buf_dst = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>(ne0 * ne1 * ne2), 0,0,0,0,0,0,0, {sub_buf_dst}};
                    buf_dst_image = clCreateImage(backend_ctx->context, CL_MEM_WRITE_ONLY, &image_format_buf_dst, &image_desc_buf_dst, NULL, &status);
                    CL_CHECK(status);

                    if (use_moe_dp4a) {
                        const size_t tok_slots = (size_t)max_post_router_tile * n_tile_size;
                        const size_t n_blocks  = tok_slots * (ne00 / 32);
                        backend_ctx->prealloc_moe_qa.allocate(backend_ctx->context, tok_slots * ne00 * sizeof(cl_char));
                        backend_ctx->prealloc_moe_da.allocate(backend_ctx->context, n_blocks * sizeof(cl_half));
                        backend_ctx->prealloc_moe_sa.allocate(backend_ctx->context, n_blocks * sizeof(cl_half));

                        // fused reorder + q8_1 quant straight from the original
                        // activations (no intermediate f32 reorder buffer)
                        const cl_uint n_kblocks = (cl_uint)(ne00 / 32);
                        cl_kernel rq = backend_ctx->mul_mat_id.kernel_moe_reorder_quant_a_q8_1;
                        CL_CHECK(clSetKernelArg(rq, 0, sizeof(cl_mem),         &sub_buf_src1_pre));
                        CL_CHECK(clSetKernelArg(rq, 1, sizeof(cl_mem),         &buf_src2));
                        CL_CHECK(clSetKernelArg(rq, 2, sizeof(cl_mem),         &backend_ctx->prealloc_moe_qa.buffer));
                        CL_CHECK(clSetKernelArg(rq, 3, sizeof(cl_mem),         &backend_ctx->prealloc_moe_da.buffer));
                        CL_CHECK(clSetKernelArg(rq, 4, sizeof(cl_mem),         &backend_ctx->prealloc_moe_sa.buffer));
                        CL_CHECK(clSetKernelArg(rq, 5, sizeof(cl_mem),         &(backend_ctx->prealloc_total_tiles.buffer)));
                        CL_CHECK(clSetKernelArg(rq, 6, sizeof(cl_uint),        &ne00));
                        CL_CHECK(clSetKernelArg(rq, 7, sizeof(unsigned short), &map_ratio));
                        CL_CHECK(clSetKernelArg(rq, 8, sizeof(cl_uint),        &n_tile_size));
                        CL_CHECK(clSetKernelArg(rq, 9, sizeof(cl_uint),        &n_kblocks));
                        size_t rq_local[2]  = { 32, 1 };
                        size_t rq_global[2] = { (size_t)(((n_kblocks + 31) / 32) * 32), tok_slots };
                        backend_ctx->enqueue_ndrange_kernel(rq, 2, rq_global, rq_local, dst);

                        // dp4a GEMM
                        const bool rb2 = q4k_rb2_ok;
                        cl_kernel dk = q4k_dp4a_bin ? backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_q8_1_dp4a_bin
                                     : rb2          ? backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_q8_1_dp4a_rb2
                                                    : backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_q8_1_dp4a;
                        int aidx = 0;
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &extra0_q4_K->q_img));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &extra0_q4_K->d));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &extra0_q4_K->dm));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &extra0_q4_K->s));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &buf_src2));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &buf_src2_emap));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &buf_dst_image));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &(backend_ctx->prealloc_total_tiles.buffer)));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(int),    &ne00));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(int),    &ne01));
                        // ragged tiles: compute only real tokens per tile (skip the
                        // ~50% per-expert padding at the ub=512 prefill floor).
                        // Byte-identical; default on, opt-out GGML_OPENCL_MOE_RAGGED=0.
                        const int moe_ragged = backend_ctx->moe_gemm_ragged ? 1 : 0;
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(int),    &moe_ragged));

                        size_t dp_global[3] = { 64, (size_t)(rb2 ? ne01 / 128 : (ne01 + 63) / 64), (size_t)max_post_router_tile };
                        size_t dp_local[3]  = { 64, 1, 1 };
                        backend_ctx->enqueue_ndrange_kernel(dk, 3, dp_global, dp_local, dst);

                        clReleaseMemObject(sub_buf_src1_pre);
                        clReleaseMemObject(buf_src2);
                        clReleaseMemObject(buf_src2_emap);
                        clReleaseMemObject(sub_buf_dst);
                        clReleaseMemObject(buf_dst_image);
                        return;
                    }

                    // Set kernel args
                    int arg_idx = 0;
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q4_K->q_img));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q4_K->d));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q4_K->dm));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q4_K->s));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &image_src1_reordered));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src2));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src2_emap));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_dst_image));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &(backend_ctx->prealloc_total_tiles.buffer)));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne00));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne01));
                    // prebuilt bin kernels take the ragged args only from kernel-lib
                    // 0.0.7 on; probe the selected kernel's signature (source kernels
                    // always have them)
                    if (!q4k_ila_bin || cl_kernel_has_arg(kernel, arg_idx + 1)) {
                        CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_uint),   &backend_ctx->adreno_use_moe_ragged));
                        CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_uint),   &backend_ctx->adreno_moe_ragged_skip_gran));
                    }

                    // set thread grid
                    global_size[1] = static_cast<size_t>((ne01 + 63) / 64);
                    global_size[2] = static_cast<size_t>(max_post_router_tile);
                    local_size[1] = 1;
                    local_size[2] = 1;

                    // Dispatch kernel
                    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_size, local_size, dst);

                    clReleaseMemObject(sub_buf_src1_pre);
                    clReleaseMemObject(buf_src1_reordered);
                    clReleaseMemObject(image_src1_reordered);
                    clReleaseMemObject(buf_src2);
                    clReleaseMemObject(buf_src2_emap);
                    clReleaseMemObject(sub_buf_dst);
                    clReleaseMemObject(buf_dst_image);
                }
                return;
            }
#endif //GGML_OPENCL_USE_ADRENO_KERNELS
        }
        case GGML_TYPE_Q5_K: {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
            if (use_adreno_moe_kernels(backend_ctx, src0)) {
                cl_int status;

                size_t local_size[3] = {64, 2, 1};
                size_t global_size[3] = {64, 2, 1};

                if (ggml_cl_moe_small_batch(backend_ctx, ne12, ne20, ne02, 16)) { // for gemv
                    kernel = backend_ctx->mul_mat_id.kernel_gemv_moe_q5_k_f32_ns;

                    cl_mem src1_sub_buffer, buf_src1_image, buf_src2;

                    // create a sub_buffer for src2
                    cl_buffer_region region;
                    buf_src2 = ggml_cl_moe_gemv_ids(backend_ctx, extra2->data_device, offset2,
                        (size_t)nb21 * (ne21 - 1) + ne20 * sizeof(int), &status);
                    CL_CHECK(status);

                    // set thread grid
                    global_size[0] = static_cast<size_t>(((ne01 + 63) / 64) * 64);
                    global_size[1] = 4;
                    global_size[2] = static_cast<size_t>(ne20 * ne12);
                    local_size[1] = 4;

                    // create a sub_buffer for src1
                    region.origin = offset1;
                    region.size = ne10 * ne11 * ne12 * sizeof(float);
                    src1_sub_buffer = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                    CL_CHECK(status);

                    // create image for src1
                    cl_image_format image_format_buf_src1 = {CL_RGBA, CL_FLOAT};
                    cl_image_desc image_desc_buf_src1 = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>(ne10 * ne11 * ne12 / 4), 0,0,0,0,0,0,0, {src1_sub_buffer}};
                    buf_src1_image = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &image_format_buf_src1, &image_desc_buf_src1, NULL, &status);
                    CL_CHECK(status);

                    // Set kernel args
                    int arg_idx = 0;
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q5_K->q));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q5_K->qh));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q5_K->d));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q5_K->dm));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q5_K->s));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src1_image));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src2));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extrad->data_device));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_ulong),  &offsetd));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne00));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne01));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne11));
                    const int ids_stride = (int)(nb21 / sizeof(int));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne20));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ids_stride));

                    // launch kernel
                    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_size, local_size, dst);

                    // deallocate sub buffers and images
                    CL_CHECK(clReleaseMemObject(src1_sub_buffer));
                    CL_CHECK(clReleaseMemObject(buf_src1_image));
                    CL_CHECK(clReleaseMemObject(buf_src2));

                } else { // for gemm
                    kernel = backend_ctx->mul_mat_id.kernel_gemm_moe_q5_k_f32_ns;

                    // Reorder router if called from test-backend-ops or when new router is generated.
                    // Otherwise reuse the reordered result from previous mul_mat_id call.
                    if ((strstr(src0->name, "as") != NULL) || backend_ctx->toggle_reorder) {
                        moe_router_reoerder(backend, src2, ne20);
                        backend_ctx->toggle_reorder = false;
                    }

                    cl_mem sub_buf_src1_pre, buf_src1_reordered, image_src1_reordered, sub_buf_dst, buf_dst_image;
                    cl_mem buf_src2, buf_src2_emap;

                    cl_buffer_region region;
                    region.origin = 0;
                    region.size = sizeof(int) * max_post_router_tile * n_tile_size;
                    buf_src2 = clCreateSubBuffer(backend_ctx->prealloc_post_router.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                    CL_CHECK(status);

                    region.origin = 0;
                    region.size = sizeof(short) * max_post_router_tile;
                    buf_src2_emap = clCreateSubBuffer(backend_ctx->prealloc_emap.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                    CL_CHECK(status);

                    // Reorder activations
                    // create a sub_buffer for src1
                    region.origin = offset1;
                    region.size = ne10 * ne11 * ne12 * sizeof(float);
                    sub_buf_src1_pre = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                    CL_CHECK(status);

                    // binary dp4a ila GEMM (X2), used when the kernel lib has it and dp4a is not disabled by the env var
                    {
                        static const char * q5_k_moe_dp4a_bin_env = getenv("GGML_OPENCL_Q5K_MOE_DP4A");
                        if (backend_ctx->has_integer_dot_product && (!q5_k_moe_dp4a_bin_env || atoi(q5_k_moe_dp4a_bin_env) != 0) &&
                                backend_ctx->mul_mat_id.kernel_gemm_moe_q5_k_q8_1_dp4a_bin != nullptr) {
                            unsigned short dp4a_map_ratio = ne20 / ne11;
                            GGML_ASSERT(((dp4a_map_ratio == 1) || (dp4a_map_ratio == ne20)) && "Map ratio not supported\n");
                            ggml_cl_moe_gemm_malu_bin(backend_ctx, backend_ctx->mul_mat_id.kernel_gemm_moe_q5_k_q8_1_dp4a_bin,
                                    { extra0_q5_K->q_img, extra0_q5_K->qh, extra0_q5_K->s, extra0_q5_K->d, extra0_q5_K->dm }, true,
                                    sub_buf_src1_pre, buf_src2, buf_src2_emap, extrad->data_device, offsetd, (size_t)ne0 * ne1 * ne2, dst,
                                    ne00, ne01, dp4a_map_ratio, max_post_router_tile, n_tile_size);
                            clReleaseMemObject(sub_buf_src1_pre);
                            clReleaseMemObject(buf_src2);
                            clReleaseMemObject(buf_src2_emap);
                            return;
                        }
                    }

                    // Generic dp4a MoE GEMM (opt-in GGML_OPENCL_Q5K_MOE_DP4A): q8_1 reorder
                    // + int8 dp4a over the q5_K expert (q image low nibbles + qh hi-plane),
                    // scale/min via the decoded uniform buffers (has_min=1). Reuses buf_src2/emap.
                    {
                        static const char * q5kmdp4a_env = getenv("GGML_OPENCL_Q5K_MOE_DP4A");
                        const bool q5kmdp4a_on = q5kmdp4a_env ? (atoi(q5kmdp4a_env) != 0)
                                                              : (backend_ctx->adreno_dp4a_moe()
                                                                 && !ggml_cl_moe_coopmat_fast(backend_ctx, backend_ctx->mul_mat_id.kernel_gemm_moe_q5_k_f32_ns_coopmat));
                        const bool use_q5k_moe_dp4a = q5kmdp4a_on
                            && backend_ctx->mul_mat_id.kernel_gemm_moe_q8_1_dp4a_q5k != nullptr
                            && extra0_q5_K->scale != nullptr;
                        if (use_q5k_moe_dp4a) {
                            const size_t tok_slots = (size_t)max_post_router_tile * n_tile_size;
                            const size_t n_blocks  = tok_slots * (ne00 / 32);
                            backend_ctx->prealloc_moe_qa.allocate(backend_ctx->context, tok_slots * ne00 * sizeof(cl_char));
                            backend_ctx->prealloc_moe_da.allocate(backend_ctx->context, n_blocks * sizeof(cl_half));
                            backend_ctx->prealloc_moe_sa.allocate(backend_ctx->context, n_blocks * sizeof(cl_half));

                            const cl_uint n_kblocks = (cl_uint)(ne00 / 32);
                            unsigned short map_ratio_q5k = ne20 / ne11;
                            cl_kernel rq = backend_ctx->mul_mat_id.kernel_moe_reorder_quant_a_q8_1;
                            CL_CHECK(clSetKernelArg(rq, 0, sizeof(cl_mem),         &sub_buf_src1_pre));
                            CL_CHECK(clSetKernelArg(rq, 1, sizeof(cl_mem),         &buf_src2));
                            CL_CHECK(clSetKernelArg(rq, 2, sizeof(cl_mem),         &backend_ctx->prealloc_moe_qa.buffer));
                            CL_CHECK(clSetKernelArg(rq, 3, sizeof(cl_mem),         &backend_ctx->prealloc_moe_da.buffer));
                            CL_CHECK(clSetKernelArg(rq, 4, sizeof(cl_mem),         &backend_ctx->prealloc_moe_sa.buffer));
                            CL_CHECK(clSetKernelArg(rq, 5, sizeof(cl_mem),         &(backend_ctx->prealloc_total_tiles.buffer)));
                            CL_CHECK(clSetKernelArg(rq, 6, sizeof(cl_uint),        &ne00));
                            CL_CHECK(clSetKernelArg(rq, 7, sizeof(unsigned short), &map_ratio_q5k));
                            CL_CHECK(clSetKernelArg(rq, 8, sizeof(cl_uint),        &n_tile_size));
                            CL_CHECK(clSetKernelArg(rq, 9, sizeof(cl_uint),        &n_kblocks));
                            size_t rq_local[2]  = { 32, 1 };
                            size_t rq_global[2] = { (size_t)(((n_kblocks + 31) / 32) * 32), tok_slots };
                            backend_ctx->enqueue_ndrange_kernel(rq, 2, rq_global, rq_local, dst);

                            region.origin = offsetd;
                            region.size = ne0 * ne1 * ne2 * sizeof(float);
                            cl_mem dp_sub_buf_dst = clCreateSubBuffer(extrad->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                            CL_CHECK(status);
                            cl_image_format dp_ifd = {CL_R, CL_FLOAT};
                            cl_image_desc dp_idd = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>(ne0 * ne1 * ne2), 0,0,0,0,0,0,0, {dp_sub_buf_dst}};
                            cl_mem dp_buf_dst_image = clCreateImage(backend_ctx->context, CL_MEM_WRITE_ONLY, &dp_ifd, &dp_idd, NULL, &status);
                            CL_CHECK(status);

                            int ne00i = (int)ne00, ne01i = (int)ne01;
                            cl_kernel dk = backend_ctx->mul_mat_id.kernel_gemm_moe_q8_1_dp4a_q5k;
                            int aidx = 0;
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &extra0_q5_K->q_img));
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &extra0_q5_K->qh));
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &extra0_q5_K->scale));
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &extra0_q5_K->min));
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &buf_src2));
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &buf_src2_emap));
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &dp_buf_dst_image));
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &(backend_ctx->prealloc_total_tiles.buffer)));
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(int),    &ne00i));
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(int),    &ne01i));
                            const int moe_ragged_q5k = backend_ctx->moe_gemm_ragged ? 1 : 0;
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(int),    &moe_ragged_q5k));
                            const int has_min_q5k = 1;
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(int),    &has_min_q5k));

                            size_t dp_global[3] = { 64, (size_t)((ne01 + 63) / 64), (size_t)max_post_router_tile };
                            size_t dp_local[3]  = { 64, 1, 1 };
                            backend_ctx->enqueue_ndrange_kernel(dk, 3, dp_global, dp_local, dst);

                            clReleaseMemObject(sub_buf_src1_pre);
                            clReleaseMemObject(buf_src2);
                            clReleaseMemObject(buf_src2_emap);
                            clReleaseMemObject(dp_sub_buf_dst);
                            clReleaseMemObject(dp_buf_dst_image);
                            return;
                        }
                    }

                    // binary malu int8 GEMM (A850), same enable rule as the ldck bin kernel: dp4a not disabled by the env var
                    {
                        static const char * q5_k_moe_malu_env = getenv("GGML_OPENCL_Q5K_MOE_DP4A");
                        if (backend_ctx->has_integer_dot_product && (!q5_k_moe_malu_env || atoi(q5_k_moe_malu_env) != 0) &&
                                backend_ctx->mul_mat_id.kernel_gemm_moe_q5_k_q8_1_dp4a_malu_bin != nullptr) {
                            unsigned short malu_map_ratio = ne20 / ne11;
                            GGML_ASSERT(((malu_map_ratio == 1) || (malu_map_ratio == ne20)) && "Map ratio not supported\n");
                            ggml_cl_moe_gemm_malu_bin(backend_ctx, backend_ctx->mul_mat_id.kernel_gemm_moe_q5_k_q8_1_dp4a_malu_bin,
                                    { extra0_q5_K->q_img, extra0_q5_K->qh, extra0_q5_K->s, extra0_q5_K->d, extra0_q5_K->dm }, true,
                                    sub_buf_src1_pre, buf_src2, buf_src2_emap, extrad->data_device, offsetd, (size_t)ne0 * ne1 * ne2, dst,
                                    ne00, ne01, malu_map_ratio, max_post_router_tile, n_tile_size);
                            clReleaseMemObject(sub_buf_src1_pre);
                            clReleaseMemObject(buf_src2);
                            clReleaseMemObject(buf_src2_emap);
                            return;
                        }
                    }

                    // cl_qcom_kernel_cooperative_matrix GEMM (A850 only) takes precedence over the bin and Adreno clc kernels
                    {
                        static const char * q5_k_moe_coopmat_env = getenv("GGML_OPENCL_Q5K_MOE_COOPMAT");
                        if ((q5_k_moe_coopmat_env ? (atoi(q5_k_moe_coopmat_env) != 0) : true) &&
                                backend_ctx->mul_mat_id.kernel_gemm_moe_q5_k_f32_ns_coopmat != nullptr) {
                            unsigned short cp_map_ratio = ne20 / ne11;
                            GGML_ASSERT(((cp_map_ratio == 1) || (cp_map_ratio == ne20)) && "Map ratio not supported\n");
                            ggml_cl_moe_gemm_coopmat(backend_ctx, backend_ctx->mul_mat_id.kernel_gemm_moe_q5_k_f32_ns_coopmat,
                                    { extra0_q5_K->q_img, extra0_q5_K->qh, extra0_q5_K->s, extra0_q5_K->d, extra0_q5_K->dm },
                                    sub_buf_src1_pre, buf_src2, buf_src2_emap, extrad->data_device, offsetd, (size_t)ne0 * ne1 * ne2, dst,
                                    ne00, ne01, cp_map_ratio, max_post_router_tile, n_tile_size);
                            clReleaseMemObject(sub_buf_src1_pre);
                            clReleaseMemObject(buf_src2);
                            clReleaseMemObject(buf_src2_emap);
                            return;
                        }
                    }

                    // Create image for reordered src1
                    // Use pre-allocated placeholder
                    region.origin = 0;
                    region.size = ne00 * max_post_router_tile * n_tile_size * sizeof(float);
                    backend_ctx->prealloc_act_trans.allocate(backend_ctx->context, region.size);
                    buf_src1_reordered = clCreateSubBuffer(
                        backend_ctx->prealloc_act_trans.buffer,
                        0,
                        CL_BUFFER_CREATE_TYPE_REGION,
                        &region,
                        &status);
                    CL_CHECK(status);
                    cl_image_format image_format_buf_src1 = {CL_RGBA, CL_FLOAT};
                    cl_image_desc image_desc_buf_src1 = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>(ne00 * max_post_router_tile * n_tile_size / 4), 0,0,0,0,0,0,0, {buf_src1_reordered}};
                    image_src1_reordered = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &image_format_buf_src1, &image_desc_buf_src1, NULL, &status);
                    CL_CHECK(status);

                    unsigned short map_ratio = ne20 / ne11;
                    GGML_ASSERT(((map_ratio == 1) || (map_ratio == ne20)) && "Map ratio not supported\n");
                    CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 0, sizeof(cl_mem),        &sub_buf_src1_pre));
                    CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 1, sizeof(cl_mem),        &buf_src2));
                    CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 2, sizeof(cl_mem),        &buf_src1_reordered));
                    CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 3, sizeof(cl_mem),        &(backend_ctx->prealloc_total_tiles.buffer)));
                    CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 4, sizeof(unsigned int),  &ne00));
                    CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 5, sizeof(unsigned short),  &map_ratio));
                    CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 6, sizeof(unsigned int),  &n_tile_size));

                    size_t reorder_b_local_size[3] = {256, 1, 1};
                    size_t reorder_b_global_size[3] = {static_cast<size_t>(((ne00 / 4) + 255) / 256 * 256), static_cast<size_t>(max_post_router_tile * n_tile_size), 1};

                    // Dispatch reorder kernel
                    backend_ctx->enqueue_ndrange_kernel(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 3, reorder_b_global_size, reorder_b_local_size, dst);

                    // MoE kernel prepare
                    // Create sub buffer for dst
                    region.origin = offsetd;
                    region.size = ne0 * ne1 * ne2 * sizeof(float);
                    sub_buf_dst = clCreateSubBuffer(
                        extrad->data_device,
                        0,
                        CL_BUFFER_CREATE_TYPE_REGION,
                        &region,
                        &status);
                    CL_CHECK(status);
                    // Create image for dst
                    cl_image_format image_format_buf_dst = {CL_R, CL_FLOAT};
                    cl_image_desc image_desc_buf_dst = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>(ne0 * ne1 * ne2), 0,0,0,0,0,0,0, {sub_buf_dst}};
                    buf_dst_image = clCreateImage(backend_ctx->context, CL_MEM_WRITE_ONLY, &image_format_buf_dst, &image_desc_buf_dst, NULL, &status);
                    CL_CHECK(status);

                    // Set kernel args
                    int arg_idx = 0;
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q5_K->q_img));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q5_K->qh));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q5_K->s));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q5_K->d));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q5_K->dm));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &image_src1_reordered));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src2));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src2_emap));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_dst_image));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &(backend_ctx->prealloc_total_tiles.buffer)));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne00));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne01));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_uint),   &backend_ctx->adreno_use_moe_ragged));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_uint),   &backend_ctx->adreno_moe_ragged_skip_gran));

                    // set thread grid
                    global_size[1] = static_cast<size_t>((ne01 + 63) / 64);
                    global_size[2] = static_cast<size_t>(max_post_router_tile);
                    local_size[1] = 1;
                    local_size[2] = 1;

                    // Dispatch kernel
                    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_size, local_size, dst);

                    clReleaseMemObject(sub_buf_src1_pre);
                    clReleaseMemObject(buf_src1_reordered);
                    clReleaseMemObject(image_src1_reordered);
                    clReleaseMemObject(buf_src2);
                    clReleaseMemObject(buf_src2_emap);
                    clReleaseMemObject(sub_buf_dst);
                    clReleaseMemObject(buf_dst_image);
                }
                return;
            }
#endif //GGML_OPENCL_USE_ADRENO_KERNELS
        }
        case GGML_TYPE_Q6_K: {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
            if (use_adreno_moe_kernels(backend_ctx, src0)) {
                cl_int status;

                size_t local_size[3] = {64, 2, 1};
                size_t global_size[3] = {64, 2, 1};

                if (ggml_cl_moe_small_batch(backend_ctx, ne12, ne20, ne02, 16)) { // for gemv
                    kernel = backend_ctx->mul_mat_id.kernel_gemv_moe_q6_k_f32_ns;

                    cl_mem src1_sub_buffer, buf_src1_image, buf_src2;

                    // create a sub_buffer for src2
                    cl_buffer_region region;
                    buf_src2 = ggml_cl_moe_gemv_ids(backend_ctx, extra2->data_device, offset2,
                        (size_t)nb21 * (ne21 - 1) + ne20 * sizeof(int), &status);
                    CL_CHECK(status);

                    // set thread grid
                    global_size[0] = static_cast<size_t>(((ne01 + 63) / 64) * 64);
                    global_size[1] = 4;
                    global_size[2] = static_cast<size_t>(ne20 * ne12);
                    local_size[1] = 4;

                    // create a sub_buffer for src1
                    region.origin = offset1;
                    region.size = ne10 * ne11 * ne12 * sizeof(float);
                    src1_sub_buffer = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                    CL_CHECK(status);

                    // create image for src1
                    cl_image_format image_format_buf_src1 = {CL_RGBA, CL_FLOAT};
                    cl_image_desc image_desc_buf_src1 = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>(ne10 * ne11 * ne12 / 4), 0,0,0,0,0,0,0, {src1_sub_buffer}};
                    buf_src1_image = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &image_format_buf_src1, &image_desc_buf_src1, NULL, &status);
                    CL_CHECK(status);

                    // Set kernel args
                    int arg_idx = 0;
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q6_K->ql));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q6_K->qh));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q6_K->s));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q6_K->d));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src1_image));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src2));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extrad->data_device));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_ulong),  &offsetd));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne00));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne01));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne11));
                    const int ids_stride = (int)(nb21 / sizeof(int));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne20));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ids_stride));

                    // launch kernel
                    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_size, local_size, dst);

                    // deallocate sub buffers and images
                    CL_CHECK(clReleaseMemObject(src1_sub_buffer));
                    CL_CHECK(clReleaseMemObject(buf_src1_image));
                    CL_CHECK(clReleaseMemObject(buf_src2));

                } else { // for gemm
                    kernel = backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_f32_ns;
                    if (backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_f32_ns_bin) {
                        kernel = backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_f32_ns_bin;
                    }

                    // Reorder router if called from test-backend-ops or when new router is generated.
                    // Otherwise reuse the reordered result from previous mul_mat_id call.
                    if ((strstr(src0->name, "as") != NULL) || backend_ctx->toggle_reorder) {
                        moe_router_reoerder(backend, src2, ne20);
                        backend_ctx->toggle_reorder = false;
                    }

                    cl_mem sub_buf_src1_pre, sub_buf_dst, buf_dst_image;
                    cl_mem buf_src1_reordered = nullptr, image_src1_reordered = nullptr;
                    cl_mem buf_src2, buf_src2_emap;

                    // dp4a (int8) q6_K MoE prefill GEMM variant: fused reorder+q8_1
                    // quant + the int8 dp4a GEMM, in place of the f32 reorder +
                    // half-dot kernel. DEFAULT ON; opt out with GGML_OPENCL_Q6K_MOE
                    // _DP4A=0. Greedy byte-identical across the q4_K-MoE model sweep
                    // (Qwen3-30B/3.5-35B/3.6-35B-A3B, Granite-a800m); +6.6% Qwen3-30B.
                    // DEFAULT ON for X1E + X2E (X1 MoE dp4a win confirmed post-fa604e60e
                    // vec-acc, with q4_K MoE; dense dp4a stays X2-only). Env forces either way.
                    static const char * q6k_moe_dp4a_env = getenv("GGML_OPENCL_Q6K_MOE_DP4A");
                    // prebuilt q6_K dp4a GEMM (kernel library 0.0.14+), on by default
                    const bool          q6k_dp4a_bin = backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_q8_1_dp4a_bin != nullptr && ggml_cl_moe_qk_dp4a_bin_on("GGML_OPENCL_MOE_Q6K_DP4A_BIN", true);
                    // adreno_dp4a_moe() already folds in dp4a availability
                    // (ADRENO && has_integer_dot_product), so upstream's separate
                    // "dot prod has to be available" guard is redundant here. Its
                    // bin-kernel precedence rule is not, so it is ANDed in below.
                    const bool          use_q6k_dp4a = (q6k_moe_dp4a_env
                        ? (atoi(q6k_moe_dp4a_env) != 0)
                        : (backend_ctx->adreno_dp4a_moe() &&
                           // as for q4_K: the v2 or register-A coopmat GEMM outranks dp4a
                           !ggml_cl_moe_coopmat_fast(backend_ctx, backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_f32_ns_coopmat)))
                        // bin kernel takes precedence (from upstream), unless the prebuilt
                        // q6_K dp4a GEMM is selected
                        && (backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_f32_ns_bin == nullptr || q6k_dp4a_bin);
                    static const char * q6k_dispatch_log_env = getenv("GGML_OPENCL_MOE_DISPATCH_LOG");
                    if (q6k_dispatch_log_env && atoi(q6k_dispatch_log_env) != 0) {
                        static long long last_logged = -1;
                        const long long key = (long long)ne01 * 1000000 + (long long)(ne20 * ne21);
                        if (key != last_logged) {
                            last_logged = key;
                            GGML_LOG_INFO("ggml_opencl: mul_mat_id q6_K gemm ne01=%d routings=%d -> %s\n",
                                          (int)ne01, (int)(ne20 * ne21),
                                          use_q6k_dp4a ? (q6k_dp4a_bin ? "dp4a-bin" : "dp4a")
                                                       : (backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_f32_ns_bin ? "ila-bin" : "source-ns"));
                        }
                    }

                    cl_buffer_region region;
                    region.origin = 0;
                    region.size = sizeof(int) * max_post_router_tile * n_tile_size;
                    buf_src2 = clCreateSubBuffer(backend_ctx->prealloc_post_router.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                    CL_CHECK(status);

                    region.origin = 0;
                    region.size = sizeof(short) * max_post_router_tile;
                    buf_src2_emap = clCreateSubBuffer(backend_ctx->prealloc_emap.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                    CL_CHECK(status);

                    // Reorder activations
                    // create a sub_buffer for src1
                    region.origin = offset1;
                    region.size = ne10 * ne11 * ne12 * sizeof(float);
                    sub_buf_src1_pre = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                    CL_CHECK(status);

                    unsigned short map_ratio = ne20 / ne11;
                    GGML_ASSERT(((map_ratio == 1) || (map_ratio == ne20)) && "Map ratio not supported\n");

                    // binary malu int8 GEMM (A850), same enable rule as the ldck bin kernel: dp4a not disabled by the env var
                    {
                        static const char * q6_k_moe_malu_env = getenv("GGML_OPENCL_Q6K_MOE_DP4A");
                        if (backend_ctx->has_integer_dot_product && (!q6_k_moe_malu_env || atoi(q6_k_moe_malu_env) != 0) &&
                                backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_q8_1_dp4a_malu_bin != nullptr) {
                            unsigned short malu_map_ratio = ne20 / ne11;
                            GGML_ASSERT(((malu_map_ratio == 1) || (malu_map_ratio == ne20)) && "Map ratio not supported\n");
                            ggml_cl_moe_gemm_malu_bin(backend_ctx, backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_q8_1_dp4a_malu_bin,
                                    { extra0_q6_K->ql_img, extra0_q6_K->qh, extra0_q6_K->s, extra0_q6_K->d }, false,
                                    sub_buf_src1_pre, buf_src2, buf_src2_emap, extrad->data_device, offsetd, (size_t)ne0 * ne1 * ne2, dst,
                                    ne00, ne01, malu_map_ratio, max_post_router_tile, n_tile_size);
                            clReleaseMemObject(sub_buf_src1_pre);
                            clReleaseMemObject(buf_src2);
                            clReleaseMemObject(buf_src2_emap);
                            return;
                        }
                    }

                    // cl_qcom_kernel_cooperative_matrix GEMM (A850 only) takes precedence over the bin and Adreno clc kernels
                    {
                        static const char * q6_k_moe_coopmat_env = getenv("GGML_OPENCL_Q6K_MOE_COOPMAT");
                        if (!use_q6k_dp4a && (q6_k_moe_coopmat_env ? (atoi(q6_k_moe_coopmat_env) != 0) : true) &&
                                backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_f32_ns_coopmat != nullptr) {
                            unsigned short cp_map_ratio = ne20 / ne11;
                            GGML_ASSERT(((cp_map_ratio == 1) || (cp_map_ratio == ne20)) && "Map ratio not supported\n");
                            ggml_cl_moe_gemm_coopmat(backend_ctx, backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_f32_ns_coopmat,
                                    { extra0_q6_K->ql_img, extra0_q6_K->qh, extra0_q6_K->s, extra0_q6_K->d },
                                    sub_buf_src1_pre, buf_src2, buf_src2_emap, extrad->data_device, offsetd, (size_t)ne0 * ne1 * ne2, dst,
                                    ne00, ne01, cp_map_ratio, max_post_router_tile, n_tile_size);
                            clReleaseMemObject(sub_buf_src1_pre);
                            clReleaseMemObject(buf_src2);
                            clReleaseMemObject(buf_src2_emap);
                            return;
                        }
                    }

                    if (!use_q6k_dp4a) {
                        // Create image for reordered src1
                        region.origin = 0;
                        region.size = ne00 * max_post_router_tile * n_tile_size * sizeof(float);
                        backend_ctx->prealloc_act_trans.allocate(backend_ctx->context, region.size);
                        buf_src1_reordered = clCreateSubBuffer(
                            backend_ctx->prealloc_act_trans.buffer,
                            0,
                            CL_BUFFER_CREATE_TYPE_REGION,
                            &region,
                            &status);
                        CL_CHECK(status);
                        cl_image_format image_format_buf_src1 = {CL_RGBA, CL_FLOAT};
                        cl_image_desc image_desc_buf_src1 = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>(ne00 * max_post_router_tile * n_tile_size / 4), 0,0,0,0,0,0,0, {buf_src1_reordered}};
                        if (backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_f32_ns_bin) {
                            // bin kernel uses slightly different image format
                            image_format_buf_src1 = {CL_R, CL_FLOAT};
                            image_desc_buf_src1.image_width = static_cast<size_t>(ne00 * max_post_router_tile * n_tile_size);
                        }
                        image_src1_reordered = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &image_format_buf_src1, &image_desc_buf_src1, NULL, &status);
                        CL_CHECK(status);

                        CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 0, sizeof(cl_mem),        &sub_buf_src1_pre));
                        CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 1, sizeof(cl_mem),        &buf_src2));
                        CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 2, sizeof(cl_mem),        &buf_src1_reordered));
                        CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 3, sizeof(cl_mem),        &(backend_ctx->prealloc_total_tiles.buffer)));
                        CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 4, sizeof(unsigned int),  &ne00));
                        CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 5, sizeof(unsigned short),  &map_ratio));
                        CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 6, sizeof(unsigned int),  &n_tile_size));

                        size_t reorder_b_local_size[3] = {256, 1, 1};
                        size_t reorder_b_global_size[3] = {static_cast<size_t>(((ne00 / 4) + 255) / 256 * 256), static_cast<size_t>(max_post_router_tile * n_tile_size), 1};

                        // Dispatch reorder kernel
                        backend_ctx->enqueue_ndrange_kernel(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 3, reorder_b_global_size, reorder_b_local_size, dst);
                    }

                    // MoE kernel prepare
                    // Create sub buffer for dst
                    region.origin = offsetd;
                    region.size = ne0 * ne1 * ne2 * sizeof(float);
                    sub_buf_dst = clCreateSubBuffer(
                        extrad->data_device,
                        0,
                        CL_BUFFER_CREATE_TYPE_REGION,
                        &region,
                        &status);
                    CL_CHECK(status);
                    // Create image for dst
                    cl_image_format image_format_buf_dst = {CL_R, CL_FLOAT};
                    cl_image_desc image_desc_buf_dst = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>(ne0 * ne1 * ne2), 0,0,0,0,0,0,0, {sub_buf_dst}};
                    buf_dst_image = clCreateImage(backend_ctx->context, CL_MEM_WRITE_ONLY, &image_format_buf_dst, &image_desc_buf_dst, NULL, &status);
                    CL_CHECK(status);

                    if (use_q6k_dp4a) {
                        const size_t tok_slots = (size_t)max_post_router_tile * n_tile_size;
                        const size_t n_blocks  = tok_slots * (ne00 / 32);
                        backend_ctx->prealloc_moe_qa.allocate(backend_ctx->context, tok_slots * ne00 * sizeof(cl_char));
                        backend_ctx->prealloc_moe_da.allocate(backend_ctx->context, n_blocks * sizeof(cl_half));
                        backend_ctx->prealloc_moe_sa.allocate(backend_ctx->context, n_blocks * sizeof(cl_half));

                        // fused reorder + q8_1 quant from the original activations
                        const cl_uint n_kblocks = (cl_uint)(ne00 / 32);
                        cl_kernel rq = backend_ctx->mul_mat_id.kernel_moe_reorder_quant_a_q8_1;
                        CL_CHECK(clSetKernelArg(rq, 0, sizeof(cl_mem),         &sub_buf_src1_pre));
                        CL_CHECK(clSetKernelArg(rq, 1, sizeof(cl_mem),         &buf_src2));
                        CL_CHECK(clSetKernelArg(rq, 2, sizeof(cl_mem),         &backend_ctx->prealloc_moe_qa.buffer));
                        CL_CHECK(clSetKernelArg(rq, 3, sizeof(cl_mem),         &backend_ctx->prealloc_moe_da.buffer));
                        CL_CHECK(clSetKernelArg(rq, 4, sizeof(cl_mem),         &backend_ctx->prealloc_moe_sa.buffer));
                        CL_CHECK(clSetKernelArg(rq, 5, sizeof(cl_mem),         &(backend_ctx->prealloc_total_tiles.buffer)));
                        CL_CHECK(clSetKernelArg(rq, 6, sizeof(cl_uint),        &ne00));
                        CL_CHECK(clSetKernelArg(rq, 7, sizeof(unsigned short), &map_ratio));
                        CL_CHECK(clSetKernelArg(rq, 8, sizeof(cl_uint),        &n_tile_size));
                        CL_CHECK(clSetKernelArg(rq, 9, sizeof(cl_uint),        &n_kblocks));
                        size_t rq_local[2]  = { 32, 1 };
                        size_t rq_global[2] = { (size_t)(((n_kblocks + 31) / 32) * 32), tok_slots };
                        backend_ctx->enqueue_ndrange_kernel(rq, 2, rq_global, rq_local, dst);

                        cl_kernel dk = backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_q8_1_dp4a;
                        if (q6k_dp4a_bin) {
                            dk = backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_q8_1_dp4a_bin;
                        }

                        int qi = 0;
                        CL_CHECK(clSetKernelArg(dk, qi++, sizeof(cl_mem), &extra0_q6_K->ql_img));
                        CL_CHECK(clSetKernelArg(dk, qi++, sizeof(cl_mem), &extra0_q6_K->qh));
                        CL_CHECK(clSetKernelArg(dk, qi++, sizeof(cl_mem), &extra0_q6_K->s));
                        CL_CHECK(clSetKernelArg(dk, qi++, sizeof(cl_mem), &extra0_q6_K->d));
                        CL_CHECK(clSetKernelArg(dk, qi++, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
                        CL_CHECK(clSetKernelArg(dk, qi++, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
                        CL_CHECK(clSetKernelArg(dk, qi++, sizeof(cl_mem), &buf_src2));
                        CL_CHECK(clSetKernelArg(dk, qi++, sizeof(cl_mem), &buf_src2_emap));
                        CL_CHECK(clSetKernelArg(dk, qi++, sizeof(cl_mem), &buf_dst_image));
                        CL_CHECK(clSetKernelArg(dk, qi++, sizeof(cl_mem), &(backend_ctx->prealloc_total_tiles.buffer)));
                        CL_CHECK(clSetKernelArg(dk, qi++, sizeof(int),    &ne00));
                        CL_CHECK(clSetKernelArg(dk, qi++, sizeof(int),    &ne01));
                        // ragged tiles (skip padded tokens); byte-identical, default on.
                        const int moe_ragged_q6 = backend_ctx->moe_gemm_ragged ? 1 : 0;
                        CL_CHECK(clSetKernelArg(dk, qi++, sizeof(int),    &moe_ragged_q6));

                        size_t dp_global[3] = { 64, (size_t)((ne01 + 63) / 64), (size_t)max_post_router_tile };
                        size_t dp_local[3]  = { 64, 1, 1 };
                        backend_ctx->enqueue_ndrange_kernel(dk, 3, dp_global, dp_local, dst);

                        clReleaseMemObject(sub_buf_src1_pre);
                        clReleaseMemObject(buf_src2);
                        clReleaseMemObject(buf_src2_emap);
                        clReleaseMemObject(sub_buf_dst);
                        clReleaseMemObject(buf_dst_image);
                        return;
                    }

                    // Set kernel args
                    int arg_idx = 0;
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q6_K->ql_img));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q6_K->qh));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q6_K->s));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_q6_K->d));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &image_src1_reordered));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src2));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src2_emap));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_dst_image));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &(backend_ctx->prealloc_total_tiles.buffer)));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne00));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne01));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_uint),   &backend_ctx->adreno_use_moe_ragged));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_uint),   &backend_ctx->adreno_moe_ragged_skip_gran));

                    // set thread grid
                    global_size[1] = static_cast<size_t>((ne01 + 63) / 64);
                    global_size[2] = static_cast<size_t>(max_post_router_tile);
                    local_size[1] = 1;
                    local_size[2] = 1;

                    // Dispatch kernel
                    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_size, local_size, dst);

                    clReleaseMemObject(sub_buf_src1_pre);
                    clReleaseMemObject(buf_src1_reordered);
                    clReleaseMemObject(image_src1_reordered);
                    clReleaseMemObject(buf_src2);
                    clReleaseMemObject(buf_src2_emap);
                    clReleaseMemObject(sub_buf_dst);
                    clReleaseMemObject(buf_dst_image);
                }
                return;
            }
#endif //GGML_OPENCL_USE_ADRENO_KERNELS
        }
        case GGML_TYPE_MXFP4: {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
            if (use_adreno_moe_kernels(backend_ctx, src0)) {
                cl_int status;

                size_t local_size[3] = {64, 2, 1};
                size_t global_size[3] = {64, 2, 1};

                if (ggml_cl_moe_small_batch(backend_ctx, ne12, ne20, ne02, 16)) { // for gemv
                    kernel = backend_ctx->mul_mat_id.kernel_gemv_moe_mxfp4_f32_ns;

                    // Weight-as-texture MoE decode GEMV (see q4_K _wimg). Byte-identical.
                    // DEFAULT OFF (opt-in via GGML_OPENCL_MOE_DECODE_WIMG=1): unlike q4_K
                    // plain (a +5.5% win), mxfp4 plain is perf-NEUTRAL on Qwen3.5-35B
                    // (the heavy mxfp4->fp16 dequant makes the GEMV ALU-bound, so the
                    // texture weight-BW lane has nothing to give). Kept for A/B.
                    static const char * moe_decode_wimg_env = getenv("GGML_OPENCL_MOE_DECODE_WIMG");
                    const bool use_moe_decode_wimg = (moe_decode_wimg_env && (atoi(moe_decode_wimg_env) != 0))
                        && backend_ctx->mul_mat_id.kernel_gemv_moe_mxfp4_f32_ns_wimg != nullptr
                        && extra0_mxfp4->q_img != nullptr;
                    if (use_moe_decode_wimg) {
                        kernel = backend_ctx->mul_mat_id.kernel_gemv_moe_mxfp4_f32_ns_wimg;
                    }

                    cl_mem src1_sub_buffer, buf_src1_image, buf_src2;

                    // create a sub_buffer for src2
                    cl_buffer_region region;
                    buf_src2 = ggml_cl_moe_gemv_ids(backend_ctx, extra2->data_device, offset2,
                        (size_t)nb21 * (ne21 - 1) + ne20 * sizeof(int), &status);
                    CL_CHECK(status);

                    // set thread grid
                    global_size[0] = static_cast<size_t>(((ne01 + 63) / 64) * 64);
                    global_size[1] = 4;
                    global_size[2] = static_cast<size_t>(ne20 * ne12);
                    local_size[1] = 4;

                    // create a sub_buffer for src1
                    region.origin = offset1;
                    region.size = ne10 * ne11 * ne12 * sizeof(float);
                    src1_sub_buffer = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                    CL_CHECK(status);

                    // create image for src1
                    cl_image_format image_format_buf_src1 = {CL_RGBA, CL_FLOAT};
                    cl_image_desc image_desc_buf_src1 = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>(ne10 * ne11 * ne12 / 4), 0,0,0,0,0,0,0, {src1_sub_buffer}};
                    buf_src1_image = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &image_format_buf_src1, &image_desc_buf_src1, NULL, &status);
                    CL_CHECK(status);

                    // Set kernel args
                    int arg_idx = 0;
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    use_moe_decode_wimg ? &extra0_mxfp4->q_img : &extra0_mxfp4->q));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_mxfp4->e));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src1_image));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src2));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extrad->data_device));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_ulong),  &offsetd));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne00));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne01));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne11));
                    const int ids_stride = (int)(nb21 / sizeof(int));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne20));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ids_stride));

                    // launch kernel
                    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_size, local_size, dst);

                    // deallocate sub buffers and images
                    CL_CHECK(clReleaseMemObject(src1_sub_buffer));
                    CL_CHECK(clReleaseMemObject(buf_src1_image));
                    CL_CHECK(clReleaseMemObject(buf_src2));

                } else { // for gemm
                    kernel = backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_f32_ns;
                    if (backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_f32_ns_bin) {
                        kernel = backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_f32_ns_bin;
                    }

                    // Reorder router if called from test-backend-ops or when new router is generated.
                    // Otherwise reuse the reordered result from previous mul_mat_id call.
                    if ((strstr(src0->name, "as") != NULL) || backend_ctx->toggle_reorder) {
                        moe_router_reoerder(backend, src2, ne20);
                        backend_ctx->toggle_reorder = false;
                    }

                    cl_mem sub_buf_src1_pre, sub_buf_dst, buf_dst_image;
                    cl_mem buf_src1_reordered = nullptr, image_src1_reordered = nullptr;
                    cl_mem buf_src2, buf_src2_emap;

                    // dp4a (int8) prefill GEMM variant: fused reorder + q8_1 quant of
                    // activations, then the int8 dp4a inner-loop GEMM, in place of the
                    // f32 reorder + half-dot kernel. mxfp4 values *2 are exact int8
                    // (no min term). Validated PPL-neutral + ~45% prefill on gpt-oss-20b.
                    // DEFAULT ON only on Adreno X2E (mirror q4_K dp4a, whose X1 MoE
                    // prefill regressed -14%; X1 stays opt-in). When the mxfp4 MoE bin
                    // (ILA) kernel is loaded, default dp4a off to let it win; env forces.
                    static const char * mxfp4_moe_dp4a_env = getenv("GGML_OPENCL_MXFP4_MOE_DP4A");
                    // The ldck dp4a bin kernel (X1, kernel library 0.0.15+) ranks with the
                    // plain bin kernels (X2/A8x); the library never serves both to one
                    // device. It replaces the source dp4a GEMM, on its own transposed
                    // activation layout. GGML_OPENCL_MOE_MXFP4_LDCK_BIN=0 keeps the source GEMM.
                    static const char * mxfp4_ldck_env = getenv("GGML_OPENCL_MOE_MXFP4_LDCK_BIN");
                    const bool use_moe_dp4a_ldck = backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_q8_1_dp4a_ldck_bin != nullptr &&
                        backend_ctx->mul_mat_id.kernel_transpose_activation_q8 != nullptr &&
                        backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_q8_1_dp4a_bin == nullptr &&
                        backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_f32_ns_bin == nullptr &&
                        (!mxfp4_moe_dp4a_env || atoi(mxfp4_moe_dp4a_env) != 0) &&
                        (!mxfp4_ldck_env || atoi(mxfp4_ldck_env) != 0);
                    const bool use_moe_dp4a = use_moe_dp4a_ldck || (mxfp4_moe_dp4a_env
                        ? (atoi(mxfp4_moe_dp4a_env) != 0)
                        : (backend_ctx->adreno_dp4a_moe()
                           // the coopmat GEMM (Adreno 850) outranks the dp4a one: gpt-oss-20b pp512 +43%, PPL nearer the CPU
                           && backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_f32_ns_coopmat == nullptr
                           // the dp4a bin kernel outranks the plain ILA bin kernel
                           && (backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_q8_1_dp4a_bin != nullptr ||
                               backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_f32_ns_bin == nullptr)));

                    // GGML_OPENCL_MOE_DISPATCH_LOG=1 names the kernel that fired, once per
                    // distinct (rows, routings).
                    static const char * mxfp4_dispatch_log_env = getenv("GGML_OPENCL_MOE_DISPATCH_LOG");
                    if (mxfp4_dispatch_log_env && atoi(mxfp4_dispatch_log_env) != 0) {
                        static long long last_logged = -1;
                        const long long key = (long long)ne01 * 1000000 + (long long)(ne20 * ne21);
                        if (key != last_logged) {
                            last_logged = key;
                            GGML_LOG_INFO("ggml_opencl: mul_mat_id mxfp4 gemm ne01=%d routings=%d -> %s\n",
                                          (int)ne01, (int)(ne20 * ne21),
                                          use_moe_dp4a ? (backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_q8_1_dp4a_bin ? "dp4a-bin" : use_moe_dp4a_ldck ? "dp4a-ldck-bin" : "dp4a")
                                                       : (backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_f32_ns_bin ? "ila-bin" : "source-ns"));
                        }
                    }

                    // Priority on A850: coopmat (fp16) > bin kernel > Adreno clc. The dp4a path is chosen by GGML_OPENCL_MXFP4_MOE_DP4A and has its own priority.
                    static const char * mxfp4_moe_coopmat_env = getenv("GGML_OPENCL_MXFP4_MOE_COOPMAT");
                    const bool use_moe_coopmat = !use_moe_dp4a &&
                                                 (mxfp4_moe_coopmat_env ? (atoi(mxfp4_moe_coopmat_env) != 0) : true) &&
                                                 backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_f32_ns_coopmat != nullptr;
                    // register-A / packed-B variant, GGML_OPENCL_MXFP4_MOE_COOPMAT_RP=0 keeps the original
                    static const char * mxfp4_moe_coopmat_rp_env = getenv("GGML_OPENCL_MXFP4_MOE_COOPMAT_RP");
                    const bool use_moe_coopmat_rp = use_moe_coopmat &&
                                                    (mxfp4_moe_coopmat_rp_env ? (atoi(mxfp4_moe_coopmat_rp_env) != 0) : true) &&
                                                    backend_ctx->mul_mat.kernel_gemm_moe_mxfp4_f32_ns_coopmat_rp != nullptr &&
                                                    backend_ctx->mul_mat_id.kernel_moe_reorder_b_f16_packed != nullptr;
                    if (use_moe_coopmat) {
                        kernel = use_moe_coopmat_rp ? backend_ctx->mul_mat.kernel_gemm_moe_mxfp4_f32_ns_coopmat_rp
                                                    : backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_f32_ns_coopmat;
                    }

                    cl_buffer_region region;
                    region.origin = 0;
                    region.size = sizeof(int) * max_post_router_tile * n_tile_size;
                    GGML_ASSERT(backend_ctx->prealloc_post_router.buffer);
                    buf_src2 = clCreateSubBuffer(backend_ctx->prealloc_post_router.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                    CL_CHECK(status);

                    region.origin = 0;
                    region.size = sizeof(short) * max_post_router_tile;
                    buf_src2_emap = clCreateSubBuffer(backend_ctx->prealloc_emap.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                    CL_CHECK(status);

                    // Reorder activations
                    // create a sub_buffer for src1
                    region.origin = offset1;
                    region.size = ne10 * ne11 * ne12 * sizeof(float);
                    sub_buf_src1_pre = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
                    CL_CHECK(status);

                    unsigned short map_ratio = ne20 / ne11;
                    GGML_ASSERT(((map_ratio == 1) || (map_ratio == ne20)) && "Map ratio not supported\n");

                    // binary malu int8 GEMM (A850), same enable rule as the ldck bin kernel: dp4a not disabled by the env var
                    {
                        static const char * mxfp4_moe_malu_env = getenv("GGML_OPENCL_MXFP4_MOE_DP4A");
                        if (backend_ctx->has_integer_dot_product && (!mxfp4_moe_malu_env || atoi(mxfp4_moe_malu_env) != 0) &&
                                backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_q8_1_dp4a_malu_bin != nullptr) {
                            unsigned short malu_map_ratio = ne20 / ne11;
                            GGML_ASSERT(((malu_map_ratio == 1) || (malu_map_ratio == ne20)) && "Map ratio not supported\n");
                            ggml_cl_moe_gemm_malu_bin(backend_ctx, backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_q8_1_dp4a_malu_bin,
                                    { extra0_mxfp4->q_img, extra0_mxfp4->e }, false,
                                    sub_buf_src1_pre, buf_src2, buf_src2_emap, extrad->data_device, offsetd, (size_t)ne0 * ne1 * ne2, dst,
                                    ne00, ne01, malu_map_ratio, max_post_router_tile, n_tile_size);
                            clReleaseMemObject(sub_buf_src1_pre);
                            clReleaseMemObject(buf_src2);
                            clReleaseMemObject(buf_src2_emap);
                            return;
                        }
                    }

                    if (use_moe_coopmat) {
                        // f16 reordered activations, read by the coopmat kernel as a buffer
                        region.origin = 0;
                        region.size = ne00 * max_post_router_tile * n_tile_size * sizeof(cl_half);
                        backend_ctx->prealloc_act_trans.allocate(backend_ctx->context, region.size);
                        buf_src1_reordered = clCreateSubBuffer(
                            backend_ctx->prealloc_act_trans.buffer,
                            0,
                            CL_BUFFER_CREATE_TYPE_REGION,
                            &region,
                            &status);
                        CL_CHECK(status);

                        cl_kernel rk = use_moe_coopmat_rp ? backend_ctx->mul_mat_id.kernel_moe_reorder_b_f16_packed : backend_ctx->mul_mat_id.kernel_moe_reorder_b_f16;
                        CL_CHECK(clSetKernelArg(rk, 0, sizeof(cl_mem),         &sub_buf_src1_pre));
                        CL_CHECK(clSetKernelArg(rk, 1, sizeof(cl_mem),         &buf_src2));
                        CL_CHECK(clSetKernelArg(rk, 2, sizeof(cl_mem),         &buf_src1_reordered));
                        CL_CHECK(clSetKernelArg(rk, 3, sizeof(cl_mem),         &(backend_ctx->prealloc_total_tiles.buffer)));
                        CL_CHECK(clSetKernelArg(rk, 4, sizeof(unsigned int),   &ne00));
                        CL_CHECK(clSetKernelArg(rk, 5, sizeof(unsigned short), &map_ratio));
                        CL_CHECK(clSetKernelArg(rk, 6, sizeof(unsigned int),   &n_tile_size));

                        size_t rk_local_size[3]  = {256, 1, 1};
                        size_t rk_global_size[3] = {static_cast<size_t>(((ne00 / 8) + 255) / 256 * 256), static_cast<size_t>(max_post_router_tile * n_tile_size), 1};
                        backend_ctx->enqueue_ndrange_kernel(rk, 3, rk_global_size, rk_local_size, dst);
                    } else if (!use_moe_dp4a) {
                        // Create image for reordered src1
                        // Use pre-allocated placeholder
                        region.origin = 0;
                        region.size = ne00 * max_post_router_tile * n_tile_size * sizeof(float);
                        backend_ctx->prealloc_act_trans.allocate(backend_ctx->context, region.size);
                        buf_src1_reordered = clCreateSubBuffer(
                            backend_ctx->prealloc_act_trans.buffer,
                            0,
                            CL_BUFFER_CREATE_TYPE_REGION,
                            &region,
                            &status);
                        CL_CHECK(status);
                        cl_image_format image_format_buf_src1;
                        cl_image_desc image_desc_buf_src1;
                        image_format_buf_src1 = {CL_RGBA, CL_FLOAT};
                        image_desc_buf_src1 = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>(ne00 * max_post_router_tile * n_tile_size / 4), 0,0,0,0,0,0,0, {buf_src1_reordered}};
                        if (backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_f32_ns_bin) {
                            // bin kernel uses slightly different image format
                            image_format_buf_src1 = {CL_R, CL_FLOAT};
                            image_desc_buf_src1.image_width = static_cast<size_t>(ne00 * max_post_router_tile * n_tile_size);
                        }
                        image_src1_reordered = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &image_format_buf_src1, &image_desc_buf_src1, NULL, &status);
                        CL_CHECK(status);

                        CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 0, sizeof(cl_mem),        &sub_buf_src1_pre));
                        CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 1, sizeof(cl_mem),        &buf_src2));
                        CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 2, sizeof(cl_mem),        &buf_src1_reordered));
                        CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 3, sizeof(cl_mem),        &(backend_ctx->prealloc_total_tiles.buffer)));
                        CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 4, sizeof(unsigned int),  &ne00));
                        CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 5, sizeof(unsigned short), &map_ratio));
                        CL_CHECK(clSetKernelArg(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 6, sizeof(unsigned int),  &n_tile_size));

                        size_t reorder_b_local_size[3] = {256, 1, 1};
                        size_t reorder_b_global_size[3] = {static_cast<size_t>(((ne00 / 4) + 255) / 256 * 256), static_cast<size_t>(max_post_router_tile * n_tile_size), 1};

                        // Dispatch reorder kernel
                        backend_ctx->enqueue_ndrange_kernel(backend_ctx->mul_mat_id.kernel_moe_reorder_b, 3, reorder_b_global_size, reorder_b_local_size, dst);
                    }

                    // MoE kernel prepare
                    // Create sub buffer for dst
                    region.origin = offsetd;
                    region.size = ne0 * ne1 * ne2 * sizeof(float);
                    sub_buf_dst = clCreateSubBuffer(
                        extrad->data_device,
                        0,
                        CL_BUFFER_CREATE_TYPE_REGION,
                        &region,
                        &status);
                    CL_CHECK(status);
                    // Create image for dst
                    cl_image_format image_format_buf_dst = {CL_R, CL_FLOAT};
                    cl_image_desc image_desc_buf_dst = {CL_MEM_OBJECT_IMAGE1D_BUFFER, static_cast<size_t>(ne0 * ne1 * ne2), 0,0,0,0,0,0,0, {sub_buf_dst}};
                    buf_dst_image = clCreateImage(backend_ctx->context, CL_MEM_WRITE_ONLY, &image_format_buf_dst, &image_desc_buf_dst, NULL, &status);
                    CL_CHECK(status);

                    if (use_moe_dp4a) {
                        const size_t tok_slots = (size_t)max_post_router_tile * n_tile_size;
                        const size_t n_blocks  = tok_slots * (ne00 / 32);
                        backend_ctx->prealloc_moe_qa.allocate(backend_ctx->context, tok_slots * ne00 * sizeof(cl_char));
                        backend_ctx->prealloc_moe_da.allocate(backend_ctx->context, n_blocks * sizeof(cl_half));
                        backend_ctx->prealloc_moe_sa.allocate(backend_ctx->context, n_blocks * sizeof(cl_half));
                        if (use_moe_dp4a_ldck) {
                            backend_ctx->prealloc_moe_qa_trans.allocate(backend_ctx->context, tok_slots * ne00 * sizeof(cl_char));
                            backend_ctx->prealloc_moe_da_trans.allocate(backend_ctx->context, n_blocks * sizeof(cl_float));
                            // matches max_constant_size of src1_a_cm in the ldck kernel
                            backend_ctx->prealloc_moe_qda_on_chip.allocate(backend_ctx->context, 2304);
                        }

                        // fused reorder + q8_1 quant straight from the original
                        // activations (no intermediate f32 reorder buffer). mxfp4 has no
                        // min term so the GEMM ignores sa, but reorder_quant still writes it.
                        const cl_uint n_kblocks = (cl_uint)(ne00 / 32);
                        cl_kernel rq = backend_ctx->mul_mat_id.kernel_moe_reorder_quant_a_q8_1;
                        CL_CHECK(clSetKernelArg(rq, 0, sizeof(cl_mem),         &sub_buf_src1_pre));
                        CL_CHECK(clSetKernelArg(rq, 1, sizeof(cl_mem),         &buf_src2));
                        CL_CHECK(clSetKernelArg(rq, 2, sizeof(cl_mem),         &backend_ctx->prealloc_moe_qa.buffer));
                        CL_CHECK(clSetKernelArg(rq, 3, sizeof(cl_mem),         &backend_ctx->prealloc_moe_da.buffer));
                        CL_CHECK(clSetKernelArg(rq, 4, sizeof(cl_mem),         &backend_ctx->prealloc_moe_sa.buffer));
                        CL_CHECK(clSetKernelArg(rq, 5, sizeof(cl_mem),         &(backend_ctx->prealloc_total_tiles.buffer)));
                        CL_CHECK(clSetKernelArg(rq, 6, sizeof(cl_uint),        &ne00));
                        CL_CHECK(clSetKernelArg(rq, 7, sizeof(unsigned short), &map_ratio));
                        CL_CHECK(clSetKernelArg(rq, 8, sizeof(cl_uint),        &n_tile_size));
                        CL_CHECK(clSetKernelArg(rq, 9, sizeof(cl_uint),        &n_kblocks));
                        size_t rq_local[2]  = { 32, 1 };
                        size_t rq_global[2] = { (size_t)(((n_kblocks + 31) / 32) * 32), tok_slots };
                        backend_ctx->enqueue_ndrange_kernel(rq, 2, rq_global, rq_local, dst);

                        // dp4a GEMM
                        cl_kernel dk = backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_q8_1_dp4a;
                        if (backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_q8_1_dp4a_bin) {
                            dk = backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_q8_1_dp4a_bin;
                        } else if (use_moe_dp4a_ldck) {
                            dk = backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_q8_1_dp4a_ldck_bin;

                            // per-tile transpose of qa/da for the ldck kernel
                            cl_kernel tk = backend_ctx->mul_mat_id.kernel_transpose_activation_q8;
                            CL_CHECK(clSetKernelArg(tk, 0, sizeof(cl_mem),  &backend_ctx->prealloc_moe_qa.buffer));
                            CL_CHECK(clSetKernelArg(tk, 1, sizeof(cl_mem),  &backend_ctx->prealloc_moe_qa_trans.buffer));
                            CL_CHECK(clSetKernelArg(tk, 2, sizeof(cl_mem),  &backend_ctx->prealloc_moe_da.buffer));
                            CL_CHECK(clSetKernelArg(tk, 3, sizeof(cl_mem),  &backend_ctx->prealloc_moe_da_trans.buffer));
                            CL_CHECK(clSetKernelArg(tk, 4, sizeof(cl_mem),  &(backend_ctx->prealloc_total_tiles.buffer)));
                            CL_CHECK(clSetKernelArg(tk, 5, sizeof(cl_uint), &ne00));
                            size_t tk_local[3]  = { 32, 8, 1 };
                            size_t tk_global[3] = { 32, (size_t)(ne00 / 4), (size_t)max_post_router_tile };
                            backend_ctx->enqueue_ndrange_kernel(tk, 3, tk_global, tk_local, dst);
                        }

                        int aidx = 0;
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &extra0_mxfp4->q_img));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &extra0_mxfp4->e));
                        if (use_moe_dp4a_ldck) {
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa_trans.buffer));
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &backend_ctx->prealloc_moe_da_trans.buffer));
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &backend_ctx->prealloc_moe_qda_on_chip.buffer));
                        } else {
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
                            CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
                        }
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &buf_src2));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &buf_src2_emap));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &buf_dst_image));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(cl_mem), &(backend_ctx->prealloc_total_tiles.buffer)));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(int),    &ne00));
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(int),    &ne01));
                        // ragged tiles: compute only real tokens per tile (skip the
                        // ~50% per-expert padding at the ub=512 prefill floor).
                        // Default on, opt-out GGML_OPENCL_MOE_RAGGED=0.
                        const int moe_ragged = backend_ctx->moe_gemm_ragged ? 1 : 0;
                        CL_CHECK(clSetKernelArg(dk, aidx++, sizeof(int),    &moe_ragged));

                        size_t dp_global[3] = { 64, (size_t)((ne01 + 63) / 64), (size_t)max_post_router_tile };
                        size_t dp_local[3]  = { 64, 1, 1 };
                        backend_ctx->enqueue_ndrange_kernel(dk, 3, dp_global, dp_local, dst);

                        clReleaseMemObject(sub_buf_src1_pre);
                        clReleaseMemObject(buf_src2);
                        clReleaseMemObject(buf_src2_emap);
                        clReleaseMemObject(sub_buf_dst);
                        clReleaseMemObject(buf_dst_image);
                        return;
                    }

                    // Set kernel args
                    int arg_idx = 0;
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_mxfp4->q_img));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &extra0_mxfp4->e));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    use_moe_coopmat ? &buf_src1_reordered : &image_src1_reordered));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src2));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_src2_emap));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &buf_dst_image));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_mem),    &(backend_ctx->prealloc_total_tiles.buffer)));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne00));
                    CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(int),       &ne01));
                    // prebuilt bin kernels take the ragged args only from kernel-lib
                    // 0.0.7 on; probe the selected kernel's signature (source kernels
                    // always have them)
                    if (!backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_f32_ns_bin || cl_kernel_has_arg(kernel, arg_idx + 1)) {
                        CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_uint),   &backend_ctx->adreno_use_moe_ragged));
                        CL_CHECK(clSetKernelArg(kernel, arg_idx++, sizeof(cl_uint),   &backend_ctx->adreno_moe_ragged_skip_gran));
                    }

                    // set thread grid
                    global_size[1] = static_cast<size_t>((ne01 + 63) / 64);
                    global_size[2] = static_cast<size_t>(max_post_router_tile);
                    local_size[1] = 1;
                    local_size[2] = 1;

                    // Dispatch kernel
                    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_size, local_size, dst);

                    clReleaseMemObject(sub_buf_src1_pre);
                    clReleaseMemObject(buf_src1_reordered);
                    if (image_src1_reordered) {
                        clReleaseMemObject(image_src1_reordered);
                    }
                    clReleaseMemObject(buf_src2);
                    clReleaseMemObject(buf_src2_emap);
                    clReleaseMemObject(sub_buf_dst);
                    clReleaseMemObject(buf_dst_image);
                }
                return;
            } // fallback to generic MoE mxfp4 kernel
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

#ifdef GGML_OPENCL_SOA_Q
            kernel = backend_ctx->mul_mat_id.kernel_mul_mv_id_mxfp4_f32_flat;

            cl_mem q;
            if (backend_ctx->gpu_family == INTEL) {
                sgs  = 16;
                nsg  = 2;
                ndst = 2;

                q = extra0_mxfp4->q;
            } else if (backend_ctx->gpu_family == ADRENO) {
                sgs  = 64;
                nsg  = 1;
                ndst = 4;

                q = extra0_mxfp4->q_img;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &q));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_mxfp4->e));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra2->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offset2));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &nb03));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne11));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong), &nb13));
            CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &ne20));
            CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &ne21));
            CL_CHECK(clSetKernelArg(kernel, 19, sizeof(cl_ulong), &nb21));
            CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 21, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 22, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 23, sizeof(int),      &r3));
#else // GGML_OPENCL_SOA_Q
            kernel = backend_ctx->mul_mat_id.kernel_mul_mv_id_mxfp4_f32;

            if (backend_ctx->gpu_family == INTEL) {
                sgs  = 16;
                nsg  = 2;
                ndst = 2;
            } else if (backend_ctx->gpu_family == ADRENO) {
                sgs  = 64;
                nsg  = 2;
                ndst = 2;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra2->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offset2));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &nb03));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne11));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong), &nb13));
            CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &ne20));
            CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &ne21));
            CL_CHECK(clSetKernelArg(kernel, 19, sizeof(cl_ulong), &nb21));
            CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 21, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 22, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 23, sizeof(int),      &r3));
            CL_CHECK(clSetKernelArg(kernel, 24, sizeof(float)*sgs,nullptr));
#endif // GGML_OPENCL_SOA_Q
            break;
        }
        case GGML_TYPE_IQ4_XS: {
            // AoS expert blocks (ggml_cl_iq4xs_is_split never splits a 3-D tensor), one
            // GEMV per (token, expert slot). Keeps unsloth's IQ4_XS expert layers on the GPU.
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
            if (ggml_cl_moe_gemm_iq_aos(backend, src0, src1, src2, dst,
                                        backend_ctx->mul_mat_id.kernel_gemm_moe_iq4_xs_f32_aos, nullptr)) {
                return;
            }
#endif
            kernel = backend_ctx->mul_mat_id.kernel_mul_mv_id_iq4_xs_f32;
            GGML_ASSERT(kernel != nullptr);

            if (backend_ctx->gpu_family == INTEL) {
                sgs  = 16;
                nsg  = 2;
                ndst = 4;
            } else if (backend_ctx->gpu_family == ADRENO) {
                sgs  = 64;
                nsg  = 2;
                ndst = 8;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }
            {
                // short rows: the kernel puts its spare super-block lanes on more row groups
                const int bstride = sgs / 8;
                const int nbs     = std::min((int)(ne00 / 256), bstride);  // QK_K
                ndst *= bstride / nbs;
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra2->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offset2));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne11));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne20));
            CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &ne21));
            CL_CHECK(clSetKernelArg(kernel, 18, sizeof(cl_ulong), &nb21));
            CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),      &ne1));
            break;
        }
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_M: {
            // AoS expert blocks, one GEMV per (token, expert slot); the kernels are the
            // dense AoS GEMVs with MUL_MAT_ID addressing (unsloth UD-IQ1/IQ2/IQ3 quants).
            cl_mem grid_img = nullptr;  // for the GEMM, only the types whose GEMM takes one
            cl_mem mv_grid  = nullptr;  // for the GEMV
            cl_kernel gemm  = nullptr;
            switch (src0->type) {
                case GGML_TYPE_IQ2_XXS:
                    kernel   = backend_ctx->mul_mat_id.kernel_mul_mv_id_iq2_xxs_f32;
                    gemm     = backend_ctx->mul_mat_id.kernel_gemm_moe_iq2_xxs_f32_aos;
                    grid_img = backend_ctx->iq2xxs_grid_img;
                    break;
                case GGML_TYPE_IQ2_XS:
                    kernel   = backend_ctx->mul_mat_id.kernel_mul_mv_id_iq2_xs_f32;
                    gemm     = backend_ctx->mul_mat_id.kernel_gemm_moe_iq2_xs_f32_aos;
                    grid_img = backend_ctx->iq2xs_grid_img;
                    break;
                case GGML_TYPE_IQ2_S:
                    kernel  = backend_ctx->mul_mat_id.kernel_mul_mv_id_iq2_s_f32;
                    gemm    = backend_ctx->mul_mat_id.kernel_gemm_moe_iq2_s_f32_aos;
                    mv_grid = backend_ctx->iq2s_grid_img;
                    break;
                case GGML_TYPE_IQ3_XXS:
                    kernel  = backend_ctx->mul_mat_id.kernel_mul_mv_id_iq3_xxs_f32;
                    gemm    = backend_ctx->mul_mat_id.kernel_gemm_moe_iq3_xxs_f32_aos;
                    mv_grid = backend_ctx->iq3xxs_grid_img;
                    break;
                case GGML_TYPE_IQ3_S:
                    kernel  = backend_ctx->mul_mat_id.kernel_mul_mv_id_iq3_s_f32;
                    gemm    = backend_ctx->mul_mat_id.kernel_gemm_moe_iq3_s_f32_aos;
                    mv_grid = backend_ctx->iq3s_grid_img;
                    break;
                default:
                    kernel = backend_ctx->mul_mat_id.kernel_mul_mv_id_iq1_m_f32;
                    gemm   = backend_ctx->mul_mat_id.kernel_gemm_moe_iq1_m_f32_aos;
                    break;
            }
            GGML_ASSERT(kernel != nullptr);
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
            {
                int ct = -1;
                cl_mem cgrid = nullptr;
                switch (src0->type) {
                    case GGML_TYPE_IQ2_XXS: ct = 0; cgrid = backend_ctx->iq2xxs_grid_img; break;
                    case GGML_TYPE_IQ2_XS:  ct = 1; cgrid = backend_ctx->iq2xs_grid_img;  break;
                    case GGML_TYPE_IQ2_S:   ct = 2; cgrid = backend_ctx->iq2s_grid_img;   break;
                    case GGML_TYPE_IQ1_M:   ct = 3; cgrid = backend_ctx->iq1m_grid_img;   break;
                    default: break;
                }
                if (ct >= 0 && ggml_cl_moe_gemm_iq_coopmat(backend, src0, src1, src2, dst,
                                                           backend_ctx->mul_mat_id.kernel_gemm_moe_iq_coopmat[ct], cgrid)) {
                    return;
                }
            }
            if (ggml_cl_moe_gemm_iq_aos(backend, src0, src1, src2, dst, gemm, grid_img)) {
                return;
            }
#endif
            GGML_UNUSED(gemm);

            if (backend_ctx->gpu_family == INTEL) {
                sgs  = 16;
                nsg  = 1;
                ndst = 4;
            } else if (backend_ctx->gpu_family == ADRENO) {
                sgs  = 64;
                nsg  = 1;
                ndst = 4;
            } else {
                GGML_ASSERT(false && "TODO: Unknown GPU");
            }
            {
                // MVID_NDST (8) rows per row group; on short rows the kernel puts its spare
                // super-block lanes on more row groups, same arithmetic as the kernel
                const int bstride = sgs / 8;
                const int nbs     = std::min((int)(ne00 / 256), bstride);  // QK_K
                ndst = 8 * (bstride / nbs);
            }

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra2->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offset2));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb01));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &nb02));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne11));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne20));
            CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &ne21));
            CL_CHECK(clSetKernelArg(kernel, 18, sizeof(cl_ulong), &nb21));
            CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),      &ne1));
            if (src0->type == GGML_TYPE_IQ2_XXS || src0->type == GGML_TYPE_IQ2_XS ||
                src0->type == GGML_TYPE_IQ2_S   || src0->type == GGML_TYPE_IQ3_XXS ||
                src0->type == GGML_TYPE_IQ3_S || src0->type == GGML_TYPE_IQ1_M) {
                if (src0->type == GGML_TYPE_IQ1_M) {
                    mv_grid = backend_ctx->iq1m_grid_img;
                }
                if (mv_grid == nullptr) {
                    mv_grid = grid_img;
                }
                GGML_ASSERT(mv_grid != nullptr);
                CL_CHECK(clSetKernelArg(kernel, 21, sizeof(cl_mem), &mv_grid));
            }
            break;
        }
        default:
            GGML_ASSERT(false && "not implemented");;
    }

    int _ne1 = 1;
    int ne123 = dst_rows;

    size_t global_work_size[] = {(size_t)(ne01+ndst*nsg-1)/(ndst*nsg)*sgs, (size_t)(_ne1+nrows-1)/nrows*nsg, (size_t)ne123};
    size_t local_work_size[] = {(size_t)sgs, (size_t)nsg, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}
