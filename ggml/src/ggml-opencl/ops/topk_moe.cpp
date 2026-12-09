#include "../cl-common.h"
#include "../ops.h"

void ggml_cl_load_kernels_topk_moe(ggml_backend_opencl_context * backend_ctx) {
    cl_int err;
    const std::string & compile_opts = backend_ctx->kernel_compile_opts;

    // topk_moe (fused router top-k + softmax)
    {
    #ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "topk_moe.cl.h"
        };
    #else
        const std::string kernel_src = read_file("topk_moe.cl");
    #endif
        cl_program prog = build_program_from_source(
            backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->topk_moe.kernel_topk_moe_late_softmax =
                    clCreateKernel(prog, "kernel_topk_moe_late_softmax", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }
}

void ggml_cl_topk_moe_late_softmax_fused(ggml_backend_t backend, const ggml_tensor * srt,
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

    cl_kernel kernel = backend_ctx->topk_moe.kernel_topk_moe_late_softmax;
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
