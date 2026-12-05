#include "../cl-common.h"

void ggml_cl_load_kernels_top_k(ggml_backend_opencl_context * backend_ctx) {
    // x2ue builds its top-k kernels on first use (load_cl_kernels_top_k)
    GGML_UNUSED(backend_ctx);
}

void ggml_cl_top_k(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0 && src0->extra);
    GGML_ASSERT(dst  && dst->extra);
    GGML_UNUSED(src1);

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *)src0->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    const cl_ulong offset0 = extra0->offset + src0->view_offs;
    const cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int ncols = (int)src0->ne[0];
    const int nrows = (int)ggml_nrows(src0);
    const int k     = (int)dst->ne[0];

    ggml_cl_top_k_plan plan;
    const bool ok = ggml_cl_top_k_plan_for(backend_ctx, ncols, k, &plan);
    GGML_ASSERT(ok && "ggml_cl_top_k dispatched for a shape supports_op rejected");

    const size_t cand_n = (size_t)nrows * plan.ncand;
    backend_ctx->prealloc_topk_val.allocate(backend_ctx->context, cand_n * sizeof(cl_float));
    backend_ctx->prealloc_topk_idx.allocate(backend_ctx->context, cand_n * sizeof(cl_int));
    backend_ctx->prealloc_topk_ord.allocate(backend_ctx->context, cand_n * sizeof(cl_int));

    cl_mem   cand_val = backend_ctx->prealloc_topk_val.buffer;
    cl_mem   cand_idx = backend_ctx->prealloc_topk_idx.buffer;
    cl_mem   order    = backend_ctx->prealloc_topk_ord.buffer;
    cl_ulong zero     = 0;

    // ---- stage 1: per-tile top-k
    {
        cl_kernel kernel = plan.tile_kernel;
        int aidx = 0;
        CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(cl_mem),   &extra0->data_device));
        CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(cl_ulong), &offset0));
        CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(cl_mem),   &cand_val));
        CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(cl_ulong), &zero));
        CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(cl_mem),   &cand_idx));
        CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(cl_ulong), &zero));
        CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(int),      &ncols));
        CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(int),      &plan.ntiles));
        CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(int),      &k));
        CL_CHECK(clSetKernelArg(kernel, aidx++, plan.block * sizeof(cl_ulong), NULL));

        size_t gws[] = { (size_t)plan.block * nrows * plan.ntiles, 1, 1 };
        size_t lws[] = { (size_t)plan.block, 1, 1 };
        backend_ctx->enqueue_ndrange_kernel(plan.tile_kernel, 3, gws, lws, dst);
    }

    // ---- stage 2: rank the candidates with the existing bitonic argsort
    {
        int padded = 1;
        while (padded < plan.ncand) { padded *= 2; }
        const int order_desc = (int)GGML_SORT_ORDER_DESC;

        cl_kernel kernel = backend_ctx->argsort.kernel_argsort_f32_i32;
        int aidx = 0;
        CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(cl_mem),   &cand_val));
        CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(cl_ulong), &zero));
        CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(cl_mem),   &order));
        CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(cl_ulong), &zero));
        CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(int),      &plan.ncand));
        CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(int),      &padded));
        CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(int),      &order_desc));
        CL_CHECK(clSetKernelArg(kernel, aidx++, padded * sizeof(int), NULL));

        size_t gws[] = { (size_t)padded, (size_t)nrows, 1 };
        size_t lws[] = { (size_t)padded, 1, 1 };
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, gws, lws, dst);
    }

    // ---- stage 3: candidate positions -> source columns
    {
        cl_kernel kernel = backend_ctx->argsort.kernel_top_k_unmap;
        const int lws0 = (k < 64) ? 1 : 64;
        int aidx = 0;
        CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(cl_mem),   &cand_idx));
        CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(cl_ulong), &zero));
        CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(cl_mem),   &order));
        CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(cl_ulong), &zero));
        CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(int),      &plan.ncand));
        CL_CHECK(clSetKernelArg(kernel, aidx++, sizeof(int),      &k));

        size_t gws[] = { (size_t)lws0 * nrows, 1, 1 };
        size_t lws[] = { (size_t)lws0, 1, 1 };
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, gws, lws, dst);
    }
}
