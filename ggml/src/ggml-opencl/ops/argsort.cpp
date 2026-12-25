#include "../cl-common.h"
#include "../ops.h"

void ggml_cl_load_kernels_argsort(ggml_backend_opencl_context *backend_ctx) {
    // compiler options for general kernels
    auto opencl_c_std =
        std::string("CL") + std::to_string(backend_ctx->opencl_c_version.major) + "." + std::to_string(backend_ctx->opencl_c_version.minor);
    std::string compile_opts = std::string("-cl-std=") + opencl_c_std +
                               " -cl-mad-enable -cl-unsafe-math-optimizations"
                               " -cl-finite-math-only -cl-fast-relaxed-math";

    // argsort
    if (!backend_ctx->kernels_loaded_argsort) {
        cl_int err;
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "argsort.cl.h"
        };
#else
        const std::string kernel_src = read_file("argsort.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->argsort.kernel_argsort_f32_i32 = clCreateKernel(prog, "kernel_argsort_f32_i32", &err), err));
        CL_CHECK((backend_ctx->argsort.kernel_argsort_f32_i32_step = clCreateKernel(prog, "kernel_argsort_f32_i32_step", &err), err));
        CL_CHECK((backend_ctx->argsort.kernel_argsort_f32_i32_blk = clCreateKernel(prog, "kernel_argsort_f32_i32_blk", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        backend_ctx->kernels_loaded_argsort = true;
    }
}


void ggml_cl_argsort(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);
    GGML_UNUSED(src1);

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *)src0->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset0 = extra0->offset + src0->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int ne00  = src0->ne[0];
    const int nrows = ggml_nrows(src0);

    int ne00_padded = 1;
    while (ne00_padded < ne00) {
        ne00_padded *= 2;
    }

    int order = (enum ggml_sort_order) dst->op_params[0];

    cl_kernel kernel = backend_ctx->argsort.kernel_argsort_f32_i32;

    if (ne00_padded > (int) backend_ctx->get_kernel_workgroup_size(kernel)) {
        // the row does not fit a workgroup: sort blocks of nth, then merge
        cl_kernel k_step = backend_ctx->argsort.kernel_argsort_f32_i32_step;
        cl_kernel k_blk  = backend_ctx->argsort.kernel_argsort_f32_i32_blk;

        int nth = 1024;
        while (nth > (int) backend_ctx->get_kernel_workgroup_size(k_blk)) {
            nth /= 2;
        }

        for (cl_kernel k : { k_step, k_blk }) {
            CL_CHECK(clSetKernelArg(k, 0, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(k, 1, sizeof(cl_ulong), &offset0));
            CL_CHECK(clSetKernelArg(k, 2, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(k, 3, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(k, 4, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(k, 5, sizeof(int),      &order));
        }

        size_t global_work_size[] = {(size_t)CEIL_DIV(ne00, nth)*nth, (size_t)nrows, 1};
        size_t local_work_size[] = {(size_t)nth, 1, 1};

        for (int k = nth; k <= ne00_padded; k *= 2) {
            for (int j = k/2; j >= nth; j /= 2) {
                CL_CHECK(clSetKernelArg(k_step, 6, sizeof(int), &k));
                CL_CHECK(clSetKernelArg(k_step, 7, sizeof(int), &j));
                backend_ctx->enqueue_ndrange_kernel(k_step, 3, global_work_size, local_work_size, dst);
            }
            const int k_lo = k == nth ? 2 : k;
            CL_CHECK(clSetKernelArg(k_blk, 6, sizeof(int), &k_lo));
            CL_CHECK(clSetKernelArg(k_blk, 7, sizeof(int), &k));
            backend_ctx->enqueue_ndrange_kernel(k_blk, 3, global_work_size, local_work_size, dst);
        }
        return;
    }

    CL_CHECK(clSetKernelArg(kernel,   0, sizeof(cl_mem),            &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,   1, sizeof(cl_ulong),          &offset0));
    CL_CHECK(clSetKernelArg(kernel,   2, sizeof(cl_mem),            &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,   3, sizeof(cl_ulong),          &offsetd));
    CL_CHECK(clSetKernelArg(kernel,   4, sizeof(int),               &ne00));
    CL_CHECK(clSetKernelArg(kernel,   5, sizeof(int),               &ne00_padded));
    CL_CHECK(clSetKernelArg(kernel,   6, sizeof(int),               &order));
    CL_CHECK(clSetKernelArg(kernel,   7, ne00_padded*sizeof(int),   NULL));

    size_t global_work_size[] = {(size_t)ne00_padded, (size_t)nrows, (size_t)1};
    size_t local_work_size[] = {(size_t)ne00_padded, 1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    const int ne21 = dst->ne[1];
    if ((strstr(src0->name, "_moe") != NULL) && (ne21 != 1)) {
        backend_ctx->toggle_reorder = true;
    }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS
}
