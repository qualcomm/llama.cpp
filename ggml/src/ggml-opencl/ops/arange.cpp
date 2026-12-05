#include "../cl-common.h"
#include "../ops.h"

void ggml_cl_load_kernels_arange(ggml_backend_opencl_context * backend_ctx) {
    cl_int err;
    const std::string & compile_opts = backend_ctx->kernel_compile_opts;
    // arange
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "arange.cl.h"
        };
#else
        const std::string kernel_src = read_file("arange.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->arange.kernel_arange_f32 = clCreateKernel(prog, "kernel_arange_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }
}

void ggml_cl_arange(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);
    GGML_UNUSED(src0);
    GGML_UNUSED(src1);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    float start;
    float step;
    memcpy(&start, ((int32_t *) dst->op_params) + 0, sizeof(float));
    memcpy(&step,  ((int32_t *) dst->op_params) + 2, sizeof(float));

    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int n = (int) ggml_nelements(dst);

    cl_kernel kernel = backend_ctx->arange.kernel_arange_f32;
    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int),      &n));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(float),    &start));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(float),    &step));

    size_t global_work_size[] = {(size_t)((n + 63) / 64 * 64), 1, 1};
    size_t local_work_size[]  = {64, 1, 1};
    backend_ctx->enqueue_ndrange_kernel(kernel, 1, global_work_size, local_work_size, dst);
}
