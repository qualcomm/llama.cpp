#include "../cl-common.h"
#include "../ops.h"

void ggml_cl_load_kernels_sum(ggml_backend_opencl_context * backend_ctx) {
#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string kernel_src {
        #include "sum.cl.h"
    };
#else
    const std::string kernel_src = read_file("sum.cl");
#endif
    cl_int err;
    cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), backend_ctx->kernel_compile_opts);
    CL_CHECK((backend_ctx->kernel_sum_f32 = clCreateKernel(prog, "kernel_sum_f32", &err), err));
    CL_CHECK(clReleaseProgram(prog));
    GGML_LOG_CONT(".");
}

void ggml_cl_sum(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_UNUSED(src1);

    auto * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    const auto * extra0 = (const ggml_tensor_extra_cl *) src0->extra;
    const auto * extrad = (const ggml_tensor_extra_cl *) dst->extra;

    const cl_ulong offset0 = extra0->offset + src0->view_offs;
    const cl_ulong offsetd = extrad->offset + dst->view_offs;
    const cl_int ne00 = src0->ne[0];
    const cl_int ne01 = src0->ne[1];
    const cl_int ne02 = src0->ne[2];
    const cl_int ne03 = src0->ne[3];
    const cl_ulong nb00 = src0->nb[0];
    const cl_ulong nb01 = src0->nb[1];
    const cl_ulong nb02 = src0->nb[2];
    const cl_ulong nb03 = src0->nb[3];

    cl_kernel kernel = backend_ctx->kernel_sum_f32;
    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_int),   &ne00));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_int),   &ne01));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_int),   &ne02));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_int),   &ne03));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb00));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &nb03));

    // a power of two, larger for large tensors
    size_t nth = 64;
    const size_t nth_max = std::min<size_t>(1024, backend_ctx->get_kernel_workgroup_size(kernel));
    while (nth*2 <= nth_max && nth*256 < (size_t) ggml_nelements(src0)) {
        nth *= 2;
    }

    size_t global_work_size[] = { nth, 1, 1 };
    size_t local_work_size[]  = { nth, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}
