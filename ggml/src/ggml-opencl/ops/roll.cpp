#include "../cl-common.h"
#include "../ops.h"

void ggml_cl_load_kernels_roll(ggml_backend_opencl_context * backend_ctx) {
#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string kernel_src {
        #include "roll.cl.h"
    };
#else
    const std::string kernel_src = read_file("roll.cl");
#endif
    cl_int err;
    cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), backend_ctx->kernel_compile_opts);
    CL_CHECK((backend_ctx->kernel_roll_f32 = clCreateKernel(prog, "kernel_roll_f32", &err), err));
    CL_CHECK(clReleaseProgram(prog));
    GGML_LOG_CONT(".");
}

void ggml_cl_roll(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_UNUSED(src1);

    auto * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    const auto * extra0 = (const ggml_tensor_extra_cl *) src0->extra;
    const auto * extrad = (const ggml_tensor_extra_cl *) dst->extra;

    const cl_ulong offset0 = extra0->offset + src0->view_offs;
    const cl_ulong offsetd = extrad->offset + dst->view_offs;
    const cl_int ne0 = src0->ne[0];
    const cl_int ne1 = src0->ne[1];
    const cl_int ne2 = src0->ne[2];
    const cl_int ne3 = src0->ne[3];
    const cl_ulong nb01 = src0->nb[1];
    const cl_ulong nb02 = src0->nb[2];
    const cl_ulong nb03 = src0->nb[3];
    cl_int s[4];
    for (int i = 0; i < 4; ++i) {
        const cl_int ne = src0->ne[i];
        s[i] = (ggml_get_op_params_i32(dst, i) % ne + ne) % ne;
    }

    cl_kernel kernel = backend_ctx->kernel_roll_f32;
    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_int),   &ne0));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_int),   &ne1));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_int),   &ne2));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_int),   &ne3));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_int),   &s[0]));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_int),   &s[1]));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_int),   &s[2]));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_int),   &s[3]));

    const size_t nth = std::min<size_t>(64, ne0);
    size_t local_work_size[]  = { nth, 1, 1 };
    size_t global_work_size[] = { (size_t) ne1 * nth, (size_t) ne2, (size_t) ne3 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}
