#include "../cl-common.h"
#include "../ops.h"

void ggml_cl_load_kernels_ssm_scan(ggml_backend_opencl_context * backend_ctx) {
    cl_int err;
    const std::string & compile_opts = backend_ctx->kernel_compile_opts;

    // ssm_scan
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "ssm_scan.cl.h"
        };
#else
        const std::string kernel_src = read_file("ssm_scan.cl");
#endif
        cl_program shared_ssm_scan = nullptr;

        CL_CHECK((backend_ctx->ssm_scan.kernel_ssm_scan_f32_mamba2_d128 = clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, shared_ssm_scan, 1), "kernel_ssm_scan_f32_mamba2_d128", &err), err));
        CL_CHECK((backend_ctx->ssm_scan.kernel_ssm_scan_f32_mamba2_d256 = clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, shared_ssm_scan, 2), "kernel_ssm_scan_f32_mamba2_d256", &err), err));

        // SSM_R=4 variant of the d128 scan: same kernel, four dim rows per
        // workgroup, so the (group, token)-indexed B/C loads are issued once
        // instead of once per row. Its own program because the row count is a
        // compile-time constant. Non-fatal: if it does not build we keep the
        // one-row kernel. Dispatch requires head_dim % 4 == 0.
        {
            cl_program prog_r4 = nullptr;
            const std::string opts_r4 = compile_opts +
                " -DSSM_R=4 -DSSM_KNAME=kernel_ssm_scan_f32_mamba2_d128_r4";
            cl_int err_r4 = CL_SUCCESS;
            cl_program p = cl_program_for_kernel(backend_ctx, kernel_src, opts_r4, prog_r4, 1);
            if (p) {
                cl_kernel k = clCreateKernel(p, "kernel_ssm_scan_f32_mamba2_d128_r4", &err_r4);
                if (err_r4 == CL_SUCCESS && k) {
                    backend_ctx->ssm_scan.kernel_ssm_scan_f32_mamba2_d128_r4 = k;
                }
            }
        }
        {
            cl_program prog_r8 = nullptr;
            const std::string opts_r8 = compile_opts +
                " -DSSM_R=8 -DSSM_KNAME=kernel_ssm_scan_f32_mamba2_d128_r8";
            cl_int err_r8 = CL_SUCCESS;
            cl_program p = cl_program_for_kernel(backend_ctx, kernel_src, opts_r8, prog_r8, 1);
            if (p) {
                cl_kernel k = clCreateKernel(p, "kernel_ssm_scan_f32_mamba2_d128_r8", &err_r8);
                if (err_r8 == CL_SUCCESS && k) {
                    backend_ctx->ssm_scan.kernel_ssm_scan_f32_mamba2_d128_r8 = k;
                }
            }
        }

        // Generic scan: element-wise A (Mamba-1), any power-of-two d_state <= 256.
        CL_CHECK((backend_ctx->ssm_scan.kernel_ssm_scan_f32 = clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, shared_ssm_scan, 3), "kernel_ssm_scan_f32", &err), err));

        // The specialised kernels reduce over one 64-lane subgroup. Where the device
        // cannot give them one, release them and let the generic kernel serve.
        cl_kernel * kernels[] = {
            &backend_ctx->ssm_scan.kernel_ssm_scan_f32_mamba2_d128,
            &backend_ctx->ssm_scan.kernel_ssm_scan_f32_mamba2_d256,
            &backend_ctx->ssm_scan.kernel_ssm_scan_f32_mamba2_d128_r4,
            &backend_ctx->ssm_scan.kernel_ssm_scan_f32_mamba2_d128_r8,
        };
        for (cl_kernel * k : kernels) {
            if (*k == nullptr) {
                continue;
            }
            size_t subgroup_size = 0;
#if CL_TARGET_OPENCL_VERSION >= 210
            if (backend_ctx->get_kernel_sub_group_info) {
                const size_t local_work_size[] = { 64, 1 };
                const cl_int subgroup_err = backend_ctx->get_kernel_sub_group_info(*k, backend_ctx->device, CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE,
                        sizeof(local_work_size), local_work_size, sizeof(subgroup_size), &subgroup_size, nullptr);
                if (subgroup_err != CL_SUCCESS) {
                    subgroup_size = 0;
                }
            }
#endif
            if (subgroup_size != 64) {
                CL_CHECK(clReleaseKernel(*k));
                *k = nullptr;
            }
        }
        GGML_LOG_CONT(".");
    }
}

// One workgroup of d_state lanes per (dim, head, seq), reduced in local memory. Serves every
// scan the specialised Mamba-2 kernels below do not: element-wise A (Mamba-1), d_state other
// than 128/256, and devices whose subgroups are not 64 wide.
static void ggml_cl_ssm_scan_generic(ggml_backend_t backend, ggml_tensor * dst) {
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);
    GGML_ASSERT(dst->src[0]);
    GGML_ASSERT(dst->src[0]->extra);
    GGML_ASSERT(dst->src[1]);
    GGML_ASSERT(dst->src[1]->extra);
    GGML_ASSERT(dst->src[2]);
    GGML_ASSERT(dst->src[2]->extra);
    GGML_ASSERT(dst->src[3]);
    GGML_ASSERT(dst->src[3]->extra);
    GGML_ASSERT(dst->src[4]);
    GGML_ASSERT(dst->src[4]->extra);
    GGML_ASSERT(dst->src[5]);
    GGML_ASSERT(dst->src[5]->extra);
    GGML_ASSERT(dst->src[6]);
    GGML_ASSERT(dst->src[6]->extra);

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *) dst->src[0]->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) dst->src[1]->extra;
    ggml_tensor_extra_cl * extra2 = (ggml_tensor_extra_cl *) dst->src[2]->extra;
    ggml_tensor_extra_cl * extra3 = (ggml_tensor_extra_cl *) dst->src[3]->extra;
    ggml_tensor_extra_cl * extra4 = (ggml_tensor_extra_cl *) dst->src[4]->extra;
    ggml_tensor_extra_cl * extra5 = (ggml_tensor_extra_cl *) dst->src[5]->extra;
    ggml_tensor_extra_cl * extra6 = (ggml_tensor_extra_cl *) dst->src[6]->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    const cl_ulong offset0 = extra0->offset + dst->src[0]->view_offs;
    const cl_ulong offset1 = extra1->offset + dst->src[1]->view_offs;
    const cl_ulong offset2 = extra2->offset + dst->src[2]->view_offs;
    const cl_ulong offset3 = extra3->offset + dst->src[3]->view_offs;
    const cl_ulong offset4 = extra4->offset + dst->src[4]->view_offs;
    const cl_ulong offset5 = extra5->offset + dst->src[5]->view_offs;
    const cl_ulong offset6 = extra6->offset + dst->src[6]->view_offs;
    const cl_ulong offsetd = extrad->offset + dst->view_offs;

    const ggml_tensor * s   = dst->src[0];
    const ggml_tensor * x   = dst->src[1];
    const ggml_tensor * dt  = dst->src[2];
    const ggml_tensor * A   = dst->src[3];
    const ggml_tensor * B   = dst->src[4];
    const ggml_tensor * C   = dst->src[5];

    const cl_ulong s_nb1  = s->nb[1];
    const cl_ulong s_nb2  = s->nb[2];
    const cl_ulong s_nb3  = s->nb[3];
    const cl_ulong x_nb1  = x->nb[1];
    const cl_ulong x_nb2  = x->nb[2];
    const cl_ulong x_nb3  = x->nb[3];
    const cl_ulong dt_nb1 = dt->nb[1];
    const cl_ulong dt_nb2 = dt->nb[2];
    const cl_ulong A_nb1  = A->nb[1];
    const cl_ulong B_nb1  = B->nb[1];
    const cl_ulong B_nb2  = B->nb[2];
    const cl_ulong B_nb3  = B->nb[3];
    const cl_ulong C_nb1  = C->nb[1];
    const cl_ulong C_nb2  = C->nb[2];
    const cl_ulong C_nb3  = C->nb[3];

    const cl_uint A_ne0     = A->ne[0];
    const cl_uint d_state   = s->ne[0];
    const cl_int  head_dim  = x->ne[0];
    const cl_int  n_head    = x->ne[1];
    const cl_int  n_group   = B->ne[1];
    const cl_int  n_tokens  = x->ne[2];
    const cl_uint n_seqs    = x->ne[3];
    const cl_uint K         = ggml_get_op_params_i32(dst, 0);
    const cl_ulong s_off_bytes = (cl_ulong) ggml_nelements(x) * sizeof(float);

    cl_kernel kernel = backend_ctx->ssm_scan.kernel_ssm_scan_f32;
    GGML_ASSERT(kernel != nullptr);
    const size_t nth = d_state;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra2->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offset2));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extra3->data_device));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offset3));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_mem),   &extra4->data_device));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &offset4));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_mem),   &extra5->data_device));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &offset5));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_mem),   &extra6->data_device));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &offset6));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong), &s_nb2));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(cl_ulong), &s_nb3));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(cl_ulong), &x_nb2));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(cl_ulong), &x_nb3));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(cl_ulong), &dt_nb1));
    CL_CHECK(clSetKernelArg(kernel, 21, sizeof(cl_ulong), &dt_nb2));
    CL_CHECK(clSetKernelArg(kernel, 22, sizeof(cl_ulong), &A_nb1));
    CL_CHECK(clSetKernelArg(kernel, 23, sizeof(cl_ulong), &B_nb2));
    CL_CHECK(clSetKernelArg(kernel, 24, sizeof(cl_ulong), &B_nb3));
    CL_CHECK(clSetKernelArg(kernel, 25, sizeof(cl_ulong), &C_nb2));
    CL_CHECK(clSetKernelArg(kernel, 26, sizeof(cl_ulong), &C_nb3));
    CL_CHECK(clSetKernelArg(kernel, 27, sizeof(cl_ulong), &s_off_bytes));
    CL_CHECK(clSetKernelArg(kernel, 28, sizeof(cl_int),   &head_dim));
    CL_CHECK(clSetKernelArg(kernel, 29, sizeof(cl_int),   &n_head));
    CL_CHECK(clSetKernelArg(kernel, 30, sizeof(cl_int),   &n_group));
    CL_CHECK(clSetKernelArg(kernel, 31, sizeof(cl_int),   &n_tokens));

    {
        CL_CHECK(clSetKernelArg(kernel, 32, sizeof(cl_ulong), &s_nb1));
        CL_CHECK(clSetKernelArg(kernel, 33, sizeof(cl_ulong), &x_nb1));
        CL_CHECK(clSetKernelArg(kernel, 34, sizeof(cl_ulong), &B_nb1));
        CL_CHECK(clSetKernelArg(kernel, 35, sizeof(cl_ulong), &C_nb1));
        CL_CHECK(clSetKernelArg(kernel, 36, sizeof(cl_uint),  &A_ne0));
        CL_CHECK(clSetKernelArg(kernel, 37, sizeof(cl_uint),  &d_state));
        CL_CHECK(clSetKernelArg(kernel, 38, sizeof(cl_uint),  &n_seqs));
        CL_CHECK(clSetKernelArg(kernel, 39, sizeof(cl_uint),  &K));
        CL_CHECK(clSetKernelArg(kernel, 40, d_state * sizeof(float), nullptr));
    }

    size_t global_work_size[] = {
        (size_t) head_dim * (size_t) n_head * nth,
        (size_t) n_seqs,
    };
    size_t local_work_size[] = { nth, 1 };

    backend_ctx->enqueue_ndrange_kernel(kernel, 2, global_work_size, local_work_size, dst);
}

void ggml_cl_ssm_scan(ggml_backend_t backend, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0]; // s
    const ggml_tensor * src1 = dst->src[1]; // x
    const ggml_tensor * src2 = dst->src[2]; // dt
    const ggml_tensor * src3 = dst->src[3]; // A
    const ggml_tensor * src4 = dst->src[4]; // B
    const ggml_tensor * src5 = dst->src[5]; // C
    const ggml_tensor * src6 = dst->src[6]; // ids

    GGML_ASSERT(src0 && src1 && src2 && src3 && src4 && src5 && src6 && dst);

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

    ggml_tensor_extra_cl * e0 = (ggml_tensor_extra_cl *) src0->extra;
    ggml_tensor_extra_cl * e1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * e2 = (ggml_tensor_extra_cl *) src2->extra;
    ggml_tensor_extra_cl * e3 = (ggml_tensor_extra_cl *) src3->extra;
    ggml_tensor_extra_cl * e4 = (ggml_tensor_extra_cl *) src4->extra;
    ggml_tensor_extra_cl * e5 = (ggml_tensor_extra_cl *) src5->extra;
    ggml_tensor_extra_cl * e6 = (ggml_tensor_extra_cl *) src6->extra;
    ggml_tensor_extra_cl * ed = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong o0 = e0->offset + src0->view_offs;
    cl_ulong o1 = e1->offset + src1->view_offs;
    cl_ulong o2 = e2->offset + src2->view_offs;
    cl_ulong o3 = e3->offset + src3->view_offs;
    cl_ulong o4 = e4->offset + src4->view_offs;
    cl_ulong o5 = e5->offset + src5->view_offs;
    cl_ulong o6 = e6->offset + src6->view_offs;
    cl_ulong od = ed->offset + dst->view_offs;

    const int d_state  = (int) src0->ne[0];
    const int head_dim = (int) src0->ne[1];
    const int n_head   = (int) src1->ne[1];
    const int n_group  = (int) src4->ne[1];
    const int n_tokens = (int) src1->ne[2];
    const int n_seqs   = (int) src1->ne[3];

    // Rollback snapshots: the op is asked for K state copies, not just the final
    // one. K > 1 comes from speculative decoding (K = n_rs_seq + 1), where a
    // rejected draft token has to rewind the recurrent state.
    const int K_param = ggml_get_op_params_i32(dst, 0);
    const int K       = K_param > 0 ? K_param : 1;
    GGML_ASSERT((cl_long) ggml_nelements(src1) +
                (cl_long) K * d_state * head_dim * n_head * n_seqs == (cl_long) ggml_nelements(dst));

    // The specialised kernels need a scalar A per head, d_state 128/256 and a 64-lane
    // subgroup (they are released at load time otherwise).
    const bool is_mamba2 = src3->ne[0] == 1;
    if (!is_mamba2 ||
        (d_state == 128 && backend_ctx->ssm_scan.kernel_ssm_scan_f32_mamba2_d128 == nullptr) ||
        (d_state == 256 && backend_ctx->ssm_scan.kernel_ssm_scan_f32_mamba2_d256 == nullptr) ||
        (d_state != 128 && d_state != 256)) {
        ggml_cl_ssm_scan_generic(backend, dst);
        return;
    }

    // Mirror CPU ref: s_off = ggml_nelements(src1) * sizeof(float)
    const cl_ulong s_off_bytes = (cl_ulong) ggml_nelements(src1) * sizeof(float);

    // Rows of `dim` per workgroup. B and C are indexed by (group, token) only,
    // so the one-row kernel has every head_dim * (n_head/n_group) workgroups of
    // a group re-reading the identical B/C. Folding 4 rows into a workgroup cuts
    // that traffic 4x. Opt out with GGML_OPENCL_SSM_ROWS=1.
    static const int ssm_rows_env = []{
        const char * e = getenv("GGML_OPENCL_SSM_ROWS");
        return (e && e[0]) ? atoi(e) : 0;
    }();
    int ssm_rows = 1;
    cl_kernel kernel = nullptr;
    if (d_state == 128) {
        // Default 4, NOT the widest available. Measured on X2-90,
        // Nemotron-3.5-Lightning-30B-A3B Q4_0, pp512 / pp2048 / tg128:
        //   1 row  541.6 / 529.2 / 29.68
        //   4 rows 580.0 / 568.1 / 30.43   <- default
        //   8 rows 548.9 / 537.5 / 30.46
        // 8 halves the remaining B/C traffic again but gives back most of the
        // win on prefill: 16 state floats per thread pushes the kernel past the
        // occupancy cliff. Decode does not care (it is one token, so B/C reuse
        // is not the bottleneck there). Reachable via GGML_OPENCL_SSM_ROWS=8.
        const int want = (ssm_rows_env > 0) ? ssm_rows_env : 4;
        const bool r8_ok = want >= 8 && backend_ctx->ssm_scan.kernel_ssm_scan_f32_mamba2_d128_r8 != nullptr &&
                           (head_dim % 8) == 0;
        const bool r4_ok = want >= 4 && backend_ctx->ssm_scan.kernel_ssm_scan_f32_mamba2_d128_r4 != nullptr &&
                           (head_dim % 4) == 0;
        if (r8_ok) {
            kernel    = backend_ctx->ssm_scan.kernel_ssm_scan_f32_mamba2_d128_r8;
            ssm_rows  = 8;
        } else if (r4_ok) {
            kernel    = backend_ctx->ssm_scan.kernel_ssm_scan_f32_mamba2_d128_r4;
            ssm_rows  = 4;
        } else {
            kernel = backend_ctx->ssm_scan.kernel_ssm_scan_f32_mamba2_d128;
        }
    } else {
        kernel = backend_ctx->ssm_scan.kernel_ssm_scan_f32_mamba2_d256;
    }
    GGML_ASSERT(kernel != nullptr);

    cl_ulong s0_nb2 = src0->nb[2], s0_nb3 = src0->nb[3];
    cl_ulong x_nb2  = src1->nb[2], x_nb3  = src1->nb[3];
    cl_ulong dt_nb1 = src2->nb[1], dt_nb2 = src2->nb[2];
    cl_ulong A_nb1  = src3->nb[1];
    cl_ulong B_nb2  = src4->nb[2], B_nb3  = src4->nb[3];
    cl_ulong C_nb2  = src5->nb[2], C_nb3  = src5->nb[3];

    int i = 0;
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &e0->data_device));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &o0));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &e1->data_device));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &o1));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &e2->data_device));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &o2));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &e3->data_device));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &o3));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &e4->data_device));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &o4));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &e5->data_device));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &o5));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &e6->data_device));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &o6));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &ed->data_device));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &od));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &s0_nb2));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &s0_nb3));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &x_nb2));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &x_nb3));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &dt_nb1));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &dt_nb2));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &A_nb1));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &B_nb2));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &B_nb3));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &C_nb2));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &C_nb3));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &s_off_bytes));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),      &head_dim));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),      &n_head));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),      &n_group));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),      &n_tokens));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),      &K));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),      &n_seqs));

    // 64 threads (= Adreno half wave, REQD_SUBGROUP_SIZE_64) per workgroup.
    // Each thread holds ssm_rows * d_state/64 state elements in private.
    // Grid: (n_head * head_dim / ssm_rows, n_seqs).
    size_t global_work_size[] = { (size_t)n_head * (head_dim / ssm_rows) * 64, (size_t)n_seqs, 1 };
    size_t local_work_size[]  = { 64, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}
