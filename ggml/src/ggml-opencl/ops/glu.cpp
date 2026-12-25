#include "../cl-common.h"
#include "../ops.h"

void ggml_cl_load_kernels_glu(ggml_backend_opencl_context * backend_ctx) {
    cl_int err;
    const std::string & compile_opts = backend_ctx->kernel_compile_opts;
    // glu
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "glu.cl.h"
        };
#else
        const std::string kernel_src = read_file("glu.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->glu.kernel_geglu           = clCreateKernel(prog, "kernel_geglu", &err), err));
        CL_CHECK((backend_ctx->glu.kernel_reglu           = clCreateKernel(prog, "kernel_reglu", &err), err));
        CL_CHECK((backend_ctx->glu.kernel_swiglu          = clCreateKernel(prog, "kernel_swiglu", &err), err));
        CL_CHECK((backend_ctx->glu.kernel_swiglu_oai      = clCreateKernel(prog, "kernel_swiglu_oai", &err), err));
        CL_CHECK((backend_ctx->glu.kernel_swiglu_clamp    = clCreateKernel(prog, "kernel_swiglu_clamp", &err), err));
        CL_CHECK((backend_ctx->glu.kernel_geglu_erf       = clCreateKernel(prog, "kernel_geglu_erf", &err), err));
        CL_CHECK((backend_ctx->glu.kernel_geglu_quick     = clCreateKernel(prog, "kernel_geglu_quick", &err), err));
        CL_CHECK((backend_ctx->glu.kernel_geglu_f16       = clCreateKernel(prog, "kernel_geglu_f16", &err), err));
        CL_CHECK((backend_ctx->glu.kernel_reglu_f16       = clCreateKernel(prog, "kernel_reglu_f16", &err), err));
        CL_CHECK((backend_ctx->glu.kernel_swiglu_f16      = clCreateKernel(prog, "kernel_swiglu_f16", &err), err));
        CL_CHECK((backend_ctx->glu.kernel_swiglu_oai_f16  = clCreateKernel(prog, "kernel_swiglu_oai_f16", &err), err));
        CL_CHECK((backend_ctx->glu.kernel_swiglu_clamp_f16 = clCreateKernel(prog, "kernel_swiglu_clamp_f16", &err), err));
        CL_CHECK((backend_ctx->glu.kernel_geglu_erf_f16   = clCreateKernel(prog, "kernel_geglu_erf_f16", &err), err));
        CL_CHECK((backend_ctx->glu.kernel_geglu_quick_f16 = clCreateKernel(prog, "kernel_geglu_quick_f16", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }
}

void ggml_cl_glu(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    GGML_ASSERT(ggml_is_contiguous_1(src0));

    if (src1) {
        GGML_ASSERT(src1);
        GGML_ASSERT(src1->extra);
        GGML_ASSERT(ggml_are_same_shape(src0, src1));
    }

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    cl_kernel kernel;
    switch (ggml_get_glu_op(dst)) {
        case GGML_GLU_OP_GEGLU:
            if (dst->type == GGML_TYPE_F32) {
                kernel = backend_ctx->glu.kernel_geglu;
            } else {
                kernel = backend_ctx->glu.kernel_geglu_f16;
            }
            break;
        case GGML_GLU_OP_REGLU:
            if (dst->type == GGML_TYPE_F32) {
                kernel = backend_ctx->glu.kernel_reglu;
            } else {
                kernel = backend_ctx->glu.kernel_reglu_f16;
            }
            break;
        case GGML_GLU_OP_SWIGLU:
            if (dst->type == GGML_TYPE_F32) {
                kernel = backend_ctx->glu.kernel_swiglu;
            } else {
                kernel = backend_ctx->glu.kernel_swiglu_f16;
            }
            break;
        case GGML_GLU_OP_SWIGLU_OAI:
            if (dst->type == GGML_TYPE_F32) {
                kernel = backend_ctx->glu.kernel_swiglu_oai;
            } else {
                kernel = backend_ctx->glu.kernel_swiglu_oai_f16;
            }
            break;
        case GGML_GLU_OP_SWIGLU_CLAMP:
            if (dst->type == GGML_TYPE_F32) {
                kernel = backend_ctx->glu.kernel_swiglu_clamp;
            } else {
                kernel = backend_ctx->glu.kernel_swiglu_clamp_f16;
            }
            break;
        case GGML_GLU_OP_GEGLU_ERF:
            if (dst->type == GGML_TYPE_F32) {
                kernel = backend_ctx->glu.kernel_geglu_erf;
            } else {
                kernel = backend_ctx->glu.kernel_geglu_erf_f16;
            }
            break;
        case GGML_GLU_OP_GEGLU_QUICK:
            if (dst->type == GGML_TYPE_F32) {
                kernel = backend_ctx->glu.kernel_geglu_quick;
            } else {
                kernel = backend_ctx->glu.kernel_geglu_quick_f16;
            }
            break;
        default:
            GGML_ABORT("Unsupported glu op");
    }

    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    // either operand may be a folded CLAMP (only kernel_geglu applies the bounds)
    const ggml_cl_src_read r0 = ggml_cl_read_src(backend_ctx, src0);
    const ggml_cl_src_read r1 = src1 ? ggml_cl_read_src(backend_ctx, src1) : r0;

    cl_ulong offset0 = r0.offset;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    cl_ulong offset1 = r1.offset;

    const int ne0       = dst->ne[0];

    const cl_ulong nb01 = src0->nb[1];
    const cl_ulong nb11 = src1 ? src1->nb[1] : nb01;

    const cl_ulong nb1  = dst->nb[1];

    const int   swp   = ggml_get_op_params_i32(dst, 1);
    const float alpha = ggml_get_op_params_f32(dst, 2);
    const float limit = ggml_get_op_params_f32(dst, 3);

    const int ne00_off = src1 ? 0 : (swp ? ne0 : 0);
    const int ne10_off = src1 ? 0 : (swp ? 0 : ne0);

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &r0.mem));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &r1.mem));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb1));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne00_off));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne10_off));

    if (ggml_get_glu_op(dst) == GGML_GLU_OP_SWIGLU_OAI || ggml_get_glu_op(dst) == GGML_GLU_OP_SWIGLU_CLAMP) {
        CL_CHECK(clSetKernelArg(kernel, 12, sizeof(float), &limit));
    }
    if (ggml_get_glu_op(dst) == GGML_GLU_OP_SWIGLU_OAI) {
        CL_CHECK(clSetKernelArg(kernel, 13, sizeof(float), &alpha));
    }
    if (kernel == backend_ctx->glu.kernel_geglu) {
        CL_CHECK(clSetKernelArg(kernel, 12, sizeof(float), &r0.lo));
        CL_CHECK(clSetKernelArg(kernel, 13, sizeof(float), &r0.hi));
        CL_CHECK(clSetKernelArg(kernel, 14, sizeof(float), &r1.lo));
        CL_CHECK(clSetKernelArg(kernel, 15, sizeof(float), &r1.hi));
    }

    const size_t nrows = ggml_nrows(src0);
    size_t nth = backend_ctx->max_workgroup_size < 512 ? backend_ctx->max_workgroup_size : 512;
    size_t global_work_size[] = {nrows*nth, 1, 1};
    size_t local_work_size[] = {nth, 1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

// cache != nullptr: the follow-on cpy into the recurrent cache was fused (see
// ggml_opencl_try_gdn_cache_fusion) and the snapshots go there instead of the dst tail.
// The recurrent kernel over tokens t0..n_tokens-1. tail_state (when set) replaces the
// op's input state: the chunked path leaves the state after its whole chunks there.
static void ggml_cl_gated_delta_net_recurrent(ggml_backend_t backend, ggml_tensor * dst,
                                              const ggml_opencl_gdn_fused_cache * cache,
                                              cl_uint t0, cl_mem tail_state, cl_ulong off_tail_state) {
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    const ggml_tensor * src_q     = dst->src[0];
    const ggml_tensor * src_k     = dst->src[1];
    const ggml_tensor * src_v     = dst->src[2];
    const ggml_tensor * src_g     = dst->src[3];
    const ggml_tensor * src_beta  = dst->src[4];
    const ggml_tensor * src_state = dst->src[5];

    GGML_ASSERT(src_q && src_q->extra);
    GGML_ASSERT(src_k && src_k->extra);
    GGML_ASSERT(src_v && src_v->extra);
    GGML_ASSERT(src_g && src_g->extra);
    GGML_ASSERT(src_beta && src_beta->extra);
    GGML_ASSERT(src_state && src_state->extra);

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

    const cl_uint S_v      = (cl_uint) src_v->ne[0];
    const cl_uint H_v      = (cl_uint) src_v->ne[1];
    const cl_uint n_tokens = (cl_uint) src_v->ne[2];
    const cl_uint n_seqs   = (cl_uint) src_v->ne[3];
    const cl_uint K        = (cl_uint) ggml_get_op_params_i32(dst, 0);
    // replay (ggml_gated_delta_net_ext): pending tokens in src[6..9], n_pend and keep in op params 1 and 2
    const bool    replay   = dst->src[6] != nullptr;
    const cl_uint n_pend   = replay ? (cl_uint) ggml_get_op_params_i32(dst, 1) : 0;
    const cl_uint keep     = replay ? (cl_uint) ggml_get_op_params_i32(dst, 2) : 0;
    GGML_ASSERT(!replay || t0 == 0); // the chunked prefill is not taken with replay

    int si;
    switch (S_v) {
        case 16:  si = 0; break;
        case 32:  si = 1; break;
        case 64:  si = 2; break;
        case 128: si = 3; break;
        default:
            GGML_ASSERT(false && "ggml_cl_gated_delta_net: unsupported S_v");
    }

    const int kda = (src_g->ne[0] == (int64_t) S_v) ? 1 : 0;

    // TODO: Optimize when S_v!=128. Not necessary for now as Qwen3.5/6 are all S_v=128
    // token generation mode (tgpp=0):
    // process 1 token at a time, so columns per lane (cpl) == 1, LANES_PER_COLUMN 8,
    // ROWS_PER_LANE 16; k_reg, q_reg, g_exp, s_shard are 16 floats each.
    // multi-token mode (tgpp=1), A7X and newer:
    // cpl=2 with LANES_PER_COLUMN 16 (ROWS_PER_LANE 8): k_reg/q_reg/g_exp 8 floats,
    // s_shard 16. Older gens keep cpl=4 / LANES_PER_COLUMN 8 (s_shard 64). The
    // geometry helpers above hold the measurements.
    // subgroups_per_workgroup (spw) can be set to 1,2,4,8,16 for tg and 1,2,4 for pp
    // for S_v=128.
    // Empirically found that when spw=1, we get the best performance for both tg and pp
    const int tgpp = (n_tokens == 1) ? 0 : 1;
    const bool narrow_shard = backend_ctx->gdn_narrow_shard();
    const int cpl  = ggml_opencl_gdn_cols_per_lane_group(tgpp, narrow_shard);
    // spw needs adjustment when S_v != 128
    const int spw  = (tgpp == 0) ? 1 : 1;

    cl_kernel kernel = backend_ctx->gated_delta_net.kernel_gated_delta_net_f32[si][kda][tgpp][replay ? 1 : 0];
    GGML_ASSERT(kernel != nullptr);

    const cl_uint s_off = S_v * H_v * n_tokens * n_seqs;

    const cl_uint sq1 = (cl_uint)(src_q->nb[1]    / sizeof(float));
    const cl_uint sq2 = (cl_uint)(src_q->nb[2]    / sizeof(float));
    const cl_uint sq3 = (cl_uint)(src_q->nb[3]    / sizeof(float));
    const cl_uint sk1 = (cl_uint)(src_k->nb[1]    / sizeof(float));
    const cl_uint sk2 = (cl_uint)(src_k->nb[2]    / sizeof(float));
    const cl_uint sk3 = (cl_uint)(src_k->nb[3]    / sizeof(float));
    const cl_uint sv1 = (cl_uint)(src_v->nb[1]    / sizeof(float));
    const cl_uint sv2 = (cl_uint)(src_v->nb[2]    / sizeof(float));
    const cl_uint sv3 = (cl_uint)(src_v->nb[3]    / sizeof(float));
    const cl_uint sb1 = (cl_uint)(src_beta->nb[1] / sizeof(float));
    const cl_uint sb2 = (cl_uint)(src_beta->nb[2] / sizeof(float));
    const cl_uint sb3 = (cl_uint)(src_beta->nb[3] / sizeof(float));

    const cl_uint H_k = (cl_uint) src_q->ne[1];
    const cl_uint rq3 = (cl_uint)(src_v->ne[3] / src_q->ne[3]);

    const float scale = 1.0f / sqrtf((float) S_v);

    ggml_tensor_extra_cl * extra_q     = (ggml_tensor_extra_cl *) src_q->extra;
    ggml_tensor_extra_cl * extra_k     = (ggml_tensor_extra_cl *) src_k->extra;
    ggml_tensor_extra_cl * extra_v     = (ggml_tensor_extra_cl *) src_v->extra;
    ggml_tensor_extra_cl * extra_g     = (ggml_tensor_extra_cl *) src_g->extra;
    ggml_tensor_extra_cl * extra_beta  = (ggml_tensor_extra_cl *) src_beta->extra;
    ggml_tensor_extra_cl * extra_state = (ggml_tensor_extra_cl *) src_state->extra;
    ggml_tensor_extra_cl * extra_dst   = (ggml_tensor_extra_cl *) dst->extra;

    const cl_ulong off_q     = extra_q->offset     + src_q->view_offs;
    const cl_ulong off_k     = extra_k->offset     + src_k->view_offs;
    const cl_ulong off_v     = extra_v->offset     + src_v->view_offs;
    const cl_ulong off_g     = extra_g->offset     + src_g->view_offs;
    const cl_ulong off_beta  = extra_beta->offset  + src_beta->view_offs;
    const cl_ulong off_state = extra_state->offset + src_state->view_offs;
    const cl_ulong off_dst   = extra_dst->offset   + dst->view_offs;

    // Snapshot destination: the dst tail (slot stride = one full state set), or
    // the recurrent cache when the cpy was fused. The kernel indexes slots in
    // floats with a uint; the matcher already rejected anything that overflows.
    cl_mem   snap_mem         = extra_dst->data_device;
    cl_ulong off_snap         = off_dst + (cl_ulong) s_off * sizeof(float);
    cl_uint  snap_slot_stride = S_v * S_v * H_v * n_seqs;
    if (cache != nullptr && cache->view != nullptr) {
        ggml_tensor_extra_cl * extra_cache = (ggml_tensor_extra_cl *) cache->view->extra;
        GGML_ASSERT(extra_cache);
        snap_mem         = extra_cache->data_device;
        off_snap         = extra_cache->offset + cache->view->view_offs;
        snap_slot_stride = (cl_uint) cache->slot_stride;
    }

    // Input state: the [S_v, S_v, H_v, n_seqs] tensor, or the cache rows ids[seq]
    // when the get_rows was fused (row stride 0 tells the kernel which).
    cl_mem   state_mem        = extra_state->data_device;
    cl_ulong off_state_in     = off_state;
    cl_mem   rows_mem         = extra_state->data_device;
    cl_ulong off_rows         = 0;
    cl_ulong state_row_stride = 0;
    if (cache != nullptr && cache->state_ids != nullptr) {
        ggml_tensor_extra_cl * extra_rows = (ggml_tensor_extra_cl *) cache->state_rows->extra;
        ggml_tensor_extra_cl * extra_ids  = (ggml_tensor_extra_cl *) cache->state_ids->extra;
        GGML_ASSERT(extra_rows && extra_ids);
        state_mem        = extra_rows->data_device;
        off_state_in     = extra_rows->offset + cache->state_rows->view_offs;
        rows_mem         = extra_ids->data_device;
        off_rows         = extra_ids->offset + cache->state_ids->view_offs;
        state_row_stride = cache->state_row_stride;
    }
    if (tail_state != nullptr) {
        state_mem        = tail_state;
        off_state_in     = off_tail_state;
        state_row_stride = 0;
    }

    int idx = 0;
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &extra_q->data_device));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_q));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &extra_k->data_device));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_k));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &extra_v->data_device));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_v));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &extra_g->data_device));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_g));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &extra_beta->data_device));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_beta));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &state_mem));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_state_in));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &extra_dst->data_device));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_dst));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &H_v));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &n_tokens));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &n_seqs));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &s_off));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sq1));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sq2));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sq3));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sk1));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sk2));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sk3));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sv1));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sv2));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sv3));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sb1));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sb2));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sb3));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &H_k));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &rq3));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(float),    &scale));
    if (replay) {
        const ggml_tensor * src_pk  = dst->src[6];
        const ggml_tensor * src_pv  = dst->src[7];
        const ggml_tensor * src_pgb = dst->src[8];
        const ggml_tensor * src_rep = dst->src[9];

        GGML_ASSERT(src_pk  && src_pk->extra);
        GGML_ASSERT(src_pv  && src_pv->extra);
        GGML_ASSERT(src_pgb && src_pgb->extra);
        GGML_ASSERT(src_rep && src_rep->extra);

        const ggml_tensor_extra_cl * extra_pk  = (const ggml_tensor_extra_cl *) src_pk->extra;
        const ggml_tensor_extra_cl * extra_pv  = (const ggml_tensor_extra_cl *) src_pv->extra;
        const ggml_tensor_extra_cl * extra_pgb = (const ggml_tensor_extra_cl *) src_pgb->extra;
        const ggml_tensor_extra_cl * extra_rep = (const ggml_tensor_extra_cl *) src_rep->extra;

        const cl_ulong off_pk  = extra_pk->offset  + src_pk->view_offs;
        const cl_ulong off_pv  = extra_pv->offset  + src_pv->view_offs;
        const cl_ulong off_pgb = extra_pgb->offset + src_pgb->view_offs;
        const cl_ulong off_rep = extra_rep->offset + src_rep->view_offs;

        const cl_ulong spk1 = src_pk->nb[1]  / sizeof(float);
        const cl_ulong spk2 = src_pk->nb[2]  / sizeof(float);
        const cl_ulong spk3 = src_pk->nb[3]  / sizeof(float);
        const cl_ulong spv1 = src_pv->nb[1]  / sizeof(float);
        const cl_ulong spv2 = src_pv->nb[2]  / sizeof(float);
        const cl_ulong spv3 = src_pv->nb[3]  / sizeof(float);
        const cl_ulong spg1 = src_pgb->nb[1] / sizeof(float);
        const cl_ulong spg2 = src_pgb->nb[2] / sizeof(float);
        const cl_ulong spg3 = src_pgb->nb[3] / sizeof(float);

        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &n_pend));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &keep));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &extra_pk->data_device));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_pk));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &spk1));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &spk2));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &spk3));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &extra_pv->data_device));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_pv));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &spv1));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &spv2));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &spv3));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &extra_pgb->data_device));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_pgb));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &spg1));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &spg2));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &spg3));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &extra_rep->data_device));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_rep));
    }
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),    &K));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &snap_mem));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_snap));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &snap_slot_stride));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &rows_mem));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_rows));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &state_row_stride));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &t0));

    // Subgroup size is 64 for Adreno and 32 for Intel
    const int sg_size = backend_ctx->gpu_family == GPU_FAMILY::ADRENO ? 64 : backend_ctx->gpu_family == GPU_FAMILY::INTEL ? 32 : -1;
    if (sg_size < 0) {
        GGML_LOG_ERROR("Unsupported GPU Family: only Adreno and Intel are supported.\n");
        exit(1);
    }

    // Same helper the programs were compiled with -- these two were previously
    // hand-kept copies of one heuristic, and a mismatch silently launches a kernel
    // at the wrong geometry.
    const int lanes_per_column = ggml_opencl_gdn_lanes_per_column((int) S_v, sg_size, cpl, tgpp, narrow_shard);

    // Max workgroup size for Adreno 750 is 1024
    const int wg_size = sg_size * spw;

    GGML_ASSERT(lanes_per_column >= 1);
    GGML_ASSERT(((lanes_per_column & (lanes_per_column - 1)) == 0));
    GGML_ASSERT(((int)S_v % lanes_per_column) == 0);
    GGML_ASSERT((sg_size % lanes_per_column) == 0);

    const int cols_per_wg = spw * (sg_size / lanes_per_column) * cpl;
    GGML_ASSERT(cols_per_wg > 0);
    GGML_ASSERT(((int)S_v % cols_per_wg) == 0);

    size_t global_work_size[3];
    size_t local_work_size[3];

    global_work_size[0] = (size_t) H_v * (size_t) wg_size;
    global_work_size[1] = (size_t) n_seqs;
    global_work_size[2] = (size_t) S_v / (size_t) cols_per_wg;

    local_work_size[0]  = (size_t) wg_size;
    local_work_size[1]  = 1;
    local_work_size[2]  = 1;

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

// Chunkwise (WY) prefill: whole 64-token chunks through kernel_gdn_chunk_prep +
// kernel_gdn_chunk_scan, then the recurrent kernel finishes the tail (the tokens past
// the last whole chunk, plus the last K tokens when snapshots are wanted, since only
// the recurrent kernel writes per-token states).
void ggml_cl_gated_delta_net_impl(ggml_backend_t backend, ggml_tensor * dst,
                                         const ggml_opencl_gdn_fused_cache * cache) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

    const ggml_tensor * src_q     = dst->src[0];
    const ggml_tensor * src_k     = dst->src[1];
    const ggml_tensor * src_v     = dst->src[2];
    const ggml_tensor * src_g     = dst->src[3];
    const ggml_tensor * src_beta  = dst->src[4];
    const ggml_tensor * src_state = dst->src[5];

    const int64_t S_v      = src_v->ne[0];
    const int64_t H_v      = src_v->ne[1];
    const int64_t n_tokens = src_v->ne[2];
    const int64_t n_seqs   = src_v->ne[3];
    const int64_t K        = ggml_get_op_params_i32(dst, 0);
    const bool    kda      = src_g->ne[0] == S_v;

    // At least two chunks: a single chunk does not amortise the prep (Adreno 840, 32 heads: 64
    // tokens 1.45 -> 1.73 ms, 256 tokens 5.84 -> 5.15 ms).
    const int64_t CH = 64;
    int64_t n_full = 0;
    // Not with replay: the pending tokens have to run before the first chunk, and only the recurrent
    // kernel replays them.
    if (backend_ctx->gdn_chunk && backend_ctx->glu.kernel_gdn_chunk_scan != nullptr && S_v == 128 && !kda &&
        dst->src[6] == nullptr) {
        const int64_t reserve = K > 1 ? K : 0;
        if (n_tokens - reserve >= 2 * CH) {
            n_full = ((n_tokens - reserve) / CH) * CH;
        }
    }
    if (n_full == 0) {
        ggml_cl_gated_delta_net_recurrent(backend, dst, cache, 0, nullptr, 0);
        return;
    }

    const int64_t n_chunks = n_full / CH;
    const int64_t n_tail   = n_tokens - n_full;
    const int64_t n_ch     = n_chunks * H_v * n_seqs;

    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("ggml_opencl: GDN_CHUNK ON: n_tokens=%lld n_full=%lld n_tail=%lld H_v=%lld ncol=%d\n",
                      (long long) n_tokens, (long long) n_full, (long long) n_tail, (long long) H_v,
                      backend_ctx->gdn_chunk_ncol);
    }

    // scratch: W, Qg, Kg, U, Kb, Qb (S_v*64 floats each), P (64*64), gamma (1) per chunk-head
    const cl_ulong sz_mat = (cl_ulong) n_ch * S_v * CH * sizeof(float);
    const cl_ulong sz_p   = (cl_ulong) n_ch * CH * CH * sizeof(float);
    const cl_ulong off_w = 0, off_qg = sz_mat, off_kg = 2 * sz_mat, off_u = 3 * sz_mat, off_kb = 4 * sz_mat, off_qb = 5 * sz_mat;
    const cl_ulong off_p = 6 * sz_mat;
    const cl_ulong off_gamma = off_p + sz_p;
    backend_ctx->prealloc_gdn_chunk.allocate(backend_ctx->context, off_gamma + ((cl_ulong) n_ch * sizeof(float) + 255) / 256 * 256);
    const size_t state_bytes = (size_t) S_v * S_v * H_v * n_seqs * sizeof(float);
    if (n_tail > 0) {
        backend_ctx->prealloc_gdn_state.allocate(backend_ctx->context, state_bytes);
    }

    ggml_tensor_extra_cl * extra_q     = (ggml_tensor_extra_cl *) src_q->extra;
    ggml_tensor_extra_cl * extra_k     = (ggml_tensor_extra_cl *) src_k->extra;
    ggml_tensor_extra_cl * extra_v     = (ggml_tensor_extra_cl *) src_v->extra;
    ggml_tensor_extra_cl * extra_g     = (ggml_tensor_extra_cl *) src_g->extra;
    ggml_tensor_extra_cl * extra_beta  = (ggml_tensor_extra_cl *) src_beta->extra;
    ggml_tensor_extra_cl * extra_state = (ggml_tensor_extra_cl *) src_state->extra;
    ggml_tensor_extra_cl * extra_dst   = (ggml_tensor_extra_cl *) dst->extra;

    const cl_ulong off_q     = extra_q->offset     + src_q->view_offs;
    const cl_ulong off_k     = extra_k->offset     + src_k->view_offs;
    const cl_ulong off_v     = extra_v->offset     + src_v->view_offs;
    const cl_ulong off_g     = extra_g->offset     + src_g->view_offs;
    const cl_ulong off_beta  = extra_beta->offset  + src_beta->view_offs;
    const cl_ulong off_dst   = extra_dst->offset   + dst->view_offs;

    const cl_uint H_v_u = (cl_uint) H_v;
    const cl_uint H_k   = (cl_uint) src_q->ne[1];
    const cl_uint rq3   = (cl_uint)(src_v->ne[3] / src_q->ne[3]);
    // v-heads h and h + H_k share k-head h: one prep workgroup serves both when H_v == 2 H_k
    const cl_uint hpair = (H_v_u == 2 * H_k) ? 2 : 1;
    const cl_uint n_chunks_u = (cl_uint) n_chunks;
    const cl_uint n_tokens_u = (cl_uint) n_tokens;
    const cl_uint sq1 = (cl_uint)(src_q->nb[1] / sizeof(float)), sq2 = (cl_uint)(src_q->nb[2] / sizeof(float)), sq3 = (cl_uint)(src_q->nb[3] / sizeof(float));
    const cl_uint sk1 = (cl_uint)(src_k->nb[1] / sizeof(float)), sk2 = (cl_uint)(src_k->nb[2] / sizeof(float)), sk3 = (cl_uint)(src_k->nb[3] / sizeof(float));
    const cl_uint sv1 = (cl_uint)(src_v->nb[1] / sizeof(float)), sv2 = (cl_uint)(src_v->nb[2] / sizeof(float)), sv3 = (cl_uint)(src_v->nb[3] / sizeof(float));
    const cl_uint sb1 = (cl_uint)(src_beta->nb[1] / sizeof(float)), sb2 = (cl_uint)(src_beta->nb[2] / sizeof(float)), sb3 = (cl_uint)(src_beta->nb[3] / sizeof(float));
    const float scale = 1.0f / sqrtf((float) S_v);

    cl_mem scr = backend_ctx->prealloc_gdn_chunk.buffer;

    {
        cl_kernel kernel = backend_ctx->glu.kernel_gdn_chunk_prep;
        int idx = 0;
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &extra_q->data_device));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_q));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &extra_k->data_device));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_k));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &extra_v->data_device));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_v));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &extra_g->data_device));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_g));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &extra_beta->data_device));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_beta));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &scr));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_w));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_qg));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_kg));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_u));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_p));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_gamma));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_kb));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_qb));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &H_v_u));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &H_k));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &hpair));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &n_chunks_u));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &rq3));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sq1));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sq2));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sq3));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sk1));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sk2));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sk3));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sv1));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sv2));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sv3));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sb1));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sb2));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sb3));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(float),    &scale));

        size_t global_work_size[3] = { (size_t) n_chunks * CH, (size_t) (H_v / hpair), (size_t) n_seqs };
        size_t local_work_size[3]  = { (size_t) CH, 1, 1 };
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    }

    // input state: the state tensor, or the cache rows ids[seq] when the get_rows was fused
    cl_mem   state_mem        = extra_state->data_device;
    cl_ulong off_state_in     = extra_state->offset + src_state->view_offs;
    cl_mem   rows_mem         = extra_state->data_device;
    cl_ulong off_rows         = 0;
    cl_ulong state_row_stride = 0;
    if (cache != nullptr && cache->state_ids != nullptr) {
        ggml_tensor_extra_cl * extra_rows = (ggml_tensor_extra_cl *) cache->state_rows->extra;
        ggml_tensor_extra_cl * extra_ids  = (ggml_tensor_extra_cl *) cache->state_ids->extra;
        GGML_ASSERT(extra_rows && extra_ids);
        state_mem        = extra_rows->data_device;
        off_state_in     = extra_rows->offset + cache->state_rows->view_offs;
        rows_mem         = extra_ids->data_device;
        off_rows         = extra_ids->offset + cache->state_ids->view_offs;
        state_row_stride = cache->state_row_stride;
    }

    // output state: the tail scratch, or (no tail, so K == 1) the final-state slot
    cl_mem   sout_mem = backend_ctx->prealloc_gdn_state.buffer;
    cl_ulong off_sout = 0;
    if (n_tail == 0) {
        sout_mem = extra_dst->data_device;
        off_sout = off_dst + (cl_ulong) S_v * H_v * n_tokens * n_seqs * sizeof(float);
        if (cache != nullptr && cache->view != nullptr) {
            ggml_tensor_extra_cl * extra_cache = (ggml_tensor_extra_cl *) cache->view->extra;
            GGML_ASSERT(extra_cache);
            sout_mem = extra_cache->data_device;
            off_sout = extra_cache->offset + cache->view->view_offs;
        }
    }

    {
        cl_kernel kernel = backend_ctx->glu.kernel_gdn_chunk_scan;
        int idx = 0;
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &scr));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_w));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_qg));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_kg));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_u));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_p));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_gamma));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &state_mem));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_state_in));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &rows_mem));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_rows));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &state_row_stride));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &extra_dst->data_device));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_dst));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &sout_mem));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_sout));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &H_v_u));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &n_tokens_u));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &n_chunks_u));

        size_t global_work_size[3] = { (size_t) (S_v / backend_ctx->gdn_chunk_ncol) * CH, (size_t) H_v, (size_t) n_seqs };
        size_t local_work_size[3]  = { (size_t) CH, 1, 1 };
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    }

    if (n_tail > 0) {
        ggml_cl_gated_delta_net_recurrent(backend, dst, cache, (cl_uint) n_full, backend_ctx->prealloc_gdn_state.buffer, 0);
    }
}
