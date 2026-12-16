#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable

#define QK_K 256
#define K_SCALE_SIZE 12
#define N_SIMDGROUP 4
#define SIMDGROUP_WIDTH 64

inline void get_scale_min_k4(
    int j,
    global const uchar * q,
    uchar * d,
    uchar * m
) {
    if (j < 4) {
        *d = q[j]   & 63;
        *m = q[j+4] & 63;
    } else {
        *d = (q[j+4] & 0x0F) | ((q[j-4] & 0xC0) >> 2);
        *m = ((q[j+4] >> 4) & 0x0F) | ((q[j]   & 0xC0) >> 2);
    }
}

static inline float8 q4_k_to_fp32_packed8(ushort2 q4x8, float scale, float minv) {
    float8 fp32x8;
    fp32x8.s0 = (q4x8.s0 & 0x000F) * scale - minv;
    fp32x8.s1 = ((q4x8.s0 & 0x00F0) >> 4) * scale - minv;
    fp32x8.s2 = ((q4x8.s0 & 0x0F00) >> 8) * scale - minv;
    fp32x8.s3 = ((q4x8.s0 & 0xF000) >> 12) * scale - minv;
    fp32x8.s4 = (q4x8.s1 & 0x000F) * scale - minv;
    fp32x8.s5 = ((q4x8.s1 & 0x00F0) >> 4) * scale - minv;
    fp32x8.s6 = ((q4x8.s1 & 0x0F00) >> 8) * scale - minv;
    fp32x8.s7 = ((q4x8.s1 & 0xF000) >> 12) * scale - minv;
    return fp32x8;
}

__attribute__((qcom_reqd_sub_group_size("half")))
__kernel void kernel_gemv_moe_q4_k_f32_ns(
    __global uint *         src0_q,
    __global half *         src0_d,
    __global half *         src0_dm,
    __global uchar *        src0_s,
    __read_only image1d_buffer_t src1,
    __global uint *         src2,
    __global float *        dst,
    ulong                   offsetd,
    int                     ne00,
    int                     ne01,
    int                     ne11,
    int                     ne20,
    int                     ids_stride
) {
    uint i01  = get_global_id(0);
    uint i20  = get_global_id(2);
    uint sgid = get_local_id(1);
    uint slid = get_sub_group_local_id();

    const bool row_valid = i01 < (uint)ne01;

    // i20 runs over n_tokens x n_expert_used routings; src1 has ne11 = 1 (shared input)
    // or ne20 rows per token
    uint i11 = (i20 / ne20) * ne11 + (i20 % ne20) % ne11;

    uint expert_id = src2[(i20 / ne20) * ids_stride + i20 % ne20];
    if ((int)expert_id == -1) { // skipped slot, the dst row is zeroed by kernel_moe_zero_dst
        return;
    }

    int num_superblocks = ne00 / QK_K;
    const uint num_subblocks = row_valid ? ne00 / 32 : 0;
    int scales_per_row = num_superblocks * K_SCALE_SIZE;

    // Expert offsets in the transposed noshuffle layout
    uint expert_q_offset = expert_id * (ne00 / 8) * ne01;
    uint expert_d_offset = expert_id * num_superblocks * ne01;

    __private float sum = 0.0f;

    // Loop over sub-blocks of 32 elements, N_SIMDGROUP sub-blocks per iter
    for (uint ib = sgid; ib < num_subblocks; ib += N_SIMDGROUP) {
        uint sb = ib / 8;
        uint j  = ib % 8;

        // Load d and dmin for this super-block
        half d_val   = src0_d[expert_d_offset + sb * ne01 + i01];
        half dm_val  = src0_dm[expert_d_offset + sb * ne01 + i01];

        // Load sub-block scale and min
        global const uchar * sc = src0_s + (expert_id * ne01 + i01) * scales_per_row + sb * K_SCALE_SIZE;
        uchar sv, mn;
        get_scale_min_k4(j, sc, &sv, &mn);

        float scale = (float)d_val * (float)sv;
        float minv  = (float)dm_val * (float)mn;

        // Load 4 uints of quants (32 nibbles = 32 elements)
        uint q_base = expert_q_offset + ib * ne01 * 4 + i01;

        uint4 regQ;
        regQ.s0 = src0_q[q_base];
        regQ.s1 = src0_q[q_base + ne01];
        regQ.s2 = src0_q[q_base + ne01 * 2];
        regQ.s3 = src0_q[q_base + ne01 * 3];

        // Load activations: 32 floats = 8 float4s
        uint y_offset = i11 * ne00 / 4 + ib * 8;

        float8 fp32x8 = q4_k_to_fp32_packed8(as_ushort2(regQ.s0), scale, minv);

        float4 shared_y4;
        shared_y4 = read_imagef(src1, (y_offset + 0));
        float4 acc = shared_y4 * fp32x8.lo;

        shared_y4 = read_imagef(src1, (y_offset + 1));
        acc += shared_y4 * fp32x8.hi;

        fp32x8 = q4_k_to_fp32_packed8(as_ushort2(regQ.s1), scale, minv);

        shared_y4 = read_imagef(src1, (y_offset + 2));
        acc += shared_y4 * fp32x8.lo;

        shared_y4 = read_imagef(src1, (y_offset + 3));
        acc += shared_y4 * fp32x8.hi;

        fp32x8 = q4_k_to_fp32_packed8(as_ushort2(regQ.s2), scale, minv);

        shared_y4 = read_imagef(src1, (y_offset + 4));
        acc += shared_y4 * fp32x8.lo;

        shared_y4 = read_imagef(src1, (y_offset + 5));
        acc += shared_y4 * fp32x8.hi;

        fp32x8 = q4_k_to_fp32_packed8(as_ushort2(regQ.s3), scale, minv);

        shared_y4 = read_imagef(src1, (y_offset + 6));
        acc += shared_y4 * fp32x8.lo;

        shared_y4 = read_imagef(src1, (y_offset + 7));
        acc += shared_y4 * fp32x8.hi;

        sum += ((acc.s0 + acc.s1) + (acc.s2 + acc.s3));
    }

    // reduction in local memory, assumes #subgroups=4
    __local float reduceLM[SIMDGROUP_WIDTH * (N_SIMDGROUP - 1)];
    if (sgid == 1) reduceLM[SIMDGROUP_WIDTH * 0 + slid] = sum;
    if (sgid == 2) reduceLM[SIMDGROUP_WIDTH * 1 + slid] = sum;
    if (sgid == 3) reduceLM[SIMDGROUP_WIDTH * 2 + slid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sgid == 0) sum += reduceLM[SIMDGROUP_WIDTH * 0 + slid];
    if (sgid == 0) sum += reduceLM[SIMDGROUP_WIDTH * 1 + slid];
    if (sgid == 0) sum += reduceLM[SIMDGROUP_WIDTH * 2 + slid];

    // 1 output per thread in subgroup 0
    if (sgid == 0 && row_valid) {
        dst = dst + (offsetd >> 2);
        dst[i01 + i20 * ne01] = sum;
    }
}

// --- Weight-as-texture variant of kernel_gemv_moe_q4_k_f32_ns ------------------
// Byte-identical math; the only change is that the q4_K nibble plane is read
// through an image1d_buffer (read_imageui -> texture/L1 cache) instead of a plain
// __global uint buffer. Dense decode GEMVs (gemv_noshuffle_*) and the MoE prefill
// dp4a GEMMs already read weights this way; the MoE decode GEMV was the one path
// still on a host buffer. src0_q is the same CL_R/UINT32 q_img used by prefill
// (1 uint/texel, index == the buffer uint index). Opt-in: GGML_OPENCL_MOE_DECODE_WIMG.
__attribute__((qcom_reqd_sub_group_size("half")))
__kernel void kernel_gemv_moe_q4_k_f32_ns_wimg(
    __read_only image1d_buffer_t src0_q,
    __global half *         src0_d,
    __global half *         src0_dm,
    __global uchar *        src0_s,
    __read_only image1d_buffer_t src1,
    __global uint *         src2,
    __global float *        dst,
    ulong                   offsetd,
    int                     ne00,
    int                     ne01,
    int                     ne11,
    int                     ne20,
    int                     ids_stride
) {
    uint i01  = get_global_id(0);
    uint i20  = get_global_id(2);
    uint sgid = get_local_id(1);
    uint slid = get_sub_group_local_id();

    const bool row_valid = i01 < (uint)ne01;

    // i20 runs over n_tokens x n_expert_used routings; src1 has ne11 = 1 (shared input)
    // or ne20 rows per token
    uint i11 = (i20 / ne20) * ne11 + (i20 % ne20) % ne11;

    uint expert_id = src2[(i20 / ne20) * ids_stride + i20 % ne20];
    if ((int)expert_id == -1) { // skipped slot, the dst row is zeroed by kernel_moe_zero_dst
        return;
    }

    int num_superblocks = ne00 / QK_K;
    const uint num_subblocks = row_valid ? ne00 / 32 : 0;
    int scales_per_row = num_superblocks * K_SCALE_SIZE;

    uint expert_q_offset = expert_id * (ne00 / 8) * ne01;
    uint expert_d_offset = expert_id * num_superblocks * ne01;

    __private float sum = 0.0f;

    for (uint ib = sgid; ib < num_subblocks; ib += N_SIMDGROUP) {
        uint sb = ib / 8;
        uint j  = ib % 8;

        half d_val   = src0_d[expert_d_offset + sb * ne01 + i01];
        half dm_val  = src0_dm[expert_d_offset + sb * ne01 + i01];

        global const uchar * sc = src0_s + (expert_id * ne01 + i01) * scales_per_row + sb * K_SCALE_SIZE;
        uchar sv, mn;
        get_scale_min_k4(j, sc, &sv, &mn);

        float scale = (float)d_val * (float)sv;
        float minv  = (float)dm_val * (float)mn;

        uint q_base = expert_q_offset + ib * ne01 * 4 + i01;

        uint4 regQ;
        regQ.s0 = read_imageui(src0_q, (int)(q_base)).x;
        regQ.s1 = read_imageui(src0_q, (int)(q_base + ne01)).x;
        regQ.s2 = read_imageui(src0_q, (int)(q_base + ne01 * 2)).x;
        regQ.s3 = read_imageui(src0_q, (int)(q_base + ne01 * 3)).x;

        uint y_offset = i11 * ne00 / 4 + ib * 8;

        float8 fp32x8 = q4_k_to_fp32_packed8(as_ushort2(regQ.s0), scale, minv);

        float4 shared_y4;
        shared_y4 = read_imagef(src1, (y_offset + 0));
        float4 acc = shared_y4 * fp32x8.lo;

        shared_y4 = read_imagef(src1, (y_offset + 1));
        acc += shared_y4 * fp32x8.hi;

        fp32x8 = q4_k_to_fp32_packed8(as_ushort2(regQ.s1), scale, minv);

        shared_y4 = read_imagef(src1, (y_offset + 2));
        acc += shared_y4 * fp32x8.lo;

        shared_y4 = read_imagef(src1, (y_offset + 3));
        acc += shared_y4 * fp32x8.hi;

        fp32x8 = q4_k_to_fp32_packed8(as_ushort2(regQ.s2), scale, minv);

        shared_y4 = read_imagef(src1, (y_offset + 4));
        acc += shared_y4 * fp32x8.lo;

        shared_y4 = read_imagef(src1, (y_offset + 5));
        acc += shared_y4 * fp32x8.hi;

        fp32x8 = q4_k_to_fp32_packed8(as_ushort2(regQ.s3), scale, minv);

        shared_y4 = read_imagef(src1, (y_offset + 6));
        acc += shared_y4 * fp32x8.lo;

        shared_y4 = read_imagef(src1, (y_offset + 7));
        acc += shared_y4 * fp32x8.hi;

        sum += ((acc.s0 + acc.s1) + (acc.s2 + acc.s3));
    }

    __local float reduceLM[SIMDGROUP_WIDTH * (N_SIMDGROUP - 1)];
    if (sgid == 1) reduceLM[SIMDGROUP_WIDTH * 0 + slid] = sum;
    if (sgid == 2) reduceLM[SIMDGROUP_WIDTH * 1 + slid] = sum;
    if (sgid == 3) reduceLM[SIMDGROUP_WIDTH * 2 + slid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sgid == 0) sum += reduceLM[SIMDGROUP_WIDTH * 0 + slid];
    if (sgid == 0) sum += reduceLM[SIMDGROUP_WIDTH * 1 + slid];
    if (sgid == 0) sum += reduceLM[SIMDGROUP_WIDTH * 2 + slid];

    if (sgid == 0 && row_valid) {
        dst = dst + (offsetd >> 2);
        dst[i01 + i20 * ne01] = sum;
    }
}

// --- Fused combined-gate_up MoE GEMV + GLU epilogue ----------------------------
// Gemma-4 (and similar) MoE FFNs fuse the gate and up projections into a SINGLE
// expert weight `ffn_gate_up_exps` of width 2*n_ff (rows [0,n_ff) = gate,
// [n_ff,2*n_ff) = up). The graph is {MUL_MAT_ID, VIEW(gate), VIEW(up), GLU}: one
// mul_mat_id over the combined weight, then a GLU on the two row-halves. The
// per-op path materializes the full 2*n_ff-wide intermediate to global and the
// GLU re-reads it. This kernel folds the GLU into the GEMV epilogue: each WI
// computes BOTH dot products (output row i01 = gate row i01 and up row i01+n_ff
// of the same expert weight), applies the GLU activation, and writes only the
// n_ff-wide result -> one dispatch, no 2*n_ff intermediate, half the dst writes.
// The two dot products each accumulate in the SAME per-subblock and cross-
// subgroup order as the standalone kernel_gemv_moe_q4_k_f32_ns, and the GLU
// formula is the exact scalar expression from kernels/glu.cl, so the output is
// BYTE-IDENTICAL to the per-op mul_mat_id + glu path.
//   glu_op: REGLU=0, GEGLU=1, SWIGLU=2, GEGLU_ERF=4, GEGLU_QUICK=5 (ggml_glu_op).
#define GLU_GEGLU_COEF_A      0.044715f
#define GLU_SQRT_2_OVER_PI    0.79788456080286535587989211986876f
#define GLU_SQRT_2_INV        0.70710678118654752440084436210484f
#define GLU_QUICK_COEF       -1.702f

static inline float moe_glu_apply(int glu_op, float g, float u) {
    float act;
    if (glu_op == 1) {        // GEGLU (tanh-approx gelu)
        act = 0.5f*g*(1.0f + tanh(GLU_SQRT_2_OVER_PI*g*(1.0f + GLU_GEGLU_COEF_A*g*g)));
    } else if (glu_op == 2) { // SWIGLU (silu)
        act = g / (1.0f + exp(-g));
    } else if (glu_op == 0) { // REGLU
        return g*u*(g > 0.0f);
    } else if (glu_op == 4) { // GEGLU_ERF
        act = 0.5f*g*(1.0f + erf(g*GLU_SQRT_2_INV));
    } else {                  // GEGLU_QUICK (glu_op == 5)
        act = g*(1.0f/(1.0f + exp(GLU_QUICK_COEF*g)));
    }
    return act*u;
}

// Same body as MOE_Q4K_ROW_DOT below, but with the weight base pointers passed in, for
// the separate gate/up MoE FFN where the two projections are distinct tensors of the
// same shape. Row is always i01 (each weight has ne01 = n_ff rows), so the expert and
// scale offsets are the same expressions - only the four base pointers differ.
#define MOE_Q4K_ROW_DOT_W(SUM, Q, D, DM, S)                                                  \
    for (uint ib = sgid; ib < num_subblocks; ib += N_SIMDGROUP) {                            \
        uint sb = ib / 8;                                                                    \
        uint j  = ib % 8;                                                                    \
        half d_val  = D[expert_d_offset + sb * ne01 + i01];                                  \
        half dm_val = DM[expert_d_offset + sb * ne01 + i01];                                 \
        global const uchar * sc = S + ((uint)expert_id * ne01 + i01) * scales_per_row + sb * K_SCALE_SIZE; \
        uchar sv, mn;                                                                        \
        get_scale_min_k4(j, sc, &sv, &mn);                                                   \
        float scale = (float)d_val * (float)sv;                                              \
        float minv  = (float)dm_val * (float)mn;                                             \
        uint q_base = expert_q_offset + ib * ne01 * 4 + i01;                                 \
        uint4 regQ;                                                                          \
        regQ.s0 = Q[q_base];                                                                 \
        regQ.s1 = Q[q_base + ne01];                                                          \
        regQ.s2 = Q[q_base + ne01 * 2];                                                      \
        regQ.s3 = Q[q_base + ne01 * 3];                                                      \
        uint y_offset = i11 * ne00 / 4 + ib * 8;                                             \
        float8 fp32x8 = q4_k_to_fp32_packed8(as_ushort2(regQ.s0), scale, minv);             \
        float4 shared_y4;                                                                    \
        shared_y4 = read_imagef(src1, (y_offset + 0)); float4 acc = shared_y4 * fp32x8.lo;   \
        shared_y4 = read_imagef(src1, (y_offset + 1)); acc += shared_y4 * fp32x8.hi;         \
        fp32x8 = q4_k_to_fp32_packed8(as_ushort2(regQ.s1), scale, minv);                     \
        shared_y4 = read_imagef(src1, (y_offset + 2)); acc += shared_y4 * fp32x8.lo;         \
        shared_y4 = read_imagef(src1, (y_offset + 3)); acc += shared_y4 * fp32x8.hi;         \
        fp32x8 = q4_k_to_fp32_packed8(as_ushort2(regQ.s2), scale, minv);                     \
        shared_y4 = read_imagef(src1, (y_offset + 4)); acc += shared_y4 * fp32x8.lo;         \
        shared_y4 = read_imagef(src1, (y_offset + 5)); acc += shared_y4 * fp32x8.hi;         \
        fp32x8 = q4_k_to_fp32_packed8(as_ushort2(regQ.s3), scale, minv);                     \
        shared_y4 = read_imagef(src1, (y_offset + 6)); acc += shared_y4 * fp32x8.lo;         \
        shared_y4 = read_imagef(src1, (y_offset + 7)); acc += shared_y4 * fp32x8.hi;         \
        SUM += ((acc.s0 + acc.s1) + (acc.s2 + acc.s3));                                      \
    }

// One row's dot product, identical body to the standalone kernel above. ROW is the
// physical weight row (0..ne01-1); SUM is the float accumulator for this subgroup.
#define MOE_Q4K_ROW_DOT(SUM, ROW)                                                            \
    for (uint ib = sgid; ib < num_subblocks; ib += N_SIMDGROUP) {                            \
        uint sb = ib / 8;                                                                    \
        uint j  = ib % 8;                                                                    \
        half d_val  = src0_d[expert_d_offset + sb * ne01 + (ROW)];                           \
        half dm_val = src0_dm[expert_d_offset + sb * ne01 + (ROW)];                          \
        global const uchar * sc = src0_s + ((uint)expert_id * ne01 + (ROW)) * scales_per_row + sb * K_SCALE_SIZE; \
        uchar sv, mn;                                                                        \
        get_scale_min_k4(j, sc, &sv, &mn);                                                   \
        float scale = (float)d_val * (float)sv;                                              \
        float minv  = (float)dm_val * (float)mn;                                             \
        uint q_base = expert_q_offset + ib * ne01 * 4 + (ROW);                               \
        uint4 regQ;                                                                          \
        regQ.s0 = src0_q[q_base];                                                            \
        regQ.s1 = src0_q[q_base + ne01];                                                     \
        regQ.s2 = src0_q[q_base + ne01 * 2];                                                 \
        regQ.s3 = src0_q[q_base + ne01 * 3];                                                 \
        uint y_offset = i11 * ne00 / 4 + ib * 8;                                             \
        float8 fp32x8 = q4_k_to_fp32_packed8(as_ushort2(regQ.s0), scale, minv);             \
        float4 shared_y4;                                                                    \
        shared_y4 = read_imagef(src1, (y_offset + 0)); float4 acc = shared_y4 * fp32x8.lo;   \
        shared_y4 = read_imagef(src1, (y_offset + 1)); acc += shared_y4 * fp32x8.hi;         \
        fp32x8 = q4_k_to_fp32_packed8(as_ushort2(regQ.s1), scale, minv);                     \
        shared_y4 = read_imagef(src1, (y_offset + 2)); acc += shared_y4 * fp32x8.lo;         \
        shared_y4 = read_imagef(src1, (y_offset + 3)); acc += shared_y4 * fp32x8.hi;         \
        fp32x8 = q4_k_to_fp32_packed8(as_ushort2(regQ.s2), scale, minv);                     \
        shared_y4 = read_imagef(src1, (y_offset + 4)); acc += shared_y4 * fp32x8.lo;         \
        shared_y4 = read_imagef(src1, (y_offset + 5)); acc += shared_y4 * fp32x8.hi;         \
        fp32x8 = q4_k_to_fp32_packed8(as_ushort2(regQ.s3), scale, minv);                     \
        shared_y4 = read_imagef(src1, (y_offset + 6)); acc += shared_y4 * fp32x8.lo;         \
        shared_y4 = read_imagef(src1, (y_offset + 7)); acc += shared_y4 * fp32x8.hi;         \
        SUM += ((acc.s0 + acc.s1) + (acc.s2 + acc.s3));                                      \
    }

__attribute__((qcom_reqd_sub_group_size("half")))
__kernel void kernel_gemv_moe_q4_k_f32_ns_glu(
    __global uint *         src0_q,
    __global half *         src0_d,
    __global half *         src0_dm,
    __global uchar *        src0_s,
    __read_only image1d_buffer_t src1,
    __global uint *         src2,
    __global float *        dst,
    ulong                   offsetd,
    int                     ne00,    // K
    int                     ne01,    // combined output rows = 2*n_ff
    int                     ne11,
    int                     n_ff,    // GLU output rows (= ne01/2)
    int                     glu_op
) {
    uint i01  = get_global_id(0);    // GLU output row in [0, n_ff)
    uint i20  = get_global_id(2);
    uint sgid = get_local_id(1);
    uint slid = get_sub_group_local_id();

    // The x-grid is padded to a multiple of 64, so when n_ff % 64 != 0 the tail lanes
    // are out of range. They must NOT return early: there is a barrier below, and in
    // OpenCL every work-item of a work-group has to reach the same barrier -- a
    // partially-executed barrier is undefined behaviour. Keep every lane alive, clamp
    // the row it reads so it stays in bounds, and drop its result at the store.
    // (gemma-4-26B-A4B has n_ff = 704 = 11*64 and forms no tail, so this is latent
    // there; it fires for any expert FFN whose n_ff is not a multiple of 64.)
    const bool row_active = (i01 < (uint)n_ff);
    if (!row_active) {
        i01 = 0;
    }

    uint i11 = i20 % ne11;

    uint expert_id = src2[i20];
    if ((int)expert_id == -1) { // skipped slot, the dst row is zeroed by kernel_moe_zero_dst
        return;
    }

    int num_superblocks = ne00 / QK_K;
    int num_subblocks = ne00 / 32;
    int scales_per_row = num_superblocks * K_SCALE_SIZE;

    // Expert offsets in the transposed noshuffle layout (combined-width rows).
    uint expert_q_offset = expert_id * (ne00 / 8) * ne01;
    uint expert_d_offset = expert_id * num_superblocks * ne01;

    __private float gate_sum = 0.0f;
    __private float up_sum   = 0.0f;

    MOE_Q4K_ROW_DOT(gate_sum, i01)
    MOE_Q4K_ROW_DOT(up_sum,   i01 + (uint)n_ff)

    // Cross-subgroup reduction (assumes #subgroups=4), gate (xy) + up (zw) packed.
    __local float2 reduceLM[SIMDGROUP_WIDTH * (N_SIMDGROUP - 1)];
    if (sgid == 1) reduceLM[SIMDGROUP_WIDTH * 0 + slid] = (float2)(gate_sum, up_sum);
    if (sgid == 2) reduceLM[SIMDGROUP_WIDTH * 1 + slid] = (float2)(gate_sum, up_sum);
    if (sgid == 3) reduceLM[SIMDGROUP_WIDTH * 2 + slid] = (float2)(gate_sum, up_sum);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sgid == 0) {
        gate_sum += reduceLM[SIMDGROUP_WIDTH * 0 + slid].s0;
        up_sum   += reduceLM[SIMDGROUP_WIDTH * 0 + slid].s1;
        gate_sum += reduceLM[SIMDGROUP_WIDTH * 1 + slid].s0;
        up_sum   += reduceLM[SIMDGROUP_WIDTH * 1 + slid].s1;
        gate_sum += reduceLM[SIMDGROUP_WIDTH * 2 + slid].s0;
        up_sum   += reduceLM[SIMDGROUP_WIDTH * 2 + slid].s1;

        dst = dst + (offsetd >> 2);
        if (row_active) {
            dst[i01 + i20 * n_ff] = moe_glu_apply(glu_op, gate_sum, up_sum);
        }
    }
}

// Separate gate/up MoE FFN: {MUL_MAT_ID(gate), MUL_MAT_ID(up), GLU} in one dispatch.
// This is the shape most MoE models emit (qwen3-moe, granite-moe, olmoe, ...) - two
// distinct expert weights of identical shape over the same activation and expert list,
// joined by a GLU. The sibling above handles the merged gate_up weight instead.
//
// Each row is computed exactly as kernel_gemv_moe_q4_k_f32_ns computes it (same macro
// body, same subgroup partition, same cross-subgroup reduction order), so the two sums
// are bit-identical to the two separate GEMVs; only the GLU epilogue is folded in and
// the two n_ff-sized intermediates never reach memory.
__attribute__((qcom_reqd_sub_group_size("half")))
__kernel void kernel_gemv_moe_q4_k_f32_ns_glu2(
    __global uint *         gate_q,
    __global half *         gate_d,
    __global half *         gate_dm,
    __global uchar *        gate_s,
    __global uint *         up_q,
    __global half *         up_d,
    __global half *         up_dm,
    __global uchar *        up_s,
    __read_only image1d_buffer_t src1,
    __global uint *         src2,
    __global float *        dst,
    ulong                   offsetd,
    int                     ne00,    // K
    int                     ne01,    // rows per weight = n_ff
    int                     ne11,
    int                     glu_op
) {
    uint i01  = get_global_id(0);
    uint i20  = get_global_id(2);
    uint sgid = get_local_id(1);
    uint slid = get_sub_group_local_id();

    if (i01 >= (uint)ne01) {
        return;
    }

    uint i11 = i20 % ne11;

    uint expert_id = src2[i20];
    if ((int)expert_id == -1) { // skipped slot, the dst row is zeroed by kernel_moe_zero_dst
        return;
    }

    int num_superblocks = ne00 / QK_K;
    int num_subblocks = ne00 / 32;
    int scales_per_row = num_superblocks * K_SCALE_SIZE;

    uint expert_q_offset = expert_id * (ne00 / 8) * ne01;
    uint expert_d_offset = expert_id * num_superblocks * ne01;

    __private float gate_sum = 0.0f;
    __private float up_sum   = 0.0f;

    MOE_Q4K_ROW_DOT_W(gate_sum, gate_q, gate_d, gate_dm, gate_s)
    MOE_Q4K_ROW_DOT_W(up_sum,   up_q,   up_d,   up_dm,   up_s)

    // Cross-subgroup reduction (assumes #subgroups=4), gate (xy) + up (zw) packed.
    __local float2 reduceLM[SIMDGROUP_WIDTH * (N_SIMDGROUP - 1)];
    if (sgid == 1) reduceLM[SIMDGROUP_WIDTH * 0 + slid] = (float2)(gate_sum, up_sum);
    if (sgid == 2) reduceLM[SIMDGROUP_WIDTH * 1 + slid] = (float2)(gate_sum, up_sum);
    if (sgid == 3) reduceLM[SIMDGROUP_WIDTH * 2 + slid] = (float2)(gate_sum, up_sum);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sgid == 0) {
        gate_sum += reduceLM[SIMDGROUP_WIDTH * 0 + slid].s0;
        up_sum   += reduceLM[SIMDGROUP_WIDTH * 0 + slid].s1;
        gate_sum += reduceLM[SIMDGROUP_WIDTH * 1 + slid].s0;
        up_sum   += reduceLM[SIMDGROUP_WIDTH * 1 + slid].s1;
        gate_sum += reduceLM[SIMDGROUP_WIDTH * 2 + slid].s0;
        up_sum   += reduceLM[SIMDGROUP_WIDTH * 2 + slid].s1;

        dst = dst + (offsetd >> 2);
        dst[i01 + i20 * ne01] = moe_glu_apply(glu_op, gate_sum, up_sum);
    }
}

// Weight-as-texture variant of MOE_Q4K_ROW_DOT: src0_q is an image1d_buffer_t.
#define MOE_Q4K_ROW_DOT_IMG(SUM, ROW)                                                        \
    for (uint ib = sgid; ib < num_subblocks; ib += N_SIMDGROUP) {                            \
        uint sb = ib / 8;                                                                    \
        uint j  = ib % 8;                                                                    \
        half d_val  = src0_d[expert_d_offset + sb * ne01 + (ROW)];                           \
        half dm_val = src0_dm[expert_d_offset + sb * ne01 + (ROW)];                          \
        global const uchar * sc = src0_s + ((uint)expert_id * ne01 + (ROW)) * scales_per_row + sb * K_SCALE_SIZE; \
        uchar sv, mn;                                                                        \
        get_scale_min_k4(j, sc, &sv, &mn);                                                   \
        float scale = (float)d_val * (float)sv;                                              \
        float minv  = (float)dm_val * (float)mn;                                             \
        uint q_base = expert_q_offset + ib * ne01 * 4 + (ROW);                               \
        uint4 regQ;                                                                          \
        regQ.s0 = read_imageui(src0_q, (int)(q_base)).x;                                     \
        regQ.s1 = read_imageui(src0_q, (int)(q_base + ne01)).x;                              \
        regQ.s2 = read_imageui(src0_q, (int)(q_base + ne01 * 2)).x;                          \
        regQ.s3 = read_imageui(src0_q, (int)(q_base + ne01 * 3)).x;                          \
        uint y_offset = i11 * ne00 / 4 + ib * 8;                                             \
        float8 fp32x8 = q4_k_to_fp32_packed8(as_ushort2(regQ.s0), scale, minv);             \
        float4 shared_y4;                                                                    \
        shared_y4 = read_imagef(src1, (y_offset + 0)); float4 acc = shared_y4 * fp32x8.lo;   \
        shared_y4 = read_imagef(src1, (y_offset + 1)); acc += shared_y4 * fp32x8.hi;         \
        fp32x8 = q4_k_to_fp32_packed8(as_ushort2(regQ.s1), scale, minv);                     \
        shared_y4 = read_imagef(src1, (y_offset + 2)); acc += shared_y4 * fp32x8.lo;         \
        shared_y4 = read_imagef(src1, (y_offset + 3)); acc += shared_y4 * fp32x8.hi;         \
        fp32x8 = q4_k_to_fp32_packed8(as_ushort2(regQ.s2), scale, minv);                     \
        shared_y4 = read_imagef(src1, (y_offset + 4)); acc += shared_y4 * fp32x8.lo;         \
        shared_y4 = read_imagef(src1, (y_offset + 5)); acc += shared_y4 * fp32x8.hi;         \
        fp32x8 = q4_k_to_fp32_packed8(as_ushort2(regQ.s3), scale, minv);                     \
        shared_y4 = read_imagef(src1, (y_offset + 6)); acc += shared_y4 * fp32x8.lo;         \
        shared_y4 = read_imagef(src1, (y_offset + 7)); acc += shared_y4 * fp32x8.hi;         \
        SUM += ((acc.s0 + acc.s1) + (acc.s2 + acc.s3));                                      \
    }

// Weight-as-texture variant of kernel_gemv_moe_q4_k_f32_ns_glu (src0_q as image).
// Byte-identical; Gemma-4 combined gate_up MoE decode.
__attribute__((qcom_reqd_sub_group_size("half")))
__kernel void kernel_gemv_moe_q4_k_f32_ns_glu_wimg(
    __read_only image1d_buffer_t src0_q,
    __global half *         src0_d,
    __global half *         src0_dm,
    __global uchar *        src0_s,
    __read_only image1d_buffer_t src1,
    __global uint *         src2,
    __global float *        dst,
    ulong                   offsetd,
    int                     ne00,
    int                     ne01,
    int                     ne11,
    int                     n_ff,
    int                     glu_op
) {
    uint i01  = get_global_id(0);
    uint i20  = get_global_id(2);
    uint sgid = get_local_id(1);
    uint slid = get_sub_group_local_id();

    if (i01 >= (uint)n_ff) {
        return;
    }

    uint i11 = i20 % ne11;

    uint expert_id = src2[i20];
    if ((int)expert_id == -1) { // skipped slot, the dst row is zeroed by kernel_moe_zero_dst
        return;
    }

    int num_superblocks = ne00 / QK_K;
    int num_subblocks = ne00 / 32;
    int scales_per_row = num_superblocks * K_SCALE_SIZE;

    uint expert_q_offset = expert_id * (ne00 / 8) * ne01;
    uint expert_d_offset = expert_id * num_superblocks * ne01;

    __private float gate_sum = 0.0f;
    __private float up_sum   = 0.0f;

    MOE_Q4K_ROW_DOT_IMG(gate_sum, i01)
    MOE_Q4K_ROW_DOT_IMG(up_sum,   i01 + (uint)n_ff)

    __local float2 reduceLM[SIMDGROUP_WIDTH * (N_SIMDGROUP - 1)];
    if (sgid == 1) reduceLM[SIMDGROUP_WIDTH * 0 + slid] = (float2)(gate_sum, up_sum);
    if (sgid == 2) reduceLM[SIMDGROUP_WIDTH * 1 + slid] = (float2)(gate_sum, up_sum);
    if (sgid == 3) reduceLM[SIMDGROUP_WIDTH * 2 + slid] = (float2)(gate_sum, up_sum);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sgid == 0) {
        gate_sum += reduceLM[SIMDGROUP_WIDTH * 0 + slid].s0;
        up_sum   += reduceLM[SIMDGROUP_WIDTH * 0 + slid].s1;
        gate_sum += reduceLM[SIMDGROUP_WIDTH * 1 + slid].s0;
        up_sum   += reduceLM[SIMDGROUP_WIDTH * 1 + slid].s1;
        gate_sum += reduceLM[SIMDGROUP_WIDTH * 2 + slid].s0;
        up_sum   += reduceLM[SIMDGROUP_WIDTH * 2 + slid].s1;

        dst = dst + (offsetd >> 2);
        dst[i01 + i20 * n_ff] = moe_glu_apply(glu_op, gate_sum, up_sum);
    }
}

// Merged gate_up GLU GEMV, contiguous-chunk variant. Same layout and math as
// kernel_gemv_moe_q4_k_f32_ns_glu, but each subgroup takes a contiguous run of the row's
// 32-element sub-blocks instead of every 4th one, so it walks whole super-blocks: the
// row's 12 scale bytes are fetched once per super-block (one vload3) and decoded for all
// 8 sub-blocks, instead of being re-read per sub-block from addresses a row (120 B at
// K=2560) apart across the lanes. Summation order differs from the per-op path.
static inline float moe_q4k_row_dot_cs(
        global const uint  * q,
        global const half  * d,
        global const half  * dm,
        global const uchar * s,
        __read_only image1d_buffer_t src1,
        uint row, uint ne00, uint ne01, uint expert_id,
        uint expert_q_offset, uint expert_d_offset, uint scales_per_row,
        uint i11, uint ib_lo, uint ib_hi) {
    float sum = 0.0f;
    for (uint sb = ib_lo / 8; sb * 8 < ib_hi; ++sb) {
        const float dv  = (float) d [expert_d_offset + sb * ne01 + row];
        const float dmv = (float) dm[expert_d_offset + sb * ne01 + row];
        const uint3 sv  = vload3(0, (global const uint *)(s + (expert_id * ne01 + row) * scales_per_row + sb * K_SCALE_SIZE));
        uchar b[12];
        vstore4(as_uchar4(sv.x), 0, b);
        vstore4(as_uchar4(sv.y), 1, b);
        vstore4(as_uchar4(sv.z), 2, b);

        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            const uint ib = sb * 8 + j;
            if (ib < ib_lo || ib >= ib_hi) {
                continue;
            }
            uchar sc, mn;
            if (j < 4) {
                sc = b[j] & 63;
                mn = b[j + 4] & 63;
            } else {
                sc = (b[j + 4] & 0x0F) | ((b[j - 4] & 0xC0) >> 2);
                mn = ((b[j + 4] >> 4) & 0x0F) | ((b[j] & 0xC0) >> 2);
            }
            const float scale = dv  * (float) sc;
            const float minv  = dmv * (float) mn;

            const uint q_base = expert_q_offset + ib * ne01 * 4 + row;
            uint4 regQ;
            regQ.s0 = q[q_base];
            regQ.s1 = q[q_base + ne01];
            regQ.s2 = q[q_base + ne01 * 2];
            regQ.s3 = q[q_base + ne01 * 3];
            const uint y_offset = i11 * ne00 / 4 + ib * 8;

            float8 fp32x8 = q4_k_to_fp32_packed8(as_ushort2(regQ.s0), scale, minv);
            float4 acc = read_imagef(src1, (int)(y_offset + 0)) * fp32x8.lo;
            acc       += read_imagef(src1, (int)(y_offset + 1)) * fp32x8.hi;
            fp32x8 = q4_k_to_fp32_packed8(as_ushort2(regQ.s1), scale, minv);
            acc       += read_imagef(src1, (int)(y_offset + 2)) * fp32x8.lo;
            acc       += read_imagef(src1, (int)(y_offset + 3)) * fp32x8.hi;
            fp32x8 = q4_k_to_fp32_packed8(as_ushort2(regQ.s2), scale, minv);
            acc       += read_imagef(src1, (int)(y_offset + 4)) * fp32x8.lo;
            acc       += read_imagef(src1, (int)(y_offset + 5)) * fp32x8.hi;
            fp32x8 = q4_k_to_fp32_packed8(as_ushort2(regQ.s3), scale, minv);
            acc       += read_imagef(src1, (int)(y_offset + 6)) * fp32x8.lo;
            acc       += read_imagef(src1, (int)(y_offset + 7)) * fp32x8.hi;
            sum += (acc.s0 + acc.s1) + (acc.s2 + acc.s3);
        }
    }
    return sum;
}

__attribute__((qcom_reqd_sub_group_size("half")))
__kernel void kernel_gemv_moe_q4_k_f32_ns_glu_cs(
    __global uint *         src0_q,
    __global half *         src0_d,
    __global half *         src0_dm,
    __global uchar *        src0_s,
    __read_only image1d_buffer_t src1,
    __global uint *         src2,
    __global float *        dst,
    ulong                   offsetd,
    int                     ne00,    // K
    int                     ne01,    // combined output rows = 2*n_ff
    int                     ne11,
    int                     n_ff,    // GLU output rows (= ne01/2)
    int                     glu_op
) {
    uint i01  = get_global_id(0);
    uint i20  = get_global_id(2);
    uint sgid = get_local_id(1);
    uint slid = get_sub_group_local_id();

    // every lane reaches the barrier: clamp the tail rows and drop them at the store
    const bool row_active = (i01 < (uint)n_ff);
    if (!row_active) {
        i01 = 0;
    }

    const uint i11       = i20 % ne11;
    const uint expert_id = src2[i20];

    const uint num_superblocks = ne00 / QK_K;
    const uint num_subblocks   = ne00 / 32;
    const uint scales_per_row  = num_superblocks * K_SCALE_SIZE;

    const uint expert_q_offset = expert_id * (ne00 / 8) * ne01;
    const uint expert_d_offset = expert_id * num_superblocks * ne01;

    const uint per   = (num_subblocks + N_SIMDGROUP - 1) / N_SIMDGROUP;
    const uint ib_lo = min(sgid * per, num_subblocks);
    const uint ib_hi = min(ib_lo + per, num_subblocks);

    float gate_sum = moe_q4k_row_dot_cs(src0_q, src0_d, src0_dm, src0_s, src1, i01,
            ne00, ne01, expert_id, expert_q_offset, expert_d_offset, scales_per_row, i11, ib_lo, ib_hi);
    float up_sum   = moe_q4k_row_dot_cs(src0_q, src0_d, src0_dm, src0_s, src1, i01 + (uint)n_ff,
            ne00, ne01, expert_id, expert_q_offset, expert_d_offset, scales_per_row, i11, ib_lo, ib_hi);

    __local float2 reduceLM[SIMDGROUP_WIDTH * (N_SIMDGROUP - 1)];
    if (sgid != 0) reduceLM[SIMDGROUP_WIDTH * (sgid - 1) + slid] = (float2)(gate_sum, up_sum);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sgid == 0) {
        for (int g = 0; g < N_SIMDGROUP - 1; ++g) {
            gate_sum += reduceLM[SIMDGROUP_WIDTH * g + slid].s0;
            up_sum   += reduceLM[SIMDGROUP_WIDTH * g + slid].s1;
        }
        dst = dst + (offsetd >> 2);
        if (row_active) {
            dst[i01 + i20 * n_ff] = moe_glu_apply(glu_op, gate_sum, up_sum);
        }
    }
}

// Separate gate/up GLU GEMV, contiguous-chunk variant of kernel_gemv_moe_q4_k_f32_ns_glu2 (the
// layout the published Qwen3.8-Flash-Next / qwen4exp GGUFs use): one scale fetch per super-block
// per row, as in kernel_gemv_moe_q4_k_f32_ns_glu_cs.
__attribute__((qcom_reqd_sub_group_size("half")))
__kernel void kernel_gemv_moe_q4_k_f32_ns_glu2_cs(
    __global uint *         gate_q,
    __global half *         gate_d,
    __global half *         gate_dm,
    __global uchar *        gate_s,
    __global uint *         up_q,
    __global half *         up_d,
    __global half *         up_dm,
    __global uchar *        up_s,
    __read_only image1d_buffer_t src1,
    __global uint *         src2,
    __global float *        dst,
    ulong                   offsetd,
    int                     ne00,    // K
    int                     ne01,    // rows per weight = n_ff
    int                     ne11,
    int                     glu_op
) {
    uint i01  = get_global_id(0);
    uint i20  = get_global_id(2);
    uint sgid = get_local_id(1);
    uint slid = get_sub_group_local_id();

    // every lane reaches the barrier: clamp the tail rows and drop them at the store
    const bool row_active = (i01 < (uint)ne01);
    if (!row_active) {
        i01 = 0;
    }

    const uint i11       = i20 % ne11;
    const uint expert_id = src2[i20];

    const uint num_superblocks = ne00 / QK_K;
    const uint num_subblocks   = ne00 / 32;
    const uint scales_per_row  = num_superblocks * K_SCALE_SIZE;

    const uint expert_q_offset = expert_id * (ne00 / 8) * ne01;
    const uint expert_d_offset = expert_id * num_superblocks * ne01;

    const uint per   = (num_subblocks + N_SIMDGROUP - 1) / N_SIMDGROUP;
    const uint ib_lo = min(sgid * per, num_subblocks);
    const uint ib_hi = min(ib_lo + per, num_subblocks);

    float gate_sum = moe_q4k_row_dot_cs(gate_q, gate_d, gate_dm, gate_s, src1, i01,
            ne00, ne01, expert_id, expert_q_offset, expert_d_offset, scales_per_row, i11, ib_lo, ib_hi);
    float up_sum   = moe_q4k_row_dot_cs(up_q, up_d, up_dm, up_s, src1, i01,
            ne00, ne01, expert_id, expert_q_offset, expert_d_offset, scales_per_row, i11, ib_lo, ib_hi);

    __local float2 reduceLM[SIMDGROUP_WIDTH * (N_SIMDGROUP - 1)];
    if (sgid != 0) reduceLM[SIMDGROUP_WIDTH * (sgid - 1) + slid] = (float2)(gate_sum, up_sum);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sgid == 0) {
        for (int g = 0; g < N_SIMDGROUP - 1; ++g) {
            gate_sum += reduceLM[SIMDGROUP_WIDTH * g + slid].s0;
            up_sum   += reduceLM[SIMDGROUP_WIDTH * g + slid].s1;
        }
        dst = dst + (offsetd >> 2);
        if (row_active) {
            dst[i01 + i20 * ne01] = moe_glu_apply(glu_op, gate_sum, up_sum);
        }
    }
}
