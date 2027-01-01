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

static inline float8 q5_k_to_fp32_packed8(ushort2 qs5x8, uchar qh5x8, half s, half m) {
    float8 fp32x8;
    fp32x8.s0 = (float)((( qs5x8.s0 & 0x000F)        | (( qh5x8       & 0x01) << 4)) * s + m);
    fp32x8.s1 = (float)((((qs5x8.s0 & 0x00F0) >> 4 ) | (((qh5x8 >> 1) & 0x01) << 4)) * s + m);
    fp32x8.s2 = (float)((((qs5x8.s0 & 0x0F00) >> 8 ) | (((qh5x8 >> 2) & 0x01) << 4)) * s + m);
    fp32x8.s3 = (float)((((qs5x8.s0 & 0xF000) >> 12) | (((qh5x8 >> 3) & 0x01) << 4)) * s + m);
    fp32x8.s4 = (float)((( qs5x8.s1 & 0x000F)        | (((qh5x8 >> 4) & 0x01) << 4)) * s + m);
    fp32x8.s5 = (float)((((qs5x8.s1 & 0x00F0) >> 4 ) | (((qh5x8 >> 5) & 0x01) << 4)) * s + m);
    fp32x8.s6 = (float)((((qs5x8.s1 & 0x0F00) >> 8 ) | (((qh5x8 >> 6) & 0x01) << 4)) * s + m);
    fp32x8.s7 = (float)((((qs5x8.s1 & 0xF000) >> 12) | (((qh5x8 >> 7) & 0x01) << 4)) * s + m);
    return fp32x8;
}

__attribute__((qcom_reqd_sub_group_size("half")))
__kernel void kernel_gemv_moe_q5_k_f32_ns(
    __global uint *         src0_q,
    __global uint *         src0_qh,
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

        // sub_block index = sb * 8 + j
        uint expert_qh_offset = expert_id * num_superblocks * 8 * ne01;
        uchar4 regQh = as_uchar4(src0_qh[expert_qh_offset + (sb * 8 + j) * ne01 + i01]);

        // Load sub-block scale and min
        global const uchar * sc = src0_s + (expert_id * ne01 + i01) * scales_per_row + sb * K_SCALE_SIZE;
        uchar sv, mn;
        get_scale_min_k4(j, sc, &sv, &mn);

        float scale = (float)d_val * (float)sv;
        float minv  = -(float)dm_val * (float)mn;

        // Load 4 uints of quants (32 nibbles = 32 elements)
        uint q_base = expert_q_offset + ib * ne01 * 4 + i01;

        uint4 regQ;
        regQ.s0 = src0_q[q_base];
        regQ.s1 = src0_q[q_base + ne01];
        regQ.s2 = src0_q[q_base + ne01 * 2];
        regQ.s3 = src0_q[q_base + ne01 * 3];

        // Load activations: 32 floats = 8 float4s
        uint y_offset = i11 * ne00 / 4 + ib * 8;

        float8 fp32x8 = q5_k_to_fp32_packed8(as_ushort2(regQ.s0), regQh.s0, scale, minv);

        float4 shared_y4;
        shared_y4 = read_imagef(src1, (y_offset + 0));
        float4 acc = shared_y4 * fp32x8.lo;

        shared_y4 = read_imagef(src1, (y_offset + 1));
        acc += shared_y4 * fp32x8.hi;

        fp32x8 = q5_k_to_fp32_packed8(as_ushort2(regQ.s1), regQh.s1, scale, minv);

        shared_y4 = read_imagef(src1, (y_offset + 2));
        acc += shared_y4 * fp32x8.lo;

        shared_y4 = read_imagef(src1, (y_offset + 3));
        acc += shared_y4 * fp32x8.hi;

        fp32x8 = q5_k_to_fp32_packed8(as_ushort2(regQ.s2), regQh.s2, scale, minv);

        shared_y4 = read_imagef(src1, (y_offset + 4));
        acc += shared_y4 * fp32x8.lo;

        shared_y4 = read_imagef(src1, (y_offset + 5));
        acc += shared_y4 * fp32x8.hi;

        fp32x8 = q5_k_to_fp32_packed8(as_ushort2(regQ.s3), regQh.s3, scale, minv);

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

//------------------------------------------------------------------------------
// separate gate/up MoE FFN with the GLU in the epilogue, as kernel_gemv_moe_q4_k_f32_ns_glu2_cs
//   glu_op: REGLU=0, GEGLU=1, SWIGLU=2, GEGLU_ERF=4, GEGLU_QUICK=5 (ggml_glu_op)
//------------------------------------------------------------------------------
#define GLU_GEGLU_COEF_A      0.044715f
#define GLU_SQRT_2_OVER_PI    0.79788456080286535587989211986876f
#define GLU_SQRT_2_INV        0.70710678118654752440084436210484f
#define GLU_QUICK_COEF       -1.702f

static inline float moe_glu_apply(int glu_op, float g, float u) {
    float act;
    if (glu_op == 1) {
        act = 0.5f*g*(1.0f + tanh(GLU_SQRT_2_OVER_PI*g*(1.0f + GLU_GEGLU_COEF_A*g*g)));
    } else if (glu_op == 2) {
        act = g / (1.0f + exp(-g));
    } else if (glu_op == 0) {
        return g*u*(g > 0.0f);
    } else if (glu_op == 4) {
        act = 0.5f*g*(1.0f + erf(g*GLU_SQRT_2_INV));
    } else {
        act = g*(1.0f/(1.0f + exp(GLU_QUICK_COEF*g)));
    }
    return act*u;
}

// one row over sub-blocks [ib_lo, ib_hi): the 12 scale bytes are read once per super-block
static inline float moe_q5k_row_dot_cs(
    global const uint  * q,
    global const uint  * qh,
    global const half  * d,
    global const half  * dm,
    global const uchar * s,
    __read_only image1d_buffer_t src1,
    uint row,
    uint ne01,
    uint expert_id,
    uint num_superblocks,
    uint y_base,
    uint ib_lo,
    uint ib_hi
) {
    const uint q_offset  = expert_id * num_superblocks * 32 * ne01 + row;
    const uint qh_offset = expert_id * num_superblocks * 8 * ne01 + row;
    const uint d_offset  = expert_id * num_superblocks * ne01 + row;
    global const uchar * s_row = s + (expert_id * ne01 + row) * num_superblocks * K_SCALE_SIZE;

    float sum = 0.0f;
    for (uint sb = ib_lo / 8; sb * 8 < ib_hi; ++sb) {
        const float dv  =  (float)d [d_offset + sb * ne01];
        const float dmv = -(float)dm[d_offset + sb * ne01];
        const uint3 sv  = vload3(0, (global const uint *)(s_row + sb * K_SCALE_SIZE));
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
            const float scale = dv  * (float)sc;
            const float minv  = dmv * (float)mn;

            const uint q_base = q_offset + ib * ne01 * 4;
            uint4 regQ;
            regQ.s0 = q[q_base];
            regQ.s1 = q[q_base + ne01];
            regQ.s2 = q[q_base + ne01 * 2];
            regQ.s3 = q[q_base + ne01 * 3];
            const uchar4 regQh = as_uchar4(qh[qh_offset + ib * ne01]);
            const uint y_offset = y_base + ib * 8;

            float8 w = q5_k_to_fp32_packed8(as_ushort2(regQ.s0), regQh.s0, scale, minv);
            float4 acc = read_imagef(src1, (int)(y_offset + 0)) * w.lo;
            acc       += read_imagef(src1, (int)(y_offset + 1)) * w.hi;
            w = q5_k_to_fp32_packed8(as_ushort2(regQ.s1), regQh.s1, scale, minv);
            acc       += read_imagef(src1, (int)(y_offset + 2)) * w.lo;
            acc       += read_imagef(src1, (int)(y_offset + 3)) * w.hi;
            w = q5_k_to_fp32_packed8(as_ushort2(regQ.s2), regQh.s2, scale, minv);
            acc       += read_imagef(src1, (int)(y_offset + 4)) * w.lo;
            acc       += read_imagef(src1, (int)(y_offset + 5)) * w.hi;
            w = q5_k_to_fp32_packed8(as_ushort2(regQ.s3), regQh.s3, scale, minv);
            acc       += read_imagef(src1, (int)(y_offset + 6)) * w.lo;
            acc       += read_imagef(src1, (int)(y_offset + 7)) * w.hi;
            sum += (acc.s0 + acc.s1) + (acc.s2 + acc.s3);
        }
    }
    return sum;
}

__attribute__((qcom_reqd_sub_group_size("half")))
__kernel void kernel_gemv_moe_q5_k_f32_ns_glu2(
    __global uint *         gate_q,
    __global uint *         gate_qh,
    __global half *         gate_d,
    __global half *         gate_dm,
    __global uchar *        gate_s,
    __global uint *         up_q,
    __global uint *         up_qh,
    __global half *         up_d,
    __global half *         up_dm,
    __global uchar *        up_s,
    __read_only image1d_buffer_t src1,
    __global uint *         src2,
    __global float *        dst,
    ulong                   offsetd,
    int                     ne00,
    int                     ne01,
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

    const uint expert_id = src2[i20];
    if ((int)expert_id == -1) { // skipped slot, the dst row is zeroed by kernel_moe_zero_dst
        return;
    }

    const uint num_superblocks = ne00 / QK_K;
    const uint num_subblocks   = ne00 / 32;
    const uint y_base = (i20 % ne11) * ne00 / 4;

    const uint per   = (num_subblocks + N_SIMDGROUP - 1) / N_SIMDGROUP;
    const uint ib_lo = min(sgid * per, num_subblocks);
    const uint ib_hi = min(ib_lo + per, num_subblocks);

    float gate_sum = moe_q5k_row_dot_cs(gate_q, gate_qh, gate_d, gate_dm, gate_s, src1, i01, ne01,
            expert_id, num_superblocks, y_base, ib_lo, ib_hi);
    float up_sum   = moe_q5k_row_dot_cs(up_q, up_qh, up_d, up_dm, up_s, src1, i01, ne01,
            expert_id, num_superblocks, y_base, ib_lo, ib_hi);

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
