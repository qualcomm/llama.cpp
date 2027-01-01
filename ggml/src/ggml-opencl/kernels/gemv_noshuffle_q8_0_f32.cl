#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_subgroups : enable

#ifdef cl_qcom_reqd_sub_group_size
#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable
#define ADRENO_GPU 1
#define REQD_SUBGROUP_SIZE_64 __attribute__((qcom_reqd_sub_group_size("half")))
#endif

#define QK8_0 32
#define N_SIMDGROUP 4

#define dequantizeBlockAccum_ns_sgbroadcast_1(total_sums, bits8, scale, y) \
    float shared_y; \
    char elem; \
                                             \
    shared_y = sub_group_broadcast(y.s0, 0); \
    elem = (char)(bits8.s0 & 0x000000FF); \
    total_sums += convert_int(elem) * scale * shared_y; \
    shared_y = sub_group_broadcast(y.s1, 0); \
    elem = (char)((bits8.s0 & 0x0000FF00) >> 8); \
    total_sums += convert_int(elem) * scale * shared_y; \
    shared_y = sub_group_broadcast(y.s2, 0); \
    elem = (char)((bits8.s0 & 0x00FF0000) >> 16); \
    total_sums += convert_int(elem) * scale * shared_y; \
    shared_y = sub_group_broadcast(y.s3, 0); \
    elem = (char)((bits8.s0 & 0xFF000000) >> 24); \
    total_sums += convert_int(elem) * scale * shared_y; \
                                             \
    shared_y = sub_group_broadcast(y.s4, 0); \
    elem = (char)(bits8.s1 & 0x000000FF); \
    total_sums += convert_int(elem) * scale * shared_y; \
    shared_y = sub_group_broadcast(y.s5, 0); \
    elem = (char)((bits8.s1 & 0x0000FF00) >> 8); \
    total_sums += convert_int(elem) * scale * shared_y; \
    shared_y = sub_group_broadcast(y.s6, 0); \
    elem = (char)((bits8.s1 & 0x00FF0000) >> 16); \
    total_sums += convert_int(elem) * scale * shared_y; \
    shared_y = sub_group_broadcast(y.s7, 0); \
    elem = (char)((bits8.s1 & 0xFF000000) >> 24); \
    total_sums += convert_int(elem) * scale * shared_y; \
                                             \
    shared_y = sub_group_broadcast(y.s0, 1); \
    elem = (char)(bits8.s2 & 0x000000FF); \
    total_sums += convert_int(elem) * scale * shared_y; \
    shared_y = sub_group_broadcast(y.s1, 1); \
    elem = (char)((bits8.s2 & 0x0000FF00) >> 8); \
    total_sums += convert_int(elem) * scale * shared_y; \
    shared_y = sub_group_broadcast(y.s2, 1); \
    elem = (char)((bits8.s2 & 0x00FF0000) >> 16); \
    total_sums += convert_int(elem) * scale * shared_y; \
    shared_y = sub_group_broadcast(y.s3, 1); \
    elem = (char)((bits8.s2 & 0xFF000000) >> 24); \
    total_sums += convert_int(elem) * scale * shared_y; \
                                             \
    shared_y = sub_group_broadcast(y.s4, 1); \
    elem = (char)(bits8.s3 & 0x000000FF); \
    total_sums += convert_int(elem) * scale * shared_y; \
    shared_y = sub_group_broadcast(y.s5, 1); \
    elem = (char)((bits8.s3 & 0x0000FF00) >> 8); \
    total_sums += convert_int(elem) * scale * shared_y; \
    shared_y = sub_group_broadcast(y.s6, 1); \
    elem = (char)((bits8.s3 & 0x00FF0000) >> 16); \
    total_sums += convert_int(elem) * scale * shared_y; \
    shared_y = sub_group_broadcast(y.s7, 1); \
    elem = (char)((bits8.s3 & 0xFF000000) >> 24); \
    total_sums += convert_int(elem) * scale * shared_y; \
                                             \
    shared_y = sub_group_broadcast(y.s0, 2); \
    elem = (char)(bits8.s4 & 0x000000FF); \
    total_sums += convert_int(elem) * scale * shared_y; \
    shared_y = sub_group_broadcast(y.s1, 2); \
    elem = (char)((bits8.s4 & 0x0000FF00) >> 8); \
    total_sums += convert_int(elem) * scale * shared_y; \
    shared_y = sub_group_broadcast(y.s2, 2); \
    elem = (char)((bits8.s4 & 0x00FF0000) >> 16); \
    total_sums += convert_int(elem) * scale * shared_y; \
    shared_y = sub_group_broadcast(y.s3, 2); \
    elem = (char)((bits8.s4 & 0xFF000000) >> 24); \
    total_sums += convert_int(elem) * scale * shared_y; \
                                             \
    shared_y = sub_group_broadcast(y.s4, 2); \
    elem = (char)(bits8.s5 & 0x000000FF); \
    total_sums += convert_int(elem) * scale * shared_y; \
    shared_y = sub_group_broadcast(y.s5, 2); \
    elem = (char)((bits8.s5 & 0x0000FF00) >> 8); \
    total_sums += convert_int(elem) * scale * shared_y; \
    shared_y = sub_group_broadcast(y.s6, 2); \
    elem = (char)((bits8.s5 & 0x00FF0000) >> 16); \
    total_sums += convert_int(elem) * scale * shared_y; \
    shared_y = sub_group_broadcast(y.s7, 2); \
    elem = (char)((bits8.s5 & 0xFF000000) >> 24); \
    total_sums += convert_int(elem) * scale * shared_y; \
                                             \
    shared_y = sub_group_broadcast(y.s0, 3); \
    elem = (char)(bits8.s6 & 0x000000FF); \
    total_sums += convert_int(elem) * scale * shared_y; \
    shared_y = sub_group_broadcast(y.s1, 3); \
    elem = (char)((bits8.s6 & 0x0000FF00) >> 8); \
    total_sums += convert_int(elem) * scale * shared_y; \
    shared_y = sub_group_broadcast(y.s2, 3); \
    elem = (char)((bits8.s6 & 0x00FF0000) >> 16); \
    total_sums += convert_int(elem) * scale * shared_y; \
    shared_y = sub_group_broadcast(y.s3, 3); \
    elem = (char)((bits8.s6 & 0xFF000000) >> 24); \
    total_sums += convert_int(elem) * scale * shared_y; \
                                             \
    shared_y = sub_group_broadcast(y.s4, 3); \
    elem = (char)(bits8.s7 & 0x000000FF); \
    total_sums += convert_int(elem) * scale * shared_y; \
    shared_y = sub_group_broadcast(y.s5, 3); \
    elem = (char)((bits8.s7 & 0x0000FF00) >> 8); \
    total_sums += convert_int(elem) * scale * shared_y; \
    shared_y = sub_group_broadcast(y.s6, 3); \
    elem = (char)((bits8.s7 & 0x00FF0000) >> 16); \
    total_sums += convert_int(elem) * scale * shared_y; \
    shared_y = sub_group_broadcast(y.s7, 3); \
    elem = (char)((bits8.s7 & 0xFF000000) >> 24); \
    total_sums += convert_int(elem) * scale * shared_y; \

// ============================================================================
// Split-K variant for small-M decode GEMVs.
// ----------------------------------------------------------------------------
// The base kernel below puts one output row per lane and splits K only across
// the N_SIMDGROUP subgroups of a single workgroup, so M=512 yields M/64 = 8
// workgroups -- half the compute units on a 16-CU X2 sit idle, and the kernel
// measures ~48 GB/s against the ~122 GB/s the larger projections reach in the
// same graph. Here each (kslice, subgroup) pair reduces a disjoint set of
// K-blocks into partial[kslice * M + row]; kernel_gemv_splitk_reduce_f32 (in
// gemv_noshuffle_q4_k_f32.cl) sums the slices. Same operand order within a
// slice as the base kernel; only the cross-slice grouping differs.
//
// Placed BEFORE the base kernel deliberately: on A6X no kernel may be defined
// after one that uses a subgroup builtin, or it silently miscompiles.
// ============================================================================
#ifdef ADRENO_GPU
REQD_SUBGROUP_SIZE_64
#endif
__kernel void kernel_gemv_noshuffle_q8_0_f32_splitk(
        __read_only  image1d_buffer_t src0_q,   // quantized A (weights)
        global half  * src0_d,                  // A scales
        __read_only  image1d_buffer_t src1,     // B (activations)
        global float * partial,                 // [ksplit * M], slice-major
        int ne00,                               // K
        int ne01)                               // M
{
    uint groupId = get_local_id(1);
    uint gid     = get_global_id(0);
    ushort slid  = get_sub_group_local_id();
    uint nsg     = get_local_size(1);
    uint ksplit  = get_num_groups(1);
    uint kslice  = get_group_id(1);

    uint K = ne00;
    uint M = ne01;

    uint LINE_STRIDE_A  = M;
    // The x-grid is padded to a whole wave, so the tail lanes hold a row past the packed
    // weight and only the stores below are guarded. Clamp the row every fetch reads; the
    // lanes stay active, which the sub_group ops in the dequant macros require.
    uint gid_s = min(gid, LINE_STRIDE_A - 1);
    uint BLOCK_STRIDE_A = 8 * M;   // physical, independent of the K-split

    __private uint8  regA;
    __private half   regS;
    __private float8 regB;
    __private float  totalSum = (float)(0.0f);

    #pragma unroll 1
    for (uint k = kslice * nsg + groupId; k < (K / QK8_0); k += ksplit * nsg) {
        regS = src0_d[gid_s + k * LINE_STRIDE_A];
        if (slid < 4) {
            regB.s0123 = read_imagef(src1, (slid * 2 + k * 8));
            regB.s4567 = read_imagef(src1, (1 + slid * 2 + k * 8));
        }
        regA.s0 = read_imageui(src0_q, (gid_s + k * BLOCK_STRIDE_A + LINE_STRIDE_A * 0)).x;
        regA.s1 = read_imageui(src0_q, (gid_s + k * BLOCK_STRIDE_A + LINE_STRIDE_A * 1)).x;
        regA.s2 = read_imageui(src0_q, (gid_s + k * BLOCK_STRIDE_A + LINE_STRIDE_A * 2)).x;
        regA.s3 = read_imageui(src0_q, (gid_s + k * BLOCK_STRIDE_A + LINE_STRIDE_A * 3)).x;
        regA.s4 = read_imageui(src0_q, (gid_s + k * BLOCK_STRIDE_A + LINE_STRIDE_A * 4)).x;
        regA.s5 = read_imageui(src0_q, (gid_s + k * BLOCK_STRIDE_A + LINE_STRIDE_A * 5)).x;
        regA.s6 = read_imageui(src0_q, (gid_s + k * BLOCK_STRIDE_A + LINE_STRIDE_A * 6)).x;
        regA.s7 = read_imageui(src0_q, (gid_s + k * BLOCK_STRIDE_A + LINE_STRIDE_A * 7)).x;

        dequantizeBlockAccum_ns_sgbroadcast_1(totalSum, regA, convert_float(regS), regB);
    }

    // Intra-workgroup reduce across this K-slice's subgroups. Sized for
    // nsg <= 8; the host never dispatches more.
    __local float reduceLM[SIMDGROUP_WIDTH * 7];
    if (groupId > 0) {
        reduceLM[SIMDGROUP_WIDTH * (groupId - 1) + slid] = totalSum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (groupId == 0) {
        for (uint i = 0; i < nsg - 1; ++i) {
            totalSum += reduceLM[SIMDGROUP_WIDTH * i + slid];
        }
        // x-grid is padded to CEIL_DIV(M,wave)*wave; guard the tail rows.
        if (gid < M) {
            partial[kslice * M + gid] = totalSum;
        }
    }
}

// Gate and up of one FFN over one activation, with the GLU in the epilogue. A workgroup holds
// 64 rows, 4 per lane; its 16 lanes of the same rows split K. The weight images are read as
// RGBA, one texel = 4 quants of 4 rows. No subgroup ops. M must be a multiple of 4.
//   glu_op: REGLU=0, GEGLU=1, SWIGLU=2, GEGLU_ERF=4, GEGLU_QUICK=5 (ggml_glu_op)
float4 q8_glu_act(float4 g, int glu_op) {
    if (glu_op == 1) {
        return 0.5f*g*(1.0f + tanh(0.79788456080286535587989211986876f*g*(1.0f + 0.044715f*g*g)));
    } else if (glu_op == 2) {
        return g / (1.0f + exp(-g));
    } else if (glu_op == 0) {
        return fmax(g, 0.0f);
    } else if (glu_op == 4) {
        return 0.5f*g*(1.0f + erf(g*0.70710678118654752440084436210484f));
    }
    return g*(1.0f/(1.0f + exp(-1.702f*g)));
}

#define Q8_GLU_DOT(w, y) \
    (float4)(dot(convert_float4(as_char4((w).s0)), y), dot(convert_float4(as_char4((w).s1)), y), \
             dot(convert_float4(as_char4((w).s2)), y), dot(convert_float4(as_char4((w).s3)), y))
#define Q8_GLU_ACC(j) { \
    const float4 y  = read_imagef(src1, k * 8 + j); \
    const uint4  wg = read_imageui(gate_q, (row + (k * 8 + j) * M) / 4); \
    const uint4  wu = read_imageui(up_q,   (row + (k * 8 + j) * M) / 4); \
    ag += Q8_GLU_DOT(wg, y); \
    au += Q8_GLU_DOT(wu, y); }

#ifdef ADRENO_GPU
REQD_SUBGROUP_SIZE_64
#endif
__kernel void kernel_gemv_noshuffle_q8_0_f32_glu(
        __read_only  image1d_buffer_t gate_q,   // RGBA
        global half  * gate_d,
        __read_only  image1d_buffer_t up_q,     // RGBA
        global half  * up_d,
        __read_only  image1d_buffer_t src1,
        global float * dst,
        ulong offsetd,
        int ne00,                               // K
        int ne01,                               // M
        int glu_op)
{
    const int lid  = get_local_id(1) * 64 + get_local_id(0);
    const int M    = ne01;
    const int row0 = (get_group_id(0) * 16 + lid % 16) * 4;
    const int row  = min(row0, M - 4);          // the grid is padded: read a valid row, guard the store

    float4 sg = 0.0f;
    float4 su = 0.0f;
    for (int k = lid / 16; k < ne00 / QK8_0; k += 16) {
        float4 ag = 0.0f;
        float4 au = 0.0f;
        Q8_GLU_ACC(0) Q8_GLU_ACC(1) Q8_GLU_ACC(2) Q8_GLU_ACC(3)
        Q8_GLU_ACC(4) Q8_GLU_ACC(5) Q8_GLU_ACC(6) Q8_GLU_ACC(7)
        sg += ag * convert_float4(vload4(0, gate_d + row + k * M));
        su += au * convert_float4(vload4(0, up_d   + row + k * M));
    }

    __local float8 lm[64 * N_SIMDGROUP];
    lm[lid] = (float8)(sg, su);
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid < 16 && row0 < M) {
        float8 sum = 0.0f;
        for (int i = 0; i < 16; ++i) {
            sum += lm[i * 16 + lid];
        }
        vstore4(q8_glu_act(sum.lo, glu_op) * sum.hi, 0, (global float *)((global char *)dst + offsetd) + row);
    }
}

#undef Q8_GLU_ACC
#undef Q8_GLU_DOT

// 4 rows per lane: the weight image is read as RGBA, one texel = 4 quants of 4 rows, and each
// lane reads the activation itself. No subgroup ops. M must be a multiple of 4.
#define Q8_R4_ACC(j) { \
    const uint4  w = read_imageui(src0_q, (row + (k * 8 + j) * M) / 4); \
    const float4 y = read_imagef(src1, k * 8 + j); \
    acc += (float4)(dot(convert_float4(as_char4(w.s0)), y), dot(convert_float4(as_char4(w.s1)), y), \
                    dot(convert_float4(as_char4(w.s2)), y), dot(convert_float4(as_char4(w.s3)), y)); }

#ifdef ADRENO_GPU
REQD_SUBGROUP_SIZE_64
#endif
__kernel void kernel_gemv_noshuffle_q8_0_f32_r4(
        __read_only  image1d_buffer_t src0_q,   // quantized A, RGBA
        global half  * src0_d,                  // A scales
        __read_only  image1d_buffer_t src1,     // B
        global float * dst,
        ulong offsetd,
        int ne00,                               // K
        int ne01)                               // M
{
    const int lid  = get_local_id(0);
    const int sgid = get_local_id(1);
    const int nsg  = get_local_size(1);         // <= 8
    const int M    = ne01;
    const int row0 = get_global_id(0) * 4;
    const int row  = min(row0, M - 4);          // the grid is padded: read a valid row, guard the store

    float4 sum = 0.0f;
    for (int k = sgid; k < ne00 / QK8_0; k += nsg) {
        float4 acc = 0.0f;
        Q8_R4_ACC(0) Q8_R4_ACC(1) Q8_R4_ACC(2) Q8_R4_ACC(3)
        Q8_R4_ACC(4) Q8_R4_ACC(5) Q8_R4_ACC(6) Q8_R4_ACC(7)
        sum += acc * convert_float4(vload4(0, src0_d + row + k * M));
    }

    __local float4 lm[64 * 7];
    if (sgid > 0) {
        lm[(sgid - 1) * 64 + lid] = sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sgid == 0 && row0 < M) {
        for (int i = 0; i < nsg - 1; ++i) {
            sum += lm[i * 64 + lid];
        }
        vstore4(sum, 0, (global float *)((global char *)dst + offsetd) + row);
    }
}

// The same for NC = 2..4 activation columns: every weight texel is read once. A workgroup has n_lane
// lanes along the rows and splits K over the rest, so that a narrow weight still fills the device.
#define Q8_R4_COL(acc, c, j) { \
    const float4 y = read_imagef(src1, (c) * (ne00 / 4) + k * 8 + j); \
    acc += (float4)(dot(w0, y), dot(w1, y), dot(w2, y), dot(w3, y)); }

#define Q8_R4_MC_ACC(j, NC) { \
    const uint4  w  = read_imageui(src0_q, (row + (k * 8 + j) * M) / 4); \
    const float4 w0 = convert_float4(as_char4(w.s0)), w1 = convert_float4(as_char4(w.s1)); \
    const float4 w2 = convert_float4(as_char4(w.s2)), w3 = convert_float4(as_char4(w.s3)); \
    Q8_R4_COL(a0, 0, j) Q8_R4_COL(a1, 1, j) \
    if (NC > 2) Q8_R4_COL(a2, 2, j) \
    if (NC > 3) Q8_R4_COL(a3, 3, j) }

#define Q8_R4_MC_KERNEL(NC) \
__kernel void kernel_gemv_noshuffle_q8_0_f32_r4_mc##NC( \
        __read_only  image1d_buffer_t src0_q,   /* quantized A, RGBA */ \
        global half  * src0_d,                  /* A scales */ \
        __read_only  image1d_buffer_t src1,     /* B */ \
        global float * dst, \
        ulong offsetd, \
        int ne00,                               /* K */ \
        int ne01,                               /* M */ \
        int n_lane) \
{ \
    const int lid  = get_local_id(0); \
    const int lane = lid % n_lane; \
    const int nkp  = get_local_size(0) / n_lane;    /* parts of K */ \
    const int kp   = lid / n_lane; \
    const int M    = ne01; \
    const int row0 = (get_group_id(0) * n_lane + lane) * 4; \
    const int row  = min(row0, M - 4);          /* the grid is padded: read a valid row, guard the store */ \
\
    float4 s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f; \
    for (int k = kp; k < ne00 / QK8_0; k += nkp) { \
        float4 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f; \
        Q8_R4_MC_ACC(0, NC) Q8_R4_MC_ACC(1, NC) Q8_R4_MC_ACC(2, NC) Q8_R4_MC_ACC(3, NC) \
        Q8_R4_MC_ACC(4, NC) Q8_R4_MC_ACC(5, NC) Q8_R4_MC_ACC(6, NC) Q8_R4_MC_ACC(7, NC) \
        const float4 d = convert_float4(vload4(0, src0_d + row + k * M)); \
        s0 += a0 * d; \
        s1 += a1 * d; \
        if (NC > 2) s2 += a2 * d; \
        if (NC > 3) s3 += a3 * d; \
    } \
\
    __local float4 lm[256 * NC]; \
    lm[lid * NC + 0] = s0; \
    lm[lid * NC + 1] = s1; \
    if (NC > 2) lm[lid * NC + 2] = s2; \
    if (NC > 3) lm[lid * NC + 3] = s3; \
    barrier(CLK_LOCAL_MEM_FENCE); \
    if (kp == 0 && row0 < M) { \
        for (int i = lid + n_lane; i < (int)get_local_size(0); i += n_lane) { \
            s0 += lm[i * NC + 0]; \
            s1 += lm[i * NC + 1]; \
            if (NC > 2) s2 += lm[i * NC + 2]; \
            if (NC > 3) s3 += lm[i * NC + 3]; \
        } \
        global float * o = (global float *)((global char *)dst + offsetd) + row; \
        vstore4(s0, 0, o); \
        vstore4(s1, 0, o + M); \
        if (NC > 2) vstore4(s2, 0, o + 2 * M); \
        if (NC > 3) vstore4(s3, 0, o + 3 * M); \
    } \
}

#ifdef ADRENO_GPU
REQD_SUBGROUP_SIZE_64
#endif
Q8_R4_MC_KERNEL(2)
#ifdef ADRENO_GPU
REQD_SUBGROUP_SIZE_64
#endif
Q8_R4_MC_KERNEL(3)
#ifdef ADRENO_GPU
REQD_SUBGROUP_SIZE_64
#endif
Q8_R4_MC_KERNEL(4)

// Gate and up of one FFN over 2..4 columns with the GLU in the epilogue: the first half of the
// lanes sums the gate, the second half the up weight, each as in kernel_*_r4_mc.
#define Q8_GLU_MC_ACC(IMG, j, NC) { \
    const uint4  w  = read_imageui(IMG, (row + (k * 8 + j) * M) / 4); \
    const float4 w0 = convert_float4(as_char4(w.s0)), w1 = convert_float4(as_char4(w.s1)); \
    const float4 w2 = convert_float4(as_char4(w.s2)), w3 = convert_float4(as_char4(w.s3)); \
    Q8_R4_COL(a0, 0, j) Q8_R4_COL(a1, 1, j) \
    if (NC > 2) Q8_R4_COL(a2, 2, j) \
    if (NC > 3) Q8_R4_COL(a3, 3, j) }

#define Q8_GLU_MC_SUM(IMG, D, NC) \
    for (int k = kp; k < ne00 / QK8_0; k += nkp) { \
        float4 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f; \
        Q8_GLU_MC_ACC(IMG, 0, NC) Q8_GLU_MC_ACC(IMG, 1, NC) Q8_GLU_MC_ACC(IMG, 2, NC) Q8_GLU_MC_ACC(IMG, 3, NC) \
        Q8_GLU_MC_ACC(IMG, 4, NC) Q8_GLU_MC_ACC(IMG, 5, NC) Q8_GLU_MC_ACC(IMG, 6, NC) Q8_GLU_MC_ACC(IMG, 7, NC) \
        const float4 d = convert_float4(vload4(0, D + row + k * M)); \
        s0 += a0 * d; \
        s1 += a1 * d; \
        if (NC > 2) s2 += a2 * d; \
        if (NC > 3) s3 += a3 * d; \
    }

#define Q8_GLU_MC_KERNEL(NC) \
__kernel void kernel_gemv_noshuffle_q8_0_f32_glu_mc##NC( \
        __read_only  image1d_buffer_t gate_q,   /* RGBA */ \
        global half  * gate_d, \
        __read_only  image1d_buffer_t up_q,     /* RGBA */ \
        global half  * up_d, \
        __read_only  image1d_buffer_t src1, \
        global float * dst, \
        ulong offsetd, \
        int ne00,                               /* K */ \
        int ne01,                               /* M */ \
        int glu_op) \
{ \
    const int n_half = get_local_size(0) / 2; \
    const int lid    = get_local_id(0); \
    const int lane   = lid % 8; \
    const int nkp    = n_half / 8;              /* parts of K */ \
    const int kp     = (lid % n_half) / 8; \
    const int M      = ne01; \
    const int row0   = (get_group_id(0) * 8 + lane) * 4; \
    const int row    = min(row0, M - 4);        /* the grid is padded: read a valid row, guard the store */ \
\
    float4 s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f; \
    if (lid < n_half) { \
        Q8_GLU_MC_SUM(gate_q, gate_d, NC) \
    } else { \
        Q8_GLU_MC_SUM(up_q, up_d, NC) \
    } \
\
    __local float4 lm[256 * NC]; \
    lm[lid + 256 * 0] = s0; \
    lm[lid + 256 * 1] = s1; \
    if (NC > 2) lm[lid + 256 * 2] = s2; \
    if (NC > 3) lm[lid + 256 * 3] = s3; \
    barrier(CLK_LOCAL_MEM_FENCE); \
\
    const int c = lid / 8;                      /* 8 lanes per column */ \
    if (c < NC && row0 < M) { \
        float4 g = 0.0f, u = 0.0f; \
        for (int i = lane; i < n_half; i += 8) { \
            g += lm[c * 256 + i]; \
            u += lm[c * 256 + i + n_half]; \
        } \
        vstore4(q8_glu_act(g, glu_op) * u, 0, (global float *)((global char *)dst + offsetd) + c * M + row); \
    } \
}

#ifdef ADRENO_GPU
REQD_SUBGROUP_SIZE_64
#endif
Q8_GLU_MC_KERNEL(2)
#ifdef ADRENO_GPU
REQD_SUBGROUP_SIZE_64
#endif
Q8_GLU_MC_KERNEL(3)
#ifdef ADRENO_GPU
REQD_SUBGROUP_SIZE_64
#endif
Q8_GLU_MC_KERNEL(4)

// The gate projection of a hyper connection with the gated sum that follows it, for one token:
//   g = A*B has n_hc = 4 streams of n_embd rows, dst[i] = scale * sum_h x[h][i] * sigmoid(g[h][i])
// A workgroup makes 128 values of dst: 32 lanes of 4 rows x 4 streams x 4 parts of K.
#ifdef ADRENO_GPU
REQD_SUBGROUP_SIZE_64
#endif
__kernel void kernel_gemv_noshuffle_q8_0_f32_hc_pre(
        __read_only  image1d_buffer_t src0_q,   // quantized A, RGBA
        global half  * src0_d,                  // A scales
        __read_only  image1d_buffer_t src1,     // B
        global const float * x,
        ulong offsetx,
        global float * dst,
        ulong offsetd,
        int ne00,                               // K
        int n_embd,
        float scale)
{
    const int lid  = get_local_id(0);
    const int lane = lid % 32;
    const int h    = (lid / 32) % 4;
    const int kp   = lid / 128;
    const int M    = n_embd * 4;
    const int col  = (get_group_id(0) * 32 + lane) * 4;
    const int row  = col + h * n_embd;

    float4 sum = 0.0f;
    for (int k = kp; k < ne00 / QK8_0; k += 4) {
        float4 acc = 0.0f;
        Q8_R4_ACC(0) Q8_R4_ACC(1) Q8_R4_ACC(2) Q8_R4_ACC(3)
        Q8_R4_ACC(4) Q8_R4_ACC(5) Q8_R4_ACC(6) Q8_R4_ACC(7)
        sum += acc * convert_float4(vload4(0, src0_d + row + k * M));
    }

    __local float4 lm[512];
    lm[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 128) {
        const float4 g = lm[lid] + lm[lid + 128] + lm[lid + 256] + lm[lid + 384];
        const float4 v = vload4(0, (global const float *)((global const char *)x + offsetx) + row);
        sum = v * (1.0f / (1.0f + exp(-g)));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 128) {
        lm[lid] = sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 32) {
        const float4 r = lm[lid] + lm[lid + 32] + lm[lid + 64] + lm[lid + 96];
        vstore4(r * scale, 0, (global float *)((global char *)dst + offsetd) + col);
    }
}
#undef Q8_R4_ACC

// Multi-column (n_cols in [2..4]) variant of the decode GEMV below, for the spec/MTP
// verify batch: each block's weights are loaded once and reused across the columns.
// Per column the operand order matches the decode GEMV.
#define MC_COL_Q8_0(ts, c) \
    { if (slid < 4) { regB.s0123 = read_imagef(src1, (c)*COL_STRIDE     + slid*2 + k*8); \
                      regB.s4567 = read_imagef(src1, (c)*COL_STRIDE + 1 + slid*2 + k*8); } \
      dequantizeBlockAccum_ns_sgbroadcast_1(ts, regA, scale, regB); }
#ifdef ADRENO_GPU
REQD_SUBGROUP_SIZE_64
#endif
__kernel void kernel_gemv_noshuffle_q8_0_f32_mc(
        __read_only  image1d_buffer_t src0_q,  // quantized A
        global half  * src0_d,                 // A scales
        __read_only  image1d_buffer_t src1,    // B, n_cols columns of K
        global float * dst,                    // C, column-major [M x n_cols]
        ulong offsetd,
        int ne00,                              // K
        int ne01,                              // M
        int n_cols)
{
    uint groupId = get_local_id(1);
    uint gid     = get_global_id(0);
    ushort slid  = get_sub_group_local_id();

    uint K = ne00;
    uint M = ne01;

    uint LINE_STRIDE_A  = M;
    // Keep tail lanes active for subgroup ops, but read a valid weight row.
    uint gid_s = min(gid, LINE_STRIDE_A - 1);
    uint BLOCK_STRIDE_A = 8 * M;
    uint COL_STRIDE     = K / 4;   // float4 pixels per activation column

    __private uint8  regA;
    __private float8 regB;

    __private float ts0 = 0.0f;
    __private float ts1 = 0.0f;
    __private float ts2 = 0.0f;
    __private float ts3 = 0.0f;

    #pragma unroll 1
    for (uint k = groupId; k < (K / QK8_0); k += N_SIMDGROUP) {
        float scale = convert_float(src0_d[gid_s + k * LINE_STRIDE_A]);

        regA.s0 = read_imageui(src0_q, (gid_s + k * BLOCK_STRIDE_A + LINE_STRIDE_A * 0)).x;
        regA.s1 = read_imageui(src0_q, (gid_s + k * BLOCK_STRIDE_A + LINE_STRIDE_A * 1)).x;
        regA.s2 = read_imageui(src0_q, (gid_s + k * BLOCK_STRIDE_A + LINE_STRIDE_A * 2)).x;
        regA.s3 = read_imageui(src0_q, (gid_s + k * BLOCK_STRIDE_A + LINE_STRIDE_A * 3)).x;
        regA.s4 = read_imageui(src0_q, (gid_s + k * BLOCK_STRIDE_A + LINE_STRIDE_A * 4)).x;
        regA.s5 = read_imageui(src0_q, (gid_s + k * BLOCK_STRIDE_A + LINE_STRIDE_A * 5)).x;
        regA.s6 = read_imageui(src0_q, (gid_s + k * BLOCK_STRIDE_A + LINE_STRIDE_A * 6)).x;
        regA.s7 = read_imageui(src0_q, (gid_s + k * BLOCK_STRIDE_A + LINE_STRIDE_A * 7)).x;

        MC_COL_Q8_0(ts0, 0);
        MC_COL_Q8_0(ts1, 1);
        if (n_cols > 2) MC_COL_Q8_0(ts2, 2);
        if (n_cols > 3) MC_COL_Q8_0(ts3, 3);
    }

    // reduction in local memory, assumes #wave=4
    __local float4 reduceLM[SIMDGROUP_WIDTH * 3];
    float4 acc = (float4)(ts0, ts1, ts2, ts3);
    if (groupId == 1) reduceLM[SIMDGROUP_WIDTH * 0 + slid] = acc;
    if (groupId == 2) reduceLM[SIMDGROUP_WIDTH * 1 + slid] = acc;
    if (groupId == 3) reduceLM[SIMDGROUP_WIDTH * 2 + slid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (groupId == 0) {
        acc += reduceLM[SIMDGROUP_WIDTH * 0 + slid];
        acc += reduceLM[SIMDGROUP_WIDTH * 1 + slid];
        acc += reduceLM[SIMDGROUP_WIDTH * 2 + slid];
        dst = (global float*)((global char*)dst + offsetd);
        if (gid < M) {
            dst[0 * M + gid] = acc.s0;
            dst[1 * M + gid] = acc.s1;
            if (n_cols > 2) dst[2 * M + gid] = acc.s2;
            if (n_cols > 3) dst[3 * M + gid] = acc.s3;
        }
    }
}
#undef MC_COL_Q8_0

#ifdef ADRENO_GPU
REQD_SUBGROUP_SIZE_64
#endif
__kernel void kernel_gemv_noshuffle_q8_0_f32(
        __read_only  image1d_buffer_t src0_q,  // quantized A
        global half  * src0_d,  // A scales
        __read_only  image1d_buffer_t src1,    // B
        ulong offset1,            // offset to B (0)
        global float * dst,     // C
        ulong offsetd,            // offset to C
        int ne00,               // K
        int ne01,               // M
        int ne02,               // 1
        int ne10,               // K
        int ne12,               // 1
        int ne0,                // M
        int ne1,                // N
        int r2,                 // 1
        int r3)
{
    uint groupId = get_local_id(1);
    uint gid     = get_global_id(0);
    ushort slid    = get_sub_group_local_id();

    uint K = ne00;
    uint M = ne01;

    uint LINE_STRIDE_A = M;
    // The x-grid is padded to a whole wave, so the tail lanes hold a row past the packed
    // weight and only the stores below are guarded. Clamp the row every fetch reads; the
    // lanes stay active, which the sub_group ops in the dequant macros require.
    uint gid_s = min(gid, LINE_STRIDE_A - 1);
    uint BLOCK_STRIDE_A = 8 * M;   // 32 / 4 = 8

    __private uint8     regA;
    __private half      regS;
    __private float8    regB;

    __private float totalSum = (float)(0.0f);

    // loop along K in block granularity, skip 4 blocks every iter
    #pragma unroll 1 /* tell compiler not to unroll */
    for (uint k = groupId; k < (K / QK8_0); k += N_SIMDGROUP) {
        regS = src0_d[gid_s + k * LINE_STRIDE_A]; // each fiber loads scale of one rows
        // first 4 fibers in each wave load 8 B values to its private scope
        if (slid < 4) {
            regB.s0123 = read_imagef(src1, (slid * 2 + k * 8));
            regB.s4567 = read_imagef(src1, (1 + slid * 2 + k * 8));
        }

        // load weights for one block in consecutive rows
        regA.s0 = read_imageui(src0_q, (gid_s + k * BLOCK_STRIDE_A + LINE_STRIDE_A * 0)).x;
        regA.s1 = read_imageui(src0_q, (gid_s + k * BLOCK_STRIDE_A + LINE_STRIDE_A * 1)).x;
        regA.s2 = read_imageui(src0_q, (gid_s + k * BLOCK_STRIDE_A + LINE_STRIDE_A * 2)).x;
        regA.s3 = read_imageui(src0_q, (gid_s + k * BLOCK_STRIDE_A + LINE_STRIDE_A * 3)).x;
        regA.s4 = read_imageui(src0_q, (gid_s + k * BLOCK_STRIDE_A + LINE_STRIDE_A * 4)).x;
        regA.s5 = read_imageui(src0_q, (gid_s + k * BLOCK_STRIDE_A + LINE_STRIDE_A * 5)).x;
        regA.s6 = read_imageui(src0_q, (gid_s + k * BLOCK_STRIDE_A + LINE_STRIDE_A * 6)).x;
        regA.s7 = read_imageui(src0_q, (gid_s + k * BLOCK_STRIDE_A + LINE_STRIDE_A * 7)).x;

        dequantizeBlockAccum_ns_sgbroadcast_1(totalSum, regA, convert_float(regS), regB);
    }

    // reduction in local memory, assumes #wave=4
    __local float reduceLM[SIMDGROUP_WIDTH * 3];
    if (groupId == 1) reduceLM[SIMDGROUP_WIDTH * 0 + slid] = totalSum;
    if (groupId == 2) reduceLM[SIMDGROUP_WIDTH * 1 + slid] = totalSum;
    if (groupId == 3) reduceLM[SIMDGROUP_WIDTH * 2 + slid] = totalSum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (groupId == 0) totalSum += reduceLM[SIMDGROUP_WIDTH * 0 + slid];
    if (groupId == 0) totalSum += reduceLM[SIMDGROUP_WIDTH * 1 + slid];
    if (groupId == 0) totalSum += reduceLM[SIMDGROUP_WIDTH * 2 + slid];

    // 1 outputs per fiber in wave 0
    if (groupId == 0) {
        dst = (global float*)((global char*)dst + offsetd);
        // Guard the output row. The x-grid is padded to CEIL_DIV(M,wavesize)*wavesize,
        // so when ne01 is not a multiple of the wave size the tail work-items run past
        // row ne01 and would overrun dst into the adjacent tensor. No-op / byte-identical
        // when ne01 is wave-aligned (no padding).
        if (gid < M) dst[gid] = totalSum;
    }
}
