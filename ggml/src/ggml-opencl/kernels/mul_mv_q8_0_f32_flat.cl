#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#ifdef cl_intel_subgroups
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#else
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#endif

#ifdef cl_intel_required_subgroup_size
#pragma OPENCL EXTENSION cl_intel_required_subgroup_size : enable
#define INTEL_GPU 1
#define REQD_SUBGROUP_SIZE_16 __attribute__((intel_reqd_sub_group_size(16)))
#define REQD_SUBGROUP_SIZE_32 __attribute__((intel_reqd_sub_group_size(32)))
#elif defined(cl_qcom_reqd_sub_group_size)
#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable
#define ADRENO_GPU 1
#define REQD_SUBGROUP_SIZE_64  __attribute__((qcom_reqd_sub_group_size("half")))
#define REQD_SUBGROUP_SIZE_128 __attribute__((qcom_reqd_sub_group_size("full")))
#endif

#define QK8_0 32
typedef struct {
    half d;       // delta
    char qs[QK8_0]; // quants
} block_q8_0;

#define NB_Q8_0 8

#ifdef INTEL_GPU
#define N_R0_Q8_0 4 // number of rows each subgroup works on
#define N_SG_Q8_0 2 // number of subgroups in a work group
#define N_SIMDWIDTH 16 // subgroup size
#elif defined (ADRENO_GPU)
#define N_R0_Q8_0 4
#define N_SG_Q8_0 2
#define N_SIMDWIDTH 64
#endif

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
kernel void kernel_mul_mv_q8_0_f32_flat(
    global char * src0_q,
    global half * src0_d,
    global char * src1,
    ulong         offset1,
    global char * dst,
    ulong         offsetd,
    int           ne00,
    int           ne01,
    ulong         nb01,
    ulong         nb02,
    ulong         nb03,
    int           ne12,
    ulong         nb11,
    ulong         nb12,
    ulong         nb13,
    int           ne0,
    int           ne1,
    int           r2,
    int           r3
) {
    src1 = (global char*)((global char*)src1 + offset1);
    dst  = (global char*)((global char*)dst  + offsetd);

    int nb = ne00/QK8_0;

    int r0 = get_group_id(0);
    int r1 = get_group_id(1);
    int im = get_group_id(2);

    int first_row = (r0*N_SG_Q8_0 + get_sub_group_id()) * N_R0_Q8_0;
    // The x-grid is padded to whole subgroup row-groups, so the tail subgroups hold
    // first_row >= ne01 and the unguarded fetches below would read past src0. Slide the
    // window back; the rows it repeats are stored identically by the subgroup that owns them.
    first_row = min(first_row, max(ne01 - N_R0_Q8_0, 0));

    uint i12 = im%ne12;
    uint i13 = im/ne12;

    ulong offset_src1 = r1*nb11 + i12*nb12 + i13*nb13;
    global float * y  = (global float *) (src1 + offset_src1);

    // pointers to src0 rows
    uint offset_src0_base = first_row*nb01 + (i12/r2)*nb02 + (i13/r3)*nb03;

    global char * ax0, * ax1, * ax2, * ax3;
    global half * ad0, * ad1, * ad2, * ad3;
    uint offset_src0;

    offset_src0 = offset_src0_base + 0*nb01;
    offset_src0 = offset_src0/34;
    ax0 = (global char *) ((global char *) src0_q + offset_src0*sizeof(char)*QK8_0);
    ad0 = (global half *) ((global char *) src0_d + offset_src0*sizeof(half));

    offset_src0 = offset_src0_base + 1*nb01;
    offset_src0 = offset_src0/34;
    ax1 = (global char *) ((global char *) src0_q + offset_src0*sizeof(char)*QK8_0);
    ad1 = (global half *) ((global char *) src0_d + offset_src0*sizeof(half));

    offset_src0 = offset_src0_base + 2*nb01;
    offset_src0 = offset_src0/34;
    ax2 = (global char *) ((global char *) src0_q + offset_src0*sizeof(char)*QK8_0);
    ad2 = (global half *) ((global char *) src0_d + offset_src0*sizeof(half));

    offset_src0 = offset_src0_base + 3*nb01;
    offset_src0 = offset_src0/34;
    ax3 = (global char *) ((global char *) src0_q + offset_src0*sizeof(char)*QK8_0);
    ad3 = (global half *) ((global char *) src0_d + offset_src0*sizeof(half));

    const short ix = get_sub_group_local_id()/4;
    const short il = get_sub_group_local_id()%4;

    global float * yb = y + ix*QK8_0 + il*NB_Q8_0;

    float8 yl;
    float8 qv;
    float4 sumf = 0.f;
    float  sumq = 0.f;
    global char * qs;

    // each thread handles NB_Q8_0 quants at a time
    for (int ib = ix; ib < nb; ib += N_SIMDWIDTH/4) {
        yl = vload8(0, yb);

        qs = ax0 + ib*sizeof(char)*QK8_0 + il*NB_Q8_0;
        qv = convert_float8(vload8(0, qs));
        sumq = 0;
        sumq += qv.s0*yl.s0;
        sumq += qv.s1*yl.s1;
        sumq += qv.s2*yl.s2;
        sumq += qv.s3*yl.s3;
        sumq += qv.s4*yl.s4;
        sumq += qv.s5*yl.s5;
        sumq += qv.s6*yl.s6;
        sumq += qv.s7*yl.s7;
        sumf.s0 += sumq*ad0[ib];

        qs = ax1 + ib*sizeof(char)*QK8_0 + il*NB_Q8_0;
        qv = convert_float8(vload8(0, qs));
        sumq = 0;
        sumq += qv.s0*yl.s0;
        sumq += qv.s1*yl.s1;
        sumq += qv.s2*yl.s2;
        sumq += qv.s3*yl.s3;
        sumq += qv.s4*yl.s4;
        sumq += qv.s5*yl.s5;
        sumq += qv.s6*yl.s6;
        sumq += qv.s7*yl.s7;
        sumf.s1 += sumq*ad1[ib];

        qs = ax2 + ib*sizeof(char)*QK8_0 + il*NB_Q8_0;
        qv = convert_float8(vload8(0, qs));
        sumq = 0;
        sumq += qv.s0*yl.s0;
        sumq += qv.s1*yl.s1;
        sumq += qv.s2*yl.s2;
        sumq += qv.s3*yl.s3;
        sumq += qv.s4*yl.s4;
        sumq += qv.s5*yl.s5;
        sumq += qv.s6*yl.s6;
        sumq += qv.s7*yl.s7;
        sumf.s2 += sumq*ad2[ib];

        qs = ax3 + ib*sizeof(char)*QK8_0 + il*NB_Q8_0;
        qv = convert_float8(vload8(0, qs));
        sumq = 0;
        sumq += qv.s0*yl.s0;
        sumq += qv.s1*yl.s1;
        sumq += qv.s2*yl.s2;
        sumq += qv.s3*yl.s3;
        sumq += qv.s4*yl.s4;
        sumq += qv.s5*yl.s5;
        sumq += qv.s6*yl.s6;
        sumq += qv.s7*yl.s7;
        sumf.s3 += sumq*ad3[ib];

        yb += N_SIMDWIDTH*NB_Q8_0;
    }

    global float * dst_f32 = (global float *) dst + (ulong)im*ne0*ne1 + (ulong)r1*ne0;

    float4 tot = (float4)(
        sub_group_reduce_add(sumf.s0),
        sub_group_reduce_add(sumf.s1),
        sub_group_reduce_add(sumf.s2),
        sub_group_reduce_add(sumf.s3)
    );

    if (get_sub_group_local_id() == 0) {
        if (first_row + 0 < ne01) {
            dst_f32[first_row + 0] = tot.s0;
        }
        if (first_row + 1 < ne01) {
            dst_f32[first_row + 1] = tot.s1;
        }
        if (first_row + 2 < ne01) {
            dst_f32[first_row + 2] = tot.s2;
        }
        if (first_row + 3 < ne01) {
            dst_f32[first_row + 3] = tot.s3;
        }
    }
}

#ifdef ADRENO_GPU
// Single column, 4 rows per workgroup of one subgroup. Each lane reads 16 quants of a row at
// a time, 2 lanes share a block, and the activation comes from an image.
#define ROW_Q8_0(acc, r) { \
    const uint   b  = blk0 + (r)*nb + ib; \
    const float16 qv = convert_float16(vload16(b*2 + il, src0_q)); \
    acc += (dot(qv.s0123, y.s0123) + dot(qv.s4567, y.s4567) + \
            dot(qv.s89ab, y.s89ab) + dot(qv.scdef, y.scdef)) * (float)src0_d[b]; }

REQD_SUBGROUP_SIZE_64
kernel void kernel_mul_mv_q8_0_f32_flat_r4(
    global char * src0_q,
    global half * src0_d,
    __read_only image1d_buffer_t src1,
    global float * dst,
    ulong         offsetd,
    int           ne00,
    int           ne01
) {
    dst = (global float *)((global char *)dst + offsetd);

    const uint nb = ne00/QK8_0;

    // the last group slides back over rows the previous one also stores (same values)
    const uint first_row = min((int)get_group_id(0)*4, ne01 - 4);
    const uint blk0      = first_row*nb;

    const uint ix = get_sub_group_local_id()/2;
    const uint il = get_sub_group_local_id()%2;

    float4 sumf = 0.f;
    for (uint ib = ix; ib < nb; ib += N_SIMDWIDTH/2) {
        const int p = (ib*2 + il)*4;
        const float16 y = (float16)(read_imagef(src1, p), read_imagef(src1, p + 1),
                                    read_imagef(src1, p + 2), read_imagef(src1, p + 3));
        ROW_Q8_0(sumf.s0, 0);
        ROW_Q8_0(sumf.s1, 1);
        ROW_Q8_0(sumf.s2, 2);
        ROW_Q8_0(sumf.s3, 3);
    }

    const float4 tot = (float4)(
        sub_group_reduce_add(sumf.s0),
        sub_group_reduce_add(sumf.s1),
        sub_group_reduce_add(sumf.s2),
        sub_group_reduce_add(sumf.s3)
    );

    if (get_sub_group_local_id() == 0) {
        vstore4(tot, 0, dst + first_row);
    }
}

// The same with the scale and the silu that follow in a hyper connection: dst = scale*A*B + bias,
// dst_u = silu(dst) over the first n_u rows. ne01 and n_u are multiples of 4.
REQD_SUBGROUP_SIZE_64
kernel void kernel_mul_mv_q8_0_f32_flat_r4_silu(
    global char * src0_q,
    global half * src0_d,
    __read_only image1d_buffer_t src1,
    global float * dst,
    ulong         offsetd,
    global float * dst_u,
    ulong         offsetu,
    int           ne00,
    int           ne01,
    int           n_u,
    float         scale,
    float         bias
) {
    dst   = (global float *)((global char *)dst   + offsetd);
    dst_u = (global float *)((global char *)dst_u + offsetu);

    const uint nb = ne00/QK8_0;

    // the last group slides back over rows the previous one also stores (same values)
    const uint first_row = min((int)get_group_id(0)*4, ne01 - 4);
    const uint blk0      = first_row*nb;

    const uint ix = get_sub_group_local_id()/2;
    const uint il = get_sub_group_local_id()%2;

    float4 sumf = 0.f;
    for (uint ib = ix; ib < nb; ib += N_SIMDWIDTH/2) {
        const int p = (ib*2 + il)*4;
        const float16 y = (float16)(read_imagef(src1, p), read_imagef(src1, p + 1),
                                    read_imagef(src1, p + 2), read_imagef(src1, p + 3));
        ROW_Q8_0(sumf.s0, 0);
        ROW_Q8_0(sumf.s1, 1);
        ROW_Q8_0(sumf.s2, 2);
        ROW_Q8_0(sumf.s3, 3);
    }

    const float4 tot = (float4)(
        sub_group_reduce_add(sumf.s0),
        sub_group_reduce_add(sumf.s1),
        sub_group_reduce_add(sumf.s2),
        sub_group_reduce_add(sumf.s3)
    );

    if (get_sub_group_local_id() == 0) {
        const float4 s = tot * scale + bias;
        vstore4(s, 0, dst + first_row);
        if (first_row < n_u) {
            vstore4(s / (1.0f + exp(-s)), 0, dst_u + first_row);
        }
    }
}

// The same for NC = 2..4 columns: every weight block is read once. 8 quants per lane, 4 lanes share a
// block: 16 would take more registers than 3 and 4 columns have.
#define DOT_Q8_0(c) (dot(q0, y0##c) + dot(q1, y1##c))

#define COL_Q8_0(c, i) \
    const float4 y0##c = read_imagef(src1, p + i*stride), y1##c = read_imagef(src1, p + i*stride + 1);

#define ROW_MC_Q8_0(acc, r, NC) { \
    const uint   b  = blk0 + (r)*nb + ib; \
    const char8  qc = vload8(b*4 + il, src0_q); \
    const float4 q0 = convert_float4(qc.lo), q1 = convert_float4(qc.hi); \
    const float  d  = src0_d[b]; \
    acc.s0 += DOT_Q8_0(0)*d; \
    acc.s1 += DOT_Q8_0(1)*d; \
    if (NC > 2) { acc.s2 += DOT_Q8_0(2)*d; } \
    if (NC > 3) { acc.s3 += DOT_Q8_0(3)*d; } }

// t<c> = the 4 rows of column c
#define SUM_MC_Q8_0(c, s) \
    const float4 t##c = (float4)(sub_group_reduce_add(a0.s), sub_group_reduce_add(a1.s), \
                                 sub_group_reduce_add(a2.s), sub_group_reduce_add(a3.s));

#define FLAT_R4_MC_SUM(NC) \
    const uint nb     = ne00/QK8_0; \
    const int  stride = ne00/4; \
\
    /* the last group slides back over rows the previous one also stores (same values) */ \
    const int  first_row = min((int)get_group_id(0)*4, ne01 - 4); \
    const uint blk0      = first_row*nb; \
\
    const uint ix = get_sub_group_local_id()/4; \
    const uint il = get_sub_group_local_id()%4; \
\
    float4 a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;  /* row r, component = column */ \
    for (uint ib = ix; ib < nb; ib += N_SIMDWIDTH/4) { \
        const int p = (ib*4 + il)*2; \
        COL_Q8_0(0, 0) COL_Q8_0(1, 1) COL_Q8_0(2, (NC > 2 ? 2 : 0)) COL_Q8_0(3, (NC > 3 ? 3 : 0)) \
        ROW_MC_Q8_0(a0, 0, NC) \
        ROW_MC_Q8_0(a1, 1, NC) \
        ROW_MC_Q8_0(a2, 2, NC) \
        ROW_MC_Q8_0(a3, 3, NC) \
    } \
    SUM_MC_Q8_0(0, s0) SUM_MC_Q8_0(1, s1) SUM_MC_Q8_0(2, s2) SUM_MC_Q8_0(3, s3)

#define FLAT_R4_MC_KERNEL(NC) \
REQD_SUBGROUP_SIZE_64 \
kernel void kernel_mul_mv_q8_0_f32_flat_r4_mc##NC( \
    global char * src0_q, \
    global half * src0_d, \
    __read_only image1d_buffer_t src1, \
    global float * dst, \
    ulong         offsetd, \
    int           ne00, \
    int           ne01 \
) { \
    FLAT_R4_MC_SUM(NC) \
\
    if (get_sub_group_local_id() == 0) { \
        dst = (global float *)((global char *)dst + offsetd) + first_row; \
        vstore4(t0, 0, dst); \
        vstore4(t1, 0, dst + ne01); \
        if (NC > 2) { vstore4(t2, 0, dst + 2*ne01); } \
        if (NC > 3) { vstore4(t3, 0, dst + 3*ne01); } \
    } \
}

FLAT_R4_MC_KERNEL(2)
FLAT_R4_MC_KERNEL(3)
FLAT_R4_MC_KERNEL(4)

// The same with the scale and the silu of kernel_mul_mv_q8_0_f32_flat_r4_silu
#define STORE_SILU_Q8_0(c) { \
    const float4 s = t##c*scale + bias; \
    vstore4(s, 0, dst + c*ne01 + first_row); \
    if (first_row < n_u) { \
        vstore4(s / (1.0f + exp(-s)), 0, dst_u + c*n_u + first_row); \
    } }

#define FLAT_R4_SILU_MC_KERNEL(NC) \
REQD_SUBGROUP_SIZE_64 \
kernel void kernel_mul_mv_q8_0_f32_flat_r4_silu_mc##NC( \
    global char * src0_q, \
    global half * src0_d, \
    __read_only image1d_buffer_t src1, \
    global float * dst, \
    ulong         offsetd, \
    global float * dst_u, \
    ulong         offsetu, \
    int           ne00, \
    int           ne01, \
    int           n_u, \
    float         scale, \
    float         bias \
) { \
    FLAT_R4_MC_SUM(NC) \
\
    if (get_sub_group_local_id() == 0) { \
        dst   = (global float *)((global char *)dst   + offsetd); \
        dst_u = (global float *)((global char *)dst_u + offsetu); \
        STORE_SILU_Q8_0(0) \
        STORE_SILU_Q8_0(1) \
        if (NC > 2) STORE_SILU_Q8_0(2) \
        if (NC > 3) STORE_SILU_Q8_0(3) \
    } \
}

FLAT_R4_SILU_MC_KERNEL(2)
FLAT_R4_SILU_MC_KERNEL(3)
FLAT_R4_SILU_MC_KERNEL(4)
#endif
