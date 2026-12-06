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

#define QK_K 256

constant float kvalues_iq4nl[16] = {
    -127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f,
      1.f,   13.f,  25.f,  38.f,  53.f,  69.f,  89.f, 113.f
};

// 8 sub blocks of 32 elements, same 16 entry codebook as iq4_nl
typedef struct {
    half   d;
    ushort scales_h;
    uchar  scales_l[QK_K/64];
    uchar  qs[QK_K/2];
} block_iq4_xs;

#ifdef INTEL_GPU
#define N_DST 4 // rows per subgroup
#define N_SG 2  // subgroups per work group
#define N_SIMDWIDTH 16
#elif defined (ADRENO_GPU)
#define N_DST 4
#define N_SG 2
#define N_SIMDWIDTH 64
#endif

// 8 lanes cover one super block, one sub block each
#define BLOCK_STRIDE (N_SIMDWIDTH/8)

// One packed uint holds 4 quant bytes = 8 weights. yl points at the activation
// for the first low nibble; the matching high nibbles are 16 slots further on.
inline float iq4xs_word(uint w, private float * yl) {
    float acc = 0.f;
    acc += yl[ 0] * kvalues_iq4nl[(w      ) & 0xf];
    acc += yl[16] * kvalues_iq4nl[(w >>  4) & 0xf];
    acc += yl[ 1] * kvalues_iq4nl[(w >>  8) & 0xf];
    acc += yl[17] * kvalues_iq4nl[(w >> 12) & 0xf];
    acc += yl[ 2] * kvalues_iq4nl[(w >> 16) & 0xf];
    acc += yl[18] * kvalues_iq4nl[(w >> 20) & 0xf];
    acc += yl[ 3] * kvalues_iq4nl[(w >> 24) & 0xf];
    acc += yl[19] * kvalues_iq4nl[(w >> 28) & 0xf];
    return acc;
}

// MUL_MAT_ID over AoS iq4_xs experts: one z slice per (token, expert slot).
#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
kernel void kernel_mul_mv_id_iq4_xs_f32(
    global char * src0,
    ulong         offset0,
    global char * src1,
    ulong         offset1,
    global char * src2,
    ulong         offset2,
    global char * dst,
    ulong         offsetd,
    int           ne00,
    int           ne01,
    ulong         nb01,
    ulong         nb02,
    int           ne11,
    int           ne12,
    ulong         nb11,
    ulong         nb12,
    int           ne20,
    int           ne21,
    ulong         nb21,
    int           ne0,
    int           ne1
) {
    src0 = src0 + offset0;
    src1 = src1 + offset1;
    src2 = src2 + offset2;
    dst  = dst  + offsetd;

    const int iid1 = get_group_id(2)/ne20;
    const int idx  = get_group_id(2)%ne20;

    const int i02 = ((global int *) (src2 + iid1*nb21))[idx];
    if (i02 == -1) { // skipped slot, the dst row is zeroed by kernel_moe_zero_dst
        return;
    }

    const int i11 = idx % ne11;
    const int i12 = iid1;

    global char  * src0_cur = src0 + (ulong)i02*nb02;
    global float * y        = (global float *) (src1 + (ulong)i11*nb11 + (ulong)i12*nb12);
    global float * dst_f32  = (global float *) (dst + ((ulong)idx*ne0 + (ulong)i12*ne1*ne0)*sizeof(float));

    const int ix = get_sub_group_local_id()/8;  // super block index
    const int it = get_sub_group_local_id()%8;  // sub block inside the super block

    const int nb = ne00/QK_K;

    const int first_row = (get_group_id(0)*N_SG + get_sub_group_id()) * N_DST;

    global block_iq4_xs * x = (global block_iq4_xs *) (src0_cur + (ulong)first_row*nb01);

    float yl[32];
    float sumf[N_DST] = {0.f};

    global float * y4 = y + ix * QK_K + 32 * it;

    for (int ib = ix; ib < nb; ib += BLOCK_STRIDE) {
        for (int i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        global char * xrow = (global char *)(x + ib);

        // only ne01 output rows exist; reading past them can pull in an inf scale
        for (int row = 0; row < N_DST && first_row + row < ne01; row++) {
            global block_iq4_xs * xb = (global block_iq4_xs *)(xrow + row*nb01);

            const int ls = ((xb->scales_l[it/2] >> (4*(it%2))) & 0xf) | (((xb->scales_h >> (2*it)) & 3) << 4);
            const float dl = (float)xb->d * (float)(ls - 32);

            // qs sits 8 bytes into a 136 byte block, so uint2 alignment holds but uint4 does not.
            global uint2 * q2 = (global uint2 *)(xb->qs + 16*it);
            const uint2 wa = q2[0];
            const uint2 wb = q2[1];
            float acc = 0.f;
            acc += iq4xs_word(wa.s0, yl +  0);
            acc += iq4xs_word(wa.s1, yl +  4);
            acc += iq4xs_word(wb.s0, yl +  8);
            acc += iq4xs_word(wb.s1, yl + 12);

            sumf[row] += dl * acc;
        }

        y4 += BLOCK_STRIDE * QK_K;
    }

    for (int row = 0; row < N_DST; ++row) {
        const float tot = sub_group_reduce_add(sumf[row]);
        if (get_sub_group_local_id() == 0 && first_row + row < ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}
