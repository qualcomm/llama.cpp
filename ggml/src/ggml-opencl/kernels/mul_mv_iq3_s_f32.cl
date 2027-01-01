#pragma OPENCL EXTENSION cl_khr_fp16 : enable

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

#ifndef IQ_MV_VEC
#define IQ_MV_VEC 1
#endif
#define IQ3S_N_SCALE (QK_K/64)

typedef struct {
    half  d;
    uchar qs[QK_K/4];
    uchar qh[QK_K/32];
    uchar signs[QK_K/8];
    uchar scales[IQ3S_N_SCALE];
} block_iq3_s;

// iq3s_grid: 512 entries x 4 bytes = 2 KB
constant uint iq3s_grid[512] = {
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101
};

#undef N_DST
#undef N_SIMDGROUP
#undef N_SIMDWIDTH

#ifdef INTEL_GPU
#define N_DST 4
#define N_SIMDGROUP 1
#define N_SIMDWIDTH 16
#elif defined (ADRENO_GPU)
#define N_DST 4
#define N_SIMDGROUP 1
#define N_SIMDWIDTH 64
#endif

#undef  BLOCK_STRIDE
// 8 threads cover one super block, one 32 element sub block each
#define BLOCK_STRIDE (N_SIMDWIDTH/8)

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
kernel void kernel_mul_mv_iq3_s_f32(
        global char * src0,
        int offset0,
        global char * src1,
        int offset1,
        global char * dst,
        int offsetd,
        int ne00,
        int ne01,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        int ne12,
        ulong nb11,
        ulong nb12,
        ulong nb13,
        int ne0,
        int ne1,
        int r2,
        int r3
) {
    src0 = src0 + offset0;
    src1 = src1 + offset1;
    dst  = dst  + offsetd;

    int ix = get_sub_group_local_id()/8;  // super block index
    int it = get_sub_group_local_id()%8;  // sub block inside the super block

    int nb = ne00/QK_K;

    int r0 = get_group_id(0);
    int r1 = get_group_id(1);
    int im = get_group_id(2);
    int first_row = (r0 * N_SIMDGROUP + get_sub_group_id()) * N_DST;

    int i12 = im%ne12;
    int i13 = im/ne12;

    int offset_src0 = first_row*nb01 + (i12/r2)*nb02 + (i13/r3)*nb03;
    int offset_src1 =        r1*nb11 + (i12   )*nb12 + (i13   )*nb13;

    global block_iq3_s * x = (global block_iq3_s *) (src0 + offset_src0);
    global float         * y = (global float         *) (src1 + offset_src1);

    float yl[32];
    float sumf[N_DST] = {0.f};
    float all_sum;

    global float * y4 = y + ix * QK_K + 32 * it;

    for (int ib = ix; ib < nb; ib += BLOCK_STRIDE) {
        for (int i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        global char * xrow = (global char *)(x + ib);

        // keep the trip count fixed and clamp instead of skipping: rows past
        // ne01 re-read row 0, and their sums are dropped at the store
        for (int row = 0; row < N_DST; row++) {
            int rsafe = (first_row + row < ne01) ? row : 0;
            global block_iq3_s * xb = (global block_iq3_s *)(xrow + rsafe*nb01);

            uchar nib = (it & 1) ? (xb->scales[it >> 1] >> 4) : (xb->scales[it >> 1] & 0xf);
            float db  = (float)xb->d * (float)(1 + 2*nib);

            uchar qhb = xb->qh[it];
            global uchar * qsb = xb->qs + 8*it;
            global uchar * sgb = xb->signs + 4*it;

            float acc = 0.f;
#if IQ_MV_VEC
            // block is 110 bytes: qs starts at +2 and signs at +74, so both runs
            // are ushort aligned but not uint aligned
            ushort4 qv = vload4(0, (global ushort *)qsb);
            ushort2 sv = vload2(0, (global ushort *)sgb);
            ushort  qp[4] = { qv.s0, qv.s1, qv.s2, qv.s3 };
            ushort  sp[2] = { sv.s0, sv.s1 };
#endif
            for (int l = 0; l < 4; ++l) {
#if IQ_MV_VEC
                uint i1 = (uint)(qp[l] & 0xff) | (((uint)qhb << (8-2*l)) & 256);
                uint i2 = (uint)(qp[l] >>    8) | (((uint)qhb << (7-2*l)) & 256);
                uchar sg = (l & 1) ? (uchar)(sp[l>>1] >> 8) : (uchar)(sp[l>>1] & 0xff);
#else
                uint i1 = (uint)qsb[2*l+0] | (((uint)qhb << (8-2*l)) & 256);
                uint i2 = (uint)qsb[2*l+1] | (((uint)qhb << (7-2*l)) & 256);
                uchar sg = sgb[l];
#endif
                uint g1 = iq3s_grid[i1];
                uint g2 = iq3s_grid[i2];
                for (int j = 0; j < 4; ++j) {
                    acc += yl[8*l+j+0] * (float)((g1 >> (8*j)) & 0xFF) * ((sg & (1 << j))     ? -1.f : 1.f);
                    acc += yl[8*l+j+4] * (float)((g2 >> (8*j)) & 0xFF) * ((sg & (1 << (j+4))) ? -1.f : 1.f);
                }
            }

            sumf[row] += db * acc;
        }

        y4 += BLOCK_STRIDE * QK_K;
    }

    global float * dst_f32 = (global float *) dst + im*ne0*ne1 + r1*ne0;

    for (int row = 0; row < N_DST; ++row) {
        all_sum = sub_group_reduce_add(sumf[row]);
        if (first_row + row < ne01) {
            if (get_sub_group_local_id() == 0) {
                dst_f32[first_row + row] = all_sum;
            }
        }
    }
}

// ---- MUL_MAT_ID variant (generated from the dense kernel above) ----
#ifdef cl_khr_subgroup_shuffle
#pragma OPENCL EXTENSION cl_khr_subgroup_shuffle : enable
#define IQID_SHUFFLE 1
#define iqid_shx(v, m) sub_group_shuffle_xor((v), (m))
#elif defined(cl_qcom_subgroup_shuffle)
#pragma OPENCL EXTENSION cl_qcom_subgroup_shuffle : enable
#define IQID_SHUFFLE 1
#define iqid_shx(v, m) qcom_sub_group_shuffle_xor((v), (m), CLK_SUB_GROUP_SHUFFLE_WIDTH_WAVE_SIZE_QCOM, 0.0f)
#else
#define IQID_SHUFFLE 0
#endif

// rows per row group of the MUL_MAT_ID GEMV: 8 amortize the activation load over enough
// 3 bit weight bytes; the host sizes the grid with it
#define MVID_NDST 8

// the MUL_MAT_ID GEMV reads the grid through the image, as the iq2/iq3_xxs ones do
#define IQID_GRID(i) (read_imageui(grid_img, (int)(i)).x)

// the four signs of a grid half are applied by XOR-ing the float sign bit
inline float4 iqid_vals(uint gv, uint sgv, uint base) {
    const uint  s   = sgv >> base;
    const uint4 sgn = (uint4)(s << 31, s << 30, s << 29, s << 28) & 0x80000000u;
    return as_float4(as_uint4(convert_float4(as_uchar4(gv))) ^ sgn);
}

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
kernel void kernel_mul_mv_id_iq3_s_f32(
        global char * src0,
        ulong offset0,
        global char * src1,
        ulong offset1,
        global char * src2,
        ulong offset2,
        global char * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        ulong nb01,
        ulong nb02,
        int ne11,
        int ne12,
        ulong nb11,
        ulong nb12,
        int ne20,
        int ne21,
        ulong nb21,
        int ne0,
        int ne1,
        __read_only image1d_buffer_t grid_img
) {
    src0 = src0 + offset0;
    src1 = src1 + offset1;
    src2 = src2 + offset2;
    dst  = dst  + offsetd;

    int ix = get_sub_group_local_id()/8;  // super block index
    int it = get_sub_group_local_id()%8;  // sub block inside the super block

    int nb = ne00/QK_K;

    // A short row (ne00 < BLOCK_STRIDE super blocks, e.g. the 512-wide MoE down) would leave
    // the spare ix lanes idle: give them more rows instead. rpg row groups of MVID_NDST rows per
    // subgroup; the host sizes the grid with the same rpg. Lanes past rpg*nbs (nb not a power
    // of two) do no work.
    const int nbs = nb < BLOCK_STRIDE ? nb : BLOCK_STRIDE;
    const int rpg = BLOCK_STRIDE / nbs;
    const int ixr = ix / nbs;
    ix = ix % nbs;

    int r0 = get_group_id(0);
    int r1 = get_group_id(1);
    // one z slice per (token, expert slot)
    const int iid1 = (int)get_group_id(2)/ne20;
    const int idx  = (int)get_group_id(2)%ne20;
    const int i02  = ((global int *) (src2 + iid1*nb21))[idx];
    if (i02 == -1) { // skipped slot, the dst row is zeroed by kernel_moe_zero_dst
        return;
    }
    const int i11  = idx % ne11;
    const int base_row  = (r0 * N_SIMDGROUP + get_sub_group_id()) * rpg * MVID_NDST;
    const int first_row = base_row + ixr * MVID_NDST;

    ulong offset_src0 = (ulong)i02*nb02;
    ulong offset_src1 = (ulong)i11*nb11 + (ulong)iid1*nb12;

    global block_iq3_s * x = (global block_iq3_s *) (src0 + offset_src0);
    global float       * y = (global float       *) (src1 + offset_src1);

    float4 yv[8];
    float sumf[MVID_NDST] = {0.f};
    float all_sum;

    global float * y4 = y + ix * QK_K + 32 * it;

    for (int ib = (ixr < rpg ? ix : nb); ib < nb; ib += nbs) {
        for (int i = 0; i < 8; ++i) {
            yv[i] = vload4(i, y4);
        }

        global char * xrow = (global char *)(x + ib);

        // keep the trip count fixed and clamp instead of skipping: rows past
        // ne01 re-read the last row, and their sums are dropped at the store
        for (int row = 0; row < MVID_NDST; row++) {
            int rsafe = min(first_row + row, ne01 - 1);
            global block_iq3_s * xb = (global block_iq3_s *)(xrow + rsafe*nb01);

            uchar nib = (it & 1) ? (xb->scales[it >> 1] >> 4) : (xb->scales[it >> 1] & 0xf);
            float db  = (float)xb->d * (float)(1 + 2*nib);

            uint qhb = xb->qh[it];

            // block is 110 bytes: qs starts at +2 and signs at +74, so both runs
            // are ushort aligned but not uint aligned
            ushort4 qv = vload4(0, (global ushort *)(xb->qs + 8*it));
            ushort2 sv = vload2(0, (global ushort *)(xb->signs + 4*it));
            ushort  qp[4] = { qv.s0, qv.s1, qv.s2, qv.s3 };
            uint    sw = (uint)sv.s0 | ((uint)sv.s1 << 16);

            float acc = 0.f;
            for (int l = 0; l < 4; ++l) {
                const uint i1 = (uint)(qp[l] & 0xff) | ((qhb << (8-2*l)) & 256);
                const uint i2 = (uint)(qp[l] >>   8) | ((qhb << (7-2*l)) & 256);
                const uint sg = sw >> (8*l);
                acc += dot(yv[2*l+0], iqid_vals(IQID_GRID(i1), sg, 0u))
                     + dot(yv[2*l+1], iqid_vals(IQID_GRID(i2), sg, 4u));
            }

            sumf[row] += db * acc;
        }

        y4 += nbs * QK_K;
    }

    global float * dst_f32 = (global float *) dst + (ulong)idx*ne0 + (ulong)iid1*ne1*ne0;

#if IQID_SHUFFLE && MVID_NDST == 8
    if ((nbs & (nbs - 1)) == 0) {
        // Reduce-scatter: the 8 lanes of a super block (it) each end up holding one row,
        // three xor steps halving the row vector; the remaining lanes of the row group
        // (nbs*8, a power of two) are folded by a plain butterfly.
        const uint lane = get_sub_group_local_id();
        const float4 lo4 = (float4)(sumf[0], sumf[1], sumf[2], sumf[3]);
        const float4 hi4 = (float4)(sumf[4], sumf[5], sumf[6], sumf[7]);
        const bool   u1  = (lane & 1u) != 0;
        const float4 k4  = u1 ? hi4 : lo4;
        const float4 x4  = u1 ? lo4 : hi4;
        const float4 s4  = k4 + (float4)(iqid_shx(x4.s0, 1u), iqid_shx(x4.s1, 1u), iqid_shx(x4.s2, 1u), iqid_shx(x4.s3, 1u));
        const bool   u2  = (lane & 2u) != 0;
        const float2 k2  = u2 ? s4.hi : s4.lo;
        const float2 x2  = u2 ? s4.lo : s4.hi;
        const float2 s2  = k2 + (float2)(iqid_shx(x2.s0, 2u), iqid_shx(x2.s1, 2u));
        const bool   u3  = (lane & 4u) != 0;
        float s1 = (u3 ? s2.s1 : s2.s0) + iqid_shx(u3 ? s2.s0 : s2.s1, 4u);
        // constant masks, every lane shuffling: a shuffle in a loop crashes the Adreno 850 (E17)
        // compiler, so the fold over the rest of the row group is unrolled and selected
        const float f8  = iqid_shx(s1, 8u);
        s1 += nbs >= 2 ? f8  : 0.f;
        const float f16 = iqid_shx(s1, 16u);
        s1 += nbs >= 4 ? f16 : 0.f;
        const float f32 = iqid_shx(s1, 32u);
        s1 += nbs >= 8 ? f32 : 0.f;
        const int r = first_row + (int)(((lane & 1u) << 2) | (lane & 2u) | ((lane >> 2) & 1u));
        if (ix == 0 && ixr < rpg && r < ne01) {
            dst_f32[r] = s1;
        }
        return;
    }
#endif
    for (int g = 0; g < rpg; ++g) {
        for (int row = 0; row < MVID_NDST; ++row) {
            all_sum = sub_group_reduce_add(ixr == g ? sumf[row] : 0.f);
            const int r = base_row + g * MVID_NDST + row;
            if (r < ne01 && get_sub_group_local_id() == 0) {
                dst_f32[r] = all_sum;
            }
        }
    }
}

// ---- MoE prefill GEMM (tiled, AoS weights) ----
// One lane = one output row; the 32 activations of the K step are shared through local memory as
// half4 [token][4]: 16 token columns per half4 row group, same packing as kernel_gemm_moe_f16_f32_ns.
#define MOE_GEMM_DOT16(a_reg, b_lm, c_reg, lm_offset) \
    acc.s0 = dot(a_reg.s0123, b_lm[lm_offset + 0]);  acc.s1 = dot(a_reg.s0123, b_lm[lm_offset + 1]); \
    acc.s2 = dot(a_reg.s0123, b_lm[lm_offset + 2]);  acc.s3 = dot(a_reg.s0123, b_lm[lm_offset + 3]); \
    acc.s4 = dot(a_reg.s0123, b_lm[lm_offset + 4]);  acc.s5 = dot(a_reg.s0123, b_lm[lm_offset + 5]); \
    acc.s6 = dot(a_reg.s0123, b_lm[lm_offset + 6]);  acc.s7 = dot(a_reg.s0123, b_lm[lm_offset + 7]); \
    acc.s8 = dot(a_reg.s0123, b_lm[lm_offset + 8]);  acc.s9 = dot(a_reg.s0123, b_lm[lm_offset + 9]); \
    acc.sa = dot(a_reg.s0123, b_lm[lm_offset + 10]); acc.sb = dot(a_reg.s0123, b_lm[lm_offset + 11]); \
    acc.sc = dot(a_reg.s0123, b_lm[lm_offset + 12]); acc.sd = dot(a_reg.s0123, b_lm[lm_offset + 13]); \
    acc.se = dot(a_reg.s0123, b_lm[lm_offset + 14]); acc.sf = dot(a_reg.s0123, b_lm[lm_offset + 15]); \
    acc.s0 += dot(a_reg.s4567, b_lm[lm_offset + 32]); acc.s1 += dot(a_reg.s4567, b_lm[lm_offset + 33]); \
    acc.s2 += dot(a_reg.s4567, b_lm[lm_offset + 34]); acc.s3 += dot(a_reg.s4567, b_lm[lm_offset + 35]); \
    acc.s4 += dot(a_reg.s4567, b_lm[lm_offset + 36]); acc.s5 += dot(a_reg.s4567, b_lm[lm_offset + 37]); \
    acc.s6 += dot(a_reg.s4567, b_lm[lm_offset + 38]); acc.s7 += dot(a_reg.s4567, b_lm[lm_offset + 39]); \
    acc.s8 += dot(a_reg.s4567, b_lm[lm_offset + 40]); acc.s9 += dot(a_reg.s4567, b_lm[lm_offset + 41]); \
    acc.sa += dot(a_reg.s4567, b_lm[lm_offset + 42]); acc.sb += dot(a_reg.s4567, b_lm[lm_offset + 43]); \
    acc.sc += dot(a_reg.s4567, b_lm[lm_offset + 44]); acc.sd += dot(a_reg.s4567, b_lm[lm_offset + 45]); \
    acc.se += dot(a_reg.s4567, b_lm[lm_offset + 46]); acc.sf += dot(a_reg.s4567, b_lm[lm_offset + 47]); \
    c_reg += convert_float16(acc); \
    acc.s0 = dot(a_reg.s89ab, b_lm[lm_offset + 64]);  acc.s1 = dot(a_reg.s89ab, b_lm[lm_offset + 65]); \
    acc.s2 = dot(a_reg.s89ab, b_lm[lm_offset + 66]);  acc.s3 = dot(a_reg.s89ab, b_lm[lm_offset + 67]); \
    acc.s4 = dot(a_reg.s89ab, b_lm[lm_offset + 68]);  acc.s5 = dot(a_reg.s89ab, b_lm[lm_offset + 69]); \
    acc.s6 = dot(a_reg.s89ab, b_lm[lm_offset + 70]);  acc.s7 = dot(a_reg.s89ab, b_lm[lm_offset + 71]); \
    acc.s8 = dot(a_reg.s89ab, b_lm[lm_offset + 72]);  acc.s9 = dot(a_reg.s89ab, b_lm[lm_offset + 73]); \
    acc.sa = dot(a_reg.s89ab, b_lm[lm_offset + 74]);  acc.sb = dot(a_reg.s89ab, b_lm[lm_offset + 75]); \
    acc.sc = dot(a_reg.s89ab, b_lm[lm_offset + 76]);  acc.sd = dot(a_reg.s89ab, b_lm[lm_offset + 77]); \
    acc.se = dot(a_reg.s89ab, b_lm[lm_offset + 78]);  acc.sf = dot(a_reg.s89ab, b_lm[lm_offset + 79]); \
    acc.s0 += dot(a_reg.scdef, b_lm[lm_offset + 96]);  acc.s1 += dot(a_reg.scdef, b_lm[lm_offset + 97]); \
    acc.s2 += dot(a_reg.scdef, b_lm[lm_offset + 98]);  acc.s3 += dot(a_reg.scdef, b_lm[lm_offset + 99]); \
    acc.s4 += dot(a_reg.scdef, b_lm[lm_offset + 100]); acc.s5 += dot(a_reg.scdef, b_lm[lm_offset + 101]); \
    acc.s6 += dot(a_reg.scdef, b_lm[lm_offset + 102]); acc.s7 += dot(a_reg.scdef, b_lm[lm_offset + 103]); \
    acc.s8 += dot(a_reg.scdef, b_lm[lm_offset + 104]); acc.s9 += dot(a_reg.scdef, b_lm[lm_offset + 105]); \
    acc.sa += dot(a_reg.scdef, b_lm[lm_offset + 106]); acc.sb += dot(a_reg.scdef, b_lm[lm_offset + 107]); \
    acc.sc += dot(a_reg.scdef, b_lm[lm_offset + 108]); acc.sd += dot(a_reg.scdef, b_lm[lm_offset + 109]); \
    acc.se += dot(a_reg.scdef, b_lm[lm_offset + 110]); acc.sf += dot(a_reg.scdef, b_lm[lm_offset + 111]); \
    c_reg += convert_float16(acc);

kernel void kernel_gemm_moe_iq3_s_f32_aos(
        global char *                 src0,      // iq3_s expert weights, AoS, [n_expert][ne01] rows of nb01 bytes
        ulong                         offset0,
        __read_only  image1d_buffer_t src1,      // reordered activations (f32), tiles of 32 tokens
        global uint *                 src2,      // post-router out indices
        global ushort *               src2_emap, // expert per tile
        __write_only image1d_buffer_t dst,
        global int *                  total_tiles,
        uint                          ne00,
        uint                          ne01,
        ulong                         nb01,
        ulong                         nb02
) {
    const uint block_id_m = get_global_id(1); // 64-row tile
    const uint block_id_n = get_global_id(2); // 32-token tile

    if (block_id_n >= (uint)total_tiles[0]) {
        return;
    }

    float16 c_lo = (float16)(0.f); // tokens 0..15 of the tile
    float16 c_hi = (float16)(0.f); // tokens 16..31
    half16  acc;
    local half4 shared_b[128];

    const ushort expert_id = src2_emap[block_id_n];
    const uint row = block_id_m * 64;
    const uint col = block_id_n * 32;

    // tail lanes of a partial 64-row tile re-read the last row; their results are not stored
    const uint my_row = min(row + (uint)get_local_id(0), ne01 - 1u);
    global block_iq3_s * wrow = (global block_iq3_s *)(src0 + offset0 + (ulong)expert_id*nb02 + (ulong)my_row*nb01);

    const uint lid = get_local_id(0);
    uint2 b_global_offset;
    b_global_offset.x = ((lid & 3) << 2) + (lid >> 2) * ne00;
    b_global_offset.y = b_global_offset.x + (16 * ne00);
    uint2 b_local_offset;
    b_local_offset.x = (lid & 3) * 32 + (lid >> 2);
    b_local_offset.y = b_local_offset.x + 16;

    float w[32];
    for (uint step = 0; step < ne00; step += 32) {
        global block_iq3_s * xb = wrow + step/256;
        const int it = (step % 256) / 32;
    {
        const uchar nib = (it & 1) ? (xb->scales[it >> 1] >> 4) : (xb->scales[it >> 1] & 0xf);
        const float db  = (float)xb->d * (float)(1 + 2*nib);
        const uint  qhb = xb->qh[it];
        global uchar * qsb = xb->qs + 8*it;
        global uchar * sgb = xb->signs + 4*it;
        for (int l = 0; l < 4; ++l) {
            const uint  i1 = (uint)qsb[2*l+0] | ((qhb << (8-2*l)) & 256);
            const uint  i2 = (uint)qsb[2*l+1] | ((qhb << (7-2*l)) & 256);
            const uchar sg = sgb[l];
            const uint  g1 = iq3s_grid[i1];
            const uint  g2 = iq3s_grid[i2];
            for (int j = 0; j < 4; ++j) {
                w[8*l+j+0] = db * (float)((g1 >> (8*j)) & 0xFF) * ((sg & (1 << j))     ? -1.f : 1.f);
                w[8*l+j+4] = db * (float)((g2 >> (8*j)) & 0xFF) * ((sg & (1 << (j+4))) ? -1.f : 1.f);
            }
        }
    }
        for (int half_k = 0; half_k < 2; ++half_k) {
            const half16 a = convert_half16(vload16(half_k, w));
            const uint b_sub_offset = col * ne00 + step + 16*half_k;
            float8 bx;
            bx.lo = read_imagef(src1, (b_sub_offset + b_global_offset.x) / 4);
            bx.hi = read_imagef(src1, (b_sub_offset + b_global_offset.y) / 4);
            const half8 bh = convert_half8(bx);
            barrier(CLK_LOCAL_MEM_FENCE); // previous K step finished reading shared_b
            shared_b[b_local_offset.x] = bh.lo;
            shared_b[b_local_offset.y] = bh.hi;
            barrier(CLK_LOCAL_MEM_FENCE);
            MOE_GEMM_DOT16(a, shared_b, c_lo, 0);
            MOE_GEMM_DOT16(a, shared_b, c_hi, 16);
        }
    }

    // every lane reaches the index load and the barriers; only the stores are guarded
    // (lanes past ne01 exit after the barrier, and lanes 0..31 load the indices)
    local uint out_idx[32];
    if (lid < 32) {
        uint idx = src2[block_id_n * 32 + lid];
        if (idx == 0xFFFFFFFF) {
            idx = src2[block_id_n * 32 + 0];
        }
        out_idx[lid] = idx * ne01;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint m = row + lid;
    const bool store = m < ne01;
    // padded slots duplicate slot 0's index: write them first and slot 0 last
    if (store) {
    write_imagef(dst, out_idx[1]  + m, c_lo.s1); write_imagef(dst, out_idx[2]  + m, c_lo.s2);
    write_imagef(dst, out_idx[3]  + m, c_lo.s3); write_imagef(dst, out_idx[4]  + m, c_lo.s4);
    write_imagef(dst, out_idx[5]  + m, c_lo.s5); write_imagef(dst, out_idx[6]  + m, c_lo.s6);
    write_imagef(dst, out_idx[7]  + m, c_lo.s7); write_imagef(dst, out_idx[8]  + m, c_lo.s8);
    write_imagef(dst, out_idx[9]  + m, c_lo.s9); write_imagef(dst, out_idx[10] + m, c_lo.sa);
    write_imagef(dst, out_idx[11] + m, c_lo.sb); write_imagef(dst, out_idx[12] + m, c_lo.sc);
    write_imagef(dst, out_idx[13] + m, c_lo.sd); write_imagef(dst, out_idx[14] + m, c_lo.se);
    write_imagef(dst, out_idx[15] + m, c_lo.sf);
    write_imagef(dst, out_idx[16] + m, c_hi.s0); write_imagef(dst, out_idx[17] + m, c_hi.s1);
    write_imagef(dst, out_idx[18] + m, c_hi.s2); write_imagef(dst, out_idx[19] + m, c_hi.s3);
    write_imagef(dst, out_idx[20] + m, c_hi.s4); write_imagef(dst, out_idx[21] + m, c_hi.s5);
    write_imagef(dst, out_idx[22] + m, c_hi.s6); write_imagef(dst, out_idx[23] + m, c_hi.s7);
    write_imagef(dst, out_idx[24] + m, c_hi.s8); write_imagef(dst, out_idx[25] + m, c_hi.s9);
    write_imagef(dst, out_idx[26] + m, c_hi.sa); write_imagef(dst, out_idx[27] + m, c_hi.sb);
    write_imagef(dst, out_idx[28] + m, c_hi.sc); write_imagef(dst, out_idx[29] + m, c_hi.sd);
    write_imagef(dst, out_idx[30] + m, c_hi.se); write_imagef(dst, out_idx[31] + m, c_hi.sf);
    }
    barrier(CLK_GLOBAL_MEM_FENCE);
    if (store) {
        write_imagef(dst, out_idx[0] + m, c_lo.s0);
    }
}
