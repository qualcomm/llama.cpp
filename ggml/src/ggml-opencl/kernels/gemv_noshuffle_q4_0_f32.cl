#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_subgroups : enable

#ifdef cl_qcom_reqd_sub_group_size
#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable
#define ADRENO_GPU 1
#define REQD_SUBGROUP_SIZE_64 __attribute__((qcom_reqd_sub_group_size("half")))
#endif

// A6X compiler incorrectly constant-folds get_local_size() results;
// force runtime materialization via a no-op ALU round-trip.
#ifdef GGML_CL_A6X_CONSTFOLD_FIX
#define MATERIALIZE_WG(x) do { (x) *= 2u; if ((x) > 1u) (x) /= 2u; } while(0)
#else
#define MATERIALIZE_WG(x)
#endif

// assume
#define QK4_0 32
#define N_SIMDGROUP 4

// Weight fetch for K-groups J and J+1 of rows 2*gid_s and 2*gid_s+1, as two noshuffle texels
// (each: two rows x four K, low half the even row). Q40_BIN reads the bin (32b-transposed)
// plane instead, where texel u*M + row holds one row's eight K, and rebuilds the same two
// texels from the halves of the two rows' words, so the arithmetic below is unchanged.
#ifdef Q40_BIN
#define Q40_LD2(d0, d1, IMG, J) {                                                        \
    const uint q40_u  = (4 * k + ((J) >> 1)) * M + 2 * gid_s;                            \
    const uint q40_w0 = read_imageui(IMG, (int)(q40_u    )).x;                            \
    const uint q40_w1 = read_imageui(IMG, (int)(q40_u + 1)).x;                            \
    d0 = (q40_w0 & 0xFFFFu) | (q40_w1 << 16);                                            \
    d1 = (q40_w0 >> 16)     | (q40_w1 & 0xFFFF0000u); }
#else
#define Q40_LD2(d0, d1, IMG, J) {                                                        \
    d0 = read_imageui(IMG, (gid_s + k * BLOCK_STRIDE_A + LINE_STRIDE_A * (J))).x;        \
    d1 = read_imageui(IMG, (gid_s + k * BLOCK_STRIDE_A + LINE_STRIDE_A * ((J) + 1))).x; }
#endif

#define dequantizeBlockAccum_ns_sgbroadcast_1_hi(total_sums, bits4, scale, y) \
    float shared_y; \
    shared_y = sub_group_broadcast(y.s0, 0); \
    total_sums.s0 += ((bits4.s0 & 0x000F) - 8) * scale.s0 * shared_y; \
    total_sums.s1 += ((bits4.s1 & 0x000F) - 8) * scale.s1 * shared_y; \
    shared_y = sub_group_broadcast(y.s1, 0); \
    total_sums.s0 += (((bits4.s0 & 0x00F0) >> 4) - 8) * scale.s0 * shared_y; \
    total_sums.s1 += (((bits4.s1 & 0x00F0) >> 4) - 8) * scale.s1 * shared_y; \
    shared_y = sub_group_broadcast(y.s2, 0); \
    total_sums.s0 += (((bits4.s0 & 0x0F00) >> 8) - 8) * scale.s0 * shared_y; \
    total_sums.s1 += (((bits4.s1 & 0x0F00) >> 8) - 8) * scale.s1 * shared_y; \
    shared_y = sub_group_broadcast(y.s3, 0); \
    total_sums.s0 += (((bits4.s0 & 0xF000) >> 12) - 8) * scale.s0 * shared_y; \
    total_sums.s1 += (((bits4.s1 & 0xF000) >> 12) - 8) * scale.s1 * shared_y; \
    shared_y = sub_group_broadcast(y.s4, 0); \
    total_sums.s0 += ((bits4.s2 & 0x000F) - 8) * scale.s0 * shared_y; \
    total_sums.s1 += ((bits4.s3 & 0x000F) - 8) * scale.s1 * shared_y; \
    shared_y = sub_group_broadcast(y.s5, 0); \
    total_sums.s0 += (((bits4.s2 & 0x00F0) >> 4) - 8) * scale.s0 * shared_y; \
    total_sums.s1 += (((bits4.s3 & 0x00F0) >> 4) - 8) * scale.s1 * shared_y; \
    shared_y = sub_group_broadcast(y.s6, 0); \
    total_sums.s0 += (((bits4.s2 & 0x0F00) >> 8) - 8) * scale.s0 * shared_y; \
    total_sums.s1 += (((bits4.s3 & 0x0F00) >> 8) - 8) * scale.s1 * shared_y; \
    shared_y = sub_group_broadcast(y.s7, 0); \
    total_sums.s0 += (((bits4.s2 & 0xF000) >> 12) - 8) * scale.s0 * shared_y; \
    total_sums.s1 += (((bits4.s3 & 0xF000) >> 12) - 8) * scale.s1 * shared_y; \
    shared_y = sub_group_broadcast(y.s0, 1); \
    total_sums.s0 += ((bits4.s4 & 0x000F) - 8) * scale.s0 * shared_y; \
    total_sums.s1 += ((bits4.s5 & 0x000F) - 8) * scale.s1 * shared_y; \
    shared_y = sub_group_broadcast(y.s1, 1); \
    total_sums.s0 += (((bits4.s4 & 0x00F0) >> 4) - 8) * scale.s0 * shared_y; \
    total_sums.s1 += (((bits4.s5 & 0x00F0) >> 4) - 8) * scale.s1 * shared_y; \
    shared_y = sub_group_broadcast(y.s2, 1); \
    total_sums.s0 += (((bits4.s4 & 0x0F00) >> 8) - 8) * scale.s0 * shared_y; \
    total_sums.s1 += (((bits4.s5 & 0x0F00) >> 8) - 8) * scale.s1 * shared_y; \
    shared_y = sub_group_broadcast(y.s3, 1); \
    total_sums.s0 += (((bits4.s4 & 0xF000) >> 12) - 8) * scale.s0 * shared_y; \
    total_sums.s1 += (((bits4.s5 & 0xF000) >> 12) - 8) * scale.s1 * shared_y; \
    shared_y = sub_group_broadcast(y.s4, 1); \
    total_sums.s0 += ((bits4.s6 & 0x000F) - 8) * scale.s0 * shared_y; \
    total_sums.s1 += ((bits4.s7 & 0x000F) - 8) * scale.s1 * shared_y; \
    shared_y = sub_group_broadcast(y.s5, 1); \
    total_sums.s0 += (((bits4.s6 & 0x00F0) >> 4) - 8) * scale.s0 * shared_y; \
    total_sums.s1 += (((bits4.s7 & 0x00F0) >> 4) - 8) * scale.s1 * shared_y; \
    shared_y = sub_group_broadcast(y.s6, 1); \
    total_sums.s0 += (((bits4.s6 & 0x0F00) >> 8) - 8) * scale.s0 * shared_y; \
    total_sums.s1 += (((bits4.s7 & 0x0F00) >> 8) - 8) * scale.s1 * shared_y; \
    shared_y = sub_group_broadcast(y.s7, 1); \
    total_sums.s0 += (((bits4.s6 & 0xF000) >> 12) - 8) * scale.s0 * shared_y; \
    total_sums.s1 += (((bits4.s7 & 0xF000) >> 12) - 8) * scale.s1 * shared_y; \


#define dequantizeBlockAccum_ns_sgbroadcast_1_lo(total_sums, bits4, scale, y) \
    shared_y = sub_group_broadcast(y.s0, 2); \
    total_sums.s0 += ((bits4.s0 & 0x000F) - 8) * scale.s0 * shared_y; \
    total_sums.s1 += ((bits4.s1 & 0x000F) - 8) * scale.s1 * shared_y; \
    shared_y = sub_group_broadcast(y.s1, 2); \
    total_sums.s0 += (((bits4.s0 & 0x00F0) >> 4) - 8) * scale.s0 * shared_y; \
    total_sums.s1 += (((bits4.s1 & 0x00F0) >> 4) - 8) * scale.s1 * shared_y; \
    shared_y = sub_group_broadcast(y.s2, 2); \
    total_sums.s0 += (((bits4.s0 & 0x0F00) >> 8) - 8) * scale.s0 * shared_y; \
    total_sums.s1 += (((bits4.s1 & 0x0F00) >> 8) - 8) * scale.s1 * shared_y; \
    shared_y = sub_group_broadcast(y.s3, 2); \
    total_sums.s0 += (((bits4.s0 & 0xF000) >> 12) - 8) * scale.s0 * shared_y; \
    total_sums.s1 += (((bits4.s1 & 0xF000) >> 12) - 8) * scale.s1 * shared_y; \
    shared_y = sub_group_broadcast(y.s4, 2); \
    total_sums.s0 += ((bits4.s2 & 0x000F) - 8) * scale.s0 * shared_y; \
    total_sums.s1 += ((bits4.s3 & 0x000F) - 8) * scale.s1 * shared_y; \
    shared_y = sub_group_broadcast(y.s5, 2); \
    total_sums.s0 += (((bits4.s2 & 0x00F0) >> 4) - 8) * scale.s0 * shared_y; \
    total_sums.s1 += (((bits4.s3 & 0x00F0) >> 4) - 8) * scale.s1 * shared_y; \
    shared_y = sub_group_broadcast(y.s6, 2); \
    total_sums.s0 += (((bits4.s2 & 0x0F00) >> 8) - 8) * scale.s0 * shared_y; \
    total_sums.s1 += (((bits4.s3 & 0x0F00) >> 8) - 8) * scale.s1 * shared_y; \
    shared_y = sub_group_broadcast(y.s7, 2); \
    total_sums.s0 += (((bits4.s2 & 0xF000) >> 12) - 8) * scale.s0 * shared_y; \
    total_sums.s1 += (((bits4.s3 & 0xF000) >> 12) - 8) * scale.s1 * shared_y; \
    shared_y = sub_group_broadcast(y.s0, 3); \
    total_sums.s0 += ((bits4.s4 & 0x000F) - 8) * scale.s0 * shared_y; \
    total_sums.s1 += ((bits4.s5 & 0x000F) - 8) * scale.s1 * shared_y; \
    shared_y = sub_group_broadcast(y.s1, 3); \
    total_sums.s0 += (((bits4.s4 & 0x00F0) >> 4) - 8) * scale.s0 * shared_y; \
    total_sums.s1 += (((bits4.s5 & 0x00F0) >> 4) - 8) * scale.s1 * shared_y; \
    shared_y = sub_group_broadcast(y.s2, 3); \
    total_sums.s0 += (((bits4.s4 & 0x0F00) >> 8) - 8) * scale.s0 * shared_y; \
    total_sums.s1 += (((bits4.s5 & 0x0F00) >> 8) - 8) * scale.s1 * shared_y; \
    shared_y = sub_group_broadcast(y.s3, 3); \
    total_sums.s0 += (((bits4.s4 & 0xF000) >> 12) - 8) * scale.s0 * shared_y; \
    total_sums.s1 += (((bits4.s5 & 0xF000) >> 12) - 8) * scale.s1 * shared_y; \
    shared_y = sub_group_broadcast(y.s4, 3); \
    total_sums.s0 += ((bits4.s6 & 0x000F) - 8) * scale.s0 * shared_y; \
    total_sums.s1 += ((bits4.s7 & 0x000F) - 8) * scale.s1 * shared_y; \
    shared_y = sub_group_broadcast(y.s5, 3); \
    total_sums.s0 += (((bits4.s6 & 0x00F0) >> 4) - 8) * scale.s0 * shared_y; \
    total_sums.s1 += (((bits4.s7 & 0x00F0) >> 4) - 8) * scale.s1 * shared_y; \
    shared_y = sub_group_broadcast(y.s6, 3); \
    total_sums.s0 += (((bits4.s6 & 0x0F00) >> 8) - 8) * scale.s0 * shared_y; \
    total_sums.s1 += (((bits4.s7 & 0x0F00) >> 8) - 8) * scale.s1 * shared_y; \
    shared_y = sub_group_broadcast(y.s7, 3); \
    total_sums.s0 += (((bits4.s6 & 0xF000) >> 12) - 8) * scale.s0 * shared_y; \
    total_sums.s1 += (((bits4.s7 & 0xF000) >> 12) - 8) * scale.s1 * shared_y; \


#define dequantizeBlockAccum_ns_sgbroadcast_8_hi(total_sums, bits4, scale, y) \
    float8 shared_y; \
    shared_y = sub_group_broadcast(y, 0); \
    total_sums.s0 += ((bits4.s0 & 0x000F) - 8) * scale.s0 * shared_y.s0; \
    total_sums.s0 += (((bits4.s0 & 0x00F0) >> 4) - 8) * scale.s0 * shared_y.s1; \
    total_sums.s0 += (((bits4.s0 & 0x0F00) >> 8) - 8) * scale.s0 * shared_y.s2; \
    total_sums.s0 += (((bits4.s0 & 0xF000) >> 12) - 8) * scale.s0 * shared_y.s3; \
    total_sums.s0 += ((bits4.s2 & 0x000F) - 8) * scale.s0 * shared_y.s4; \
    total_sums.s0 += (((bits4.s2 & 0x00F0) >> 4) - 8) * scale.s0 * shared_y.s5; \
    total_sums.s0 += (((bits4.s2 & 0x0F00) >> 8) - 8) * scale.s0 * shared_y.s6; \
    total_sums.s0 += (((bits4.s2 & 0xF000) >> 12) - 8) * scale.s0 * shared_y.s7; \
    total_sums.s1 += ((bits4.s1 & 0x000F) - 8) * scale.s1 * shared_y.s0; \
    total_sums.s1 += (((bits4.s1 & 0x00F0) >> 4) - 8) * scale.s1 * shared_y.s1; \
    total_sums.s1 += (((bits4.s1 & 0x0F00) >> 8) - 8) * scale.s1 * shared_y.s2; \
    total_sums.s1 += (((bits4.s1 & 0xF000) >> 12) - 8) * scale.s1 * shared_y.s3; \
    total_sums.s1 += ((bits4.s3 & 0x000F) - 8) * scale.s1 * shared_y.s4; \
    total_sums.s1 += (((bits4.s3 & 0x00F0) >> 4) - 8) * scale.s1 * shared_y.s5; \
    total_sums.s1 += (((bits4.s3 & 0x0F00) >> 8) - 8) * scale.s1 * shared_y.s6; \
    total_sums.s1 += (((bits4.s3 & 0xF000) >> 12) - 8) * scale.s1 * shared_y.s7; \
    shared_y = sub_group_broadcast(y, 1); \
    total_sums.s0 += ((bits4.s4 & 0x000F) - 8) * scale.s0 * shared_y.s0; \
    total_sums.s0 += (((bits4.s4 & 0x00F0) >> 4) - 8) * scale.s0 * shared_y.s1; \
    total_sums.s0 += (((bits4.s4 & 0x0F00) >> 8) - 8) * scale.s0 * shared_y.s2; \
    total_sums.s0 += (((bits4.s4 & 0xF000) >> 12) - 8) * scale.s0 * shared_y.s3; \
    total_sums.s0 += ((bits4.s6 & 0x000F) - 8) * scale.s0 * shared_y.s4; \
    total_sums.s0 += (((bits4.s6 & 0x00F0) >> 4) - 8) * scale.s0 * shared_y.s5; \
    total_sums.s0 += (((bits4.s6 & 0x0F00) >> 8) - 8) * scale.s0 * shared_y.s6; \
    total_sums.s0 += (((bits4.s6 & 0xF000) >> 12) - 8) * scale.s0 * shared_y.s7; \
    total_sums.s1 += ((bits4.s5 & 0x000F) - 8) * scale.s1 * shared_y.s0; \
    total_sums.s1 += (((bits4.s5 & 0x00F0) >> 4) - 8) * scale.s1 * shared_y.s1; \
    total_sums.s1 += (((bits4.s5 & 0x0F00) >> 8) - 8) * scale.s1 * shared_y.s2; \
    total_sums.s1 += (((bits4.s5 & 0xF000) >> 12) - 8) * scale.s1 * shared_y.s3; \
    total_sums.s1 += ((bits4.s7 & 0x000F) - 8) * scale.s1 * shared_y.s4; \
    total_sums.s1 += (((bits4.s7 & 0x00F0) >> 4) - 8) * scale.s1 * shared_y.s5; \
    total_sums.s1 += (((bits4.s7 & 0x0F00) >> 8) - 8) * scale.s1 * shared_y.s6; \
    total_sums.s1 += (((bits4.s7 & 0xF000) >> 12) - 8) * scale.s1 * shared_y.s7; \


#define dequantizeBlockAccum_ns_sgbroadcast_8_lo(total_sums, bits4, scale, y) \
    shared_y = sub_group_broadcast(y, 2); \
    total_sums.s0 += ((bits4.s0 & 0x000F) - 8) * scale.s0 * shared_y.s0; \
    total_sums.s0 += (((bits4.s0 & 0x00F0) >> 4) - 8) * scale.s0 * shared_y.s1; \
    total_sums.s0 += (((bits4.s0 & 0x0F00) >> 8) - 8) * scale.s0 * shared_y.s2; \
    total_sums.s0 += (((bits4.s0 & 0xF000) >> 12) - 8) * scale.s0 * shared_y.s3; \
    total_sums.s0 += ((bits4.s2 & 0x000F) - 8) * scale.s0 * shared_y.s4; \
    total_sums.s0 += (((bits4.s2 & 0x00F0) >> 4) - 8) * scale.s0 * shared_y.s5; \
    total_sums.s0 += (((bits4.s2 & 0x0F00) >> 8) - 8) * scale.s0 * shared_y.s6; \
    total_sums.s0 += (((bits4.s2 & 0xF000) >> 12) - 8) * scale.s0 * shared_y.s7; \
    total_sums.s1 += ((bits4.s1 & 0x000F) - 8) * scale.s1 * shared_y.s0; \
    total_sums.s1 += (((bits4.s1 & 0x00F0) >> 4) - 8) * scale.s1 * shared_y.s1; \
    total_sums.s1 += (((bits4.s1 & 0x0F00) >> 8) - 8) * scale.s1 * shared_y.s2; \
    total_sums.s1 += (((bits4.s1 & 0xF000) >> 12) - 8) * scale.s1 * shared_y.s3; \
    total_sums.s1 += ((bits4.s3 & 0x000F) - 8) * scale.s1 * shared_y.s4; \
    total_sums.s1 += (((bits4.s3 & 0x00F0) >> 4) - 8) * scale.s1 * shared_y.s5; \
    total_sums.s1 += (((bits4.s3 & 0x0F00) >> 8) - 8) * scale.s1 * shared_y.s6; \
    total_sums.s1 += (((bits4.s3 & 0xF000) >> 12) - 8) * scale.s1 * shared_y.s7; \
    shared_y = sub_group_broadcast(y, 3); \
    total_sums.s0 += ((bits4.s4 & 0x000F) - 8) * scale.s0 * shared_y.s0; \
    total_sums.s0 += (((bits4.s4 & 0x00F0) >> 4) - 8) * scale.s0 * shared_y.s1; \
    total_sums.s0 += (((bits4.s4 & 0x0F00) >> 8) - 8) * scale.s0 * shared_y.s2; \
    total_sums.s0 += (((bits4.s4 & 0xF000) >> 12) - 8) * scale.s0 * shared_y.s3; \
    total_sums.s0 += ((bits4.s6 & 0x000F) - 8) * scale.s0 * shared_y.s4; \
    total_sums.s0 += (((bits4.s6 & 0x00F0) >> 4) - 8) * scale.s0 * shared_y.s5; \
    total_sums.s0 += (((bits4.s6 & 0x0F00) >> 8) - 8) * scale.s0 * shared_y.s6; \
    total_sums.s0 += (((bits4.s6 & 0xF000) >> 12) - 8) * scale.s0 * shared_y.s7; \
    total_sums.s1 += ((bits4.s5 & 0x000F) - 8) * scale.s1 * shared_y.s0; \
    total_sums.s1 += (((bits4.s5 & 0x00F0) >> 4) - 8) * scale.s1 * shared_y.s1; \
    total_sums.s1 += (((bits4.s5 & 0x0F00) >> 8) - 8) * scale.s1 * shared_y.s2; \
    total_sums.s1 += (((bits4.s5 & 0xF000) >> 12) - 8) * scale.s1 * shared_y.s3; \
    total_sums.s1 += ((bits4.s7 & 0x000F) - 8) * scale.s1 * shared_y.s4; \
    total_sums.s1 += (((bits4.s7 & 0x00F0) >> 4) - 8) * scale.s1 * shared_y.s5; \
    total_sums.s1 += (((bits4.s7 & 0x0F00) >> 8) - 8) * scale.s1 * shared_y.s6; \
    total_sums.s1 += (((bits4.s7 & 0xF000) >> 12) - 8) * scale.s1 * shared_y.s7; \

#ifdef ADRENO_GPU
REQD_SUBGROUP_SIZE_64
#endif
__kernel void kernel_gemv_noshuffle_q4_0_f32(
        __read_only  image1d_buffer_t src0_q,  // quantized A
        global half2  * src0_d,  // A scales
        __read_only  image1d_buffer_t src1,    // B
        ulong offset1,            // offset to B (0)
        global float * dst,     // C
        ulong offsetd,            // offset to C (0)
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

    uint LINE_STRIDE_A = M / 2;
    // The x-grid is padded to a whole wave, so the tail lanes hold a row past the packed
    // weight and only the stores below are guarded. Clamp the row every fetch reads; the
    // lanes stay active, which the sub_group ops in the dequant macros require.
    uint gid_s = min(gid, LINE_STRIDE_A - 1);
    uint BLOCK_STRIDE_A = N_SIMDGROUP * M;

    __private uint4     regA;
    __private half2     regS;
    __private float8    regB;

    __private float2 totalSum = (float2)(0.0f);

    // loop along K in block granularity, skip 4 blocks every iter
    for (uint k = groupId; k < (K / QK4_0); k += N_SIMDGROUP) {
        regS = src0_d[gid_s + k * LINE_STRIDE_A]; // each fiber loads scale of two rows
        // first 4 fibers in each wave load 8 B values to its private scope
        if (slid < 4) {
            regB.s0123 = read_imagef(src1, (slid * 2 + k * 8));
            regB.s4567 = read_imagef(src1, (1 + slid * 2 + k * 8));
        }

        // load half weights for two blocks in consecutive rows
        Q40_LD2(regA.s0, regA.s1, src0_q, 0);
        Q40_LD2(regA.s2, regA.s3, src0_q, 2);
#ifdef VECTOR_SUB_GROUP_BROADCAST
        dequantizeBlockAccum_ns_sgbroadcast_8_hi(totalSum, as_ushort8(regA), regS, regB);
#else
        dequantizeBlockAccum_ns_sgbroadcast_1_hi(totalSum, as_ushort8(regA), regS, regB);
#endif // VECTOR_SUB_GROUP_BROADCAST

        Q40_LD2(regA.s0, regA.s1, src0_q, 4);
        Q40_LD2(regA.s2, regA.s3, src0_q, 6);
#ifdef VECTOR_SUB_GROUP_BROADCAST
        dequantizeBlockAccum_ns_sgbroadcast_8_lo(totalSum, as_ushort8(regA), regS, regB);
#else
        dequantizeBlockAccum_ns_sgbroadcast_1_lo(totalSum, as_ushort8(regA), regS, regB);
#endif // VECTOR_SUB_GROUP_BROADCAST
    }

    // reduction in local memory, assumes #wave=4
    __local float2 reduceLM[SIMDGROUP_WIDTH * 3];
    if (groupId == 1) reduceLM[SIMDGROUP_WIDTH * 0 + slid] = totalSum;
    if (groupId == 2) reduceLM[SIMDGROUP_WIDTH * 1 + slid] = totalSum;
    if (groupId == 3) reduceLM[SIMDGROUP_WIDTH * 2 + slid] = totalSum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (groupId == 0) totalSum += reduceLM[SIMDGROUP_WIDTH * 0 + slid];
    if (groupId == 0) totalSum += reduceLM[SIMDGROUP_WIDTH * 1 + slid];
    if (groupId == 0) totalSum += reduceLM[SIMDGROUP_WIDTH * 2 + slid];

    // 2 outputs per fiber in wave 0
    if (groupId == 0) {
        dst = (global float*)((global char*)dst + offsetd);
        // Guard the two output rows. The x-grid is padded to CEIL_DIV(ne01/2,64)*64,
        // so when ne01 is not a multiple of 128 the tail row-pairs run past row ne01
        // and would overrun dst into the adjacent tensor. No-op / byte-identical when
        // ne01 % 128 == 0 (M/2 already a multiple of 64 -> no padding).
        if (gid * 2 + 0 < M) dst[gid * 2 + 0] = totalSum.s0;
        if (gid * 2 + 1 < M) dst[gid * 2 + 1] = totalSum.s1;
    }

}

// Multi-column (N in [2..4]) variant of the q4_0 decode GEMV, for the speculative
// / MTP verify batch (n_cols = 2..4 = drafted + bonus positions). Routes the small-
// batch verify OFF the transposed-GEMM dead-zone (gemm_noshuffle_q4_0) onto the
// efficient GEMV path. Each K-block's weights (regA hi+lo) are loaded ONCE and
// reused across the n_cols activation columns. Per-column accumulation is
// independent and identical to n_cols standalone GEMVs. n_cols==3 is byte-identical
// to the original mc3 (col3 disabled, slots 6/7 stay zero). Kept the _mc3 name.
#ifdef VECTOR_SUB_GROUP_BROADCAST
#define MC_DQ_HI dequantizeBlockAccum_ns_sgbroadcast_8_hi
#define MC_DQ_LO dequantizeBlockAccum_ns_sgbroadcast_8_lo
#else
#define MC_DQ_HI dequantizeBlockAccum_ns_sgbroadcast_1_hi
#define MC_DQ_LO dequantizeBlockAccum_ns_sgbroadcast_1_lo
#endif
// One column c: load this column's activation (own brace scope so the macros'
// `shared_y` decl is re-scoped), then dequant (hi+lo) against the shared weights.
#define MC_COL_Q40(ts, c) \
    { if (slid < 4) { regB.s0123 = read_imagef(src1, (c)*COL_STRIDE     + slid*2 + k*8); \
                      regB.s4567 = read_imagef(src1, (c)*COL_STRIDE + 1 + slid*2 + k*8); } \
      MC_DQ_HI(ts, as_ushort8(regA_hi), regS, regB); \
      MC_DQ_LO(ts, as_ushort8(regA_lo), regS, regB); }

#ifdef ADRENO_GPU
REQD_SUBGROUP_SIZE_64
#endif
__kernel void kernel_gemv_noshuffle_q4_0_f32_mc3(
        __read_only  image1d_buffer_t src0_q,  // quantized A
        global half2  * src0_d,                // A scales
        __read_only  image1d_buffer_t src1,    // B (n_cols columns, col-major image)
        global float * dst,                    // C (column-major [M x n_cols])
        ulong offsetd,
        int ne00,                              // K
        int ne01,                              // M
        int n_cols)                            // N (2..4)
{
    uint groupId = get_local_id(1);
    uint gid     = get_global_id(0);
    ushort slid  = get_sub_group_local_id();

    uint K = ne00;
    uint M = ne01;

    uint LINE_STRIDE_A  = M / 2;
    // The x-grid is padded to a whole wave, so the tail lanes hold a row past the packed
    // weight and only the stores below are guarded. Clamp the row every fetch reads; the
    // lanes stay active, which the sub_group ops in the dequant macros require.
    uint gid_s = min(gid, LINE_STRIDE_A - 1);
    // BLOCK_STRIDE_A is the LAYOUT stride between consecutive K-blocks = 4 uints
    // per q4_0 block * M (set by the trans4_ns convert). The "4" is uints/block, NOT
    // the subgroup count — keep it fixed so the K-split count (nsg) can vary.
    uint BLOCK_STRIDE_A = N_SIMDGROUP * M;   // = 4 * M (N_SIMDGROUP is the #define 4)
    uint COL_STRIDE     = K / 4;   // float4 pixels per activation column
    uint nsg            = get_local_size(1);  // runtime K-split (4 default, 8 small-M)
    MATERIALIZE_WG(nsg);

    __private uint4  regA_hi, regA_lo;
    __private half2  regS;
    __private float8 regB;

    __private float2 ts0 = (float2)(0.0f);
    __private float2 ts1 = (float2)(0.0f);
    __private float2 ts2 = (float2)(0.0f);
    __private float2 ts3 = (float2)(0.0f);

    for (uint k = groupId; k < (K / QK4_0); k += nsg) {
        regS = src0_d[gid_s + k * LINE_STRIDE_A];

        // weights loaded ONCE, reused across the columns
        Q40_LD2(regA_hi.s0, regA_hi.s1, src0_q, 0);
        Q40_LD2(regA_hi.s2, regA_hi.s3, src0_q, 2);
        Q40_LD2(regA_lo.s0, regA_lo.s1, src0_q, 4);
        Q40_LD2(regA_lo.s2, regA_lo.s3, src0_q, 6);

        MC_COL_Q40(ts0, 0);
        MC_COL_Q40(ts1, 1);
        if (n_cols > 2) MC_COL_Q40(ts2, 2);
        if (n_cols > 3) MC_COL_Q40(ts3, 3);
    }

    // cross-subgroup reduce over nsg subgroups: pack the (up to 4) columns' float2
    // into a float8. Generalized to runtime nsg (4 default, 8 for small-M). Each
    // subgroup writes its partial; subgroup 0 sums the rest into its own acc. At
    // nsg==4 this is byte-identical to the original (sums subgroups 1,2,3 in order).
    __local float8 reduceLM[SIMDGROUP_WIDTH * 8];
    float8 acc = (float8)(ts0.s0, ts0.s1, ts1.s0, ts1.s1, ts2.s0, ts2.s1, ts3.s0, ts3.s1);
    reduceLM[groupId * SIMDGROUP_WIDTH + slid] = acc;

    barrier(CLK_LOCAL_MEM_FENCE);

    if (groupId == 0) {
        for (uint g = 1; g < nsg; g++) {
            acc += reduceLM[g * SIMDGROUP_WIDTH + slid];
        }
        dst = (global float*)((global char*)dst + offsetd);
        // dst is column-major [M rows x n_cols cols]: (row, col) at col*M + row.
        // Guard output rows (padded x-grid); no-op / byte-identical for ne01 % 128 == 0.
        const bool w0 = (gid * 2 + 0 < M);
        const bool w1 = (gid * 2 + 1 < M);
        if (w0) dst[0 * M + gid * 2 + 0] = acc.s0;
        if (w1) dst[0 * M + gid * 2 + 1] = acc.s1;
        if (w0) dst[1 * M + gid * 2 + 0] = acc.s2;
        if (w1) dst[1 * M + gid * 2 + 1] = acc.s3;
        if (n_cols > 2) { if (w0) dst[2 * M + gid * 2 + 0] = acc.s4; if (w1) dst[2 * M + gid * 2 + 1] = acc.s5; }
        if (n_cols > 3) { if (w0) dst[3 * M + gid * 2 + 0] = acc.s6; if (w1) dst[3 * M + gid * 2 + 1] = acc.s7; }
    }
}

// --- mc3 with the K-split spread ACROSS workgroups -------------------------------
// The mc3 GEMV above makes CEIL_DIV(M/2,64) workgroups and keeps its whole K-split
// inside one of them (get_local_id(1)). For the projection shapes a verify batch
// actually runs -- gemma-4-26B-A4B's dense Q/K/V/ffn_up at ne01=2816 -> 22 WGs -- that
// under-fills a 16-CU part at ~1.4 WGs/CU, and the profile has the term at 1.85x its
// bandwidth floor (21.8 ms/verify-cycle against 11.8). Raising nsg buys parallelism
// only INSIDE a workgroup, which is not what is short here (and CU-scaling nsg
// measured -9.5% on the 840).
//
// This variant moves the split to a second GRID dimension, exactly as
// kernel_gemv_noshuffle_q4_0_f32_splitk does for the ne1==1 decode GEMV: each
// (kslice, subgroup) pair walks a disjoint set of K-blocks and writes a per-slice
// partial, then kernel_gemv_splitk_reduce_f32 sums the slices. The partial region for
// one slice is the whole column-major [M x n_cols] output (n_cols*M contiguous
// floats), so the existing scalar reduce kernel is reused verbatim with ne01 set to
// n_cols*M -- no mc3-specific reduce needed.
//
// Layout, dequant and per-column accumulation are identical to the base mc3, so the
// result is coherent; the K-sum is reassociated across slices, so it is NOT
// byte-identical (same property the ne1==1 split-K already has). Host-gated.
#ifdef ADRENO_GPU
REQD_SUBGROUP_SIZE_64
#endif
__kernel void kernel_gemv_noshuffle_q4_0_f32_mc3_splitk(
        __read_only  image1d_buffer_t src0_q,  // quantized A
        global half2  * src0_d,                // A scales
        __read_only  image1d_buffer_t src1,    // B (n_cols columns, col-major image)
        global float * partial,                // [ksplit * n_cols * M], slice-major
        int ne00,                              // K
        int ne01,                              // M
        int n_cols)                            // N (2..4)
{
    uint groupId = get_local_id(1);
    uint gid     = get_global_id(0);
    ushort slid  = get_sub_group_local_id();
    uint nsg     = get_local_size(1);
    uint ksplit  = get_num_groups(1);
    uint kslice  = get_group_id(1);

    uint K = ne00;
    uint M = ne01;

    uint LINE_STRIDE_A  = M / 2;
    // The x-grid is padded to a whole wave, so the tail lanes hold a row past the packed
    // weight and only the stores below are guarded. Clamp the row every fetch reads; the
    // lanes stay active, which the sub_group ops in the dequant macros require.
    uint gid_s = min(gid, LINE_STRIDE_A - 1);
    uint BLOCK_STRIDE_A = N_SIMDGROUP * M;   // physical, independent of the K-split
    uint COL_STRIDE     = K / 4;

    __private uint4  regA_hi, regA_lo;
    __private half2  regS;
    __private float8 regB;

    __private float2 ts0 = (float2)(0.0f);
    __private float2 ts1 = (float2)(0.0f);
    __private float2 ts2 = (float2)(0.0f);
    __private float2 ts3 = (float2)(0.0f);

    // each (kslice, subgroup) pair owns a disjoint set of K-blocks
    for (uint k = kslice * nsg + groupId; k < (K / QK4_0); k += ksplit * nsg) {
        regS = src0_d[gid_s + k * LINE_STRIDE_A];

        Q40_LD2(regA_hi.s0, regA_hi.s1, src0_q, 0);
        Q40_LD2(regA_hi.s2, regA_hi.s3, src0_q, 2);
        Q40_LD2(regA_lo.s0, regA_lo.s1, src0_q, 4);
        Q40_LD2(regA_lo.s2, regA_lo.s3, src0_q, 6);

        MC_COL_Q40(ts0, 0);
        MC_COL_Q40(ts1, 1);
        if (n_cols > 2) MC_COL_Q40(ts2, 2);
        if (n_cols > 3) MC_COL_Q40(ts3, 3);
    }

    __local float8 reduceLM[SIMDGROUP_WIDTH * 8];
    float8 acc = (float8)(ts0.s0, ts0.s1, ts1.s0, ts1.s1, ts2.s0, ts2.s1, ts3.s0, ts3.s1);
    reduceLM[groupId * SIMDGROUP_WIDTH + slid] = acc;

    barrier(CLK_LOCAL_MEM_FENCE);

    if (groupId == 0) {
        for (uint g = 1; g < nsg; g++) {
            acc += reduceLM[g * SIMDGROUP_WIDTH + slid];
        }
        // This slice's partial region is the whole column-major [M x n_cols] output.
        // Guard the padded x-grid tail so it cannot spill into the next slice.
        global float * p = partial + (ulong)kslice * n_cols * M;
        const bool w0 = (gid * 2 + 0 < M);
        const bool w1 = (gid * 2 + 1 < M);
        if (w0) p[0 * M + gid * 2 + 0] = acc.s0;
        if (w1) p[0 * M + gid * 2 + 1] = acc.s1;
        if (w0) p[1 * M + gid * 2 + 0] = acc.s2;
        if (w1) p[1 * M + gid * 2 + 1] = acc.s3;
        if (n_cols > 2) { if (w0) p[2 * M + gid * 2 + 0] = acc.s4; if (w1) p[2 * M + gid * 2 + 1] = acc.s5; }
        if (n_cols > 3) { if (w0) p[3 * M + gid * 2 + 0] = acc.s6; if (w1) p[3 * M + gid * 2 + 1] = acc.s7; }
    }
}
#undef MC_COL_Q40
#undef MC_DQ_HI
#undef MC_DQ_LO

// --- Split-K-across-workgroups decode GEMV (small-M q4_0 projections) ------------
// A single-token q4_0 GEMV makes only CEIL_DIV(M/2,64) workgroups, and each runs on
// one Adreno CU, so small-M matmuls (ffn_down M<=2560, attn projections) under-fill
// the 16 CUs and fall short of the DRAM streaming rate the large-M FFN GEMVs reach.
// This variant adds a `ksplit` second grid dimension: each (kslice, subgroup) pair
// reduces a disjoint slice of K into a per-slice partial, and kernel_gemv_splitk_
// reduce_f32 sums the partials into dst. Same physical layout (BLOCK_STRIDE_A =
// N_SIMDGROUP*M, independent of the K-split) and dequant path as the base kernel, so
// the result is coherent (the K-sum reorder is not bit-identical). Gated host-side to
// small M; large-M ffn_gate/up already fill the CUs and are excluded.
#ifdef ADRENO_GPU
REQD_SUBGROUP_SIZE_64
#endif
__kernel void kernel_gemv_noshuffle_q4_0_f32_splitk(
        __read_only  image1d_buffer_t src0_q,   // quantized A (weights)
        global half2  * src0_d,                  // A scales
        __read_only  image1d_buffer_t src1,      // B (activations)
        global float * partial,                  // [ksplit * M], slice-major
        int ne00,                                // K
        int ne01)                                // M
{
    uint groupId = get_local_id(1);
    uint gid     = get_global_id(0);
    ushort slid  = get_sub_group_local_id();
    uint nsg     = get_local_size(1);
    uint ksplit  = get_num_groups(1);
    uint kslice  = get_group_id(1);

    uint K = ne00;
    uint M = ne01;
    uint LINE_STRIDE_A  = M / 2;
    // The x-grid is padded to a whole wave, so the tail lanes hold a row past the packed
    // weight and only the stores below are guarded. Clamp the row every fetch reads; the
    // lanes stay active, which the sub_group ops in the dequant macros require.
    uint gid_s = min(gid, LINE_STRIDE_A - 1);
    uint BLOCK_STRIDE_A = N_SIMDGROUP * M;   // physical, independent of the K-split

    __private uint4  regA;
    __private half2  regS;
    __private float8 regB;
    __private float2 totalSum = (float2)(0.0f);

    // each (kslice, subgroup) pair owns a disjoint set of K-blocks
    for (uint k = kslice * nsg + groupId; k < (K / QK4_0); k += ksplit * nsg) {
        regS = src0_d[gid_s + k * LINE_STRIDE_A];
        if (slid < 4) {
            regB.s0123 = read_imagef(src1, (slid * 2 + k * 8));
            regB.s4567 = read_imagef(src1, (1 + slid * 2 + k * 8));
        }
        Q40_LD2(regA.s0, regA.s1, src0_q, 0);
        Q40_LD2(regA.s2, regA.s3, src0_q, 2);
#ifdef VECTOR_SUB_GROUP_BROADCAST
        dequantizeBlockAccum_ns_sgbroadcast_8_hi(totalSum, as_ushort8(regA), regS, regB);
#else
        dequantizeBlockAccum_ns_sgbroadcast_1_hi(totalSum, as_ushort8(regA), regS, regB);
#endif
        Q40_LD2(regA.s0, regA.s1, src0_q, 4);
        Q40_LD2(regA.s2, regA.s3, src0_q, 6);
#ifdef VECTOR_SUB_GROUP_BROADCAST
        dequantizeBlockAccum_ns_sgbroadcast_8_lo(totalSum, as_ushort8(regA), regS, regB);
#else
        dequantizeBlockAccum_ns_sgbroadcast_1_lo(totalSum, as_ushort8(regA), regS, regB);
#endif
    }

    __local float2 reduceLM[SIMDGROUP_WIDTH * 7];
    if (groupId > 0) {
        reduceLM[SIMDGROUP_WIDTH * (groupId - 1) + slid] = totalSum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (groupId == 0) {
        for (uint i = 0; i < nsg - 1; ++i) {
            totalSum += reduceLM[SIMDGROUP_WIDTH * i + slid];
        }
        // Guard output rows: the x-grid is padded to CEIL_DIV(M/2,64)*64, so when
        // M % 128 != 0 the tail row-pairs run past row M and this vstore2 overruns
        // this K-slice's partial region into the NEXT slice -- and past the end of
        // the buffer entirely on the last slice. The q4_K twin already guards this;
        // this kernel did not. No-op / byte-identical when M % 128 == 0.
        if (gid * 2 + 0 < M) partial[kslice * M + gid * 2 + 0] = totalSum.s0;
        if (gid * 2 + 1 < M) partial[kslice * M + gid * 2 + 1] = totalSum.s1;
    }
}

// --- Fused gate+up decode GEMV + GLU (q4_0 FFN) ---------------------------------
// Folds the FFN's two q4_0 decode GEMVs (ffn_gate, ffn_up) and the GLU into one
// dispatch: one K-loop accumulates gate and up over the SHARED activation (read once per
// k), then a float4-packed cross-subgroup reduce and the GLU epilogue emit
// silu/gelu(gate)*up directly. Removes the separate geglu kernel's global round-trip
// (gate/up intermediate writes + re-reads) and two dispatches. Coherent (the K-sum
// order matches the base GEMV; nsg<16 makes it not byte-identical). Mirrors the q4_K
// GLU kernel, minus the min/6-bit-scale machinery. Gated host-side (q4_0 gate/up).
#define GLU_GEGLU_COEF_A      0.044715f
#define GLU_SQRT_2_OVER_PI    0.79788456080286535587989211986876f
#define GLU_SQRT_2_INV        0.70710678118654752440084436210484f
#define GLU_QUICK_COEF       -1.702f
inline float q40_glu_apply(int glu_op, float g, float u) {
    float act;
    if (glu_op == 1) {        // GEGLU (tanh-approx gelu)
        act = 0.5f*g*(1.0f + tanh(GLU_SQRT_2_OVER_PI*g*(1.0f + GLU_GEGLU_COEF_A*g*g)));
    } else if (glu_op == 2) { // SWIGLU (silu)
        act = g / (1.0f + exp(-g));
    } else if (glu_op == 0) { // REGLU
        return g*u*(g > 0.0f);
    } else if (glu_op == 4) { // GEGLU_ERF
        act = 0.5f*g*(1.0f + erf(g*GLU_SQRT_2_INV));
    } else {                  // GEGLU_QUICK
        act = g*(1.0f/(1.0f + exp(GLU_QUICK_COEF*g)));
    }
    return act*u;
}
#ifdef ADRENO_GPU
REQD_SUBGROUP_SIZE_64
#endif
__kernel void kernel_gemv_noshuffle_q4_0_f32_glu(
        __read_only  image1d_buffer_t src0g_q,   // gate weights
        global half2  * src0g_d,                  // gate scales
        __read_only  image1d_buffer_t src0u_q,    // up weights
        global half2  * src0u_d,                  // up scales
        __read_only  image1d_buffer_t src1,       // shared activation
        global float * dst,
        ulong offsetd,
        int ne00,                                 // K
        int ne01,                                 // M
        int glu_op)
{
    uint groupId = get_local_id(1);
    uint gid     = get_global_id(0);
    ushort slid  = get_sub_group_local_id();
    uint nsg     = get_local_size(1);

    uint K = ne00;
    uint M = ne01;
    uint LINE_STRIDE_A  = M / 2;
    uint BLOCK_STRIDE_A = N_SIMDGROUP * M;

    __private uint4  regA;
    __private half2  regS;
    __private float8 regB;
    __private float2 gateSum = (float2)(0.0f);
    __private float2 upSum   = (float2)(0.0f);

#ifdef VECTOR_SUB_GROUP_BROADCAST
#define Q40_DEQ_HI dequantizeBlockAccum_ns_sgbroadcast_8_hi
#define Q40_DEQ_LO dequantizeBlockAccum_ns_sgbroadcast_8_lo
#else
#define Q40_DEQ_HI dequantizeBlockAccum_ns_sgbroadcast_1_hi
#define Q40_DEQ_LO dequantizeBlockAccum_ns_sgbroadcast_1_lo
#endif
    // The x-grid is padded to CEIL_DIV(M/2,64)*64, so when M % 128 != 0 the tail
    // lanes hold gid >= M/2. Their outputs are discarded below, but the SCALE fetch
    // is a raw global pointer (the weight fetches are images, which clamp), so those
    // lanes read past the end of the scales allocation -- up to 31 half2 beyond it on
    // the last K-block. Clamp the row used for the scale so every lane stays in
    // bounds; the lanes remain active, which subgroup broadcast requires, and their
    // results are still thrown away by the output guard.
    // gemma-4-26B-A4B is the shape that exposes this: ffn_gate/ffn_up are
    // [2816, 2112], and 2112 % 128 == 64. Models whose ffn ne01 is a multiple of 128
    // (gemma-4-12B 15360, E4B 10240) never form a tail and were unaffected.
    uint gid_s = min(gid, LINE_STRIDE_A - 1);
    // Single K-loop shared by gate and up: regB (the activation) depends only on
    // (k, slid), not on which projection, so the original two independent K-loops
    // (gate then up) each re-read the SAME texels from src1 -- a fully redundant
    // second pass over the activation. Load regB once per k here and reuse it for
    // both gate and up dequant. Weight reads (regA, from src0g_q/src0u_q, via
    // Q40_LD2) are unchanged. Gate and up each keep their own brace scope so the dequant
    // macros' `shared_y` decl is re-scoped (same reason MC_COL_Q40 does this).
    for (uint k = groupId; k < (K / QK4_0); k += nsg) {
        if (slid < 4) {
            regB.s0123 = read_imagef(src1, (slid * 2 + k * 8));
            regB.s4567 = read_imagef(src1, (1 + slid * 2 + k * 8));
        }
        {   // gate
            regS = src0g_d[gid_s + k * LINE_STRIDE_A];
            Q40_LD2(regA.s0, regA.s1, src0g_q, 0);
            Q40_LD2(regA.s2, regA.s3, src0g_q, 2);
            Q40_DEQ_HI(gateSum, as_ushort8(regA), regS, regB);
            Q40_LD2(regA.s0, regA.s1, src0g_q, 4);
            Q40_LD2(regA.s2, regA.s3, src0g_q, 6);
            Q40_DEQ_LO(gateSum, as_ushort8(regA), regS, regB);
        }
        {   // up
            regS = src0u_d[gid_s + k * LINE_STRIDE_A];
            Q40_LD2(regA.s0, regA.s1, src0u_q, 0);
            Q40_LD2(regA.s2, regA.s3, src0u_q, 2);
            Q40_DEQ_HI(upSum, as_ushort8(regA), regS, regB);
            Q40_LD2(regA.s0, regA.s1, src0u_q, 4);
            Q40_LD2(regA.s2, regA.s3, src0u_q, 6);
            Q40_DEQ_LO(upSum, as_ushort8(regA), regS, regB);
        }
    }
#undef Q40_DEQ_HI
#undef Q40_DEQ_LO

    __local float4 reduceLM[SIMDGROUP_WIDTH * 7];
    if (groupId > 0) {
        reduceLM[SIMDGROUP_WIDTH * (groupId - 1) + slid] = (float4)(gateSum, upSum);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (groupId == 0) {
        for (uint i = 0; i < nsg - 1; ++i) {
            float4 p = reduceLM[SIMDGROUP_WIDTH * i + slid];
            gateSum += p.xy;
            upSum   += p.zw;
        }
        dst = (global float*)((global char*)dst + offsetd);
        if (gid * 2 + 0 < M) dst[gid * 2 + 0] = q40_glu_apply(glu_op, gateSum.s0, upSum.s0);
        if (gid * 2 + 1 < M) dst[gid * 2 + 1] = q40_glu_apply(glu_op, gateSum.s1, upSum.s1);
    }
}

// --- Decode GEMV (N = 1), two row pairs per work-item ----------------------------------
// In the noshuffle layout uint q[r + k*4*M + (M/2)*J] holds row pair r (rows 2r and 2r+1,
// low and high 16 bits), K-block k and K sub-step J (four K). For a fixed (k, J) adjacent row
// pairs are adjacent words, so a work-item that owns two pairs reads them with one 8-byte
// load and a 64-wide wave reads 512 contiguous bytes per load; the base kernel's one word
// per work-item gives 256. Every work-item of a wave needs the same activations, so there
// is no sub-group broadcast. The eight sub-steps are loaded and consumed in two halves,
// which bounds register use.
// Launch: global {CEIL_DIV(M/4, 64)*64, 4}, local {64, 4}; the 4 waves split the K-blocks.
// Requires M % 4 == 0 and K % 32 == 0.
#define RP2_T(x, y4) ((float2)(                                                                 \
    dot(convert_float4((uint4)((x), (x) >> 4, (x) >> 8, (x) >> 12) & 15u) - 8.0f, (y4)),          \
    dot(convert_float4((uint4)((x) >> 16, (x) >> 20, (x) >> 24, (x) >> 28) & 15u) - 8.0f, (y4))))

#define RP2_ACC(acc, w, j)                                                                      \
    { const float4 y_ = read_imagef(src1, (int)(k * 8 + (j)));                                  \
      acc.s01 += RP2_T((w).s0, y_); acc.s23 += RP2_T((w).s1, y_); }

// one K-block of one weight matrix into acc (float4: rows 2*r0 .. 2*r0+3)
#define RP2_BLOCK(acc, Q, D) {                                                                  \
    const half4 s_ = *(global const half4 *)((D) + (size_t)k * LS + r0);                       \
    global const uint * b_ = (Q) + (size_t)k * 4 * M + r0;                                     \
    float4 blk_ = (float4)(0.0f);                                                               \
    uint2 w0_ = *(global const uint2 *)(b_);                                                    \
    uint2 w1_ = *(global const uint2 *)(b_ + LS);                                               \
    uint2 w2_ = *(global const uint2 *)(b_ + 2 * LS);                                           \
    uint2 w3_ = *(global const uint2 *)(b_ + 3 * LS);                                           \
    RP2_ACC(blk_, w0_, 0) RP2_ACC(blk_, w1_, 1) RP2_ACC(blk_, w2_, 2) RP2_ACC(blk_, w3_, 3)     \
    w0_ = *(global const uint2 *)(b_ + 4 * LS);                                                 \
    w1_ = *(global const uint2 *)(b_ + 5 * LS);                                                 \
    w2_ = *(global const uint2 *)(b_ + 6 * LS);                                                 \
    w3_ = *(global const uint2 *)(b_ + 7 * LS);                                                 \
    RP2_ACC(blk_, w0_, 4) RP2_ACC(blk_, w1_, 5) RP2_ACC(blk_, w2_, 6) RP2_ACC(blk_, w3_, 7)     \
    acc += blk_ * convert_float4(s_); }

__kernel void kernel_gemv_noshuffle_q4_0_f32_rp2(
        global const uint  * src0_q,  // quantized A, noshuffle layout
        global const half2 * src0_d,  // A scales
        __read_only image1d_buffer_t src1,  // B
        global float * dst,
        ulong offsetd,
        int ne00,                     // K
        int ne01)                     // M
{
    const uint lid = get_local_id(0);
    const uint kw  = get_local_id(1);
    const uint M = ne01, LS = M / 2, nb = ne00 / QK4_0;
    const uint nl = LS / 2;
    const uint lane = get_global_id(0);
    const uint r0 = min(lane, nl - 1) * 2;

    float4 tot = (float4)(0.0f);
    for (uint k = kw; k < nb; k += 4) {
        RP2_BLOCK(tot, src0_q, src0_d)
    }

    __local float4 reduceRP2[64 * 3];
    if (kw > 0) reduceRP2[64 * (kw - 1) + lid] = tot;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (kw == 0 && lane < nl) {
        tot += reduceRP2[lid] + reduceRP2[64 + lid] + reduceRP2[128 + lid];
        vstore4(tot, 0, (global float *)((global char *)dst + offsetd) + 2 * r0);
    }
}

// Fused gate+up decode GEMV + GLU on the same two-row-pair scheme.
__kernel void kernel_gemv_noshuffle_q4_0_f32_rp2_glu(
        global const uint  * src0g_q,
        global const half2 * src0g_d,
        global const uint  * src0u_q,
        global const half2 * src0u_d,
        __read_only image1d_buffer_t src1,
        global float * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int glu_op)
{
    const uint lid = get_local_id(0);
    const uint kw  = get_local_id(1);
    const uint M = ne01, LS = M / 2, nb = ne00 / QK4_0;
    const uint nl = LS / 2;
    const uint lane = get_global_id(0);
    const uint r0 = min(lane, nl - 1) * 2;

    float4 gs = (float4)(0.0f), us = (float4)(0.0f);
    for (uint k = kw; k < nb; k += 4) {
        RP2_BLOCK(gs, src0g_q, src0g_d)
        RP2_BLOCK(us, src0u_q, src0u_d)
    }

    __local float8 reduceRP2g[64 * 3];
    if (kw > 0) reduceRP2g[64 * (kw - 1) + lid] = (float8)(gs, us);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (kw == 0 && lane < nl) {
        for (uint i = 0; i < 3; ++i) { const float8 p = reduceRP2g[64 * i + lid]; gs += p.lo; us += p.hi; }
        global float * o = (global float *)((global char *)dst + offsetd) + 2 * r0;
        o[0] = q40_glu_apply(glu_op, gs.s0, us.s0);
        o[1] = q40_glu_apply(glu_op, gs.s1, us.s1);
        o[2] = q40_glu_apply(glu_op, gs.s2, us.s2);
        o[3] = q40_glu_apply(glu_op, gs.s3, us.s3);
    }
}
