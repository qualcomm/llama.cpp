#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#pragma OPENCL EXTENSION cl_qcom_kernel_cooperative_matrix : enable

// q8_0 MoE GEMM with cl_qcom_kernel_cooperative_matrix: A is dequantized in f16 and handed to the MMA
// from registers (no local memory, no barriers in the K loop), f32 accumulator.
// A: row-major int8 codes [E][M][K] and one f16 scale per 32 K, as read by kernel_gemm_moe_q8_0_f32_ns.
// B: f16 activations reordered by kernel_moe_reorder_b_f16. Keep the kernel alone in the program.

#define NCOL 32

typedef half  mat_a_t __attribute__((qcom_coop_mat(CLK_COOPERATIVE_MATRIX_SCOPE_SUBGROUP_QCOM, 64, 16, CLK_COOPERATIVE_MATRIX_A_QCOM)));
typedef half  mat_b_t __attribute__((qcom_coop_mat(CLK_COOPERATIVE_MATRIX_SCOPE_SUBGROUP_QCOM, 16, NCOL, CLK_COOPERATIVE_MATRIX_B_QCOM)));
typedef float mat_c_t __attribute__((qcom_coop_mat(CLK_COOPERATIVE_MATRIX_SCOPE_SUBGROUP_QCOM, 64, NCOL, CLK_COOPERATIVE_MATRIX_ACCUMULATOR_QCOM)));

typedef half half1024 __attribute__((ext_vector_type(1024)));

typedef union {
    half1024 v;
    half16   h;
} a_row_t;

// A row: 32 k of one weight row as two half16 (k 0..15, 16..31), into the MMA from registers
#define MMA32(lo, hi, kk) { \
        a_row_t ua0; \
        a_row_t ua1; \
        ua0.h = (lo); \
        ua1.h = (hi); \
        mat_a_t a0 = __builtin_astype(ua0.v, mat_a_t); \
        mat_a_t a1 = __builtin_astype(ua1.v, mat_a_t); \
        mat_b_t b0 = qcom_coop_mat_load(bp + (kk),      CLK_COOPERATIVE_MATRIX_LAYOUT_COLUMN_MAJOR_QCOM, ne00); \
        mat_b_t b1 = qcom_coop_mat_load(bp + (kk) + 16, CLK_COOPERATIVE_MATRIX_LAYOUT_COLUMN_MAJOR_QCOM, ne00); \
        acc = qcom_coop_mat_mulAdd(a0, b0, acc, CLK_COOPERATIVE_MATRIX_OPERAND_NONE_QCOM); \
        acc = qcom_coop_mat_mulAdd(a1, b1, acc, CLK_COOPERATIVE_MATRIX_OPERAND_NONE_QCOM); }

// 8 signed bytes (k 0..3 in a, 4..7 in b) -> half8 of q + 1152 in the B order (k 0 4 1 5 2 6 3 7):
// (q ^ 0x80) is q + 128 as a byte, 0x6400 | byte is 1024 + byte
inline half8 q8_to_f16x8(uint a, uint b) {
    a ^= 0x80808080;
    b ^= 0x80808080;
    uint4 t;
    t.s0 = ( a        & 0xFF) | ((b & 0x000000FF) << 16);
    t.s1 = ((a >>  8) & 0xFF) | ((b & 0x0000FF00) <<  8);
    t.s2 = ((a >> 16) & 0xFF) |  (b & 0x00FF0000);
    t.s3 =  (a >> 24)         | ((b & 0xFF000000) >>  8);
    return as_half8(t | (uint4)(0x64006400));
}

#define STORE_C(v, idx) { \
        if ((idx) != 0xFFFFFFFFu && wr) { \
            write_imagef(dst, (int)((idx) * ne01 + row + lane), (float)(v)); \
        } }

#define STORE_C16(u, ix) \
    STORE_C(u.s0, ix.s0) STORE_C(u.s1, ix.s1) STORE_C(u.s2, ix.s2) STORE_C(u.s3, ix.s3) \
    STORE_C(u.s4, ix.s4) STORE_C(u.s5, ix.s5) STORE_C(u.s6, ix.s6) STORE_C(u.s7, ix.s7) \
    STORE_C(u.s8, ix.s8) STORE_C(u.s9, ix.s9) STORE_C(u.sa, ix.sa) STORE_C(u.sb, ix.sb) \
    STORE_C(u.sc, ix.sc) STORE_C(u.sd, ix.sd) STORE_C(u.se, ix.se) STORE_C(u.sf, ix.sf)

// global size (64, ne01/64 rounded up, max tiles), local size (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
kernel void kernel_gemm_moe_q8_0_f32_ns_coopmat(
        __global     const char *     src0_q,    // A codes
        __global     const half *     src0_d,    // A scales
        __global     const half *     src1,      // B: [slot][K] f16
        __global     uint *           src2,      // token slot -> dst row, 0xFFFFFFFF for padding
        __global     ushort *         src2_emap, // tile -> expert
        __write_only image1d_buffer_t dst,
        __global     int *            total_tiles,
        uint ne00,
        uint ne01,
        uint is_ragged,
        uint skip_gran
) {
    const uint lane = get_local_id(0);
    const uint row  = get_global_id(1) * 64;
    const uint tile = get_global_id(2);

    if (tile >= (uint)total_tiles[0]) {
        return;
    }

    const uint expert = src2_emap[tile];
    const uint col    = tile * 32;
    // rows past ne01 (ne01 % 64 == 32) load the last row and are not stored
    const uint rl     = min(row + lane, ne01 - 1);

    local uint out_idx[NCOL];
    if (lane < NCOL) {
        out_idx[lane] = src2[col + lane];
    }

    global const half * bp = src1 + (ulong)col * ne00;
    global const uint * wq = (global const uint *)(src0_q + (ulong)(expert * ne01 + rl) * ne00);
    global const half * wd = src0_d + (ulong)(expert * ne01 + rl) * (ne00 / 32);

    mat_c_t acc = qcom_coop_mat_init(0.0f);

#pragma unroll 1
    for (uint k0 = 0; k0 < ne00; k0 += 32) {
        const uint8 q = vload8(0, wq + k0 / 4);
        const half  d = wd[k0 / 32];
        MMA32((half16)((q8_to_f16x8(q.s0, q.s1) - (half8)(1152.0h)) * d, (q8_to_f16x8(q.s2, q.s3) - (half8)(1152.0h)) * d),
              (half16)((q8_to_f16x8(q.s4, q.s5) - (half8)(1152.0h)) * d, (q8_to_f16x8(q.s6, q.s7) - (half8)(1152.0h)) * d), k0)
    }

    const bool wr = row + lane < ne01;
    local float lc[64 * NCOL];
    qcom_coop_mat_store(lc, acc, CLK_COOPERATIVE_MATRIX_LAYOUT_ROW_MAJOR_QCOM, NCOL);
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
    for (uint c = 0; c < NCOL / 16; c++) {
        const uint16  ix = vload16(c, out_idx);
        const float16 u  = vload16(c, lc + lane * NCOL);
        STORE_C16(u, ix)
    }
}
