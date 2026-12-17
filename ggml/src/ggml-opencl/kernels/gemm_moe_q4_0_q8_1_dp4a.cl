#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#ifdef cl_khr_integer_dot_product
#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable
#endif

// q4_0 MoE prefill GEMM, dp4a (int8) inner loop.
//
// Drop-in alternative to kernel_gemm_moe_q4_0_f32_ns: same tiling / grid /
// output scatter, but the activation tile is pre-quantized to q8_1 (see
// kernel_moe_reorder_quant_a_q8_1) and the per-32-block dot uses the qcom int8
// dp4a. Mirrors kernel_gemm_moe_q4_k_q8_1_dp4a; q4_0 differs only in having a
// single fp16 scale per 32-block (no per-subblock 6-bit scales) and a constant
// zero-point of 8 instead of a per-block min:
//   q4_0 weight w_i = d * (q_i - 8), q_i in [0,15]
//   Sum_i w_i a_i = d * a_d * dp4a(q_i, qa_i) - 8 * d * a_s
// where a_s = a_d * Sum(qa) (the q8_1 "s" field). Mirrors vec_dot_q4_0_q8_1.
//
// -DMOE_Q41 builds the q4_1 twin from this source. q4_1 MoE weights share the
// q4_0 nibble image and scale layout and add a per-32-block min plane at the
// scale's offset, so only the epilogue differs:
//   q4_1 weight w_i = d * q_i + m
//   Sum_i w_i a_i = d * a_d * dp4a(q_i, qa_i) + m * a_s
// Mirrors vec_dot_q4_1_q8_1.
//
// The 32 per-token accumulators are kept as 8 float4 groups of 4 tokens with a
// vector epilogue, the layout of the dense kernel_gemm_noshuffle_q4_0_q8_1_dp4a.
// A ragged tile runs whole groups up to its real-token count (a uniform guard)
// instead of a runtime-bounded per-token loop. One float per token with that
// loop was 18-22% slower per GEMM on the Adreno 840 at Qwen3-30B-A3B shapes.

#ifdef MOE_Q41
#define MOE_KERNEL_NAME kernel_gemm_moe_q4_1_q8_1_dp4a
#else
#define MOE_KERNEL_NAME kernel_gemm_moe_q4_0_q8_1_dp4a
#endif

#define TILESIZE_M 64
#define TILESIZE_N 32
#define NGROUPS    (TILESIZE_N / 4)

// Expand the 4 nibbles held in the low 16 bits of `u` into 4 bytes (one nibble
// per byte, value 0..15), packed for the int8 dp4a. q4_1 applies its min in the
// epilogue via the activation sum term; q4_0 folds its -8 into the weights (WEXP4).
#define EXP4(u)  ( ((uint)((u) & 0x000Fu))        | \
                  (((uint)((u) & 0x00F0u)) << 4)  | \
                  (((uint)((u) & 0x0F00u)) << 8)  | \
                  (((uint)((u) & 0xF000u)) << 12) )

// The same 4 weights as signed int8 q - 8 (-8..7), so the zero-point is folded into
// the dot product instead of a separate d * sum(a) term. That term is stored as half
// and overflows once the activations of a 32-block average above ~2000.
// Per byte: x = q ^ 8 holds q - 8 in its low 4 bits; sign-extend bit 3 into bits 4..7.
inline uint exp4s(uint u) {
    const uint x = EXP4(u) ^ 0x08080808u;
    return x | ((x & 0x08080808u) * 0x1Fu);
}

#ifdef MOE_Q41
#define WEXP4(u) EXP4(u)
#else
#define WEXP4(u) exp4s(u)
#endif

// R = 32-K dp4a dot of this WI's 8 weight uints (qw) with token T's 8 activation uints.
#define MOE_DOT8(T, R) do {                                            \
        const uint4 a0 = vload4(0, &sh_qa[T][0]);                      \
        const uint4 a1 = vload4(0, &sh_qa[T][4]);                      \
        int r_ = 0;                                                    \
        r_ = dot_acc_sat_4x8packed_ss_int(qw[0], a0.s0, r_);           \
        r_ = dot_acc_sat_4x8packed_ss_int(qw[1], a0.s1, r_);           \
        r_ = dot_acc_sat_4x8packed_ss_int(qw[2], a0.s2, r_);           \
        r_ = dot_acc_sat_4x8packed_ss_int(qw[3], a0.s3, r_);           \
        r_ = dot_acc_sat_4x8packed_ss_int(qw[4], a1.s0, r_);           \
        r_ = dot_acc_sat_4x8packed_ss_int(qw[5], a1.s1, r_);           \
        r_ = dot_acc_sat_4x8packed_ss_int(qw[6], a1.s2, r_);           \
        r_ = dot_acc_sat_4x8packed_ss_int(qw[7], a1.s3, r_);           \
        R = r_;                                                        \
    } while (0)

// -DMOE_RB2: each lane owns rows lid and lid+64 of a 128-row tile, so every activation
// word pair loaded from local memory feeds two rows' dp4a instead of one. The host takes
// it where ne01 % 128 == 0 and launches ne01/128 row tiles. Expert GEMM at Qwen3-30B-A3B
// shapes: -19% on the Adreno 840, -25% on the X1-85.
#define MOE_DOT8X2(T, R, R2) do {                                      \
        const uint4 a0 = vload4(0, &sh_qa[T][0]);                      \
        const uint4 a1 = vload4(0, &sh_qa[T][4]);                      \
        int r_ = 0, s_ = 0;                                            \
        r_ = dot_acc_sat_4x8packed_ss_int(qw[0], a0.s0, r_);           \
        s_ = dot_acc_sat_4x8packed_ss_int(qv[0], a0.s0, s_);           \
        r_ = dot_acc_sat_4x8packed_ss_int(qw[1], a0.s1, r_);           \
        s_ = dot_acc_sat_4x8packed_ss_int(qv[1], a0.s1, s_);           \
        r_ = dot_acc_sat_4x8packed_ss_int(qw[2], a0.s2, r_);           \
        s_ = dot_acc_sat_4x8packed_ss_int(qv[2], a0.s2, s_);           \
        r_ = dot_acc_sat_4x8packed_ss_int(qw[3], a0.s3, r_);           \
        s_ = dot_acc_sat_4x8packed_ss_int(qv[3], a0.s3, s_);           \
        r_ = dot_acc_sat_4x8packed_ss_int(qw[4], a1.s0, r_);           \
        s_ = dot_acc_sat_4x8packed_ss_int(qv[4], a1.s0, s_);           \
        r_ = dot_acc_sat_4x8packed_ss_int(qw[5], a1.s1, r_);           \
        s_ = dot_acc_sat_4x8packed_ss_int(qv[5], a1.s1, s_);           \
        r_ = dot_acc_sat_4x8packed_ss_int(qw[6], a1.s2, r_);           \
        s_ = dot_acc_sat_4x8packed_ss_int(qv[6], a1.s2, s_);           \
        r_ = dot_acc_sat_4x8packed_ss_int(qw[7], a1.s3, r_);           \
        s_ = dot_acc_sat_4x8packed_ss_int(qv[7], a1.s3, s_);           \
        R = r_; R2 = s_;                                               \
    } while (0)
#ifdef MOE_RB2
#define MOE_ROWS_PER_WG 128
#else
#define MOE_ROWS_PER_WG TILESIZE_M
#endif

// Token t's accumulator; t is a compile-time constant after unrolling.
#define ACC(t) ((((t) & 3) == 0) ? acc[(t) >> 2].s0 : (((t) & 3) == 1) ? acc[(t) >> 2].s1 : \
                (((t) & 3) == 2) ? acc[(t) >> 2].s2 : acc[(t) >> 2].s3)

__attribute__((qcom_wave_pair_mode(1)))
kernel void MOE_KERNEL_NAME(
        __read_only  image1d_buffer_t src0_q,   // q4_0/q4_1 weights (transposed, packed nibbles)
        __global     half *           src0_d,   // per-32-block scale
#ifdef MOE_Q41
        __global     half *           src0_m,   // per-32-block min (q4_1 only)
#endif
        __global     uint *           src1_qa,  // q8_1 activations: int8 quants (as uint, 4/elem)
        __global     half *           src1_da,  // q8_1 per-block scale  [tok_slot * ne00/32]
        __global     half *           src1_sa,  // q8_1 per-block sum*d  [tok_slot * ne00/32]
        __global     uint *           src2,     // post-router (orig out positions)
        __global     ushort *         src2_emap,// tile -> expert id
        __write_only image1d_buffer_t dst,
        __global     int *            total_tiles,
        uint ne00,
        uint ne01,
        int  is_ragged                          // 1: compute only real tokens per tile
) {
    const uint block_id_m = get_global_id(1); // m_tile
    const uint block_id_n = get_global_id(2); // n_tile

    if (block_id_n >= total_tiles[0]) {
        return;
    }

    const uint lid = get_local_id(0);          // 0..63, == this WI's output row in the M-tile

    const ushort expert_id = src2_emap[block_id_n];
    const uint   row = block_id_m * MOE_ROWS_PER_WG;
    const uint   col = block_id_n * TILESIZE_N;

    const uint num_blocks = ne00 >> 5;          // blocks-of-32 per token
    const uint row_idx    = row + lid;
    // rows past ne01 in the last tile load the last row and are not stored
    const uint row_load = min(row_idx, ne01 - 1);
    const uint lid_load = row_load - row;
    const bool row_ok   = row_idx < ne01;

    const uint ne00_u = ne00 >> 2;   // ne00 in uint (int8x4) units

#ifdef MOE_LM_PAD
    // E17 (Adreno 850) returns wrong values for the start of these tiles, corrupting the first
    // tokens of every tile; starting each one MOE_LM_PAD x 8 bytes in avoids it.
    __local uint sh_qa_store[TILESIZE_N * 8 + 2 * MOE_LM_PAD];
    __local half sh_d_store[TILESIZE_N + 4 * MOE_LM_PAD];
    __local half sh_s_store[TILESIZE_N + 4 * MOE_LM_PAD];
    __local uint (*sh_qa)[8] = (__local uint (*)[8])(sh_qa_store + 2 * MOE_LM_PAD);
    __local half * sh_d = sh_d_store + 4 * MOE_LM_PAD;
    __local half * sh_s = sh_s_store + 4 * MOE_LM_PAD;
#else
    __local uint sh_qa[TILESIZE_N][8]; // 32 tokens x 8 uints (32 int8) = 1 KiB
    __local half sh_d[TILESIZE_N];
    __local half sh_s[TILESIZE_N];
#endif

    // Real-token count for this tile (see kernel_gemm_moe_q4_k_q8_1_dp4a).
    __local uint sh_src2[TILESIZE_N];
    __local int  sh_nreal;
    if (lid < TILESIZE_N) {
        sh_src2[lid] = src2[col + lid];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        int nr = TILESIZE_N;
        if (is_ragged) {
            nr = 0;
            #pragma unroll
            for (int t = 0; t < TILESIZE_N; ++t) {
                if (sh_src2[t] != 0xFFFFFFFFu) ++nr;
            }
        }
        sh_nreal = nr;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int n_real = sh_nreal;

    float4 acc[NGROUPS];
    #pragma unroll
    for (int g = 0; g < NGROUPS; ++g) acc[g] = (float4)(0.0f);
#ifdef MOE_RB2
    float4 acc2[NGROUPS];
    #pragma unroll
    for (int g = 0; g < NGROUPS; ++g) acc2[g] = (float4)(0.0f);
#endif

    for (uint step = 0; step < ne00; step += 32) {
        const uint sub = step >> 5;        // 32-block index along K

        // --- per-32-block scale (and q4_1 min) for this WI's row ---
        const uint d_offset = row_load + sub * ne01 + expert_id * num_blocks * ne01;
        const float d_val = (float)src0_d[d_offset];
#ifdef MOE_Q41
        const float m_val = (float)src0_m[d_offset];
#endif

        // --- repack this WI's 32 weight nibbles into 8 dp4a uints (same image
        //     layout as kernel_gemm_moe_q4_k_q8_1_dp4a) ---
        const uint qoff0 = row + ((ne01 * step) >> 3)        + ((expert_id * ne00 * ne01) >> 3);
        const uint qoff1 = row + ((ne01 * (step + 16)) >> 3) + ((expert_id * ne00 * ne01) >> 3);
        const uint r0 = read_imageui(src0_q, qoff0 + lid_load).x;
        const uint r1 = read_imageui(src0_q, qoff0 + lid_load + ne01).x;
        const uint r2 = read_imageui(src0_q, qoff1 + lid_load).x;
        const uint r3 = read_imageui(src0_q, qoff1 + lid_load + ne01).x;
        uint qw[8];
        qw[0] = WEXP4(r0);        qw[1] = WEXP4(r0 >> 16);
        qw[2] = WEXP4(r1);        qw[3] = WEXP4(r1 >> 16);
        qw[4] = WEXP4(r2);        qw[5] = WEXP4(r2 >> 16);
        qw[6] = WEXP4(r3);        qw[7] = WEXP4(r3 >> 16);
#ifdef MOE_RB2
        const float d_val2 = (float)src0_d[d_offset + 64];
#ifdef MOE_Q41
        const float m_val2 = (float)src0_m[d_offset + 64];
#endif
        uint qv[8];
        {
            const uint t0 = read_imageui(src0_q, qoff0 + lid_load + 64).x;
            const uint t1 = read_imageui(src0_q, qoff0 + lid_load + 64 + ne01).x;
            const uint t2 = read_imageui(src0_q, qoff1 + lid_load + 64).x;
            const uint t3 = read_imageui(src0_q, qoff1 + lid_load + 64 + ne01).x;
            qv[0] = WEXP4(t0);    qv[1] = WEXP4(t0 >> 16);
            qv[2] = WEXP4(t1);    qv[3] = WEXP4(t1 >> 16);
            qv[4] = WEXP4(t2);    qv[5] = WEXP4(t2 >> 16);
            qv[6] = WEXP4(t3);    qv[7] = WEXP4(t3 >> 16);
        }
#endif

        // --- cooperatively stage the n_real-token x 32-K int8 activations to LDS ---
        // Stage each token's 8 activation uints as two 128-bit uint4 loads/stores.
        const uint vlim = (uint)n_real * 2;
        for (uint idx = lid; idx < vlim; idx += 64) {
            const uint t = idx >> 1;
            const uint h = (idx & 1) << 2;   // 0 or 4
            uint4 v = vload4(0, &src1_qa[(col + t) * ne00_u + (step >> 2) + h]);
            vstore4(v, 0, &sh_qa[t][h]);
        }
        if (lid < (uint)n_real) {
            sh_d[lid] = src1_da[(col + lid) * num_blocks + sub];
#ifdef MOE_Q41
            sh_s[lid] = src1_sa[(col + lid) * num_blocks + sub];
#endif
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Whole groups up to n_real. Lanes past n_real in the last group read
        // unstaged LDS, but their results are never stored.
        #pragma unroll
        for (int g = 0; g < NGROUPS; ++g) {
            if (g * 4 < n_real) {
                const int b = g * 4;
                int4 raw;
#ifdef MOE_RB2
                int4 raw2;
                MOE_DOT8X2(b + 0, raw.s0, raw2.s0); MOE_DOT8X2(b + 1, raw.s1, raw2.s1);
                MOE_DOT8X2(b + 2, raw.s2, raw2.s2); MOE_DOT8X2(b + 3, raw.s3, raw2.s3);
                const float4 rf2 = convert_float4(raw2);
#else
                MOE_DOT8(b + 0, raw.s0); MOE_DOT8(b + 1, raw.s1);
                MOE_DOT8(b + 2, raw.s2); MOE_DOT8(b + 3, raw.s3);
#endif
                const float4 rf = convert_float4(raw);
                const float4 ad = (float4)((float)sh_d[b + 0], (float)sh_d[b + 1], (float)sh_d[b + 2], (float)sh_d[b + 3]);
#ifdef MOE_Q41
                const float4 as = (float4)((float)sh_s[b + 0], (float)sh_s[b + 1], (float)sh_s[b + 2], (float)sh_s[b + 3]);
#endif
#ifdef MOE_Q41
                acc[g] += d_val * ad * rf + m_val * as;
#ifdef MOE_RB2
                acc2[g] += d_val2 * ad * rf2 + m_val2 * as;
#endif
#else
                acc[g] += d_val * ad * rf;
#ifdef MOE_RB2
                acc2[g] += d_val2 * ad * rf2;
#endif
#endif
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // --- scatter results to original output rows (reuse sh_src2 from the top) ---
    __local uint out_idx[TILESIZE_N];
    if (lid < TILESIZE_N) {
        uint idx = sh_src2[lid];
        if (idx == 0xFFFFFFFF) {
            idx = sh_src2[0];
        }
        out_idx[lid] = idx * ne01;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint m_offset = row + lid;
#ifdef MOE_RB2
#define ACC2(t) ((((t) & 3) == 0) ? acc2[(t) >> 2].s0 : (((t) & 3) == 1) ? acc2[(t) >> 2].s1 : \
                 (((t) & 3) == 2) ? acc2[(t) >> 2].s2 : acc2[(t) >> 2].s3)
#endif
    if (n_real == TILESIZE_N) {
        #pragma unroll
        for (int t = 1; t < TILESIZE_N; ++t) {
            if (row_ok) write_imagef(dst, out_idx[t] + m_offset, ACC(t));
#ifdef MOE_RB2
            if (row_ok) write_imagef(dst, out_idx[t] + m_offset + 64, ACC2(t));
#endif
        }
        barrier(CLK_GLOBAL_MEM_FENCE);
        if (row_ok) write_imagef(dst, out_idx[0] + m_offset, ACC(0));
#ifdef MOE_RB2
        if (row_ok) write_imagef(dst, out_idx[0] + m_offset + 64, ACC2(0));
#endif
    } else {
        #pragma unroll
        for (int t = 0; t < TILESIZE_N; ++t) {
            if (t < n_real) {
                if (row_ok) write_imagef(dst, out_idx[t] + m_offset, ACC(t));
#ifdef MOE_RB2
                if (row_ok) write_imagef(dst, out_idx[t] + m_offset + 64, ACC2(t));
#endif
            }
        }
    }
}
