// src0_q, src0_d, src1 are transposed as a preprocessing step
// 4-bit weights are transposed in groups of 4 (unsigned short int)
// consider weights originally "next to each other", now "on top of each other"
// each fiber computes a 8x4 tile of output elements
// using unshuffled weights

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable

#ifdef cl_qcom_reqd_sub_group_size
#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable
#define ADRENO_GPU 1
#define REQD_SUBGROUP_SIZE_128 __attribute__((qcom_reqd_sub_group_size("full")))
#define REQD_SUBGROUP_SIZE_64  __attribute__((qcom_reqd_sub_group_size("half")))
#endif

#ifdef ADRENO_GPU
REQD_SUBGROUP_SIZE_128
#endif

kernel void kernel_gemm_noshuffle_q4_0_f32(
        global const ushort * src0_q,       // quantized A
        global const half  * src0_d,        // A scales
        __read_only image1d_buffer_t src1,  // B (1d image)
        global float * dst,                 // C
        ulong offsetd,                      // dst byte offset
        int m,                              // M
        int n,                              // N with padding
        int k,                              // K
        int n_no_padding                    // N without padding
) {
    dst = (global float *)((global char *)dst + offsetd);

    int m_4 = m >> 2;
    int n_4 = n >> 2;

    int gy = get_global_id(0);
    int gx = get_global_id(1);
    int gx_2 = gx << 2;

    half8 c0 = 0, c1 = 0, c2 = 0, c3 = 0; // 8x4 output elements
    half8 B; // registers for activations
    half4 dequantized_weights; // registers for dequantized weights
    __global const ushort* weight_ptr = src0_q + gx_2; // pointer for weights
    __global const half* scale_ptr = src0_d + gx_2; // pointer for scales

    for(int i=0; i<k; i+=4){ //loop through K dimension

        B.s0123 = read_imageh(src1, gy*2 + (i)*(n_4));
        B.s4567 = read_imageh(src1, gy*2 + (i)*(n_4)+1);

        // keep (i/4) and (i/32) in parenthesis, rounds down
        // load 4 consecutive groups of 4 weights
        ushort4 bits4 = vload4(0, weight_ptr + (i/4)*(m)); // (i/4) because weights grouped in 4s

        // load 4 consecutive scales
        half4 scale = vload4(0, scale_ptr + (i/32)*(m));// (i/32) because 1 scale per 32 elements

        // j=0
        dequantized_weights.s0 = ((bits4.s0 & (0x000F)) - 8) * scale.s0; // dequantize a row of the 16 weights
        dequantized_weights.s1 = ((bits4.s1 & (0x000F)) - 8) * scale.s1;
        dequantized_weights.s2 = ((bits4.s2 & (0x000F)) - 8) * scale.s2;
        dequantized_weights.s3 = ((bits4.s3 & (0x000F)) - 8) * scale.s3;
        c0 += B * dequantized_weights.s0; // vector-scalar multiplication to accumulate
        c1 += B * dequantized_weights.s1;
        c2 += B * dequantized_weights.s2;
        c3 += B * dequantized_weights.s3;

        // j=1
        B.s0123 = read_imageh(src1, gy*2 + (i+1)*(n_4));
        B.s4567 = read_imageh(src1, gy*2 + (i+1)*(n_4)+1);
        dequantized_weights.s0 = (((bits4.s0 & (0x00F0)) >> 4) - 8) * scale.s0; // dequantize a row of the 16 weights
        dequantized_weights.s1 = (((bits4.s1 & (0x00F0)) >> 4) - 8) * scale.s1;
        dequantized_weights.s2 = (((bits4.s2 & (0x00F0)) >> 4) - 8) * scale.s2;
        dequantized_weights.s3 = (((bits4.s3 & (0x00F0)) >> 4) - 8) * scale.s3;
        c0 += B * dequantized_weights.s0; //vector-scalar multiplication to accumulate
        c1 += B * dequantized_weights.s1;
        c2 += B * dequantized_weights.s2;
        c3 += B * dequantized_weights.s3;

        // j=2
        B.s0123 = read_imageh(src1, gy*2 + (i+2)*(n_4));
        B.s4567 = read_imageh(src1, gy*2 + (i+2)*(n_4)+1);
        dequantized_weights.s0 = (((bits4.s0 & (0x0F00)) >> 8) - 8) * scale.s0; // dequantize a row of the 16 weights
        dequantized_weights.s1 = (((bits4.s1 & (0x0F00)) >> 8) - 8) * scale.s1;
        dequantized_weights.s2 = (((bits4.s2 & (0x0F00)) >> 8) - 8) * scale.s2;
        dequantized_weights.s3 = (((bits4.s3 & (0x0F00)) >> 8) - 8) * scale.s3;
        c0 += B * dequantized_weights.s0; // vector-scalar multiplication to accumulate
        c1 += B * dequantized_weights.s1;
        c2 += B * dequantized_weights.s2;
        c3 += B * dequantized_weights.s3;

        // j=3
        B.s0123 = read_imageh(src1, gy*2 + (i+3)*(n_4));
        B.s4567 = read_imageh(src1, gy*2 + (i+3)*(n_4)+1);
        dequantized_weights.s0 = (((bits4.s0 & (0xF000)) >> 12) - 8) * scale.s0; // dequantize a row of the 16 weights
        dequantized_weights.s1 = (((bits4.s1 & (0xF000)) >> 12) - 8) * scale.s1;
        dequantized_weights.s2 = (((bits4.s2 & (0xF000)) >> 12) - 8) * scale.s2;
        dequantized_weights.s3 = (((bits4.s3 & (0xF000)) >> 12) - 8) * scale.s3;
        c0 += B * dequantized_weights.s0; // vector-scalar multiplication to accumulate
        c1 += B * dequantized_weights.s1;
        c2 += B * dequantized_weights.s2;
        c3 += B * dequantized_weights.s3;
    }

    int idx = (gy<<3)*m + (gx<<2); // vectorized store 16 elements

    // conditional check if store is to a valid location. Required when N is not a multiple of 8
    // if statements allow registers to be reused for each store
    // provides a performance boost due to reduced register footprint, which increases number of concurrent waves
    if(idx+3 < m*n_no_padding){
        vstore4((float4)(c0.s0, c1.s0, c2.s0, c3.s0), 0, dst + idx);
        idx += m;
    }
    if(idx+3 < m*n_no_padding){
        vstore4((float4)(c0.s1, c1.s1, c2.s1, c3.s1), 0, dst + idx);
        idx += m;
    }
    if(idx+3 < m*n_no_padding){
        vstore4((float4)(c0.s2, c1.s2, c2.s2, c3.s2), 0, dst + idx);
        idx += m;
    }
    if(idx+3 < m*n_no_padding){
        vstore4((float4)(c0.s3, c1.s3, c2.s3, c3.s3), 0, dst + idx);
        idx += m;
    }
    if(idx+3 < m*n_no_padding){
        vstore4((float4)(c0.s4, c1.s4, c2.s4, c3.s4), 0, dst + idx);
        idx += m;
    }
    if(idx+3 < m*n_no_padding){
        vstore4((float4)(c0.s5, c1.s5, c2.s5, c3.s5), 0, dst + idx);
        idx += m;
    }
    if(idx+3 < m*n_no_padding){
        vstore4((float4)(c0.s6, c1.s6, c2.s6, c3.s6), 0, dst + idx);
        idx += m;
    }
    if(idx+3 < m*n_no_padding){
        vstore4((float4)(c0.s7, c1.s7, c2.s7, c3.s7), 0, dst + idx);
    }
}

// Cooperative-K GEMM for the small-batch (n_q in [2..8]) path — the q4_0 twin of
// kernel_gemm_noshuffle_q4_k_f32_cok. A WG is (COK_SG lanes x COK_NSG subgroups);
// each lane owns ONE output row and computes its 8 (padded) columns, and the
// COK_NSG subgroups SPLIT the K reduction round-robin, combining via a __local
// reduction.
//
// Why this exists: the default q4_0 GEMM above is a 4-row-per-WI tile with each
// WI walking ALL of K serially, so at n_q<=8 it launches only ~M/4 WIs with no
// K parallelism and leaves the few CUs under-filled. Measured consequence
// (X2-90, 2026-07-21): q4_0's verify-batch cost V = k*tg/pp_k is FLAT in k
// (5.78/5.78/5.80 at k=2/4/8) — i.e. ZERO batching economy, every extra column
// costs a full extra decode — while q4_K (which has this kernel) sits at
// 2.16/2.67/2.69 and an 8-column batch costs the same wall time as a 4-column
// one. That gap is what makes spec-decode arithmetically impossible on a q4_0
// target at k=4 (V4 > k) and is why gemma-4 E4B QAT (q4_0) cannot use it.
//
// q4_0 vs q4_K differences: ONE scale per 32 elements (no min/dm, no 12-byte
// packed sub-scales), and the nibble carries a -8 bias instead of a subtracted
// min. So the per-block setup collapses to a single scale load and the dequant
// is ((bits >> shift) & 0xF) - 8) * scale.
//
// Uses REQD_SUBGROUP_SIZE_64 + barrier (same safe reduction pattern as the
// GEMV; never sub_group_reduce at full width on X2 per the GDN miscompile note).
// COK_NSG is overridable so the host can narrow it when a device refuses the
// 64 x COK_NSG workgroup; see ggml_cl_build_cok_program.
#ifndef COK_NSG
#define COK_NSG 8
#endif
#define COK_SG  64
#ifdef ADRENO_GPU
REQD_SUBGROUP_SIZE_64
#endif
kernel void kernel_gemm_noshuffle_q4_0_f32_cok(
        global const ushort * src0_q,       // quantized A (4 nibbles per ushort, row-strided)
        global const half   * src0_d,       // A scales (one per 32 elements per row)
        __read_only image1d_buffer_t src1,  // B (1d image)
        global float * dst,                 // C
        ulong offsetd,                      // dst byte offset
        int m,                              // M
        int n,                              // N with padding (8 on this path)
        int k,                              // K
        int n_no_padding                    // N without padding
) {
    dst = (global float *)((global char *)dst + offsetd);

    int n_4  = n >> 2;
    int gx   = get_global_id(0);     // output row
    int sg   = get_local_id(1);      // subgroup index (K-split lane)
    int lane = get_local_id(0);      // lane within subgroup (0..COK_SG-1)

    int num_32blk = k / 32;

    global const ushort * weight_ptr = src0_q + gx;
    global const half   * scale_ptr  = src0_d + gx;

    half8 acc = 0;
    half8 B;
    half  dq;

    for (int blk = sg; blk < num_32blk; blk += COK_NSG) {
        int i = blk << 5;            // blk * 32

        // q4_0: exactly one scale per 32-element block, no min term.
        half scale = scale_ptr[blk * m];

        for (int l = 0; l < 32; l += 4) {
            int ki = i + l;
            ushort bits = weight_ptr[(ki >> 2) * m];

            B.s0123 = read_imageh(src1,     (ki+0) * n_4);
            B.s4567 = read_imageh(src1, 1 + (ki+0) * n_4);
            dq = ((bits & 0x000F) - 8) * scale;
            acc += B * dq;

            B.s0123 = read_imageh(src1,     (ki+1) * n_4);
            B.s4567 = read_imageh(src1, 1 + (ki+1) * n_4);
            dq = (((bits & 0x00F0) >> 4) - 8) * scale;
            acc += B * dq;

            B.s0123 = read_imageh(src1,     (ki+2) * n_4);
            B.s4567 = read_imageh(src1, 1 + (ki+2) * n_4);
            dq = (((bits & 0x0F00) >> 8) - 8) * scale;
            acc += B * dq;

            B.s0123 = read_imageh(src1,     (ki+3) * n_4);
            B.s4567 = read_imageh(src1, 1 + (ki+3) * n_4);
            dq = (((bits & 0xF000) >> 12) - 8) * scale;
            acc += B * dq;
        }
    }

    // cross-subgroup reduction over the K-split (float for accuracy)
    local float8 reduceLM[COK_SG * (COK_NSG - 1)];
    if (sg > 0) {
        reduceLM[(sg - 1) * COK_SG + lane] = convert_float8(acc);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0) {
        float8 sum = convert_float8(acc);
        for (int s = 0; s < COK_NSG - 1; s++) {
            sum += reduceLM[s * COK_SG + lane];
        }
        int idx = gx;
        if (idx < m*n_no_padding) { dst[idx] = sum.s0; idx += m; }
        if (idx < m*n_no_padding) { dst[idx] = sum.s1; idx += m; }
        if (idx < m*n_no_padding) { dst[idx] = sum.s2; idx += m; }
        if (idx < m*n_no_padding) { dst[idx] = sum.s3; idx += m; }
        if (idx < m*n_no_padding) { dst[idx] = sum.s4; idx += m; }
        if (idx < m*n_no_padding) { dst[idx] = sum.s5; idx += m; }
        if (idx < m*n_no_padding) { dst[idx] = sum.s6; idx += m; }
        if (idx < m*n_no_padding) { dst[idx] = sum.s7; }
    }
}


// 4 output rows per lane, the change that took the q4_K cooperative-K kernel +32.9%.
// The 1-row kernel above loads ONE ushort (2 bytes) per lane per 4 K-values where the
// q4_0 GEMV loads 16, so it is issue bound rather than bandwidth bound: the read is
// already perfectly coalesced (64 lanes cover 128 contiguous bytes), it is just narrow.
// Four adjacent rows are contiguous in the packed layout, so they vector-load as one
// 8-byte read AND share the activation vector B, which quarters the image reads too.
//
// q4_0 is the simpler case: one scale per 32-element block and no min term, so the
// four rows' scales are a single half4 load.
//
// Needs m % 4 == 0; the host checks it (its m % 64 == 0 gate already implies it).
REQD_SUBGROUP_SIZE_64
kernel void kernel_gemm_noshuffle_q4_0_f32_cok_r4(
        global const ushort * src0_q,
        global const half   * src0_d,
        __read_only image1d_buffer_t src1,
        global float * dst,
        ulong offsetd,                      // dst byte offset
        int m,
        int n,
        int k,
        int n_no_padding
) {
    dst = (global float *)((global char *)dst + offsetd);

    int n_4  = n >> 2;
    int gx   = get_global_id(0);     // 4-row group
    int sg   = get_local_id(1);
    int lane = get_local_id(0);

    int row0 = gx << 2;              // first of this lane's 4 rows
    int num_32blk = k / 32;

    half8 acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    half8 B;

    for (int blk = sg; blk < num_32blk; blk += COK_NSG) {
        int i = blk << 5;

        half4 scale = vload4(0, src0_d + row0 + blk * m);

        for (int l = 0; l < 32; l += 4) {
            int ki = i + l;
            ushort4 bits = vload4(0, src0_q + row0 + (ki >> 2) * m);

            B.s0123 = read_imageh(src1,     (ki+0) * n_4);
            B.s4567 = read_imageh(src1, 1 + (ki+0) * n_4);
            acc0 += B * (half)((( bits.s0        & 0x000F) - 8) * scale.s0);
            acc1 += B * (half)((( bits.s1        & 0x000F) - 8) * scale.s1);
            acc2 += B * (half)((( bits.s2        & 0x000F) - 8) * scale.s2);
            acc3 += B * (half)((( bits.s3        & 0x000F) - 8) * scale.s3);

            B.s0123 = read_imageh(src1,     (ki+1) * n_4);
            B.s4567 = read_imageh(src1, 1 + (ki+1) * n_4);
            acc0 += B * (half)(((((bits.s0 & 0x00F0) >> 4)) - 8) * scale.s0);
            acc1 += B * (half)(((((bits.s1 & 0x00F0) >> 4)) - 8) * scale.s1);
            acc2 += B * (half)(((((bits.s2 & 0x00F0) >> 4)) - 8) * scale.s2);
            acc3 += B * (half)(((((bits.s3 & 0x00F0) >> 4)) - 8) * scale.s3);

            B.s0123 = read_imageh(src1,     (ki+2) * n_4);
            B.s4567 = read_imageh(src1, 1 + (ki+2) * n_4);
            acc0 += B * (half)(((((bits.s0 & 0x0F00) >> 8)) - 8) * scale.s0);
            acc1 += B * (half)(((((bits.s1 & 0x0F00) >> 8)) - 8) * scale.s1);
            acc2 += B * (half)(((((bits.s2 & 0x0F00) >> 8)) - 8) * scale.s2);
            acc3 += B * (half)(((((bits.s3 & 0x0F00) >> 8)) - 8) * scale.s3);

            B.s0123 = read_imageh(src1,     (ki+3) * n_4);
            B.s4567 = read_imageh(src1, 1 + (ki+3) * n_4);
            acc0 += B * (half)(((((bits.s0 & 0xF000) >> 12)) - 8) * scale.s0);
            acc1 += B * (half)(((((bits.s1 & 0xF000) >> 12)) - 8) * scale.s1);
            acc2 += B * (half)(((((bits.s2 & 0xF000) >> 12)) - 8) * scale.s2);
            acc3 += B * (half)(((((bits.s3 & 0xF000) >> 12)) - 8) * scale.s3);
        }
    }

    // Cross-subgroup reduction over the K-split, one row at a time so the __local
    // buffer stays the size the 1-row kernel uses. Four barriers instead of one.
    local float8 reduceLM[COK_SG * (COK_NSG - 1)];
    float8 out[4];
    for (int r = 0; r < 4; r++) {
        half8 acc = (r == 0) ? acc0 : (r == 1) ? acc1 : (r == 2) ? acc2 : acc3;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg > 0) {
            reduceLM[(sg - 1) * COK_SG + lane] = convert_float8(acc);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float8 sum = convert_float8(acc);
            for (int s = 0; s < COK_NSG - 1; s++) {
                sum += reduceLM[s * COK_SG + lane];
            }
            out[r] = sum;
        }
    }

    if (sg == 0) {
        // dst is [token, feature]: four adjacent rows are contiguous, one vstore4.
        int idx = row0;
        if (idx < m*n_no_padding) { vstore4((float4)(out[0].s0, out[1].s0, out[2].s0, out[3].s0), 0, dst + idx); idx += m; }
        if (idx < m*n_no_padding) { vstore4((float4)(out[0].s1, out[1].s1, out[2].s1, out[3].s1), 0, dst + idx); idx += m; }
        if (idx < m*n_no_padding) { vstore4((float4)(out[0].s2, out[1].s2, out[2].s2, out[3].s2), 0, dst + idx); idx += m; }
        if (idx < m*n_no_padding) { vstore4((float4)(out[0].s3, out[1].s3, out[2].s3, out[3].s3), 0, dst + idx); idx += m; }
        if (idx < m*n_no_padding) { vstore4((float4)(out[0].s4, out[1].s4, out[2].s4, out[3].s4), 0, dst + idx); idx += m; }
        if (idx < m*n_no_padding) { vstore4((float4)(out[0].s5, out[1].s5, out[2].s5, out[3].s5), 0, dst + idx); idx += m; }
        if (idx < m*n_no_padding) { vstore4((float4)(out[0].s6, out[1].s6, out[2].s6, out[3].s6), 0, dst + idx); idx += m; }
        if (idx < m*n_no_padding) { vstore4((float4)(out[0].s7, out[1].s7, out[2].s7, out[3].s7), 0, dst + idx); }
    }
}

// Cooperative-K r4, with the K split ACROSS workgroups as well as inside one.
//
// The r4 kernel launches ne01/256 workgroups and nothing else: its COK_NSG split is INSIDE a
// workgroup, so a low-M shape cannot fill the device however wide the subgroups get. Measured
// on Adreno X2-90 (16 CUs), test-backend-ops perf, the SAME FFN weight in both orientations --
// identical element counts, only M and K swapped:
//
//     n                    2       4       5       8
//     M=5120  K=17408   624.1   839.2   841.3   848.3 us   (20 workgroups)
//     M=17408 K=5120    486.1   661.5   664.5   675.0 us   (68 workgroups)
//     ratio              1.28x   1.27x   1.27x   1.26x
//
// 20 workgroups on 16 CUs is 1.25 waves: one full wave, then 4 workgroups running while 12 CUs
// idle. The high-M orientation gets 4.25 waves and wastes proportionally less of the tail. The
// ratio is the tail, not the arithmetic -- both read the same 50.1 MB of weights.
//
// This is the same lever the mc3 GEMV needed ("raising nsg cannot help, it buys parallelism
// inside a workgroup; more workgroups is the lever"). Each of the ksplit workgroup-rows owns a
// contiguous slice of the 32-element blocks and writes a per-slice partial;
// kernel_gemv_splitk_reduce_f32 then sums the slices. The partial region for slice s is
// s * (m * n_no_padding), so the reduce runs over ne01 = m * n_no_padding and is reused verbatim.
//
// A slice whose range is empty still writes its zeroed accumulator: the reduce sums every slice
// unconditionally, so a skipped write would leave whatever the scratch buffer held.
REQD_SUBGROUP_SIZE_64
kernel void kernel_gemm_noshuffle_q4_0_f32_cok_r4_splitk(
        global const ushort * src0_q,
        global const half   * src0_d,
        __read_only image1d_buffer_t src1,
        global float * partial,          // [ksplit][n_no_padding][m]
        ulong offsetd,                      // dst byte offset
        int m,
        int n,
        int k,
        int n_no_padding,
        int ksplit
) {
    partial = (global float *)((global char *)partial + offsetd);

    int n_4  = n >> 2;
    int gx   = get_global_id(0);     // 4-row group
    int sg   = get_local_id(1);
    int lane = get_local_id(0);
    int ks   = get_group_id(1);      // which K slice

    int row0 = gx << 2;
    int num_32blk = k / 32;

    // contiguous slice of the 32-element blocks for this workgroup-row
    int chunk = (num_32blk + ksplit - 1) / ksplit;
    int blk_beg = ks * chunk;
    int blk_end = min(blk_beg + chunk, num_32blk);

    half8 acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    half8 B;

    for (int blk = blk_beg + sg; blk < blk_end; blk += COK_NSG) {
        int i = blk << 5;

        half4 scale = vload4(0, src0_d + row0 + blk * m);

        for (int l = 0; l < 32; l += 4) {
            int ki = i + l;
            ushort4 bits = vload4(0, src0_q + row0 + (ki >> 2) * m);

            B.s0123 = read_imageh(src1,     (ki+0) * n_4);
            B.s4567 = read_imageh(src1, 1 + (ki+0) * n_4);
            acc0 += B * (half)((( bits.s0        & 0x000F) - 8) * scale.s0);
            acc1 += B * (half)((( bits.s1        & 0x000F) - 8) * scale.s1);
            acc2 += B * (half)((( bits.s2        & 0x000F) - 8) * scale.s2);
            acc3 += B * (half)((( bits.s3        & 0x000F) - 8) * scale.s3);

            B.s0123 = read_imageh(src1,     (ki+1) * n_4);
            B.s4567 = read_imageh(src1, 1 + (ki+1) * n_4);
            acc0 += B * (half)(((((bits.s0 & 0x00F0) >> 4)) - 8) * scale.s0);
            acc1 += B * (half)(((((bits.s1 & 0x00F0) >> 4)) - 8) * scale.s1);
            acc2 += B * (half)(((((bits.s2 & 0x00F0) >> 4)) - 8) * scale.s2);
            acc3 += B * (half)(((((bits.s3 & 0x00F0) >> 4)) - 8) * scale.s3);

            B.s0123 = read_imageh(src1,     (ki+2) * n_4);
            B.s4567 = read_imageh(src1, 1 + (ki+2) * n_4);
            acc0 += B * (half)(((((bits.s0 & 0x0F00) >> 8)) - 8) * scale.s0);
            acc1 += B * (half)(((((bits.s1 & 0x0F00) >> 8)) - 8) * scale.s1);
            acc2 += B * (half)(((((bits.s2 & 0x0F00) >> 8)) - 8) * scale.s2);
            acc3 += B * (half)(((((bits.s3 & 0x0F00) >> 8)) - 8) * scale.s3);

            B.s0123 = read_imageh(src1,     (ki+3) * n_4);
            B.s4567 = read_imageh(src1, 1 + (ki+3) * n_4);
            acc0 += B * (half)(((((bits.s0 & 0xF000) >> 12)) - 8) * scale.s0);
            acc1 += B * (half)(((((bits.s1 & 0xF000) >> 12)) - 8) * scale.s1);
            acc2 += B * (half)(((((bits.s2 & 0xF000) >> 12)) - 8) * scale.s2);
            acc3 += B * (half)(((((bits.s3 & 0xF000) >> 12)) - 8) * scale.s3);
        }
    }

    local float8 reduceLM[COK_SG * (COK_NSG - 1)];
    float8 out[4];
    for (int r = 0; r < 4; r++) {
        half8 acc = (r == 0) ? acc0 : (r == 1) ? acc1 : (r == 2) ? acc2 : acc3;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg > 0) {
            reduceLM[(sg - 1) * COK_SG + lane] = convert_float8(acc);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float8 sum = convert_float8(acc);
            for (int s = 0; s < COK_NSG - 1; s++) {
                sum += reduceLM[s * COK_SG + lane];
            }
            out[r] = sum;
        }
    }

    if (sg == 0) {
        global float * p = partial + (size_t)ks * (size_t)m * (size_t)n_no_padding;
        int idx = row0;
        if (idx < m*n_no_padding) { vstore4((float4)(out[0].s0, out[1].s0, out[2].s0, out[3].s0), 0, p + idx); idx += m; }
        if (idx < m*n_no_padding) { vstore4((float4)(out[0].s1, out[1].s1, out[2].s1, out[3].s1), 0, p + idx); idx += m; }
        if (idx < m*n_no_padding) { vstore4((float4)(out[0].s2, out[1].s2, out[2].s2, out[3].s2), 0, p + idx); idx += m; }
        if (idx < m*n_no_padding) { vstore4((float4)(out[0].s3, out[1].s3, out[2].s3, out[3].s3), 0, p + idx); idx += m; }
        if (idx < m*n_no_padding) { vstore4((float4)(out[0].s4, out[1].s4, out[2].s4, out[3].s4), 0, p + idx); idx += m; }
        if (idx < m*n_no_padding) { vstore4((float4)(out[0].s5, out[1].s5, out[2].s5, out[3].s5), 0, p + idx); idx += m; }
        if (idx < m*n_no_padding) { vstore4((float4)(out[0].s6, out[1].s6, out[2].s6, out[3].s6), 0, p + idx); idx += m; }
        if (idx < m*n_no_padding) { vstore4((float4)(out[0].s7, out[1].s7, out[2].s7, out[3].s7), 0, p + idx); }
    }
}
