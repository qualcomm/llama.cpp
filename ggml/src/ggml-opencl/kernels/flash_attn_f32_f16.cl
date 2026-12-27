#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#ifdef cl_intel_subgroups
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#else
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#endif

#ifdef cl_qcom_reqd_sub_group_size
#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable
#define REQD_SUBGROUP_SIZE_64 __attribute__((qcom_reqd_sub_group_size("half")))
#else
#define REQD_SUBGROUP_SIZE_64
#endif

// Subgroup width the q1-family kernels stripe the dot/o_acc over and reduce
// across (sub_group_reduce_*). Defaults to the Adreno default sg (64); the host
// overrides it with -D FA_SG=<device sg> on non-Adreno GPUs. REQD_FA_SG pins the
// width on Intel (intel_reqd_sub_group_size), where the WG would otherwise split
// into multiple narrower subgroups and the reduces would cover only part of it.
// Left empty on Adreno: the qcom default sg already equals FA_SG=64 there, and
// the explicit attribute regresses sibling kernels (see the q1_vec note below).
#ifndef FA_SG
#define FA_SG 64
#endif
#ifdef cl_intel_required_subgroup_size
#pragma OPENCL EXTENSION cl_intel_required_subgroup_size : enable
#define REQD_FA_SG __attribute__((intel_reqd_sub_group_size(FA_SG)))
#else
#define REQD_FA_SG
#endif

#ifdef cl_khr_subgroup_shuffle
#pragma OPENCL EXTENSION cl_khr_subgroup_shuffle : enable
#define HAS_SUBGROUP_SHUFFLE 1
#elif defined(cl_qcom_subgroup_shuffle)
#pragma OPENCL EXTENSION cl_qcom_subgroup_shuffle : enable
#define HAS_SUBGROUP_SHUFFLE 1
// Adreno compilers that expose only cl_qcom_subgroup_shuffle do not declare the KHR
// name, so calling it is an implicit declaration and the program fails to build.
// Route it to the qcom builtin.
#define sub_group_shuffle_xor(val, mask) qcom_sub_group_shuffle_xor((val), (mask), CLK_SUB_GROUP_SHUFFLE_WIDTH_WAVE_SIZE_QCOM, 0.0f)
#endif

#define ACC_TYPE float
#define ACC_TYPE4 float4
#define Q_DATA_TYPE4 float4
#define KV_DATA_TYPE4 half4
#define O_DATA_TYPE4 float4
#define MASK_DATA_TYPE half
#define CONVERT_Q_ACC4(x) (x)
#define CONVERT_KV_ACC4(x) convert_float4(x)
#define CONVERT_O_DATA4(x) (x)

// FA_Q_HALF: store the register-resident Q (q_priv) in half instead of float.
// Motivation: the DK=DV=64 non-causal ViT prefill FA is memory/occupancy-bound
// (K/V re-read per query block), and per-thread register footprint caps the
// resident-wave count. Q is a bounded activation, so rounding it to half costs
// negligible accuracy while halving q_priv's register bytes; the dot itself
// still runs in float (q converted back), so the arithmetic is unchanged.
// Default OFF -> byte-identical to the original float path.
#ifdef FA_Q_HALF
#define Q_PRIV_TYPE4      half4
#define Q_PRIV_TO_ACC4(x) convert_float4(x)
#define CONVERT_Q_STORE4(x) convert_half4(x)
#else
#define Q_PRIV_TYPE4      ACC_TYPE4
#define Q_PRIV_TO_ACC4(x) (x)
#define CONVERT_Q_STORE4(x) CONVERT_Q_ACC4(x)
#endif

// FA_O_HALF: store the online-softmax output accumulator o_acc in half. o_acc is
// the LARGEST per-thread register consumer of the tile kernel (SPLIT_DV_VEC
// float4s), so on the occupancy/register-bound ViT prefill FA, halving it frees
// the most registers -> more resident waves. Each online step still computes in
// float (O_LD4 loads to float4, O_ST4 rounds the result back to half), so only
// the STORED accumulator is half; the running rescale keeps values bounded.
// Applies to the tile kernel only; the q1-family decode kernels keep float o_acc.
// Default OFF -> byte-identical to the original float path.
#ifdef FA_O_HALF
#define O_ACC_TYPE4 half4
#define O_LD4(x)    convert_float4(x)
#define O_ST4(x)    convert_half4(x)
#else
#define O_ACC_TYPE4 ACC_TYPE4
#define O_LD4(x)    (x)
#define O_ST4(x)    (x)
#endif

#define DK_VEC (DK/4)
#define DV_VEC (DV/4)
// Subgroups per work-group for the wider-WG ppb4 decode-FA kernel (head-split).
#ifndef FA_PPB_NSG
#define FA_PPB_NSG 4
#endif
// Hoisted to file scope so the kept decode kernels (q1_split, merge) still see
// it when FA_DECODE_ONLY excludes the vec/MQ block that originally defined it.
#ifndef FA_PARTIAL_FLOATS
#define FA_PARTIAL_FLOATS (2 + DV)
#endif
#define Q1_WG_SIZE FA_SG

// Decode (q1) MQ kernels: when DK_VEC <= FA_SG each lane owns exactly one Q
// quartet for the entire KV sweep, so Q lives in registers instead of a
// staging LDS array (drops the array and the entry barrier).
#if (DK/4) <= FA_SG
#define FA_Q1_Q_REG 1
#endif

// The kernels are built with -cl-finite-math-only. On some older Adreno GPUs,
// infinite operand can cause undefined behavior and miscompilation for exp.
// Therefore, a large negative value is used instead.
#define FA_M_INIT (-3.0e38f)

// Drop full unroll at DK>=192 — Adreno compiler host-memory budget.
#if DK >= 192
#define FA_UNROLL
#else
#define FA_UNROLL _Pragma("unroll")
#endif

// N_SPLIT>1 splits DK/DV across threads to cut per-thread register use.
#ifndef N_SPLIT
#define N_SPLIT 1
#endif

#define SPLIT_DK_VEC (DK_VEC / N_SPLIT)
#define SPLIT_DV_VEC (DV_VEC / N_SPLIT)

// FA_UNROLL is switched off wholesale at DK>=192 to keep the Adreno shader
// compiler inside its host-memory budget, but that budget is only at stake for
// the FULL-DK loops (64 or 128 iterations). The split-path loops run
// SPLIT_DK_VEC / SPLIT_DV_VEC iterations -- 4 at DK=256/N_SPLIT=16, 2 at
// DK=512/N_SPLIT=64 -- so unroll those even at large DK.
#if (SPLIT_DK_VEC <= 8) && (SPLIT_DV_VEC <= 8)
#define FA_SPLIT_UNROLL _Pragma("unroll")
#else
#define FA_SPLIT_UNROLL FA_UNROLL
#endif

#if N_SPLIT > 1
#define WG_SIZE (BLOCK_M * N_SPLIT)
#else
#define WG_SIZE (BLOCK_M)
#endif

inline float get_alibi_slope(
    const float max_bias, const uint h, const uint n_head_log2, const float m0, const float m1
) {
    if (max_bias <= 0.0f) {
        return 1.0f;
    }
    const float base = h < n_head_log2 ? m0 : m1;
    const int   exph = h < n_head_log2 ? h + 1 : 2*(h - n_head_log2) + 1;

    return pow(base, exph);
}

// A masked KV row can hold a stale inf or nan, and 0 * inf is nan: read such V values as zero.
inline half4 fa_load_v4(const global half4 * v) {
    const ushort4 h = *(const global ushort4 *) v;
    return as_half4(select(h, (ushort4)(0), (h & (ushort4)(0x7c00)) == (ushort4)(0x7c00)));
}

inline half fa_load_v(const global half * v) {
    const ushort h = *(const global ushort *) v;
    return (h & 0x7c00) == 0x7c00 ? (half) 0.0f : as_half(h);
}

// One kernel per program: 1 tile, 2 q1, 3 q1_vec, 4 q1_split, 5 merge, 6 q1_lmem, 7 lmem tile
#ifdef GGML_CL_ONLY
#if GGML_CL_ONLY == 1
#define FA_PREFILL_ONLY
#else
#define FA_DECODE_ONLY
#endif
#endif

// FA_DECODE_ONLY: built for DK=512 (Gemma-4 global layers) where compiling the
// full program OOMs the Adreno shader compiler (CL_OUT_OF_HOST_MEMORY). The
// decode-only build keeps just q1 + q1_split + merge; the heavy BM-tile prefill
// kernel and all vec/MQ variants are excluded so the program fits the compiler.
#if !defined(FA_DECODE_ONLY) && !defined(FA_MQ_ONLY)
#ifndef FA_TILE_NAME
#define FA_TILE_NAME flash_attn_f32_f16
#endif
#if N_SPLIT > 1
REQD_FA_SG // the split lanes of a query reduce within one subgroup
#endif
__kernel void FA_TILE_NAME(
    const global void * q_void, ulong q_offset,
#ifdef FA_K_IMG
    // K bound as a read-only image1d_buffer_t (CL_RGBA / CL_HALF_FLOAT, 8 B/pixel
    // = 1 half4) → reads go through the Adreno texture cache, a separate BW lane
    // that survives the per-query-block K re-reads. k_offset is baked into the
    // sub-buffer the image views, so the second slot is an unused placeholder
    // kept only so the host arg layout matches the non-image tile.
    __read_only image1d_buffer_t k_img, ulong k_offset_unused,
#else
    const global void * k_void, ulong k_offset,
#endif
    const global void * v_void, ulong v_offset,
    global void * o_void, ulong o_offset,
    const float scale,
    const int n_q,
    const int n_kv,
    const int is_causal,
    const int n_head,
    const ulong q_nb1, const ulong q_nb2, const ulong q_nb3,
    const ulong k_nb1, const ulong k_nb2, const ulong k_nb3,
    const ulong v_nb1, const ulong v_nb2, const ulong v_nb3,
    const ulong o_nb1, const ulong o_nb2, const ulong o_nb3,
    const float max_bias,
    const float m0,
    const float m1,
    const int n_head_log2,
    const float logit_softcap,
    const int n_head_kv,
    const global void* mask_void,
    const ulong mask_offset,
    const ulong mask_nb1,
    const ulong mask_nb2,
    const ulong mask_nb3,
    const int mask_ne2,
    const int mask_ne3,
    const global void* sinks_void,
    const ulong sinks_offset,
    const global void * k_pad_void,
    const global void * v_pad_void,
    const global void * mask_pad_void,
    const global char * blk,
    const int n_kv_blocks,
    const ulong mask_pad_nb1,
    const ulong mask_pad_nb2,
    const ulong mask_pad_nb3
#ifdef FA_TILE_KSPLIT
    // Flash-decoding over the tile. The tile shares one K/V tile in LDS across
    // BLOCK_M query rows, which is exactly what the per-row q1_split path does
    // not do, but its only parallelism is over query blocks -- at n_q=2 that is
    // one work-group walking the whole cache. Split the KV range across
    // work-groups as well and reduce with the existing flash_attn_f32_merge, so
    // rows keep sharing the K/V read and positions run in parallel.
    //
    // Partial record layout is the one the FD path already uses:
    // [m, l, o_acc(DV)] per (batch, head, q_row, split), unnormalised, with
    // sinks left to the merge.
    ,
    global float * partial_void,
    const int n_splits,
    const int kv_per_split
#endif
) {
    const int tid = get_local_id(0);
    const int block_q_idx = get_group_id(0);
    const int head_batch_idx = get_global_id(1);
#ifdef FA_TILE_KSPLIT
    const int kv_split_idx = get_global_id(2);
    // kv_per_split is a multiple of BLOCK_N (enforced host-side), so a split
    // boundary never lands inside a KV tile and the blk/kv_pad indexing below
    // stays exactly as it is in the unsplit tile.
    const int kv_start = kv_split_idx * kv_per_split;
    const int kv_end   = min(kv_start + kv_per_split, n_kv);
#endif

#if N_SPLIT > 1
    const int q_lane    = tid / N_SPLIT;
    const int split_idx = tid % N_SPLIT;
#else
    const int q_lane    = tid;
    const int split_idx = 0;
#endif

    const int my_query_row = block_q_idx * BLOCK_M + q_lane;
    const int query_valid = my_query_row < n_q;

    const int batch_idx = head_batch_idx / n_head;
    const int head_idx = head_batch_idx % n_head;

    const int gqa_ratio = n_head / n_head_kv;
    const int head_kv_idx = head_idx / gqa_ratio;
    const int mask_head_idx = mask_void != NULL ? head_idx % mask_ne2 : 0;
    const int mask_batch_idx = mask_void != NULL ? batch_idx % mask_ne3 : 0;

    const global char* q_base = (const global char*)q_void + q_offset;
#ifndef FA_K_IMG
    const global char* k_base = (const global char*)k_void + k_offset;
#endif
    const global char* v_base = (const global char*)v_void + v_offset;
    global char* o_base = (global char*)o_void + o_offset;

    const global char* mask_base = NULL;
    if (mask_void != NULL) {
        mask_base = (const global char*)mask_void + mask_offset + mask_batch_idx * mask_nb3 + mask_head_idx * mask_nb2;
    }
    const global char* mask_pad_base = NULL;
    if (mask_pad_void != NULL) {
        mask_pad_base = (const global char*)mask_pad_void + mask_batch_idx * mask_pad_nb3 + mask_head_idx * mask_pad_nb2;
    }
    const global char* blk_base = NULL;
    if (blk != NULL) {
        const int n_q_blocks = (n_q + BLOCK_M - 1) / BLOCK_M;
        blk_base = blk + (((mask_batch_idx * mask_ne2) + mask_head_idx) * n_q_blocks + block_q_idx) * n_kv_blocks;
    }

    Q_PRIV_TYPE4 q_priv[SPLIT_DK_VEC];
    const int dk_off = split_idx * SPLIT_DK_VEC;
    if (query_valid) {
        const ulong q_row_offset = batch_idx * q_nb3 + head_idx * q_nb2 + my_query_row * q_nb1;
        const global Q_DATA_TYPE4* q_ptr = (const global Q_DATA_TYPE4*)(q_base + q_row_offset);
        FA_UNROLL
        for (int i = 0; i < SPLIT_DK_VEC; ++i) {
            q_priv[i] = CONVERT_Q_STORE4(q_ptr[dk_off + i]);
        }
    } else {
        FA_UNROLL
        for (int i = 0; i < SPLIT_DK_VEC; ++i) {
            q_priv[i] = (Q_PRIV_TYPE4)(0.0f);
        }
    }

    O_ACC_TYPE4 o_acc[SPLIT_DV_VEC];
    FA_UNROLL
    for (int i = 0; i < SPLIT_DV_VEC; ++i) {
        o_acc[i] = (O_ACC_TYPE4)(0.0f);
    }

    ACC_TYPE m_i = FA_M_INIT;
    ACC_TYPE l_i = 0.0f;

    float slope = get_alibi_slope(max_bias, head_idx, n_head_log2, m0, m1);

#ifdef FA_K_LDS_T
    // K tile transposed: [dk vec][kv row] instead of [kv row][dk vec].
    //
    // The QK loop walks 2 or 4 KV rows at a time against the same dk element. Row-major
    // those are DK_VEC half4s apart, so each is its own 64-bit local read. Transposed they
    // are adjacent, so a pair is one 128-bit read -- half the LDS issues for the same bytes,
    // no extra registers, arithmetic untouched.
    //
    // This kernel looked like it should be FMA-bound (a half4 mad does ~4 ALU ops per LDS
    // read, unlike the 1:1 of the dp4a loop), but it is NOT: a wrong-math probe that kept
    // every FMA and removed the LDS reads ran it 38.6% faster (18.92 -> 11.62 ms/op).
    // Explicitly 16-byte aligned: FA_LK_PAIR below reads two adjacent half4 as one float4,
    // and the element type only obliges the compiler to align this array to 8. The indices
    // are even so the offset is a multiple of 16, but the base has to be too, and relying
    // on the compiler to over-align it is relying on luck.
    __local KV_DATA_TYPE4 l_k[DK_VEC][BLOCK_N] __attribute__((aligned(16)));
#define FA_LK(ROW, C) l_k[C][ROW]
    // Two adjacent KV rows as one 128-bit local read (half4 pair == 16 B). j is even and
    // BLOCK_N is even, so &l_k[c][j] is 16 B past a 16 B-aligned base.
#define FA_LK_PAIR(C, J) as_half8(*(__local const float4 *)(&l_k[C][J]))
#else
    __local KV_DATA_TYPE4 l_k[BLOCK_N][DK_VEC];
#define FA_LK(ROW, C) l_k[ROW][C]
#endif
#ifdef FA_V_LDS_T
    // Mirror of FA_K_LDS_T above, for the PV accumulate. The online softmax update walks
    // 2 (split path) or 4 (N_SPLIT==1 path) KV rows against the same dv element; row-major
    // those are DV_VEC half4s apart, i.e. one 64-bit local read each. Transposed they are
    // adjacent, so a row pair is a single 128-bit read. Post-K-transpose the PV loop issued
    // more narrow local reads per KV-row group than the QK loop, so this closes that side.
    // Same alignment note as l_k: FA_LV_PAIR reads two adjacent half4 as one float4.
    __local KV_DATA_TYPE4 l_v[DV_VEC][BLOCK_N] __attribute__((aligned(16)));
#define FA_LV(ROW, C) l_v[C][ROW]
    // Two adjacent KV rows as one 128-bit local read (j is even, BLOCK_N is even).
#define FA_LV_PAIR(C, J) as_half8(*(__local const float4 *)(&l_v[C][J]))
#else
    __local KV_DATA_TYPE4 l_v[BLOCK_N][DV_VEC];
#define FA_LV(ROW, C) l_v[ROW][C]
#endif

#if N_SPLIT > 1 && !defined(HAS_SUBGROUP_SHUFFLE)
    __local ACC_TYPE local_partial[BLOCK_N][WG_SIZE];
    __local ACC_TYPE local_p[BLOCK_M][BLOCK_N];
    __local ACC_TYPE local_softmax_scale[BLOCK_M];
    __local ACC_TYPE local_l_inv[BLOCK_M];
#endif

#ifdef FA_TILE_KSPLIT
    // Record base for this (batch, head, query row, split). Computed before the
    // empty-split bail so that bail can leave the sentinel the merge expects.
    // Clamp the row used for the index: the last query block is padded to
    // BLOCK_M, and those lanes must not form a pointer outside the partial
    // buffer even though every write below is guarded by query_valid.
    const int fa_rec_row = query_valid ? my_query_row : 0;
    const ulong fa_rec_stride = (ulong) FA_PARTIAL_FLOATS;
    global float * fa_rec = partial_void +
        ((((ulong) batch_idx * n_head + head_idx) * n_q + fa_rec_row) * n_splits + kv_split_idx)
        * fa_rec_stride;

    // kv_start >= kv_end is uniform across the work-group, so every work-item
    // returns together and no barrier is left half-reached.
    if (kv_start >= kv_end) {
        if (query_valid && split_idx == 0) {
            fa_rec[0] = FA_M_INIT;
            fa_rec[1] = 0.0f;
        }
        return;
    }

    for (int k_start = kv_start; k_start < kv_end; k_start += BLOCK_N) {
#else
    for (int k_start = 0; k_start < n_kv; k_start += BLOCK_N) {
#endif
        char blk_cur = 1;
        if (blk_base != NULL) {
            blk_cur = blk_base[k_start / BLOCK_N];
            if (blk_cur == 0) continue;
        }

        const int use_kv_pad = k_pad_void != NULL && k_start + BLOCK_N > n_kv;
        const int k_tile_start = use_kv_pad ? 0 : k_start;
        const ulong k_tile_nb2 = use_kv_pad ? (ulong) BLOCK_N * k_nb1 : k_nb2;
        const ulong k_tile_nb3 = use_kv_pad ? (ulong) n_head_kv * k_tile_nb2 : k_nb3;
        const ulong v_tile_nb2 = use_kv_pad ? (ulong) BLOCK_N * v_nb1 : v_nb2;
        const ulong v_tile_nb3 = use_kv_pad ? (ulong) n_head_kv * v_tile_nb2 : v_nb3;
#ifdef FA_K_IMG
        // K via texture cache for the bulk (aligned) tiles; the ragged last
        // tile (use_kv_pad) still reads the f32-strided pad buffer from global.
        const global char* k_tile_base = use_kv_pad ? (const global char*) k_pad_void : (const global char*) 0;
        const int k_pitch_px_row   = (int)(k_nb1 >> 3);
        const int k_pitch_px_head  = (int)(k_nb2 >> 3);
        const int k_pitch_px_batch = (int)(k_nb3 >> 3);
#else
        const global char* k_tile_base = use_kv_pad ? (const global char*) k_pad_void : k_base;
#endif
        const global char* v_tile_base = use_kv_pad ? (const global char*) v_pad_void : v_base;

        for (int i = tid; i < BLOCK_N * DK_VEC; i += WG_SIZE) {
            const int row = i / DK_VEC;
            const int col = i % DK_VEC;
            const int k_row_idx = k_tile_start + row;
            if (use_kv_pad || k_row_idx < n_kv) {
#ifdef FA_K_IMG
                if (use_kv_pad) {
                    const ulong k_row_offset = batch_idx * k_tile_nb3 + head_kv_idx * k_tile_nb2 + k_row_idx * k_nb1;
                    FA_LK(row, col) = ((__global KV_DATA_TYPE4*)(k_tile_base + k_row_offset))[col];
                } else {
                    const int k_row_px = batch_idx * k_pitch_px_batch + head_kv_idx * k_pitch_px_head + k_row_idx * k_pitch_px_row;
                    FA_LK(row, col) = read_imageh(k_img, k_row_px + col);
                }
#else
                const ulong k_row_offset = batch_idx * k_tile_nb3 + head_kv_idx * k_tile_nb2 + k_row_idx * k_nb1;
                FA_LK(row, col) = ((__global KV_DATA_TYPE4*)(k_tile_base + k_row_offset))[col];
#endif
            } else {
                FA_LK(row, col) = (KV_DATA_TYPE4)(0.0h);
            }
        }
        for (int i = tid; i < BLOCK_N * DV_VEC; i += WG_SIZE) {
            const int row = i / DV_VEC;
            const int col = i % DV_VEC;
            const int v_row_idx = k_tile_start + row;
            if (use_kv_pad || v_row_idx < n_kv) {
                const ulong v_row_offset = batch_idx * v_tile_nb3 + head_kv_idx * v_tile_nb2 + v_row_idx * v_nb1;
                FA_LV(row, col) = fa_load_v4((const __global half4*)(v_tile_base + v_row_offset) + col);
            } else {
                FA_LV(row, col) = (KV_DATA_TYPE4)(0.0h);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

#if N_SPLIT > 1 && defined(HAS_SUBGROUP_SHUFFLE)
        {
            const int dv_off = split_idx * SPLIT_DV_VEC;
            for (int j = 0; j < BLOCK_N; j += 2) {
                const int k_row0 = k_start + j;
                const int k_row1 = k_start + j + 1;

                // Accumulate the DK slice in a float4 and fold it down once per KV
                // row, instead of a multiply plus a 4-add horizontal chain on every
                // DK step. Same FMA count, but the adds become part of the mad and
                // the horizontal reduction is paid SPLIT_DK_VEC times less often --
                // the N_SPLIT==1 sibling below has always been written this way.
                // Association order changes, so this is not bit-identical to the
                // previous split path; accuracy is unaffected (both sum SPLIT_DK_VEC
                // products in float).
                ACC_TYPE4 acc0 = (ACC_TYPE4)(0.0f);
                ACC_TYPE4 acc1 = (ACC_TYPE4)(0.0f);
                FA_SPLIT_UNROLL
                for (int k = 0; k < SPLIT_DK_VEC; k++) {
                    const ACC_TYPE4 qk = Q_PRIV_TO_ACC4(q_priv[k]);
#if defined(FA16_PROBE_NO_LDS)
                    // WRONG MATH, diagnostic: keep every FMA but read one K value from a
                    // register instead of two distinct __local addresses. If this is much
                    // faster the loop is LDS-issue-bound (as the dp4a QK loop is).
                    const ACC_TYPE4 kprobe = CONVERT_KV_ACC4(FA_LK(j, dk_off));
                    acc0 = mad(qk, kprobe, acc0);
                    acc1 = mad(qk, kprobe, acc1);
#elif defined(FA_K_LDS_T)
                    // 2 KV rows adjacent in the transposed tile: one 128-bit local read.
                    const half8 kk = FA_LK_PAIR(dk_off + k, j);
                    acc0 = mad(qk, CONVERT_KV_ACC4(kk.lo), acc0);
                    acc1 = mad(qk, CONVERT_KV_ACC4(kk.hi), acc1);
#else
                    acc0 = mad(qk, CONVERT_KV_ACC4(l_k[j  ][dk_off + k]), acc0);
                    acc1 = mad(qk, CONVERT_KV_ACC4(l_k[j+1][dk_off + k]), acc1);
#endif
                }
                ACC_TYPE partial0 = (acc0.s0 + acc0.s1) + (acc0.s2 + acc0.s3);
                ACC_TYPE partial1 = (acc1.s0 + acc1.s1) + (acc1.s2 + acc1.s3);

                FA_UNROLL
                for (int step = 1; step < N_SPLIT; step <<= 1) {
                    partial0 += sub_group_shuffle_xor(partial0, step);
                    partial1 += sub_group_shuffle_xor(partial1, step);
                }

                ACC_TYPE score0 = partial0 * scale;
                ACC_TYPE score1 = partial1 * scale;
                if (logit_softcap > 0.0f) {
                    score0 = logit_softcap * tanh(score0 / logit_softcap);
                    score1 = logit_softcap * tanh(score1 / logit_softcap);
                }

                if (!query_valid) { score0 = FA_M_INIT; score1 = FA_M_INIT; }
                if (is_causal) {
                    if (k_row0 > (n_kv - n_q + my_query_row)) score0 = FA_M_INIT;
                    if (k_row1 > (n_kv - n_q + my_query_row)) score1 = FA_M_INIT;
                }
                if (k_row0 >= n_kv) score0 = FA_M_INIT;
                if (k_row1 >= n_kv) score1 = FA_M_INIT;

                if (query_valid && mask_base != NULL && blk_cur != 2) {
                    if (use_kv_pad && mask_pad_base != NULL) {
                        const global MASK_DATA_TYPE* mask_ptr =
                            (const global MASK_DATA_TYPE*)(mask_pad_base + my_query_row * mask_pad_nb1);
                        score0 += slope * (ACC_TYPE)mask_ptr[j];
                        score1 += slope * (ACC_TYPE)mask_ptr[j + 1];
                    } else {
                        const global MASK_DATA_TYPE* mask_ptr =
                            (const global MASK_DATA_TYPE*)(mask_base + my_query_row * mask_nb1);
                        if (k_row0 < n_kv) score0 += slope * (ACC_TYPE)mask_ptr[k_row0];
                        if (k_row1 < n_kv) score1 += slope * (ACC_TYPE)mask_ptr[k_row1];
                    }
                }


                const ACC_TYPE m_new = max(m_i, max(score0, score1));
                // Whole tile masked (m_new == FA_M_INIT): force the exp() args
                // far negative so the tile contributes 0, not exp(0)=1.
                const ACC_TYPE m_exp = (m_new == FA_M_INIT) ? 0.0f : m_new;
                const ACC_TYPE sp    = native_exp(m_i - m_exp);
                const ACC_TYPE p0    = native_exp(score0 - m_exp);
                const ACC_TYPE p1    = native_exp(score1 - m_exp);

                // Nested mad, matching the N_SPLIT==1 path below: the sum is
                // left-associated either way, so this is bit-identical to the
                // multiply-and-add form it replaces, with a third of the ALU ops.
                FA_SPLIT_UNROLL
                for (int i = 0; i < SPLIT_DV_VEC; ++i) {
#ifdef FA_V_LDS_T
                    // Rows j and j+1 are adjacent in the transposed tile: one 128-bit
                    // local read replaces two 64-bit ones. Same nesting order as below,
                    // so the sum stays left-associated and the result bit-identical.
                    const half8 vv = FA_LV_PAIR(dv_off + i, j);
                    o_acc[i] = O_ST4(mad(p1, CONVERT_KV_ACC4(vv.hi),
                                     mad(p0, CONVERT_KV_ACC4(vv.lo),
                                         O_LD4(o_acc[i]) * sp)));
#else
                    o_acc[i] = O_ST4(mad(p1, CONVERT_KV_ACC4(l_v[j+1][dv_off + i]),
                                     mad(p0, CONVERT_KV_ACC4(l_v[j  ][dv_off + i]),
                                         O_LD4(o_acc[i]) * sp)));
#endif
                }
                l_i = l_i * sp + p0 + p1;
                m_i = m_new;
            }
        }
#elif N_SPLIT > 1
        // N_SPLIT>1 fallback (no shuffle): 3-phase local-memory reduction.
        // Phase 1 — partial dots for all BLOCK_N tokens.
        for (int j = 0; j < BLOCK_N; ++j) {
            ACC_TYPE4 dot_acc = (ACC_TYPE4)(0.0f);
            FA_UNROLL
            for (int k = 0; k < SPLIT_DK_VEC; k++) {
#ifdef FA16_PROBE_NO_LDS
                dot_acc = mad(Q_PRIV_TO_ACC4(q_priv[k]), CONVERT_KV_ACC4(FA_LK(j, dk_off)), dot_acc);
#else
                dot_acc = mad(Q_PRIV_TO_ACC4(q_priv[k]), CONVERT_KV_ACC4(FA_LK(j, dk_off + k)), dot_acc);
#endif
            }
            local_partial[j][tid] =
                dot_acc.s0 + dot_acc.s1 + dot_acc.s2 + dot_acc.s3;
        }
        barrier(CLK_LOCAL_MEM_FENCE);  // 1 barrier: partial dots visible

        // Phase 2 — split_idx==0 reduces partial sums and computes block softmax.
        if (split_idx == 0) {
            if (query_valid) {
                ACC_TYPE m_new = m_i;
                for (int j = 0; j < BLOCK_N; ++j) {
                    const int k_row = k_start + j;
                    ACC_TYPE score = 0.0f;
                    FA_UNROLL
                    for (int s = 0; s < N_SPLIT; s++) {
                        score += local_partial[j][q_lane * N_SPLIT + s];
                    }
                    score *= scale;
                    if (logit_softcap > 0.0f) {
                        score = logit_softcap * tanh(score / logit_softcap);
                    }

                    if (is_causal && k_row > (n_kv - n_q + my_query_row)) score = FA_M_INIT;
                    if (k_row >= n_kv) score = FA_M_INIT;

                    if (mask_base != NULL && blk_cur != 2) {
                        if (use_kv_pad && mask_pad_base != NULL) {
                            const global MASK_DATA_TYPE* mask_ptr =
                                (const global MASK_DATA_TYPE*)(mask_pad_base + my_query_row * mask_pad_nb1);
                            score += slope * (ACC_TYPE)mask_ptr[j];
                        } else {
                            const global MASK_DATA_TYPE* mask_ptr =
                                (const global MASK_DATA_TYPE*)(mask_base + my_query_row * mask_nb1);
                            if (k_row < n_kv) score += slope * (ACC_TYPE)mask_ptr[k_row];
                        }
                    }


                    m_new = max(m_new, score);
                    local_p[q_lane][j] = score;
                }

                const ACC_TYPE m_exp = (m_new == FA_M_INIT) ? 0.0f : m_new;
                const ACC_TYPE sp = native_exp(m_i - m_exp);
                ACC_TYPE l_new = l_i * sp;
                for (int j = 0; j < BLOCK_N; ++j) {
                    const ACC_TYPE p = native_exp(local_p[q_lane][j] - m_exp);
                    local_p[q_lane][j] = p;
                    l_new += p;
                }
                local_softmax_scale[q_lane] = sp;
                l_i = l_new;
                m_i = m_new;
            } else {
                local_softmax_scale[q_lane] = 1.0f;
                for (int j = 0; j < BLOCK_N; ++j) local_p[q_lane][j] = 0.0f;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Phase 3 — V accumulate using broadcast probabilities.
        {
            const ACC_TYPE sp_block = local_softmax_scale[q_lane];
            const int dv_off = split_idx * SPLIT_DV_VEC;
            FA_UNROLL
            for (int i = 0; i < SPLIT_DV_VEC; ++i) {
                o_acc[i] = O_ST4(O_LD4(o_acc[i]) * sp_block);
            }
            for (int j = 0; j < BLOCK_N; ++j) {
                const ACC_TYPE p = local_p[q_lane][j];
                FA_UNROLL
                for (int i = 0; i < SPLIT_DV_VEC; ++i) {
                    o_acc[i] = O_ST4(mad(p, CONVERT_KV_ACC4(FA_LV(j, dv_off + i)), O_LD4(o_acc[i])));
                }
            }
        }
#else
        // N_SPLIT==1: j+=4 unroll. Requires BLOCK_N % 4 == 0.
        if (query_valid) {
            for (int j = 0; j < BLOCK_N; j += 4) {
                const int k_row0 = k_start + j;
                const int k_row1 = k_start + j + 1;
                const int k_row2 = k_start + j + 2;
                const int k_row3 = k_start + j + 3;

                ACC_TYPE4 dot_acc0 = (ACC_TYPE4)(0.0f);
                ACC_TYPE4 dot_acc1 = (ACC_TYPE4)(0.0f);
                ACC_TYPE4 dot_acc2 = (ACC_TYPE4)(0.0f);
                ACC_TYPE4 dot_acc3 = (ACC_TYPE4)(0.0f);
                FA_UNROLL
                for (int k = 0; k < DK_VEC; k++) {
                    const ACC_TYPE4 qk = Q_PRIV_TO_ACC4(q_priv[k]);
#if defined(FA16_PROBE_NO_LDS)
                    // WRONG MATH, diagnostic: same FMA count, one register instead of four
                    // distinct __local reads.
                    const ACC_TYPE4 kprobe = CONVERT_KV_ACC4(FA_LK(j, 0));
                    dot_acc0 = mad(qk, kprobe, dot_acc0);
                    dot_acc1 = mad(qk, kprobe, dot_acc1);
                    dot_acc2 = mad(qk, kprobe, dot_acc2);
                    dot_acc3 = mad(qk, kprobe, dot_acc3);
#elif defined(FA_K_LDS_T)
                    // 4 KV rows adjacent in the transposed tile: two 128-bit local reads
                    // instead of four 64-bit ones.
                    const half8 kk01 = FA_LK_PAIR(k, j);
                    const half8 kk23 = FA_LK_PAIR(k, j + 2);
                    dot_acc0 = mad(qk, CONVERT_KV_ACC4(kk01.lo), dot_acc0);
                    dot_acc1 = mad(qk, CONVERT_KV_ACC4(kk01.hi), dot_acc1);
                    dot_acc2 = mad(qk, CONVERT_KV_ACC4(kk23.lo), dot_acc2);
                    dot_acc3 = mad(qk, CONVERT_KV_ACC4(kk23.hi), dot_acc3);
#else
                    dot_acc0 = mad(qk, CONVERT_KV_ACC4(l_k[j][k]),   dot_acc0);
                    dot_acc1 = mad(qk, CONVERT_KV_ACC4(l_k[j+1][k]), dot_acc1);
                    dot_acc2 = mad(qk, CONVERT_KV_ACC4(l_k[j+2][k]), dot_acc2);
                    dot_acc3 = mad(qk, CONVERT_KV_ACC4(l_k[j+3][k]), dot_acc3);
#endif
                }
                ACC_TYPE s0 = (dot_acc0.s0 + dot_acc0.s1 + dot_acc0.s2 + dot_acc0.s3) * scale;
                ACC_TYPE s1 = (dot_acc1.s0 + dot_acc1.s1 + dot_acc1.s2 + dot_acc1.s3) * scale;
                ACC_TYPE s2 = (dot_acc2.s0 + dot_acc2.s1 + dot_acc2.s2 + dot_acc2.s3) * scale;
                ACC_TYPE s3 = (dot_acc3.s0 + dot_acc3.s1 + dot_acc3.s2 + dot_acc3.s3) * scale;
                if (logit_softcap > 0.0f) {
                    s0 = logit_softcap * tanh(s0 / logit_softcap);
                    s1 = logit_softcap * tanh(s1 / logit_softcap);
                    s2 = logit_softcap * tanh(s2 / logit_softcap);
                    s3 = logit_softcap * tanh(s3 / logit_softcap);
                }

                if (is_causal) {
                    const int causal_limit = n_kv - n_q + my_query_row;
                    if (k_row0 > causal_limit) s0 = FA_M_INIT;
                    if (k_row1 > causal_limit) s1 = FA_M_INIT;
                    if (k_row2 > causal_limit) s2 = FA_M_INIT;
                    if (k_row3 > causal_limit) s3 = FA_M_INIT;
                }
                if (k_row0 >= n_kv) s0 = FA_M_INIT;
                if (k_row1 >= n_kv) s1 = FA_M_INIT;
                if (k_row2 >= n_kv) s2 = FA_M_INIT;
                if (k_row3 >= n_kv) s3 = FA_M_INIT;

                if (mask_base != NULL && blk_cur != 2) {
                    if (use_kv_pad && mask_pad_base != NULL) {
                        const global MASK_DATA_TYPE* mask_ptr = (const global MASK_DATA_TYPE*)(mask_pad_base + my_query_row * mask_pad_nb1);
                        s0 += slope * (ACC_TYPE)mask_ptr[j];
                        s1 += slope * (ACC_TYPE)mask_ptr[j + 1];
                        s2 += slope * (ACC_TYPE)mask_ptr[j + 2];
                        s3 += slope * (ACC_TYPE)mask_ptr[j + 3];
                    } else {
                        const global MASK_DATA_TYPE* mask_ptr = (const global MASK_DATA_TYPE*)(mask_base + my_query_row * mask_nb1);
                        if (k_row0 < n_kv) s0 += slope * (ACC_TYPE)mask_ptr[k_row0];
                        if (k_row1 < n_kv) s1 += slope * (ACC_TYPE)mask_ptr[k_row1];
                        if (k_row2 < n_kv) s2 += slope * (ACC_TYPE)mask_ptr[k_row2];
                        if (k_row3 < n_kv) s3 += slope * (ACC_TYPE)mask_ptr[k_row3];
                    }
                }


                const ACC_TYPE m_new      = max(m_i, max(max(s0, s1), max(s2, s3)));
                // Whole tile masked (m_new == FA_M_INIT): force the exp() args
                // far negative so the tile contributes 0, not exp(0)=1.
                const ACC_TYPE m_exp      = (m_new == FA_M_INIT) ? 0.0f : m_new;
                const ACC_TYPE scale_prev = native_exp(m_i - m_exp);
                const ACC_TYPE p0         = native_exp(s0 - m_exp);
                const ACC_TYPE p1         = native_exp(s1 - m_exp);
                const ACC_TYPE p2         = native_exp(s2 - m_exp);
                const ACC_TYPE p3         = native_exp(s3 - m_exp);

                FA_UNROLL
                for (int i = 0; i < DV_VEC; ++i) {
#ifdef FA_V_LDS_T
                    // j steps by 4 here, so (j,j+1) and (j+2,j+3) are each one
                    // 128-bit local read: 4 narrow reads collapse to 2 wide ones.
                    const half8 v01 = FA_LV_PAIR(i, j);
                    const half8 v23 = FA_LV_PAIR(i, j + 2);
                    o_acc[i] = O_ST4(mad(p3, CONVERT_KV_ACC4(v23.hi),
                               mad(p2, CONVERT_KV_ACC4(v23.lo),
                               mad(p1, CONVERT_KV_ACC4(v01.hi),
                               mad(p0, CONVERT_KV_ACC4(v01.lo),
                               O_LD4(o_acc[i]) * scale_prev)))));
#else
                    o_acc[i] = O_ST4(mad(p3, CONVERT_KV_ACC4(l_v[j+3][i]),
                               mad(p2, CONVERT_KV_ACC4(l_v[j+2][i]),
                               mad(p1, CONVERT_KV_ACC4(l_v[j+1][i]),
                               mad(p0, CONVERT_KV_ACC4(l_v[j][i]),
                               O_LD4(o_acc[i]) * scale_prev)))));
#endif
                }
                l_i = l_i * scale_prev + p0 + p1 + p2 + p3;
                m_i = m_new;
            }
        }
#endif
        // End of tile: every thread must finish reading l_k/l_v before the
        // next iteration's load overwrites them (WAR hazard on local memory).
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Write output.
#if defined(FA_TILE_KSPLIT)
    // Emit the unnormalised partial; flash_attn_f32_merge combines the splits,
    // applies sinks and divides by l. Nothing here is normalised or sink-adjusted
    // -- doing either per split would double-count once the splits are summed.
    //
    // With N_SPLIT > 1 every DK-split lane carries the same m_i / l_i (they are
    // reduced inside the KV loop), so one lane writes the scalars and each lane
    // writes its own DV slice. The non-shuffle N_SPLIT > 1 path keeps m/l in
    // local memory instead and is not built with FA_TILE_KSPLIT -- the host does
    // not route to it.
    if (query_valid) {
        if (split_idx == 0) {
            fa_rec[0] = (float) m_i;
            fa_rec[1] = (float) l_i;
        }
        global float4 * fa_rec_o = (global float4 *)(fa_rec + 2);
        const int dv_off = split_idx * SPLIT_DV_VEC;
        FA_UNROLL
        for (int i = 0; i < SPLIT_DV_VEC; ++i) {
            fa_rec_o[dv_off + i] = convert_float4(O_LD4(o_acc[i]));
        }
    }
#elif N_SPLIT > 1 && defined(HAS_SUBGROUP_SHUFFLE)
    if (query_valid) {
        ACC_TYPE sinks_sp = 1.0f;
        if (sinks_void != NULL) {
            const global ACC_TYPE* sinks_ptr = (const global ACC_TYPE*)((const global char*)sinks_void + sinks_offset);
            const ACC_TYPE m_sink  = sinks_ptr[head_idx];
            const ACC_TYPE m_final = max(m_i, m_sink);
            sinks_sp = exp(m_i - m_final);
            l_i = l_i * sinks_sp + exp(m_sink - m_final);
            m_i = m_final;
        }
        const ACC_TYPE l_inv = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        const int dv_off = split_idx * SPLIT_DV_VEC;
        const ulong o_row_offset = batch_idx * o_nb3 + my_query_row * o_nb2 + head_idx * o_nb1;
        global O_DATA_TYPE4 *o_row = (global O_DATA_TYPE4 *)(o_base + o_row_offset);
        if (l_inv > 0.0f) {
            FA_UNROLL
            for (int i = 0; i < SPLIT_DV_VEC; ++i) {
                o_row[dv_off + i] = CONVERT_O_DATA4(O_LD4(o_acc[i]) * sinks_sp * l_inv);
            }
        } else {
            FA_UNROLL
            for (int i = 0; i < SPLIT_DV_VEC; ++i) {
                o_row[dv_off + i] = (O_DATA_TYPE4)(0.0f);
            }
        }
    }
#elif N_SPLIT > 1
    if (split_idx == 0) {
        ACC_TYPE sinks_sp = 1.0f;
        if (query_valid && sinks_void != NULL) {
            const global ACC_TYPE* sinks_ptr = (const global ACC_TYPE*)((const global char*)sinks_void + sinks_offset);
            const ACC_TYPE m_sink = sinks_ptr[head_idx];
            const ACC_TYPE m_final = max(m_i, m_sink);
            sinks_sp = exp(m_i - m_final);
            l_i = l_i * sinks_sp + exp(m_sink - m_final);
            m_i = m_final;
        }
        local_softmax_scale[q_lane] = sinks_sp;
        local_l_inv[q_lane] = (query_valid && l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (query_valid) {
        const ACC_TYPE sinks_sp = local_softmax_scale[q_lane];
        const ACC_TYPE l_inv    = local_l_inv[q_lane];
        const int dv_off = split_idx * SPLIT_DV_VEC;
        const ulong o_row_offset = batch_idx * o_nb3 + my_query_row * o_nb2 + head_idx * o_nb1;
        global O_DATA_TYPE4 *o_row = (global O_DATA_TYPE4 *)(o_base + o_row_offset);
        if (l_inv > 0.0f) {
            FA_UNROLL
            for (int i = 0; i < SPLIT_DV_VEC; ++i) {
                o_row[dv_off + i] = CONVERT_O_DATA4(O_LD4(o_acc[i]) * sinks_sp * l_inv);
            }
        } else {
            FA_UNROLL
            for (int i = 0; i < SPLIT_DV_VEC; ++i) {
                o_row[dv_off + i] = (O_DATA_TYPE4)(0.0f);
            }
        }
    }
#else
    if (query_valid) {
        if (sinks_void != NULL) {
            const global ACC_TYPE* sinks_ptr = (const global ACC_TYPE*)((const global char*)sinks_void + sinks_offset);
            const ACC_TYPE m_sink = sinks_ptr[head_idx];
            const ACC_TYPE m_final = max(m_i, m_sink);

            const ACC_TYPE scale_o = exp(m_i - m_final);
            FA_UNROLL
            for (int i = 0; i < DV_VEC; ++i) {
                o_acc[i] = O_ST4(O_LD4(o_acc[i]) * scale_o);
            }

            l_i = l_i * exp(m_i - m_final) + exp(m_sink - m_final);
        }

        const ulong o_row_offset = batch_idx * o_nb3 + my_query_row * o_nb2 + head_idx * o_nb1;
        global O_DATA_TYPE4 *o_row = (global O_DATA_TYPE4 *)(o_base + o_row_offset);
        if (l_i > 0.0f) {
            const ACC_TYPE l_inv = 1.0f / l_i;
            FA_UNROLL
            for (int i = 0; i < DV_VEC; ++i) {
                o_row[i] = CONVERT_O_DATA4(O_LD4(o_acc[i]) * l_inv);
            }
        } else {
            FA_UNROLL
            for (int i = 0; i < DV_VEC; ++i) {
                o_row[i] = (O_DATA_TYPE4)(0.0f);
            }
        }
    }
#endif
}

// Note: REQD_SUBGROUP_SIZE_64 intentionally omitted. Adding it routes the
// X2 driver (and X1, per hp-hamoa) to its slower $fallback kernel variant
// for sibling kernels in the same program — measured -5% on Llama-3.2-3B
// _q1_vec at d=8192. At WG=Q1_WG_SIZE=64 the Adreno default sg=64, so
// sub_group_reduce_max/add and sub_group_barrier produce correct WG-wide
// semantics without the explicit attribute (TBO 2564/2564).
#endif  // !FA_DECODE_ONLY (BM-tile prefill kernel)

// FA_PREFILL_ONLY: the DK=512 prefill program builds ONLY the BM-tile kernel
// above; every decode kernel below is excluded so the tile compiles in its own
// minimal program (the full program OOMs the Adreno compiler at DK=512).
#ifndef FA_PREFILL_ONLY
// FA_VEC_ONLY builds a program holding ONLY flash_attn_f32_f16_q1_vec. It exists
// for DK=512 (Gemma-4 global layers), where the shared decode program has to set
// FA_DECODE_MINIMAL — dropping q1_vec — to keep the Adreno shader compiler under
// its host-memory ceiling. Isolating q1_vec gives those layers the DV-split
// decode kernel back: the fallback q1 holds o_acc[DV_VEC] = 2 KB of private
// array per work item at DV=512 and spills it to DDR.
#if !defined(FA_MQ_ONLY) && !defined(FA_VEC_ONLY) && (!defined(GGML_CL_ONLY) || GGML_CL_ONLY == 2)  // q1 excluded from the MQ-only (g8) and vec-only programs
REQD_FA_SG
__kernel void flash_attn_f32_f16_q1(
    const global void * q_void, ulong q_offset,
    const global void * k_void, ulong k_offset,
    const global void * v_void, ulong v_offset,
    global void * o_void, ulong o_offset,
    const float scale,
    const int n_q,
    const int n_kv,
    const int is_causal,
    const int n_head,
    const ulong q_nb1, const ulong q_nb2, const ulong q_nb3,
    const ulong k_nb1, const ulong k_nb2, const ulong k_nb3,
    const ulong v_nb1, const ulong v_nb2, const ulong v_nb3,
    const ulong o_nb1, const ulong o_nb2, const ulong o_nb3,
    const float max_bias,
    const float m0,
    const float m1,
    const int n_head_log2,
    const float logit_softcap,
    const int n_head_kv,
    const global void* mask_void,
    const ulong mask_offset,
    const ulong mask_nb1,
    const ulong mask_nb2,
    const ulong mask_nb3,
    const int mask_ne2,
    const int mask_ne3,
    const global void* sinks_void,
    const ulong sinks_offset
) {
    const int tid = get_local_id(0);
    const int head_batch_idx = get_global_id(1);

    const int batch_idx = head_batch_idx / n_head;
    const int head_idx = head_batch_idx % n_head;

    const int gqa_ratio = n_head / n_head_kv;
    const int head_kv_idx = head_idx / gqa_ratio;

    const global char* q_base = (const global char*)q_void + q_offset;
#ifndef FA_K_IMG
    const global char* k_base = (const global char*)k_void + k_offset;
#endif
    const global char* v_base = (const global char*)v_void + v_offset;
    global char* o_base = (global char*)o_void + o_offset;

    const global char* mask_base = NULL;
    if (mask_void != NULL) {
        const int mask_head_idx = head_idx % mask_ne2;
        const int mask_batch_idx = batch_idx % mask_ne3;
        mask_base = (const global char*)mask_void + mask_offset + mask_batch_idx * mask_nb3 + mask_head_idx * mask_nb2;
    }

    // Q is uniform across WG threads (n_q=1). Share via local memory to
    // avoid per-thread q_priv[DK_VEC] dynamic-indexed private array that
    // spills to DDR on Adreno.
    __local ACC_TYPE4 q_shared[DK_VEC];
    const ulong q_row_offset = batch_idx * q_nb3 + head_idx * q_nb2;
    const global Q_DATA_TYPE4* q_ptr = (const global Q_DATA_TYPE4*)(q_base + q_row_offset);
    for (int i = tid; i < DK_VEC; i += Q1_WG_SIZE) {
        q_shared[i] = CONVERT_Q_ACC4(q_ptr[i]);
    }
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);

    float slope = get_alibi_slope(max_bias, head_idx, n_head_log2, m0, m1);

    const global ACC_TYPE* sinks_ptr = NULL;
    if (sinks_void != NULL) {
        sinks_ptr = (const global ACC_TYPE*)((const global char*)sinks_void + sinks_offset);
    }

    ACC_TYPE m_i = (sinks_ptr != NULL) ? sinks_ptr[head_idx] : FA_M_INIT;
    for (int k_idx = tid; k_idx < n_kv; k_idx += Q1_WG_SIZE) {
        const ulong k_row_offset = batch_idx * k_nb3 + head_kv_idx * k_nb2 + k_idx * k_nb1;
        const global KV_DATA_TYPE4* k_ptr = (const global KV_DATA_TYPE4*)(k_base + k_row_offset);
        ACC_TYPE4 dot_acc = (ACC_TYPE4)(0.0f);
        FA_UNROLL
        for (int k = 0; k < DK_VEC; k++) {
            dot_acc = mad(q_shared[k], CONVERT_KV_ACC4(k_ptr[k]), dot_acc);
        }
        ACC_TYPE score = (dot_acc.s0 + dot_acc.s1 + dot_acc.s2 + dot_acc.s3) * scale;
        if (logit_softcap > 0.0f) {
            score = logit_softcap * tanh(score / logit_softcap);
        }
        if (mask_base != NULL) {
            const global MASK_DATA_TYPE* mask_ptr = (const global MASK_DATA_TYPE*)(mask_base);
            score += slope * (ACC_TYPE)mask_ptr[k_idx];
        }
        m_i = max(m_i, score);
    }

    const ACC_TYPE m_final = sub_group_reduce_max(m_i);

    ACC_TYPE4 o_acc[DV_VEC];
    FA_UNROLL
    for (int i = 0; i < DV_VEC; ++i) o_acc[i] = (ACC_TYPE4)(0.0f);
    ACC_TYPE l_i = 0.0f;

    for (int k_idx = tid; k_idx < n_kv; k_idx += Q1_WG_SIZE) {
        const ulong k_row_offset = batch_idx * k_nb3 + head_kv_idx * k_nb2 + k_idx * k_nb1;
        const ulong v_row_offset = batch_idx * v_nb3 + head_kv_idx * v_nb2 + k_idx * v_nb1;
        const global KV_DATA_TYPE4* k_ptr = (const global KV_DATA_TYPE4*)(k_base + k_row_offset);
        const global KV_DATA_TYPE4* v_ptr = (const global KV_DATA_TYPE4*)(v_base + v_row_offset);
        ACC_TYPE4 dot_acc = (ACC_TYPE4)(0.0f);
        FA_UNROLL
        for (int k = 0; k < DK_VEC; k++) {
            dot_acc = mad(q_shared[k], CONVERT_KV_ACC4(k_ptr[k]), dot_acc);
        }
        ACC_TYPE score = (dot_acc.s0 + dot_acc.s1 + dot_acc.s2 + dot_acc.s3) * scale;
        if (logit_softcap > 0.0f) {
            score = logit_softcap * tanh(score / logit_softcap);
        }
        if (mask_base != NULL) {
            const global MASK_DATA_TYPE* mask_ptr = (const global MASK_DATA_TYPE*)(mask_base);
            score += slope * (ACC_TYPE)mask_ptr[k_idx];
        }
        const ACC_TYPE p = exp(score - m_final);
        l_i += p;
        FA_UNROLL
        for (int i = 0; i < DV_VEC; i++) {
            o_acc[i] = mad(p, CONVERT_KV_ACC4(fa_load_v4(v_ptr + i)), o_acc[i]);
        }
    }

    __local ACC_TYPE4 local_o_comp[Q1_WG_SIZE];
    const ACC_TYPE l_red = sub_group_reduce_add(l_i);

    const ulong o_row_offset = batch_idx * o_nb3 + head_idx * o_nb1;
    global O_DATA_TYPE4 *o_row = (global O_DATA_TYPE4 *)(o_base + o_row_offset);
    ACC_TYPE l_final = l_red;

    if (sinks_ptr != NULL) {
        l_final += exp(sinks_ptr[head_idx] - m_final);
    }

    if (l_final > 0.0f) {
        const ACC_TYPE l_inv = 1.0f / l_final;
        for (int i = 0; i < DV_VEC; i++) {
            local_o_comp[tid] = o_acc[i];
            sub_group_barrier(CLK_LOCAL_MEM_FENCE);
            FA_UNROLL
            for (int s = Q1_WG_SIZE / 2; s > 0; s >>= 1) {
                if (tid < s) local_o_comp[tid] += local_o_comp[tid + s];
                sub_group_barrier(CLK_LOCAL_MEM_FENCE);
            }
            if (tid == 0) {
                o_row[i] = CONVERT_O_DATA4(local_o_comp[0] * l_inv);
            }
        }
    } else if (tid == 0) {
        FA_UNROLL
        for (int i = 0; i < DV_VEC; ++i) o_row[i] = (O_DATA_TYPE4)(0.0f);
    }
}

// Decode variant for large DV (e.g. Gemma-4 DK=DV=512 global layers).
// Mirrors ggml-metal's kernel_flash_attn_ext_vec design:
//   - WG = VEC_NSG subgroups × 64 lanes. Each subgroup runs the FA-2 online
//     softmax loop independently over its slice of n_kv, then a __local merge
//     combines (m_i, l_i, o_acc) across subgroups. This restores the n_kv
//     parallelism that a single-subgroup vec port loses.
//   - DV is split across the subgroup (each thread owns DV_VEC/64 of o_acc);
//     this kills the o_acc[DV_VEC] private-array spill (~2 KB/thread at DV=512).
//   - DK is split across the subgroup too; partial dots reduce via
//     sub_group_reduce_add — no per-iteration barriers in the inner loop.
//   - Cross-subgroup merge uses __local for sg_m / sg_l / sg_o (~4 KB at
//     NSG=2, DV=512); one subgroup performs the final norm + write.
// REQD_SUBGROUP_SIZE_64 ensures the subgroup width matches what the
// dot/o_acc striding assumes (Adreno X2 miscompiles full-subgroup reduces
// without the explicit attribute; see ssm_scan notes).

#endif  // !FA_MQ_ONLY (q1)
#define VEC_NSG          4
#define VEC_WG_SIZE      (Q1_WG_SIZE * VEC_NSG)
#define Q1V_DV_PER_THREAD ((DV_VEC + Q1_WG_SIZE - 1) / Q1_WG_SIZE)

// FA_DECODE_MINIMAL: the DK=512 (Gemma-4 global-layer) decode program drops the
// q1_vec kernel too — its DV=512 vector arrays + REQD_SUBGROUP_SIZE_64 dominate the
// program's shader-compiler host-memory footprint (the OOM that made DK=512 builds
// fragile under load), and on Adreno X1 REQD_SUBGROUP_SIZE_64 routes to a slow
// fallback variant anyway. The minimal program keeps q1 + q1_split + merge, which is
// correct for decode at any depth; dispatch falls back from q1_vec to q1 cleanly.
#if !defined(FA_DECODE_MINIMAL) && !defined(FA_MQ_ONLY) && (!defined(GGML_CL_ONLY) || GGML_CL_ONLY == 3)
REQD_SUBGROUP_SIZE_64
__kernel void flash_attn_f32_f16_q1_vec(
    const global void * q_void, ulong q_offset,
    const global void * k_void, ulong k_offset,
    const global void * v_void, ulong v_offset,
    global void * o_void, ulong o_offset,
    const float scale,
    const int n_q,
    const int n_kv,
    const int is_causal,
    const int n_head,
    const ulong q_nb1, const ulong q_nb2, const ulong q_nb3,
    const ulong k_nb1, const ulong k_nb2, const ulong k_nb3,
    const ulong v_nb1, const ulong v_nb2, const ulong v_nb3,
    const ulong o_nb1, const ulong o_nb2, const ulong o_nb3,
    const float max_bias,
    const float m0,
    const float m1,
    const int n_head_log2,
    const float logit_softcap,
    const int n_head_kv,
    const global void* mask_void,
    const ulong mask_offset,
    const ulong mask_nb1,
    const ulong mask_nb2,
    const ulong mask_nb3,
    const int mask_ne2,
    const int mask_ne3,
    const global void* sinks_void,
    const ulong sinks_offset
) {
    const int tid             = get_local_id(0);
    const int sgid            = tid / Q1_WG_SIZE;   // subgroup index (0..VEC_NSG-1)
    const int tid_sg          = tid % Q1_WG_SIZE;   // lane within subgroup
    const int head_batch_idx  = get_global_id(1);

    const int batch_idx = head_batch_idx / n_head;
    const int head_idx  = head_batch_idx % n_head;

    const int gqa_ratio   = n_head / n_head_kv;
    const int head_kv_idx = head_idx / gqa_ratio;

    const global char * q_base = (const global char *) q_void + q_offset;
    const global char * k_base = (const global char *) k_void + k_offset;
    const global char * v_base = (const global char *) v_void + v_offset;
    global       char * o_base = (global       char *) o_void + o_offset;

    const global char * mask_base = NULL;
    if (mask_void != NULL) {
        const int mask_head_idx  = head_idx  % mask_ne2;
        const int mask_batch_idx = batch_idx % mask_ne3;
        mask_base = (const global char *) mask_void + mask_offset +
                    mask_batch_idx * mask_nb3 + mask_head_idx * mask_nb2;
    }

    // Q is uniform across the WG — stage in __local once. All WG threads load.
    __local ACC_TYPE4 q_shared[DK_VEC];
    {
        const ulong q_row_offset = batch_idx * q_nb3 + head_idx * q_nb2;
        const global Q_DATA_TYPE4 * q_ptr = (const global Q_DATA_TYPE4 *) (q_base + q_row_offset);
        for (int i = tid; i < DK_VEC; i += VEC_WG_SIZE) {
            q_shared[i] = CONVERT_Q_ACC4(q_ptr[i]);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float slope = get_alibi_slope(max_bias, head_idx, n_head_log2, m0, m1);

    const global ACC_TYPE * sinks_ptr = NULL;
    if (sinks_void != NULL) {
        sinks_ptr = (const global ACC_TYPE *) ((const global char *) sinks_void + sinks_offset);
    }

    // per-thread DV slice within its subgroup
    // DV=512 -> 2x float4 = 32 bytes; DV=256 -> 1x float4 - no spill
    ACC_TYPE4 o_acc[Q1V_DV_PER_THREAD];
    #pragma unroll
    for (int i = 0; i < Q1V_DV_PER_THREAD; ++i) o_acc[i] = (ACC_TYPE4)(0.0f);

    // Each subgroup independently runs the FA-2 online softmax over its slice
    // of n_kv. Sinks are NOT folded into per-subgroup m_i — they're added once
    // in the cross-subgroup merge to avoid double-counting.
    ACC_TYPE m_i = FA_M_INIT;
    ACC_TYPE l_i = 0.0f;

    const int kv_per_sg = (n_kv + VEC_NSG - 1) / VEC_NSG;
    const int kv_start  = sgid * kv_per_sg;
    const int kv_end    = min(n_kv, kv_start + kv_per_sg);

    for (int k_idx = kv_start; k_idx < kv_end; ++k_idx) {
        const ulong k_row_off = batch_idx * k_nb3 + head_kv_idx * k_nb2 + k_idx * k_nb1;
        const ulong v_row_off = batch_idx * v_nb3 + head_kv_idx * v_nb2 + k_idx * v_nb1;
        const global KV_DATA_TYPE4 * k_ptr = (const global KV_DATA_TYPE4 *) (k_base + k_row_off);
        const global KV_DATA_TYPE4 * v_ptr = (const global KV_DATA_TYPE4 *) (v_base + v_row_off);

        // Q*K^T: each thread accumulates its DK slice; subgroup-reduce the partial.
        ACC_TYPE4 dot4 = (ACC_TYPE4)(0.0f);
        for (int k = tid_sg; k < DK_VEC; k += Q1_WG_SIZE) {
            dot4 = mad(q_shared[k], CONVERT_KV_ACC4(k_ptr[k]), dot4);
        }
        ACC_TYPE dot_partial = dot4.s0 + dot4.s1 + dot4.s2 + dot4.s3;
        ACC_TYPE score = sub_group_reduce_add(dot_partial) * scale;
        if (logit_softcap > 0.0f) {
            score = logit_softcap * tanh(score / logit_softcap);
        }

        if (mask_base != NULL) {
            const global MASK_DATA_TYPE * mask_ptr = (const global MASK_DATA_TYPE *) mask_base;
            score += slope * (ACC_TYPE) mask_ptr[k_idx];
        }

        // FA-2 online update. All threads in the subgroup see the same score,
        // so m_i and l_i evolve identically across lanes within the subgroup.
        const ACC_TYPE m_new      = max(m_i, score);
        const ACC_TYPE scale_prev = native_exp(m_i - m_new);
        const ACC_TYPE p          = native_exp(score - m_new);

        #pragma unroll
        for (int idx = 0; idx < Q1V_DV_PER_THREAD; ++idx) {
            const int dv_idx = tid_sg + idx * Q1_WG_SIZE;
            if (dv_idx < DV_VEC) {
                o_acc[idx] = mad(p, CONVERT_KV_ACC4(fa_load_v4(v_ptr + dv_idx)), o_acc[idx] * scale_prev);
            }
        }
        l_i = l_i * scale_prev + p;
        m_i = m_new;
    }

    // Cross-subgroup merge via __local. Each subgroup publishes (m_i, l_i)
    // and its o_acc slice; subgroup 0 then folds them into the final norm
    // and writes the row.
    __local ACC_TYPE  sg_m[VEC_NSG];
    __local ACC_TYPE  sg_l[VEC_NSG];
    __local ACC_TYPE4 sg_o[VEC_NSG][DV_VEC];

    if (tid_sg == 0) {
        sg_m[sgid] = m_i;
        sg_l[sgid] = l_i;
    }
    {
        #pragma unroll
        for (int idx = 0; idx < Q1V_DV_PER_THREAD; ++idx) {
            const int dv_idx = tid_sg + idx * Q1_WG_SIZE;
            if (dv_idx < DV_VEC) {
                sg_o[sgid][dv_idx] = o_acc[idx];
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sgid == 0) {
        // m_final = max over all subgroups' m_i, plus the sink (if any).
        ACC_TYPE m_final = sg_m[0];
        #pragma unroll
        for (int s = 1; s < VEC_NSG; ++s) {
            m_final = max(m_final, sg_m[s]);
        }
        if (sinks_ptr != NULL) {
            m_final = max(m_final, sinks_ptr[head_idx]);
        }

        ACC_TYPE l_final = 0.0f;
        #pragma unroll
        for (int s = 0; s < VEC_NSG; ++s) {
            l_final += sg_l[s] * native_exp(sg_m[s] - m_final);
        }
        if (sinks_ptr != NULL) {
            l_final += native_exp(sinks_ptr[head_idx] - m_final);
        }
        const ACC_TYPE l_inv = (l_final > 0.0f) ? (1.0f / l_final) : 0.0f;

        const ulong o_row_offset = batch_idx * o_nb3 + head_idx * o_nb1;
        global O_DATA_TYPE4 * o_row = (global O_DATA_TYPE4 *) (o_base + o_row_offset);

        // Each thread in subgroup 0 writes its DV slice, folding all subgroups'
        // contributions with the rescale factor.
        int idx = 0;
        for (int dv_idx = tid_sg; dv_idx < DV_VEC; dv_idx += Q1_WG_SIZE, ++idx) {
            ACC_TYPE4 o_merged = (ACC_TYPE4)(0.0f);
            #pragma unroll
            for (int s = 0; s < VEC_NSG; ++s) {
                const ACC_TYPE alpha = native_exp(sg_m[s] - m_final);
                o_merged = mad((ACC_TYPE4)(alpha), sg_o[s][dv_idx], o_merged);
            }
            o_row[dv_idx] = CONVERT_O_DATA4(o_merged * l_inv);
        }
    }
}

#endif  // !FA_DECODE_MINIMAL

// flash_attn_f32_f16_q1_lmem
// decode without sub-group reductions, they are slow on Adreno A6x. A group of LM_GRP
// lanes takes LM_BR KV rows per pass: the partial dot products go to local memory,
// lane r sums row r, then the group walks V with the LM_BR scores.
#if defined(GGML_CL_ONLY) && GGML_CL_ONLY == 6
#define LM_WG 256
#define LM_BR 4
// two float4 of K per lane and row
#if DK_VEC >= 64
#define LM_GRP 32
#elif DK_VEC >= 32
#define LM_GRP 16
#else
#define LM_GRP 8
#endif
#define LM_NG (LM_WG / LM_GRP)
#define LM_DV_PER_THREAD ((DV_VEC + LM_GRP - 1) / LM_GRP)
__kernel void flash_attn_f32_f16_q1_lmem(
    const global void * q_void, ulong q_offset,
    const global void * k_void, ulong k_offset,
    const global void * v_void, ulong v_offset,
    global void * o_void, ulong o_offset,
    const float scale,
    const int n_q,
    const int n_kv,
    const int is_causal,
    const int n_head,
    const ulong q_nb1, const ulong q_nb2, const ulong q_nb3,
    const ulong k_nb1, const ulong k_nb2, const ulong k_nb3,
    const ulong v_nb1, const ulong v_nb2, const ulong v_nb3,
    const ulong o_nb1, const ulong o_nb2, const ulong o_nb3,
    const float max_bias,
    const float m0,
    const float m1,
    const int n_head_log2,
    const float logit_softcap,
    const int n_head_kv,
    const global void* mask_void,
    const ulong mask_offset,
    const ulong mask_nb1,
    const ulong mask_nb2,
    const ulong mask_nb3,
    const int mask_ne2,
    const int mask_ne3,
    const global void* sinks_void,
    const ulong sinks_offset
) {
    const int tid            = get_local_id(0);
    const int gid            = tid / LM_GRP;   // group index
    const int tid_g          = tid % LM_GRP;   // lane within group
    const int head_batch_idx = get_global_id(1);

    const int batch_idx = head_batch_idx / n_head;
    const int head_idx  = head_batch_idx % n_head;

    const int gqa_ratio   = n_head / n_head_kv;
    const int head_kv_idx = head_idx / gqa_ratio;

    const global char * q_base = (const global char *) q_void + q_offset;
    const global char * k_head = (const global char *) k_void + k_offset + batch_idx * k_nb3 + head_kv_idx * k_nb2;
    const global char * v_head = (const global char *) v_void + v_offset + batch_idx * v_nb3 + head_kv_idx * v_nb2;
    global       char * o_base = (global       char *) o_void + o_offset;

    const global MASK_DATA_TYPE * mask_ptr = NULL;
    if (mask_void != NULL) {
        const int mask_head_idx  = head_idx  % mask_ne2;
        const int mask_batch_idx = batch_idx % mask_ne3;
        mask_ptr = (const global MASK_DATA_TYPE *) ((const global char *) mask_void + mask_offset +
                    mask_batch_idx * mask_nb3 + mask_head_idx * mask_nb2);
    }

    __local ACC_TYPE4 q_shared[DK_VEC];
    __local ACC_TYPE  part_l[LM_NG][LM_BR][LM_GRP];
    __local ACC_TYPE  score_l[LM_NG][LM_BR];
    {
        const ulong q_row_offset = batch_idx * q_nb3 + head_idx * q_nb2;
        const global Q_DATA_TYPE4 * q_ptr = (const global Q_DATA_TYPE4 *) (q_base + q_row_offset);
        for (int i = tid; i < DK_VEC; i += LM_WG) {
            q_shared[i] = CONVERT_Q_ACC4(q_ptr[i]);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float slope = get_alibi_slope(max_bias, head_idx, n_head_log2, m0, m1);

    ACC_TYPE4 o_acc[LM_DV_PER_THREAD];
    #pragma unroll
    for (int i = 0; i < LM_DV_PER_THREAD; ++i) o_acc[i] = (ACC_TYPE4)(0.0f);

    // each group runs the online softmax over its slice of n_kv, merged at the end
    ACC_TYPE m_i = FA_M_INIT;
    ACC_TYPE l_i = 0.0f;

    const int kv_per_g = (n_kv + LM_NG - 1) / LM_NG;
    const int kv_start = gid * kv_per_g;
    const int kv_end   = min(n_kv, kv_start + kv_per_g);

    for (int kb = 0; kb < kv_per_g; kb += LM_BR) {
        // partial dot products of LM_BR rows
        for (int r = 0; r < LM_BR; ++r) {
            const int k_idx = min(kv_start + kb + r, n_kv - 1);
            const global KV_DATA_TYPE4 * k_ptr = (const global KV_DATA_TYPE4 *) (k_head + (ulong) k_idx * k_nb1);
            ACC_TYPE4 dot4 = (ACC_TYPE4)(0.0f);
            for (int k = tid_g; k < DK_VEC; k += LM_GRP) {
                dot4 = mad(q_shared[k], CONVERT_KV_ACC4(k_ptr[k]), dot4);
            }
            part_l[gid][r][tid_g] = dot4.s0 + dot4.s1 + dot4.s2 + dot4.s3;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // lane r sums row r
        if (tid_g < LM_BR) {
            const int k_idx = kv_start + kb + tid_g;
            __local const ACC_TYPE * part = part_l[gid][tid_g];
            ACC_TYPE4 sum4 = vload4(0, part);
            #pragma unroll
            for (int i = 1; i < LM_GRP / 4; ++i) sum4 += vload4(i, part);
            ACC_TYPE score = (sum4.s0 + sum4.s1 + sum4.s2 + sum4.s3) * scale;
            if (logit_softcap > 0.0f) {
                score = logit_softcap * tanh(score / logit_softcap);
            }
            if (mask_ptr != NULL && k_idx < kv_end) {
                score += slope * (ACC_TYPE) mask_ptr[k_idx];
            }
            score_l[gid][tid_g] = score;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int r = 0; r < LM_BR; ++r) {
            const int k_idx = kv_start + kb + r;
            if (k_idx < kv_end) {
                const global KV_DATA_TYPE4 * v_ptr = (const global KV_DATA_TYPE4 *) (v_head + (ulong) k_idx * v_nb1);
                const ACC_TYPE score      = score_l[gid][r];
                const ACC_TYPE m_new      = max(m_i, score);
                const ACC_TYPE scale_prev = native_exp(m_i - m_new);
                const ACC_TYPE p          = native_exp(score - m_new);

                #pragma unroll
                for (int idx = 0; idx < LM_DV_PER_THREAD; ++idx) {
                    const int dv_idx = tid_g + idx * LM_GRP;
                    if (dv_idx < DV_VEC) {
                        o_acc[idx] = mad(p, CONVERT_KV_ACC4(fa_load_v4(v_ptr + dv_idx)), o_acc[idx] * scale_prev);
                    }
                }
                l_i = l_i * scale_prev + p;
                m_i = m_new;
            }
        }
    }

    // merge the groups, sinks are added here once
    __local ACC_TYPE  g_m[LM_NG];
    __local ACC_TYPE  g_l[LM_NG];
    __local ACC_TYPE4 g_o[LM_NG][DV_VEC];

    if (tid_g == 0) {
        g_m[gid] = m_i;
        g_l[gid] = l_i;
    }
    {
        #pragma unroll
        for (int idx = 0; idx < LM_DV_PER_THREAD; ++idx) {
            const int dv_idx = tid_g + idx * LM_GRP;
            if (dv_idx < DV_VEC) {
                g_o[gid][dv_idx] = o_acc[idx];
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int dv_idx = tid; dv_idx < DV_VEC; dv_idx += LM_WG) {
        ACC_TYPE m_final = g_m[0];
        for (int s = 1; s < LM_NG; ++s) {
            m_final = max(m_final, g_m[s]);
        }
        ACC_TYPE l_final = 0.0f;
        if (sinks_void != NULL) {
            const global ACC_TYPE * sinks_ptr = (const global ACC_TYPE *) ((const global char *) sinks_void + sinks_offset);
            m_final = max(m_final, sinks_ptr[head_idx]);
            l_final = native_exp(sinks_ptr[head_idx] - m_final);
        }

        ACC_TYPE4 o_merged = (ACC_TYPE4)(0.0f);
        for (int s = 0; s < LM_NG; ++s) {
            const ACC_TYPE alpha = native_exp(g_m[s] - m_final);
            l_final += g_l[s] * alpha;
            o_merged = mad((ACC_TYPE4)(alpha), g_o[s][dv_idx], o_merged);
        }
        const ACC_TYPE l_inv = (l_final > 0.0f) ? (1.0f / l_final) : 0.0f;

        const ulong o_row_offset = batch_idx * o_nb3 + head_idx * o_nb1;
        global O_DATA_TYPE4 * o_row = (global O_DATA_TYPE4 *) (o_base + o_row_offset);
        o_row[dv_idx] = CONVERT_O_DATA4(o_merged * l_inv);
    }
}
#endif  // GGML_CL_ONLY == 6

// flash_attn_f32_f16_lmem
// prefill tile with a small lane state: a lane of the tile above holds a whole query
// row and a whole output row, too much at head size 128. Here a workgroup takes
// LMT_BM query rows and LMT_BN KV rows per pass, in three steps:
//   scores:  a lane owns 4 query rows x 4 KV rows. The query block is kept transposed
//            in local memory, so one load gives one element of 4 rows.
//   softmax: a lane owns a slice of one query row, the row is reduced through local memory.
//   P*V:     a lane owns 4 query rows x 2 float4 of the output.
// K and V are read 8 halfs per load. Needs DK and DV to be multiples of 8 and <= 128,
// BLOCK_M (the blk granularity) a multiple of LMT_BM and BLOCK_N a divisor of LMT_BN.
#if defined(GGML_CL_ONLY) && GGML_CL_ONLY == 7
#define LMT_WG 128
#define LMT_BM 32
#define LMT_BN 64
#define LMT_SP (LMT_WG / LMT_BM)   // softmax slices per query row
#define LMT_SL (LMT_BN / LMT_SP)   // KV rows per slice
#define LMT_MAD(C) \
    t  = vload4(0, qt + C * LMT_BM); \
    a0 = mad(t, k0.s##C, a0); a1 = mad(t, k1.s##C, a1); a2 = mad(t, k2.s##C, a2); a3 = mad(t, k3.s##C, a3);
// fa_load_v4 for 8 halfs read as 4 floats
inline half8 fa_load_v8(const global float * v) {
    const ushort8 h = as_ushort8(vload4(0, v));
    return as_half8(select(h, (ushort8)(0), (h & (ushort8)(0x7c00)) == (ushort8)(0x7c00)));
}

__kernel void flash_attn_f32_f16_lmem(
    const global void * q_void, ulong q_offset,
    const global void * k_void, ulong k_offset,
    const global void * v_void, ulong v_offset,
    global void * o_void, ulong o_offset,
    const float scale,
    const int n_q,
    const int n_kv,
    const int is_causal,
    const int n_head,
    const ulong q_nb1, const ulong q_nb2, const ulong q_nb3,
    const ulong k_nb1, const ulong k_nb2, const ulong k_nb3,
    const ulong v_nb1, const ulong v_nb2, const ulong v_nb3,
    const ulong o_nb1, const ulong o_nb2, const ulong o_nb3,
    const float max_bias,
    const float m0,
    const float m1,
    const int n_head_log2,
    const float logit_softcap,
    const int n_head_kv,
    const global void* mask_void,
    const ulong mask_offset,
    const ulong mask_nb1,
    const ulong mask_nb2,
    const ulong mask_nb3,
    const int mask_ne2,
    const int mask_ne3,
    const global void* sinks_void,
    const ulong sinks_offset,
    const global void * k_pad_void,
    const global void * v_pad_void,
    const global void * mask_pad_void,
    const global char * blk,
    const int n_kv_blocks,
    const ulong mask_pad_nb1,
    const ulong mask_pad_nb2,
    const ulong mask_pad_nb3
) {
    const int tid            = get_local_id(0);
    const int qb             = get_group_id(0) * LMT_BM;
    const int head_batch_idx = get_global_id(1);

    const int batch_idx = head_batch_idx / n_head;
    const int head_idx  = head_batch_idx % n_head;

    const int gqa_ratio   = n_head / n_head_kv;
    const int head_kv_idx = head_idx / gqa_ratio;

    const global char * q_head = (const global char *) q_void + q_offset + batch_idx * q_nb3 + head_idx * q_nb2;
    const global char * k_head = (const global char *) k_void + k_offset + batch_idx * k_nb3 + head_kv_idx * k_nb2;
    const global char * v_head = (const global char *) v_void + v_offset + batch_idx * v_nb3 + head_kv_idx * v_nb2;
    global       char * o_head = (global       char *) o_void + o_offset + batch_idx * o_nb3 + head_idx * o_nb1;

    const int mask_head_idx  = mask_void != NULL ? head_idx  % mask_ne2 : 0;
    const int mask_batch_idx = mask_void != NULL ? batch_idx % mask_ne3 : 0;
    const global char * mask_base = NULL;
    if (mask_void != NULL) {
        mask_base = (const global char *) mask_void + mask_offset + mask_batch_idx * mask_nb3 + mask_head_idx * mask_nb2;
    }
    const global char * blk_base = NULL;
    if (blk != NULL) {
        const int n_q_blocks = (n_q + BLOCK_M - 1) / BLOCK_M;
        blk_base = blk + (((mask_batch_idx * mask_ne2) + mask_head_idx) * n_q_blocks + qb / BLOCK_M) * n_kv_blocks;
    }

    const float slope = get_alibi_slope(max_bias, head_idx, n_head_log2, m0, m1);

    __local float l_s[LMT_BN * LMT_BM];   // scores, then probabilities, [kv][q]
    __local float l_qt[DK * LMT_BM];      // the query block, [dk][q]
    __local float l_m[LMT_BM];
    __local float l_l[LMT_BM];
    __local float l_sp[LMT_BM];
    __local float l_pm[LMT_WG];
    __local float l_ps[LMT_WG];

    // scores: query rows sq.., KV rows sk.. of the pass
    const int sq = (tid % (LMT_BM / 4)) * 4;
    const int sk = (tid / (LMT_BM / 4)) * 4;
    // softmax: query row mq, slice ms
    const int mq = tid % LMT_BM;
    const int ms = tid / LMT_BM;
    // P*V: query rows pq.., output float4 2*pd and 2*pd + 1
    const int pq   = sq;
    const int pd   = tid / (LMT_BM / 4);
    const int p_on = pd < DV / 8 && qb + pq < n_q;

    for (int i = tid; i < LMT_BM * DK_VEC; i += LMT_WG) {
        const int row = i / DK_VEC;
        const int d4  = i % DK_VEC;
        float4 x = (float4)(0.0f);
        if (qb + row < n_q) {
            x = vload4(d4, (const global float *) (q_head + (qb + row) * q_nb1));
        }
        l_qt[(4 * d4    ) * LMT_BM + row] = x.s0;
        l_qt[(4 * d4 + 1) * LMT_BM + row] = x.s1;
        l_qt[(4 * d4 + 2) * LMT_BM + row] = x.s2;
        l_qt[(4 * d4 + 3) * LMT_BM + row] = x.s3;
    }
    if (tid < LMT_BM) {
        l_m[tid] = FA_M_INIT;
        l_l[tid] = 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float4 o0 = (float4)(0.0f), o1 = (float4)(0.0f), o2 = (float4)(0.0f), o3 = (float4)(0.0f);
    float4 o4 = (float4)(0.0f), o5 = (float4)(0.0f), o6 = (float4)(0.0f), o7 = (float4)(0.0f);

    const int kstep = (int) (k_nb1 / 4);
    const int vstep = (int) (v_nb1 / 4);

    for (int ks = 0; ks < n_kv; ks += LMT_BN) {
        // KV rows of the pass that some query row of the block may see, and whether
        // the mask has to be read
        int kv_hi = min(LMT_BN, n_kv - ks);
        int use_mask = mask_base != NULL;
        if (is_causal) {
            kv_hi = min(kv_hi, n_kv - n_q + min(qb + LMT_BM, n_q) - ks);
        }
        if (blk_base != NULL) {
            int last = -1;
            int all  = 1;
            for (int b = 0; b < LMT_BN / BLOCK_N && ks / BLOCK_N + b < n_kv_blocks; b++) {
                const char c = blk_base[ks / BLOCK_N + b];
                if (c != 0) {
                    last = b;
                }
                all &= c == 2;
            }
            kv_hi = min(kv_hi, (last + 1) * BLOCK_N);
            if (all) {
                use_mask = 0;
            }
        }
        if (kv_hi <= 0) {
            continue;
        }

        {
            float4 a0 = (float4)(0.0f), a1 = (float4)(0.0f), a2 = (float4)(0.0f), a3 = (float4)(0.0f);
            if (sk < kv_hi && qb + sq < n_q) {
                const global float * kp = (const global float *) (k_head + (ks + sk) * k_nb1);
                // rows past the end read the first row, their scores are dropped below
                const int ko1 = ks + sk + 1 < n_kv ?     kstep : 0;
                const int ko2 = ks + sk + 2 < n_kv ? 2 * kstep : 0;
                const int ko3 = ks + sk + 3 < n_kv ? 3 * kstep : 0;
                for (int d = 0; d < DK / 8; d++) {
                    const float8 k0 = convert_float8(as_half8(vload4(d, kp)));
                    const float8 k1 = convert_float8(as_half8(vload4(d, kp + ko1)));
                    const float8 k2 = convert_float8(as_half8(vload4(d, kp + ko2)));
                    const float8 k3 = convert_float8(as_half8(vload4(d, kp + ko3)));
                    const __local float * qt = l_qt + 8 * d * LMT_BM + sq;
                    float4 t;
                    LMT_MAD(0) LMT_MAD(1) LMT_MAD(2) LMT_MAD(3)
                    LMT_MAD(4) LMT_MAD(5) LMT_MAD(6) LMT_MAD(7)
                }
                a0 *= scale; a1 *= scale; a2 *= scale; a3 *= scale;
                if (logit_softcap > 0.0f) {
                    a0 = logit_softcap * tanh(a0 / logit_softcap);
                    a1 = logit_softcap * tanh(a1 / logit_softcap);
                    a2 = logit_softcap * tanh(a2 / logit_softcap);
                    a3 = logit_softcap * tanh(a3 / logit_softcap);
                }
            }
            vstore4(a0, 0, l_s + (sk    ) * LMT_BM + sq);
            vstore4(a1, 0, l_s + (sk + 1) * LMT_BM + sq);
            vstore4(a2, 0, l_s + (sk + 2) * LMT_BM + sq);
            vstore4(a3, 0, l_s + (sk + 3) * LMT_BM + sq);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // mask and slice maximum
        {
            const int row = qb + mq;
            int jv = row < n_q ? kv_hi : 0;
            if (is_causal) {
                jv = min(jv, n_kv - n_q + row + 1 - ks);
            }
            const global MASK_DATA_TYPE * mp = (const global MASK_DATA_TYPE *) (mask_base + min(row, n_q - 1) * mask_nb1) + ks;
            float pm = FA_M_INIT;
            for (int j = ms * LMT_SL; j < (ms + 1) * LMT_SL; j += 4) {
                float4 s = (float4)(l_s[j * LMT_BM + mq], l_s[(j + 1) * LMT_BM + mq],
                                    l_s[(j + 2) * LMT_BM + mq], l_s[(j + 3) * LMT_BM + mq]);
                if (use_mask && j < jv) {
                    if (j + 3 < jv) {
                        s += slope * convert_float4(vload4(0, mp + j));
                    } else {
                        s.s0 += slope * (float) mp[j];
                        if (j + 1 < jv) s.s1 += slope * (float) mp[j + 1];
                        if (j + 2 < jv) s.s2 += slope * (float) mp[j + 2];
                    }
                }
                s = select((float4)(FA_M_INIT), s, (int4)(j, j + 1, j + 2, j + 3) < (int4)(jv));
                l_s[j * LMT_BM + mq]       = s.s0;
                l_s[(j + 1) * LMT_BM + mq] = s.s1;
                l_s[(j + 2) * LMT_BM + mq] = s.s2;
                l_s[(j + 3) * LMT_BM + mq] = s.s3;
                pm = max(pm, max(max(s.s0, s.s1), max(s.s2, s.s3)));
            }
            l_pm[tid] = pm;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // every lane of a row takes the row maximum, then the probabilities of its slice
        const float m_old = l_m[mq];
        float m_new = m_old;
        for (int s = 0; s < LMT_SP; s++) {
            m_new = max(m_new, l_pm[s * LMT_BM + mq]);
        }
        // whole row masked so far: keep the exp() arguments far negative
        const float m_exp = m_new <= FA_M_INIT ? 0.0f : m_new;
        {
            float ps = 0.0f;
            for (int j = ms * LMT_SL; j < (ms + 1) * LMT_SL; j++) {
                const float p = native_exp(l_s[j * LMT_BM + mq] - m_exp);
                l_s[j * LMT_BM + mq] = p;
                ps += p;
            }
            l_ps[tid] = ps;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (ms == 0) {
            const float sp = native_exp(m_old - m_exp);
            float l = l_l[mq] * sp;
            for (int s = 0; s < LMT_SP; s++) {
                l += l_ps[s * LMT_BM + mq];
            }
            l_l[mq]  = l;
            l_m[mq]  = m_new;
            l_sp[mq] = sp;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (p_on) {
            const float4 sp = vload4(0, l_sp + pq);
            o0 *= sp.s0; o1 *= sp.s1; o2 *= sp.s2; o3 *= sp.s3;
            o4 *= sp.s0; o5 *= sp.s1; o6 *= sp.s2; o7 *= sp.s3;
            const global float * vp = (const global float *) (v_head + ks * v_nb1) + 4 * pd;
            for (int j = 0; j < kv_hi; j++) {
                const float4 p  = vload4(0, l_s + j * LMT_BM + pq);
                const float8 v8 = convert_float8(fa_load_v8(vp + j * vstep));
                o0 = mad(v8.lo, p.s0, o0); o1 = mad(v8.lo, p.s1, o1); o2 = mad(v8.lo, p.s2, o2); o3 = mad(v8.lo, p.s3, o3);
                o4 = mad(v8.hi, p.s0, o4); o5 = mad(v8.hi, p.s1, o5); o6 = mad(v8.hi, p.s2, o6); o7 = mad(v8.hi, p.s3, o7);
            }
        }
        // the next pass overwrites l_s
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (tid < LMT_BM) {
        float sp = 1.0f;
        if (sinks_void != NULL) {
            const global float * sinks_ptr = (const global float *) ((const global char *) sinks_void + sinks_offset);
            const float m_i     = l_m[tid];
            const float m_sink  = sinks_ptr[head_idx];
            const float m_final = max(m_i, m_sink);
            sp = exp(m_i - m_final);
            l_l[tid] = l_l[tid] * sp + exp(m_sink - m_final);
        }
        l_sp[tid] = sp;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (p_on) {
        const float4 l   = vload4(0, l_l + pq);
        const float4 inv = select((float4)(0.0f), vload4(0, l_sp + pq) / l, l > 0.0f);
        global float * op = (global float *) (o_head + (qb + pq) * o_nb2);
        const int ostep = (int) (o_nb2 / 4);
        vstore4(o0 * inv.s0, 2 * pd, op);
        vstore4(o4 * inv.s0, 2 * pd + 1, op);
        if (qb + pq + 1 < n_q) {
            vstore4(o1 * inv.s1, 2 * pd, op + ostep);
            vstore4(o5 * inv.s1, 2 * pd + 1, op + ostep);
        }
        if (qb + pq + 2 < n_q) {
            vstore4(o2 * inv.s2, 2 * pd, op + 2 * ostep);
            vstore4(o6 * inv.s2, 2 * pd + 1, op + 2 * ostep);
        }
        if (qb + pq + 3 < n_q) {
            vstore4(o3 * inv.s3, 2 * pd, op + 3 * ostep);
            vstore4(o7 * inv.s3, 2 * pd + 1, op + 3 * ostep);
        }
    }
}
#endif  // GGML_CL_ONLY == 7

#ifndef FA_DECODE_ONLY

// flash_attn_f32_f16_q1_local_tile
// one WG per (q_idx, q_head)

#define LT_KC 32
#define LT_WG 128

#ifndef FA_MQ_ONLY  // q1_local_tile excluded from the MQ-only (g8) program
REQD_SUBGROUP_SIZE_64
__kernel void flash_attn_f32_f16_q1_local_tile(
    const global void * q_void, ulong q_offset,
    const global void * k_void, ulong k_offset,
    const global void * v_void, ulong v_offset,
    global void * o_void, ulong o_offset,
    const float scale,
    const int n_q,
    const int n_kv,
    const int is_causal,
    const int n_head,
    const ulong q_nb1, const ulong q_nb2, const ulong q_nb3,
    const ulong k_nb1, const ulong k_nb2, const ulong k_nb3,
    const ulong v_nb1, const ulong v_nb2, const ulong v_nb3,
    const ulong o_nb1, const ulong o_nb2, const ulong o_nb3,
    const float max_bias,
    const float m0,
    const float m1,
    const int n_head_log2,
    const float logit_softcap,
    const int n_head_kv,
    const global void * mask_void,
    const ulong mask_offset,
    const ulong mask_nb1,
    const ulong mask_nb2,
    const ulong mask_nb3,
    const int mask_ne2,
    const int mask_ne3,
    const global void * sinks_void,
    const ulong sinks_offset
) {
    const int q_idx     = get_global_id(0) / LT_WG;
    const int head_idx  = get_global_id(1);
    const int batch_idx = get_global_id(2);
    const int tid       = get_local_id(0);

    const int gqa_ratio   = n_head_kv > 0 ? (n_head / n_head_kv) : 1;
    const int head_kv_idx = head_idx / gqa_ratio;

    const float slope = get_alibi_slope(max_bias, head_idx, n_head_log2, m0, m1);

    __local half  k_tile[LT_KC * DK];   // 32*128*2 = 8 KB at DK=128
    __local half  v_tile[LT_KC * DV];   // 8 KB
    __local float red[LT_WG];           // 512 B reduction scratch
    __local float score_shared;         // broadcast score (each K-step)

    // Each thread owns one float of Q at index `tid` (assumes LT_WG == DK).
    const global char * q_row_base = (const global char *) q_void + q_offset +
                                     batch_idx * q_nb3 + head_idx * q_nb2 + (ulong) q_idx * q_nb1;
    float q_val = ((const global float *) q_row_base)[tid];

    const global char * mask_base = NULL;
    if (mask_void != NULL) {
        const int mask_head_idx  = head_idx  % mask_ne2;
        const int mask_batch_idx = batch_idx % mask_ne3;
        mask_base = (const global char *) mask_void + mask_offset +
                    mask_batch_idx * mask_nb3 + mask_head_idx * mask_nb2 +
                    (ulong) q_idx * mask_nb1;
    }

    float o_val = 0.0f;
    float m_i = FA_M_INIT;
    float l_i = 0.0f;

    for (int kb = 0; kb < n_kv; kb += LT_KC) {
        const int tile_len = min(LT_KC, n_kv - kb);

        // Stage K and V tiles into __local.
        for (int i = tid; i < tile_len * DK; i += LT_WG) {
            const int j = i / DK;
            const int d = i % DK;
            const int kv_idx = kb + j;
            const global char * k_row = (const global char *) k_void + k_offset +
                                        batch_idx * k_nb3 + head_kv_idx * k_nb2 +
                                        (ulong) kv_idx * k_nb1;
            const global char * v_row = (const global char *) v_void + v_offset +
                                        batch_idx * v_nb3 + head_kv_idx * v_nb2 +
                                        (ulong) kv_idx * v_nb1;
            k_tile[j * DK + d] = ((const global half *) k_row)[d];
            v_tile[j * DV + d] = fa_load_v((const global half *) v_row + d);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int j = 0; j < tile_len; ++j) {
            const int kv_idx = kb + j;

            // Q·K dot via __local tree-reduce.
            red[tid] = q_val * convert_float(k_tile[j * DK + tid]);
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int stride = LT_WG >> 1; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    red[tid] += red[tid + stride];
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }

            if (tid == 0) {
                float s = red[0] * scale;
                if (logit_softcap > 0.0f) {
                    s = logit_softcap * tanh(s / logit_softcap);
                }
                if (mask_base != NULL) {
                    const global MASK_DATA_TYPE * mask_ptr = (const global MASK_DATA_TYPE *) mask_base;
                    s += slope * (float) mask_ptr[kv_idx];
                }
                score_shared = s;
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            const float s     = score_shared;
            const float m_new = fmax(m_i, s);
            const float alpha = native_exp(m_i - m_new);
            const float beta  = native_exp(s   - m_new);

            o_val = o_val * alpha + beta * convert_float(v_tile[j * DV + tid]);
            l_i   = l_i   * alpha + beta;
            m_i   = m_new;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Fold attention sinks into the running (m, l, o), if present.
    if (sinks_void != NULL) {
        const global float * sinks_ptr =
            (const global float *) ((const global char *) sinks_void + sinks_offset);
        const float m_sink = sinks_ptr[head_idx];
        const float m_new  = fmax(m_i, m_sink);
        const float alpha  = native_exp(m_i    - m_new);
        const float beta   = native_exp(m_sink - m_new);
        o_val = o_val * alpha;
        l_i   = l_i * alpha + beta;
        m_i   = m_new;
    }

    const float l_inv = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    global float * o_row = (global float *) ((global char *) o_void + o_offset +
                                              batch_idx * o_nb3 + head_idx * o_nb1 +
                                              (ulong) q_idx * o_nb2);
    o_row[tid] = o_val * l_inv;
}

// flash_attn_f32_f16_q1_local_mq_split

#define LMQ_WG  64
#define LMQ_KC  32
#define LMQ_DPL 2   // DK / LMQ_WG at DK=128

#endif  // !FA_MQ_ONLY (q1_local_tile)
#ifndef MQ_GQA
#define MQ_GQA 4
#endif

#ifndef FA_PARTIAL_FLOATS
#define FA_PARTIAL_FLOATS (2 + DV)
#endif

#ifndef FA_MQ_ONLY  // q1_local_mq_split excluded from the MQ-only (g8) program
REQD_SUBGROUP_SIZE_64
__kernel void flash_attn_f32_f16_q1_local_mq_split(
    const global void * q_void, ulong q_offset,
    const global void * k_void, ulong k_offset,
    const global void * v_void, ulong v_offset,
    const float scale,
    const int n_q,
    const int n_kv,
    const int n_head,
    const ulong q_nb1, const ulong q_nb2, const ulong q_nb3,
    const ulong k_nb1, const ulong k_nb2, const ulong k_nb3,
    const ulong v_nb1, const ulong v_nb2, const ulong v_nb3,
    const float max_bias,
    const float m0,
    const float m1,
    const int n_head_log2,
    const float logit_softcap,
    const int n_head_kv,
    const global void * mask_void,
    const ulong mask_offset,
    const ulong mask_nb1,
    const ulong mask_nb2,
    const ulong mask_nb3,
    const int mask_ne2,
    const int mask_ne3,
    global float * partial_void,
    const int n_splits,
    const int kv_per_split
) {
    const int tid              = get_local_id(0);  // 0..LMQ_WG-1
    const int kvhead_batch_idx = get_global_id(1);
    const int split_q_idx      = get_global_id(2);
    const int split_idx        = split_q_idx % n_splits;
    const int q_idx            = split_q_idx / n_splits;

    const int batch_idx   = kvhead_batch_idx / n_head_kv;
    const int head_kv_idx = kvhead_batch_idx % n_head_kv;

    const int kv_start = split_idx * kv_per_split;
    const int kv_end   = min(kv_start + kv_per_split, n_kv);

    const ulong record_stride = (ulong) FA_PARTIAL_FLOATS;

    if (kv_start >= kv_end) {
        // Empty split — write sentinel for each Q-head so merge treats it as 0.
        if (tid == 0) {
            #pragma unroll
            for (int h = 0; h < MQ_GQA; ++h) {
                const int head_idx = head_kv_idx * MQ_GQA + h;
                const ulong rec_idx = ((((ulong) batch_idx * n_head + head_idx) * n_q + q_idx)
                                       * n_splits + split_idx);
                global float * rec = partial_void + rec_idx * record_stride;
                rec[0] = FA_M_INIT;
                rec[1] = 0.0f;
            }
        }
        return;
    }

    const global char * q_base = (const global char *) q_void + q_offset;
    const global char * k_base = (const global char *) k_void + k_offset;
    const global char * v_base = (const global char *) v_void + v_offset;

    // Stage MQ_GQA Q rows in __local (MQ_GQA × DK floats).
    __local float q_shared[MQ_GQA * DK];
    for (int i = tid; i < MQ_GQA * DK; i += LMQ_WG) {
        const int h        = i / DK;
        const int d        = i % DK;
        const int head_idx = head_kv_idx * MQ_GQA + h;
        const ulong q_row_off = batch_idx * q_nb3 + head_idx * q_nb2 + (ulong) q_idx * q_nb1;
        const global float * q_ptr = (const global float *) (q_base + q_row_off);
        q_shared[h * DK + d] = q_ptr[d];
    }

    // K/V tile staging buffers (16 KB combined at DK=DV=128 KC=32).
    __local half k_tile[LMQ_KC * DK];
    __local half v_tile[LMQ_KC * DV];

    // Per-h state held in private registers.
    float o_acc[MQ_GQA][LMQ_DPL];
    float m_i[MQ_GQA];
    float l_i[MQ_GQA];
    float slope[MQ_GQA];
    #pragma unroll
    for (int h = 0; h < MQ_GQA; ++h) {
        m_i[h] = FA_M_INIT;
        l_i[h] = 0.0f;
        slope[h] = get_alibi_slope(max_bias, head_kv_idx * MQ_GQA + h, n_head_log2, m0, m1);
        #pragma unroll
        for (int p = 0; p < LMQ_DPL; ++p) o_acc[h][p] = 0.0f;
    }

    // Per-h mask pointers.
    const global char * mask_base[MQ_GQA];
    if (mask_void != NULL) {
        const int mask_batch_idx = batch_idx % mask_ne3;
        const global char * mask_base_b = (const global char *) mask_void + mask_offset +
                                          mask_batch_idx * mask_nb3 +
                                          (ulong) q_idx * mask_nb1;
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) {
            const int head_idx      = head_kv_idx * MQ_GQA + h;
            const int mask_head_idx = head_idx % mask_ne2;
            mask_base[h] = mask_base_b + mask_head_idx * mask_nb2;
        }
    } else {
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) mask_base[h] = NULL;
    }

    barrier(CLK_LOCAL_MEM_FENCE);  // Ensure Q staged before first dot.

    for (int kb = kv_start; kb < kv_end; kb += LMQ_KC) {
        const int tile_len = min((int) LMQ_KC, kv_end - kb);

        // Cooperative load K + V tile.
        for (int i = tid; i < tile_len * DK; i += LMQ_WG) {
            const int j = i / DK;
            const int d = i % DK;
            const int kv_idx = kb + j;
            const global char * k_row = k_base + batch_idx * k_nb3 + head_kv_idx * k_nb2 + (ulong) kv_idx * k_nb1;
            const global char * v_row = v_base + batch_idx * v_nb3 + head_kv_idx * v_nb2 + (ulong) kv_idx * v_nb1;
            k_tile[j * DK + d] = ((const global half *) k_row)[d];
            v_tile[j * DV + d] = fa_load_v((const global half *) v_row + d);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Process each cache row in the tile.
        for (int j = 0; j < tile_len; ++j) {
            const int kv_idx = kb + j;

            // Dot product per h: lane owns LMQ_DPL D-elements at (tid*LMQ_DPL..).
            float score[MQ_GQA];
            #pragma unroll
            for (int h = 0; h < MQ_GQA; ++h) {
                float contrib = 0.0f;
                #pragma unroll
                for (int p = 0; p < LMQ_DPL; ++p) {
                    const int d = tid * LMQ_DPL + p;
                    contrib += q_shared[h * DK + d] * (float) k_tile[j * DK + d];
                }
                float s = sub_group_reduce_add(contrib) * scale;
                if (logit_softcap > 0.0f) {
                    s = logit_softcap * tanh(s / logit_softcap);
                }
                if (mask_base[h] != NULL) {
                    const global MASK_DATA_TYPE * mask_ptr = (const global MASK_DATA_TYPE *) mask_base[h];
                    s += slope[h] * (float) mask_ptr[kv_idx];
                }
                score[h] = s;
            }

            // Online softmax update + V accumulation per h.
            float p_h[MQ_GQA];
            float sp_h[MQ_GQA];
            #pragma unroll
            for (int h = 0; h < MQ_GQA; ++h) {
                const float m_new = fmax(m_i[h], score[h]);
                sp_h[h] = native_exp(m_i[h] - m_new);
                p_h[h]  = native_exp(score[h] - m_new);
                l_i[h]  = l_i[h] * sp_h[h] + p_h[h];
                m_i[h]  = m_new;
            }

            #pragma unroll
            for (int p = 0; p < LMQ_DPL; ++p) {
                const int d = tid * LMQ_DPL + p;
                const float v_val = (float) v_tile[j * DV + d];
                #pragma unroll
                for (int h = 0; h < MQ_GQA; ++h) {
                    o_acc[h][p] = o_acc[h][p] * sp_h[h] + p_h[h] * v_val;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);  // Before next tile load overwrites k/v_tile.
    }

    // Write partial records: one per (h, split). Each lane writes its
    // LMQ_DPL D-positions of o_acc[h]; merge kernel rescales across splits.
    #pragma unroll
    for (int h = 0; h < MQ_GQA; ++h) {
        const int head_idx = head_kv_idx * MQ_GQA + h;
        const ulong rec_idx = ((((ulong) batch_idx * n_head + head_idx) * n_q + q_idx)
                               * n_splits + split_idx);
        global float * rec   = partial_void + rec_idx * record_stride;
        global float * rec_o = rec + 2;

        if (tid == 0) {
            rec[0] = m_i[h];
            rec[1] = l_i[h];
        }
        #pragma unroll
        for (int p = 0; p < LMQ_DPL; ++p) {
            const int d = tid * LMQ_DPL + p;
            rec_o[d] = o_acc[h][p];
        }
    }
}

// MQ collapses one WG per KV-head (vs one per Q-head in legacy q1_vec).
// Wanted NSG=8 or 16 to compensate for the wavefront-count loss after the
// head-dim collapse, but Adreno X2's per-kernel CL_KERNEL_WORK_GROUP_SIZE
// for this signature is 320 — only NSG=4 / WG=256 is reliably dispatchable.
// At that NSG this kernel benches worse than legacy q1_vec on the target
// model (Gemma-3-1B tg@d=0 = 60 t/s vs 72 legacy), so it's compiled but
// not dispatched in the host code. The win came from pairing MQ with the
// flash-decoding split (q1_vec_mq_split below) — that's the path host
// dispatch uses at n_kv >= FD_MIN_N_KV.
#endif  // !FA_MQ_ONLY (q1_local_mq_split)
#ifndef MQ_NSG
#define MQ_NSG 4
#endif
#define MQ_WG_SIZE (Q1_WG_SIZE * MQ_NSG)

// FA_MQ_SPLIT_ONLY narrows an MQ program down to q1_vec_mq_split alone. Used at
// DK=512, where the shader compiler cannot hold the whole MQ family at once.
#ifndef FA_MQ_SPLIT_ONLY
REQD_SUBGROUP_SIZE_64
__kernel void flash_attn_f32_f16_q1_vec_mq(
    const global void * q_void, ulong q_offset,
    const global void * k_void, ulong k_offset,
    const global void * v_void, ulong v_offset,
    global void * o_void, ulong o_offset,
    const float scale,
    const int n_q,
    const int n_kv,
    const int is_causal,
    const int n_head,
    const ulong q_nb1, const ulong q_nb2, const ulong q_nb3,
    const ulong k_nb1, const ulong k_nb2, const ulong k_nb3,
    const ulong v_nb1, const ulong v_nb2, const ulong v_nb3,
    const ulong o_nb1, const ulong o_nb2, const ulong o_nb3,
    const float max_bias,
    const float m0,
    const float m1,
    const int n_head_log2,
    const float logit_softcap,
    const int n_head_kv,
    const global void* mask_void,
    const ulong mask_offset,
    const ulong mask_nb1,
    const ulong mask_nb2,
    const ulong mask_nb3,
    const int mask_ne2,
    const int mask_ne3,
    const global void* sinks_void,
    const ulong sinks_offset
) {
    const int tid              = get_local_id(0);
    const int sgid             = tid / Q1_WG_SIZE;   // subgroup 0..MQ_NSG-1
    const int tid_sg           = tid % Q1_WG_SIZE;   // lane 0..63
    const int kvhead_batch_idx = get_global_id(1);

    const int batch_idx   = kvhead_batch_idx / n_head_kv;
    const int head_kv_idx = kvhead_batch_idx % n_head_kv;

    const global char * q_base = (const global char *) q_void + q_offset;
    const global char * k_base = (const global char *) k_void + k_offset;
    const global char * v_base = (const global char *) v_void + v_offset;
    global       char * o_base = (global       char *) o_void + o_offset;

#ifdef FA_Q1_Q_REG
    ACC_TYPE4 q_reg[MQ_GQA];
    #pragma unroll
    for (int h = 0; h < MQ_GQA; ++h) {
        const int head_idx = head_kv_idx * MQ_GQA + h;
        const ulong q_row_offset = batch_idx * q_nb3 + head_idx * q_nb2;
        const global Q_DATA_TYPE4 * q_ptr = (const global Q_DATA_TYPE4 *) (q_base + q_row_offset);
        q_reg[h] = (tid_sg < DK_VEC) ? CONVERT_Q_ACC4(q_ptr[tid_sg]) : (ACC_TYPE4)(0.0f);
    }
#else
    __local ACC_TYPE4 q_shared[MQ_GQA * DK_VEC];
    for (int i = tid; i < MQ_GQA * DK_VEC; i += MQ_WG_SIZE) {
        const int h        = i / DK_VEC;
        const int k        = i % DK_VEC;
        const int head_idx = head_kv_idx * MQ_GQA + h;
        const ulong q_row_offset = batch_idx * q_nb3 + head_idx * q_nb2;
        const global Q_DATA_TYPE4 * q_ptr = (const global Q_DATA_TYPE4 *) (q_base + q_row_offset);
        q_shared[h * DK_VEC + k] = CONVERT_Q_ACC4(q_ptr[k]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
#endif

    // per-h ALiBi slope
    float slope[MQ_GQA];
    #pragma unroll
    for (int h = 0; h < MQ_GQA; ++h) {
        slope[h] = get_alibi_slope(max_bias, head_kv_idx * MQ_GQA + h, n_head_log2, m0, m1);
    }

    // per-h mask row pointer
    const global char * mask_base[MQ_GQA];
    if (mask_void != NULL) {
        const int mask_batch_idx = batch_idx % mask_ne3;
        const global char * mask_base_b = (const global char *) mask_void + mask_offset +
                                          mask_batch_idx * mask_nb3;
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) {
            const int head_idx      = head_kv_idx * MQ_GQA + h;
            const int mask_head_idx = head_idx % mask_ne2;
            mask_base[h] = mask_base_b + mask_head_idx * mask_nb2;
        }
    } else {
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) mask_base[h] = NULL;
    }

    const global ACC_TYPE * sinks_ptr = NULL;
    if (sinks_void != NULL) {
        sinks_ptr = (const global ACC_TYPE *) ((const global char *) sinks_void + sinks_offset);
    }

    // per-thread per-h DV slice.
    ACC_TYPE4 o_acc[MQ_GQA][Q1V_DV_PER_THREAD];
    ACC_TYPE  m_i[MQ_GQA];
    ACC_TYPE  l_i[MQ_GQA];
    #pragma unroll
    for (int h = 0; h < MQ_GQA; ++h) {
        m_i[h] = FA_M_INIT;
        l_i[h] = 0.0f;
        #pragma unroll
        for (int i = 0; i < Q1V_DV_PER_THREAD; ++i) o_acc[h][i] = (ACC_TYPE4)(0.0f);
    }

    // each subgroup independently sweeps its slice of n_kv.
    const int kv_per_sg = (n_kv + MQ_NSG - 1) / MQ_NSG;
    const int kv_start  = sgid * kv_per_sg;
    const int kv_end    = min(n_kv, kv_start + kv_per_sg);

    for (int k_idx = kv_start; k_idx < kv_end; ++k_idx) {
        const ulong k_row_off = batch_idx * k_nb3 + head_kv_idx * k_nb2 + k_idx * k_nb1;
        const ulong v_row_off = batch_idx * v_nb3 + head_kv_idx * v_nb2 + k_idx * v_nb1;
        const global KV_DATA_TYPE4 * k_ptr = (const global KV_DATA_TYPE4 *) (k_base + k_row_off);
        const global KV_DATA_TYPE4 * v_ptr = (const global KV_DATA_TYPE4 *) (v_base + v_row_off);

        // Q*K^T: load each K stride once, dot against all MQ_GQA Q rows.
        ACC_TYPE4 dot4[MQ_GQA];
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) dot4[h] = (ACC_TYPE4)(0.0f);
#ifdef FA_Q1_Q_REG
        if (tid_sg < DK_VEC) {
            const ACC_TYPE4 k_vec = CONVERT_KV_ACC4(k_ptr[tid_sg]);
            #pragma unroll
            for (int h = 0; h < MQ_GQA; ++h) {
                dot4[h] = mad(q_reg[h], k_vec, dot4[h]);
            }
        }
#else
        for (int k = tid_sg; k < DK_VEC; k += Q1_WG_SIZE) {
            const ACC_TYPE4 k_vec = CONVERT_KV_ACC4(k_ptr[k]);
            #pragma unroll
            for (int h = 0; h < MQ_GQA; ++h) {
                dot4[h] = mad(q_shared[h * DK_VEC + k], k_vec, dot4[h]);
            }
        }
#endif

        ACC_TYPE score[MQ_GQA];
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) {
            const ACC_TYPE dot_partial = dot4[h].s0 + dot4[h].s1 + dot4[h].s2 + dot4[h].s3;
            ACC_TYPE s = sub_group_reduce_add(dot_partial) * scale;
            if (logit_softcap > 0.0f) {
                s = logit_softcap * tanh(s / logit_softcap);
            }
            if (mask_base[h] != NULL) {
                const global MASK_DATA_TYPE * mask_ptr = (const global MASK_DATA_TYPE *) mask_base[h];
                s += slope[h] * (ACC_TYPE) mask_ptr[k_idx];
            }
            score[h] = s;
        }

        // FA-2 online softmax update — V load amortized across MQ_GQA heads.
        // p, scale_prev are computed per h; the V vector is loaded once
        // per dv stride and reused MQ_GQA times.
        ACC_TYPE p_h[MQ_GQA];
        ACC_TYPE sp_h[MQ_GQA];
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) {
            const ACC_TYPE m_new = max(m_i[h], score[h]);
            sp_h[h] = native_exp(m_i[h] - m_new);
            p_h[h]  = native_exp(score[h] - m_new);
            l_i[h]  = l_i[h] * sp_h[h] + p_h[h];
            m_i[h]  = m_new;
        }

        int idx = 0;
        for (int dv_idx = tid_sg; dv_idx < DV_VEC; dv_idx += Q1_WG_SIZE, ++idx) {
            const ACC_TYPE4 v_vec = CONVERT_KV_ACC4(fa_load_v4(v_ptr + dv_idx));
            #pragma unroll
            for (int h = 0; h < MQ_GQA; ++h) {
                o_acc[h][idx] = mad(p_h[h], v_vec, o_acc[h][idx] * sp_h[h]);
            }
        }
    }

    // cross subgroup merge
    __local ACC_TYPE  sg_m[MQ_GQA][MQ_NSG];
    __local ACC_TYPE  sg_l[MQ_GQA][MQ_NSG];
    __local ACC_TYPE4 sg_o[MQ_NSG][DV_VEC];

    if (tid_sg == 0) {
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) {
            sg_m[h][sgid] = m_i[h];
            sg_l[h][sgid] = l_i[h];
        }
    }

    #pragma unroll
    for (int h = 0; h < MQ_GQA; ++h) {
        // each subgroup publishes its o_acc slice for head h.
        {
            int idx = 0;
            for (int dv_idx = tid_sg; dv_idx < DV_VEC; dv_idx += Q1_WG_SIZE, ++idx) {
                sg_o[sgid][dv_idx] = o_acc[h][idx];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (sgid == 0) {
            const int head_idx = head_kv_idx * MQ_GQA + h;

            ACC_TYPE m_final = sg_m[h][0];
            #pragma unroll
            for (int s = 1; s < MQ_NSG; ++s) {
                m_final = max(m_final, sg_m[h][s]);
            }
            if (sinks_ptr != NULL) {
                m_final = max(m_final, sinks_ptr[head_idx]);
            }

            ACC_TYPE l_final = 0.0f;
            #pragma unroll
            for (int s = 0; s < MQ_NSG; ++s) {
                l_final += sg_l[h][s] * native_exp(sg_m[h][s] - m_final);
            }
            if (sinks_ptr != NULL) {
                l_final += native_exp(sinks_ptr[head_idx] - m_final);
            }
            const ACC_TYPE l_inv = (l_final > 0.0f) ? (1.0f / l_final) : 0.0f;

            const ulong o_row_offset = batch_idx * o_nb3 + head_idx * o_nb1;
            global O_DATA_TYPE4 * o_row = (global O_DATA_TYPE4 *) (o_base + o_row_offset);
            for (int dv_idx = tid_sg; dv_idx < DV_VEC; dv_idx += Q1_WG_SIZE) {
                ACC_TYPE4 o_merged = (ACC_TYPE4)(0.0f);
                #pragma unroll
                for (int s = 0; s < MQ_NSG; ++s) {
                    const ACC_TYPE alpha = native_exp(sg_m[h][s] - m_final);
                    o_merged = mad((ACC_TYPE4)(alpha), sg_o[s][dv_idx], o_merged);
                }
                o_row[dv_idx] = CONVERT_O_DATA4(o_merged * l_inv);
            }
        }
        // Barrier guards next h's overwrite of sg_o.
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

#endif  // !FA_MQ_SPLIT_ONLY (q1_vec_mq)

#ifndef MQ_NSG_SPLIT
#define MQ_NSG_SPLIT 4
#endif
// Workgroups per gqa group; 1 = one WG owns all MQ_GQA heads of a KV head.
#ifndef FA_HEAD_SUB
#define FA_HEAD_SUB 1
#endif
#define MQ_SPLIT_WG_SIZE (Q1_WG_SIZE * MQ_NSG_SPLIT)

#ifndef FA_PARTIAL_FLOATS
#define FA_PARTIAL_FLOATS (2 + DV)
#endif

// FA_MQS_LEAN reworks the shared-Q (LDS) score path; the register-Q form keeps its own.
#if defined(FA_MQS_LEAN) && defined(FA_Q1_Q_REG)
#undef FA_MQS_LEAN
#endif
#ifndef FA_MQ_KIMG   // the k_img-only program carries the image form instead
REQD_SUBGROUP_SIZE_64
__kernel void flash_attn_f32_f16_q1_vec_mq_split(
    const global void * q_void, ulong q_offset,
    const global void * k_void, ulong k_offset,
    const global void * v_void, ulong v_offset,
    const float scale,
    const int n_q,
    const int n_kv,
    const int n_head,
    const ulong q_nb1, const ulong q_nb2, const ulong q_nb3,
    const ulong k_nb1, const ulong k_nb2, const ulong k_nb3,
    const ulong v_nb1, const ulong v_nb2, const ulong v_nb3,
    const float max_bias,
    const float m0,
    const float m1,
    const int n_head_log2,
    const float logit_softcap,
    const int n_head_kv,
    const global void * mask_void,
    const ulong mask_offset,
    const ulong mask_nb1,
    const ulong mask_nb2,
    const ulong mask_nb3,
    const int mask_ne2,
    const int mask_ne3,
    global float * partial_void,
    const int n_splits,
    const int kv_per_split
) {
    const int tid              = get_local_id(0);
    const int sgid             = tid / Q1_WG_SIZE;
    const int tid_sg           = tid % Q1_WG_SIZE;
    const int kvhead_batch_idx = get_global_id(1);
    const int split_q_idx      = get_global_id(2);
    const int split_idx        = split_q_idx % n_splits;
    const int q_idx            = split_q_idx / n_splits;

    // FA_HEAD_SUB > 1 splits the gqa group across that many workgroups, so a
    // gqa=8 model can run an MQ_GQA=4 kernel: half the per-head state per lane
    // (o_acc, m_i, l_i, slope) and twice the grid, at the cost of reading each
    // KV row FA_HEAD_SUB times. At FA_HEAD_SUB == 1 this is the original
    // indexing exactly. Same scheme as the cluster kernel below.
    const int hgroups     = n_head_kv * FA_HEAD_SUB;
    const int batch_idx   = kvhead_batch_idx / hgroups;
    const int hg          = kvhead_batch_idx % hgroups;
    const int head_kv_idx = hg / FA_HEAD_SUB;
    const int head_sub    = hg % FA_HEAD_SUB;
#define FA_MQS_HEAD_IDX(h) (head_kv_idx * (MQ_GQA * FA_HEAD_SUB) + head_sub * MQ_GQA + (h))

    const int kv_start = split_idx * kv_per_split;
    const int kv_end   = min(kv_start + kv_per_split, n_kv);

    const ulong record_stride = (ulong) FA_PARTIAL_FLOATS;

    if (kv_start >= kv_end) {
        // write sentinel for each of the MQ_GQA Q-heads so the
        // merge pass treats this slot as dropped
        if (tid == 0) {
            #pragma unroll
            for (int h = 0; h < MQ_GQA; ++h) {
                const int head_idx = FA_MQS_HEAD_IDX(h);
                const ulong rec_idx = ((((ulong) batch_idx * n_head + head_idx) * n_q + q_idx)
                                       * n_splits + split_idx);
                global float * rec = partial_void + rec_idx * record_stride;
                rec[0] = FA_M_INIT;
                rec[1] = 0.0f;
            }
        }
        return;
    }

    const global char * q_base = (const global char *) q_void + q_offset;
    const global char * k_base = (const global char *) k_void + k_offset;
    const global char * v_base = (const global char *) v_void + v_offset;

#ifdef FA_Q1_Q_REG
    ACC_TYPE4 q_reg[MQ_GQA];
    #pragma unroll
    for (int h = 0; h < MQ_GQA; ++h) {
        const int head_idx = FA_MQS_HEAD_IDX(h);
        const ulong q_row_offset = batch_idx * q_nb3 + head_idx * q_nb2 + (ulong) q_idx * q_nb1;
        const global Q_DATA_TYPE4 * q_ptr = (const global Q_DATA_TYPE4 *) (q_base + q_row_offset);
        q_reg[h] = (tid_sg < DK_VEC) ? CONVERT_Q_ACC4(q_ptr[tid_sg]) : (ACC_TYPE4)(0.0f);
    }
#else
    // stage MQ_GQA Q rows in __local once (uniform across WG)
    __local ACC_TYPE4 q_shared[MQ_GQA * DK_VEC];
    for (int i = tid; i < MQ_GQA * DK_VEC; i += MQ_SPLIT_WG_SIZE) {
        const int h        = i / DK_VEC;
        const int k        = i % DK_VEC;
        const int head_idx = FA_MQS_HEAD_IDX(h);
        const ulong q_row_offset = batch_idx * q_nb3 + head_idx * q_nb2 + (ulong) q_idx * q_nb1;
        const global Q_DATA_TYPE4 * q_ptr = (const global Q_DATA_TYPE4 *) (q_base + q_row_offset);
        q_shared[h * DK_VEC + k] = CONVERT_Q_ACC4(q_ptr[k]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
#endif

    float slope[MQ_GQA];
    #pragma unroll
    for (int h = 0; h < MQ_GQA; ++h) {
        slope[h] = get_alibi_slope(max_bias, FA_MQS_HEAD_IDX(h), n_head_log2, m0, m1);
    }

    const global char * mask_base[MQ_GQA];
    if (mask_void != NULL) {
        const int mask_batch_idx = batch_idx % mask_ne3;
        const global char * mask_base_b = (const global char *) mask_void + mask_offset +
                                          mask_batch_idx * mask_nb3 +
                                          (ulong) q_idx * mask_nb1;
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) {
            const int head_idx      = FA_MQS_HEAD_IDX(h);
            const int mask_head_idx = head_idx % mask_ne2;
            mask_base[h] = mask_base_b + mask_head_idx * mask_nb2;
        }
    } else {
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) mask_base[h] = NULL;
    }

    ACC_TYPE4 o_acc[MQ_GQA][Q1V_DV_PER_THREAD];
    ACC_TYPE  m_i[MQ_GQA];
    ACC_TYPE  l_i[MQ_GQA];
    #pragma unroll
    for (int h = 0; h < MQ_GQA; ++h) {
        m_i[h] = FA_M_INIT;
        l_i[h] = 0.0f;
        #pragma unroll
        for (int i = 0; i < Q1V_DV_PER_THREAD; ++i) o_acc[h][i] = (ACC_TYPE4)(0.0f);
    }

    // each subgroup independently sweeps its slice of the split's kv range.
    const int kv_len   = kv_end - kv_start;
    const int kv_per_sg = (kv_len + MQ_NSG_SPLIT - 1) / MQ_NSG_SPLIT;
    const int kv_lo    = kv_start + sgid * kv_per_sg;
    const int kv_hi    = min(kv_end, kv_lo + kv_per_sg);

#ifdef FA_MQS_LEAN
    // FA_MQS_LEAN: this kernel sits at a register-residency step (16 vec4 GPRs at DK=512 MQ_GQA 2),
    // so one extra live value costs ~40% (measured). Two changes that fit under it together: the
    // score is accumulated as a scalar per head with dot() instead of a float4 per head, and the
    // mask - one value per KV position when mask_ne2 == 1 - is read once per row at the top of the
    // row instead of once per head behind the reduce, where it was 19% of the kernel.
    const global MASK_DATA_TYPE * mask_one = (mask_void != NULL && mask_ne2 == 1) ? (const global MASK_DATA_TYPE *) mask_base[0] : NULL;
#endif
    for (int k_idx = kv_lo; k_idx < kv_hi; ++k_idx) {
#ifdef FA_MQS_LEAN
        const ACC_TYPE mask_v = mask_one != NULL ? (ACC_TYPE) mask_one[k_idx] : 0.0f;
#endif
        const ulong k_row_off = batch_idx * k_nb3 + head_kv_idx * k_nb2 + k_idx * k_nb1;
        const ulong v_row_off = batch_idx * v_nb3 + head_kv_idx * v_nb2 + k_idx * v_nb1;
        const global KV_DATA_TYPE4 * k_ptr = (const global KV_DATA_TYPE4 *) (k_base + k_row_off);
        const global KV_DATA_TYPE4 * v_ptr = (const global KV_DATA_TYPE4 *) (v_base + v_row_off);
#ifdef FA_MQS_VPRE
        // Issue this row's V loads before the K dot, the score reduction and the softmax update,
        // so their latency hides behind that chain (FA_CL_VPRE / FA_Q8MQ_VPRE, same move).
        ACC_TYPE4 v_pre[Q1V_DV_PER_THREAD];
        #pragma unroll
        for (int i = 0; i < Q1V_DV_PER_THREAD; ++i) {
            const int dv = tid_sg + i * Q1_WG_SIZE;
            v_pre[i] = (dv < DV_VEC) ? CONVERT_KV_ACC4(fa_load_v4(v_ptr + dv)) : (ACC_TYPE4)(0.0f);
        }
#endif

#ifdef FA_MQS_LEAN
        ACC_TYPE dotp[MQ_GQA];
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) dotp[h] = 0.0f;
        for (int k = tid_sg; k < DK_VEC; k += Q1_WG_SIZE) {
            const ACC_TYPE4 k_vec = CONVERT_KV_ACC4(k_ptr[k]);
            #pragma unroll
            for (int h = 0; h < MQ_GQA; ++h) {
                dotp[h] += dot(q_shared[h * DK_VEC + k], k_vec);
            }
        }
#else
        ACC_TYPE4 dot4[MQ_GQA];
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) dot4[h] = (ACC_TYPE4)(0.0f);
#ifdef FA_Q1_Q_REG
        if (tid_sg < DK_VEC) {
            const ACC_TYPE4 k_vec = CONVERT_KV_ACC4(k_ptr[tid_sg]);
            #pragma unroll
            for (int h = 0; h < MQ_GQA; ++h) {
                dot4[h] = mad(q_reg[h], k_vec, dot4[h]);
            }
        }
#else
        for (int k = tid_sg; k < DK_VEC; k += Q1_WG_SIZE) {
            const ACC_TYPE4 k_vec = CONVERT_KV_ACC4(k_ptr[k]);
            #pragma unroll
            for (int h = 0; h < MQ_GQA; ++h) {
                dot4[h] = mad(q_shared[h * DK_VEC + k], k_vec, dot4[h]);
            }
        }
#endif
#endif // FA_MQS_LEAN

        ACC_TYPE score[MQ_GQA];
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) {
#ifdef FA_MQS_LEAN
            const ACC_TYPE dot_partial = dotp[h];
#else
            const ACC_TYPE dot_partial = dot4[h].s0 + dot4[h].s1 + dot4[h].s2 + dot4[h].s3;
#endif
            ACC_TYPE s = sub_group_reduce_add(dot_partial) * scale;
            if (logit_softcap > 0.0f) {
                s = logit_softcap * tanh(s / logit_softcap);
            }
#ifdef FA_MQS_LEAN
            if (mask_one != NULL) {
                s += slope[h] * mask_v;
            } else
#endif
            if (mask_base[h] != NULL) {
                const global MASK_DATA_TYPE * mask_ptr = (const global MASK_DATA_TYPE *) mask_base[h];
                s += slope[h] * (ACC_TYPE) mask_ptr[k_idx];
            }
            score[h] = s;
        }

        ACC_TYPE p_h[MQ_GQA];
        ACC_TYPE sp_h[MQ_GQA];
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) {
            const ACC_TYPE m_new = max(m_i[h], score[h]);
            sp_h[h] = native_exp(m_i[h] - m_new);
            p_h[h]  = native_exp(score[h] - m_new);
            l_i[h]  = l_i[h] * sp_h[h] + p_h[h];
            m_i[h]  = m_new;
        }

#ifdef FA_MQS_VPRE
        #pragma unroll
        for (int i = 0; i < Q1V_DV_PER_THREAD; ++i) {
            if (tid_sg + i * Q1_WG_SIZE < DV_VEC) {
                #pragma unroll
                for (int h = 0; h < MQ_GQA; ++h) {
                    o_acc[h][i] = mad(p_h[h], v_pre[i], o_acc[h][i] * sp_h[h]);
                }
            }
        }
#else
        int idx = 0;
        for (int dv_idx = tid_sg; dv_idx < DV_VEC; dv_idx += Q1_WG_SIZE, ++idx) {
            const ACC_TYPE4 v_vec = CONVERT_KV_ACC4(fa_load_v4(v_ptr + dv_idx));
            #pragma unroll
            for (int h = 0; h < MQ_GQA; ++h) {
                o_acc[h][idx] = mad(p_h[h], v_vec, o_acc[h][idx] * sp_h[h]);
            }
        }
#endif
    }

    // per-h cross-subgroup merge
    __local ACC_TYPE  sg_m[MQ_GQA][MQ_NSG_SPLIT];
    __local ACC_TYPE  sg_l[MQ_GQA][MQ_NSG_SPLIT];
    __local ACC_TYPE4 sg_o[MQ_NSG_SPLIT][DV_VEC];

    if (tid_sg == 0) {
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) {
            sg_m[h][sgid] = m_i[h];
            sg_l[h][sgid] = l_i[h];
        }
    }

    #pragma unroll
    for (int h = 0; h < MQ_GQA; ++h) {
        {
            int idx = 0;
            for (int dv_idx = tid_sg; dv_idx < DV_VEC; dv_idx += Q1_WG_SIZE, ++idx) {
                sg_o[sgid][dv_idx] = o_acc[h][idx];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (sgid == 0) {
            const int head_idx = FA_MQS_HEAD_IDX(h);

            // fold per-subgroup (m, l) into split-level (m_c, l_c)
            ACC_TYPE m_c = sg_m[h][0];
            #pragma unroll
            for (int s = 1; s < MQ_NSG_SPLIT; ++s) {
                m_c = max(m_c, sg_m[h][s]);
            }
            ACC_TYPE l_c = 0.0f;
            #pragma unroll
            for (int s = 0; s < MQ_NSG_SPLIT; ++s) {
                l_c += sg_l[h][s] * native_exp(sg_m[h][s] - m_c);
            }

            const ulong rec_idx = ((((ulong) batch_idx * n_head + head_idx) * n_q + q_idx)
                                   * n_splits + split_idx);
            global float  * rec   = partial_void + rec_idx * record_stride;
            global float4 * rec_o = (global float4 *) (rec + 2);

            if (tid_sg == 0) {
                rec[0] = (float) m_c;
                rec[1] = (float) l_c;
            }
            // each thread writes its DV slice of the merged O.
            for (int dv_idx = tid_sg; dv_idx < DV_VEC; dv_idx += Q1_WG_SIZE) {
                ACC_TYPE4 o_merged = (ACC_TYPE4)(0.0f);
                #pragma unroll
                for (int s = 0; s < MQ_NSG_SPLIT; ++s) {
                    const ACC_TYPE alpha = native_exp(sg_m[h][s] - m_c);
                    o_merged = mad((ACC_TYPE4)(alpha), sg_o[s][dv_idx], o_merged);
                }
                rec_o[dv_idx] = o_merged;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// Cluster-parallel variant of _q1_vec_mq_split (the roofline kernel).
//
// Motivation (see notes/asus-x2-fa-decode-roofline-20260704.md): the baseline
// keeps ONE 256B K row in flight per subgroup (32 lanes cooperate on one
// position, serialized by the reduce+exp chain) and delivers only 23 GB/s of
// the measured 55.8 GB/s DRAM floor; the lane-per-position q1_split delivers
// 43.8 (78%) on the identical stream but pays gqa_ratio× K reads. This kernel
// takes q1_split's memory-level parallelism at MQ's read-once traffic:
//   - the 64-lane subgroup is split into FA_CL_NCL clusters of FA_CL_C lanes;
//   - each cluster owns its own KV position stream (positions strided by
//     FA_CL_NCL) with PRIVATE per-cluster online-softmax state -> FA_CL_NCL
//     independent K rows in flight per subgroup, no cross-cluster serial chain;
//   - within a cluster, lanes split DK for the dot (cluster-reduce via
//     sub_group_shuffle_xor, steps < FA_CL_C stay inside the cluster) and
//     split DV for o_acc (each lane owns dv indices {lic + FA_CL_C*i} — the
//     same slice for every position, so accumulation is lane-local);
//   - merge stage 1 folds the FA_CL_NCL cluster partials with cross-cluster
//     shuffles (distances >= FA_CL_C); stage 2 is the baseline cross-subgroup
//     LDS merge (o published by cluster 0's lanes, layout-identical to the
//     baseline's sg_o).
// The KV sweep runs a UNIFORM trip count (max over clusters) with a clamped
// row address + FA_M_INIT score on the tail — keeps every shuffle convergent
// (p = exp(FA_M_INIT - m) underflows to 0, so clamped-row reads are inert).
// Register cost vs baseline: o_acc grows from DV_VEC/64 to DV_VEC/FA_CL_C
// float4 per lane per head — FA_CL_C=8 / MQ_GQA=4 => 16 float4 (256B).
#undef FA_MQS_HEAD_IDX
#endif  // !FA_MQ_KIMG (q1_vec_mq_split, buffer form)

#if defined(HAS_SUBGROUP_SHUFFLE) && !defined(FA_MQ_SPLIT_ONLY)  // cluster reduce/merge needs shuffles; absent -> kernel dropped, dispatch falls back

#ifndef FA_CL_C
#define FA_CL_C 8
#endif
// Workgroups per gqa group (1 = one WG owns all MQ_GQA heads of a KV head).
#ifndef FA_HEAD_SUB
#define FA_HEAD_SUB 1
#endif

// The lane striping requires DK/DV to divide evenly across the cluster;
// otherwise (e.g. DK=40 with FA_CL_C=16 -> zero-size arrays) compile the
// kernel out — host soft-create falls back silently.
#if (DK_VEC % FA_CL_C) == 0 && (DV_VEC % FA_CL_C) == 0
#define FA_CL_NCL (Q1_WG_SIZE / FA_CL_C)   // clusters (position streams) per subgroup
#define FA_CL_DK  (DK_VEC / FA_CL_C)       // half4s of K per lane per row
#define FA_CL_DV  (DV_VEC / FA_CL_C)       // float4s of o_acc per lane per head

// FA_C8_NO_SG_PIN (host passes it on Adreno X1E): the explicit "half"
// sub-group attribute routes this fp16-heavy kernel to a slow fallback
// codegen path on the X1 compiler — hp-hamoa measured -20/-23% WITH the pin
// vs +17/+56% WITHOUT (tg@d8k/16k), correctness clean, because the 64*NSG
// launch geometry already yields sg=64 there. X2 KEEPS the pin: its driver
// picks a 128-wide wave without it and miscompiles full-subgroup reduces.
#ifdef FA_C8_NO_SG_PIN
#define FA_C8_SG_ATTR
#else
// REQD_FA_SG pins the HW subgroup on Intel (intel_reqd_sub_group_size(FA_SG),
// host passes -D FA_SG=32); empty on Adreno. REQD_SUBGROUP_SIZE_64 pins 64 on
// Adreno; empty on Intel. So both vendors get the correct pin for the c8
// cluster lane-math + full-subgroup reduces. dell-x64-hq Intel c8 enable
// (+119% per-op on Xe-LP post-rebase).
#define FA_C8_SG_ATTR REQD_FA_SG REQD_SUBGROUP_SIZE_64
#endif

FA_C8_SG_ATTR
__kernel void flash_attn_f32_f16_q1_vec_mq_split_c8(
    const global void * q_void, ulong q_offset,
#ifdef FA_K_IMG
    __read_only image1d_buffer_t k_img,
#else
    const global void * k_void, ulong k_offset,
#endif
    const global void * v_void, ulong v_offset,
    const float scale,
    const int n_q,
    const int n_kv,
    const int n_head,
    const ulong q_nb1, const ulong q_nb2, const ulong q_nb3,
    const ulong k_nb1, const ulong k_nb2, const ulong k_nb3,
    const ulong v_nb1, const ulong v_nb2, const ulong v_nb3,
    const float max_bias,
    const float m0,
    const float m1,
    const int n_head_log2,
    const float logit_softcap,
    const int n_head_kv,
    const global void * mask_void,
    const ulong mask_offset,
    const ulong mask_nb1,
    const ulong mask_nb2,
    const ulong mask_nb3,
    const int mask_ne2,
    const int mask_ne3,
    global float * partial_void,
    const int n_splits,
    const int kv_per_split
) {
    const int tid              = get_local_id(0);
    const int sgid             = tid / Q1_WG_SIZE;
    const int tid_sg           = tid % Q1_WG_SIZE;
    const int cl               = tid_sg / FA_CL_C;   // cluster id
    const int lic              = tid_sg % FA_CL_C;   // lane in cluster
    const int kvhead_batch_idx = get_global_id(1);
    const int split_q_idx      = get_global_id(2);
    const int split_idx        = split_q_idx % n_splits;
    const int q_idx            = split_q_idx / n_splits;

    // FA_HEAD_SUB > 1 splits the gqa group across that many workgroups, so a
    // gqa=8 model can run an MQ_GQA=4 kernel: half the per-head state per lane
    // (o_acc, m_i, l_i, slope) and twice the grid, at the cost of reading each
    // KV row FA_HEAD_SUB times. At FA_HEAD_SUB == 1 this is the original
    // indexing exactly.
    const int hgroups     = n_head_kv * FA_HEAD_SUB;
    const int batch_idx   = kvhead_batch_idx / hgroups;
    const int hg          = kvhead_batch_idx % hgroups;
    const int head_kv_idx = hg / FA_HEAD_SUB;
    const int head_sub    = hg % FA_HEAD_SUB;
#define FA_HEAD_IDX(h) (head_kv_idx * (MQ_GQA * FA_HEAD_SUB) + head_sub * MQ_GQA + (h))

    const int kv_start = split_idx * kv_per_split;
    const int kv_end   = min(kv_start + kv_per_split, n_kv);

    const ulong record_stride = (ulong) FA_PARTIAL_FLOATS;

    if (kv_start >= kv_end) {
        if (tid == 0) {
            #pragma unroll
            for (int h = 0; h < MQ_GQA; ++h) {
                const int head_idx = FA_HEAD_IDX(h);
                const ulong rec_idx = ((((ulong) batch_idx * n_head + head_idx) * n_q + q_idx)
                                       * n_splits + split_idx);
                global float * rec = partial_void + rec_idx * record_stride;
                rec[0] = FA_M_INIT;
                rec[1] = 0.0f;
            }
        }
        return;
    }

    const global char * q_base = (const global char *) q_void + q_offset;
#ifndef FA_K_IMG
    const global char * k_base = (const global char *) k_void + k_offset;
#endif
    const global char * v_base = (const global char *) v_void + v_offset;

    // Stage MQ_GQA Q rows in __local once (uniform across WG).
    __local ACC_TYPE4 q_shared[MQ_GQA * DK_VEC];
    for (int i = tid; i < MQ_GQA * DK_VEC; i += MQ_SPLIT_WG_SIZE) {
        const int h        = i / DK_VEC;
        const int k        = i % DK_VEC;
        const int head_idx = FA_HEAD_IDX(h);
        const ulong q_row_offset = batch_idx * q_nb3 + head_idx * q_nb2 + (ulong) q_idx * q_nb1;
        const global Q_DATA_TYPE4 * q_ptr = (const global Q_DATA_TYPE4 *) (q_base + q_row_offset);
        q_shared[h * DK_VEC + k] = CONVERT_Q_ACC4(q_ptr[k]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float slope[MQ_GQA];
    #pragma unroll
    for (int h = 0; h < MQ_GQA; ++h) {
        slope[h] = get_alibi_slope(max_bias, FA_HEAD_IDX(h), n_head_log2, m0, m1);
    }

#ifdef FA_CL_MASK_BCAST
    // At mask_ne2 == 1 every clustered head reads the same mask row, so keep
    // one base and load the element once per position instead of once per
    // head. Only a win where the saved dependent loads outweigh the extra
    // live value: +2.9/+4.2% at dk=64 MQ_GQA=8, but -4/-5% at dk=128 MQ_GQA=4
    // (private_mem 352 -> 368), hence the per-program gate.
    const global char * mask_base_b = NULL;
    if (mask_void != NULL) {
        mask_base_b = (const global char *) mask_void + mask_offset +
                      (batch_idx % mask_ne3) * mask_nb3 +
                      (ulong) q_idx * mask_nb1;
    }
    const int mask_bcast = mask_base_b != NULL && mask_ne2 == 1;
#else
    const global char * mask_base[MQ_GQA];
    if (mask_void != NULL) {
        const int mask_batch_idx = batch_idx % mask_ne3;
        const global char * mask_base_b = (const global char *) mask_void + mask_offset +
                                          mask_batch_idx * mask_nb3 +
                                          (ulong) q_idx * mask_nb1;
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) {
            const int head_idx      = FA_HEAD_IDX(h);
            const int mask_head_idx = head_idx % mask_ne2;
            mask_base[h] = mask_base_b + mask_head_idx * mask_nb2;
        }
    } else {
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) mask_base[h] = NULL;
    }
#endif

    // Per-CLUSTER online-softmax state (uniform across the cluster's lanes);
    // o_acc holds this lane's DV slice {lic + FA_CL_C*i}.
    ACC_TYPE4 o_acc[MQ_GQA][FA_CL_DV];
    ACC_TYPE  m_i[MQ_GQA];
    ACC_TYPE  l_i[MQ_GQA];
    #pragma unroll
    for (int h = 0; h < MQ_GQA; ++h) {
        m_i[h] = FA_M_INIT;
        l_i[h] = 0.0f;
        #pragma unroll
        for (int i = 0; i < FA_CL_DV; ++i) o_acc[h][i] = (ACC_TYPE4)(0.0f);
    }

    const int kv_len    = kv_end - kv_start;
    const int kv_per_sg = (kv_len + MQ_NSG_SPLIT - 1) / MQ_NSG_SPLIT;
    const int kv_lo     = kv_start + sgid * kv_per_sg;
    const int kv_hi     = min(kv_end, kv_lo + kv_per_sg);

    // Uniform trip count across the subgroup: every cluster runs n_iter
    // iterations; tail positions clamp the row address and drop the score to
    // FA_M_INIT so shuffles stay convergent and the contribution is exactly 0.
    const int n_iter = (kv_hi - kv_lo + FA_CL_NCL - 1) / FA_CL_NCL;
    const ulong kv_row_base = batch_idx * k_nb3 + head_kv_idx * k_nb2;
    const ulong v_row_base  = batch_idx * v_nb3 + head_kv_idx * v_nb2;

    for (int it = 0; it < n_iter; ++it) {
        const int k_idx = kv_lo + cl + it * FA_CL_NCL;
        const int valid = k_idx < kv_hi;
        const int k_safe = valid ? k_idx : (kv_hi - 1);

#ifdef FA_K_IMG
        const int k_px = (int) ((kv_row_base + (ulong) k_safe * k_nb1) >> 3);
#else
        const global KV_DATA_TYPE4 * k_ptr = (const global KV_DATA_TYPE4 *) (k_base + kv_row_base + (ulong) k_safe * k_nb1);
#endif
        const global KV_DATA_TYPE4 * v_ptr = (const global KV_DATA_TYPE4 *) (v_base + v_row_base  + (ulong) k_safe * v_nb1);

#ifdef FA_CL_MASK_BCAST
        // Issue the broadcast mask load with the K row so both are in flight.
        ACC_TYPE mask_val = (ACC_TYPE) 0.0f;
        if (mask_bcast) {
            mask_val = (ACC_TYPE) ((const global MASK_DATA_TYPE *) mask_base_b)[k_safe];
        }
#endif

#if FA_CL_DK == 1 && FA_CL_DV == 1
        // Single pass per head. At FA_CL_DK/DV == 1 each lane owns exactly one K and
        // one V quartet, so score/p/sp never need to be live for all MQ_GQA heads at
        // once, and the float4 dot accumulator collapses to a scalar. Same arithmetic,
        // same order within a head; heads are independent.
#ifdef FA_K_IMG
        const ACC_TYPE4 k_vec_1 = CONVERT_KV_ACC4(read_imageh(k_img, k_px + lic));
#else
        const ACC_TYPE4 k_vec_1 = CONVERT_KV_ACC4(k_ptr[lic]);
#endif
        const ACC_TYPE4 v_vec_1 = CONVERT_KV_ACC4(fa_load_v4(v_ptr + lic));

#if defined(FA_CL_MHRED) && MQ_GQA == 2 && FA_CL_C == 16
        // Multi-head fused cluster reduce, MQ_GQA=2 form: 2 values per lane fold
        // to 1 over 2 lanes (1 shuffle), three plain steps finish the 16-lane
        // sum, 1 shuffle expands both heads back -- 5 instead of 2*log2(16)=8.
        const int mh_b0 = lic & 1;

        ACC_TYPE mh_p[MQ_GQA];
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) {
            const ACC_TYPE4 d4 = mad(q_shared[h * DK_VEC + lic], k_vec_1, (ACC_TYPE4)(0.0f));
            mh_p[h] = d4.s0 + d4.s1 + d4.s2 + d4.s3;
        }
        ACC_TYPE mh_r1 = (mh_b0 ? mh_p[1] : mh_p[0]) +
                         sub_group_shuffle_xor(mh_b0 ? mh_p[0] : mh_p[1], 1);
        mh_r1 += sub_group_shuffle_xor(mh_r1, 2);
        mh_r1 += sub_group_shuffle_xor(mh_r1, 4);
        mh_r1 += sub_group_shuffle_xor(mh_r1, 8);

        ACC_TYPE mh_s[MQ_GQA];
        {
            const ACC_TYPE other = sub_group_shuffle_xor(mh_r1, 1);
            mh_s[0] = mh_b0 ? other  : mh_r1;
            mh_s[1] = mh_b0 ? mh_r1  : other;
        }
#endif

#if defined(FA_CL_MHRED) && MQ_GQA == 4 && FA_CL_C == 16
        // Multi-head fused cluster reduce, MQ_GQA=4 form. Same halving butterfly
        // as the MQ_GQA=8 case: 4 values per lane fold to 1 over 4 lanes (2+1
        // shuffles), two plain steps finish the 16-lane sum, and 3 shuffles
        // expand every head back to every lane -- 8 instead of MQ_GQA*log2(C)=16.
        // Rounds run in increasing xor distance, so each head's summation tree is
        // pairwise identical to the per-head butterfly's and the scores are
        // bit-identical.
        const int mh_b0 = lic & 1;
        const int mh_b1 = lic & 2;

        ACC_TYPE mh_p[MQ_GQA];
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) {
            const ACC_TYPE4 d4 = mad(q_shared[h * DK_VEC + lic], k_vec_1, (ACC_TYPE4)(0.0f));
            mh_p[h] = d4.s0 + d4.s1 + d4.s2 + d4.s3;
        }

        ACC_TYPE mh_r2[2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const ACC_TYPE keep = mh_b0 ? mh_p[j + 2] : mh_p[j];
            const ACC_TYPE send = mh_b0 ? mh_p[j]     : mh_p[j + 2];
            mh_r2[j] = keep + sub_group_shuffle_xor(send, 1);
        }
        ACC_TYPE mh_r1 = (mh_b1 ? mh_r2[1] : mh_r2[0]) +
                         sub_group_shuffle_xor(mh_b1 ? mh_r2[0] : mh_r2[1], 2);
        mh_r1 += sub_group_shuffle_xor(mh_r1, 4);
        mh_r1 += sub_group_shuffle_xor(mh_r1, 8);

        ACC_TYPE mh_e2[2];
        {
            const ACC_TYPE other = sub_group_shuffle_xor(mh_r1, 2);
            mh_e2[0] = mh_b1 ? other  : mh_r1;
            mh_e2[1] = mh_b1 ? mh_r1  : other;
        }
        ACC_TYPE mh_s[MQ_GQA];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const ACC_TYPE other = sub_group_shuffle_xor(mh_e2[j], 1);
            mh_s[j]     = mh_b0 ? other     : mh_e2[j];
            mh_s[j + 2] = mh_b0 ? mh_e2[j]  : other;
        }
#endif

#if defined(FA_CL_MHRED) && MQ_GQA == 8 && FA_CL_C == 16
        // Multi-head fused cluster reduce.
        //
        // The per-head loop below runs MQ_GQA independent all-reduces over
        // FA_CL_C lanes = MQ_GQA * log2(FA_CL_C) = 32 shuffles per KV row,
        // against 16 bytes of KV read. Folding them into one halving butterfly
        // -- each round halves the values a lane carries while doubling the
        // lane span -- costs 4+2+1+1 = 8 shuffles to reduce to one head per
        // lane and 1+2+4 = 7 to expand every head back to every lane: 15
        // instead of 32.
        //
        // The rounds run in INCREASING xor distance so each head's summation
        // tree is pairwise identical to the per-head butterfly's (distance 1,
        // then 2, 4, 8). Same operand order => bit-identical scores, not just
        // mathematically equivalent ones.
        const int mh_b0 = lic & 1;
        const int mh_b1 = lic & 2;
        const int mh_b2 = lic & 4;

        ACC_TYPE mh_p[MQ_GQA];
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) {
            const ACC_TYPE4 d4 = mad(q_shared[h * DK_VEC + lic], k_vec_1, (ACC_TYPE4)(0.0f));
            mh_p[h] = d4.s0 + d4.s1 + d4.s2 + d4.s3;
        }

        // Reduce 8 -> 4 -> 2 -> 1 values per lane, then one plain step to close
        // the distance-8 pair, whose two lanes hold the same head.
        ACC_TYPE mh_r4[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const ACC_TYPE keep = mh_b0 ? mh_p[j + 4] : mh_p[j];
            const ACC_TYPE send = mh_b0 ? mh_p[j]     : mh_p[j + 4];
            mh_r4[j] = keep + sub_group_shuffle_xor(send, 1);
        }
        ACC_TYPE mh_r2[2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const ACC_TYPE keep = mh_b1 ? mh_r4[j + 2] : mh_r4[j];
            const ACC_TYPE send = mh_b1 ? mh_r4[j]     : mh_r4[j + 2];
            mh_r2[j] = keep + sub_group_shuffle_xor(send, 2);
        }
        ACC_TYPE mh_r1 = (mh_b2 ? mh_r2[1] : mh_r2[0]) +
                         sub_group_shuffle_xor(mh_b2 ? mh_r2[0] : mh_r2[1], 4);
        mh_r1 += sub_group_shuffle_xor(mh_r1, 8);

        // Expand: mirror the reduce, doubling the values a lane carries.
        ACC_TYPE mh_e2[2];
        {
            const ACC_TYPE other = sub_group_shuffle_xor(mh_r1, 4);
            mh_e2[0] = mh_b2 ? other : mh_r1;
            mh_e2[1] = mh_b2 ? mh_r1 : other;
        }
        ACC_TYPE mh_e4[4];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const ACC_TYPE other = sub_group_shuffle_xor(mh_e2[j], 2);
            mh_e4[j]     = mh_b1 ? other    : mh_e2[j];
            mh_e4[j + 2] = mh_b1 ? mh_e2[j] : other;
        }
        ACC_TYPE mh_s[MQ_GQA];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const ACC_TYPE other = sub_group_shuffle_xor(mh_e4[j], 1);
            mh_s[j]     = mh_b0 ? other    : mh_e4[j];
            mh_s[j + 4] = mh_b0 ? mh_e4[j] : other;
        }
#endif

        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) {
#if defined(FA_CL_MHRED) && (MQ_GQA == 8 || MQ_GQA == 4 || MQ_GQA == 2) && FA_CL_C == 16
            ACC_TYPE s = mh_s[h];
#else
            const ACC_TYPE4 d4 = mad(q_shared[h * DK_VEC + lic], k_vec_1, (ACC_TYPE4)(0.0f));
            ACC_TYPE s = d4.s0 + d4.s1 + d4.s2 + d4.s3;
            #pragma unroll
            for (int step = 1; step < FA_CL_C; step <<= 1) {
                s += sub_group_shuffle_xor(s, step);
            }
#endif
            s *= scale;
            if (logit_softcap > 0.0f) {
                s = logit_softcap * tanh(s / logit_softcap);
            }
#ifdef FA_CL_MASK_BCAST
            if (mask_bcast) {
                s += slope[h] * mask_val;
            } else if (mask_base_b != NULL) {
                const int mask_head_idx = (FA_HEAD_IDX(h)) % mask_ne2;
                const global MASK_DATA_TYPE * mask_ptr =
                    (const global MASK_DATA_TYPE *) (mask_base_b + mask_head_idx * mask_nb2);
                s += slope[h] * (ACC_TYPE) mask_ptr[k_safe];
            }
#else
            if (mask_base[h] != NULL) {
                const global MASK_DATA_TYPE * mask_ptr = (const global MASK_DATA_TYPE *) mask_base[h];
                s += slope[h] * (ACC_TYPE) mask_ptr[k_safe];
            }
#endif
            const ACC_TYPE sc    = valid ? s : FA_M_INIT;
            const ACC_TYPE m_new = max(m_i[h], sc);
            const ACC_TYPE sp    = native_exp(m_i[h] - m_new);
            const ACC_TYPE p     = native_exp(sc - m_new);
            l_i[h] = l_i[h] * sp + p;
            m_i[h] = m_new;
            o_acc[h][0] = mad(p, v_vec_1, o_acc[h][0] * sp);
        }
#else
#ifdef FA_CL_VPRE
        // Issue this row's V loads now, beside K: they do not depend on the score, and left at the
        // bottom of the iteration their latency sits behind the whole dot/reduce/exp chain.
        // Held as raw half4 until use; the arithmetic is unchanged.
        KV_DATA_TYPE4 v_pre[FA_CL_DV];
        #pragma unroll
        for (int i = 0; i < FA_CL_DV; ++i) v_pre[i] = fa_load_v4(v_ptr + lic + FA_CL_C * i);
#endif
        // Dot: this lane covers DK elements {lic + FA_CL_C*i} of the cluster's row.
        ACC_TYPE4 dot4[MQ_GQA];
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) dot4[h] = (ACC_TYPE4)(0.0f);
        #pragma unroll
        for (int i = 0; i < FA_CL_DK; ++i) {
            const int kk = lic + FA_CL_C * i;
#ifdef FA_K_IMG
            const ACC_TYPE4 k_vec = CONVERT_KV_ACC4(read_imageh(k_img, k_px + kk));
#else
            const ACC_TYPE4 k_vec = CONVERT_KV_ACC4(k_ptr[kk]);
#endif
            #pragma unroll
            for (int h = 0; h < MQ_GQA; ++h) {
                dot4[h] = mad(q_shared[h * DK_VEC + kk], k_vec, dot4[h]);
            }
        }

        // Cluster-reduce (xor steps < FA_CL_C stay inside the cluster) + score.
#if defined(FA_CL_MHRED) && MQ_GQA == 4 && FA_CL_C == 16
        // Same halving butterfly as the FA_CL_DK==1 path, but fed from the
        // multi-quartet dot accumulator, so it also covers DK=128 (FA_CL_DK=2)
        // where that fast path does not apply. 8 shuffles per KV row instead of
        // MQ_GQA*log2(FA_CL_C)=16, rounds in increasing xor distance so each
        // head's summation tree — and therefore the score — is unchanged.
        const int mh_b0 = lic & 1;
        const int mh_b1 = lic & 2;

        ACC_TYPE mh_p[MQ_GQA];
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) {
            mh_p[h] = dot4[h].s0 + dot4[h].s1 + dot4[h].s2 + dot4[h].s3;
        }
        ACC_TYPE mh_r2[2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const ACC_TYPE keep = mh_b0 ? mh_p[j + 2] : mh_p[j];
            const ACC_TYPE send = mh_b0 ? mh_p[j]     : mh_p[j + 2];
            mh_r2[j] = keep + sub_group_shuffle_xor(send, 1);
        }
        ACC_TYPE mh_r1 = (mh_b1 ? mh_r2[1] : mh_r2[0]) +
                         sub_group_shuffle_xor(mh_b1 ? mh_r2[0] : mh_r2[1], 2);
        mh_r1 += sub_group_shuffle_xor(mh_r1, 4);
        mh_r1 += sub_group_shuffle_xor(mh_r1, 8);

        ACC_TYPE mh_e2[2];
        {
            const ACC_TYPE other = sub_group_shuffle_xor(mh_r1, 2);
            mh_e2[0] = mh_b1 ? other : mh_r1;
            mh_e2[1] = mh_b1 ? mh_r1 : other;
        }
        ACC_TYPE mh_sg[MQ_GQA];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const ACC_TYPE other = sub_group_shuffle_xor(mh_e2[j], 1);
            mh_sg[j]     = mh_b0 ? other     : mh_e2[j];
            mh_sg[j + 2] = mh_b0 ? mh_e2[j]  : other;
        }
#endif
        ACC_TYPE score[MQ_GQA];
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) {
#if defined(FA_CL_MHRED) && MQ_GQA == 4 && FA_CL_C == 16
            ACC_TYPE s = mh_sg[h];
#else
            ACC_TYPE s = dot4[h].s0 + dot4[h].s1 + dot4[h].s2 + dot4[h].s3;
            #pragma unroll
            for (int step = 1; step < FA_CL_C; step <<= 1) {
                s += sub_group_shuffle_xor(s, step);
            }
#endif
            s *= scale;
            if (logit_softcap > 0.0f) {
                s = logit_softcap * tanh(s / logit_softcap);
            }
#ifdef FA_CL_MASK_BCAST
            if (mask_bcast) {
                s += slope[h] * mask_val;
            } else if (mask_base_b != NULL) {
                const int mask_head_idx = (FA_HEAD_IDX(h)) % mask_ne2;
                const global MASK_DATA_TYPE * mask_ptr =
                    (const global MASK_DATA_TYPE *) (mask_base_b + mask_head_idx * mask_nb2);
                s += slope[h] * (ACC_TYPE) mask_ptr[k_safe];
            }
#else
            if (mask_base[h] != NULL) {
                const global MASK_DATA_TYPE * mask_ptr = (const global MASK_DATA_TYPE *) mask_base[h];
                s += slope[h] * (ACC_TYPE) mask_ptr[k_safe];
            }
#endif
            score[h] = valid ? s : FA_M_INIT;
        }

        // Per-cluster online update — identical math to the baseline, but the
        // serial chain is per cluster (depth n_iter, not kv_per_sg).
        ACC_TYPE p_h[MQ_GQA];
        ACC_TYPE sp_h[MQ_GQA];
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) {
            const ACC_TYPE m_new = max(m_i[h], score[h]);
            sp_h[h] = native_exp(m_i[h] - m_new);
            p_h[h]  = native_exp(score[h] - m_new);
            l_i[h]  = l_i[h] * sp_h[h] + p_h[h];
            m_i[h]  = m_new;
        }

        // V accumulate on this lane's DV slice (p = 0 on tail -> inert).
        #pragma unroll
        for (int i = 0; i < FA_CL_DV; ++i) {
#ifdef FA_CL_VPRE
            const ACC_TYPE4 v_vec = CONVERT_KV_ACC4(v_pre[i]);
#else
            const ACC_TYPE4 v_vec = CONVERT_KV_ACC4(fa_load_v4(v_ptr + lic + FA_CL_C * i));
#endif
            #pragma unroll
            for (int h = 0; h < MQ_GQA; ++h) {
                o_acc[h][i] = mad(p_h[h], v_vec, o_acc[h][i] * sp_h[h]);
            }
        }
#endif
    }

    // Merge stage 1: fold the FA_CL_NCL cluster partials inside the subgroup.
    // Lanes with equal lic across clusters hold the SAME dv slice, so a
    // cross-cluster xor-reduce (distances FA_CL_C..Q1_WG_SIZE/2) sums o
    // slice-wise; m/l fold the same way. All shuffles are subgroup-convergent.
    #pragma unroll
    for (int h = 0; h < MQ_GQA; ++h) {
        ACC_TYPE m_c = m_i[h];
        #pragma unroll
        for (int step = FA_CL_C; step < Q1_WG_SIZE; step <<= 1) {
            m_c = max(m_c, sub_group_shuffle_xor(m_c, step));
        }
        const ACC_TYPE alpha = native_exp(m_i[h] - m_c);
        ACC_TYPE l_c = l_i[h] * alpha;
        #pragma unroll
        for (int step = FA_CL_C; step < Q1_WG_SIZE; step <<= 1) {
            l_c += sub_group_shuffle_xor(l_c, step);
        }
        #pragma unroll
        for (int i = 0; i < FA_CL_DV; ++i) {
            ACC_TYPE4 o = o_acc[h][i] * alpha;
            #pragma unroll
            for (int step = FA_CL_C; step < Q1_WG_SIZE; step <<= 1) {
                o.s0 += sub_group_shuffle_xor(o.s0, step);
                o.s1 += sub_group_shuffle_xor(o.s1, step);
                o.s2 += sub_group_shuffle_xor(o.s2, step);
                o.s3 += sub_group_shuffle_xor(o.s3, step);
            }
            o_acc[h][i] = o;
        }
        m_i[h] = m_c;
        l_i[h] = l_c;
    }

    // Merge stage 2: baseline cross-subgroup LDS merge. Cluster 0's lanes hold
    // the subgroup's merged o (dv indices {lic + FA_CL_C*i}) — same sg_o layout
    // and fold loop as q1_vec_mq_split.
    __local ACC_TYPE  sg_m[MQ_GQA][MQ_NSG_SPLIT];
    __local ACC_TYPE  sg_l[MQ_GQA][MQ_NSG_SPLIT];
    __local ACC_TYPE4 sg_o[MQ_NSG_SPLIT][DV_VEC];

    if (tid_sg == 0) {
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) {
            sg_m[h][sgid] = m_i[h];
            sg_l[h][sgid] = l_i[h];
        }
    }

    #pragma unroll
    for (int h = 0; h < MQ_GQA; ++h) {
        if (cl == 0) {
            #pragma unroll
            for (int i = 0; i < FA_CL_DV; ++i) {
                sg_o[sgid][lic + FA_CL_C * i] = o_acc[h][i];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (sgid == 0) {
            const int head_idx = FA_HEAD_IDX(h);

            ACC_TYPE m_c = sg_m[h][0];
            #pragma unroll
            for (int s = 1; s < MQ_NSG_SPLIT; ++s) {
                m_c = max(m_c, sg_m[h][s]);
            }
            ACC_TYPE l_c = 0.0f;
            #pragma unroll
            for (int s = 0; s < MQ_NSG_SPLIT; ++s) {
                l_c += sg_l[h][s] * native_exp(sg_m[h][s] - m_c);
            }

            const ulong rec_idx = ((((ulong) batch_idx * n_head + head_idx) * n_q + q_idx)
                                   * n_splits + split_idx);
            global float  * rec   = partial_void + rec_idx * record_stride;
            global float4 * rec_o = (global float4 *) (rec + 2);

            if (tid_sg == 0) {
                rec[0] = (float) m_c;
                rec[1] = (float) l_c;
            }
            for (int dv_idx = tid_sg; dv_idx < DV_VEC; dv_idx += Q1_WG_SIZE) {
                ACC_TYPE4 o_merged = (ACC_TYPE4)(0.0f);
                #pragma unroll
                for (int s = 0; s < MQ_NSG_SPLIT; ++s) {
                    const ACC_TYPE alpha = native_exp(sg_m[h][s] - m_c);
                    o_merged = mad((ACC_TYPE4)(alpha), sg_o[s][dv_idx], o_merged);
                }
                rec_o[dv_idx] = o_merged;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

#endif  // DK_VEC/DV_VEC divisible by FA_CL_C
#endif  // HAS_SUBGROUP_SHUFFLE (q1_vec_mq_split_c8)

// ---------------------------------------------------------------------------
// flash_attn_f32_f16_q1_ppb — position-parallel, block-softmax decode FA.
//
// Motivation (VTune console 2026-07-06): the c8 cluster kernel is FP-ALU-
// instruction-bound (~78% SP-float, ~5% memory) and issues ~6x the FP ops of
// SYCL's fattn-tile for the same FLOPs. Two causes: (1) DK is split across the
// FA_CL_C cluster lanes, forcing a per-position shuffle-reduce for the KQ dot;
// (2) online-softmax rescales o_acc EVERY KV position. SYCL avoids both by
// splitting KV *positions* across lanes (full-DK dot per lane, no reduce) and
// doing ONE softmax + rescale per position block.
//
// This kernel mirrors SYCL's structure on a single 32-wide subgroup / WG:
//   Phase 1 (KQ, position-parallel): lane L computes the FULL-DK dot for KV
//     position (kb+L) for all MQ_GQA heads — no cross-lane reduce.
//   Phase 2 (softmax, once per block): block-max via one subgroup reduce per
//     head, update running (m,l), rescale o_acc ONCE per FA_SG-position block.
//   Phase 3 (VKQ, DV-parallel): lane L owns DV slice {L} (DV_VEC==FA_SG), loops
//     over the block's positions reading probs from SLM + V — accumulates its
//     own float4 slice, so o_acc is 1 float4/head/lane (no spill).
// Partial-record output format is identical to _c8 (m, l, full-DV o), so the
// existing FD merge kernel combines splits unchanged. One subgroup per WG:
// occupancy comes from the FD KV-split (n_splits), not intra-WG subgroups.
// Requires DV_VEC == DK_VEC == FA_SG (DK=DV=128, FA_SG=32). Env-gated in host.
#if defined(HAS_SUBGROUP_SHUFFLE) && (DV_VEC == FA_SG) && (DK_VEC == FA_SG)
REQD_FA_SG
#undef FA_HEAD_IDX
__kernel void flash_attn_f32_f16_q1_ppb(
    const global void * q_void, ulong q_offset,
    const global void * k_void, ulong k_offset,
    const global void * v_void, ulong v_offset,
    const float scale,
    const int n_q,
    const int n_kv,
    const int n_head,
    const ulong q_nb1, const ulong q_nb2, const ulong q_nb3,
    const ulong k_nb1, const ulong k_nb2, const ulong k_nb3,
    const ulong v_nb1, const ulong v_nb2, const ulong v_nb3,
    const float max_bias,
    const float m0,
    const float m1,
    const int n_head_log2,
    const float logit_softcap,
    const int n_head_kv,
    const global void * mask_void,
    const ulong mask_offset,
    const ulong mask_nb1,
    const ulong mask_nb2,
    const ulong mask_nb3,
    const int mask_ne2,
    const int mask_ne3,
    global float * partial_void,
    const int n_splits,
    const int kv_per_split
) {
    const int lane             = get_local_id(0);   // 0..FA_SG-1 (one subgroup/WG)
    const int kvhead_batch_idx = get_global_id(1);
    const int split_q_idx      = get_global_id(2);
    const int split_idx        = split_q_idx % n_splits;
    const int q_idx            = split_q_idx / n_splits;

    const int batch_idx   = kvhead_batch_idx / n_head_kv;
    const int head_kv_idx = kvhead_batch_idx % n_head_kv;

    const int kv_start = split_idx * kv_per_split;
    const int kv_end   = min(kv_start + kv_per_split, n_kv);

    const ulong record_stride = (ulong) FA_PARTIAL_FLOATS;

    if (kv_start >= kv_end) {
        if (lane == 0) {
            #pragma unroll
            for (int h = 0; h < MQ_GQA; ++h) {
                const int head_idx = head_kv_idx * MQ_GQA + h;
                const ulong rec_idx = ((((ulong) batch_idx * n_head + head_idx) * n_q + q_idx)
                                       * n_splits + split_idx);
                global float * rec = partial_void + rec_idx * record_stride;
                rec[0] = FA_M_INIT;
                rec[1] = 0.0f;
            }
        }
        return;
    }

    const global char * q_base = (const global char *) q_void + q_offset;
    const global char * k_base = (const global char *) k_void + k_offset;
    const global char * v_base = (const global char *) v_void + v_offset;

    __local ACC_TYPE4 q_shared[MQ_GQA * DK_VEC];
    for (int i = lane; i < MQ_GQA * DK_VEC; i += FA_SG) {
        const int h        = i / DK_VEC;
        const int k        = i % DK_VEC;
        const int head_idx = head_kv_idx * MQ_GQA + h;
        const ulong q_row_offset = batch_idx * q_nb3 + head_idx * q_nb2 + (ulong) q_idx * q_nb1;
        const global Q_DATA_TYPE4 * q_ptr = (const global Q_DATA_TYPE4 *) (q_base + q_row_offset);
        q_shared[h * DK_VEC + k] = CONVERT_Q_ACC4(q_ptr[k]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float slope[MQ_GQA];
    #pragma unroll
    for (int h = 0; h < MQ_GQA; ++h) {
        slope[h] = get_alibi_slope(max_bias, head_kv_idx * MQ_GQA + h, n_head_log2, m0, m1);
    }

    const global char * mask_base[MQ_GQA];
    if (mask_void != NULL) {
        const int mask_batch_idx = batch_idx % mask_ne3;
        const global char * mask_base_b = (const global char *) mask_void + mask_offset +
                                          mask_batch_idx * mask_nb3 +
                                          (ulong) q_idx * mask_nb1;
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) {
            const int head_idx      = head_kv_idx * MQ_GQA + h;
            const int mask_head_idx = head_idx % mask_ne2;
            mask_base[h] = mask_base_b + mask_head_idx * mask_nb2;
        }
    } else {
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) mask_base[h] = NULL;
    }

    // Per-head online state (uniform across lanes); o_acc holds this lane's
    // DV slice {lane} (one float4 since DV_VEC == FA_SG).
    ACC_TYPE  m_i[MQ_GQA];
    ACC_TYPE  l_i[MQ_GQA];
    ACC_TYPE4 o_acc[MQ_GQA];
    #pragma unroll
    for (int h = 0; h < MQ_GQA; ++h) {
        m_i[h]   = FA_M_INIT;
        l_i[h]   = 0.0f;
        o_acc[h] = (ACC_TYPE4)(0.0f);
    }

    // Shared probabilities for a block of FA_SG positions (lane p -> position kb+p).
    __local ACC_TYPE l_prob[FA_SG][MQ_GQA];

    const ulong kv_row_base = batch_idx * k_nb3 + head_kv_idx * k_nb2;
    const ulong v_row_base  = batch_idx * v_nb3 + head_kv_idx * v_nb2;

    for (int kb = kv_start; kb < kv_end; kb += FA_SG) {
        const int p_idx  = kb + lane;
        const int valid  = p_idx < kv_end;
        const int p_safe = valid ? p_idx : (kv_end - 1);

        // Phase 1: full-DK dot for THIS lane's position, all heads (no reduce).
        const global KV_DATA_TYPE4 * k_ptr =
            (const global KV_DATA_TYPE4 *) (k_base + kv_row_base + (ulong) p_safe * k_nb1);
        ACC_TYPE score[MQ_GQA];
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) {
            ACC_TYPE4 acc4 = (ACC_TYPE4)(0.0f);
            #pragma unroll
            for (int k = 0; k < DK_VEC; ++k) {
                acc4 = mad(q_shared[h * DK_VEC + k], CONVERT_KV_ACC4(k_ptr[k]), acc4);
            }
            ACC_TYPE s = (acc4.s0 + acc4.s1 + acc4.s2 + acc4.s3) * scale;
            if (logit_softcap > 0.0f) {
                s = logit_softcap * tanh(s / logit_softcap);
            }
            if (mask_base[h] != NULL) {
                const global MASK_DATA_TYPE * mask_ptr = (const global MASK_DATA_TYPE *) mask_base[h];
                s += slope[h] * (ACC_TYPE) mask_ptr[p_safe];
            }
            score[h] = valid ? s : FA_M_INIT;
        }

        // Phase 2: block-max + running-softmax update; rescale o ONCE per block.
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) {
            ACC_TYPE bmax = score[h];
            #pragma unroll
            for (int step = 1; step < FA_SG; step <<= 1) {
                bmax = max(bmax, sub_group_shuffle_xor(bmax, step));
            }
            const ACC_TYPE m_new = max(m_i[h], bmax);
            const ACC_TYPE resc  = native_exp(m_i[h] - m_new);
            const ACC_TYPE p      = native_exp(score[h] - m_new);   // 0 on tail (score=M_INIT)
            ACC_TYPE bsum = p;
            #pragma unroll
            for (int step = 1; step < FA_SG; step <<= 1) {
                bsum += sub_group_shuffle_xor(bsum, step);
            }
            o_acc[h] *= resc;
            l_i[h]    = l_i[h] * resc + bsum;
            m_i[h]    = m_new;
            l_prob[lane][h] = p;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Phase 3: DV-split accumulate over the block's positions (lane owns slice {lane}).
        const int blk = min(FA_SG, kv_end - kb);
        for (int j = 0; j < blk; ++j) {
            const int pj = kb + j;
            const global KV_DATA_TYPE4 * v_ptr =
                (const global KV_DATA_TYPE4 *) (v_base + v_row_base + (ulong) pj * v_nb1);
            const ACC_TYPE4 v_vec = CONVERT_KV_ACC4(fa_load_v4(v_ptr + lane));
            #pragma unroll
            for (int h = 0; h < MQ_GQA; ++h) {
                o_acc[h] = mad((ACC_TYPE4)(l_prob[j][h]), v_vec, o_acc[h]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);  // before next block overwrites l_prob
    }

    // Partial records: one per head. m/l uniform (lane 0 writes); o DV-split.
    #pragma unroll
    for (int h = 0; h < MQ_GQA; ++h) {
        const int head_idx = head_kv_idx * MQ_GQA + h;
        const ulong rec_idx = ((((ulong) batch_idx * n_head + head_idx) * n_q + q_idx)
                               * n_splits + split_idx);
        global float  * rec   = partial_void + rec_idx * record_stride;
        global float4 * rec_o = (global float4 *) (rec + 2);
        if (lane == 0) {
            rec[0] = (float) m_i[h];
            rec[1] = (float) l_i[h];
        }
        rec_o[lane] = o_acc[h];
    }
}
#endif  // HAS_SUBGROUP_SHUFFLE && DV_VEC==FA_SG && DK_VEC==FA_SG (q1_ppb)

// ---------------------------------------------------------------------------
// flash_attn_f32_f16_q1_ppb4 — wider-WG variant of _q1_ppb: 4 subgroups / WG,
// head-split. Same position-parallel block-softmax math as _q1_ppb, but a WG
// holds FA_PPB_NSG(=4) subgroups and each subgroup OWNS a disjoint slice of
// MQ_GQA heads (HPS = MQ_GQA / FA_PPB_NSG). Every head still lives entirely in
// one subgroup, so the block-softmax reduces stay intra-subgroup (no cross-
// subgroup sync). The point is OCCUPANCY: _q1_ppb's per-WG q_shared (the SLM
// occupancy limiter) is now SHARED by 4 subgroups instead of carried by four
// separate 1-subgroup WGs, so the same SLM budget keeps ~4x the subgroups
// resident (targets the VTune 23%->~36% occupancy gap vs SYCL's 4-subgroup WG).
// K/V are read from DRAM per subgroup as in _q1_ppb; the cross-subgroup reads
// hit identical addresses (K/V are head-independent under GQA) so L3 absorbs
// the duplication — no SLM K/V staging needed. Requires MQ_GQA % FA_PPB_NSG==0
// (MQ_GQA=8 -> HPS=2). WG = FA_PPB_NSG * FA_SG = 128. Env-gated in host.
#if defined(HAS_SUBGROUP_SHUFFLE) && (DV_VEC == FA_SG) && (DK_VEC == FA_SG) && (MQ_GQA % FA_PPB_NSG == 0) && (MQ_GQA >= FA_PPB_NSG)
REQD_FA_SG
__kernel void flash_attn_f32_f16_q1_ppb4(
    const global void * q_void, ulong q_offset,
    const global void * k_void, ulong k_offset,
    const global void * v_void, ulong v_offset,
    const float scale,
    const int n_q,
    const int n_kv,
    const int n_head,
    const ulong q_nb1, const ulong q_nb2, const ulong q_nb3,
    const ulong k_nb1, const ulong k_nb2, const ulong k_nb3,
    const ulong v_nb1, const ulong v_nb2, const ulong v_nb3,
    const float max_bias,
    const float m0,
    const float m1,
    const int n_head_log2,
    const float logit_softcap,
    const int n_head_kv,
    const global void * mask_void,
    const ulong mask_offset,
    const ulong mask_nb1,
    const ulong mask_nb2,
    const ulong mask_nb3,
    const int mask_ne2,
    const int mask_ne3,
    global float * partial_void,
    const int n_splits,
    const int kv_per_split
) {
    #define FA_PPB_HPS (MQ_GQA / FA_PPB_NSG)
    const int tid              = get_local_id(0);   // 0..FA_PPB_NSG*FA_SG-1
    const int sgid             = tid / FA_SG;       // 0..FA_PPB_NSG-1 (which subgroup)
    const int lane             = tid % FA_SG;       // 0..FA_SG-1 (lane within subgroup)
    const int kvhead_batch_idx = get_global_id(1);
    const int split_q_idx      = get_global_id(2);
    const int split_idx        = split_q_idx % n_splits;
    const int q_idx            = split_q_idx / n_splits;

    const int batch_idx   = kvhead_batch_idx / n_head_kv;
    const int head_kv_idx = kvhead_batch_idx % n_head_kv;

    const int kv_start = split_idx * kv_per_split;
    const int kv_end   = min(kv_start + kv_per_split, n_kv);

    const ulong record_stride = (ulong) FA_PARTIAL_FLOATS;

    if (kv_start >= kv_end) {
        // Each subgroup inits records for its HPS heads (lane 0 writes).
        if (lane == 0) {
            #pragma unroll
            for (int hh = 0; hh < FA_PPB_HPS; ++hh) {
                const int h        = sgid * FA_PPB_HPS + hh;
                const int head_idx = head_kv_idx * MQ_GQA + h;
                const ulong rec_idx = ((((ulong) batch_idx * n_head + head_idx) * n_q + q_idx)
                                       * n_splits + split_idx);
                global float * rec = partial_void + rec_idx * record_stride;
                rec[0] = FA_M_INIT;
                rec[1] = 0.0f;
            }
        }
        return;
    }

    const global char * q_base = (const global char *) q_void + q_offset;
    const global char * k_base = (const global char *) k_void + k_offset;
    const global char * v_base = (const global char *) v_void + v_offset;

    // q_shared holds ALL MQ_GQA heads (one copy per WG, loaded by all subgroups).
    __local ACC_TYPE4 q_shared[MQ_GQA * DK_VEC];
    for (int i = tid; i < MQ_GQA * DK_VEC; i += FA_PPB_NSG * FA_SG) {
        const int h        = i / DK_VEC;
        const int k        = i % DK_VEC;
        const int head_idx = head_kv_idx * MQ_GQA + h;
        const ulong q_row_offset = batch_idx * q_nb3 + head_idx * q_nb2 + (ulong) q_idx * q_nb1;
        const global Q_DATA_TYPE4 * q_ptr = (const global Q_DATA_TYPE4 *) (q_base + q_row_offset);
        q_shared[h * DK_VEC + k] = CONVERT_Q_ACC4(q_ptr[k]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // This subgroup's HPS heads only.
    float slope[FA_PPB_HPS];
    const global char * mask_base[FA_PPB_HPS];
    const global char * mask_base_b = NULL;
    if (mask_void != NULL) {
        const int mask_batch_idx = batch_idx % mask_ne3;
        mask_base_b = (const global char *) mask_void + mask_offset +
                      mask_batch_idx * mask_nb3 + (ulong) q_idx * mask_nb1;
    }
    #pragma unroll
    for (int hh = 0; hh < FA_PPB_HPS; ++hh) {
        const int h        = sgid * FA_PPB_HPS + hh;
        const int head_idx = head_kv_idx * MQ_GQA + h;
        slope[hh] = get_alibi_slope(max_bias, head_idx, n_head_log2, m0, m1);
        mask_base[hh] = (mask_base_b != NULL) ? (mask_base_b + (head_idx % mask_ne2) * mask_nb2) : NULL;
    }

    ACC_TYPE  m_i[FA_PPB_HPS];
    ACC_TYPE  l_i[FA_PPB_HPS];
    ACC_TYPE4 o_acc[FA_PPB_HPS];
    #pragma unroll
    for (int hh = 0; hh < FA_PPB_HPS; ++hh) {
        m_i[hh]   = FA_M_INIT;
        l_i[hh]   = 0.0f;
        o_acc[hh] = (ACC_TYPE4)(0.0f);
    }

    // Probabilities for a block of FA_SG positions, ALL heads (each subgroup
    // writes its own head columns, so no cross-subgroup collision on a row).
    __local ACC_TYPE l_prob[FA_SG][MQ_GQA];

    const ulong kv_row_base = batch_idx * k_nb3 + head_kv_idx * k_nb2;
    const ulong v_row_base  = batch_idx * v_nb3 + head_kv_idx * v_nb2;

    for (int kb = kv_start; kb < kv_end; kb += FA_SG) {
        const int p_idx  = kb + lane;
        const int valid  = p_idx < kv_end;
        const int p_safe = valid ? p_idx : (kv_end - 1);

        // Phase 1: full-DK dot for THIS lane's position, this subgroup's heads.
        const global KV_DATA_TYPE4 * k_ptr =
            (const global KV_DATA_TYPE4 *) (k_base + kv_row_base + (ulong) p_safe * k_nb1);
        ACC_TYPE score[FA_PPB_HPS];
        #pragma unroll
        for (int hh = 0; hh < FA_PPB_HPS; ++hh) {
            const int h = sgid * FA_PPB_HPS + hh;
            ACC_TYPE4 acc4 = (ACC_TYPE4)(0.0f);
            #pragma unroll
            for (int k = 0; k < DK_VEC; ++k) {
                acc4 = mad(q_shared[h * DK_VEC + k], CONVERT_KV_ACC4(k_ptr[k]), acc4);
            }
            ACC_TYPE s = (acc4.s0 + acc4.s1 + acc4.s2 + acc4.s3) * scale;
            if (logit_softcap > 0.0f) {
                s = logit_softcap * tanh(s / logit_softcap);
            }
            if (mask_base[hh] != NULL) {
                const global MASK_DATA_TYPE * mask_ptr = (const global MASK_DATA_TYPE *) mask_base[hh];
                s += slope[hh] * (ACC_TYPE) mask_ptr[p_safe];
            }
            score[hh] = valid ? s : FA_M_INIT;
        }

        // Phase 2: block-max + running-softmax update (intra-subgroup reduces).
        #pragma unroll
        for (int hh = 0; hh < FA_PPB_HPS; ++hh) {
            const int h = sgid * FA_PPB_HPS + hh;
            ACC_TYPE bmax = score[hh];
            #pragma unroll
            for (int step = 1; step < FA_SG; step <<= 1) {
                bmax = max(bmax, sub_group_shuffle_xor(bmax, step));
            }
            const ACC_TYPE m_new = max(m_i[hh], bmax);
            const ACC_TYPE resc  = native_exp(m_i[hh] - m_new);
            const ACC_TYPE p      = native_exp(score[hh] - m_new);
            ACC_TYPE bsum = p;
            #pragma unroll
            for (int step = 1; step < FA_SG; step <<= 1) {
                bsum += sub_group_shuffle_xor(bsum, step);
            }
            o_acc[hh] *= resc;
            l_i[hh]    = l_i[hh] * resc + bsum;
            m_i[hh]    = m_new;
            l_prob[lane][h] = p;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Phase 3: DV-split accumulate over the block (lane owns DV slice {lane}).
        const int blk = min(FA_SG, kv_end - kb);
        for (int j = 0; j < blk; ++j) {
            const int pj = kb + j;
            const global KV_DATA_TYPE4 * v_ptr =
                (const global KV_DATA_TYPE4 *) (v_base + v_row_base + (ulong) pj * v_nb1);
            const ACC_TYPE4 v_vec = CONVERT_KV_ACC4(fa_load_v4(v_ptr + lane));
            #pragma unroll
            for (int hh = 0; hh < FA_PPB_HPS; ++hh) {
                const int h = sgid * FA_PPB_HPS + hh;
                o_acc[hh] = mad((ACC_TYPE4)(l_prob[j][h]), v_vec, o_acc[hh]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);  // before next block overwrites l_prob
    }

    // Partial records: this subgroup writes its HPS heads.
    #pragma unroll
    for (int hh = 0; hh < FA_PPB_HPS; ++hh) {
        const int h        = sgid * FA_PPB_HPS + hh;
        const int head_idx = head_kv_idx * MQ_GQA + h;
        const ulong rec_idx = ((((ulong) batch_idx * n_head + head_idx) * n_q + q_idx)
                               * n_splits + split_idx);
        global float  * rec   = partial_void + rec_idx * record_stride;
        global float4 * rec_o = (global float4 *) (rec + 2);
        if (lane == 0) {
            rec[0] = (float) m_i[hh];
            rec[1] = (float) l_i[hh];
        }
        rec_o[lane] = o_acc[hh];
    }
    #undef FA_PPB_HPS
}
#endif  // HAS_SUBGROUP_SHUFFLE && DV_VEC==FA_SG && DK_VEC==FA_SG && MQ_GQA%FA_PPB_NSG==0 (q1_ppb4)

// K-image variant of _q1_vec_mq_split.
//
// K is bound as a __read_only image1d_buffer_t (CL_RGBA, CL_HALF_FLOAT —
// 8-byte pixels = 1 half4) over a sub-buffer covering the K cache for
// this call. Adreno's texture cache is a separate BW path from L2 and
// dramatically outperforms __global K reads at long context (the
// _x8_gqa4_img port at the mul_mat layer gave +244% on KQ decode at
// d=16k). FA's split-path K access pattern (NSG_SPLIT subgroups each
// stream a contiguous slice of n_kv) is the same shape, so the same
// texture-cache win should apply.
//
// V stays on __global: V's inner loop is long (DV_VEC iters per K
// position) and arithmetic-intensity hides V latency, so the texture
// cache adds latency without enough memory-stall to mask (the
// _y8_gqa_img port at mul_mat regressed -13% for this reason).
//
// k_offset is NOT a kernel arg: the sub-buffer is created host-side
// with CL_BUFFER_CREATE_TYPE_REGION (origin = offset_k), so image
// addressing is relative to the sub-buffer start. Pixel pitches come
// from the byte strides via (k_nb >> 3) since each pixel = 8 B.

#if !defined(FA_MQ_SPLIT_ONLY) || defined(FA_MQ_KIMG)
REQD_SUBGROUP_SIZE_64
__kernel void flash_attn_f32_f16_q1_vec_mq_split_k_img(
    const global void * q_void, ulong q_offset,
    __read_only image1d_buffer_t k_img,
    const global void * v_void, ulong v_offset,
    const float scale,
    const int n_q,
    const int n_kv,
    const int n_head,
    const ulong q_nb1, const ulong q_nb2, const ulong q_nb3,
    const ulong k_nb1, const ulong k_nb2, const ulong k_nb3,
    const ulong v_nb1, const ulong v_nb2, const ulong v_nb3,
    const float max_bias,
    const float m0,
    const float m1,
    const int n_head_log2,
    const float logit_softcap,
    const int n_head_kv,
    const global void * mask_void,
    const ulong mask_offset,
    const ulong mask_nb1,
    const ulong mask_nb2,
    const ulong mask_nb3,
    const int mask_ne2,
    const int mask_ne3,
    global float * partial_void,
    const int n_splits,
    const int kv_per_split
) {
    const int tid              = get_local_id(0);
    const int sgid             = tid / Q1_WG_SIZE;
    const int tid_sg           = tid % Q1_WG_SIZE;
    const int kvhead_batch_idx = get_global_id(1);
    const int split_q_idx      = get_global_id(2);
    const int split_idx        = split_q_idx % n_splits;
    const int q_idx            = split_q_idx / n_splits;

    // FA_HEAD_SUB: same scheme as the buffer form above (no-op at 1).
    const int hgroups     = n_head_kv * FA_HEAD_SUB;
    const int batch_idx   = kvhead_batch_idx / hgroups;
    const int hg          = kvhead_batch_idx % hgroups;
    const int head_kv_idx = hg / FA_HEAD_SUB;
    const int head_sub    = hg % FA_HEAD_SUB;
#define FA_MQI_HEAD_IDX(h) (head_kv_idx * (MQ_GQA * FA_HEAD_SUB) + head_sub * MQ_GQA + (h))

    const int kv_start = split_idx * kv_per_split;
    const int kv_end   = min(kv_start + kv_per_split, n_kv);

    const ulong record_stride = (ulong) FA_PARTIAL_FLOATS;

    if (kv_start >= kv_end) {
        if (tid == 0) {
            #pragma unroll
            for (int h = 0; h < MQ_GQA; ++h) {
                const int head_idx = FA_MQI_HEAD_IDX(h);
                const ulong rec_idx = ((((ulong) batch_idx * n_head + head_idx) * n_q + q_idx)
                                       * n_splits + split_idx);
                global float * rec = partial_void + rec_idx * record_stride;
                rec[0] = FA_M_INIT;
                rec[1] = 0.0f;
            }
        }
        return;
    }

    const global char * q_base = (const global char *) q_void + q_offset;
    const global char * v_base = (const global char *) v_void + v_offset;

    __local ACC_TYPE4 q_shared[MQ_GQA * DK_VEC];
    for (int i = tid; i < MQ_GQA * DK_VEC; i += MQ_SPLIT_WG_SIZE) {
        const int h        = i / DK_VEC;
        const int k        = i % DK_VEC;
        const int head_idx = FA_MQI_HEAD_IDX(h);
        const ulong q_row_offset = batch_idx * q_nb3 + head_idx * q_nb2 + (ulong) q_idx * q_nb1;
        const global Q_DATA_TYPE4 * q_ptr = (const global Q_DATA_TYPE4 *) (q_base + q_row_offset);
        q_shared[h * DK_VEC + k] = CONVERT_Q_ACC4(q_ptr[k]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float slope[MQ_GQA];
    #pragma unroll
    for (int h = 0; h < MQ_GQA; ++h) {
        slope[h] = get_alibi_slope(max_bias, FA_MQI_HEAD_IDX(h), n_head_log2, m0, m1);
    }

    const global char * mask_base[MQ_GQA];
    if (mask_void != NULL) {
        const int mask_batch_idx = batch_idx % mask_ne3;
        const global char * mask_base_b = (const global char *) mask_void + mask_offset +
                                          mask_batch_idx * mask_nb3 +
                                          (ulong) q_idx * mask_nb1;
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) {
            const int head_idx      = FA_MQI_HEAD_IDX(h);
            const int mask_head_idx = head_idx % mask_ne2;
            mask_base[h] = mask_base_b + mask_head_idx * mask_nb2;
        }
    } else {
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) mask_base[h] = NULL;
    }

    ACC_TYPE4 o_acc[MQ_GQA][Q1V_DV_PER_THREAD];
    ACC_TYPE  m_i[MQ_GQA];
    ACC_TYPE  l_i[MQ_GQA];
    #pragma unroll
    for (int h = 0; h < MQ_GQA; ++h) {
        m_i[h] = FA_M_INIT;
        l_i[h] = 0.0f;
        #pragma unroll
        for (int i = 0; i < Q1V_DV_PER_THREAD; ++i) o_acc[h][i] = (ACC_TYPE4)(0.0f);
    }

    // K pitches in pixel units. Pixel = 1 half4 = 8 B → byte_stride >> 3.
    const int pitch_px_row   = (int)(k_nb1 >> 3);
    const int pitch_px_head  = (int)(k_nb2 >> 3);
    const int pitch_px_batch = (int)(k_nb3 >> 3);

    const int kv_len    = kv_end - kv_start;
    const int kv_per_sg = (kv_len + MQ_NSG_SPLIT - 1) / MQ_NSG_SPLIT;
    const int kv_lo     = kv_start + sgid * kv_per_sg;
    const int kv_hi     = min(kv_end, kv_lo + kv_per_sg);

    for (int k_idx = kv_lo; k_idx < kv_hi; ++k_idx) {
        const int k_row_px = batch_idx * pitch_px_batch +
                             head_kv_idx * pitch_px_head +
                             k_idx * pitch_px_row;

        const ulong v_row_off = batch_idx * v_nb3 + head_kv_idx * v_nb2 + k_idx * v_nb1;
        const global KV_DATA_TYPE4 * v_ptr = (const global KV_DATA_TYPE4 *) (v_base + v_row_off);
#ifdef FA_MQS_VPRE
        // Issue this row's V loads before the K dot, the score reduction and the softmax update,
        // so their latency hides behind that chain (FA_CL_VPRE / FA_Q8MQ_VPRE, same move).
        ACC_TYPE4 v_pre[Q1V_DV_PER_THREAD];
        #pragma unroll
        for (int i = 0; i < Q1V_DV_PER_THREAD; ++i) {
            const int dv = tid_sg + i * Q1_WG_SIZE;
            v_pre[i] = (dv < DV_VEC) ? CONVERT_KV_ACC4(fa_load_v4(v_ptr + dv)) : (ACC_TYPE4)(0.0f);
        }
#endif

        ACC_TYPE4 dot4[MQ_GQA];
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) dot4[h] = (ACC_TYPE4)(0.0f);
        for (int k = tid_sg; k < DK_VEC; k += Q1_WG_SIZE) {
            const half4     k_h4  = read_imageh(k_img, k_row_px + k);
            const ACC_TYPE4 k_vec = CONVERT_KV_ACC4(k_h4);
            #pragma unroll
            for (int h = 0; h < MQ_GQA; ++h) {
                dot4[h] = mad(q_shared[h * DK_VEC + k], k_vec, dot4[h]);
            }
        }

        ACC_TYPE score[MQ_GQA];
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) {
            const ACC_TYPE dot_partial = dot4[h].s0 + dot4[h].s1 + dot4[h].s2 + dot4[h].s3;
            ACC_TYPE s = sub_group_reduce_add(dot_partial) * scale;
            if (logit_softcap > 0.0f) {
                s = logit_softcap * tanh(s / logit_softcap);
            }
            if (mask_base[h] != NULL) {
                const global MASK_DATA_TYPE * mask_ptr = (const global MASK_DATA_TYPE *) mask_base[h];
                s += slope[h] * (ACC_TYPE) mask_ptr[k_idx];
            }
            score[h] = s;
        }

        ACC_TYPE p_h[MQ_GQA];
        ACC_TYPE sp_h[MQ_GQA];
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) {
            const ACC_TYPE m_new = max(m_i[h], score[h]);
            sp_h[h] = native_exp(m_i[h] - m_new);
            p_h[h]  = native_exp(score[h] - m_new);
            l_i[h]  = l_i[h] * sp_h[h] + p_h[h];
            m_i[h]  = m_new;
        }

#ifdef FA_MQS_VPRE
        #pragma unroll
        for (int i = 0; i < Q1V_DV_PER_THREAD; ++i) {
            if (tid_sg + i * Q1_WG_SIZE < DV_VEC) {
                #pragma unroll
                for (int h = 0; h < MQ_GQA; ++h) {
                    o_acc[h][i] = mad(p_h[h], v_pre[i], o_acc[h][i] * sp_h[h]);
                }
            }
        }
#else
        int idx = 0;
        for (int dv_idx = tid_sg; dv_idx < DV_VEC; dv_idx += Q1_WG_SIZE, ++idx) {
            const ACC_TYPE4 v_vec = CONVERT_KV_ACC4(fa_load_v4(v_ptr + dv_idx));
            #pragma unroll
            for (int h = 0; h < MQ_GQA; ++h) {
                o_acc[h][idx] = mad(p_h[h], v_vec, o_acc[h][idx] * sp_h[h]);
            }
        }
#endif
    }

    __local ACC_TYPE  sg_m[MQ_GQA][MQ_NSG_SPLIT];
    __local ACC_TYPE  sg_l[MQ_GQA][MQ_NSG_SPLIT];
    __local ACC_TYPE4 sg_o[MQ_NSG_SPLIT][DV_VEC];

    if (tid_sg == 0) {
        #pragma unroll
        for (int h = 0; h < MQ_GQA; ++h) {
            sg_m[h][sgid] = m_i[h];
            sg_l[h][sgid] = l_i[h];
        }
    }

    #pragma unroll
    for (int h = 0; h < MQ_GQA; ++h) {
        {
            int idx = 0;
            for (int dv_idx = tid_sg; dv_idx < DV_VEC; dv_idx += Q1_WG_SIZE, ++idx) {
                sg_o[sgid][dv_idx] = o_acc[h][idx];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (sgid == 0) {
            const int head_idx = FA_MQI_HEAD_IDX(h);

            ACC_TYPE m_c = sg_m[h][0];
            #pragma unroll
            for (int s = 1; s < MQ_NSG_SPLIT; ++s) {
                m_c = max(m_c, sg_m[h][s]);
            }
            ACC_TYPE l_c = 0.0f;
            #pragma unroll
            for (int s = 0; s < MQ_NSG_SPLIT; ++s) {
                l_c += sg_l[h][s] * native_exp(sg_m[h][s] - m_c);
            }

            const ulong rec_idx = ((((ulong) batch_idx * n_head + head_idx) * n_q + q_idx)
                                   * n_splits + split_idx);
            global float  * rec   = partial_void + rec_idx * record_stride;
            global float4 * rec_o = (global float4 *) (rec + 2);

            if (tid_sg == 0) {
                rec[0] = (float) m_c;
                rec[1] = (float) l_c;
            }
            for (int dv_idx = tid_sg; dv_idx < DV_VEC; dv_idx += Q1_WG_SIZE) {
                ACC_TYPE4 o_merged = (ACC_TYPE4)(0.0f);
                #pragma unroll
                for (int s = 0; s < MQ_NSG_SPLIT; ++s) {
                    const ACC_TYPE alpha = native_exp(sg_m[h][s] - m_c);
                    o_merged = mad((ACC_TYPE4)(alpha), sg_o[s][dv_idx], o_merged);
                }
                rec_o[dv_idx] = o_merged;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

#undef FA_MQI_HEAD_IDX
#endif  // !FA_MQ_SPLIT_ONLY (q1_vec_mq_split_k_img)

#endif  // !FA_DECODE_ONLY (vec / MQ / local-tile decode variants)
#if !defined(FA_MQ_ONLY) && !defined(FA_VEC_ONLY)  // q1_split + merge excluded from the MQ-only (g8) and vec-only programs
#if !defined(GGML_CL_ONLY) || GGML_CL_ONLY == 4
REQD_FA_SG
__kernel void flash_attn_f32_f16_q1_split(
    const global void * q_void, ulong q_offset,
    const global void * k_void, ulong k_offset,
    const global void * v_void, ulong v_offset,
    const float scale,
    const int n_q,
    const int n_kv,
    const int n_head,
    const ulong q_nb1, const ulong q_nb2, const ulong q_nb3,
    const ulong k_nb1, const ulong k_nb2, const ulong k_nb3,
    const ulong v_nb1, const ulong v_nb2, const ulong v_nb3,
    const float max_bias,
    const float m0,
    const float m1,
    const int n_head_log2,
    const float logit_softcap,
    const int n_head_kv,
    const global void * mask_void,
    const ulong mask_offset,
    const ulong mask_nb1,
    const ulong mask_nb2,
    const ulong mask_nb3,
    const int mask_ne2,
    const int mask_ne3,
    global float * partial_void,
    const int n_splits,
    const int kv_per_split
) {
    const int tid              = get_local_id(0);
    const int head_batch_idx   = get_global_id(1);
    const int split_q_idx      = get_global_id(2);
    const int split_idx        = split_q_idx % n_splits;
    const int q_idx            = split_q_idx / n_splits;
    const int batch_idx        = head_batch_idx / n_head;
    const int head_idx         = head_batch_idx % n_head;
    const int gqa_ratio        = n_head / n_head_kv;
    const int head_kv_idx      = head_idx / gqa_ratio;

    const int kv_start = split_idx * kv_per_split;
    const int kv_end   = min(kv_start + kv_per_split, n_kv);

    const ulong record_stride = (ulong) FA_PARTIAL_FLOATS;
    const ulong record_idx    = ((((ulong) batch_idx * n_head + head_idx) * n_q + q_idx)
                                 * n_splits + split_idx);
    global float  * rec       = partial_void + record_idx * record_stride;
    global float4 * rec_o     = (global float4 *) (rec + 2);

    if (kv_start >= kv_end) {
        // Empty split: leave sentinel partial for merge.
        if (tid == 0) {
            rec[0] = FA_M_INIT;
            rec[1] = 0.0f;
        }
        return;
    }

    const global char * q_base = (const global char *) q_void + q_offset;
    const global char * k_base = (const global char *) k_void + k_offset;
    const global char * v_base = (const global char *) v_void + v_offset;

    const global char * mask_base = NULL;
    if (mask_void != NULL) {
        const int mask_head_idx  = head_idx  % mask_ne2;
        const int mask_batch_idx = batch_idx % mask_ne3;
        mask_base = (const global char *) mask_void + mask_offset +
                    mask_batch_idx * mask_nb3 + mask_head_idx * mask_nb2 +
                    (ulong) q_idx * mask_nb1;
    }

    // share Q via local memory (n_q=1 per split -> uniform across WG).
    __local ACC_TYPE4 q_shared[DK_VEC];
    const ulong q_row_offset = batch_idx * q_nb3 + head_idx * q_nb2 + (ulong) q_idx * q_nb1;
    const global Q_DATA_TYPE4 * q_ptr = (const global Q_DATA_TYPE4 *) (q_base + q_row_offset);
    for (int i = tid; i < DK_VEC; i += Q1_WG_SIZE) {
        q_shared[i] = CONVERT_Q_ACC4(q_ptr[i]);
    }
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);

    const float slope = get_alibi_slope(max_bias, head_idx, n_head_log2, m0, m1);

    // pass 1a — split-local max.
    ACC_TYPE m_i = FA_M_INIT;
    for (int k_idx = kv_start + tid; k_idx < kv_end; k_idx += Q1_WG_SIZE) {
        const ulong k_row_offset = batch_idx * k_nb3 + head_kv_idx * k_nb2 + k_idx * k_nb1;
        const global KV_DATA_TYPE4 * k_ptr = (const global KV_DATA_TYPE4 *) (k_base + k_row_offset);
        ACC_TYPE4 dot_acc = (ACC_TYPE4)(0.0f);
        #pragma unroll
        for (int k = 0; k < DK_VEC; ++k) {
            dot_acc = mad(q_shared[k], CONVERT_KV_ACC4(k_ptr[k]), dot_acc);
        }
        ACC_TYPE score = (dot_acc.s0 + dot_acc.s1 + dot_acc.s2 + dot_acc.s3) * scale;
        if (logit_softcap > 0.0f) {
            score = logit_softcap * tanh(score / logit_softcap);
        }
        if (mask_base != NULL) {
            const global MASK_DATA_TYPE * mask_ptr = (const global MASK_DATA_TYPE *) (mask_base);
            score += slope * (ACC_TYPE) mask_ptr[k_idx];
        }
        m_i = max(m_i, score);
    }

    const ACC_TYPE m_c = sub_group_reduce_max(m_i);

    // pass 1b — softmax-weighted V accumulate.
    ACC_TYPE4 o_acc[DV_VEC];
    #pragma unroll
    for (int i = 0; i < DV_VEC; ++i) o_acc[i] = (ACC_TYPE4)(0.0f);
    ACC_TYPE l_i = 0.0f;

    for (int k_idx = kv_start + tid; k_idx < kv_end; k_idx += Q1_WG_SIZE) {
        const ulong k_row_offset = batch_idx * k_nb3 + head_kv_idx * k_nb2 + k_idx * k_nb1;
        const ulong v_row_offset = batch_idx * v_nb3 + head_kv_idx * v_nb2 + k_idx * v_nb1;
        const global KV_DATA_TYPE4 * k_ptr = (const global KV_DATA_TYPE4 *) (k_base + k_row_offset);
        const global KV_DATA_TYPE4 * v_ptr = (const global KV_DATA_TYPE4 *) (v_base + v_row_offset);
        ACC_TYPE4 dot_acc = (ACC_TYPE4)(0.0f);
        #pragma unroll
        for (int k = 0; k < DK_VEC; ++k) {
            dot_acc = mad(q_shared[k], CONVERT_KV_ACC4(k_ptr[k]), dot_acc);
        }
        ACC_TYPE score = (dot_acc.s0 + dot_acc.s1 + dot_acc.s2 + dot_acc.s3) * scale;
        if (logit_softcap > 0.0f) {
            score = logit_softcap * tanh(score / logit_softcap);
        }
        if (mask_base != NULL) {
            const global MASK_DATA_TYPE * mask_ptr = (const global MASK_DATA_TYPE *) (mask_base);
            score += slope * (ACC_TYPE) mask_ptr[k_idx];
        }
        const ACC_TYPE p = exp(score - m_c);
        l_i += p;
        #pragma unroll
        for (int i = 0; i < DV_VEC; ++i) {
            o_acc[i] = mad(p, CONVERT_KV_ACC4(fa_load_v4(v_ptr + i)), o_acc[i]);
        }
    }

    __local ACC_TYPE4 local_o[Q1_WG_SIZE];
    const ACC_TYPE l_c = sub_group_reduce_add(l_i);

    if (tid == 0) {
        rec[0] = (float) m_c;
        rec[1] = (float) l_c;
    }
    for (int i = 0; i < DV_VEC; ++i) {
        local_o[tid] = o_acc[i];
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (int s = Q1_WG_SIZE / 2; s > 0; s >>= 1) {
            if (tid < s) local_o[tid] += local_o[tid + s];
            sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (tid == 0) {
            rec_o[i] = local_o[0];
        }
    }
}
#endif  // GGML_CL_ONLY == 4

#if !defined(GGML_CL_ONLY) || GGML_CL_ONLY == 5
// FD Pass 2: merge per-split partials into final O
// empty splits drop via exp(-INF)=0.
__kernel void flash_attn_f32_merge(
    const global float * partial_void,
    global void * o_void,
    const ulong o_offset,
    const int n_head,
    const int n_splits,
    const ulong o_nb1, const ulong o_nb2, const ulong o_nb3,
    const global void * sinks_void,
    const ulong sinks_offset,
    const int n_q
) {
    const int lane           = get_local_id(0);  // 0..DV_VEC-1
    const int head_batch_idx = get_global_id(1);
    const int q_idx          = get_global_id(2);
    const int batch_idx      = head_batch_idx / n_head;
    const int head_idx       = head_batch_idx % n_head;

    const ulong record_stride = (ulong) FA_PARTIAL_FLOATS;
    const ulong record_idx_0  = (((ulong) batch_idx * n_head + head_idx) * n_q + q_idx) * n_splits;
    const global float * rec0 = partial_void + record_idx_0 * record_stride;

    __local ACC_TYPE m_final_shared;
    __local ACC_TYPE l_final_shared;
    if (lane == 0) {
        ACC_TYPE m = FA_M_INIT;
        for (int c = 0; c < n_splits; ++c) {
            const ACC_TYPE m_c = rec0[c * record_stride + 0];
            m = max(m, m_c);
        }
        ACC_TYPE m_sink = 0.0f;
        bool has_sink = false;
        if (sinks_void != NULL) {
            const global ACC_TYPE * sinks_ptr =
                (const global ACC_TYPE *) ((const global char *) sinks_void + sinks_offset);
            m_sink = sinks_ptr[head_idx];
            has_sink = true;
            m = max(m, m_sink);
        }
        ACC_TYPE l = 0.0f;
        for (int c = 0; c < n_splits; ++c) {
            const ACC_TYPE m_c = rec0[c * record_stride + 0];
            const ACC_TYPE l_c = rec0[c * record_stride + 1];
            if (m_c > FA_M_INIT) {
                l += l_c * exp(m_c - m);
            }
        }
        if (has_sink) {
            l += exp(m_sink - m);
        }
        m_final_shared = m;
        l_final_shared = l;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const ACC_TYPE m_final = m_final_shared;
    const ACC_TYPE l_final = l_final_shared;
    const ACC_TYPE l_inv   = (l_final > 0.0f) ? (1.0f / l_final) : 0.0f;

    ACC_TYPE4 o = (ACC_TYPE4)(0.0f);
    for (int c = 0; c < n_splits; ++c) {
        const global float * rec_c   = rec0 + c * record_stride;
        const ACC_TYPE       m_c     = rec_c[0];
        if (m_c <= FA_M_INIT) continue;
        const global float4 * rec_oc = (const global float4 *) (rec_c + 2);
        const ACC_TYPE scale_c = exp(m_c - m_final);
        o = mad((ACC_TYPE4)(scale_c), rec_oc[lane], o);
    }
    o = o * l_inv;

    const ulong o_row_offset = (ulong) batch_idx * o_nb3 + (ulong) q_idx * o_nb2 + (ulong) head_idx * o_nb1;
    global O_DATA_TYPE4 * o_row = (global O_DATA_TYPE4 *) ((global char *) o_void + o_offset + o_row_offset);
    o_row[lane] = CONVERT_O_DATA4(o);
}
#endif  // GGML_CL_ONLY == 5
#endif  // !FA_MQ_ONLY (q1_split + merge)
#endif  // !FA_PREFILL_ONLY (decode kernels)
