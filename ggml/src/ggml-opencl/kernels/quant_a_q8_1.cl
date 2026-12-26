#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// Quantize a contiguous K-major [N, K] f32 activation buffer (K contiguous) into 32-value Q8_1 SoA blocks.
// Store int8 quants, per-block scale d, and scaled sum s = d * sum(qs); one work-item handles each block.
__kernel void kernel_quant_a_q8_1(
        __global const float * src,   // [N * K]
        __global       char  * qa,    // [N * K]
        __global       half  * da,    // [N * (K/32)]
        __global       half  * sa,    // [N * (K/32)]
        int total_blocks              // N * (K/32)
) {
    const int blk = get_global_id(0);
    if (blk >= total_blocks) {
        return;
    }

    const int base = blk * 32;

    float v[32];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        v[i] = src[base + i];
        amax = fmax(amax, fabs(v[i]));
    }

    const float d  = amax / 127.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int sum = 0;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int q = (int)rint(v[i] * id);
        qa[base + i] = (char)q;
        sum += q;
    }

    da[blk] = (half)d;
    sa[blk] = (half)(d * (float)sum);
}

// kernel_quant_a_q8_1 of the activation clamped to [lo, hi] (a CLAMP folded into the GEMM that reads it)
__kernel void kernel_quant_a_q8_1_clamp(
        __global const float * src,
        __global       char  * qa,
        __global       half  * da,
        __global       half  * sa,
        int total_blocks,
        float lo,
        float hi
) {
    const int blk = get_global_id(0);
    if (blk >= total_blocks) {
        return;
    }

    const int base = blk * 32;

    float v[32];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        const float x = src[base + i];
        v[i] = x < lo ? lo : (x > hi ? hi : x);
        amax = fmax(amax, fabs(v[i]));
    }

    const float d  = amax / 127.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int sum = 0;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int q = (int)rint(v[i] * id);
        qa[base + i] = (char)q;
        sum += q;
    }

    da[blk] = (half)d;
    sa[blk] = (half)(d * (float)sum);
}

inline int4 quant_b_a7_q8(float4 v, int lid, __local float * red, float * d) {
    const float4 a = fabs(v);
    red[lid] = fmax(fmax(a.x, a.y), fmax(a.z, a.w));
    barrier(CLK_LOCAL_MEM_FENCE);
    float amax = 0.0f;
    for (int i = 0; i < 8; ++i) {
        amax = fmax(amax, red[(lid & ~7) + i]);
    }
    *d = amax / 127.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    return convert_int4(rint(v * id));
}

inline int quant_b_a7_sum(int4 q, int lid, int n, __local int * rsum) {
    rsum[lid] = q.x + q.y + q.z + q.w;
    barrier(CLK_LOCAL_MEM_FENCE);
    int sum = 0;
    for (int i = 0; i < n; ++i) {
        sum += rsum[(lid & ~(n - 1)) + i];
    }
    return sum;
}

inline float4 quant_a_geglu4(float4 x0, float4 x1, float lo0, float hi0, float lo1, float hi1, float lo, float hi) {
    x0 = fmax(fmin(x0, hi0), lo0);
    x1 = fmax(fmin(x1, hi1), lo1);
    const float4 x = 0.5f*x0*(1.0f + tanh(0.79788456080286535587989211986876f*x0*(1.0f + 0.044715f*x0*x0)))*x1;
    return fmax(fmin(x, hi), lo);
}

// kernel_quant_a_q8_1_clamp of gelu(g) * u: a split GEGLU folded into the GEMM that reads it.
// g and u are clamped to their own bounds first (CLAMPs folded into the GEGLU).
// 8 work-items of 4 values per block, 8 blocks per workgroup.
__kernel void kernel_quant_a_q8_1_geglu(
        __global const char  * src0,  // g
        ulong                  offset0,
        __global const char  * src1,  // u
        ulong                  offset1,
        __global       char  * qa,
        __global       half  * da,
        __global       half  * sa,
        int total_blocks,
        float lo0,
        float hi0,
        float lo1,
        float hi1,
        float lo,
        float hi
) {
    __local float red[64];
    __local int   rsum[64];
    const int lid = get_local_id(0);
    const int w   = lid & 7;
    const int blk = get_group_id(0) * 8 + (lid >> 3);
    const bool valid = blk < total_blocks;

    float4 v = (float4)(0.0f);
    if (valid) {
        __global const float * g = (__global const float *)(src0 + offset0) + (size_t)blk * 32;
        __global const float * u = (__global const float *)(src1 + offset1) + (size_t)blk * 32;
        v = quant_a_geglu4(vload4(w, g), vload4(w, u), lo0, hi0, lo1, hi1, lo, hi);
    }
    float d;
    const int4 q = quant_b_a7_q8(v, lid, red, &d);
    const int sum = quant_b_a7_sum(q, lid, 8, rsum);
    if (valid) {
        vstore4(convert_char4(q), w, qa + (size_t)blk * 32);
        if (w == 0) {
            da[blk] = (half)d;
            sa[blk] = (half)(d * (float)sum);
        }
    }
}

// kernel_quant_a_q8_1 of gelu(x + b): the bias ADD and the GELU of a plain FFN folded into the
// down GEMM that reads them. b is one row of kb blocks, kb = 0 when there is no bias.
// 8 work-items of 4 values per block, 8 blocks per workgroup.
__kernel void kernel_quant_a_q8_1_gelu(
        __global const char  * src0,  // x
        ulong                  offset0,
        __global const char  * src1,  // b
        ulong                  offset1,
        __global       char  * qa,
        __global       half  * da,
        __global       half  * sa,
        int total_blocks,
        int kb
) {
    __local float red[64];
    __local int   rsum[64];
    const int lid = get_local_id(0);
    const int w   = lid & 7;
    const int blk = get_group_id(0) * 8 + (lid >> 3);
    const bool valid = blk < total_blocks;

    float4 v = (float4)(0.0f);
    if (valid) {
        v = vload4(w, (__global const float *)(src0 + offset0) + (size_t)blk * 32);
        if (kb > 0) {
            v += vload4(w, (__global const float *)(src1 + offset1) + (blk % kb) * 32);
        }
        v = 0.5f*v*(1.0f + tanh(0.79788456080286535587989211986876f*v*(1.0f + 0.044715f*v*v)));
    }
    float d;
    const int4 q = quant_b_a7_q8(v, lid, red, &d);
    const int sum = quant_b_a7_sum(q, lid, 8, rsum);
    if (valid) {
        vstore4(convert_char4(q), w, qa + (size_t)blk * 32);
        if (w == 0) {
            da[blk] = (half)d;
            sa[blk] = (half)(d * (float)sum);
        }
    }
}

__kernel void kernel_quant_b_q8_1_dp4a_a7(
        __global const char * src,
        ulong                 offset,
        __global       uint * qb,
        int N,
        int nb,
        ulong nb11,
        int tile_words,
        int order,
        int bias
) {
    __local float red[256];
    __local int   rsum[256];
    const int lid = get_local_id(0);
    const int nn  = lid >> 3;
    const int w   = lid & 7;
    const int b   = get_group_id(1);
    const int t   = get_group_id(2);
    const int n   = t * 32 + nn;
    __global uint * tile = qb + ((size_t)t * nb + b) * tile_words;

    float4 v = (float4)(0.0f);
    if (n < N) {
        __global const float * p = (__global const float *)(src + offset + (ulong)n * nb11) + b * 32;
        if (order == 0) {
            const float8 v8 = vload8(w & 3, p);
            v = (w & 4) ? v8.s1357 : v8.s0246;
        } else if (order == 1) {
            v = vload4(w, p);
        } else {
            p += 16 * (w >> 2) + (w & 3);
            v = (float4)(p[0], p[8], p[4], p[12]);
        }
    }
    float d;
    const int4 q = quant_b_a7_q8(v, lid, red, &d);
    tile[w * 32 + nn] = as_uint(convert_char4(q));
    const int group = (order == 2) ? 4 : 8;
    const int sum   = quant_b_a7_sum(q, lid, group, rsum);
    if ((w & (group - 1)) == 0) {
        tile[288 + 8 * w + nn] = bias ? (uint)(0x4B400000 - bias * sum) : as_uint(d * (float)sum);
        if (w == 0) {
            tile[256 + nn] = as_uint(d);
        }
    }
}
