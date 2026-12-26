// 4-output dp4a variant of kernel_gemv_noshuffle_q4_0_f32_o8 for narrow weights.
// The activations are quantized to int8 per block of 32. Same data layout as the 2-output kernel.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable
#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable

#define REQD_SUBGROUP_SIZE_64 __attribute__((qcom_reqd_sub_group_size("half")))

#define NSUBGROUPS 8
#define SUBGROUP_SIZE 64

// qcom_dot8_acc is signed * unsigned
#define dot_acc(acc, w, x) \
    acc.s0 = qcom_dot8_acc(x, w.s0, acc.s0); \
    acc.s1 = qcom_dot8_acc(x, w.s1, acc.s1);

// 8 columns of the 4 rows: xe has the even columns, xo the odd ones
#define acc_words(word, xv, lane) \
    xe = sub_group_broadcast(xv.s0, lane); \
    xo = sub_group_broadcast(xv.s1, lane); \
    q0 = read_imageui(src0_q, idx + line_stride*(word)).xy; \
    q1 = read_imageui(src0_q, idx + line_stride*((word) + 1)).xy; \
    q  = (q0 & 0xFFFF) | (q1 << 16); \
    w  = q & 0x0F0F0F0F;        dot_acc(sum0, w, xe) \
    w  = (q >> 4) & 0x0F0F0F0F; dot_acc(sum0, w, xo) \
    q  = (q0 >> 16) | (q1 & 0xFFFF0000); \
    w  = q & 0x0F0F0F0F;        dot_acc(sum1, w, xe) \
    w  = (q >> 4) & 0x0F0F0F0F; dot_acc(sum1, w, xo)

inline float max4(float4 v) {
    v = fabs(v);
    return fmax(fmax(v.s0, v.s1), fmax(v.s2, v.s3));
}

REQD_SUBGROUP_SIZE_64
kernel void kernel_gemv_noshuffle_q4_0_f32_o4_dp4a(
    read_only image1d_buffer_t src0_q,
    global half4 * src0_d,
    read_only image1d_buffer_t src1,
    global float * dst,
    ulong offsetd,
    int ne00,
    int ne01
) {
    int grp = get_local_id(1);
    int gid = get_global_id(0);
    ushort slid = get_sub_group_local_id();

    int line_stride = ne01 / 4;
    int nb = ne00 / 32;

    // keep tail lanes active for subgroup ops, but read valid weights
    int row = min(gid, line_stride - 1);

    float2 total0 = 0.0f; // even rows
    float2 total1 = 0.0f; // odd rows

    for (int k = grp; k < nb; k += NSUBGROUPS) {
        float4 d = convert_float4(src0_d[row + k * line_stride]);

        // lanes 0 and 1 quantize 16 columns each
        float4 x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
        if (slid < 2) {
            x0 = read_imagef(src1, 0 + slid*4 + k*8);
            x1 = read_imagef(src1, 1 + slid*4 + k*8);
            x2 = read_imagef(src1, 2 + slid*4 + k*8);
            x3 = read_imagef(src1, 3 + slid*4 + k*8);
        }

        float amax = fmax(fmax(max4(x0), max4(x1)), fmax(max4(x2), max4(x3)));
        amax = fmax(sub_group_broadcast(amax, 0), sub_group_broadcast(amax, 1));

        float scale  = amax / 127.0f;
        float iscale = amax > 0.0f ? 127.0f / amax : 0.0f;

        x0 = rint(x0 * iscale);
        x1 = rint(x1 * iscale);
        x2 = rint(x2 * iscale);
        x3 = rint(x3 * iscale);

        float sum_x = dot(x0 + x1 + x2 + x3, (float4)(1.0f));
        sum_x = sub_group_broadcast(sum_x, 0) + sub_group_broadcast(sum_x, 1);

        uint2 x_a = (uint2)(as_uint(convert_char4((float4)(x0.s02, x1.s02))), as_uint(convert_char4((float4)(x0.s13, x1.s13))));
        uint2 x_b = (uint2)(as_uint(convert_char4((float4)(x2.s02, x3.s02))), as_uint(convert_char4((float4)(x2.s13, x3.s13))));

        int idx = row + k*8 * line_stride;

        int2  sum0 = 0;
        int2  sum1 = 0;
        uint2 q0, q1, q, w;
        uint  xe, xo;

        acc_words(0, x_a, 0)
        acc_words(2, x_b, 0)
        acc_words(4, x_a, 1)
        acc_words(6, x_b, 1)

        total0 += d.s02 * (scale * (convert_float2(sum0) - 8.0f*sum_x));
        total1 += d.s13 * (scale * (convert_float2(sum1) - 8.0f*sum_x));
    }

    // cross-subgroup reduce
    local float4 reduce_lm[SUBGROUP_SIZE * (NSUBGROUPS - 1)];
    float4 acc = (float4)(total0.s0, total1.s0, total0.s1, total1.s1);
    if (grp > 0) {
        reduce_lm[SUBGROUP_SIZE*(grp - 1) + slid] = acc;
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    if (grp == 0) {
        for (int i = 0; i < NSUBGROUPS - 1; i++) {
            acc += reduce_lm[SUBGROUP_SIZE*i + slid];
        }
        dst = (global float*)((global char*)dst + offsetd);
        // the tail lanes past the last row must not store
        if (gid < line_stride) {
            vstore4(acc, gid, dst);
        }
    }
}
