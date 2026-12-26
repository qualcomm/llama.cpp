// 8-output variant of kernel_gemv_noshuffle_q6_K_f32_o4 for the long-vocab lm_head.
// One RGBA texel holds the same weight word of 4 adjacent row pairs, so each fetch
// serves all 8 outputs of the work item. Same data layout as the 2-output kernel.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable

#define REQD_SUBGROUP_SIZE_64 __attribute__((qcom_reqd_sub_group_size("half")))

#define NSUBGROUPS 4
#define SUBGROUP_SIZE 64

// 6-bit weights of one column: 4 low bits from ql, 2 high bits from qh
#define Q6(l_shift, h_shift) \
    convert_float4(((ql >> (l_shift)) & 0x0F) | (((qh >> (h_shift)) & 0x03) << 4))

#define acc_col(col, x, lane) \
    shared_x = sub_group_broadcast(x, lane); \
    sum_x += shared_x; \
    sum0  += Q6(     4*(col),     2*(col)) * shared_x; \
    sum1  += Q6(16 + 4*(col), 8 + 2*(col)) * shared_x;

// 4 columns of the 8 rows
#define acc_word(word, x, lane) \
    ql = read_imageui(src0_ql, idx + line_stride*(word)); \
    qh = convert_uint4(as_ushort4(read_imageh(src0_qh, idx + line_stride*(word)))); \
    acc_col(0, x.s0, lane) \
    acc_col(1, x.s1, lane) \
    acc_col(2, x.s2, lane) \
    acc_col(3, x.s3, lane)

REQD_SUBGROUP_SIZE_64
kernel void kernel_gemv_noshuffle_q6_K_f32_o8(
    read_only image1d_buffer_t src0_ql,
    read_only image1d_buffer_t src0_qh,
    global uint4 * src0_s,
    global half8 * src0_d,
    read_only image1d_buffer_t src1,
    global float * dst,
    ulong offsetd,
    int ne00,
    int ne01
) {
    int grp = get_local_id(1);
    int gid = get_global_id(0);
    ushort slid = get_sub_group_local_id();

    int line_stride = ne01 / 8;
    int nb = ne00 / 32;

    // keep tail lanes active for subgroup ops, but read valid weights
    int row = min(gid, line_stride - 1);

    float4 total0 = 0.0f; // even rows
    float4 total1 = 0.0f; // odd rows
    float4 x_a = 0.0f;
    float4 x_b = 0.0f;

    for (int k = grp; k < nb; k += NSUBGROUPS) {
        float8 d = convert_float8(src0_d[row + k/8 * line_stride]);
        char16 s = as_char16(src0_s[row + k * line_stride]);

        if (slid < 4) {
            x_a = read_imagef(src1, 0 + slid*2 + k*8);
            x_b = read_imagef(src1, 1 + slid*2 + k*8);
        }

        int idx = row + k*8 * line_stride;

        uint4  ql, qh;
        float4 sum0, sum1;
        float  sum_x, shared_x;

        // columns 0..15
        sum0 = 0.0f; sum1 = 0.0f; sum_x = 0.0f;
        acc_word(0, x_a, 0)
        acc_word(1, x_b, 0)
        acc_word(2, x_a, 1)
        acc_word(3, x_b, 1)
        total0 += convert_float4(s.s048c) * d.s0246 * (sum0 - 32.0f*sum_x);
        total1 += convert_float4(s.s26ae) * d.s1357 * (sum1 - 32.0f*sum_x);

        // columns 16..31
        sum0 = 0.0f; sum1 = 0.0f; sum_x = 0.0f;
        acc_word(4, x_a, 2)
        acc_word(5, x_b, 2)
        acc_word(6, x_a, 3)
        acc_word(7, x_b, 3)
        total0 += convert_float4(s.s159d) * d.s0246 * (sum0 - 32.0f*sum_x);
        total1 += convert_float4(s.s37bf) * d.s1357 * (sum1 - 32.0f*sum_x);
    }

    // cross-subgroup reduce
    local float8 reduce_lm[SUBGROUP_SIZE * 3];
    float8 acc = (float8)(total0.s0, total1.s0, total0.s1, total1.s1,
                          total0.s2, total1.s2, total0.s3, total1.s3);
    if (grp > 0) {
        reduce_lm[SUBGROUP_SIZE*(grp - 1) + slid] = acc;
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    if (grp == 0) {
        acc += reduce_lm[SUBGROUP_SIZE*0 + slid];
        acc += reduce_lm[SUBGROUP_SIZE*1 + slid];
        acc += reduce_lm[SUBGROUP_SIZE*2 + slid];
        dst = (global float*)((global char*)dst + offsetd);
        // the tail lanes past the last row must not store
        if (gid < line_stride) {
            vstore8(acc, gid, dst);
        }
    }
}
