#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#ifdef cl_qcom_reqd_sub_group_size
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable
#define ADRENO_GPU 1
#define REQD_SUBGROUP_SIZE_64 __attribute__((qcom_reqd_sub_group_size("half")))
#endif

//------------------------------------------------------------------------------
// sigmoid
//------------------------------------------------------------------------------

kernel void kernel_sigmoid_f32(
        global float * src0,
        ulong offset0,
        global float * dst,
        ulong offsetd
) {
    src0 = (global float*)((global char*)src0 + offset0);
    dst = (global float*)((global char*)dst + offsetd);

    dst[get_global_id(0)] = 1.0f / (1.0f + exp(-src0[get_global_id(0)]));
}

inline half sigmoid_f16(half x, int is_bf16) {
    float y = 1.0f / (1.0f + exp(-(float)x));
    if (is_bf16) {
        // Round before F16 storage to avoid double rounding on BF16 readback.
        uint bits = as_uint(y);
        bits += 0x7fffu + ((bits >> 16) & 1u);
        y = as_float(bits & 0xffff0000u);
    }
    return y;
}

kernel void kernel_sigmoid_f16(
        global half * src0,
        ulong offset0,
        global half * dst,
        ulong offsetd,
        int is_bf16
) {
    src0 = (global half*)((global char*)src0 + offset0);
    dst = (global half*)((global char*)dst + offsetd);

    dst[get_global_id(0)] = sigmoid_f16(src0[get_global_id(0)], is_bf16);
}

kernel void kernel_sigmoid_f32_nc(
        global const char * src0,
        ulong               offset0,
        global       char * dst,
        ulong               offsetd,
        int   ne00,
        ulong nb00,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        ulong nb0,
        ulong nb1,
        ulong nb2,
        ulong nb3
) {
    src0 = src0 + offset0;
    dst  = dst + offsetd;

    const int i3 = get_group_id(2);
    const int i2 = get_group_id(1);
    const int i1 = get_group_id(0);

    for (int i0 = get_local_id(0); i0 < ne00; i0 += get_local_size(0)) {
        global const float * x = (global const float *)(src0 + i3*nb03 + i2*nb02 + i1*nb01 + i0*nb00);
        global       float * y = (global       float *)(dst  + i3*nb3  + i2*nb2  + i1*nb1  + i0*nb0);

        *y = 1.0f / (1.0f + exp(-*x));
    }
}

kernel void kernel_sigmoid_f16_nc(
        global const char * src0,
        ulong               offset0,
        global       char * dst,
        ulong               offsetd,
        int   ne00,
        ulong nb00,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        ulong nb0,
        ulong nb1,
        ulong nb2,
        ulong nb3,
        int is_bf16
) {
    src0 = src0 + offset0;
    dst  = dst + offsetd;

    const int i3 = get_group_id(2);
    const int i2 = get_group_id(1);
    const int i1 = get_group_id(0);

    for (int i0 = get_local_id(0); i0 < ne00; i0 += get_local_size(0)) {
        global const half * x = (global const half *)(src0 + i3*nb03 + i2*nb02 + i1*nb01 + i0*nb00);
        global       half * y = (global       half *)(dst  + i3*nb3  + i2*nb2  + i1*nb1  + i0*nb0);

        *y = sigmoid_f16(*x, is_bf16);
    }
}

// dst = a + b * sigmoid(g[t]): a gated shared expert added to the routed experts' output.
// a, b, dst are [n, n_tok] contiguous, g is one value per token. One work-item per float4.
kernel void kernel_sigmoid_mul_add_f32_4(
        global const char * a,
        ulong               offset_a,
        global const char * b,
        ulong               offset_b,
        global const char * g,
        ulong               offset_g,
        global       char * dst,
        ulong               offset_d,
        int                 n4,
        int                 n4_tot
) {
    const int i = get_global_id(0);
    if (i >= n4_tot) {
        return;
    }
    const int t = i / n4;
    const float s = 1.0f / (1.0f + exp(-((global const float *)(g + offset_g))[t]));
    const float4 av = ((global const float4 *)(a + offset_a))[i];
    const float4 bv = ((global const float4 *)(b + offset_b))[i];
    ((global float4 *)(dst + offset_d))[i] = av + bv * s;
}

// dst = a + b * sigmoid(dot(x, w)) for one token: the shared expert and its gate.
// One workgroup, so the dot product is reduced once. nx4 and n4 are counts of float4.
#ifdef ADRENO_GPU
REQD_SUBGROUP_SIZE_64
kernel void kernel_dot_sigmoid_mul_add_f32_4(
        global const char * a,
        ulong               offset_a,
        global const char * b,
        ulong               offset_b,
        global const char * x,
        ulong               offset_x,
        global const char * w,
        ulong               offset_w,
        global       char * dst,
        ulong               offset_d,
        int                 nx4,
        int                 n4
) {
    local float part[16];

    global const float4 * xv = (global const float4 *)(x + offset_x);
    global const float4 * wv = (global const float4 *)(w + offset_w);

    float g = 0.0f;
    for (int i = get_local_id(0); i < nx4; i += get_local_size(0)) {
        g += dot(xv[i], wv[i]);
    }
    g = sub_group_reduce_add(g);
    if (get_sub_group_local_id() == 0) {
        part[get_sub_group_id()] = g;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    g = 0.0f;
    for (uint i = 0; i < get_num_sub_groups(); ++i) {
        g += part[i];
    }
    const float s = 1.0f / (1.0f + exp(-g));

    global const float4 * av = (global const float4 *)(a + offset_a);
    global const float4 * bv = (global const float4 *)(b + offset_b);
    global       float4 * dv = (global       float4 *)(dst + offset_d);
    for (int i = get_local_id(0); i < n4; i += get_local_size(0)) {
        dv[i] = av[i] + bv[i] * s;
    }
}
#endif
