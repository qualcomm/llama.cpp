#pragma OPENCL EXTENSION cl_khr_fp16 : enable

//------------------------------------------------------------------------------
// softplus
//------------------------------------------------------------------------------

inline float op_log1p(float x) {
    const float y  = x / (2.0f + x);
    const float y2 = y * y;
    float p = 1.0f / 13.0f;
    p = p * y2 + 1.0f / 11.0f;
    p = p * y2 + 1.0f / 9.0f;
    p = p * y2 + 1.0f / 7.0f;
    p = p * y2 + 1.0f / 5.0f;
    p = p * y2 + 1.0f / 3.0f;
    p = p * y2 + 1.0f;
    const float s = 2.0f * y * p;
    const float l = log(1.0f + x);
    const float r = select(l, s, (x >= -0.5f) & (x <= 1.0f));
    return select(r, x, fabs(x) < 2.5e-38f);
}

inline float4 op_log1p4(float4 x) {
    const float4 y  = x / ((float4)(2.0f) + x);
    const float4 y2 = y * y;
    float4 p = (float4)(1.0f / 13.0f);
    p = p * y2 + (float4)(1.0f / 11.0f);
    p = p * y2 + (float4)(1.0f / 9.0f);
    p = p * y2 + (float4)(1.0f / 7.0f);
    p = p * y2 + (float4)(1.0f / 5.0f);
    p = p * y2 + (float4)(1.0f / 3.0f);
    p = p * y2 + (float4)(1.0f);
    const float4 s = (float4)(2.0f) * y * p;
    const float4 l = log((float4)(1.0f) + x);
    const float4 r = select(l, s, (x >= (float4)(-0.5f)) & (x <= (float4)(1.0f)));
    return select(r, x, fabs(x) < (float4)(2.5e-38f));
}

inline float softplus_f32(float x) {
    return select(op_log1p(exp(x)), x, x > 20.0f);
}

inline float4 softplus_f32_4(float4 x) {
    return select(op_log1p4(exp(x)), x, x > (float4)(20.0f));
}

kernel void kernel_softplus_f32(
        global const float * src0,
        ulong                offset0,
        global       float * dst,
        ulong                offsetd
) {
    src0 = (global float*)((global char*)src0 + offset0);
    dst  = (global float*)((global char*)dst + offsetd);

    dst[get_global_id(0)] = softplus_f32(src0[get_global_id(0)]);
}

kernel void kernel_softplus_f32_4(
        global const float4 * src0,
        ulong                 offset0,
        global       float4 * dst,
        ulong                 offsetd
) {
    src0 = (global float4*)((global char*)src0 + offset0);
    dst  = (global float4*)((global char*)dst + offsetd);

    dst[get_global_id(0)] = softplus_f32_4(src0[get_global_id(0)]);
}

kernel void kernel_softplus_f16(
        global const half * src0,
        ulong               offset0,
        global       half * dst,
        ulong               offsetd
) {
    src0 = (global half*)((global char*)src0 + offset0);
    dst  = (global half*)((global char*)dst + offsetd);

    const float x = convert_float(src0[get_global_id(0)]);
    dst[get_global_id(0)] = convert_half_rte(softplus_f32(x));
}

kernel void kernel_softplus_f16_4(
        global const half4 * src0,
        ulong                offset0,
        global       half4 * dst,
        ulong                offsetd
) {
    src0 = (global half4*)((global char*)src0 + offset0);
    dst  = (global half4*)((global char*)dst + offsetd);

    const float4 x = convert_float4(src0[get_global_id(0)]);
    dst[get_global_id(0)] = convert_half4_rte(softplus_f32_4(x));
}

kernel void kernel_softplus_f32_nc(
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

        *y = softplus_f32(*x);
    }
}

kernel void kernel_softplus_f16_nc(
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
        global const half * hx = (global const half *)(src0 + i3*nb03 + i2*nb02 + i1*nb01 + i0*nb00);
        global       half * hy = (global       half *)(dst  + i3*nb3  + i2*nb2  + i1*nb1  + i0*nb0);

        const float x = convert_float(*hx);
        *hy = convert_half_rte(softplus_f32(x));
    }
}

// The gated-delta-net decay gate and beta in one launch:
//   gate[h, t] = softplus(alpha[h, t] + dt[h]) * a[h],  beta_out[h, t] = sigmoid(beta[h, t])
// alpha rows are contiguous (row stride nba1); beta elements sit at h*nbb1 + t*nbb2.
// One work-item per 4 heads of one token.
kernel void kernel_gdn_gate_beta_f32_4(
        global const char * alpha,
        ulong               offset_a,
        ulong               nba1,
        global const char * dt,
        ulong               offset_dt,
        global const char * a,
        ulong               offset_ga,
        global const char * beta,
        ulong               offset_b,
        ulong               nbb1,
        ulong               nbb2,
        global       char * gate,
        ulong               offset_g,
        global       char * beta_out,
        ulong               offset_bo,
        int                 n_head,
        int                 n_tok
) {
    const int j = get_global_id(0);
    const int t = get_global_id(1);
    if (4*j >= n_head || t >= n_tok) {
        return;
    }
    const float4 x  = vload4(j, (global const float *)(alpha + offset_a + t*nba1));
    const float4 b  = vload4(j, (global const float *)(dt + offset_dt));
    const float4 ga = vload4(j, (global const float *)(a + offset_ga));
    const float4 g  = softplus_f32_4(x + b) * ga;
    vstore4(g, j, (global float *)(gate + offset_g) + t*n_head);

    global float * bo = (global float *)(beta_out + offset_bo) + t*n_head;
    for (int c = 0; c < 4; ++c) {
        const int h = 4*j + c;
        const float v = *(global const float *)(beta + offset_b + h*nbb1 + t*nbb2);
        bo[h] = 1.0f / (1.0f + exp(-v));
    }
}
