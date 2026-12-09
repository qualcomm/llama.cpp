kernel void kernel_ssm_conv_f32_f32(
    global char * src0,
    ulong         offset0,
    global char * src1,
    ulong         offset1,
    global char * dst,
    ulong         offsetd,
    ulong         nb00,
    ulong         nb01,
    ulong         nb02,
    int           ne10,
    ulong         nb11,
    ulong         nb0,
    ulong         nb1,
    ulong         nb2
){
    src0 = src0 + offset0;
    src1 = src1 + offset1;
    dst  = dst  + offsetd;

    int ir = get_global_id(0);
    int i2 = get_global_id(1);
    int i3 = get_global_id(2);

    int nc  = ne10;

    global float * s = (global float *) (src0 + ir*nb01 + i2*nb00 + i3*nb02);
    global float * c = (global float *) (src1 + ir*nb11);
    global float * d = (global float *) (dst  + ir*nb0  + i2*nb1  + i3*nb2);

    float sumf = 0.0f;

    for (int i0 = 0; i0 < nc; ++i0) {
        sumf += s[i0] * c[i0];
    }

    d[0] = sumf;
}

kernel void kernel_ssm_conv_f32_f32_4(
    global char * src0,
    ulong         offset0,
    global char * src1,
    ulong         offset1,
    global char * dst,
    ulong         offsetd,
    ulong         nb00,
    ulong         nb01,
    ulong         nb02,
    int           ne10,
    ulong         nb11,
    ulong         nb0,
    ulong         nb1,
    ulong         nb2
) {
    src0 = src0 + offset0;
    src1 = src1 + offset1;
    dst  = dst  + offsetd;

    int ir = get_global_id(0);
    int i2 = get_global_id(1);
    int i3 = get_global_id(2);

    int nc = ne10;

    global float4 * s = (global float4 *) (src0 + ir*nb01 + i2*nb00 + i3*nb02);
    global float4 * c = (global float4 *) (src1 + ir*nb11);
    global float  * d = (global float  *) (dst  + ir*nb0  + i2*nb1  + i3*nb2);

    float sumf = 0.0f;

    for (int i0 = 0; i0 < nc/4; ++i0) {
        sumf += dot(s[i0], c[i0]);
    }

    d[0] = sumf;
}

// One work item makes TPI consecutive tokens of one channel. The window slides by one element
// per token, so keeping it in registers costs one input load per output, against nc input loads
// plus nc weight loads when a work item makes a single output.
kernel void kernel_ssm_conv_f32_f32_tpi(
    global char * src0,
    ulong         offset0,
    global char * src1,
    ulong         offset1,
    global char * dst,
    ulong         offsetd,
    ulong         nb00,
    ulong         nb01,
    ulong         nb02,
    int           ne10,
    ulong         nb11,
    ulong         nb0,
    ulong         nb1,
    ulong         nb2,
    int           ne1,
    int           tpi
) {
    src0 = src0 + offset0;
    src1 = src1 + offset1;
    dst  = dst  + offsetd;

    int ir = get_global_id(0);
    int t0 = get_global_id(1)*tpi;
    int i3 = get_global_id(2);

    if (t0 >= ne1) {
        return;
    }

    int nc = ne10;
    int nt = min(tpi, ne1 - t0);

    global float * s = (global float *) (src0 + ir*nb01 + t0*nb00 + i3*nb02);
    global float * c = (global float *) (src1 + ir*nb11);
    global char  * d = dst + ir*nb0 + t0*nb1 + i3*nb2;

    if (nc == 4) {
        const float w0 = c[0];
        const float w1 = c[1];
        const float w2 = c[2];
        const float w3 = c[3];

        float x0 = s[0];
        float x1 = s[1];
        float x2 = s[2];

        for (int t = 0; t < nt; ++t) {
            const float x3 = s[t + 3];

            *(global float *)(d + t*nb1) = x0*w0 + x1*w1 + x2*w2 + x3*w3;

            x0 = x1;
            x1 = x2;
            x2 = x3;
        }

        return;
    }

    for (int t = 0; t < nt; ++t) {
        float sumf = 0.0f;

        for (int i0 = 0; i0 < nc; ++i0) {
            sumf += s[t + i0] * c[i0];
        }

        *(global float *)(d + t*nb1) = sumf;
    }
}

// Width-4 conv for prefill through a local tile. The conv input runs along tokens and the output
// along channels, so a work item per channel reads with a row stride and a work item per token
// writes with one. The tile reads LT_TOK+3 tokens of LT_CH channels along the rows, then each
// work item makes one channel for half of the tokens, so neighbouring work items write
// neighbouring channels. Needs src0 contiguous along tokens (nb00 == 4).
#define LT_CH  32
#define LT_TOK 64

kernel void kernel_ssm_conv_f32_f32_lt(
    global char * src0,
    ulong         offset0,
    global char * src1,
    ulong         offset1,
    global char * dst,
    ulong         offsetd,
    ulong         nb01,
    ulong         nb02,
    ulong         nb11,
    ulong         nb0,
    ulong         nb1,
    ulong         nb2,
    int           ne01,
    int           ne1
) {
    local float tile[LT_CH][LT_TOK + 4];

    src0 = src0 + offset0;
    src1 = src1 + offset1;
    dst  = dst  + offsetd;

    const int lid = get_local_id(0);
    const int c0  = get_group_id(0)*LT_CH;
    const int t0  = get_group_id(1)*LT_TOK;
    const int i3  = get_group_id(2);

    const int nch = min(LT_CH, ne01 - c0);
    const int nin = min(LT_TOK, ne1 - t0) + 3;

    for (int r = 0; r < nch; ++r) {
        global const float * s = (global const float *)(src0 + (c0 + r)*nb01 + i3*nb02) + t0;
        if (lid < nin) {
            tile[r][lid] = s[lid];
        }
        if (lid + 64 < nin) {
            tile[r][lid + 64] = s[lid + 64];
        }
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    const int r = lid & (LT_CH - 1);
    if (r >= nch) {
        return;
    }

    global const float * c = (global const float *)(src1 + (c0 + r)*nb11);
    const float w0 = c[0];
    const float w1 = c[1];
    const float w2 = c[2];
    const float w3 = c[3];

    const int tb = (lid >> 5)*(LT_TOK/2);
    const int te = min(tb + LT_TOK/2, nin - 3);

    global char * d = dst + (c0 + r)*nb0 + i3*nb2;

    for (int t = tb; t < te; ++t) {
        const float v = tile[r][t]*w0 + tile[r][t + 1]*w1 + tile[r][t + 2]*w2 + tile[r][t + 3]*w3;
        *(global float *)(d + (t0 + t)*nb1) = v;
    }
}
