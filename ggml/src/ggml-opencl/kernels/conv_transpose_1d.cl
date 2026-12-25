// Gather the input samples that reach each output sample, without atomics.
kernel void kernel_conv_transpose_1d_f32(
        global const uchar * src0, ulong offset0,
        global const uchar * src1, ulong offset1,
        global       uchar * dst,  ulong offsetd,
        long k, long c_out, long c_in, long t_in, long t_out, int stride) {
    global const float * w   = (global const float *)(src0 + offset0);
    global const float * x   = (global const float *)(src1 + offset1);
    global       float * out = (global       float *)(dst  + offsetd);
    const long t  = get_global_id(0);
    const long oc = get_global_id(1);
    const long first = max(0L, (t - k + stride) / stride);
    const long last  = min(t_in - 1, t / stride);
    float sum = 0.0f;
    for (long c = 0; c < c_in; ++c) {
        global const float * wc = w + (c*c_out + oc)*k + t;
        global const float * xc = x + c*t_in;
        for (long i = first; i <= last; ++i) {
            sum += wc[-i*stride] * xc[i];
        }
    }
    out[oc*t_out + t] = sum;
}
