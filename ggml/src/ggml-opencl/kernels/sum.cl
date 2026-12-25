// sum of all elements, one work-group for the whole tensor
kernel void kernel_sum_f32(
    global char * src0,
    ulong         offset0,
    global char * dst,
    ulong         offsetd,
    int           ne00,
    int           ne01,
    int           ne02,
    int           ne03,
    ulong         nb00,
    ulong         nb01,
    ulong         nb02,
    ulong         nb03
) {
    src0 = src0 + offset0;
    dst  = dst  + offsetd;

    const int lid   = get_local_id(0);
    const int lsize = get_local_size(0);

    local float lmem[1024];

    float sumf = 0.0f;
    for (int i3 = 0; i3 < ne03; ++i3) {
        for (int i2 = 0; i2 < ne02; ++i2) {
            for (int i1 = 0; i1 < ne01; ++i1) {
                global char * src_row = src0 + i1*nb01 + i2*nb02 + i3*nb03;
                for (int i0 = lid; i0 < ne00; i0 += lsize) {
                    sumf += *(global float *)(src_row + i0*nb00);
                }
            }
        }
    }

    lmem[lid] = sumf;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int s = lsize/2; s > 0; s /= 2) {
        if (lid < s) {
            lmem[lid] += lmem[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0) {
        *(global float *)dst = lmem[0];
    }
}
