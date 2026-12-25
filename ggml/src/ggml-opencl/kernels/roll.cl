// One work-group per destination row; shifts are in [0, ne).
kernel void kernel_roll_f32(
        global const uchar * src0, ulong offset0,
        global       uchar * dst,  ulong offsetd,
        int ne0, int ne1, int ne2, int ne3,
        ulong nb01, ulong nb02, ulong nb03,
        int s0, int s1, int s2, int s3) {
    const int i1 = get_group_id(0);
    const int i2 = get_group_id(1);
    const int i3 = get_group_id(2);
    const int j1 = i1 >= s1 ? i1 - s1 : i1 - s1 + ne1;
    const int j2 = i2 >= s2 ? i2 - s2 : i2 - s2 + ne2;
    const int j3 = i3 >= s3 ? i3 - s3 : i3 - s3 + ne3;

    global const float * x = (global const float *)(src0 + offset0 + j3*nb03 + j2*nb02 + j1*nb01);
    global       float * y = (global       float *)(dst  + offsetd) + (((long) i3*ne2 + i2)*ne1 + i1)*ne0;
    for (int i0 = get_local_id(0); i0 < ne0; i0 += get_local_size(0)) {
        y[i0] = x[i0 >= s0 ? i0 - s0 : i0 - s0 + ne0];
    }
}
