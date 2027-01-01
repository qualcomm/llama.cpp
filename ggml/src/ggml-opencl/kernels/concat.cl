// concat is a pure copy, so the kernels are keyed by element byte size
// (1/2/4/8) rather than logical type, matching the CUDA backend.

#define KERNEL_CONCAT(SUFFIX, T)                                                     \
kernel void kernel_concat_##SUFFIX(                                                  \
    global  const char * src0,                                                       \
    ulong                offset0,                                                    \
    global  const char * src1,                                                       \
    ulong                offset1,                                                    \
    global        char * dst,                                                        \
    ulong                offsetd,                                                    \
    int             ne00,                                                            \
    int             ne01,                                                            \
    int             ne02,                                                            \
    int             ne03,                                                            \
    ulong           nb00,                                                            \
    ulong           nb01,                                                            \
    ulong           nb02,                                                            \
    ulong           nb03,                                                            \
    ulong           nb10,                                                            \
    ulong           nb11,                                                            \
    ulong           nb12,                                                            \
    ulong           nb13,                                                            \
    int             ne0,                                                             \
    ulong           nb0,                                                             \
    ulong           nb1,                                                             \
    ulong           nb2,                                                             \
    ulong           nb3,                                                             \
    int             dim                                                              \
) {                                                                                  \
    src0 = src0 + offset0;                                                           \
    src1 = src1 + offset1;                                                           \
    dst  = dst  + offsetd;                                                           \
                                                                                     \
    const int i3 = get_group_id(2);                                                  \
    const int i2 = get_group_id(1);                                                  \
    const int i1 = get_group_id(0);                                                  \
                                                                                     \
    int o[4] = {0, 0, 0, 0};                                                         \
    o[dim] = dim == 0 ? ne00 : (dim == 1 ? ne01 : (dim == 2 ? ne02 : ne03));         \
                                                                                     \
    global const T * x;                                                              \
                                                                                     \
    for (int i0 = get_local_id(0); i0 < ne0; i0 += get_local_size(0)) {              \
        if (i0 < ne00 && i1 < ne01 && i2 < ne02 && i3 < ne03) {                      \
            x = (global const T *)(src0 + (i3       )*nb03 + (i2       )*nb02 + (i1       )*nb01 + (i0       )*nb00); \
        } else {                                                                     \
            x = (global const T *)(src1 + (i3 - o[3])*nb13 + (i2 - o[2])*nb12 + (i1 - o[1])*nb11 + (i0 - o[0])*nb10); \
        }                                                                            \
                                                                                     \
        global T * y = (global T *)(dst + i3*nb3 + i2*nb2 + i1*nb1 + i0*nb0);        \
                                                                                     \
        *y = *x;                                                                     \
    }                                                                                \
}

KERNEL_CONCAT(b1, char)
KERNEL_CONCAT(b2, short)
KERNEL_CONCAT(b4, int)
KERNEL_CONCAT(b8, long)

// packed variant for the common dim==0, small-ne0 case (4-byte elements only).
kernel void kernel_concat_b4_pack(
    global  const char * src0,
    ulong                offset0,
    global  const char * src1,
    ulong                offset1,
    global        char * dst,
    ulong                offsetd,
    int             ne00,
    int             ne01,
    int             ne02,
    int             ne03,
    ulong           nb00,
    ulong           nb01,
    ulong           nb02,
    ulong           nb03,
    ulong           nb10,
    ulong           nb11,
    ulong           nb12,
    ulong           nb13,
    int             ne0,
    ulong           nb0,
    ulong           nb1,
    ulong           nb2,
    ulong           nb3,
    int             dim,
    int             ne1,
    int             ne2,
    int             ne3
) {
    src0 = src0 + offset0;
    src1 = src1 + offset1;
    dst  = dst  + offsetd;

    int lsz = get_local_size(0);
    int tpr = min(ne0, lsz);          // threads per row
    int rpw = lsz / tpr;              // rows per workgroup
    int lid = get_local_id(0);
    int row = get_group_id(0)*rpw + lid / tpr;
    int lane = lid - (lid / tpr) * tpr;

    int nrows = ne1*ne2*ne3;
    if (row >= nrows) {
        return;
    }

    int i1 = row % ne1;
    int t  = row / ne1;
    int i2 = t % ne2;
    int i3 = t / ne2;

    int o[4] = {0, 0, 0, 0};
    o[dim] = dim == 0 ? ne00 : (dim == 1 ? ne01 : (dim == 2 ? ne02 : ne03));

    for (int i0 = lane; i0 < ne0; i0 += tpr) {
        global const int * x;
        if (i0 < ne00 && i1 < ne01 && i2 < ne02 && i3 < ne03) {
            x = (global const int *)(src0 + (i3       )*nb03 + (i2       )*nb02 + (i1       )*nb01 + (i0       )*nb00);
        } else {
            x = (global const int *)(src1 + (i3 - o[3])*nb13 + (i2 - o[2])*nb12 + (i1 - o[1])*nb11 + (i0 - o[0])*nb10);
        }

        global int * y = (global int *)(dst + i3*nb3 + i2*nb2 + i1*nb1 + i0*nb0);

        *y = *x;
    }
}

// dim 0 concat whose second source is a transposed view (contiguous along dim 1), the shape of
// a gated-delta-net conv input: concat(conv_state [d_conv-1, C], transpose(qkv) [T, C]). The
// generic kernel walks i0 per lane, so every read of src1 is a row stride apart. A workgroup
// (64, 4) moves 64 x 64 (i0, i1) of src1 through local memory: reads along i1, writes along
// i0; the i0-first tile also copies the ne00 src0 elements of its 64 rows.
kernel void kernel_concat_b4_t(
    global  const char * src0,
    ulong                offset0,
    global  const char * src1,
    ulong                offset1,
    global        char * dst,
    ulong                offsetd,
    int             ne00,
    int             ne1,
    int             ne10,
    ulong           nb00,
    ulong           nb01,
    ulong           nb02,
    ulong           nb10,
    ulong           nb12,
    ulong           nb0,
    ulong           nb1,
    ulong           nb2
) {
    local int t[64][65];

    src0 = src0 + offset0;
    src1 = src1 + offset1;
    dst  = dst  + offsetd;

    const int lx = get_local_id(0);
    const int ly = get_local_id(1);
    const int a0 = get_group_id(0) * 64;   // i1 (row) tile
    const int j0 = get_group_id(1) * 64;   // i0 tile of src1
    const int i2 = get_group_id(2);

    for (int r = ly; r < 64; r += 4) {
        const int j  = j0 + r;
        const int i1 = a0 + lx;
        if (j < ne10 && i1 < ne1) {
            t[r][lx] = *(global const int *)(src1 + i2*nb12 + (ulong)j*nb10 + (ulong)i1*4);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int c = ly; c < 64; c += 4) {
        const int i1 = a0 + c;
        const int j  = j0 + lx;
        if (i1 < ne1 && j < ne10) {
            *(global int *)(dst + i2*nb2 + (ulong)i1*nb1 + (ulong)(ne00 + j)*nb0) = t[lx][c];
        }
        if (get_group_id(1) == 0 && i1 < ne1 && lx < ne00) {
            *(global int *)(dst + i2*nb2 + (ulong)i1*nb1 + (ulong)lx*nb0) =
                *(global const int *)(src0 + i2*nb02 + (ulong)i1*nb01 + (ulong)lx*nb00);
        }
    }
}

// dim 1..3 concat of contiguous rows of 4-byte elements. One work-item copies 4 elements, so a
// few long rows (the conv state of a gated delta net, 8192 x 6) fill the GPU.
kernel void kernel_concat_b4_rows(
    global  const char * src0,
    ulong                offset0,
    global  const char * src1,
    ulong                offset1,
    global        char * dst,
    ulong                offsetd,
    int             ne01,
    int             ne02,
    int             ne03,
    ulong           nb01,
    ulong           nb02,
    ulong           nb03,
    ulong           nb11,
    ulong           nb12,
    ulong           nb13,
    int             ne0,
    int             ne2,
    ulong           nb1,
    ulong           nb2,
    ulong           nb3,
    int             dim
) {
    const int i0  = get_global_id(0);
    const int i1  = get_global_id(1);
    const int i23 = get_global_id(2);
    const int i2  = i23 % ne2;
    const int i3  = i23 / ne2;

    if (i0 >= ne0/4) {
        return;
    }

    global const char * x;
    if (i1 < ne01 && i2 < ne02 && i3 < ne03) {
        x = src0 + offset0 + i3*nb03 + i2*nb02 + i1*nb01;
    } else {
        x = src1 + offset1 + (i3 - (dim == 3 ? ne03 : 0))*nb13 + (i2 - (dim == 2 ? ne02 : 0))*nb12 +
            (i1 - (dim == 1 ? ne01 : 0))*nb11;
    }

    vstore4(vload4(i0, (global const int *)x), i0, (global int *)(dst + offsetd + i3*nb3 + i2*nb2 + i1*nb1));
}
