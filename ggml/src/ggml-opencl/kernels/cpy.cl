#pragma OPENCL EXTENSION cl_khr_fp16 : enable

//------------------------------------------------------------------------------
// cpy
//------------------------------------------------------------------------------

// Destination index of a copy element, unflattened over the dst dims. Computed once per work
// item and then advanced with a carry: a 64-bit div/mod chain per element costs ~6x decode on the
// Adreno 740 (E031.41), where these copies run on every token. 64-bit division is emulated there,
// so take the 32-bit path whenever the index fits.
inline int4 cpy_dst_idx(ulong n, int ne0, int ne1, int ne2) {
    if (n <= 0xFFFFFFFFul) {
        const uint m  = (uint)n;
        const uint q0 = m / (uint)ne0;
        const uint q1 = q0 / (uint)ne1;
        const uint q2 = q1 / (uint)ne2;
        return (int4)((int)(m - q0*ne0), (int)(q0 - q1*ne1), (int)(q1 - q2*ne2), (int)q2);
    }
    const ulong q0 = n / ne0;
    const ulong q1 = q0 / ne1;
    const ulong q2 = q1 / ne2;
    return (int4)((int)(n - q0*ne0), (int)(q0 - q1*ne1), (int)(q1 - q2*ne2), (int)q2);
}

inline void cpy_dst_next(int4 * i, int step, int ne0, int ne1, int ne2) {
    int c = (*i).s0 + step;
    if (c < ne0) { (*i).s0 = c; return; }
    int q = c / ne0; (*i).s0 = c - q*ne0;
    c = (*i).s1 + q;
    if (c < ne1) { (*i).s1 = c; return; }
    q = c / ne1; (*i).s1 = c - q*ne1;
    c = (*i).s2 + q;
    if (c < ne2) { (*i).s2 = c; return; }
    q = c / ne2; (*i).s2 = c - q*ne2;
    (*i).s3 += q;
}

inline ulong cpy_dst_off(int4 i, ulong nb0, ulong nb1, ulong nb2, ulong nb3) {
    return (ulong)i.s0*nb0 + (ulong)i.s1*nb1 + (ulong)i.s2*nb2 + (ulong)i.s3*nb3;
}

kernel void kernel_cpy_f16_f16(
        global half * src0,
        ulong offset0,
        global half * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne02,
        int ne03,
        ulong nb00,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        int ne0,
        int ne1,
        int ne2,
        int ne3,
        ulong nb0,
        ulong nb1,
        ulong nb2,
        ulong nb3
) {
    src0 = (global half*)((global char*)src0 + offset0);
    dst = (global half*)((global char*)dst + offsetd);

    int i03 = get_group_id(2);
    int i02 = get_group_id(1);
    int i01 = get_group_id(0);

    int4 di = cpy_dst_idx((((ulong)i03 * ne02 + i02) * ne01 + i01) * ne00 + get_local_id(0), ne0, ne1, ne2);
    for (int i00 = get_local_id(0); i00 < ne00; i00 += get_local_size(0)) {
        global const half * src = (global half *)((global char *) src0 + i03*nb03 + i02*nb02 + i01*nb01 + i00*nb00);
        global half * out = (global half *)((global char *) dst + cpy_dst_off(di, nb0, nb1, nb2, nb3));
        out[0] = src[0];
        cpy_dst_next(&di, get_local_size(0), ne0, ne1, ne2);
    }
}

kernel void kernel_cpy_f16_f32(
        global half * src0,
        ulong offset0,
        global float * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne02,
        int ne03,
        ulong nb00,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        int ne0,
        int ne1,
        int ne2,
        int ne3,
        ulong nb0,
        ulong nb1,
        ulong nb2,
        ulong nb3
) {

    src0 = (global half*)((global char*)src0 + offset0);
    dst = (global float*)((global char*)dst + offsetd);

    int i03 = get_group_id(2);
    int i02 = get_group_id(1);
    int i01 = get_group_id(0);

    int4 di = cpy_dst_idx((((ulong)i03 * ne02 + i02) * ne01 + i01) * ne00 + get_local_id(0), ne0, ne1, ne2);
    for (int i00 = get_local_id(0); i00 < ne00; i00 += get_local_size(0)) {
        global const half * src = (global half *)((global char *) src0 + i03*nb03 + i02*nb02 + i01*nb01 + i00*nb00);
        global float * out = (global float *)((global char *) dst + cpy_dst_off(di, nb0, nb1, nb2, nb3));
        out[0] = src[0];
        cpy_dst_next(&di, get_local_size(0), ne0, ne1, ne2);
    }
}

kernel void kernel_cpy_f32_f16(
        global float * src0,
        ulong offset0,
        global half * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne02,
        int ne03,
        ulong nb00,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        int ne0,
        int ne1,
        int ne2,
        int ne3,
        ulong nb0,
        ulong nb1,
        ulong nb2,
        ulong nb3
) {
    src0 = (global float*)((global char*)src0 + offset0);
    dst = (global half*)((global char*)dst + offsetd);

    int i03 = get_group_id(2);
    int i02 = get_group_id(1);
    int i01 = get_group_id(0);

    int4 di = cpy_dst_idx((((ulong)i03 * ne02 + i02) * ne01 + i01) * ne00 + get_local_id(0), ne0, ne1, ne2);
    for (int i00 = get_local_id(0); i00 < ne00; i00 += get_local_size(0)) {
        global const float * src = (global float *)((global char *) src0 + i03*nb03 + i02*nb02 + i01*nb01 + i00*nb00);
        global half * out = (global half *)((global char *) dst + cpy_dst_off(di, nb0, nb1, nb2, nb3));
        out[0] = src[0];
        cpy_dst_next(&di, get_local_size(0), ne0, ne1, ne2);
    }
}

kernel void kernel_cpy_f32_f32(
        global float * src0,
        ulong offset0,
        global float * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne02,
        int ne03,
        ulong nb00,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        int ne0,
        int ne1,
        int ne2,
        int ne3,
        ulong nb0,
        ulong nb1,
        ulong nb2,
        ulong nb3
) {
    src0 = (global float*)((global char*)src0 + offset0);
    dst = (global float*)((global char*)dst + offsetd);

    int i03 = get_group_id(2);
    int i02 = get_group_id(1);
    int i01 = get_group_id(0);

    int4 di = cpy_dst_idx((((ulong)i03 * ne02 + i02) * ne01 + i01) * ne00 + get_local_id(0), ne0, ne1, ne2);
    for (int i00 = get_local_id(0); i00 < ne00; i00 += get_local_size(0)) {
        global const float * src = (global float *)((global char *) src0 + i03*nb03 + i02*nb02 + i01*nb01 + i00*nb00);
        global float * out = (global float *)((global char *) dst + cpy_dst_off(di, nb0, nb1, nb2, nb3));
        out[0] = src[0];
        cpy_dst_next(&di, get_local_size(0), ne0, ne1, ne2);
    }
}

// The A6X compiler crashes on these two kernels' argument counts (GGML_CL_NO_CPY_PACK).
#ifndef GGML_CL_NO_CPY_PACK
kernel void kernel_cpy_f32_f32_pack(
        global float * src0,
        ulong offset0,
        global float * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne02,
        int ne03,
        ulong nb00,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        int ne0,
        int ne1,
        int ne2,
        int ne3,
        ulong nb0,
        ulong nb1,
        ulong nb2,
        ulong nb3
) {
    src0 = (global float*)((global char*)src0 + offset0);
    dst = (global float*)((global char*)dst + offsetd);

    int lsz = get_local_size(0);
    int tpr = min(ne00, lsz);          // threads per row
    int rpw = lsz / tpr;               // rows per workgroup
    int lid = get_local_id(0);
    int row = get_group_id(0)*rpw + lid / tpr;
    int lane = lid - (lid / tpr) * tpr;

    int nrows = ne01*ne02*ne03;
    if (row >= nrows) {
        return;
    }

    int i01 = row % ne01;
    int t   = row / ne01;
    int i02 = t % ne02;
    int i03 = t / ne02;

    int4 di = cpy_dst_idx((ulong)row * ne00 + lane, ne0, ne1, ne2);
    for (int i00 = lane; i00 < ne00; i00 += tpr) {
        global const float * src = (global float *)((global char *) src0 + i03*nb03 + i02*nb02 + i01*nb01 + i00*nb00);
        global float * out = (global float *)((global char *) dst + cpy_dst_off(di, nb0, nb1, nb2, nb3));
        out[0] = src[0];
        cpy_dst_next(&di, tpr, ne0, ne1, ne2);
    }
}

// The pack copy repeated over get_group_id(1) slots: slot s moves the same
// shape from src0 + s*src_step to dst + s*dst_step (byte steps, either sign).
// Serves a run of consecutive cpy nodes that differ only in their offsets, such
// as the K conv-state snapshots a delta-net layer writes into its rollback
// slots, where the source window walks backwards while the slot walks forwards.
kernel void kernel_cpy_f32_f32_pack_slots(
        global float * src0,
        ulong offset0,
        global float * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne02,
        int ne03,
        ulong nb00,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        int ne0,
        int ne1,
        int ne2,
        int ne3,
        ulong nb0,
        ulong nb1,
        ulong nb2,
        ulong nb3,
        long src_step,
        long dst_step,
        int tpr_in,
        int dst_flat
) {
    const long slot = get_group_id(1);
    src0 = (global float*)((global char*)src0 + offset0 + slot*src_step);
    dst = (global float*)((global char*)dst + offsetd + slot*dst_step);

    int lsz = get_local_size(0);
    // The host decides the split so the two cannot disagree; tpr_in <= 0 keeps the old rule.
    int tpr = tpr_in > 0 ? tpr_in : min(ne00, lsz);   // threads per row
    int rpw = lsz / tpr;                              // rows per workgroup
    int lid = get_local_id(0);
    int row = get_group_id(0)*rpw + lid / tpr;
    int lane = lid - (lid / tpr) * tpr;

    int nrows = ne01*ne02*ne03;
    if (row >= nrows) {
        return;
    }

    int i01 = row % ne01;
    int t   = row / ne01;
    int i02 = t % ne02;
    int i03 = t / ne02;

    global float * dst_data;
    if (dst_flat) {
        // The whole copy lands in the destination's first dimension (nrows*ne00 <= ne0)
        // and nb0 is one float, so the unflatten below collapses to i0 = row*ne00 with
        // i1 = i2 = i3 = 0. Taking it directly drops two 64-bit divides per work item,
        // which Adreno emulates. The host sets the flag; see ggml_cl_cpy_slots.
        dst_data = dst + (long)row*ne00;
    } else {
        long n  = (long)row * ne00;
        int i3  = (int)(n / ((long)ne2*ne1*ne0));
        long rm = n - (long)i3*ne2*ne1*ne0;
        int i2  = (int)(rm / ((long)ne1*ne0));
        rm     -= (long)i2*ne1*ne0;
        int i1  = (int)(rm / ne0);
        int i0  = (int)(rm - (long)i1*ne0);
        dst_data = (global float *) ((global char *) dst + i3*nb3 + i2*nb2 + i1*nb1 + i0*nb0);
    }

    global const char * src_row = (global const char *) src0 + i03*nb03 + i02*nb02 + i01*nb01;

    for (int i00 = lane; i00 < ne00; i00 += tpr) {
        dst_data[i00] = *(global const float *)(src_row + i00*nb00);
    }
}
#endif // GGML_CL_NO_CPY_PACK

kernel void kernel_cpy_i32_i32(
        global int * src0,
        ulong offset0,
        global int * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne02,
        int ne03,
        ulong nb00,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        int ne0,
        int ne1,
        int ne2,
        int ne3,
        ulong nb0,
        ulong nb1,
        ulong nb2,
        ulong nb3
) {
    src0 = (global int*)((global char*)src0 + offset0);
    dst = (global int*)((global char*)dst + offsetd);

    int i03 = get_group_id(2);
    int i02 = get_group_id(1);
    int i01 = get_group_id(0);

    int4 di = cpy_dst_idx((((ulong)i03 * ne02 + i02) * ne01 + i01) * ne00 + get_local_id(0), ne0, ne1, ne2);
    for (int i00 = get_local_id(0); i00 < ne00; i00 += get_local_size(0)) {
        global const int * src = (global int *)((global char *) src0 + i03*nb03 + i02*nb02 + i01*nb01 + i00*nb00);
        global int * out = (global int *)((global char *) dst + cpy_dst_off(di, nb0, nb1, nb2, nb3));
        out[0] = src[0];
        cpy_dst_next(&di, get_local_size(0), ne0, ne1, ne2);
    }
}

// Flat contiguous f32 copy.
//
// The row-mapped kernels above put ONE WORKGROUP on each (i01,i02,i03) row and stride that
// row across the workgroup lanes. A copy whose rows are few and enormous therefore runs on
// one compute unit however wide the workgroup is: the mamba2 / gated-delta-net recurrent
// state cache is 524288 x 1, i.e. a single 2 MB row, and lands on 1024 work items total.
// When source and destination are both contiguous the copy is a pure linear move, so give
// it a grid over the whole tensor and 16 bytes per work item instead of 4.
//
// vload4/vstore4 rather than a float4* cast on purpose: they only require the natural
// alignment of the SCALAR type, and these buffers carry an arbitrary 4-byte view offset.
kernel void kernel_cpy_f32_f32_flat(
        global float * src0,
        ulong offset0,
        global float * dst,
        ulong offsetd,
        ulong ne,          // total elements
        ulong n4           // ne / 4, precomputed on the host
) {
    src0 = (global float*)((global char*)src0 + offset0);
    dst  = (global float*)((global char*)dst  + offsetd);

    const ulong i = get_global_id(0);

    if (i < n4) {
        vstore4(vload4(i, src0), i, dst);
    } else if (i == n4) {
        // ne % 4 leftovers, at most three, handled by one work item
        for (ulong t = n4 * 4; t < ne; ++t) {
            dst[t] = src0[t];
        }
    }
}

kernel void kernel_cpy_i32_f32(
        global int * src0,
        ulong offset0,
        global float * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne02,
        int ne03,
        ulong nb00,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        int ne0,
        int ne1,
        int ne2,
        int ne3,
        ulong nb0,
        ulong nb1,
        ulong nb2,
        ulong nb3
) {
    src0 = (global int *) ((global char *) src0 + offset0);
    dst  = (global float *) ((global char *) dst  + offsetd);

    const ulong i01 = get_group_id(0);
    const ulong i02 = get_group_id(1);
    const ulong i03 = get_group_id(2);

    int4 di = cpy_dst_idx(((i03 * ne02 + i02) * ne01 + i01) * ne00 + get_local_id(0), ne0, ne1, ne2);
    for (ulong i00 = get_local_id(0); i00 < ne00; i00 += get_local_size(0)) {
        global const int * src = (global const int *) ((global char *) src0 + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
        global float * out = (global float *) ((global char *) dst + cpy_dst_off(di, nb0, nb1, nb2, nb3));
        out[0] = convert_float(src[0]);
        cpy_dst_next(&di, get_local_size(0), ne0, ne1, ne2);
    }
}


kernel void kernel_cpy_f32_i32(
        global float * src0,
        ulong offset0,
        global int * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne02,
        int ne03,
        ulong nb00,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        int ne0,
        int ne1,
        int ne2,
        int ne3,
        ulong nb0,
        ulong nb1,
        ulong nb2,
        ulong nb3
) {
    src0 = (global float *) ((global char *) src0 + offset0);
    dst  = (global int *) ((global char *) dst  + offsetd);

    const ulong i01 = get_group_id(0);
    const ulong i02 = get_group_id(1);
    const ulong i03 = get_group_id(2);

    int4 di = cpy_dst_idx(((i03 * ne02 + i02) * ne01 + i01) * ne00 + get_local_id(0), ne0, ne1, ne2);
    for (ulong i00 = get_local_id(0); i00 < ne00; i00 += get_local_size(0)) {
        global const float * src = (global const float *) ((global char *) src0 + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
        global int * out = (global int *) ((global char *) dst + cpy_dst_off(di, nb0, nb1, nb2, nb3));
        out[0] = convert_int_rtz(src[0]);
        cpy_dst_next(&di, get_local_size(0), ne0, ne1, ne2);
    }
}

// f32 -> q8_0/q4_0 with the same rounding as set_rows.cl. One work item per block of 32; source block n is dst block n (both contiguous, see supports_op).
// d and qs have separate pointers and strides, so the same kernel writes the AoS layout and the SoA layout made by set_tensor.
#define QK8_0 32
#define QK4_0 32

static inline void cpy_quantize_q8_0_block(global const float * x, global char * qs, global half * d_out) {
    float amax = 0.0f;
    for (int j = 0; j < QK8_0; j++) {
        amax = fmax(amax, fabs(x[j]));
    }

    const float d  = amax / 127.0f;
    const float id = (d != 0.0f) ? 127.0f / amax : 0.0f;

    vstore_half(d, 0, d_out);

    for (int j = 0; j < QK8_0; j++) {
        qs[j] = (char)((int)round(x[j] * id));
    }
}

static inline void cpy_quantize_q4_0_block(global const float * x, global uchar * qs, global half * d_out) {
    float max  = 0.0f;
    float amax = 0.0f;
    for (int j = 0; j < QK4_0; j++) {
        const float v = x[j];
        const float a = fabs(v);
        if (a > amax) {
            amax = a;
            max  = v;
        }
    }

    const float d  = max / -8.0f;
    const float id = (d != 0.0f) ? 1.0f / d : 0.0f;

    vstore_half(d, 0, d_out);

    for (int j = 0; j < QK4_0/2; j++) {
        const int i0 = clamp((int)(x[j]           * id + 8.5f), 0, 15);
        const int i1 = clamp((int)(x[j + QK4_0/2] * id + 8.5f), 0, 15);
        qs[j] = (uchar)i0 | ((uchar)i1 << 4);
    }
}

kernel void kernel_cpy_f32_q8_0(
        global float * src0,
        ulong offset0,
        global char * dst_q,
        ulong offset_q,
        global char * dst_d,
        ulong offset_d,
        ulong q_stride,
        ulong d_stride,
        ulong blk_off,
        int ne00,
        int ne01,
        int ne02,
        ulong nb01,
        ulong nb02,
        ulong nb03
) {
    src0  = (global float *) ((global char *) src0 + offset0);
    dst_q = dst_q + offset_q;
    dst_d = dst_d + offset_d;

    const ulong i01 = get_group_id(0);
    const ulong i02 = get_group_id(1);
    const ulong i03 = get_group_id(2);

    const int   nblk = ne00 / QK8_0;
    const ulong blk0 = blk_off + ((i03 * ne02 + i02) * ne01 + i01) * nblk;

    global const float * src_row = (global const float *) ((global char *) src0 + i01*nb01 + i02*nb02 + i03*nb03);

    for (int ib = get_local_id(0); ib < nblk; ib += get_local_size(0)) {
        const ulong b = blk0 + ib;
        cpy_quantize_q8_0_block(src_row + ib*QK8_0, dst_q + b*q_stride, (global half *) (dst_d + b*d_stride));
    }
}

kernel void kernel_cpy_f32_q4_0(
        global float * src0,
        ulong offset0,
        global uchar * dst_q,
        ulong offset_q,
        global uchar * dst_d,
        ulong offset_d,
        ulong q_stride,
        ulong d_stride,
        ulong blk_off,
        int ne00,
        int ne01,
        int ne02,
        ulong nb01,
        ulong nb02,
        ulong nb03
) {
    src0  = (global float *) ((global char *) src0 + offset0);
    dst_q = dst_q + offset_q;
    dst_d = dst_d + offset_d;

    const ulong i01 = get_group_id(0);
    const ulong i02 = get_group_id(1);
    const ulong i03 = get_group_id(2);

    const int   nblk = ne00 / QK4_0;
    const ulong blk0 = blk_off + ((i03 * ne02 + i02) * ne01 + i01) * nblk;

    global const float * src_row = (global const float *) ((global char *) src0 + i01*nb01 + i02*nb02 + i03*nb03);

    for (int ib = get_local_id(0); ib < nblk; ib += get_local_size(0)) {
        const ulong b = blk0 + ib;
        cpy_quantize_q4_0_block(src_row + ib*QK4_0, dst_q + b*q_stride, (global half *) (dst_d + b*d_stride));
    }
}
