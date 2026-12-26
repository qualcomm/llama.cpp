#include "cl-common.h"

void ggml_cl_load_kernels_repack(ggml_backend_opencl_context * backend_ctx) {
    cl_int err;
    const std::string & compile_opts = backend_ctx->kernel_compile_opts;

    // cvt
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "cvt.cl.h"
        };
#else
        const std::string kernel_src = read_file("cvt.cl");
#endif
        // The E17 compiler (Adreno 850) carries a printf in any program into every program
        // it compiles afterwards in the same process, and the driver then allocates and
        // zeroes a 1 MB printf buffer on each dispatch of those kernels: ~300 us per enqueue
        // against ~50 us. cvt.cl is built early and holds the only printfs that compile on
        // E17 (the q4_0/q4_1/q5_0/q5_1 noshuffle workaround for older compilers), so drop
        // them there. E17 also packs the q5_K qh bits of the Adreno MoE layout wrong
        // (GGML_CL_Q5K_QH_WA builds each word directly).
        const std::string cvt_opts = adreno_art_compiler_quirks(backend_ctx)
            ? compile_opts + " -DGGML_CL_NO_PRINTF_WA -DGGML_CL_Q5K_QH_WA" : compile_opts;
        backend_ctx->program_cvt =
            build_program_from_source(backend_ctx, kernel_src.c_str(), cvt_opts);

        CL_CHECK((backend_ctx->repack.kernel_convert_block_q1_0  = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_q1_0", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_q1_0  = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_q1_0", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_q4_0_noshuffle = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_q4_0_noshuffle", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_q4_0_noshuffle = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_q4_0_noshuffle", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_q4_0  = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_q4_0", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_q4_0  = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_q4_0", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_q4_0_trans4_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_q4_0_trans4_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_q4_0_trans4_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_q4_0_trans4_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_q4_1_noshuffle = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_q4_1_noshuffle", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_q4_1_noshuffle = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_q4_1_noshuffle", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_q4_1  = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_q4_1", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_q4_1  = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_q4_1", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_q4_1_trans4_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_q4_1_trans4_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_q4_1_trans4_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_q4_1_trans4_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_q5_0  = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_q5_0", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_q5_0  = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_q5_0", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_q5_0_noshuffle = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_q5_0_noshuffle", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_q5_0_noshuffle = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_q5_0_noshuffle", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_q5_1_noshuffle = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_q5_1_noshuffle", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_q5_1_noshuffle = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_q5_1_noshuffle", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_q5_0_trans4_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_q5_0_trans4_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_q5_0_trans4_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_q5_0_trans4_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_q5_1  = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_q5_1", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_q5_1  = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_q5_1", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_q5_1_trans4_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_q5_1_trans4_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_q5_1_trans4_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_q5_1_trans4_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_q4_k_trans4_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_q4_k_trans4_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_q4_k_trans4_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_q4_k_trans4_ns", &err), err));
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        CL_CHECK((backend_ctx->repack.kernel_convert_block_q4_k_tiled_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_q4_k_tiled_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_moe_expand_scale_q8_0 = clCreateKernel(backend_ctx->program_cvt, "kernel_moe_expand_scale_q8_0", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_moe_expand_scale_q5_0 = clCreateKernel(backend_ctx->program_cvt, "kernel_moe_expand_scale_q5_0", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_moe_expand_scale_q5_K = clCreateKernel(backend_ctx->program_cvt, "kernel_moe_expand_scale_q5_K", &err), err));
#endif
        CL_CHECK((backend_ctx->repack.kernel_convert_block_q5_k_trans4_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_q5_k_trans4_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_q5_k_trans4_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_q5_k_trans4_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_q6_k_trans4_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_q6_k_trans4_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_q6_k_trans4_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_q6_k_trans4_ns", &err), err));
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        CL_CHECK((backend_ctx->repack.kernel_convert_block_q6_k_tiled_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_q6_k_tiled_ns", &err), err));
#endif
        CL_CHECK((backend_ctx->repack.kernel_convert_block_mxfp4 = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_mxfp4", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_mxfp4_trans = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_mxfp4_trans", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_mxfp4_trans4_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_mxfp4_trans4_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_mxfp4_trans4_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_mxfp4_trans4_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_mxfp4_trans = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_mxfp4_trans", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_mxfp4 = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_mxfp4", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_q8_0  = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_q8_0", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_q8_0  = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_q8_0", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_q8_0_trans  = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_q8_0_trans", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_dequant_q8_0_f16_view_aos = clCreateKernel(backend_ctx->program_cvt, "kernel_dequant_q8_0_f16_view_aos", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_dequant_q8_0_f32_view_aos = clCreateKernel(backend_ctx->program_cvt, "kernel_dequant_q8_0_f32_view_aos", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_dequant_q4_0_f16_view_aos = clCreateKernel(backend_ctx->program_cvt, "kernel_dequant_q4_0_f16_view_aos", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_dequant_q4_0_f32_view_aos = clCreateKernel(backend_ctx->program_cvt, "kernel_dequant_q4_0_f32_view_aos", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_q4_K  = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_q4_K", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_q4_K  = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_q4_K", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_q4_K_noshuffle = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_q4_K_noshuffle", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_q4_K_noshuffle = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_q4_K_noshuffle", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_q5_K  = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_q5_K", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_q5_K  = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_q5_K", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_q5_K_noshuffle = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_q5_K_noshuffle", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_q5_K_noshuffle = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_q5_K_noshuffle", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_q6_K  = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_q6_K", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_q6_K  = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_q6_K", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_q6_K_noshuffle  = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_q6_K_noshuffle", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_q2_k_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_q2_k_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_q2_k_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_q2_k_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_q3_k_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_q3_k_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_q3_k_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_q3_k_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_q6_K_noshuffle  = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_q6_K_noshuffle", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_iq4_nl = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_iq4_nl", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_iq4_nl = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_iq4_nl", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_iq4_nl_noshuffle = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_iq4_nl_noshuffle", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_iq4_xs_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_iq4_xs_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_iq4_xs_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_iq4_xs_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_iq3_s_ns  = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_iq3_s_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_iq3_s_ns  = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_iq3_s_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_iq3_xxs_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_iq3_xxs_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_iq3_xxs_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_iq3_xxs_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_iq2_xxs_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_iq2_xxs_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_iq2_xxs_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_iq2_xxs_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_iq2_xs_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_iq2_xs_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_iq2_xs_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_iq2_xs_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_iq2_s_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_iq2_s_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_iq2_s_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_iq2_s_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_iq1_s_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_iq1_s_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_iq1_s_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_iq1_s_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_block_iq1_m_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_block_iq1_m_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_iq1_m_ns = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_iq1_m_ns", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_restore_block_iq4_nl_noshuffle = clCreateKernel(backend_ctx->program_cvt, "kernel_restore_block_iq4_nl_noshuffle", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_bf16_to_f16 = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_bf16_to_f16", &err), err));
        CL_CHECK((backend_ctx->repack.kernel_convert_f16_to_bf16 = clCreateKernel(backend_ctx->program_cvt, "kernel_convert_f16_to_bf16", &err), err));
        GGML_LOG_CONT(".");
    }

}
static cl_mem ggml_cl_create_temp_upload_buffer(
    cl_context context, cl_command_queue queue,
    size_t nbytes, const void * data,
    const char * tensor_name_for_log)
{
    cl_int err;
    cl_mem buf = clCreateBuffer(context, CL_MEM_READ_WRITE, nbytes, NULL, &err);
    if (err != CL_SUCCESS) {
        clFinish(queue);
        buf = clCreateBuffer(context, CL_MEM_READ_WRITE, nbytes, NULL, &err);
    }
    if (err == CL_SUCCESS) {
        const cl_int werr = clEnqueueWriteBuffer(queue, buf, CL_TRUE, 0, nbytes, data, 0, NULL, NULL);
        if (werr == CL_SUCCESS) {
            return buf;
        }
        clReleaseMemObject(buf);
    }
    buf = clCreateBuffer(context,
        CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR | CL_MEM_HOST_WRITE_ONLY,
        nbytes, NULL, &err);
    if (err != CL_SUCCESS) {
        return NULL;
    }
    void * mapped = clEnqueueMapBuffer(queue, buf, CL_TRUE,
        CL_MAP_WRITE_INVALIDATE_REGION, 0, nbytes, 0, NULL, NULL, &err);
    if (err != CL_SUCCESS) {
        clReleaseMemObject(buf);
        return NULL;
    }
    memcpy(mapped, data, nbytes);
    const cl_int uerr = clEnqueueUnmapMemObject(queue, buf, mapped, 0, NULL, NULL);
    if (uerr != CL_SUCCESS) {
        clReleaseMemObject(buf);
        return NULL;
    }
    if (tensor_name_for_log) {
        GGML_LOG_INFO("ggml_opencl: %s (%.1f MiB) - device alloc failed, using CL_MEM_ALLOC_HOST_PTR fallback\n",
                      tensor_name_for_log, nbytes / 1024.0 / 1024.0);
    }
    return buf;
}

// On the Adreno 619 and 650 every host access flushes the CPU caches for the whole cl_mem.
// Go through a small buffer when the access is a small part of a large one.
// GGML_OPENCL_STAGING=0/1 forces either way.
bool ggml_cl_use_staging(const ggml_backend_opencl_device_context * dev_ctx, ggml_backend_buffer_t buffer, size_t size) {
    static const int env = [] {
        const char * e = getenv("GGML_OPENCL_STAGING");
        return (e && e[0]) ? (e[0] != '0' ? 1 : 0) : -1;
    }();
    const bool on = env >= 0 ? env == 1 :
        dev_ctx->device_version.find("Adreno(TM) 619") != std::string::npos ||
        dev_ctx->device_version.find("Adreno(TM) 650") != std::string::npos;
    return on && size > 0 && size <= buffer->size / 4 &&
           ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

// The scheduler synchronizes before each graph input, so a copy per input costs a GPU round trip
// each. Queue them on the host and send them with one write before the buffer is used.
void ggml_cl_flush_writes(ggml_backend_opencl_context * backend_ctx) {
    if (backend_ctx->queued_writes.empty()) {
        return;
    }

    cl_command_queue queue = backend_ctx->queue;
    const size_t size = backend_ctx->queued_data.size();

    backend_ctx->staging_write.allocate(backend_ctx->context, size);
    CL_CHECK(clEnqueueWriteBuffer(queue, backend_ctx->staging_write.buffer, CL_TRUE, 0, size, backend_ctx->queued_data.data(), 0, NULL, NULL));
    for (const auto & w : backend_ctx->queued_writes) {
        CL_CHECK(clEnqueueCopyBuffer(queue, backend_ctx->staging_write.buffer, w.dst, w.src_offset, w.dst_offset, w.size, 0, NULL, NULL));
        CL_CHECK(clReleaseMemObject(w.dst));
    }
    backend_ctx->queued_writes.clear();
    backend_ctx->queued_data.clear();
}

void ggml_backend_opencl_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_opencl_device_context * dev_ctx = (ggml_backend_opencl_device_context *) buffer->buft->device->context;
    ggml_backend_opencl_context * backend_ctx = dev_ctx->backend_ctx;

    cl_context context = backend_ctx->context;
    cl_command_queue queue = backend_ctx->queue;

#ifdef GGML_OPENCL_SOA_Q
    // q2_0 has the same 2 + 16 byte block (64 weights instead of 128), so it shares the
    // q1_0 SOA split and its convert/restore kernels; each type has its own Adreno transpose.
    if (tensor->type == GGML_TYPE_Q1_0 || tensor->type == GGML_TYPE_Q2_0) {
        ggml_tensor_extra_cl * extra_orig = (ggml_tensor_extra_cl *)tensor->extra;
        GGML_ASSERT(extra_orig && "Tesnors in OpenCL backend should have been allocated and initialized");

        // Allocate the new extra and create aliases from the original.
        ggml_backend_opencl_buffer_context * ctx = (ggml_backend_opencl_buffer_context *) buffer->context;
        ggml_tensor_extra_cl_q1_0 * extra = ctx->ggml_opencl_alloc_temp_tensor_extra_q1_0();

        // q1_0 / q2_0 block = ggml_half d + 16 quant bytes = 18 bytes
        size_t size_d = ggml_nelements(tensor)/ggml_blck_size(tensor->type)*sizeof(ggml_fp16_t);
        size_t size_q = ggml_nelements(tensor)/ggml_blck_size(tensor->type)*(ggml_type_size(tensor->type) - sizeof(ggml_fp16_t));
        GGML_ASSERT(size_d + size_q == ggml_nbytes(tensor) && "Incorrect tensor size");

        cl_int err;
        cl_mem data_device = clCreateBuffer(context, CL_MEM_READ_WRITE,
            ggml_nbytes(tensor), NULL, &err);
        CL_CHECK(err);
        CL_CHECK(clEnqueueWriteBuffer(
            queue, data_device, CL_TRUE, 0,
            ggml_nbytes(tensor), data, 0, NULL, NULL));

        // The original tensor memory is divided into scales and quants, i.e.,
        // we first store scales, then quants.
        cl_buffer_region region;

        // Create subbuffer for scales.
        region.origin = align_to(extra_orig->offset + tensor->view_offs + offset, backend_ctx->alignment);
        region.size = size_d;
        extra->d = clCreateSubBuffer(
            extra_orig->data_device, CL_MEM_READ_WRITE,
            CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
        CL_CHECK(err);
        auto previous_origin = region.origin;

        // Create subbuffer for quants.
        region.origin = align_to(previous_origin + size_d, backend_ctx->alignment);
        region.size = size_q;
        extra->q = clCreateSubBuffer(
            extra_orig->data_device, CL_MEM_READ_WRITE,
            CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
        CL_CHECK(err);

        cl_kernel kernel = backend_ctx->repack.kernel_convert_block_q1_0;

        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &data_device));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &extra->q));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &extra->d));

        size_t global_work_size[] = {(size_t)ggml_nelements(tensor)/ggml_blck_size(tensor->type), 1, 1};
        size_t local_work_size[] = {64, 1, 1};

        cl_event evt;
        CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 3, NULL, global_work_size, local_work_size, 0, NULL, &evt));
        CL_CHECK(clWaitForEvents(1, &evt));
        CL_CHECK(clReleaseEvent(evt));
        CL_CHECK(clReleaseMemObject(data_device));

        tensor->extra = extra;

        // q is uint32 (32 sign bits each); d is one half per 128-block.
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        if (tensor->type == GGML_TYPE_Q1_0 && enable_adreno_trans_weight(backend_ctx, tensor)) {
            int M = tensor->ne[1];   // ne01
            int K = tensor->ne[0];   // ne00

            GGML_ASSERT(K % 128 == 0);
            GGML_ASSERT(M % 4 == 0);
            GGML_ASSERT(tensor->ne[2] == 1);
            GGML_ASSERT(tensor->ne[3] == 1);

            transpose_2d_as_32b(backend_ctx, extra->q, extra->q, size_q, K/32,  M);
            transpose_2d_as_16b(backend_ctx, extra->d, extra->d, size_d, K/128, M);
        } // end transpose
        if (ggml_cl_q2_0_is_trans(backend_ctx, tensor)) {
            int M = tensor->ne[1];   // ne01
            int K = tensor->ne[0];   // ne00

            GGML_ASSERT(K % 64 == 0);
            GGML_ASSERT(M % 4 == 0);

            transpose_2d_as_32b(backend_ctx, extra->q, extra->q, size_q, K/16, M);
            transpose_2d_as_16b(backend_ctx, extra->d, extra->d, size_d, K/64, M);
        }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

        return;
    }
    // We separate the quantized bits and scale from block_q4_0 by using an
    // additional kernel, where each thread handles a block. We first read the
    // original weights into a temporary buffer, then create two separate
    // buffers for quantized bits and scales, which are then populated by the
    // conversion kernel.
    if (tensor->type == GGML_TYPE_Q4_0) {
        // Views can't SoA-ify here — parent owns the layout (see q8_0 guard).
        // A view of an AoS tensor (the KV cache, written by a state restore)
        // is written in place.
        if (tensor->view_src != nullptr || !ggml_is_contiguous(tensor)) {
            if (!ggml_cl_is_q4_0_soa(tensor)) {
                ggml_tensor_extra_cl * extra_aos = (ggml_tensor_extra_cl *) tensor->extra;
                CL_CHECK(clEnqueueWriteBuffer(
                    queue, extra_aos->data_device, CL_TRUE,
                    extra_aos->offset + tensor->view_offs + offset,
                    size, data, 0, NULL, NULL));
            }
            return;
        }
        // Tensors should have been preallocated, therefore they should
        // already have ggml_tensor_extra_cl as extra.
        ggml_tensor_extra_cl * extra_orig = (ggml_tensor_extra_cl *)tensor->extra;
        GGML_ASSERT(extra_orig && "Tesnors in OpenCL backend should have been allocated and initialized");

        // Allocate the new extra and create aliases from the original.
        ggml_backend_opencl_buffer_context * ctx = (ggml_backend_opencl_buffer_context *) buffer->context;
        ggml_tensor_extra_cl_q4_0 * extra = ctx->ggml_opencl_alloc_temp_tensor_extra_q4_0();

        size_t size_d = ggml_nelements(tensor)/ggml_blck_size(tensor->type)*sizeof(ggml_fp16_t);
        size_t size_q = ggml_nelements(tensor)/ggml_blck_size(tensor->type)*ggml_blck_size(tensor->type)/2;
        GGML_ASSERT(size_d + size_q == ggml_nbytes(tensor) && "Incorrect tensor size");

        cl_int err;
        cl_mem data_device = ggml_cl_create_temp_upload_buffer(context, queue, ggml_nbytes(tensor), data, tensor->name);
        GGML_ASSERT(data_device != NULL && "set_tensor: temp upload buffer alloc failed");

        // We consider the specified offset arg as always, although For weights
        // the offset arg should be 0 (we do not assert this).
        //GGML_ASSERT(offset == 0);

        // We create subbuffers from the original tensor buffer for scales and
        // quants - i.e., scales and quants are aliases into the buffer object
        // that backs the original tensor. This is a cleaner way to adapt to the
        // new memory management.
        // In the old code, we allocate new buffers for scales and quants
        // respectively, which could still be done but would result in double
        // allocation; properly deallocating the preallocated buffer that backs
        // the tensors is tricky and would leak the backend specific information
        // into the general backend code.
        // Does this create misaligned subbuffers (alignment is 1024) in certain
        // cases ?
        cl_buffer_region region;

        // The original tensor memory is divided into scales and quants, i.e.,
        // we first store scales, then quants.
        // Create subbuffer for scales.
        region.origin = align_to(extra_orig->offset + tensor->view_offs + offset, backend_ctx->alignment);
        region.size = size_d;
        extra->d = clCreateSubBuffer(
            extra_orig->data_device, CL_MEM_READ_WRITE,
            CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
        CL_CHECK(err);
        auto previous_origin = region.origin;

        // Create subbuffer for quants.
        region.origin = align_to(previous_origin + size_d, backend_ctx->alignment);
        region.size = size_q;
        extra->q = clCreateSubBuffer(
            extra_orig->data_device, CL_MEM_READ_WRITE,
            CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
        CL_CHECK(err);

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        // Adreno moe q4_0 kernel needs special transpose and unshuffling
        if (use_adreno_moe_kernels(backend_ctx, tensor)) {
            cl_kernel kernel = backend_ctx->repack.kernel_convert_block_q4_0_trans4_ns;

            int ne00 = tensor->ne[0];
            int ne01 = tensor->ne[1];
            int ne02 = tensor->ne[2];
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &data_device));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &extra->q));
            CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &extra->d));
            CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int), &ne00));
            CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int), &ne01));

            size_t global_work_size[3] = {static_cast<size_t>(((ne01 + 63) / 64) * 64), static_cast<size_t>(ne00 / 32), static_cast<size_t>(ne02)};
            size_t local_work_size[3] = {64, 2, 1};

            cl_event evt;
            CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 3, NULL, global_work_size, local_work_size, 0, NULL, &evt));
            CL_CHECK(clWaitForEvents(1, &evt));
            CL_CHECK(clReleaseEvent(evt));
            CL_CHECK(clReleaseMemObject(data_device));

            // Create image for Q
            cl_image_format img_format_q = {CL_R, CL_UNSIGNED_INT32};
            cl_image_desc img_desc_q = {
                CL_MEM_OBJECT_IMAGE1D_BUFFER,
                static_cast<size_t>(ggml_nelements(tensor) / 8),
                0, 0, 0, 0, 0, 0, 0,
                { extra->q }
            };
            extra->q_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_format_q, &img_desc_q, NULL, &err);
            tensor->extra = extra;
            // MoE tensors are also SOA'ed
            ctx->q4_0_soa_tensors.insert(tensor);

            return;
        }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        cl_kernel kernel = backend_ctx->repack.kernel_convert_block_q4_0;

        // The optimized kernels need weights in natural order, so unshuffle.
        if (use_adreno_kernels(backend_ctx, tensor)) {
            kernel = backend_ctx->repack.kernel_convert_block_q4_0_noshuffle;
        }
#else
        cl_kernel kernel = backend_ctx->repack.kernel_convert_block_q4_0;
#endif // GGML_OPENCL_USE_ADRENO_KERNELS
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &data_device));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &extra->q));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &extra->d));

        size_t global_work_size[] = {(size_t)ggml_nelements(tensor)/ggml_blck_size(tensor->type), 1, 1};
        size_t local_work_size[] = {64, 1, 1};

        cl_event evt;
        CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 3, NULL, global_work_size, local_work_size, 0, NULL, &evt));
        CL_CHECK(clWaitForEvents(1, &evt));
        CL_CHECK(clReleaseEvent(evt));
        CL_CHECK(clReleaseMemObject(data_device));

        tensor->extra = extra;
        ctx->q4_0_soa_tensors.insert(tensor);

        // transpose the weights and scales
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        // Only do transpose for large, non batched matrix
        // TODO: use preallocated images instead of sub-buffer then image
        if (use_adreno_kernels(backend_ctx, tensor)) {
        int M = tensor->ne[1];
            int K = tensor->ne[0];

            GGML_ASSERT(K % 32 == 0);

            if (use_q4_0_bin_kernels(backend_ctx, tensor)) {
                cl_int err;
                cl_image_format wimg_fmt;
                cl_image_desc   wimg_desc;

                // transpose quants as 32-bit words (M-first)
                GGML_ASSERT(M % 64 == 0);
                transpose_2d_as_32b(backend_ctx, extra->q, extra->q, size_q, K / 8, M);
                transpose_2d_as_16b(backend_ctx, extra->d, extra->d, size_d, K / 32, M);

                wimg_fmt = { CL_R, CL_UNSIGNED_INT32 };
                memset(&wimg_desc, 0, sizeof(wimg_desc));
                wimg_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
                wimg_desc.image_width = (size_t)M * K / 8;
                wimg_desc.buffer      = extra->q;
                CL_CHECK((extra->q_img = clCreateImage(context, CL_MEM_READ_ONLY, &wimg_fmt, &wimg_desc, NULL, &err), err));

                wimg_fmt = { CL_R, CL_HALF_FLOAT };
                memset(&wimg_desc, 0, sizeof(wimg_desc));
                wimg_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
                wimg_desc.image_width = (size_t)M * K / 32;
                wimg_desc.buffer      = extra->d;
                CL_CHECK((extra->d_img = clCreateImage(context, CL_MEM_READ_ONLY, &wimg_fmt, &wimg_desc, NULL, &err), err));
            } else {
                // Transpose q and d as ushort
                transpose_2d_as_16b(backend_ctx, extra->q, extra->q, size_q, K/4, M);
                transpose_2d_as_16b(backend_ctx, extra->d, extra->d, size_d, K/32, M);
            }
        }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS
        return;
    }
    if (tensor->type == GGML_TYPE_Q4_1) {
        ggml_tensor_extra_cl * extra_orig = (ggml_tensor_extra_cl *)tensor->extra;
        GGML_ASSERT(extra_orig && "Tesnors in OpenCL backend should have been allocated and initialized");

        // Allocate the new extra and create aliases from the original.
        ggml_backend_opencl_buffer_context * ctx = (ggml_backend_opencl_buffer_context *) buffer->context;
        ggml_tensor_extra_cl_q4_1 * extra = ctx->ggml_opencl_alloc_temp_tensor_extra_q4_1();

        size_t size_d = ggml_nelements(tensor)/ggml_blck_size(tensor->type)*sizeof(ggml_fp16_t);
        size_t size_m = ggml_nelements(tensor)/ggml_blck_size(tensor->type)*sizeof(ggml_fp16_t);
        size_t size_q = ggml_nelements(tensor)/ggml_blck_size(tensor->type)*ggml_blck_size(tensor->type)/2;
        GGML_ASSERT(size_d + size_m + size_q == ggml_nbytes(tensor) && "Incorrect tensor size");

        cl_int err;
        cl_mem data_device = ggml_cl_create_temp_upload_buffer(context, queue, ggml_nbytes(tensor), data, tensor->name);
        GGML_ASSERT(data_device != NULL && "set_tensor: temp upload buffer alloc failed");

        cl_buffer_region region;

        // The original tensor memory is divided into scales and quants, i.e.,
        // we first store scales, mins, then quants.
        // Create subbuffer for scales.
        region.origin = align_to(extra_orig->offset + tensor->view_offs + offset, backend_ctx->alignment);
        region.size = size_d;
        extra->d = clCreateSubBuffer(
            extra_orig->data_device, CL_MEM_READ_WRITE,
            CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
        CL_CHECK(err);
        auto previous_origin = region.origin;

        // Create subbuffer for mins.
        region.origin = align_to(previous_origin + size_d, backend_ctx->alignment);
        region.size = size_m;
        extra->m = clCreateSubBuffer(
            extra_orig->data_device, CL_MEM_READ_WRITE,
            CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
        CL_CHECK(err);
        previous_origin = region.origin;

        // Create subbuffer for quants.
        region.origin = align_to(previous_origin + size_m, backend_ctx->alignment);
        region.size = size_q;
        extra->q = clCreateSubBuffer(
            extra_orig->data_device, CL_MEM_READ_WRITE,
            CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
        CL_CHECK(err);

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        // Adreno moe q4_1 kernel needs special transpose and unshuffling
        if (use_adreno_moe_kernels(backend_ctx, tensor)) {
            cl_kernel kernel = backend_ctx->repack.kernel_convert_block_q4_1_trans4_ns;

            int ne00 = tensor->ne[0];
            int ne01 = tensor->ne[1];
            int ne02 = tensor->ne[2];
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &data_device));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &extra->q));
            CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &extra->d));
            CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem), &extra->m));
            CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int), &ne00));
            CL_CHECK(clSetKernelArg(kernel, 5, sizeof(int), &ne01));

            size_t global_work_size[3] = {static_cast<size_t>(((ne01 + 63) / 64) * 64), static_cast<size_t>(ne00 / 32), static_cast<size_t>(ne02)};
            size_t local_work_size[3] = {64, 2, 1};

            cl_event evt;
            CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 3, NULL, global_work_size, local_work_size, 0, NULL, &evt));
            CL_CHECK(clWaitForEvents(1, &evt));
            CL_CHECK(clReleaseEvent(evt));
            CL_CHECK(clReleaseMemObject(data_device));

            // Create image for Q
            cl_image_format img_format_q = {CL_R, CL_UNSIGNED_INT32};
            cl_image_desc img_desc_q = {
                CL_MEM_OBJECT_IMAGE1D_BUFFER,
                static_cast<size_t>(ggml_nelements(tensor) / 8),
                0, 0, 0, 0, 0, 0, 0,
                { extra->q }
            };
            extra->q_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_format_q, &img_desc_q, NULL, &err);
            tensor->extra = extra;

            return;
        }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

        // normal q4_1 repack
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        cl_kernel kernel = backend_ctx->repack.kernel_convert_block_q4_1;

        if (use_adreno_kernels(backend_ctx, tensor)) {
            kernel = backend_ctx->repack.kernel_convert_block_q4_1_noshuffle;
        }
#else
        cl_kernel kernel = backend_ctx->repack.kernel_convert_block_q4_1;
#endif // GGML_OPENCL_USE_ADRENO_KERNELS
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &data_device));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &extra->q));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &extra->d));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem), &extra->m));

        size_t global_work_size[] = {(size_t)ggml_nelements(tensor)/ggml_blck_size(tensor->type), 1, 1};
        size_t local_work_size[] = {64, 1, 1};

        cl_event evt;
        CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 3, NULL, global_work_size, local_work_size, 0, NULL, &evt));
        CL_CHECK(clWaitForEvents(1, &evt));
        CL_CHECK(clReleaseEvent(evt));
        CL_CHECK(clReleaseMemObject(data_device));

        tensor->extra = extra;

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        if (use_adreno_kernels(backend_ctx, tensor)) {

            int M = tensor->ne[1];
            int K = tensor->ne[0];

            GGML_ASSERT(K % 32 == 0);

            // Transpose q as ushort
            transpose_2d_as_16b(backend_ctx, extra->q, extra->q, size_q, K/4, M);
            // Transpose d as ushort
            transpose_2d_as_16b(backend_ctx, extra->d, extra->d, size_d, K/32, M);
            // Transpose m as ushort
            transpose_2d_as_16b(backend_ctx, extra->m, extra->m, size_m, K/32, M);
        }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS
        return;
    }
    if (tensor->type == GGML_TYPE_Q5_0) {
        ggml_tensor_extra_cl * extra_orig = (ggml_tensor_extra_cl *)tensor->extra;
        GGML_ASSERT(extra_orig && "Tesnors in OpenCL backend should have been allocated and initialized");

        // Allocate the new extra and create aliases from the original.
        ggml_backend_opencl_buffer_context * ctx = (ggml_backend_opencl_buffer_context *) buffer->context;
        ggml_tensor_extra_cl_q5_0 * extra = ctx->ggml_opencl_alloc_temp_tensor_extra_q5_0();

        size_t size_d = ggml_nelements(tensor)/ggml_blck_size(tensor->type)*sizeof(ggml_fp16_t);
        size_t size_qs = ggml_nelements(tensor)/ggml_blck_size(tensor->type)*ggml_blck_size(tensor->type)/2;
        size_t size_qh = ggml_nelements(tensor)/ggml_blck_size(tensor->type)*sizeof(int32_t);
        GGML_ASSERT(size_d + size_qs + size_qh == ggml_nbytes(tensor) && "Incorrect tensor size");

        cl_int err;
        cl_mem data_device = ggml_cl_create_temp_upload_buffer(context, queue, ggml_nbytes(tensor), data, tensor->name);
        GGML_ASSERT(data_device != NULL && "set_tensor: temp upload buffer alloc failed");

        cl_buffer_region region;

        // Create subbuffer for scales.
        region.origin = align_to(extra_orig->offset + tensor->view_offs + offset, backend_ctx->alignment);
        region.size = size_d;
        extra->d = clCreateSubBuffer(
            extra_orig->data_device, CL_MEM_READ_WRITE,
            CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
        CL_CHECK(err);
        auto previous_origin = region.origin;

        // Create subbuffer for qh.
        region.origin = align_to(previous_origin + size_d, backend_ctx->alignment);
        region.size = size_qh;
        extra->qh = clCreateSubBuffer(
            extra_orig->data_device, CL_MEM_READ_WRITE,
            CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
        CL_CHECK(err);
        previous_origin = region.origin;

        // Create subbuffer for qs.
        region.origin = align_to(previous_origin + size_qh, backend_ctx->alignment);
        region.size = size_qs;
        extra->qs = clCreateSubBuffer(
            extra_orig->data_device, CL_MEM_READ_WRITE,
            CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
        CL_CHECK(err);

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        // Adreno moe q5_0 kernel needs special transpose and unshuffling
        if (use_adreno_moe_kernels(backend_ctx, tensor)) {
            cl_kernel kernel = backend_ctx->repack.kernel_convert_block_q5_0_trans4_ns;

            int ne00 = tensor->ne[0];
            int ne01 = tensor->ne[1];
            int ne02 = tensor->ne[2];
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &data_device));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &extra->qs));
            CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &extra->qh));
            CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem), &extra->d));
            CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int), &ne00));
            CL_CHECK(clSetKernelArg(kernel, 5, sizeof(int), &ne01));

            size_t global_work_size[3] = {static_cast<size_t>(((ne01 + 63) / 64) * 64), static_cast<size_t>(ne00 / 32), static_cast<size_t>(ne02)};
            size_t local_work_size[3] = {64, 2, 1};

            cl_event evt;
            CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 3, NULL, global_work_size, local_work_size, 0, NULL, &evt));
            CL_CHECK(clWaitForEvents(1, &evt));
            CL_CHECK(clReleaseEvent(evt));
            CL_CHECK(clReleaseMemObject(data_device));

            // Create image for Q
            cl_image_format img_format_qs = {CL_R, CL_UNSIGNED_INT32};
            cl_image_desc img_desc_qs = {
                CL_MEM_OBJECT_IMAGE1D_BUFFER,
                static_cast<size_t>(ggml_nelements(tensor) / 8),
                0, 0, 0, 0, 0, 0, 0,
                { extra->qs }
            };
            extra->qs_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_format_qs, &img_desc_qs, NULL, &err);
            tensor->extra = extra;

            // Generic dp4a MoE path (opt-in GGML_OPENCL_Q5_MOE_DP4A): expand d into the
            // uniform per-32-block scale[2] + min[1] (=d*16, the -16 centering) that
            // kernel_gemm_moe_q8_1_dp4a (MOE_QT=50) reads. ne2>1 (MoE) only; the qs image
            // + qh are reused as-is.
            {
                static const char * q5dp4a_env = getenv("GGML_OPENCL_Q5_MOE_DP4A");
                const bool q5dp4a = q5dp4a_env ? (atoi(q5dp4a_env) != 0)
                                               : backend_ctx->adreno_dp4a_moe();
                if (q5dp4a && ne02 > 1 && (ne00 % 32 == 0)) {
                    size_t nb32 = (size_t)ne00 / 32;
                    size_t sc_elems = (size_t)ne02 * ne01 * nb32 * 2;
                    size_t mn_elems = (size_t)ne02 * ne01 * nb32;
                    extra->scale = clCreateBuffer(context, CL_MEM_READ_WRITE, sc_elems * sizeof(cl_half), NULL, &err); CL_CHECK(err);
                    extra->min   = clCreateBuffer(context, CL_MEM_READ_WRITE, mn_elems * sizeof(cl_half), NULL, &err); CL_CHECK(err);
                    cl_kernel ek = backend_ctx->repack.kernel_moe_expand_scale_q5_0;
                    CL_CHECK(clSetKernelArg(ek, 0, sizeof(cl_mem), &extra->d));
                    CL_CHECK(clSetKernelArg(ek, 1, sizeof(cl_mem), &extra->scale));
                    CL_CHECK(clSetKernelArg(ek, 2, sizeof(cl_mem), &extra->min));
                    CL_CHECK(clSetKernelArg(ek, 3, sizeof(int), &ne00));
                    CL_CHECK(clSetKernelArg(ek, 4, sizeof(int), &ne01));
                    size_t eg[3] = { (size_t)(((ne01 + 63) / 64) * 64), nb32, (size_t)ne02 };
                    size_t el[3] = { 64, 1, 1 };
                    cl_event eev;
                    CL_CHECK(clEnqueueNDRangeKernel(queue, ek, 3, NULL, eg, el, 0, NULL, &eev));
                    CL_CHECK(clWaitForEvents(1, &eev));
                    CL_CHECK(clReleaseEvent(eev));
                }
            }

            return;
        }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        if (use_adreno_kernels(backend_ctx, tensor)) {
            cl_kernel kernel = backend_ctx->repack.kernel_convert_block_q5_0_noshuffle;
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &data_device));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &extra->qs));
            CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &extra->qh));
            CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem), &extra->d));

            size_t global_work_size[] = {(size_t)ggml_nelements(tensor)/ggml_blck_size(tensor->type), 1, 1};
            size_t local_work_size[] = {64, 1, 1};

            cl_event evt;
            CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 3, NULL, global_work_size, local_work_size, 0, NULL, &evt));
            CL_CHECK(clWaitForEvents(1, &evt));
            CL_CHECK(clReleaseEvent(evt));
            CL_CHECK(clReleaseMemObject(data_device));

            tensor->extra = extra;

            int M = tensor->ne[1];
            int K = tensor->ne[0];
            GGML_ASSERT(K % 32 == 0);

            // Transpose qs as ushort
            transpose_2d_as_16b(backend_ctx, extra->qs, extra->qs, size_qs, K/4, M);
            // Transpose qh as uchar
            transpose_2d_as_8b(backend_ctx, extra->qh, extra->qh, size_qh, K/8, M);
            // Transpose d as ushort
            transpose_2d_as_16b(backend_ctx, extra->d, extra->d, size_d, K/32, M);

            return;
        }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS
        cl_kernel kernel = backend_ctx->repack.kernel_convert_block_q5_0;
        cl_ulong n_blk = ggml_nelements(tensor)/ggml_blck_size(tensor->type);
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &data_device));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &extra->qs));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &extra->qh));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem), &extra->d));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_ulong), &n_blk));

        size_t global_work_size[] = {(size_t)CEIL_DIV(n_blk, 64) * 64, 1, 1};
        size_t local_work_size[] = {64, 1, 1};

        cl_event evt;
        CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 3, NULL, global_work_size, local_work_size, 0, NULL, &evt));
        CL_CHECK(clWaitForEvents(1, &evt));
        CL_CHECK(clReleaseEvent(evt));
        CL_CHECK(clReleaseMemObject(data_device));

        tensor->extra = extra;
        return;
    }
    if (tensor->type == GGML_TYPE_Q5_1) {
        ggml_tensor_extra_cl * extra_orig = (ggml_tensor_extra_cl *)tensor->extra;
        GGML_ASSERT(extra_orig && "Tesnors in OpenCL backend should have been allocated and initialized");

        // Allocate the new extra and create aliases from the original.
        ggml_backend_opencl_buffer_context * ctx = (ggml_backend_opencl_buffer_context *) buffer->context;
        ggml_tensor_extra_cl_q5_1 * extra = ctx->ggml_opencl_alloc_temp_tensor_extra_q5_1();

        size_t size_d = ggml_nelements(tensor)/ggml_blck_size(tensor->type)*sizeof(ggml_fp16_t);
        size_t size_m = ggml_nelements(tensor)/ggml_blck_size(tensor->type)*sizeof(ggml_fp16_t);
        size_t size_qs = ggml_nelements(tensor)/ggml_blck_size(tensor->type)*ggml_blck_size(tensor->type)/2;
        size_t size_qh = ggml_nelements(tensor)/ggml_blck_size(tensor->type)*sizeof(int32_t);
        GGML_ASSERT(size_d + size_m + size_qs + size_qh == ggml_nbytes(tensor) && "Incorrect tensor size");

        cl_int err;
        cl_mem data_device = ggml_cl_create_temp_upload_buffer(context, queue, ggml_nbytes(tensor), data, tensor->name);
        GGML_ASSERT(data_device != NULL && "set_tensor: temp upload buffer alloc failed");

        cl_buffer_region region;

        // The original tensor memory is divided into scales and quants, i.e.,
        // we first store scales, mins, then quants.
        // Create subbuffer for scales.
        region.origin = align_to(extra_orig->offset + tensor->view_offs + offset, backend_ctx->alignment);
        region.size = size_d;
        extra->d = clCreateSubBuffer(
            extra_orig->data_device, CL_MEM_READ_WRITE,
            CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
        CL_CHECK(err);
        auto previous_origin = region.origin;

        // Create subbuffer for mins.
        region.origin = align_to(previous_origin + size_d, backend_ctx->alignment);
        region.size = size_m;
        extra->m = clCreateSubBuffer(
            extra_orig->data_device, CL_MEM_READ_WRITE,
            CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
        CL_CHECK(err);
        previous_origin = region.origin;

        // Create subbuffer for qh.
        region.origin = align_to(previous_origin + size_m, backend_ctx->alignment);
        region.size = size_qh;
        extra->qh = clCreateSubBuffer(
            extra_orig->data_device, CL_MEM_READ_WRITE,
            CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
        CL_CHECK(err);
        previous_origin = region.origin;

        // Create subbuffer for qs.
        region.origin = align_to(previous_origin + size_qh, backend_ctx->alignment);
        region.size = size_qs;
        extra->qs = clCreateSubBuffer(
            extra_orig->data_device, CL_MEM_READ_WRITE,
            CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
        CL_CHECK(err);

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        // Adreno moe q5_1 kernel needs special transpose and unshuffling
        if (use_adreno_moe_kernels(backend_ctx, tensor)) {
            cl_kernel kernel = backend_ctx->repack.kernel_convert_block_q5_1_trans4_ns;

            int ne00 = tensor->ne[0];
            int ne01 = tensor->ne[1];
            int ne02 = tensor->ne[2];
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &data_device));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &extra->qs));
            CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &extra->qh));
            CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem), &extra->d));
            CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem), &extra->m));
            CL_CHECK(clSetKernelArg(kernel, 5, sizeof(int), &ne00));
            CL_CHECK(clSetKernelArg(kernel, 6, sizeof(int), &ne01));

            size_t global_work_size[3] = {static_cast<size_t>(((ne01 + 63) / 64) * 64), static_cast<size_t>(ne00 / 32), static_cast<size_t>(ne02)};
            size_t local_work_size[3] = {64, 2, 1};

            cl_event evt;
            CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 3, NULL, global_work_size, local_work_size, 0, NULL, &evt));
            CL_CHECK(clWaitForEvents(1, &evt));
            CL_CHECK(clReleaseEvent(evt));
            CL_CHECK(clReleaseMemObject(data_device));

            // Create image for Q
            cl_image_format img_format_qs = {CL_R, CL_UNSIGNED_INT32};
            cl_image_desc img_desc_qs = {
                CL_MEM_OBJECT_IMAGE1D_BUFFER,
                static_cast<size_t>(ggml_nelements(tensor) / 8),
                0, 0, 0, 0, 0, 0, 0,
                { extra->qs }
            };
            extra->qs_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_format_qs, &img_desc_qs, NULL, &err);
            tensor->extra = extra;

            return;
        }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        if (use_adreno_kernels(backend_ctx, tensor)) {
            cl_kernel kernel = backend_ctx->repack.kernel_convert_block_q5_1_noshuffle;
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &data_device));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &extra->qs));
            CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &extra->qh));
            CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem), &extra->d));
            CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem), &extra->m));

            size_t global_work_size[] = {(size_t)ggml_nelements(tensor)/ggml_blck_size(tensor->type), 1, 1};
            size_t local_work_size[] = {64, 1, 1};

            cl_event evt;
            CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 3, NULL, global_work_size, local_work_size, 0, NULL, &evt));
            CL_CHECK(clWaitForEvents(1, &evt));
            CL_CHECK(clReleaseEvent(evt));
            CL_CHECK(clReleaseMemObject(data_device));

            tensor->extra = extra;

            int M = tensor->ne[1];
            int K = tensor->ne[0];
            GGML_ASSERT(K % 32 == 0);

            // Transpose qs as ushort
            transpose_2d_as_16b(backend_ctx, extra->qs, extra->qs, size_qs, K/4, M);
            // Transpose qh as uchar
            transpose_2d_as_8b(backend_ctx, extra->qh, extra->qh, size_qh, K/8, M);
            // Transpose d as ushort
            transpose_2d_as_16b(backend_ctx, extra->d, extra->d, size_d, K/32, M);
            // Transpose m as ushort
            transpose_2d_as_16b(backend_ctx, extra->m, extra->m, size_m, K/32, M);

            return;
        }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS
        cl_kernel kernel = backend_ctx->repack.kernel_convert_block_q5_1;
        cl_ulong n_blk = ggml_nelements(tensor)/ggml_blck_size(tensor->type);
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &data_device));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &extra->qs));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &extra->qh));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem), &extra->d));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem), &extra->m));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_ulong), &n_blk));

        size_t global_work_size[] = {(size_t)CEIL_DIV(n_blk, 64) * 64, 1, 1};
        size_t local_work_size[] = {64, 1, 1};

        cl_event evt;
        CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 3, NULL, global_work_size, local_work_size, 0, NULL, &evt));
        CL_CHECK(clWaitForEvents(1, &evt));
        CL_CHECK(clReleaseEvent(evt));
        CL_CHECK(clReleaseMemObject(data_device));

        tensor->extra = extra;
        return;
    }
    if (tensor->type == GGML_TYPE_MXFP4) {
        ggml_tensor_extra_cl * extra_orig = (ggml_tensor_extra_cl *)tensor->extra;
        GGML_ASSERT(extra_orig && "Tesnors in OpenCL backend should have been allocated and initialized");

        // Allocate the new extra and create aliases from the original.
        ggml_backend_opencl_buffer_context * ctx = (ggml_backend_opencl_buffer_context *) buffer->context;
        ggml_tensor_extra_cl_mxfp4 * extra = ctx->ggml_opencl_alloc_temp_tensor_extra_mxfp4();

        size_t size_e = ggml_nelements(tensor)/ggml_blck_size(tensor->type)*sizeof(char);
        size_t size_q = ggml_nelements(tensor)/ggml_blck_size(tensor->type)*ggml_blck_size(tensor->type)/2;
        GGML_ASSERT(size_e + size_q == ggml_nbytes(tensor) && "Incorrect tensor size");

        cl_int err;
        cl_mem data_device = ggml_cl_create_temp_upload_buffer(context, queue, ggml_nbytes(tensor), data, tensor->name);
        GGML_ASSERT(data_device != NULL && "set_tensor: temp upload buffer alloc failed");

        // The original tensor memory is divided into scales and quants, i.e.,
        // we first store scales, then quants.
        cl_buffer_region region;

        // Create subbuffer for scales.
        region.origin = align_to(extra_orig->offset + tensor->view_offs + offset, backend_ctx->alignment);
        region.size = size_e;
        extra->e = clCreateSubBuffer(
            extra_orig->data_device, CL_MEM_READ_WRITE,
            CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
        CL_CHECK(err);
        auto previous_origin = region.origin;

        // Create subbuffer for quants.
        region.origin = align_to(previous_origin + size_e, backend_ctx->alignment);
        region.size = size_q;
        extra->q = clCreateSubBuffer(
            extra_orig->data_device, CL_MEM_READ_WRITE,
            CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
        CL_CHECK(err);

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        // Adreno moe mxfp4 kernel needs special transpose and unshuffling
        if (use_adreno_moe_kernels(backend_ctx, tensor)) {
            cl_kernel kernel = backend_ctx->repack.kernel_convert_block_mxfp4_trans4_ns;

            int ne00 = tensor->ne[0];
            int ne01 = tensor->ne[1];
            int ne02 = tensor->ne[2];
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &data_device));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &extra->q));
            CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &extra->e));
            CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int), &ne00));
            CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int), &ne01));

            size_t global_work_size[3] = {static_cast<size_t>(((ne01 + 63) / 64) * 64), static_cast<size_t>(ne00 / 32), static_cast<size_t>(ne02)};
            size_t local_work_size[3] = {64, 2, 1};

            cl_event evt;
            CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 3, NULL, global_work_size, local_work_size, 0, NULL, &evt));
            CL_CHECK(clWaitForEvents(1, &evt));
            CL_CHECK(clReleaseEvent(evt));
            CL_CHECK(clReleaseMemObject(data_device));
            tensor->extra = extra;

            // Create image for Q
            cl_image_format img_format_q = {CL_R, CL_UNSIGNED_INT32};
            cl_image_desc img_desc_q = {
                CL_MEM_OBJECT_IMAGE1D_BUFFER,
                static_cast<size_t>(ggml_nelements(tensor) / 8),
                0, 0, 0, 0, 0, 0, 0,
                { extra->q }
            };
            extra->q_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_format_q, &img_desc_q, NULL, &err);
            tensor->extra = extra;

            return;
        }

#endif // GGML_OPENCL_USE_ADRENO_KERNELS
        cl_kernel kernel = backend_ctx->repack.kernel_convert_block_mxfp4;

        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &data_device));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &extra->q));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &extra->e));

        size_t global_work_size[3] = {(size_t)ggml_nelements(tensor)/ggml_blck_size(tensor->type), 1, 1};
        size_t local_work_size[3] = {64, 1, 1};

        cl_event evt;
        CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 3, NULL, global_work_size, local_work_size, 0, NULL, &evt));
        CL_CHECK(clWaitForEvents(1, &evt));
        CL_CHECK(clReleaseEvent(evt));
        CL_CHECK(clReleaseMemObject(data_device));

        // Create image for Q
        cl_image_format img_format_q = {CL_RG, CL_UNSIGNED_INT32};
        cl_image_desc img_desc_q = {
            CL_MEM_OBJECT_IMAGE1D_BUFFER,
            static_cast<size_t>(ggml_nelements(tensor)/32*2),
            0, 0, 0, 0, 0, 0, 0,
            { extra->q }
        };
        extra->q_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_format_q, &img_desc_q, NULL, &err);
        tensor->extra = extra;

        return;
    }
    if (tensor->type == GGML_TYPE_Q8_0) {
        // Views share the parent's buffer; parent owns SoA conversion.
        // A view of an AoS tensor (the KV cache, written by a state restore)
        // is written in place.
        if (tensor->view_src != nullptr || !ggml_is_contiguous(tensor)) {
            if (!ggml_cl_is_q8_0_soa(tensor)) {
                ggml_tensor_extra_cl * extra_aos = (ggml_tensor_extra_cl *) tensor->extra;
                CL_CHECK(clEnqueueWriteBuffer(
                    queue, extra_aos->data_device, CL_TRUE,
                    extra_aos->offset + tensor->view_offs + offset,
                    size, data, 0, NULL, NULL));
            }
            return;
        }

        ggml_backend_opencl_buffer_context * ctx = (ggml_backend_opencl_buffer_context *) buffer->context;
        const bool is_soa = ggml_cl_is_q8_0_soa(tensor);

        // A partial write is merged into the whole tensor, which is then
        // converted again.
        std::vector<uint8_t> merged;
        if (offset != 0 || size != ggml_nbytes(tensor)) {
            merged.resize(ggml_nbytes(tensor));
            ggml_backend_opencl_buffer_get_tensor(buffer, tensor, merged.data(), 0, merged.size());
            memcpy(merged.data() + offset, data, size);
            data   = merged.data();
            offset = 0;
        }

        size_t size_d = ggml_nelements(tensor)/ggml_blck_size(tensor->type)*sizeof(ggml_fp16_t);
        size_t size_q = ggml_nelements(tensor)/ggml_blck_size(tensor->type)*(ggml_blck_size(tensor->type)*sizeof(char));
        GGML_ASSERT(size_d + size_q == ggml_nbytes(tensor) && "Incorrect tensor size");

        cl_int err;
        cl_mem data_device = ggml_cl_create_temp_upload_buffer(context, queue, ggml_nbytes(tensor), data, tensor->name);
        GGML_ASSERT(data_device != NULL && "set_tensor: temp upload buffer alloc failed");

        ggml_tensor_extra_cl_q8_0 * extra;
        if (is_soa) {
            // already converted: reuse its scale and quant subbuffers
            extra = (ggml_tensor_extra_cl_q8_0 *) tensor->extra;
        } else {
            ggml_tensor_extra_cl * extra_orig = (ggml_tensor_extra_cl *)tensor->extra;
            GGML_ASSERT(extra_orig && "Tesnors in OpenCL backend should have been allocated and initialized");

            // Allocate the new extra and create aliases from the original.
            extra = ctx->ggml_opencl_alloc_temp_tensor_extra_q8_0();

            // The original tensor memory is divided into scales and quants, i.e.,
            // we first store scales, then quants.
            cl_buffer_region region;

            // Create subbuffer for scales.
            region.origin = align_to(extra_orig->offset + tensor->view_offs + offset, backend_ctx->alignment);
            region.size = size_d;
            extra->d = clCreateSubBuffer(
                extra_orig->data_device, CL_MEM_READ_WRITE,
                CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
            CL_CHECK(err);
            auto previous_origin = region.origin;

            // Create subbuffer for quants.
            region.origin = align_to(previous_origin + size_d, backend_ctx->alignment);
            region.size = size_q;
            extra->q = clCreateSubBuffer(
                extra_orig->data_device, CL_MEM_READ_WRITE,
                CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
            CL_CHECK(err);
        }

        cl_kernel kernel = backend_ctx->repack.kernel_convert_block_q8_0;

        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &data_device));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &extra->q));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &extra->d));

        size_t global_work_size[] = {(size_t)ggml_nelements(tensor)/ggml_blck_size(tensor->type), 1, 1};
        size_t local_work_size[] = {64, 1, 1};

        cl_event evt;
        CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 3, NULL, global_work_size, local_work_size, 0, NULL, &evt));
        CL_CHECK(clWaitForEvents(1, &evt));
        CL_CHECK(clReleaseEvent(evt));
        CL_CHECK(clReleaseMemObject(data_device));

        tensor->extra = extra;
        ctx->q8_0_soa_tensors.insert(tensor);

        // Generic dp4a MoE path (opt-in GGML_OPENCL_Q8_MOE_DP4A): expand the per-32-
        // block scale d into the uniform scale[16] format kernel_gemm_moe_q8_1_dp4a
        // (MOE_QT=80) reads. Only for 3D MoE expert weights (ne2>1); the flat int8
        // codes in extra->q are reused verbatim (no extra weight copy).
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        {
            static const char * q8dp4a_env = getenv("GGML_OPENCL_Q8_MOE_DP4A");
            const bool q8dp4a = q8dp4a_env ? (atoi(q8dp4a_env) != 0)
                                           : backend_ctx->adreno_dp4a_moe();
            if (q8dp4a && tensor->ne[2] > 1 && (tensor->ne[0] % 32 == 0)) {
                int ne00 = (int)tensor->ne[0];
                int ne01 = (int)tensor->ne[1];
                int ne02 = (int)tensor->ne[2];
                size_t nb32 = (size_t)ne00 / 32;
                size_t scale_elems = (size_t)ne02 * ne01 * nb32 * 2;   // 2 per-16-seg scales / 32-block
                if (extra->scale == nullptr) {
                    extra->scale = clCreateBuffer(context, CL_MEM_READ_WRITE, scale_elems * sizeof(cl_half), NULL, &err);
                    CL_CHECK(err);
                }
                cl_kernel ek = backend_ctx->repack.kernel_moe_expand_scale_q8_0;
                CL_CHECK(clSetKernelArg(ek, 0, sizeof(cl_mem), &extra->d));
                CL_CHECK(clSetKernelArg(ek, 1, sizeof(cl_mem), &extra->scale));
                CL_CHECK(clSetKernelArg(ek, 2, sizeof(int), &ne00));
                CL_CHECK(clSetKernelArg(ek, 3, sizeof(int), &ne01));
                size_t eg[3] = { (size_t)(((ne01 + 63) / 64) * 64), nb32, (size_t)ne02 };
                size_t el[3] = { 64, 1, 1 };
                cl_event eev;
                CL_CHECK(clEnqueueNDRangeKernel(queue, ek, 3, NULL, eg, el, 0, NULL, &eev));
                CL_CHECK(clWaitForEvents(1, &eev));
                CL_CHECK(clReleaseEvent(eev));
            }
        }
#endif

        // Transpose the weights and scales
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        if (enable_adreno_trans_weight(backend_ctx, tensor)) {

            int M = tensor->ne[1];   // ne01
            int K = tensor->ne[0];   // ne00

            GGML_ASSERT(K % 32 == 0);
            GGML_ASSERT(M % 4 == 0);
            GGML_ASSERT(tensor->ne[2] == 1);
            GGML_ASSERT(tensor->ne[3] == 1);

            transpose_2d_as_32b(backend_ctx, extra->q, extra->q, size_q, K/4,  M);
            transpose_2d_as_16b(backend_ctx, extra->d, extra->d, size_d, K/32, M);
            extra->transposed = true;
        } // end transpose
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

        return;
    }
    // IQ4_XS -> feature-major plane split, for the dp4a prefill GEMM.
    //
    // Opt in with GGML_OPENCL_IQ4XS_SOA=1. Off by default because converting the
    // tensor in place invalidates every kernel that still reads IQ4_XS as AoS
    // blocks -- notably kernel_mul_mv_iq4_xs_f32 (decode) and
    // kernel_mul_mm_iq4_xs_f32_l4_lm -- and those have not been ported yet.
    //
    // The split is size preserving (128 + 2 + 2 + 4 == 136 == sizeof(block_iq4_xs))
    // so the planes are subbuffers of the tensor's own allocation, as q4_K's are.
    {
        if (ggml_cl_iq4xs_is_split(backend_ctx, tensor)) {
            ggml_tensor_extra_cl * extra_orig = (ggml_tensor_extra_cl *)tensor->extra;
            GGML_ASSERT(extra_orig && "Tensors in OpenCL backend should have been allocated and initialized");

            ggml_backend_opencl_buffer_context * ctx = (ggml_backend_opencl_buffer_context *) buffer->context;
            ggml_tensor_extra_cl_iq4_xs * extra = ctx->ggml_opencl_alloc_temp_tensor_extra_iq4_xs();

            const size_t blck  = (size_t)ggml_blck_size(tensor->type);
            const size_t n_blk = ggml_nelements(tensor) / blck;

            const size_t size_d  = n_blk * sizeof(ggml_fp16_t);
            const size_t size_sh = n_blk * sizeof(uint16_t);
            const size_t size_sl = n_blk * sizeof(uint32_t);
            const size_t size_q  = n_blk * (blck / 2);
            GGML_ASSERT(size_d + size_sh + size_sl + size_q == ggml_nbytes(tensor) && "Incorrect tensor size");

            cl_int err;
            cl_mem data_device = ggml_cl_create_temp_upload_buffer(context, queue, ggml_nbytes(tensor), data, tensor->name);
            GGML_ASSERT(data_device != NULL && "iq4_xs set_tensor: temp upload buffer alloc failed");

            cl_buffer_region region;

            region.origin = align_to(extra_orig->offset + tensor->view_offs + offset, backend_ctx->alignment);
            region.size   = size_d;
            extra->d = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE,
                                         CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
            CL_CHECK(err);
            auto prev = region.origin;

            region.origin = align_to(prev + size_d, backend_ctx->alignment);
            region.size   = size_sh;
            extra->sh = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE,
                                          CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
            CL_CHECK(err);
            prev = region.origin;

            region.origin = align_to(prev + size_sh, backend_ctx->alignment);
            region.size   = size_sl;
            extra->sl = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE,
                                          CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
            CL_CHECK(err);
            prev = region.origin;

            region.origin = align_to(prev + size_sl, backend_ctx->alignment);
            region.size   = size_q;
            extra->q = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE,
                                         CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
            CL_CHECK(err);

            cl_kernel kernel = backend_ctx->repack.kernel_convert_block_iq4_xs_ns;
            cl_uchar mask_0F = 0x0F;
            cl_uchar mask_F0 = 0xF0;
            cl_ulong nb_arg  = (cl_ulong)n_blk;
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &data_device));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra->q));
            CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra->d));
            CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extra->sh));
            CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &extra->sl));
            CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_uchar), &mask_0F));
            CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_uchar), &mask_F0));
            CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_ulong), &nb_arg));

            size_t gws[] = { (size_t)((n_blk + 63) / 64 * 64) };
            size_t lws[] = { 64 };
            cl_event evt;
            CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 1, NULL, gws, lws, 0, NULL, &evt));
            CL_CHECK(clWaitForEvents(1, &evt));
            CL_CHECK(clReleaseEvent(evt));
            CL_CHECK(clReleaseMemObject(data_device));

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
            {
                const int M = tensor->ne[1];
                const int K = tensor->ne[0];
                // q's stride (K/4) is a multiple of 64, so it takes the fixed local
                // size. The scale planes are only K/256 wide -- 20, 24, 68 on this
                // model, i.e. BELOW the hardcoded local size of 64 -- so they must
                // let the driver choose it (auto_local), or the transpose is
                // enqueued with an invalid work-group shape and the planes are left
                // block-major while the GEMM reads them feature-major.
                transpose_2d_as_16b(backend_ctx, extra->q,  extra->q,  size_q,  K/4,         M);
                transpose_2d_as_16b(backend_ctx, extra->d,  extra->d,  size_d,  K/(int)blck, M, true, true);
                transpose_2d_as_16b(backend_ctx, extra->sh, extra->sh, size_sh, K/(int)blck, M, true, true);
                transpose_2d_as_32b(backend_ctx, extra->sl, extra->sl, size_sl, K/(int)blck, M, true, true);
            }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

            extra->size_q  = size_q;
            extra->size_d  = size_d;
            extra->size_sh = size_sh;
            extra->size_sl = size_sl;

            // A CL_R/UINT32 view of the quant plane for the _wimg prefill GEMM.
            // The plane is one ushort per 4 weights, so it is nelements/8 texels,
            // and two adjacent ROWS share a texel -- the same packing q4_K's
            // weight image uses.
            {
                cl_image_format ifmt = { CL_R, CL_UNSIGNED_INT32 };
                cl_image_desc   idesc = {
                    CL_MEM_OBJECT_IMAGE1D_BUFFER,
                    static_cast<size_t>(ggml_nelements(tensor) / 8),
                    0, 0, 0, 0, 0, 0, 0,
                    { extra->q }
                };
                cl_int ierr = CL_SUCCESS;
                extra->q_img = clCreateImage(context, CL_MEM_READ_ONLY, &ifmt, &idesc, NULL, &ierr);
                if (ierr != CL_SUCCESS) {
                    extra->q_img = nullptr;   // the buffer path stays available
                }
            }

            tensor->extra = extra;

            // GGML_OPENCL_IQ4XS_VERIFY=1: round-trip the tensor straight back out
            // through the restore path and compare against the bytes we were
            // handed. A benchmark cannot see a layout bug here -- the broken
            // kernel runs at full speed and emits garbage -- so this is the only
            // cheap oracle for the plane split.
            if (getenv("GGML_OPENCL_IQ4XS_VERIFY") && offset == 0 && size == ggml_nbytes(tensor)) {
                std::vector<char> back(ggml_nbytes(tensor));
                ggml_backend_opencl_buffer_get_tensor(buffer, tensor, back.data(), 0, back.size());
                size_t bad = 0;
                for (size_t bi = 0; bi < back.size(); ++bi) {
                    if (back[bi] != ((const char *)data)[bi]) {
                        bad++;
                    }
                }
                GGML_LOG_INFO("iq4_xs verify %-32s %zu / %zu bytes differ\n",
                    tensor->name, bad, back.size());
            }
            return;
        }
    }

    // IQ1_M -> feature-major plane split. Three planes and NO d plane, size
    // preserving at 32 + 16 + 8 == 56.
    {
        if (ggml_cl_iq1m_is_split(backend_ctx, tensor)) {
            ggml_tensor_extra_cl * extra_orig = (ggml_tensor_extra_cl *)tensor->extra;
            GGML_ASSERT(extra_orig && "Tensors in OpenCL backend should have been allocated and initialized");

            ggml_backend_opencl_buffer_context * ctx = (ggml_backend_opencl_buffer_context *) buffer->context;
            ggml_tensor_extra_cl_iq1_m * extra = ctx->ggml_opencl_alloc_temp_tensor_extra_iq1_m();

            const size_t blck  = (size_t)ggml_blck_size(tensor->type);
            const size_t n_blk = ggml_nelements(tensor) / blck;

            const size_t size_qs = n_blk * (blck/8);
            const size_t size_qh = n_blk * (blck/16);
            const size_t size_sc = n_blk * (blck/64) * sizeof(cl_ushort);
            GGML_ASSERT(size_qs + size_qh + size_sc == ggml_nbytes(tensor) && "Incorrect tensor size");

            cl_int err;
            cl_mem data_device = ggml_cl_create_temp_upload_buffer(context, queue, ggml_nbytes(tensor), data, tensor->name);
            GGML_ASSERT(data_device != NULL && "iq1_m set_tensor: temp upload buffer alloc failed");

            cl_buffer_region region;
            size_t prev = align_to(extra_orig->offset + tensor->view_offs + offset, backend_ctx->alignment);

            region.origin = prev;             region.size = size_qs;
            extra->qs = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err); CL_CHECK(err);
            prev = align_to(region.origin + size_qs, backend_ctx->alignment);
            region.origin = prev;             region.size = size_qh;
            extra->qh = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err); CL_CHECK(err);
            prev = align_to(region.origin + size_qh, backend_ctx->alignment);
            region.origin = prev;             region.size = size_sc;
            extra->sc = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err); CL_CHECK(err);

            cl_kernel kernel = backend_ctx->repack.kernel_convert_block_iq1_m_ns;
            cl_ulong nb_arg  = (cl_ulong)n_blk;
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &data_device));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra->qs));
            CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra->qh));
            CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extra->sc));
            CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_ulong), &nb_arg));

            size_t gws[] = { (size_t)((n_blk + 63) / 64 * 64) };
            size_t lws[] = { 64 };
            cl_event evt;
            CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 1, NULL, gws, lws, 0, NULL, &evt));
            CL_CHECK(clWaitForEvents(1, &evt));
            CL_CHECK(clReleaseEvent(evt));
            CL_CHECK(clReleaseMemObject(data_device));

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
            {
                const int M = tensor->ne[1];
                const int K = tensor->ne[0];
                transpose_2d_as_8b (backend_ctx, extra->qs, extra->qs, size_qs, K/8,  M, true, true);
                transpose_2d_as_8b (backend_ctx, extra->qh, extra->qh, size_qh, K/16, M, true, true);
                transpose_2d_as_16b(backend_ctx, extra->sc, extra->sc, size_sc, K/64, M, true, true);
            }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

            extra->size_qs = size_qs;
            extra->size_qh = size_qh;
            extra->size_sc = size_sc;

            tensor->extra = extra;

            if (getenv("GGML_OPENCL_IQ1M_VERIFY") && offset == 0 && size == ggml_nbytes(tensor)) {
                std::vector<char> back(ggml_nbytes(tensor));
                ggml_backend_opencl_buffer_get_tensor(buffer, tensor, back.data(), 0, back.size());
                size_t bad = 0;
                for (size_t bi = 0; bi < back.size(); ++bi) {
                    if (back[bi] != ((const char *)data)[bi]) {
                        bad++;
                    }
                }
                GGML_LOG_INFO("iq1_m verify %-32s %zu / %zu bytes differ\n",
                    tensor->name, bad, back.size());
            }
            return;
        }
    }

    // IQ1_S -> feature-major plane split. Three planes, size preserving at
    // 32 + 16 + 2 == 50; a straight field split, no reordering.
    {
        if (ggml_cl_iq1s_is_split(backend_ctx, tensor)) {
            ggml_tensor_extra_cl * extra_orig = (ggml_tensor_extra_cl *)tensor->extra;
            GGML_ASSERT(extra_orig && "Tensors in OpenCL backend should have been allocated and initialized");

            ggml_backend_opencl_buffer_context * ctx = (ggml_backend_opencl_buffer_context *) buffer->context;
            ggml_tensor_extra_cl_iq1_s * extra = ctx->ggml_opencl_alloc_temp_tensor_extra_iq1_s();

            const size_t blck  = (size_t)ggml_blck_size(tensor->type);
            const size_t n_blk = ggml_nelements(tensor) / blck;

            const size_t size_qs = n_blk * (blck/8);
            const size_t size_qh = n_blk * (blck/32) * sizeof(cl_ushort);
            const size_t size_d  = n_blk * sizeof(ggml_fp16_t);
            GGML_ASSERT(size_qs + size_qh + size_d == ggml_nbytes(tensor) && "Incorrect tensor size");

            cl_int err;
            cl_mem data_device = ggml_cl_create_temp_upload_buffer(context, queue, ggml_nbytes(tensor), data, tensor->name);
            GGML_ASSERT(data_device != NULL && "iq1_s set_tensor: temp upload buffer alloc failed");

            cl_buffer_region region;
            size_t prev = align_to(extra_orig->offset + tensor->view_offs + offset, backend_ctx->alignment);

            region.origin = prev;             region.size = size_qs;
            extra->qs = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err); CL_CHECK(err);
            prev = align_to(region.origin + size_qs, backend_ctx->alignment);
            region.origin = prev;             region.size = size_qh;
            extra->qh = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err); CL_CHECK(err);
            prev = align_to(region.origin + size_qh, backend_ctx->alignment);
            region.origin = prev;             region.size = size_d;
            extra->d  = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err); CL_CHECK(err);

            cl_kernel kernel = backend_ctx->repack.kernel_convert_block_iq1_s_ns;
            cl_ulong nb_arg  = (cl_ulong)n_blk;
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &data_device));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra->qs));
            CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra->qh));
            CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extra->d));
            CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_ulong), &nb_arg));

            size_t gws[] = { (size_t)((n_blk + 63) / 64 * 64) };
            size_t lws[] = { 64 };
            cl_event evt;
            CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 1, NULL, gws, lws, 0, NULL, &evt));
            CL_CHECK(clWaitForEvents(1, &evt));
            CL_CHECK(clReleaseEvent(evt));
            CL_CHECK(clReleaseMemObject(data_device));

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
            {
                const int M = tensor->ne[1];
                const int K = tensor->ne[0];
                transpose_2d_as_8b (backend_ctx, extra->qs, extra->qs, size_qs, K/8,  M, true, true);
                transpose_2d_as_16b(backend_ctx, extra->qh, extra->qh, size_qh, K/32, M, true, true);
                transpose_2d_as_16b(backend_ctx, extra->d,  extra->d,  size_d,  K/(int)blck, M, true, true);
            }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

            extra->size_qs = size_qs;
            extra->size_qh = size_qh;
            extra->size_d  = size_d;

            tensor->extra = extra;

            if (getenv("GGML_OPENCL_IQ1S_VERIFY") && offset == 0 && size == ggml_nbytes(tensor)) {
                std::vector<char> back(ggml_nbytes(tensor));
                ggml_backend_opencl_buffer_get_tensor(buffer, tensor, back.data(), 0, back.size());
                size_t bad = 0;
                for (size_t bi = 0; bi < back.size(); ++bi) {
                    if (back[bi] != ((const char *)data)[bi]) {
                        bad++;
                    }
                }
                GGML_LOG_INFO("iq1_s verify %-32s %zu / %zu bytes differ\n",
                    tensor->name, bad, back.size());
            }
            return;
        }
    }

    // IQ2_S -> feature-major plane split. Five planes, size preserving at
    // 32 + 32 + 8 + 8 + 2 == 82; a straight field split, no reordering.
    {
        if (ggml_cl_iq2s_is_split(backend_ctx, tensor)) {
            ggml_tensor_extra_cl * extra_orig = (ggml_tensor_extra_cl *)tensor->extra;
            GGML_ASSERT(extra_orig && "Tensors in OpenCL backend should have been allocated and initialized");

            ggml_backend_opencl_buffer_context * ctx = (ggml_backend_opencl_buffer_context *) buffer->context;
            ggml_tensor_extra_cl_iq2_s * extra = ctx->ggml_opencl_alloc_temp_tensor_extra_iq2_s();

            const size_t blck  = (size_t)ggml_blck_size(tensor->type);
            const size_t n_blk = ggml_nelements(tensor) / blck;

            const size_t size_qs = n_blk * (blck/8);
            const size_t size_sg = n_blk * (blck/8);
            const size_t size_qh = n_blk * (blck/32);
            const size_t size_sc = n_blk * (blck/32);
            const size_t size_d  = n_blk * sizeof(ggml_fp16_t);
            GGML_ASSERT(size_qs + size_sg + size_qh + size_sc + size_d == ggml_nbytes(tensor) && "Incorrect tensor size");

            cl_int err;
            cl_mem data_device = ggml_cl_create_temp_upload_buffer(context, queue, ggml_nbytes(tensor), data, tensor->name);
            GGML_ASSERT(data_device != NULL && "iq2_s set_tensor: temp upload buffer alloc failed");

            cl_buffer_region region;
            size_t prev = align_to(extra_orig->offset + tensor->view_offs + offset, backend_ctx->alignment);

            region.origin = prev;             region.size = size_qs;
            extra->qs = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err); CL_CHECK(err);
            prev = align_to(region.origin + size_qs, backend_ctx->alignment);
            region.origin = prev;             region.size = size_sg;
            extra->sg = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err); CL_CHECK(err);
            prev = align_to(region.origin + size_sg, backend_ctx->alignment);
            region.origin = prev;             region.size = size_qh;
            extra->qh = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err); CL_CHECK(err);
            prev = align_to(region.origin + size_qh, backend_ctx->alignment);
            region.origin = prev;             region.size = size_sc;
            extra->sc = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err); CL_CHECK(err);
            prev = align_to(region.origin + size_sc, backend_ctx->alignment);
            region.origin = prev;             region.size = size_d;
            extra->d  = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err); CL_CHECK(err);

            cl_kernel kernel = backend_ctx->repack.kernel_convert_block_iq2_s_ns;
            cl_ulong nb_arg  = (cl_ulong)n_blk;
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &data_device));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra->qs));
            CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra->sg));
            CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extra->qh));
            CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &extra->sc));
            CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),   &extra->d));
            CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_ulong), &nb_arg));

            size_t gws[] = { (size_t)((n_blk + 63) / 64 * 64) };
            size_t lws[] = { 64 };
            cl_event evt;
            CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 1, NULL, gws, lws, 0, NULL, &evt));
            CL_CHECK(clWaitForEvents(1, &evt));
            CL_CHECK(clReleaseEvent(evt));
            CL_CHECK(clReleaseMemObject(data_device));

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
            {
                const int M = tensor->ne[1];
                const int K = tensor->ne[0];
                transpose_2d_as_8b (backend_ctx, extra->qs, extra->qs, size_qs, K/8,  M, true, true);
                transpose_2d_as_8b (backend_ctx, extra->sg, extra->sg, size_sg, K/8,  M, true, true);
                transpose_2d_as_8b (backend_ctx, extra->qh, extra->qh, size_qh, K/32, M, true, true);
                transpose_2d_as_8b (backend_ctx, extra->sc, extra->sc, size_sc, K/32, M, true, true);
                transpose_2d_as_16b(backend_ctx, extra->d,  extra->d,  size_d,  K/(int)blck, M, true, true);
            }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

            extra->size_qs = size_qs;
            extra->size_sg = size_sg;
            extra->size_qh = size_qh;
            extra->size_sc = size_sc;
            extra->size_d  = size_d;

            tensor->extra = extra;

            if (getenv("GGML_OPENCL_IQ2S_VERIFY") && offset == 0 && size == ggml_nbytes(tensor)) {
                std::vector<char> back(ggml_nbytes(tensor));
                ggml_backend_opencl_buffer_get_tensor(buffer, tensor, back.data(), 0, back.size());
                size_t bad = 0;
                for (size_t bi = 0; bi < back.size(); ++bi) {
                    if (back[bi] != ((const char *)data)[bi]) {
                        bad++;
                    }
                }
                GGML_LOG_INFO("iq2_s verify %-32s %zu / %zu bytes differ\n",
                    tensor->name, bad, back.size());
            }
            return;
        }
    }



    // IQ2_XXS -> feature-major plane split. Three planes, size preserving
    // (32 + 32 + 2 == 66 == sizeof(block_iq2_xxs)) because the AoS block already
    // packs the grid indices and the scale/sign words back to back inside qs.
    {
        if (ggml_cl_iq2xxs_is_split(backend_ctx, tensor)) {
            ggml_tensor_extra_cl * extra_orig = (ggml_tensor_extra_cl *)tensor->extra;
            GGML_ASSERT(extra_orig && "Tensors in OpenCL backend should have been allocated and initialized");

            ggml_backend_opencl_buffer_context * ctx = (ggml_backend_opencl_buffer_context *) buffer->context;
            ggml_tensor_extra_cl_iq2_xxs * extra = ctx->ggml_opencl_alloc_temp_tensor_extra_iq2_xxs();

            const size_t blck  = (size_t)ggml_blck_size(tensor->type);
            const size_t n_blk = ggml_nelements(tensor) / blck;

            const size_t size_qs  = n_blk * (blck/8);
            const size_t size_sas = n_blk * (blck/32) * sizeof(cl_uint);
            const size_t size_d   = n_blk * sizeof(ggml_fp16_t);
            GGML_ASSERT(size_qs + size_sas + size_d == ggml_nbytes(tensor) && "Incorrect tensor size");

            cl_int err;
            cl_mem data_device = ggml_cl_create_temp_upload_buffer(context, queue, ggml_nbytes(tensor), data, tensor->name);
            GGML_ASSERT(data_device != NULL && "iq2_xxs set_tensor: temp upload buffer alloc failed");

            cl_buffer_region region;
            size_t prev = align_to(extra_orig->offset + tensor->view_offs + offset, backend_ctx->alignment);

            region.origin = prev;             region.size = size_qs;
            extra->qs  = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err); CL_CHECK(err);
            prev = align_to(region.origin + size_qs, backend_ctx->alignment);
            region.origin = prev;             region.size = size_sas;
            extra->sas = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err); CL_CHECK(err);
            prev = align_to(region.origin + size_sas, backend_ctx->alignment);
            region.origin = prev;             region.size = size_d;
            extra->d   = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err); CL_CHECK(err);

            cl_kernel kernel = backend_ctx->repack.kernel_convert_block_iq2_xxs_ns;
            cl_ulong nb_arg  = (cl_ulong)n_blk;
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &data_device));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra->qs));
            CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra->sas));
            CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extra->d));
            CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_ulong), &nb_arg));

            size_t gws[] = { (size_t)((n_blk + 63) / 64 * 64) };
            size_t lws[] = { 64 };
            cl_event evt;
            CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 1, NULL, gws, lws, 0, NULL, &evt));
            CL_CHECK(clWaitForEvents(1, &evt));
            CL_CHECK(clReleaseEvent(evt));
            CL_CHECK(clReleaseMemObject(data_device));

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
            {
                const int M = tensor->ne[1];
                const int K = tensor->ne[0];
                // sas and d are narrower than the hardcoded local size of 64 on
                // this axis, so they must let the driver choose it.
                transpose_2d_as_8b (backend_ctx, extra->qs,  extra->qs,  size_qs,  K/8,  M, true, true);
                transpose_2d_as_32b(backend_ctx, extra->sas, extra->sas, size_sas, K/32, M, true, true);
                transpose_2d_as_16b(backend_ctx, extra->d,   extra->d,   size_d,   K/(int)blck, M, true, true);
            }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

            extra->size_qs  = size_qs;
            extra->size_sas = size_sas;
            extra->size_d   = size_d;

            tensor->extra = extra;

            if (getenv("GGML_OPENCL_IQ2XXS_VERIFY") && offset == 0 && size == ggml_nbytes(tensor)) {
                std::vector<char> back(ggml_nbytes(tensor));
                ggml_backend_opencl_buffer_get_tensor(buffer, tensor, back.data(), 0, back.size());
                size_t bad = 0;
                for (size_t bi = 0; bi < back.size(); ++bi) {
                    if (back[bi] != ((const char *)data)[bi]) {
                        bad++;
                    }
                }
                GGML_LOG_INFO("iq2_xxs verify %-32s %zu / %zu bytes differ\n",
                    tensor->name, bad, back.size());
            }
            return;
        }
    }

    // IQ2_XS -> feature-major plane split. Three planes, size preserving
    // (64 + 8 + 2 == 74 == sizeof(block_iq2_xs)); a straight field split, the
    // grid index and its sign code already share one ushort.
    {
        if (ggml_cl_iq2xs_is_split(backend_ctx, tensor)) {
            ggml_tensor_extra_cl * extra_orig = (ggml_tensor_extra_cl *)tensor->extra;
            GGML_ASSERT(extra_orig && "Tensors in OpenCL backend should have been allocated and initialized");

            ggml_backend_opencl_buffer_context * ctx = (ggml_backend_opencl_buffer_context *) buffer->context;
            ggml_tensor_extra_cl_iq2_xs * extra = ctx->ggml_opencl_alloc_temp_tensor_extra_iq2_xs();

            const size_t blck  = (size_t)ggml_blck_size(tensor->type);
            const size_t n_blk = ggml_nelements(tensor) / blck;

            const size_t size_qs = n_blk * (blck/8) * sizeof(cl_ushort);
            const size_t size_sc = n_blk * (blck/32);
            const size_t size_d  = n_blk * sizeof(ggml_fp16_t);
            GGML_ASSERT(size_qs + size_sc + size_d == ggml_nbytes(tensor) && "Incorrect tensor size");

            cl_int err;
            cl_mem data_device = ggml_cl_create_temp_upload_buffer(context, queue, ggml_nbytes(tensor), data, tensor->name);
            GGML_ASSERT(data_device != NULL && "iq2_xs set_tensor: temp upload buffer alloc failed");

            cl_buffer_region region;
            size_t prev = align_to(extra_orig->offset + tensor->view_offs + offset, backend_ctx->alignment);

            region.origin = prev;             region.size = size_qs;
            extra->qs = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err); CL_CHECK(err);
            prev = align_to(region.origin + size_qs, backend_ctx->alignment);
            region.origin = prev;             region.size = size_sc;
            extra->sc = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err); CL_CHECK(err);
            prev = align_to(region.origin + size_sc, backend_ctx->alignment);
            region.origin = prev;             region.size = size_d;
            extra->d  = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err); CL_CHECK(err);

            cl_kernel kernel = backend_ctx->repack.kernel_convert_block_iq2_xs_ns;
            cl_ulong nb_arg  = (cl_ulong)n_blk;
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &data_device));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra->qs));
            CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra->sc));
            CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extra->d));
            CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_ulong), &nb_arg));

            size_t gws[] = { (size_t)((n_blk + 63) / 64 * 64) };
            size_t lws[] = { 64 };
            cl_event evt;
            CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 1, NULL, gws, lws, 0, NULL, &evt));
            CL_CHECK(clWaitForEvents(1, &evt));
            CL_CHECK(clReleaseEvent(evt));
            CL_CHECK(clReleaseMemObject(data_device));

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
            {
                const int M = tensor->ne[1];
                const int K = tensor->ne[0];
                transpose_2d_as_16b(backend_ctx, extra->qs, extra->qs, size_qs, K/8,  M, true, true);
                transpose_2d_as_8b (backend_ctx, extra->sc, extra->sc, size_sc, K/32, M, true, true);
                transpose_2d_as_16b(backend_ctx, extra->d,  extra->d,  size_d,  K/(int)blck, M, true, true);
            }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

            extra->size_qs = size_qs;
            extra->size_sc = size_sc;
            extra->size_d  = size_d;

            tensor->extra = extra;

            if (getenv("GGML_OPENCL_IQ2XS_VERIFY") && offset == 0 && size == ggml_nbytes(tensor)) {
                std::vector<char> back(ggml_nbytes(tensor));
                ggml_backend_opencl_buffer_get_tensor(buffer, tensor, back.data(), 0, back.size());
                size_t bad = 0;
                for (size_t bi = 0; bi < back.size(); ++bi) {
                    if (back[bi] != ((const char *)data)[bi]) {
                        bad++;
                    }
                }
                GGML_LOG_INFO("iq2_xs verify %-32s %zu / %zu bytes differ\n",
                    tensor->name, bad, back.size());
            }
            return;
        }
    }

    // IQ3_XXS -> feature-major plane split. Three planes, and size preserving
    // (64 + 32 + 2 == 98 == sizeof(block_iq3_xxs)) because the AoS block already
    // packs the grid indices and the scale/sign words back to back inside qs.
    {
        if (ggml_cl_iq3xxs_is_split(backend_ctx, tensor)) {
            ggml_tensor_extra_cl * extra_orig = (ggml_tensor_extra_cl *)tensor->extra;
            GGML_ASSERT(extra_orig && "Tensors in OpenCL backend should have been allocated and initialized");

            ggml_backend_opencl_buffer_context * ctx = (ggml_backend_opencl_buffer_context *) buffer->context;
            ggml_tensor_extra_cl_iq3_xxs * extra = ctx->ggml_opencl_alloc_temp_tensor_extra_iq3_xxs();

            const size_t blck  = (size_t)ggml_blck_size(tensor->type);
            const size_t n_blk = ggml_nelements(tensor) / blck;

            const size_t size_qs  = n_blk * (blck/4);
            const size_t size_sas = n_blk * (blck/32) * sizeof(cl_uint);
            const size_t size_d   = n_blk * sizeof(ggml_fp16_t);
            GGML_ASSERT(size_qs + size_sas + size_d == ggml_nbytes(tensor) && "Incorrect tensor size");

            cl_int err;
            cl_mem data_device = ggml_cl_create_temp_upload_buffer(context, queue, ggml_nbytes(tensor), data, tensor->name);
            GGML_ASSERT(data_device != NULL && "iq3_xxs set_tensor: temp upload buffer alloc failed");

            cl_buffer_region region;
            size_t prev = align_to(extra_orig->offset + tensor->view_offs + offset, backend_ctx->alignment);

            region.origin = prev;             region.size = size_qs;
            extra->qs  = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err); CL_CHECK(err);
            prev = align_to(region.origin + size_qs, backend_ctx->alignment);
            region.origin = prev;             region.size = size_sas;
            extra->sas = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err); CL_CHECK(err);
            prev = align_to(region.origin + size_sas, backend_ctx->alignment);
            region.origin = prev;             region.size = size_d;
            extra->d   = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err); CL_CHECK(err);

            cl_kernel kernel = backend_ctx->repack.kernel_convert_block_iq3_xxs_ns;
            cl_ulong nb_arg  = (cl_ulong)n_blk;
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &data_device));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra->qs));
            CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra->sas));
            CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extra->d));
            CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_ulong), &nb_arg));

            size_t gws[] = { (size_t)((n_blk + 63) / 64 * 64) };
            size_t lws[] = { 64 };
            cl_event evt;
            CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 1, NULL, gws, lws, 0, NULL, &evt));
            CL_CHECK(clWaitForEvents(1, &evt));
            CL_CHECK(clReleaseEvent(evt));
            CL_CHECK(clReleaseMemObject(data_device));

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
            {
                const int M = tensor->ne[1];
                const int K = tensor->ne[0];
                // sas and d are narrower than the hardcoded local size of 64 on
                // this axis, so they must let the driver choose it.
                transpose_2d_as_8b (backend_ctx, extra->qs,  extra->qs,  size_qs,  K/4,  M, true, true);
                transpose_2d_as_32b(backend_ctx, extra->sas, extra->sas, size_sas, K/32, M, true, true);
                transpose_2d_as_16b(backend_ctx, extra->d,   extra->d,   size_d,   K/(int)blck, M, true, true);
            }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

            extra->size_qs  = size_qs;
            extra->size_sas = size_sas;
            extra->size_d   = size_d;

            tensor->extra = extra;

            if (getenv("GGML_OPENCL_IQ3XXS_VERIFY") && offset == 0 && size == ggml_nbytes(tensor)) {
                std::vector<char> back(ggml_nbytes(tensor));
                ggml_backend_opencl_buffer_get_tensor(buffer, tensor, back.data(), 0, back.size());
                size_t bad = 0;
                for (size_t bi = 0; bi < back.size(); ++bi) {
                    if (back[bi] != ((const char *)data)[bi]) {
                        bad++;
                    }
                }
                GGML_LOG_INFO("iq3_xxs verify %-32s %zu / %zu bytes differ\n",
                    tensor->name, bad, back.size());
            }
            return;
        }
    }

    // IQ3_S -> feature-major plane split, same shape as IQ4_XS above. Size
    // preserving (64 + 8 + 32 + 4 + 2 == 110 == sizeof(block_iq3_s)), so the five
    // planes are subbuffers of the tensor's own allocation.
    {
        if (ggml_cl_iq3s_is_split(backend_ctx, tensor)) {
            ggml_tensor_extra_cl * extra_orig = (ggml_tensor_extra_cl *)tensor->extra;
            GGML_ASSERT(extra_orig && "Tensors in OpenCL backend should have been allocated and initialized");

            ggml_backend_opencl_buffer_context * ctx = (ggml_backend_opencl_buffer_context *) buffer->context;
            ggml_tensor_extra_cl_iq3_s * extra = ctx->ggml_opencl_alloc_temp_tensor_extra_iq3_s();

            const size_t blck  = (size_t)ggml_blck_size(tensor->type);
            const size_t n_blk = ggml_nelements(tensor) / blck;

            const size_t size_qs = n_blk * (blck/4);
            const size_t size_qh = n_blk * (blck/32);
            const size_t size_sg = n_blk * (blck/8);
            const size_t size_sc = n_blk * (blck/64);
            const size_t size_d  = n_blk * sizeof(ggml_fp16_t);
            GGML_ASSERT(size_qs + size_qh + size_sg + size_sc + size_d == ggml_nbytes(tensor) && "Incorrect tensor size");

            cl_int err;
            cl_mem data_device = ggml_cl_create_temp_upload_buffer(context, queue, ggml_nbytes(tensor), data, tensor->name);
            GGML_ASSERT(data_device != NULL && "iq3_s set_tensor: temp upload buffer alloc failed");

            cl_buffer_region region;
            size_t prev = align_to(extra_orig->offset + tensor->view_offs + offset, backend_ctx->alignment);

            region.origin = prev;             region.size = size_qs;
            extra->qs = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err); CL_CHECK(err);
            prev = align_to(region.origin + size_qs, backend_ctx->alignment);
            region.origin = prev;             region.size = size_qh;
            extra->qh = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err); CL_CHECK(err);
            prev = align_to(region.origin + size_qh, backend_ctx->alignment);
            region.origin = prev;             region.size = size_sg;
            extra->sg = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err); CL_CHECK(err);
            prev = align_to(region.origin + size_sg, backend_ctx->alignment);
            region.origin = prev;             region.size = size_sc;
            extra->sc = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err); CL_CHECK(err);
            prev = align_to(region.origin + size_sc, backend_ctx->alignment);
            region.origin = prev;             region.size = size_d;
            extra->d  = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err); CL_CHECK(err);

            cl_kernel kernel = backend_ctx->repack.kernel_convert_block_iq3_s_ns;
            cl_ulong nb_arg  = (cl_ulong)n_blk;
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &data_device));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra->qs));
            CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra->qh));
            CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extra->sg));
            CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &extra->sc));
            CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),   &extra->d));
            CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_ulong), &nb_arg));

            size_t gws[] = { (size_t)((n_blk + 63) / 64 * 64) };
            size_t lws[] = { 64 };
            cl_event evt;
            CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 1, NULL, gws, lws, 0, NULL, &evt));
            CL_CHECK(clWaitForEvents(1, &evt));
            CL_CHECK(clReleaseEvent(evt));
            CL_CHECK(clReleaseMemObject(data_device));

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
            {
                const int M = tensor->ne[1];
                const int K = tensor->ne[0];
                // Every plane but qs is narrower than the hardcoded local size of
                // 64 on this axis, so they must let the driver choose it.
                transpose_2d_as_8b(backend_ctx, extra->qs, extra->qs, size_qs, K/4,  M, true, true);
                transpose_2d_as_8b(backend_ctx, extra->qh, extra->qh, size_qh, K/32, M, true, true);
                transpose_2d_as_8b(backend_ctx, extra->sg, extra->sg, size_sg, K/8,  M, true, true);
                transpose_2d_as_8b(backend_ctx, extra->sc, extra->sc, size_sc, K/64, M, true, true);
                transpose_2d_as_16b(backend_ctx, extra->d, extra->d, size_d, K/(int)blck, M, true, true);
            }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

            extra->size_qs = size_qs;
            extra->size_qh = size_qh;
            extra->size_sg = size_sg;
            extra->size_sc = size_sc;
            extra->size_d  = size_d;

            tensor->extra = extra;

            if (getenv("GGML_OPENCL_IQ3S_VERIFY") && offset == 0 && size == ggml_nbytes(tensor)) {
                std::vector<char> back(ggml_nbytes(tensor));
                ggml_backend_opencl_buffer_get_tensor(buffer, tensor, back.data(), 0, back.size());
                size_t bad = 0;
                for (size_t bi = 0; bi < back.size(); ++bi) {
                    if (back[bi] != ((const char *)data)[bi]) {
                        bad++;
                    }
                }
                GGML_LOG_INFO("iq3_s verify %-32s %zu / %zu bytes differ\n",
                    tensor->name, bad, back.size());
            }
            return;
        }
    }

    if (tensor->type == GGML_TYPE_IQ4_NL) {
        ggml_tensor_extra_cl * extra_orig = (ggml_tensor_extra_cl *)tensor->extra;
        GGML_ASSERT(extra_orig && "Tensors in OpenCL backend should have been allocated and initialized");

        ggml_backend_opencl_buffer_context * ctx = (ggml_backend_opencl_buffer_context *) buffer->context;
        ggml_tensor_extra_cl_iq4_nl * extra = ctx->ggml_opencl_alloc_temp_tensor_extra_iq4_nl();

        size_t size_d = ggml_nelements(tensor)/ggml_blck_size(tensor->type)*sizeof(ggml_fp16_t);
        size_t size_q = ggml_nelements(tensor)/ggml_blck_size(tensor->type)*(ggml_blck_size(tensor->type)/2);
        GGML_ASSERT(size_d + size_q == ggml_nbytes(tensor) && "Incorrect tensor size");

        cl_int err;
        cl_mem data_device = ggml_cl_create_temp_upload_buffer(context, queue, ggml_nbytes(tensor), data, tensor->name);
        GGML_ASSERT(data_device != NULL && "set_tensor: temp upload buffer alloc failed");

        cl_buffer_region region;

        // Create subbuffer for scales.
        region.origin = align_to(extra_orig->offset + tensor->view_offs + offset, backend_ctx->alignment);
        region.size = size_d;
        extra->d = clCreateSubBuffer(
            extra_orig->data_device, CL_MEM_READ_WRITE,
            CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
        CL_CHECK(err);
        auto previous_origin = region.origin;

        // Create subbuffer for quants.
        region.origin = align_to(previous_origin + size_d, backend_ctx->alignment);
        region.size = size_q;
        extra->q = clCreateSubBuffer(
            extra_orig->data_device, CL_MEM_READ_WRITE,
            CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
        CL_CHECK(err);

    #ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        cl_kernel kernel = backend_ctx->repack.kernel_convert_block_iq4_nl;
        if (use_adreno_kernels(backend_ctx, tensor)) {
            kernel = backend_ctx->repack.kernel_convert_block_iq4_nl_noshuffle;
        }
    #else
        cl_kernel kernel = backend_ctx->repack.kernel_convert_block_iq4_nl;
    #endif
        cl_ulong n_blk = ggml_nelements(tensor)/ggml_blck_size(tensor->type);
        cl_uchar mask_0F = 0x0F;
        cl_uchar mask_F0 = 0xF0;

        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &data_device));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &extra->q));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &extra->d));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_uchar), &mask_0F));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_uchar), &mask_F0));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_ulong), &n_blk));

        size_t global_work_size[] = {(size_t)CEIL_DIV(n_blk, 64)*64, 1, 1};
        size_t local_work_size[] = {64, 1, 1};

        cl_event evt;
        CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 3, NULL, global_work_size, local_work_size, 0, NULL, &evt));
        CL_CHECK(clWaitForEvents(1, &evt));
        CL_CHECK(clReleaseEvent(evt));
        CL_CHECK(clReleaseMemObject(data_device));

        tensor->extra = extra;

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        if (use_adreno_kernels(backend_ctx, tensor)) {
            int M = tensor->ne[1];
            int K = tensor->ne[0];
            GGML_ASSERT(K % 32 == 0);

            // Transpose q as ushort
            transpose_2d_as_16b(backend_ctx, extra->q, extra->q, size_q, K/4, M);
            // Transpose d as ushort
            transpose_2d_as_16b(backend_ctx, extra->d, extra->d, size_d, K/32, M);
        }
#endif
        return;
    }
    if (tensor->type == GGML_TYPE_Q4_K) {
        ggml_tensor_extra_cl * extra_orig = (ggml_tensor_extra_cl *)tensor->extra;
        GGML_ASSERT(extra_orig && "Tesnors in OpenCL backend should have been allocated and initialized");

        // Allocate the new extra and create aliases from the original.
        ggml_backend_opencl_buffer_context * ctx = (ggml_backend_opencl_buffer_context *) buffer->context;
        ggml_tensor_extra_cl_q4_K * extra = ctx->ggml_opencl_alloc_temp_tensor_extra_q4_K();

        size_t size_d = ggml_nelements(tensor)/ggml_blck_size(tensor->type)*sizeof(ggml_fp16_t);
        size_t size_dm = ggml_nelements(tensor)/ggml_blck_size(tensor->type)*sizeof(ggml_fp16_t);
        size_t size_s = ggml_nelements(tensor)/ggml_blck_size(tensor->type)*(3 * ggml_blck_size(tensor->type) / 64);
        size_t size_q = ggml_nelements(tensor)/ggml_blck_size(tensor->type)*ggml_blck_size(tensor->type)/2;
        GGML_ASSERT(size_d + size_dm + size_s + size_q == ggml_nbytes(tensor) && "Incorrect tensor size");

        cl_int err;
        cl_mem data_device = ggml_cl_create_temp_upload_buffer(context, queue, ggml_nbytes(tensor), data, tensor->name);
        GGML_ASSERT(data_device != NULL && "q4_K set_tensor: temp upload buffer alloc failed");

        cl_buffer_region region;

        // Create subbuffer for d.
        region.origin = align_to(extra_orig->offset + tensor->view_offs + offset, backend_ctx->alignment);
        region.size = size_d;
        extra->d = clCreateSubBuffer(
            extra_orig->data_device, CL_MEM_READ_WRITE,
            CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
        CL_CHECK(err);
        auto previous_origin = region.origin;

        // Create subbuffer for mins.
        region.origin = align_to(previous_origin + size_d, backend_ctx->alignment);
        region.size = size_dm;
        extra->dm = clCreateSubBuffer(
            extra_orig->data_device, CL_MEM_READ_WRITE,
            CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
        CL_CHECK(err);
        previous_origin = region.origin;

        // Create subbuffer for s.
        region.origin = align_to(previous_origin + size_dm, backend_ctx->alignment);
        region.size = size_s;
        extra->s = clCreateSubBuffer(
            extra_orig->data_device, CL_MEM_READ_WRITE,
            CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
        CL_CHECK(err);
        previous_origin = region.origin;

        // Create subbuffer for quants.
        region.origin = align_to(previous_origin + size_s, backend_ctx->alignment);
        region.size = size_q;
        extra->q = clCreateSubBuffer(
            extra_orig->data_device, CL_MEM_READ_WRITE,
            CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
        CL_CHECK(err);

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        if (use_adreno_moe_kernels(backend_ctx, tensor)) {
            cl_kernel kernel = backend_ctx->repack.kernel_convert_block_q4_k_trans4_ns;

            int ne00 = tensor->ne[0];
            int ne01 = tensor->ne[1];
            int ne02 = tensor->ne[2];

            cl_uchar mask_0F = 0x0F;
            cl_uchar mask_F0 = 0xF0;
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &data_device));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &extra->q));
            CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &extra->d));
            CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem), &extra->dm));
            CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem), &extra->s));
            CL_CHECK(clSetKernelArg(kernel, 5, sizeof(int), &ne00));
            CL_CHECK(clSetKernelArg(kernel, 6, sizeof(int), &ne01));
            CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_uchar), &mask_0F));
            CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_uchar), &mask_F0));

            size_t global_work_size[] = {static_cast<size_t>(((ne01 + 63) / 64) * 64), static_cast<size_t>(ne00 / 256), static_cast<size_t>(ne02)};
            size_t local_work_size[] = {64, 1, 1};

            cl_event evt;
            CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 3, NULL, global_work_size, local_work_size, 0, NULL, &evt));
            CL_CHECK(clWaitForEvents(1, &evt));
            CL_CHECK(clReleaseEvent(evt));
            CL_CHECK(clReleaseMemObject(data_device));

            cl_image_format img_format_q = {CL_R, CL_UNSIGNED_INT32};
            cl_image_desc img_desc_q = {
                CL_MEM_OBJECT_IMAGE1D_BUFFER,
                static_cast<size_t>(ggml_nelements(tensor) / 8),
                0, 0, 0, 0, 0, 0, 0,
                { extra->q }
            };
            extra->q_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_format_q, &img_desc_q, NULL, &err);
            CL_CHECK(err);
            tensor->extra = extra;

            return;
        }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        // Tiled-wide convert for the long-vocab lm_head/embed (opt-in). The embed/
        // output q4_K weight (token_embd.weight, ne1=vocab) is NOT matched by
        // use_adreno_moe_kernels, so it lands here in the general branch. Produce
        // the final 64-row-tiled canonical layout directly into q/d/dm/s (buffer
        // sizes already match), read back by kernel_gemv_noshuffle_q4_k_f32_tiled.
        if (use_q4k_tiled(backend_ctx, tensor)) {
            cl_kernel tk = backend_ctx->repack.kernel_convert_block_q4_k_tiled_ns;

            int ne00 = tensor->ne[0];
            int ne01 = tensor->ne[1];
            int ne02 = tensor->ne[2];

            CL_CHECK(clSetKernelArg(tk, 0, sizeof(cl_mem), &data_device));
            CL_CHECK(clSetKernelArg(tk, 1, sizeof(cl_mem), &extra->q));
            CL_CHECK(clSetKernelArg(tk, 2, sizeof(cl_mem), &extra->d));
            CL_CHECK(clSetKernelArg(tk, 3, sizeof(cl_mem), &extra->dm));
            CL_CHECK(clSetKernelArg(tk, 4, sizeof(cl_mem), &extra->s));
            CL_CHECK(clSetKernelArg(tk, 5, sizeof(int), &ne00));
            CL_CHECK(clSetKernelArg(tk, 6, sizeof(int), &ne01));

            size_t gws[] = {static_cast<size_t>(((ne01 + 63) / 64) * 64), static_cast<size_t>(ne00 / 256), static_cast<size_t>(ne02)};
            size_t lws[] = {64, 1, 1};

            cl_event tevt;
            CL_CHECK(clEnqueueNDRangeKernel(queue, tk, 3, NULL, gws, lws, 0, NULL, &tevt));
            CL_CHECK(clWaitForEvents(1, &tevt));
            CL_CHECK(clReleaseEvent(tevt));
            CL_CHECK(clReleaseMemObject(data_device));

            extra->q_img = nullptr;
            tensor->extra = extra;
            return;
        }

        cl_kernel kernel = backend_ctx->repack.kernel_convert_block_q4_K;
        if (use_adreno_kernels(backend_ctx, tensor) && !use_flat_gemv_for_large_m_q4_K(backend_ctx, tensor)) {
            kernel = backend_ctx->repack.kernel_convert_block_q4_K_noshuffle;
        }
#else
        cl_kernel kernel = backend_ctx->repack.kernel_convert_block_q4_K;
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

        cl_uchar mask_0F = 0x0F;
        cl_uchar mask_F0 = 0xF0;

        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &data_device));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &extra->q));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &extra->s));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem), &extra->d));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem), &extra->dm));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_uchar), &mask_0F));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_uchar), &mask_F0));

        size_t global_work_size[] = {(size_t)ggml_nelements(tensor)/ggml_blck_size(tensor->type), 1, 1};
        size_t local_work_size[] = {64, 1, 1};

        cl_event evt;
        CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 3, NULL, global_work_size, local_work_size, 0, NULL, &evt));
        CL_CHECK(clWaitForEvents(1, &evt));
        CL_CHECK(clReleaseEvent(evt));

        // Intel small-m: also build a noshuffle (row-major, un-shuffled) copy for
        // the int8 q8_1 decode GEMV (kernel_mul_mv_q4_k_q8_1). Only for small
        // output dims (K/V-cur, ffn_out, attn_out — the occupancy-starved GEMVs);
        // the big FFN GEMVs stay on the f32 flat path, so the extra weight copy is
        // bounded. Reads the same source (data_device) before it is released.
        static const bool q4k_int8_on = []{
            const char * e = std::getenv("GGML_OPENCL_Q4K_INT8");
            return e && e[0] && e[0] != '0';
        }();
        static const bool q4k_int8_noconv = std::getenv("GGML_OPENCL_Q4K_INT8_NOCONV") != nullptr;
        // With persistent activation scratch (no per-op clCreateBuffer churn), int8
        // wins at every eligible K on Xe-LP: all-K int8 gave +15.6% tg vs +6.5% when
        // gated to K>=4096 (the churn, not the arithmetic, was the small-K penalty).
        // Default KMIN=256 = "on for every eligible small-output-dim weight"; the
        // GGML_OPENCL_Q4K_INT8_KMIN env still lets you raise the floor to experiment.
        static const int64_t q4k_int8_kmin = []{
            const char * e = std::getenv("GGML_OPENCL_Q4K_INT8_KMIN");
            return (e && e[0]) ? (int64_t) atoll(e) : (int64_t) 256;
        }();
        if (q4k_int8_on && backend_ctx->gpu_family == INTEL &&
            backend_ctx->mul_mat.kernel_mul_mv_q4_k_q8_1 != nullptr &&
            tensor->ne[1] <= 2560 && (tensor->ne[0] % 256 == 0) && tensor->ne[0] >= q4k_int8_kmin) {
            // One backing buffer + aligned subbuffers (matches ggml's flat scheme:
            // many separate raw cl_mem wedge the NEO context; subbuffers of a single
            // buffer do not). Layout: [q][s][d][dm], each aligned to mem_base_align.
            const size_t al = backend_ctx->alignment;
            const size_t off_q  = 0;
            const size_t off_s  = align_to(off_q + size_q,  al);
            const size_t off_d  = align_to(off_s + size_s,  al);
            const size_t off_dm = align_to(off_d + size_d,  al);
            const size_t ns_total = off_dm + size_dm;
            extra->q_ns_base = clCreateBuffer(context, CL_MEM_READ_WRITE, ns_total, NULL, &err); CL_CHECK(err);
            cl_buffer_region rq  = { off_q,  size_q  };
            cl_buffer_region rs  = { off_s,  size_s  };
            cl_buffer_region rd  = { off_d,  size_d  };
            cl_buffer_region rdm = { off_dm, size_dm };
            extra->q_ns  = clCreateSubBuffer(extra->q_ns_base, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &rq,  &err); CL_CHECK(err);
            extra->s_ns  = clCreateSubBuffer(extra->q_ns_base, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &rs,  &err); CL_CHECK(err);
            extra->d_ns  = clCreateSubBuffer(extra->q_ns_base, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &rd,  &err); CL_CHECK(err);
            extra->dm_ns = clCreateSubBuffer(extra->q_ns_base, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &rdm, &err); CL_CHECK(err);

            cl_kernel nk = backend_ctx->repack.kernel_convert_block_q4_K_noshuffle;
            CL_CHECK(clSetKernelArg(nk, 0, sizeof(cl_mem),   &data_device));
            CL_CHECK(clSetKernelArg(nk, 1, sizeof(cl_mem),   &extra->q_ns));
            CL_CHECK(clSetKernelArg(nk, 2, sizeof(cl_mem),   &extra->s_ns));
            CL_CHECK(clSetKernelArg(nk, 3, sizeof(cl_mem),   &extra->d_ns));
            CL_CHECK(clSetKernelArg(nk, 4, sizeof(cl_mem),   &extra->dm_ns));
            CL_CHECK(clSetKernelArg(nk, 5, sizeof(cl_uchar), &mask_0F));
            CL_CHECK(clSetKernelArg(nk, 6, sizeof(cl_uchar), &mask_F0));
            if (!q4k_int8_noconv) {
                cl_event nevt;
                CL_CHECK(clEnqueueNDRangeKernel(queue, nk, 3, NULL, global_work_size, NULL, 0, NULL, &nevt));
                CL_CHECK(clWaitForEvents(1, &nevt));
                CL_CHECK(clReleaseEvent(nevt));
            }
        }

        CL_CHECK(clReleaseMemObject(data_device));

        tensor->extra  = extra;
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        if (use_adreno_kernels(backend_ctx, tensor) && !use_flat_gemv_for_large_m_q4_K(backend_ctx, tensor)) {

            int M = tensor->ne[1];
            int K = tensor->ne[0];

            GGML_ASSERT(K % 32 == 0);

            if (use_q4_k_bin_kernels(backend_ctx, tensor)) {
                cl_int err;
                cl_image_format wimg_fmt;
                cl_image_desc   wimg_desc;

                // transpose quants as 32-bit words (M-first)
                GGML_ASSERT(M % 64 == 0);
                transpose_2d_as_32b(backend_ctx, extra->q, extra->q, size_q, K/8, M);

                wimg_fmt = { CL_R, CL_UNSIGNED_INT32 };
                memset(&wimg_desc, 0, sizeof(wimg_desc));
                wimg_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
                wimg_desc.image_width = (size_t)M * K / 8;
                wimg_desc.buffer      = extra->q;
                CL_CHECK((extra->q_img = clCreateImage(context, CL_MEM_READ_ONLY, &wimg_fmt, &wimg_desc, NULL, &err), err));
            } else {
                // Transpose q as ushort
                transpose_2d_as_16b(backend_ctx, extra->q, extra->q, size_q, K/4, M);
            }
            transpose_2d_as_16b(backend_ctx, extra->d, extra->d, size_d, K/256, M);
            transpose_2d_as_16b(backend_ctx, extra->dm, extra->dm, size_dm, K/256, M);

            // Transpose s as uchar
            transpose_2d_as_8b(backend_ctx, extra->s, extra->s, size_s, K/256*12, M, true, true);

            // Four-row views of the bin plane for the decode GEMV: q as uint4, d and dm as
            // half4, s as uint (M % 64 == 0, so four rows never straddle a texel).
            if (use_q4_k_bin_kernels(backend_ctx, tensor) && backend_ctx->mul_mat.kernel_gemv_q4_k_bin_r4 != nullptr) {
                cl_int err;
                cl_image_format fmt;
                cl_image_desc   desc;
                memset(&desc, 0, sizeof(desc));
                desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;

                fmt = { CL_RGBA, CL_UNSIGNED_INT32 };
                desc.image_width = size_q / 16;
                desc.buffer      = extra->q;
                CL_CHECK((extra->q_img4 = clCreateImage(context, CL_MEM_READ_ONLY, &fmt, &desc, NULL, &err), err));

                fmt = { CL_RGBA, CL_HALF_FLOAT };
                desc.image_width = size_d / 8;
                desc.buffer      = extra->d;
                CL_CHECK((extra->d_img = clCreateImage(context, CL_MEM_READ_ONLY, &fmt, &desc, NULL, &err), err));
                desc.image_width = size_dm / 8;
                desc.buffer      = extra->dm;
                CL_CHECK((extra->dm_img = clCreateImage(context, CL_MEM_READ_ONLY, &fmt, &desc, NULL, &err), err));

                fmt = { CL_R, CL_UNSIGNED_INT32 };
                desc.image_width = size_s / 4;
                desc.buffer      = extra->s;
                CL_CHECK((extra->s_img = clCreateImage(context, CL_MEM_READ_ONLY, &fmt, &desc, NULL, &err), err));
            }
        }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS
        return;
    }
    if (tensor->type == GGML_TYPE_Q5_K) {
        ggml_tensor_extra_cl * extra_orig = (ggml_tensor_extra_cl *)tensor->extra;
        GGML_ASSERT(extra_orig && "Tesnors in OpenCL backend should have been allocated and initialized");

        // Allocate the new extra and create aliases from the original.
        ggml_backend_opencl_buffer_context * ctx = (ggml_backend_opencl_buffer_context *) buffer->context;
        ggml_tensor_extra_cl_q5_K * extra = ctx->ggml_opencl_alloc_temp_tensor_extra_q5_K();

        size_t size_q  = ggml_nelements(tensor)/ggml_blck_size(tensor->type)*ggml_blck_size(tensor->type)/2;
        size_t size_qh = ggml_nelements(tensor)/ggml_blck_size(tensor->type)*ggml_blck_size(tensor->type)/8;
        size_t size_s  = ggml_nelements(tensor)/ggml_blck_size(tensor->type)*(3*ggml_blck_size(tensor->type)/64);
        size_t size_d  = ggml_nelements(tensor)/ggml_blck_size(tensor->type)*sizeof(ggml_fp16_t);
        size_t size_dm = ggml_nelements(tensor)/ggml_blck_size(tensor->type)*sizeof(ggml_fp16_t);
        GGML_ASSERT(size_q + size_qh + size_s + size_d + size_dm == ggml_nbytes(tensor) &&
            "Incorrect tensor size");

        cl_int err;
        cl_mem data_device = ggml_cl_create_temp_upload_buffer(context, queue, ggml_nbytes(tensor), data, tensor->name);
        GGML_ASSERT(data_device != NULL && "q5_K set_tensor: temp upload buffer alloc failed");

        cl_buffer_region region;

        // Create subbuffer for d.
        region.origin = align_to(extra_orig->offset + tensor->view_offs + offset, backend_ctx->alignment);
        region.size = size_d;
        extra->d = clCreateSubBuffer(
            extra_orig->data_device, CL_MEM_READ_WRITE,
            CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
        CL_CHECK(err);
        auto previous_origin = region.origin;

        // Create subbuffer for dm.
        region.origin = align_to(previous_origin + size_d, backend_ctx->alignment);
        region.size = size_dm;
        extra->dm = clCreateSubBuffer(
            extra_orig->data_device, CL_MEM_READ_WRITE,
            CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
        CL_CHECK(err);
        previous_origin = region.origin;

        // Create subbuffer for s.
        region.origin = align_to(previous_origin + size_dm, backend_ctx->alignment);
        region.size = size_s;
        extra->s = clCreateSubBuffer(
            extra_orig->data_device, CL_MEM_READ_WRITE,
            CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
        CL_CHECK(err);
        previous_origin = region.origin;

        // Create subbuffer for q (lower 4 bits)
        region.origin = align_to(previous_origin + size_s, backend_ctx->alignment);
        region.size = size_q;
        extra->q = clCreateSubBuffer(
            extra_orig->data_device, CL_MEM_READ_WRITE,
            CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
        CL_CHECK(err);
        previous_origin = region.origin;

        // Create subbuffer for qh (upper 1 bit)
        region.origin = align_to(previous_origin + size_q, backend_ctx->alignment);
        region.size = size_qh;
        CL_CHECK((extra->qh = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
        CL_CHECK(err);

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        if (use_adreno_moe_kernels(backend_ctx, tensor)) {
            cl_kernel kernel = backend_ctx->repack.kernel_convert_block_q5_k_trans4_ns;

            int ne00 = tensor->ne[0];
            int ne01 = tensor->ne[1];
            int ne02 = tensor->ne[2];

            cl_uchar mask_0F = 0x0F;
            cl_uchar mask_F0 = 0xF0;
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &data_device));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &extra->q));
            CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &extra->qh));
            CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem), &extra->d));
            CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem), &extra->dm));
            CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem), &extra->s));
            CL_CHECK(clSetKernelArg(kernel, 6, sizeof(int), &ne00));
            CL_CHECK(clSetKernelArg(kernel, 7, sizeof(int), &ne01));
            CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_uchar), &mask_0F));
            CL_CHECK(clSetKernelArg(kernel, 9, sizeof(cl_uchar), &mask_F0));

            size_t global_work_size[] = {static_cast<size_t>(((ne01 + 63) / 64) * 64), static_cast<size_t>(ne00 / 256), static_cast<size_t>(ne02)};
            size_t local_work_size[] = {64, 1, 1};

            cl_event evt;
            CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 3, NULL, global_work_size, local_work_size, 0, NULL, &evt));
            CL_CHECK(clWaitForEvents(1, &evt));
            CL_CHECK(clReleaseEvent(evt));
            CL_CHECK(clReleaseMemObject(data_device));

            cl_image_format img_format_q = {CL_R, CL_UNSIGNED_INT32};
            cl_image_desc img_desc_q = {
                CL_MEM_OBJECT_IMAGE1D_BUFFER,
                static_cast<size_t>(ggml_nelements(tensor) / 8),
                0, 0, 0, 0, 0, 0, 0,
                { extra->q }
            };
            extra->q_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_format_q, &img_desc_q, NULL, &err);
            CL_CHECK(err);
            tensor->extra = extra;

            // Generic dp4a MoE path (opt-in GGML_OPENCL_Q5K_MOE_DP4A): decode the 6-bit
            // packed s[] into the uniform per-32-block scale[2] (= d*sv) + min[1] (= dm*mn)
            // that kernel_gemm_moe_q8_1_dp4a (MOE_QT=5) reads. ne2>1 (MoE) only; the q
            // image + qh hi-plane are reused as-is.
            {
                static const char * q5kdp4a_env = getenv("GGML_OPENCL_Q5K_MOE_DP4A");
                const bool q5kdp4a = q5kdp4a_env ? (atoi(q5kdp4a_env) != 0)
                                                 : backend_ctx->adreno_dp4a_moe();
                if (q5kdp4a && ne02 > 1 && (ne00 % 256 == 0)) {
                    size_t nb32     = (size_t)ne00 / 32;
                    size_t sc_elems = (size_t)ne02 * ne01 * nb32 * 2;
                    size_t mn_elems = (size_t)ne02 * ne01 * nb32;
                    extra->scale = clCreateBuffer(context, CL_MEM_READ_WRITE, sc_elems * sizeof(cl_half), NULL, &err); CL_CHECK(err);
                    extra->min   = clCreateBuffer(context, CL_MEM_READ_WRITE, mn_elems * sizeof(cl_half), NULL, &err); CL_CHECK(err);
                    cl_kernel ek = backend_ctx->repack.kernel_moe_expand_scale_q5_K;
                    CL_CHECK(clSetKernelArg(ek, 0, sizeof(cl_mem), &extra->s));
                    CL_CHECK(clSetKernelArg(ek, 1, sizeof(cl_mem), &extra->d));
                    CL_CHECK(clSetKernelArg(ek, 2, sizeof(cl_mem), &extra->dm));
                    CL_CHECK(clSetKernelArg(ek, 3, sizeof(cl_mem), &extra->scale));
                    CL_CHECK(clSetKernelArg(ek, 4, sizeof(cl_mem), &extra->min));
                    CL_CHECK(clSetKernelArg(ek, 5, sizeof(int), &ne00));
                    CL_CHECK(clSetKernelArg(ek, 6, sizeof(int), &ne01));
                    size_t eg[3] = { (size_t)(((ne01 + 63) / 64) * 64), (size_t)(ne00 / 256), (size_t)ne02 };
                    size_t el[3] = { 64, 1, 1 };
                    cl_event eev;
                    CL_CHECK(clEnqueueNDRangeKernel(queue, ek, 3, NULL, eg, el, 0, NULL, &eev));
                    CL_CHECK(clWaitForEvents(1, &eev));
                    CL_CHECK(clReleaseEvent(eev));
                }
            }

            return;
        }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        cl_kernel kernel = backend_ctx->repack.kernel_convert_block_q5_K;
        if (enable_adreno_trans_weight_q5_K(backend_ctx, tensor)) {
            kernel = backend_ctx->repack.kernel_convert_block_q5_K_noshuffle;
        }
#else
        cl_kernel kernel = backend_ctx->repack.kernel_convert_block_q5_K;
#endif

        cl_uchar mask_0F = 0x0F;
        cl_uchar mask_F0 = 0xF0;

        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &data_device));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra->q));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra->qh));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extra->s));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &extra->d));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),   &extra->dm));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_uchar), &mask_0F));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_uchar), &mask_F0));

        size_t global_work_size[] = {(size_t)ggml_nelements(tensor)/ggml_blck_size(tensor->type), 1, 1};
        size_t local_work_size[] = {64, 1, 1};

        cl_event evt;
        CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 3, NULL, global_work_size, local_work_size, 0, NULL, &evt));
        CL_CHECK(clWaitForEvents(1, &evt));
        CL_CHECK(clReleaseEvent(evt));
        CL_CHECK(clReleaseMemObject(data_device));

        extra->size_q  = size_q;
        extra->size_qh = size_qh;
        extra->size_s  = size_s;
        extra->size_d  = size_d;
        extra->size_dm = size_dm;

        tensor->extra = extra;
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        if (enable_adreno_trans_weight_q5_K(backend_ctx, tensor)) {

            int M = tensor->ne[1];
            int K = tensor->ne[0];

            GGML_ASSERT(K % 32 == 0);

            if (use_q5_k_bin_kernels(backend_ctx, tensor)) {
                cl_int err;
                cl_image_format wimg_fmt;
                cl_image_desc   wimg_desc;

                // transpose q as 32-bit words (M-first); qh/d/dm stay in their existing layout
                // (both new ILA kernels read qh via the existing [K/8][M] uchar plane directly).
                GGML_ASSERT(M % 64 == 0);
                transpose_2d_as_32b(backend_ctx, extra->q, extra->q, size_q, K/8, M);

                wimg_fmt = { CL_R, CL_UNSIGNED_INT32 };
                memset(&wimg_desc, 0, sizeof(wimg_desc));
                wimg_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
                wimg_desc.image_width = (size_t)M * K / 8;
                wimg_desc.buffer      = extra->q;
                CL_CHECK((extra->q_img = clCreateImage(context, CL_MEM_READ_ONLY, &wimg_fmt, &wimg_desc, NULL, &err), err));

                // Transpose s as uchar
                transpose_2d_as_8b(backend_ctx, extra->s, extra->s, size_s, K/256*12, M, true, true);
            } else {
                // Transpose q as ushort
                transpose_2d_as_16b(backend_ctx, extra->q, extra->q, size_q, K/4, M);
            }
            transpose_2d_as_8b (backend_ctx, extra->qh, extra->qh, size_qh, K/8,   M);
            transpose_2d_as_16b(backend_ctx, extra->d,  extra->d,  size_d,  K/256, M);
            transpose_2d_as_16b(backend_ctx, extra->dm, extra->dm, size_dm, K/256, M);
        }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS
        return;
    }
    // Q2_K -> feature-major plane split. Three planes, size preserving at
    // 64 + 16 + 4 == 84 == sizeof(block_q2_K).
    if (ggml_cl_q2k_is_split(backend_ctx, tensor)) {
        ggml_tensor_extra_cl * extra_orig = (ggml_tensor_extra_cl *)tensor->extra;
        GGML_ASSERT(extra_orig && "Tensors in OpenCL backend should have been allocated and initialized");

        ggml_backend_opencl_buffer_context * ctx = (ggml_backend_opencl_buffer_context *) buffer->context;
        ggml_tensor_extra_cl_q2_K_ns * extra = ctx->ggml_opencl_alloc_temp_tensor_extra_q2_K_ns();

        const size_t blck  = (size_t)ggml_blck_size(tensor->type);
        const size_t n_blk = ggml_nelements(tensor) / blck;

        const size_t size_qs = n_blk * (blck/4);
        const size_t size_sc = n_blk * (blck/16);
        const size_t size_dm = n_blk * 2 * sizeof(ggml_fp16_t);
        GGML_ASSERT(size_qs + size_sc + size_dm == ggml_nbytes(tensor) && "Incorrect tensor size");

        cl_int err;
        cl_mem data_device = clCreateBuffer(context, CL_MEM_READ_WRITE,
            ggml_nbytes(tensor), NULL, &err);
        CL_CHECK(err);
        CL_CHECK(clEnqueueWriteBuffer(
            queue, data_device, CL_TRUE, 0,
            ggml_nbytes(tensor), data, 0, NULL, NULL));

        cl_buffer_region region;
        region.origin = align_to(extra_orig->offset + tensor->view_offs + offset, backend_ctx->alignment);
        region.size   = size_qs;
        CL_CHECK((extra->qs = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
        auto previous_origin = region.origin;

        region.origin = align_to(previous_origin + size_qs, backend_ctx->alignment);
        region.size   = size_sc;
        CL_CHECK((extra->sc = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
        previous_origin = region.origin;

        region.origin = align_to(previous_origin + size_sc, backend_ctx->alignment);
        region.size   = size_dm;
        CL_CHECK((extra->dm = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        cl_kernel kernel = backend_ctx->repack.kernel_convert_block_q2_k_ns;
        cl_ulong nb_arg  = (cl_ulong)n_blk;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &data_device));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra->qs));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra->sc));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extra->dm));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_ulong), &nb_arg));

        size_t global_work_size[] = { (size_t)CEIL_DIV(n_blk, 64)*64, 1, 1 };
        size_t local_work_size[]  = { 64, 1, 1 };

        cl_event evt;
        CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 3, NULL, global_work_size, local_work_size, 0, NULL, &evt));
        CL_CHECK(clWaitForEvents(1, &evt));
        CL_CHECK(clReleaseEvent(evt));
        CL_CHECK(clReleaseMemObject(data_device));

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        {
            const int M = tensor->ne[1];
            const int K = tensor->ne[0];
            // the d/dmin plane transposes as 32-bit because its element is a half PAIR
            transpose_2d_as_8b (backend_ctx, extra->qs, extra->qs, size_qs, K/4,  M, true, true);
            transpose_2d_as_8b (backend_ctx, extra->sc, extra->sc, size_sc, K/16, M, true, true);
            transpose_2d_as_32b(backend_ctx, extra->dm, extra->dm, size_dm, K/(int)blck, M, true, true);
        }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

        extra->size_qs = size_qs;
        extra->size_sc = size_sc;
        extra->size_dm = size_dm;

        tensor->extra = extra;
        return;
    }

    // Q3_K -> feature-major plane split. Four planes, size preserving at
    // 64 + 32 + 12 + 2 == 110 == sizeof(block_q3_K).
    if (ggml_cl_q3k_is_split(backend_ctx, tensor)) {
        ggml_tensor_extra_cl * extra_orig = (ggml_tensor_extra_cl *)tensor->extra;
        GGML_ASSERT(extra_orig && "Tensors in OpenCL backend should have been allocated and initialized");

        ggml_backend_opencl_buffer_context * ctx = (ggml_backend_opencl_buffer_context *) buffer->context;
        ggml_tensor_extra_cl_q3_K_ns * extra = ctx->ggml_opencl_alloc_temp_tensor_extra_q3_K_ns();

        const size_t blck  = (size_t)ggml_blck_size(tensor->type);
        const size_t n_blk = ggml_nelements(tensor) / blck;

        const size_t size_qs = n_blk * (blck/4);
        const size_t size_hm = n_blk * (blck/8);
        const size_t size_sc = n_blk * 12;
        const size_t size_d  = n_blk * sizeof(ggml_fp16_t);
        GGML_ASSERT(size_qs + size_hm + size_sc + size_d == ggml_nbytes(tensor) && "Incorrect tensor size");

        cl_int err;
        cl_mem data_device = clCreateBuffer(context, CL_MEM_READ_WRITE,
            ggml_nbytes(tensor), NULL, &err);
        CL_CHECK(err);
        CL_CHECK(clEnqueueWriteBuffer(
            queue, data_device, CL_TRUE, 0,
            ggml_nbytes(tensor), data, 0, NULL, NULL));

        cl_buffer_region region;
        region.origin = align_to(extra_orig->offset + tensor->view_offs + offset, backend_ctx->alignment);
        region.size   = size_qs;
        CL_CHECK((extra->qs = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
        auto previous_origin = region.origin;

        region.origin = align_to(previous_origin + size_qs, backend_ctx->alignment);
        region.size   = size_hm;
        CL_CHECK((extra->hm = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
        previous_origin = region.origin;

        region.origin = align_to(previous_origin + size_hm, backend_ctx->alignment);
        region.size   = size_sc;
        CL_CHECK((extra->sc = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
        previous_origin = region.origin;

        region.origin = align_to(previous_origin + size_sc, backend_ctx->alignment);
        region.size   = size_d;
        CL_CHECK((extra->d = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        cl_kernel kernel = backend_ctx->repack.kernel_convert_block_q3_k_ns;
        cl_ulong nb_arg  = (cl_ulong)n_blk;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &data_device));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra->qs));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra->hm));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extra->sc));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &extra->d));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_ulong), &nb_arg));

        size_t global_work_size[] = { (size_t)CEIL_DIV(n_blk, 64)*64, 1, 1 };
        size_t local_work_size[]  = { 64, 1, 1 };

        cl_event evt;
        CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 3, NULL, global_work_size, local_work_size, 0, NULL, &evt));
        CL_CHECK(clWaitForEvents(1, &evt));
        CL_CHECK(clReleaseEvent(evt));
        CL_CHECK(clReleaseMemObject(data_device));

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        {
            const int M = tensor->ne[1];
            const int K = tensor->ne[0];
            // the scale plane transposes as 32-bit: three uints per super-block
            transpose_2d_as_8b (backend_ctx, extra->qs, extra->qs, size_qs, K/4, M, true, true);
            transpose_2d_as_8b (backend_ctx, extra->hm, extra->hm, size_hm, K/8, M, true, true);
            transpose_2d_as_32b(backend_ctx, extra->sc, extra->sc, size_sc, 3*(K/(int)blck), M, true, true);
            transpose_2d_as_16b(backend_ctx, extra->d,  extra->d,  size_d,  K/(int)blck, M, true, true);
        }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

        extra->size_qs = size_qs;
        extra->size_hm = size_hm;
        extra->size_sc = size_sc;
        extra->size_d  = size_d;

        tensor->extra = extra;
        return;
    }

    if (tensor->type == GGML_TYPE_Q6_K) {
        ggml_tensor_extra_cl * extra_orig = (ggml_tensor_extra_cl *)tensor->extra;
        GGML_ASSERT(extra_orig && "Tesnors in OpenCL backend should have been allocated and initialized");

        // Allocate the new extra and create aliases from the original.
        ggml_backend_opencl_buffer_context * ctx = (ggml_backend_opencl_buffer_context *) buffer->context;
        ggml_tensor_extra_cl_q6_K * extra = ctx->ggml_opencl_alloc_temp_tensor_extra_q6_K();

        size_t size_ql = ggml_nelements(tensor)/ggml_blck_size(tensor->type)*ggml_blck_size(tensor->type)/2;
        size_t size_qh = ggml_nelements(tensor)/ggml_blck_size(tensor->type)*ggml_blck_size(tensor->type)/4;
        size_t size_s  = ggml_nelements(tensor)/ggml_blck_size(tensor->type)*ggml_blck_size(tensor->type)/16;
        size_t size_d  = ggml_nelements(tensor)/ggml_blck_size(tensor->type)*sizeof(ggml_fp16_t);
        GGML_ASSERT(size_ql + size_qh + size_s + size_d == ggml_nbytes(tensor) &&
            "Incorrect tensor size");

        cl_int err;
        cl_mem data_device = ggml_cl_create_temp_upload_buffer(context, queue, ggml_nbytes(tensor), data, tensor->name);
        GGML_ASSERT(data_device != NULL && "q6_K set_tensor: temp upload buffer alloc failed");

        cl_buffer_region region;

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        // Adreno MoE Q6_K kernel needs special transposed layout
        if (use_adreno_moe_kernels(backend_ctx, tensor)) {
            size_t moe_size_ql = (size_t)(ggml_nelements(tensor) / 8) * sizeof(uint32_t);  // 4 bits per element
            size_t moe_size_qh = (size_t)(ggml_nelements(tensor) / 16) * sizeof(uint32_t); // 2 bits per element
            size_t moe_size_s  = size_s;
            size_t moe_size_d  = size_d;

            // Subbuffer for ql
            region.origin = align_to(extra_orig->offset + tensor->view_offs + offset, backend_ctx->alignment);
            region.size = moe_size_ql;
            CL_CHECK((extra->ql = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
            auto previous_origin = region.origin;

            // Subbuffer for qh
            region.origin = align_to(previous_origin + moe_size_ql, backend_ctx->alignment);
            region.size = moe_size_qh;
            CL_CHECK((extra->qh = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
            previous_origin = region.origin;

            // Subbuffer for scales
            region.origin = align_to(previous_origin + moe_size_qh, backend_ctx->alignment);
            region.size = moe_size_s;
            CL_CHECK((extra->s = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
            previous_origin = region.origin;

            // Subbuffer for d
            region.origin = align_to(previous_origin + moe_size_s, backend_ctx->alignment);
            region.size = moe_size_d;
            CL_CHECK((extra->d = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            cl_kernel kernel = backend_ctx->repack.kernel_convert_block_q6_k_trans4_ns;

            cl_uchar mask_0F = 0x0F;
            cl_uchar mask_F0 = 0xF0;

            int ne00 = tensor->ne[0];
            int ne01 = tensor->ne[1];
            int ne02 = tensor->ne[2];

            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &data_device));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &extra->ql));
            CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &extra->qh));
            CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem), &extra->d));
            CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem), &extra->s));
            CL_CHECK(clSetKernelArg(kernel, 5, sizeof(int), &ne00));
            CL_CHECK(clSetKernelArg(kernel, 6, sizeof(int), &ne01));
            CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_uchar), &mask_0F));
            CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_uchar), &mask_F0));

            size_t global_work_size[] = {static_cast<size_t>(((ne01 + 63) / 64) * 64), static_cast<size_t>(ne00 / 256), static_cast<size_t>(ne02)};
            size_t local_work_size[] = {64, 1, 1};

            cl_event evt;
            CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 3, NULL, global_work_size, local_work_size, 0, NULL, &evt));
            CL_CHECK(clWaitForEvents(1, &evt));
            CL_CHECK(clReleaseEvent(evt));
            CL_CHECK(clReleaseMemObject(data_device));

            // Create image for ql
            cl_image_format img_format_ql = {CL_R, CL_UNSIGNED_INT32};
            cl_image_desc img_desc_ql = {
                CL_MEM_OBJECT_IMAGE1D_BUFFER,
                static_cast<size_t>(ggml_nelements(tensor) / 8),
                0, 0, 0, 0, 0, 0, 0,
                { extra->ql }
            };
            extra->ql_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_format_ql, &img_desc_ql, NULL, &err);
            tensor->extra = extra;

            return;
        }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

        // Subbuffer for ql
        region.origin = align_to(extra_orig->offset + tensor->view_offs + offset, backend_ctx->alignment);
        region.size = size_ql;
        CL_CHECK((extra->ql = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
        auto previous_origin = region.origin;

        // Subbuffer for qh
        region.origin = align_to(previous_origin + size_ql, backend_ctx->alignment);
        region.size = size_qh;
        CL_CHECK((extra->qh = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
        previous_origin = region.origin;

        // Subbuffer for scales
        region.origin = align_to(previous_origin + size_qh, backend_ctx->alignment);
        region.size = size_s;
        CL_CHECK((extra->s = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
        previous_origin = region.origin;

        // Create subbuffer for d.
        region.origin = align_to(previous_origin + size_s, backend_ctx->alignment);
        region.size = size_d;
        CL_CHECK((extra->d = clCreateSubBuffer(extra_orig->data_device, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
        previous_origin = region.origin;

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        // Tiled-wide convert for the long-vocab lm_head/embed (opt-in). The embed
        // /output q6_K weight (e.g. token_embd.weight, ne1=vocab) is NOT matched by
        // use_adreno_moe_kernels, so it lands here in the general branch. Produce
        // the final 64-row-tiled canonical layout directly into ql/qh/s/d (buffer
        // sizes already match), read back by kernel_gemv_noshuffle_q6_K_f32_tiled.
        // Bypasses the plain-SOA convert + per-array transpose below.
        if (use_q6k_tiled(backend_ctx, tensor)) {
            cl_kernel kernel = backend_ctx->repack.kernel_convert_block_q6_k_tiled_ns;

            int ne00 = tensor->ne[0];
            int ne01 = tensor->ne[1];
            int ne02 = tensor->ne[2];

            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &data_device));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &extra->ql));
            CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &extra->qh));
            CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem), &extra->d));
            CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem), &extra->s));
            CL_CHECK(clSetKernelArg(kernel, 5, sizeof(int), &ne00));
            CL_CHECK(clSetKernelArg(kernel, 6, sizeof(int), &ne01));

            size_t global_work_size[] = {static_cast<size_t>(((ne01 + 63) / 64) * 64), static_cast<size_t>(ne00 / 256), static_cast<size_t>(ne02)};
            size_t local_work_size[] = {64, 1, 1};

            cl_event evt;
            CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 3, NULL, global_work_size, local_work_size, 0, NULL, &evt));
            CL_CHECK(clWaitForEvents(1, &evt));
            CL_CHECK(clReleaseEvent(evt));
            CL_CHECK(clReleaseMemObject(data_device));

            extra->size_ql = size_ql;
            extra->size_qh = size_qh;
            extra->size_s  = size_s;
            extra->size_d  = size_d;
            tensor->extra  = extra;
            return;
        }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

        // Flatten the weights
        cl_kernel kernel;
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        kernel = backend_ctx->repack.kernel_convert_block_q6_K;
        if (use_adreno_kernels(backend_ctx, tensor) && !use_flat_gemv_for_large_m_q6_K(backend_ctx, tensor)) {
            kernel = backend_ctx->repack.kernel_convert_block_q6_K_noshuffle;
        }
#else
        kernel = backend_ctx->repack.kernel_convert_block_q6_K;
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

        cl_uchar mask = 0xff;
        cl_ulong n_blk = ggml_nelements(tensor)/ggml_blck_size(tensor->type);
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &data_device));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra->ql));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra->qh));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extra->s));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &extra->d));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_uchar), &mask));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_ulong), &n_blk));

        size_t global_work_size[] = {(size_t)CEIL_DIV(n_blk, 64)*64, 1, 1};
        size_t local_work_size[] = {64, 1, 1};

        cl_event evt;
        CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 3, NULL, global_work_size, local_work_size, 0, NULL, &evt));
        CL_CHECK(clWaitForEvents(1, &evt));
        CL_CHECK(clReleaseEvent(evt));
        CL_CHECK(clReleaseMemObject(data_device));

        extra->size_ql = size_ql;
        extra->size_qh = size_qh;
        extra->size_s  = size_s;
        extra->size_d  = size_d;

        tensor->extra  = extra;

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        if (use_adreno_kernels(backend_ctx, tensor) && !use_flat_gemv_for_large_m_q6_K(backend_ctx, tensor)) {
            cl_int M = tensor->ne[1];   // ne01
            cl_int K = tensor->ne[0];   // ne00

            if (use_q6_k_bin_kernels(backend_ctx, tensor)) {
                GGML_ASSERT(K % 256 == 0);
                GGML_ASSERT(M % 64 == 0);

                transpose_2d_as_32b(backend_ctx, extra->ql, extra->ql, size_ql, K/8,  M);
                transpose_2d_as_32b(backend_ctx, extra->qh, extra->qh, size_qh, K/16, M);

                cl_image_format wimg_fmt = { CL_R, CL_UNSIGNED_INT32 };
                cl_image_desc   wimg_desc;
                memset(&wimg_desc, 0, sizeof(wimg_desc));
                wimg_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
                wimg_desc.image_width = static_cast<size_t>(ggml_nelements(tensor) / 8);
                wimg_desc.buffer      = extra->ql;
                CL_CHECK((extra->ql_img = clCreateImage(context, CL_MEM_READ_ONLY, &wimg_fmt, &wimg_desc, NULL, &err), err));

                memset(&wimg_desc, 0, sizeof(wimg_desc));
                wimg_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
                wimg_desc.image_width = static_cast<size_t>(ggml_nelements(tensor) / 16);
                wimg_desc.buffer      = extra->qh;
                CL_CHECK((extra->qh_img = clCreateImage(context, CL_MEM_READ_ONLY, &wimg_fmt, &wimg_desc, NULL, &err), err));
            } else {
                // Transpose ql as ushort
                transpose_2d_as_16b(backend_ctx,
                    extra->ql, extra->ql, size_ql, K/4, M);

                // Transpose qh as uchar
                transpose_2d_as_8b(backend_ctx,
                    extra->qh, extra->qh, size_qh, K/4, M);

                // Transpose s as ushort
                transpose_2d_as_16b(backend_ctx,
                    extra->s, extra->s, size_s, K/16/2, M);
            }
            // Transpose d as ushort
            transpose_2d_as_16b(backend_ctx,
                extra->d, extra->d, size_d, K/256, M);
        }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS
        return;
    }
#endif // GGML_OPENCL_SOA_Q

    // convert bf16 to f16 and store as f16 in device buffer
    if (tensor->type == GGML_TYPE_BF16) {
        GGML_ASSERT(offset % sizeof(ggml_fp16_t) == 0 && size % sizeof(ggml_fp16_t) == 0
            && "Offset and size must be multiples of 2 for bf16 tensors");

        ggml_tensor_extra_cl * extra = (ggml_tensor_extra_cl *) tensor->extra;
        GGML_ASSERT(extra);

        cl_ulong n_elements = size / sizeof(ggml_fp16_t);
        cl_ulong off_dst = (extra->offset + tensor->view_offs + offset) / sizeof(ggml_fp16_t);

        cl_int err;
        cl_mem data_device = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
            size, const_cast<void *>(data), &err);
        CL_CHECK(err);

        cl_kernel kernel = backend_ctx->repack.kernel_convert_bf16_to_f16;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &data_device));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &extra->data_device));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_ulong), &off_dst));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_ulong), &n_elements));

        size_t global_work_size[] = { (size_t)CEIL_DIV(n_elements, 64)*64, 1, 1 };
        size_t local_work_size[] = { 64, 1, 1 };

        cl_event evt;
        CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 3, NULL, global_work_size, local_work_size, 0, NULL, &evt));
        CL_CHECK(clWaitForEvents(1, &evt));
        CL_CHECK(clReleaseMemObject(data_device));
        CL_CHECK(clReleaseEvent(evt));

        return;
    }

    ggml_tensor_extra_cl * extra = (ggml_tensor_extra_cl *) tensor->extra;
    GGML_ASSERT(extra);

    if (ggml_cl_use_staging(dev_ctx, buffer, size)) {
        auto & queued = backend_ctx->queued_data;
        const size_t pos = GGML_PAD(queued.size(), 64);
        queued.resize(pos + size);
        memcpy(queued.data() + pos, data, size);
        CL_CHECK(clRetainMemObject(extra->data_device));
        backend_ctx->queued_writes.push_back({ extra->data_device, extra->offset + tensor->view_offs + offset, pos, size });
        if (queued.size() >= 1024*1024) {
            ggml_cl_flush_writes(backend_ctx);
        }
        return;
    }
    ggml_cl_flush_writes(backend_ctx);

    // a view reuses its parent's extra, whose offset does not include view_offs
    CL_CHECK(clEnqueueWriteBuffer(
        queue, extra->data_device, CL_TRUE, extra->offset + tensor->view_offs + offset,
        size, data, 0, NULL, NULL));
    // Adreno 850 and X2: keep an f16 copy of whole 2-D f32 weights for the decode GEMV,
    // which is memory bound and reads half the bytes from it (gemma-4 E4B/E2B per-layer
    // inp_gate/proj). GGML_OPENCL_F32W_F16=0/1 forces either way.
    {
        static const int f32w_f16_env = []{ const char * e = getenv("GGML_OPENCL_F32W_F16"); return (e && e[0]) ? atoi(e) : -1; }();
        const bool on = f32w_f16_env >= 0 ? f32w_f16_env != 0 :
                        (backend_ctx->adreno_850 || backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E);
        if (on && tensor->type == GGML_TYPE_F32 && tensor->view_src == nullptr && offset == 0 &&
            size == ggml_nbytes(tensor) && ggml_n_dims(tensor) == 2 && ggml_is_contiguous(tensor) &&
            tensor->ne[0] % 8 == 0 && tensor->ne[1] >= 64 &&
            ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            const size_t n = (size_t) ggml_nelements(tensor);
            std::vector<ggml_fp16_t> h16(n);
            ggml_fp32_to_fp16_row((const float *) data, h16.data(), (int64_t) n);
            cl_int err;
            cl_mem sh = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, n * sizeof(ggml_fp16_t), h16.data(), &err);
            CL_CHECK(err);
            if (extra->f16_shadow) { CL_CHECK(clReleaseMemObject(extra->f16_shadow)); }
            extra->f16_shadow = sh;
        }
    }

    GGML_UNUSED(buffer);
}
