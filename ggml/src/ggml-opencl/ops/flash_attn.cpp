#include "../cl-common.h"
#include "../ops.h"

#include <climits>

struct ggml_cl_flash_attn_temp_buffer {
    cl_mem data = nullptr;

    ~ggml_cl_flash_attn_temp_buffer() {
        if (data != nullptr) {
            CL_CHECK(clReleaseMemObject(data));
            data = nullptr;
        }
    }
};

void ggml_cl_load_kernels_flash_attn(ggml_backend_opencl_context * backend_ctx) {
    cl_int err;
    const std::string & compile_opts = backend_ctx->kernel_compile_opts;
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    // Adreno xmem SDPA.
    //
    // The path itself is opt-in (GGML_OPENCL_XMEM_SDPA, checked in ggml_cl_flash_attn),
    // but the program was built and its twelve kernels created on every Adreno context
    // regardless. Those kernel objects keep the program resident for the life of the
    // context, so a default-off path charged every model its device-side footprint and
    // its compile time. Build it only when the path can actually run; the runtime gate
    // already declines when .compiled is false.
    const char * xmem_sdpa_preload = getenv("GGML_OPENCL_XMEM_SDPA");
    const bool xmem_sdpa_wanted = xmem_sdpa_preload != nullptr && xmem_sdpa_preload[0] != '0';
    if (xmem_sdpa_wanted && backend_ctx->gpu_family == GPU_FAMILY::ADRENO) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "sdpa_xmem_f32_f16_os8.cl.h"
        };
#else
        const std::string kernel_src = read_file("sdpa_xmem_f32_f16_os8.cl");
#endif
        cl_program program = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        auto & xmem_attn = backend_ctx->adreno_xmem_attn;
        CL_CHECK((xmem_attn.kernel_q_f32_to_img_scaled =
            clCreateKernel(program, "adreno_xmem_attn_q_f32_to_img_scaled", &err), err));
        CL_CHECK((xmem_attn.kernel_kv_f32_to_img_gqa =
            clCreateKernel(program, "adreno_xmem_attn_kv_f32_to_img_gqa", &err), err));
        CL_CHECK((xmem_attn.kernel_kv_f16_to_img_gqa =
            clCreateKernel(program, "adreno_xmem_attn_kv_f16_to_img_gqa", &err), err));
        CL_CHECK((xmem_attn.kernel_img_to_f32 =
            clCreateKernel(program, "adreno_xmem_attn_img_to_f32", &err), err));
        CL_CHECK((xmem_attn.kernel_k_gather =
            clCreateKernel(program, "adreno_xmem_attn_k_gather", &err), err));
        CL_CHECK((xmem_attn.kernel_pack_k =
            clCreateKernel(program, "adreno_xmem_attn_pack_k", &err), err));
        CL_CHECK((xmem_attn.kernel_qk_gemm =
            clCreateKernel(program, "adreno_xmem_attn_qk_gemm", &err), err));
        CL_CHECK((xmem_attn.kernel_softmax_reduce_basic =
            clCreateKernel(program, "adreno_xmem_attn_softmax_reduce_basic", &err), err));
        CL_CHECK((xmem_attn.kernel_softmax_apply_basic =
            clCreateKernel(program, "adreno_xmem_attn_softmax_apply_basic", &err), err));
        CL_CHECK((xmem_attn.kernel_mask_scores =
            clCreateKernel(program, "adreno_xmem_attn_mask_scores", &err), err));
        CL_CHECK((xmem_attn.kernel_pack_v =
            clCreateKernel(program, "adreno_xmem_attn_pack_v", &err), err));
        CL_CHECK((xmem_attn.kernel_pv_gemm =
            clCreateKernel(program, "adreno_xmem_attn_pv_gemm", &err), err));
        CL_CHECK(clReleaseProgram(program));
        xmem_attn.compiled = true;
        GGML_LOG_CONT(".");
    }

    // repack
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "flash_attn_repack.cl.h"
        };
#else
        const std::string kernel_src = read_file("flash_attn_repack.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->fa.kernel_repack_q_for_wmm = clCreateKernel(prog, "kernel_repack_q_for_wmm", &err), err));
        CL_CHECK((backend_ctx->fa.kernel_repack_k_for_wmm = clCreateKernel(prog, "kernel_repack_k_for_wmm", &err), err));
        CL_CHECK((backend_ctx->fa.kernel_repack_v_for_wmm = clCreateKernel(prog, "kernel_repack_v_for_wmm", &err), err));
        CL_CHECK((backend_ctx->fa.kernel_repack_mask_for_wmm = clCreateKernel(prog, "kernel_repack_mask_for_wmm", &err), err));
        CL_CHECK((backend_ctx->fa.kernel_repack_k_for_wmm_f32 = clCreateKernel(prog, "kernel_repack_k_for_wmm_f32", &err), err));
        CL_CHECK((backend_ctx->fa.kernel_repack_v_for_wmm_f32 = clCreateKernel(prog, "kernel_repack_v_for_wmm_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // kernel_flash_attn_f32_f16_bin
    {
        auto opencl_c_std =
            std::string("CL") + std::to_string(backend_ctx->opencl_c_version.major) + "." + std::to_string(backend_ctx->opencl_c_version.minor);
        std::string bin_compile_opts = std::string("-cl-std=") + opencl_c_std +
                " -cl-mad-enable "
                " -cl-fast-relaxed-math";

        size_t bin_size = 0;
        backend_ctx->fa.kernel_flash_attn_f32_f16_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("flash_attn_f32_f16_wmm", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, bin_compile_opts, bin_size);

                CL_CHECK((backend_ctx->fa.kernel_flash_attn_f32_f16_bin = clCreateKernel(prog, "flash_attn_f32_f16", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS
    GGML_UNUSED(backend_ctx);
    GGML_UNUSED(err);
    GGML_UNUSED(compile_opts);

    // mul_mm_q8_kq
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_q8_kq.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_q8_kq.cl");
#endif
        auto env_pow2 = [](const char * name, int def, int lo, int hi) {
            const char * e = getenv(name);
            const int v = (e && e[0]) ? atoi(e) : def;
            return (v >= lo && v <= hi && (v & (v - 1)) == 0) ? v : def;
        };
        backend_ctx->fa_kq_tn = env_pow2("GGML_OPENCL_FA_KQ_TN", 32, 8, 64);
        backend_ctx->fa_kq_mb = env_pow2("GGML_OPENCL_FA_KQ_MB", 8, 1, 64);
        const std::string kq_opts = compile_opts + " -DKQ_TN=" + std::to_string(backend_ctx->fa_kq_tn) +
            " -DKQ_MB=" + std::to_string(backend_ctx->fa_kq_mb);
        // Non-fatal for the same reason as mul_mm_q8_kqv above.
        backend_ctx->program_mul_mm_q8_kq = !backend_ctx->has_integer_dot_product ? nullptr :
            build_program_from_source_ex_cached(
                backend_ctx, kernel_src.c_str(), kq_opts, /*fatal=*/false, "mul_mm_q8_kq");
        if (backend_ctx->program_mul_mm_q8_kq != nullptr) {
            CL_CHECK((backend_ctx->fa.kernel_mul_mm_q8_kq    = clCreateKernel(backend_ctx->program_mul_mm_q8_kq, "kernel_mul_mm_q8_kq", &err), err));
            if (backend_ctx->fa_kq_tn == 32) {
                CL_CHECK((backend_ctx->fa.kernel_mul_mm_q8_kq_p8 = clCreateKernel(backend_ctx->program_mul_mm_q8_kq, "kernel_mul_mm_q8_kq_p8", &err), err));
            }
            CL_CHECK((backend_ctx->fa.kernel_fa_q8_rows_f16  = clCreateKernel(backend_ctx->program_mul_mm_q8_kq, "kernel_fa_q8_rows_f16", &err), err));
            CL_CHECK((backend_ctx->fa.kernel_fa_q8_rows_f32  = clCreateKernel(backend_ctx->program_mul_mm_q8_kq, "kernel_fa_q8_rows_f32", &err), err));
            CL_CHECK((backend_ctx->fa.kernel_fa_q8_rows_q8_0 = clCreateKernel(backend_ctx->program_mul_mm_q8_kq, "kernel_fa_q8_rows_q8_0", &err), err));
        }
        GGML_LOG_CONT(".");
    }
}

bool use_fa_bin_kernels_prefill(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v,
                                       const ggml_tensor * sinks) {
    if (backend_ctx->fa.kernel_flash_attn_f32_f16_bin == nullptr) {
        return false;
    }
    // GGML_OPENCL_FA_BIN=0 keeps prefill attention on this backend's own paths.
    static const bool disabled = ggml_cl_env_flag_zero("GGML_OPENCL_FA_BIN");
    if (disabled) {
        return false;
    }

    const bool is_mixed = q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16;
    const bool is_q8_0 = q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_Q8_0 && v->type == GGML_TYPE_Q8_0;

    const int n_q = q->ne[1];
    const int dk = q->ne[0];
    const int dv = v->ne[0];

    // q8_0 KV with attention sinks at head size <= 64 (gpt-oss) goes to the decomposed int8 path
    // instead: KL against CPU logits on in-distribution chat text, X2-90, 24.5k tokens, this
    // path 93.39% top-1 / mean KLD 0.067 / 99% KLD 1.42 against 93.16% / 0.054 / 1.07 decomposed
    // (f16 KV 94.60% / 0.042 / 0.86), and pp4096 779 -> 836 t/s.
    // GGML_OPENCL_FA_BIN_Q8_SINKS=1 keeps it here.
    static const bool q8_sinks_keep = ggml_cl_env_flag("GGML_OPENCL_FA_BIN_Q8_SINKS");
    if (is_q8_0 && sinks != nullptr && dk <= 64 && !q8_sinks_keep) {
        return false;
    }
    // The same shapes with an f16 cache go to this backend's fused tile, which skips KV tiles the
    // mask hides entirely; this kernel computes every tile. gpt-oss alternates full layers with
    // 128-token sliding-window layers, and the window layers are almost entirely masked: at
    // -ub 1024 the window-layer attention falls 384 -> 208 ms per pp2048 off this kernel.
    // gpt-oss-20B f16 KV, X2-90, -ub 1024: pp2048 +3.1%, pp4096 +4.0%, pp4096 @ d16384 +2.3%;
    // -ub 2048: pp2048 +21%. GGML_OPENCL_FA_BIN_SINKS=1 keeps it here.
    // Short calls stay here: a single 512x512 call has its window layers only ~75% masked, too
    // little for the skip to pay for the fused tile's lower per-tile throughput (pp512 -2% off
    // this kernel). GGML_OPENCL_FA_BIN_SINKS_MIN_NKV sets the KV length from which the fused
    // tile takes over.
    static const bool sinks_keep = ggml_cl_env_flag("GGML_OPENCL_FA_BIN_SINKS") &&
                                   !ggml_cl_env_flag_zero("GGML_OPENCL_FA_BIN_SINKS");
    static const int sinks_min_nkv = []{
        const char * e = getenv("GGML_OPENCL_FA_BIN_SINKS_MIN_NKV");
        return (e && e[0]) ? atoi(e) : 1024;
    }();
    if (is_mixed && sinks != nullptr && dk <= 64 && !sinks_keep && k->ne[1] >= sinks_min_nkv) {
        return false;
    }

    // do not choose bin FA kernels to avoid repacking the KV cache for small
    // verify batches on X2
    if (backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E && is_mixed &&
        (dk == 256 || dk == 512) && n_q <= 4) {
        return false;
    }

    constexpr bool prefill_only = true;

    // The repacked Q/K/V are 3D images: Q {n_q, n_batch*n_head, dk/4}, K {dk, n_kv/4, n_batch*n_head_kv},
    // V {n_kv, dv/4, n_batch*n_head_kv}. Past the device's 3D image limits clCreateImage fails and the
    // call asserts (X2-90: V is n_kv wide, so any prefill past ~16k tokens of context), so decline those shapes.
    const size_t n_kv   = (size_t) k->ne[1];
    const size_t n_bh   = (size_t) q->ne[3] * (size_t) q->ne[2];
    const size_t n_bhkv = (size_t) q->ne[3] * (size_t) k->ne[2];
    if ((size_t) n_q > backend_ctx->image3d_max_width || n_bh > backend_ctx->image3d_max_height ||
        (size_t) dk / 4 > backend_ctx->image3d_max_depth ||
        (size_t) dk > backend_ctx->image3d_max_width || (n_kv + 3) / 4 > backend_ctx->image3d_max_height ||
        n_kv > backend_ctx->image3d_max_width || (size_t) dv / 4 > backend_ctx->image3d_max_height ||
        n_bhkv > backend_ctx->image3d_max_depth) {
        return false;
    }

    // q8_0 K/V at DK=512 comes out wrong here whenever V holds different values from K
    // (FLASH_ATTN_EXT hsk=512 q8_0, every n_q > 1 tested; f16 K/V at DK=512 is correct), so
    // leave that shape to the decomposed path (ggml_cl_fa_q8_dk512_prefill_ok).
    if (is_q8_0 && dk == 512) {
        return false;
    }

    return (backend_ctx->gpu_family == GPU_FAMILY::ADRENO &&
            (is_mixed || is_q8_0) && (dk == dv)
            && (dk == 64 || dk == 128 || dk == 256 || dk == 512)
            && (!prefill_only || n_q != 1));
}

// FA per-(dk,dv) tile tuning table + GGML_OPENCL_FA_TUNE override parsing.
#include "../fa_tune.h"

// FA variant key for the per-(dk,dv,variant) lazy compile cache.
// Kernel built on first dispatch to reduce kernel loading time.
// NB - a warmup run is recommended to get all necessary FA variants compiled
// before actual runs.
enum ggml_opencl_fa_variant {
    FA_VARIANT_PRE      = 0,  // prepass kernels (kv_pad, mask_pad, blk)
    FA_VARIANT_F16      = 1,
    FA_VARIANT_F32      = 2,
    FA_VARIANT_F32_F16  = 3,
    FA_VARIANT_Q8_0     = 4,
    FA_VARIANT_Q4_0     = 5,
    FA_VARIANT_F32_F16_SPLIT = 6,
    FA_VARIANT_Q8_0_SPLIT    = 7,
    FA_VARIANT_Q4_0_SPLIT    = 8,
};

static std::string ggml_opencl_fa_kernel_src(ggml_opencl_fa_variant v) {
#ifdef GGML_OPENCL_EMBED_KERNELS
    switch (v) {
        case FA_VARIANT_F16:
            return std::string{
                #include "flash_attn_f16.cl.h"
            };
        case FA_VARIANT_F32:
            return std::string{
                #include "flash_attn_f32.cl.h"
            };
        case FA_VARIANT_F32_F16:
        case FA_VARIANT_F32_F16_SPLIT:
            return std::string{
                #include "flash_attn_f32_f16.cl.h"
            };
        case FA_VARIANT_PRE:
            return std::string{
                #include "flash_attn_pre_f16.cl.h"
            };
        case FA_VARIANT_Q8_0:
        case FA_VARIANT_Q8_0_SPLIT:
            return std::string{
                #include "flash_attn_f32_q8_0.cl.h"
            };
        case FA_VARIANT_Q4_0:
        case FA_VARIANT_Q4_0_SPLIT:
            return std::string{
                #include "flash_attn_f32_q4_0.cl.h"
            };
    }
    return {};
#else
    switch (v) {
        case FA_VARIANT_F16:           return read_file("flash_attn_f16.cl");
        case FA_VARIANT_F32:           return read_file("flash_attn_f32.cl");
        case FA_VARIANT_F32_F16:
        case FA_VARIANT_F32_F16_SPLIT: return read_file("flash_attn_f32_f16.cl");
        case FA_VARIANT_PRE:           return read_file("flash_attn_pre_f16.cl");
        case FA_VARIANT_Q8_0:
        case FA_VARIANT_Q8_0_SPLIT:    return read_file("flash_attn_f32_q8_0.cl");
        case FA_VARIANT_Q4_0:
        case FA_VARIANT_Q4_0_SPLIT:    return read_file("flash_attn_f32_q4_0.cl");
    }
    return {};
#endif
}

// Whether flash attention may use subgroup shuffles (the cluster-parallel c8/c16/c32 decode
// kernels and the shuffle split-tile paths). A7X with E031 older than E031.41 (seen on
// E031.38.11.14) gives wrong results with c8, so leave every shuffle variant out there.
static bool ggml_opencl_fa_shuffle_ok(const ggml_backend_opencl_context * backend_ctx) {
    const auto & ver = backend_ctx->adreno_cl_compiler_version;
    const bool a7x_old_e031 = backend_ctx->adreno_gen == ADRENO_GPU_GEN::A7X &&
                              ver.type == ADRENO_CL_COMPILER_TYPE::E031 &&
                              !ver.newer_than_or_same(ADRENO_CL_COMPILER_TYPE::E031, 41, 0, 0);
    return backend_ctx->has_subgroup_shuffle && !a7x_old_e031;
}

// Whether the indexed sub_group_shuffle (KHR only; cl_qcom_subgroup_shuffle has no indexed form)
// compiles. The A7X compiler without cl_khr_subgroup_shuffle rejects it as an implicit declaration.
static bool ggml_opencl_fa_indexed_shuffle_ok(const ggml_backend_opencl_context * backend_ctx) {
    return backend_ctx->has_khr_subgroup_shuffle || backend_ctx->adreno_gen != ADRENO_GPU_GEN::A7X;
}

// Whether to build the lmem prefill tile for a head size. Faster than the tile on the 840,
// and at head size 128 on the Adreno 642L, 650 and 740; not faster at head size 64 on those,
// on the 619, and on X1E past 512 KV rows.
static bool ggml_opencl_fa_use_tile_lmem(const ggml_backend_opencl_context * backend_ctx, int dk) {
    if (backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X) {
        return true;
    }
    if (dk <= 64) {
        return false;
    }
    if (backend_ctx->adreno_gen == ADRENO_GPU_GEN::A7X) {
        return true;
    }
    if (backend_ctx->adreno_gen != ADRENO_GPU_GEN::A6X) {
        return false;
    }
    // A6x except the 61x / 62x. Some drivers have the model in the version string only
    char ver[256] = {0};
    clGetDeviceInfo(backend_ctx->device, CL_DEVICE_VERSION, sizeof(ver) - 1, ver, NULL);
    const std::string dev = backend_ctx->device_name + " " + ver;
    return dev.find("Adreno(TM) 61") == std::string::npos &&
           dev.find("Adreno(TM) 62") == std::string::npos;
}

// Whether the f32_f16 kernels are built one per program. The E17 compiler keeps its own
// decode / prefill split.
static bool ggml_opencl_fa_split_programs(const ggml_backend_opencl_context * backend_ctx) {
    return backend_ctx->split_kernel_programs && !adreno_art_compiler_quirks(backend_ctx);
}

static std::string ggml_opencl_fa_compile_opts(ggml_backend_opencl_context * backend_ctx,
                                                const ggml_opencl_fa_dim * cfg,
                                                ggml_opencl_fa_variant variant) {
    std::string opts = backend_ctx->kernel_compile_opts +
        " -D DK=" + std::to_string(cfg->dk) +
        " -D DV=" + std::to_string(cfg->dv) +
        " -D BLOCK_M=" + std::to_string(cfg->bm) +
        " -D BLOCK_N=" + std::to_string(cfg->bn);

    // q1-family kernels stripe the dot/o_acc over an FA_SG-wide subgroup and
    // reduce across it; the width must match the hardware subgroup. Adreno uses
    // the .cl default (64); Intel's subgroup is 32, so override + pin it there.
    if (backend_ctx->gpu_family == INTEL) {
        opts += " -D FA_SG=32";
    }

    const bool is_split = variant == FA_VARIANT_F32_F16_SPLIT ||
                          variant == FA_VARIANT_Q8_0_SPLIT    ||
                          variant == FA_VARIANT_Q4_0_SPLIT;
    if (is_split) {
        opts += " -D N_SPLIT=" + std::to_string(cfg->n_split);
    }
    // Shuffle define for the split tile paths AND the cluster-parallel decode
    // kernel (q1_vec_mq_split_c8) in the plain F32_F16 program. Without it the
    // c8 kernel is compiled out (HAS_SUBGROUP_SHUFFLE guard) and dispatch
    // falls back to the baseline mq_split.
    // the compilers that need one program per kernel also get the partial shuffle reductions wrong
    if ((is_split || variant == FA_VARIANT_F32_F16) && ggml_opencl_fa_shuffle_ok(backend_ctx) &&
        !ggml_opencl_fa_split_programs(backend_ctx)) {
        opts += backend_ctx->has_qcom_subgroup_shuffle
            ? " -D cl_qcom_subgroup_shuffle=1"
            : " -D cl_khr_subgroup_shuffle=1";
    }
    // X1E drops the explicit sub-group pin on the c8 kernels: the X1 compiler
    // routes the fp16-heavy kernel to a slow fallback variant WITH the pin
    // (-20/-23% tg) and is correct without it (the 64*NSG launch geometry
    // already yields sg=64 there); removing it flips X1 to +17/+56%
    // (hp-hamoa, 2026-07-04). X2 KEEPS the pin — its driver picks a 128-wide
    // wave without it and miscompiles full-subgroup reduces.
    if (backend_ctx->adreno_gen == ADRENO_GPU_GEN::X1E) {
        opts += " -D FA_C8_NO_SG_PIN";
    }
    // Opt-in: store register-resident Q in half to free registers and lift
    // resident-wave count on the memory/occupancy-bound small-head-dim prefill
    // FA (e.g. DK=DV=64 non-causal ViT attention). Byte-identical when unset.
    static const bool q_half = []{
        const char * e = std::getenv("GGML_OPENCL_FA_Q_HALF");
        return e && e[0] && e[0] != '0';
    }();
    if (q_half) {
        opts += " -D FA_Q_HALF";
    }
    // Companion register lever: store the online output accumulator o_acc in half
    // (the tile kernel's largest per-thread register user). Opt-in.
    static const bool o_half = []{
        const char * e = std::getenv("GGML_OPENCL_FA_O_HALF");
        return e && e[0] && e[0] != '0';
    }();
    if (o_half) {
        opts += " -D FA_O_HALF";
    }
    // WRONG MATH, diagnostic only: see FA_PROBE_* in flash_attn_f32_q8_0.cl. Note the
    // non-empty test -- a bare getenv() presence check treats VAR="" as SET, and a shell
    // that "clears" a flag by assigning an empty string then silently leaves it on.
    if (ggml_cl_env_flag("GGML_OPENCL_FA_PROBE_NO_LDS")) {
        opts += " -D FA_PROBE_NO_LDS";
    }
    if (ggml_cl_env_flag("GGML_OPENCL_FA_PROBE_NO_QK")) {
        opts += " -D FA_PROBE_NO_QK";
    }
    if (ggml_cl_env_flag("GGML_OPENCL_FA16_PROBE_NO_LDS")) {
        opts += " -D FA16_PROBE_NO_LDS";
    }
    // Transposed K tile in local memory: the KV rows the QK loop walks together become
    // adjacent, so a group of them is ONE 128-bit local read instead of several narrow
    // ones. The QK loop is LDS-read-issue-bound (a wrong-math probe that kept every FMA/dp4a
    // but removed the LDS reads ran the kernel ~40% faster), so this is worth up to +26% on
    // fa=1 prefill. Output is bit-identical -- only the layout moves.
    //
    // DK <= 128 only. At DK=256 (gemma-3-4b) it measures 1-2% NEGATIVE and reproduces across
    // rounds; padding the row stride does not recover it, so the cause is not a simple bank
    // conflict and the wider tile does not want this layout. Not worth chasing for a 1%.
    //
    // Default on within that gate; GGML_OPENCL_FA_K_LDS_T=0 restores the row-major tile.
    {
        const char * e = getenv("GGML_OPENCL_FA_K_LDS_T");
        if ((e == nullptr || e[0] != '0') && cfg->dk <= 128) {
            opts += " -D FA_K_LDS_T";
        }
    }

    // V-side mirror of FA_K_LDS_T: transposes the V LDS tile so the PV accumulate reads
    // a KV-row pair as one 128-bit local read instead of two 64-bit ones. Layout only --
    // the mad nesting is unchanged, so output stays bit-identical.
    //
    // Opt-in rather than default-on like the K tile: this has only been A/B'd on ViT
    // shapes (DK=DV=64), not across LM shapes, and the K tile's own history shows the
    // sign can flip with the tile width (it goes 1-2% NEGATIVE at DK=256).
    {
        const char * e = getenv("GGML_OPENCL_FA_V_LDS_T");
        if (e != nullptr && e[0] != '0' && cfg->dv <= 128) {
            opts += " -D FA_V_LDS_T";
        }
    }
    return opts;
}

// Kernels this optional program managed to register, and whether any of them
// failed the work-group check for a reason that will not change until the
// driver or the source does.
struct ggml_opencl_fa_wg_keep {
    bool kept   = false;
    bool stable = false;
};

// only register when the kernel's required dispatch workgroup size is within
// the limit of the device's maximum workgroup size.
// src/opts identify the program in the on-disk cache. A stable rejection
// (device max, or the compiled kernel's own max) is recorded so the next
// process can skip the kernel. *stable_reject is set only for those.
// A clGetKernelWorkGroupInfo failure is not recorded: it can be transient.
static bool ggml_opencl_fa_kernel_fits_wg(ggml_backend_opencl_context * backend_ctx,
                                          cl_kernel kernel, size_t required_wg,
                                          const char * name, int dk, int dv,
                                          const char * src = nullptr,
                                          const std::string * opts = nullptr,
                                          bool * stable_reject = nullptr) {
    if (stable_reject) { *stable_reject = false; }
    if (kernel == NULL) { return false; }
    if (src && opts &&
        cl_program_cache_wg_reject_load(backend_ctx->get_program_cache(), src, *opts, name, required_wg)) {
        if (stable_reject) { *stable_reject = true; }
        return false;
    }
    const size_t dev_max = backend_ctx->max_workgroup_size;
    if (dev_max < required_wg) {
        GGML_LOG_INFO("ggml_opencl: %s DK=%d DV=%d requires WG %zu > device max %zu; skipping registration (will fall back)\n",
                      name, dk, dv, required_wg, dev_max);
        if (src && opts) {
            cl_program_cache_wg_reject_save(backend_ctx->get_program_cache(), src, *opts, name, required_wg);
        }
        if (stable_reject) { *stable_reject = true; }
        return false;
    }
    size_t kwg = 0;
    cl_int err = clGetKernelWorkGroupInfo(kernel, backend_ctx->device,
                                          CL_KERNEL_WORK_GROUP_SIZE,
                                          sizeof(kwg), &kwg, NULL);
    if (err != CL_SUCCESS) {
        GGML_LOG_INFO("ggml_opencl: clGetKernelWorkGroupInfo failed for %s DK=%d DV=%d (err=%d); skipping registration\n",
                      name, dk, dv, err);
        return false;
    }
    if (kwg < required_wg) {
        GGML_LOG_INFO("ggml_opencl: %s DK=%d DV=%d per-kernel max %zu < required %zu; skipping registration (will fall back)\n",
                      name, dk, dv, kwg, required_wg);
        if (src && opts) {
            cl_program_cache_wg_reject_save(backend_ctx->get_program_cache(), src, *opts, name, required_wg);
        }
        if (stable_reject) { *stable_reject = true; }
        return false;
    }
    return true;
}

// Optional FA program that exists only to register work-group-gated kernels.
// A previous run that registered none of them left a marker; skip the build.
static cl_program ggml_opencl_fa_build_optional(ggml_backend_opencl_context * backend_ctx,
                                                const char * src, const std::string & opts, const char * tag) {
    if (cl_program_cache_wg_reject_load(backend_ctx->get_program_cache(), src, opts, "", 0)) {
        static const bool debug = [] {
            const char * e = std::getenv("GGML_OPENCL_KERNEL_CACHE_DEBUG");
            return e && *e;
        }();
        if (debug) {
            fprintf(stderr, "ggml_opencl: fa_cache REJECT tag=%s\n", tag ? tag : "?");
            fflush(stderr);
        }
        return nullptr;
    }
    return build_program_from_source_cached_ex(backend_ctx, src, opts, /*fatal=*/false, tag, backend_ctx->queue);
}

// Releases the kernel when it does not fit. Records a stable rejection on `keep`.
static cl_kernel ggml_opencl_fa_keep_if_fits(ggml_opencl_fa_wg_keep & keep,
                                             ggml_backend_opencl_context * backend_ctx,
                                             cl_kernel kernel, size_t required_wg,
                                             const char * name, int dk, int dv,
                                             const char * src, const std::string & opts) {
    bool stable = false;
    if (kernel && ggml_opencl_fa_kernel_fits_wg(backend_ctx, kernel, required_wg, name, dk, dv, src, &opts, &stable)) {
        keep.kept = true;
        return kernel;
    }
    if (stable) { keep.stable = true; }
    if (kernel) { clReleaseKernel(kernel); }
    return nullptr;
}

// The program built, and every kernel that could be created failed the
// work-group check. Remember that so the next process does not rebuild it.
static void ggml_opencl_fa_cache_unused_program(ggml_backend_opencl_context * backend_ctx,
                                                const char * src, const std::string & opts,
                                                bool any_kept, bool any_stable_reject) {
    if (!any_kept && any_stable_reject) {
        cl_program_cache_wg_reject_save(backend_ctx->get_program_cache(), src, opts, "", 0);
    }
}

// Kernel `idx` of the f32_f16 source, from its own program where a program may hold only one
// kernel (see cl_program_for_kernel).
static cl_kernel ggml_opencl_fa_create_kernel(ggml_backend_opencl_context * backend_ctx, cl_program prog,
                                              const std::string & src, const std::string & opts, int idx,
                                              const char * name, cl_int * err) {
    if (!ggml_opencl_fa_split_programs(backend_ctx)) {
        return clCreateKernel(prog, name, err);
    }
    cl_program p = build_program_from_source_cached_ex(backend_ctx, src.c_str(),
        opts + " -D GGML_CL_ONLY=" + std::to_string(idx), /*fatal=*/false, name, backend_ctx->queue);
    if (!p) {
        *err = CL_BUILD_PROGRAM_FAILURE;
        return nullptr;
    }
    cl_kernel k = clCreateKernel(p, name, err);
    CL_CHECK(clReleaseProgram(p));
    return k;
}

// Log private memory for an FA kernel. Enable via `GGML_OPENCL_FA_LOG_SPILL=1`.
// On Adreno non-zero private_mem means spilling to global memory due to resource
// constraint and usually causes performance degradation.
// (per-work-item, no cache locality) — a strong signal to pick a config
// with smaller per-thread state (e.g. larger N_SPLIT).
static void ggml_opencl_log_fa_kernel_spill(ggml_backend_opencl_context * backend_ctx,
                                            cl_kernel kernel, const char * name, int dk, int dv) {
    static const bool enabled = []{
        const char * e = std::getenv("GGML_OPENCL_FA_LOG_SPILL");
        return e && e[0] && e[0] != '0';
    }();

    if (!enabled || kernel == nullptr) {
        return;
    }

    cl_ulong priv_mem = 0;
    if (clGetKernelWorkGroupInfo(kernel, backend_ctx->device, CL_KERNEL_PRIVATE_MEM_SIZE,
                                 sizeof(priv_mem), &priv_mem, NULL) == CL_SUCCESS) {
        const char * tag = priv_mem > 0 ? "SPILL" : "ok";
        GGML_LOG_INFO("ggml_opencl: [%s] %s DK=%d DV=%d private_mem=%llu bytes\n",
                tag, name, dk, dv, (unsigned long long) priv_mem);
    }
}

void ggml_opencl_ensure_fa_pre_kernels(ggml_backend_opencl_context * backend_ctx, int dk, int dv) {
    const std::pair<int, int> dk_dv = {dk, dv};

    const ggml_opencl_fa_dim * cfg = nullptr;
    for (const auto & d : g_opencl_fa_dims) {
        if (d.dk == dk && d.dv == dv) {
            cfg = &d; break;
        }
    }

    if (cfg == nullptr) {
        GGML_ABORT("ggml_opencl: no flash_attn config for DK=%d DV=%d", dk, dv);
    }

    // BM-tile metadata is consumed by the prefill dispatch (n_q_blocks / wg
    // sizing) regardless of whether the prepass kernels are needed for this
    // n_kv — set it unconditionally
    backend_ctx->fa.f32_f16_bm[{dk, dv}]      = cfg->bm;
    backend_ctx->fa.f32_f16_bn[{dk, dv}]      = cfg->bn;
    backend_ctx->fa.f32_f16_wg_size[{dk, dv}] = cfg->bm;
    backend_ctx->fa.bm[{dk, dv}]              = cfg->bm;
    backend_ctx->fa.bn[{dk, dv}]              = cfg->bn;

    if (backend_ctx->fa.kv_pad_f16.count(dk_dv) > 0) return;

    GGML_LOG_INFO("ggml_opencl: lazy-compiling flash_attn prepass for DK=%d DV=%d\n", dk, dv);
    cl_int err;
    const std::string src  = ggml_opencl_fa_kernel_src(FA_VARIANT_PRE);
    const std::string opts = ggml_opencl_fa_compile_opts(backend_ctx, cfg, FA_VARIANT_PRE);
    // Best-effort: the prepass program can OOM the Adreno compiler at large DK.
    // If it fails, leave kv_pad/mask_pad/blk uncached — the prefill dispatch
    // checks .count() and skips the prepass step (block-aligned n_kv needs no
    // pad), declining cleanly instead of aborting at a CL_CHECK.
    cl_program prog_pre_f16 = build_program_from_source_ex_cached(
        backend_ctx, src.c_str(), opts,
        /*fatal=*/false, "fa prepass f16", /*bin_size=*/0, backend_ctx->queue);
    if (!prog_pre_f16) return;
    cl_kernel k_kv_pad_f16  = clCreateKernel(prog_pre_f16, "flash_attn_kv_pad_f16",   &err);
    if (err != CL_SUCCESS) { clReleaseProgram(prog_pre_f16); return; }
    cl_kernel k_mask_pad_f16 = clCreateKernel(prog_pre_f16, "flash_attn_mask_pad_f16", &err);
    if (err != CL_SUCCESS) { clReleaseKernel(k_kv_pad_f16); clReleaseProgram(prog_pre_f16); return; }
    cl_kernel k_blk_f16     = clCreateKernel(prog_pre_f16, "flash_attn_blk_f16",      &err);
    if (err != CL_SUCCESS) { clReleaseKernel(k_kv_pad_f16); clReleaseKernel(k_mask_pad_f16); clReleaseProgram(prog_pre_f16); return; }
    backend_ctx->fa.kv_pad_f16[{dk, dv}]   = k_kv_pad_f16;
    backend_ctx->fa.mask_pad_f16[{dk, dv}] = k_mask_pad_f16;
    backend_ctx->fa.blk_f16[{dk, dv}]      = k_blk_f16;
    // Optional: only the decomposed prefill path uses it, and that path checks
    // .count() before firing, so a driver that fails this one kernel just keeps
    // the fused tile instead of losing the whole prepass.
    cl_kernel k_v_transpose_f16 = clCreateKernel(prog_pre_f16, "flash_attn_v_transpose_f16", &err);
    {
        // int8 V^T for the dp4a KQV path. Same program; the kernel has no dk/dv specialisation,
        // so one handle serves every geometry. Best-effort like the rest of this prepass.
        cl_int e8;
        cl_kernel k_vt_q8 = clCreateKernel(prog_pre_f16, "flash_attn_v_transpose_q8", &e8);
        if (e8 == CL_SUCCESS && backend_ctx->fa.kernel_fa_v_transpose_q8 == nullptr) {
            backend_ctx->fa.kernel_fa_v_transpose_q8 = k_vt_q8;
        } else if (e8 == CL_SUCCESS) {
            clReleaseKernel(k_vt_q8);
        }
        cl_kernel k_vt_q8_q8_0 = clCreateKernel(prog_pre_f16, "flash_attn_v_transpose_q8_q8_0", &e8);
        if (e8 == CL_SUCCESS && backend_ctx->fa.kernel_fa_v_transpose_q8_q8_0 == nullptr) {
            backend_ctx->fa.kernel_fa_v_transpose_q8_q8_0 = k_vt_q8_q8_0;
        } else if (e8 == CL_SUCCESS) {
            clReleaseKernel(k_vt_q8_q8_0);
        }
    }
    if (err == CL_SUCCESS) {
        backend_ctx->fa.v_transpose_f16[{dk, dv}] = k_v_transpose_f16;
    }
    clReleaseProgram(prog_pre_f16);
}

// DK=512 (Gemma-4 global layers) decode: q1_vec in its own minimal program.
//
// The shared DK=512 decode program is built -D FA_DECODE_MINIMAL, which drops
// q1_vec, because its DV=512 vector arrays dominate the shader compiler's host
// memory and made the build fragile. The fallback is flash_attn_f32_f16_q1,
// whose ACC_TYPE4 o_acc[DV_VEC] is 2 KB of private array per work item at
// DV=512 — it spills to DDR, walks K twice, and runs on n_head workgroups with
// no K-split. Measured on gemma-4-E4B @d4096 (X2-90): ~30 ms/token for the 7
// global layers = 3.9 GB/s against a ~130 GB/s roofline.
//
// The f32_f16 program is too large for the Adreno compiler at these head sizes:
// the decode and the prefill kernels are built as separate programs.
static bool ggml_opencl_fa_decode_only_dk(int dk) {
    return dk >= 320;
}

// FA_VEC_ONLY isolates q1_vec exactly as FA_PREFILL_ONLY isolates the BM tile,
// so the compiler only ever sees one kernel. Best-effort: on failure the
// dispatch falls back to q1 as before.
bool ggml_opencl_ensure_fa_f32_f16_vec_512(ggml_backend_opencl_context * backend_ctx) {
    const int dk = 512, dv = 512;
    const std::pair<int, int> dk_dv = {dk, dv};
    if (backend_ctx->fa.f32_f16_q1_vec.count(dk_dv) > 0) return true;

    static bool failed = false;
    if (failed) return false;

    // Decline without latching if the shared compile options are not up yet: a build
    // attempted without them is missing -cl-std and fails on every subgroup builtin,
    // and this is reachable from supports_op before load_cl_kernels() has run.
    if (backend_ctx->kernel_compile_opts.empty()) return false;

    const ggml_opencl_fa_dim * cfg = nullptr;
    for (const auto & d : g_opencl_fa_dims) {
        if (d.dk == dk && d.dv == dv) { cfg = &d; break; }
    }
    if (cfg == nullptr) { failed = true; return false; }

    const std::string opts = ggml_opencl_fa_compile_opts(backend_ctx, cfg, FA_VARIANT_F32_F16) +
                             " -D FA_DECODE_ONLY -D FA_VEC_ONLY";
    cl_program prog = build_program_from_source_ex_cached(
        backend_ctx,
        ggml_opencl_fa_kernel_src(FA_VARIANT_F32_F16).c_str(), opts,
        /*fatal=*/false, "fa f32_f16 decode512 vec", /*bin_size=*/0, backend_ctx->queue);
    if (!prog) { failed = true; return false; }

    cl_int err;
    cl_kernel k = clCreateKernel(prog, "flash_attn_f32_f16_q1_vec", &err);
    if (err != CL_SUCCESS) { clReleaseProgram(prog); failed = true; return false; }
    if (!ggml_opencl_fa_kernel_fits_wg(backend_ctx, k, 256,
                                       "flash_attn_f32_f16_q1_vec (decode512)", dk, dv)) {
        clReleaseKernel(k);
        clReleaseProgram(prog);
        failed = true;
        return false;
    }
    backend_ctx->fa.f32_f16_q1_vec[dk_dv] = k;
    ggml_opencl_log_fa_kernel_spill(backend_ctx, k, "flash_attn_f32_f16_q1_vec (decode512)", dk, dv);
    clReleaseProgram(prog);
    return true;
}

// q8_0-KV twin: q1_vec alone from the q8_0 source (FA_Q8_VEC_ONLY), since no shared q8_0 program
// builds at DK=512 either. It is the q8_0 decode kernel the dispatch stands on at this size (the
// narrow MQ split takes over where it applies); without one the host would dequantise the whole
// cache to f32 on every call.
bool ggml_opencl_ensure_fa_q8_vec_512(ggml_backend_opencl_context * backend_ctx) {
    const int dk = 512, dv = 512;
    const std::pair<int, int> dk_dv = {dk, dv};
    if (backend_ctx->fa.f32_q8_0_q1_vec.count(dk_dv) > 0) return true;

    static bool failed = false;
    if (failed) return false;
    if (backend_ctx->kernel_compile_opts.empty()) return false;   // reachable from supports_op before load

    const ggml_opencl_fa_dim * cfg = nullptr;
    for (const auto & d : g_opencl_fa_dims) {
        if (d.dk == dk && d.dv == dv) { cfg = &d; break; }
    }
    if (cfg == nullptr) { failed = true; return false; }

    const std::string opts = ggml_opencl_fa_compile_opts(backend_ctx, cfg, FA_VARIANT_Q8_0) + " -D FA_Q8_VEC_ONLY";
    cl_program prog = build_program_from_source_ex_cached(
        backend_ctx, ggml_opencl_fa_kernel_src(FA_VARIANT_Q8_0).c_str(), opts,
        /*fatal=*/false, "fa q8_0 decode512 vec", /*bin_size=*/0, backend_ctx->queue);
    if (!prog) { failed = true; return false; }

    cl_int err;
    cl_kernel k = clCreateKernel(prog, "flash_attn_f32_q8_0_q1_vec", &err);
    if (err != CL_SUCCESS) { clReleaseProgram(prog); failed = true; return false; }
    if (!ggml_opencl_fa_kernel_fits_wg(backend_ctx, k, 256, "flash_attn_f32_q8_0_q1_vec (decode512)", dk, dv)) {
        clReleaseKernel(k);
        clReleaseProgram(prog);
        failed = true;
        return false;
    }
    if (!backend_ctx->fa.f32_merge.count(dk_dv)) {
        cl_kernel k_merge = clCreateKernel(prog, "flash_attn_f32_merge", &err);
        if (err == CL_SUCCESS) {
            backend_ctx->fa.f32_merge[dk_dv] = k_merge;
        }
    }
    backend_ctx->fa.f32_q8_0_q1_vec[dk_dv] = k;
    ggml_opencl_log_fa_kernel_spill(backend_ctx, k, "flash_attn_f32_q8_0_q1_vec (decode512)", dk, dv);
    clReleaseProgram(prog);
    return true;
}

// DK=512 decode, KV-head-coalesced + flash-decoding split, in its own program.
//
// q1_vec still reads the KV cache once per QUERY head: gemma-4-E4B is
// n_head 8 / n_head_kv 2, so its global layers stream 4x more KV than they
// have to (E2B, n_head_kv 1, streams 8x). The MQ split kernel gives one
// workgroup all MQ_GQA query heads of a KV head — the KV row is read once and
// shared — and splits n_kv across workgroups, which the DK=512 decode path has
// never had (q1/q1_vec run n_head workgroups, no K-split).
//
// FA_MQ_ONLY drops the prefill tile and the legacy decode kernels;
// FA_MQ_SPLIT_ONLY additionally drops q1_vec_mq, the cluster (c8) forms and the
// K-image form, leaving exactly one kernel — the same isolation trick that lets
// the BM tile and q1_vec build at DK=512 at all.
// head_sub > 1 runs an MQ_GQA = gqa/head_sub program on head_sub workgroups per
// KV head: per-head lane state (o_acc, m_i, l_i, slope) shrinks by that factor
// and the grid grows by it, paying one extra read of each KV row. At DV=512 the
// per-head state is large (E2B's gqa=8 form measures 752 B/work-item, past the
// 512 B occupancy cliff) and the grid is small (E2B has a single KV head), so
// both sides of that trade point the same way.
// nsg_split is a PREFERENCE, not a requirement. The workgroup is 64 * MQ_NSG_SPLIT and
// MQ_NSG_SPLIT is a compile-time -D, so the same source builds at any width; what varies is
// what the DEVICE will launch. CL_KERNEL_WORK_GROUP_SIZE is per-kernel and shrinks as register
// pressure grows, so it cannot be predicted from the shape -- on the X2-90 a DK=256 narrow
// kernel reports a 192-thread ceiling, which rejects the 256-thread (nsg=4) build outright.
// Encoding that as a per-shape table (the old `nsg = (dk==256 && gqa==8) ? 2 : 4`) means every
// new head ratio silently gets no kernel at all: gqa=6 (Qwen3.8-27B) built at nsg=4, was
// refused, and fell back to a route with no KV split -- a -18% decode loss at d16384 that
// looked like "the fix does not help" rather than "the kernel never launched".
// So: try the preferred width, then halve until the device accepts one.
static bool ggml_opencl_try_fa_mq_narrow(ggml_backend_opencl_context * backend_ctx,
                                           int dk, int dv, int gqa, int head_sub, int nsg_split,
                                           bool k_img) {
    const std::tuple<int, int, int> key = {dk, dv, gqa};
    const int mq_gqa = gqa / head_sub;
    auto & target = k_img ? backend_ctx->fa.mq_narrow_k_img : backend_ctx->fa.mq_narrow;
    if (target.count(key) > 0) return true;

    // keyed by width as well: a refusal at nsg=4 says nothing about nsg=2
    static std::set<std::tuple<int, int, int, int, int>> failed;
    const std::tuple<int, int, int, int, int> fkey = {dk, dv, gqa, nsg_split, k_img ? 1 : 0};
    if (failed.count(fkey) > 0) return false;

    const ggml_opencl_fa_dim * cfg = nullptr;
    for (const auto & d : g_opencl_fa_dims) {
        if (d.dk == dk && d.dv == dv) { cfg = &d; break; }
    }
    if (cfg == nullptr) { failed.insert(fkey); return false; }

    const size_t wg = (size_t) 64 * nsg_split;
    // V loads issued at the top of each KV row (FA_MQS_VPRE), except at MQ_GQA 2. Every shape measured
    // on the X2-90 (f16 KV tg128, bookended) gains at MQ_GQA 1 or 4 -- Qwen3.5 (DK=256 gqa 8 hs 2)
    // +7% / +9% @ d16384 / d32768, Nemotron-3.5 (DK=128 gqa 16 hs 16) +3%, E4B (DK=256/512 gqa 4
    // hs 1) and muse +1% -- and loses at MQ_GQA 2, both gemma-4-26B shapes: DK=512 gqa 8 hs 4
    // 27.15 -> 23.34 / 22.29 -> 18.01, and with that one excluded its DK=256 gqa 2 hs 1 SWA layers
    // still 27.16 -> 26.42 / 22.27 -> 21.84. GGML_OPENCL_FA_MQN_VPRE=0 opts out everywhere.
    static const bool vpre_off = ggml_cl_env_flag_zero("GGML_OPENCL_FA_MQN_VPRE");
    const bool vpre = !vpre_off && mq_gqa != 2;
    // Scalar score accumulation + the mask read once per row at the top of the row (FA_MQS_LEAN, the
    // shared-Q form only, i.e. DK > 256): the DK=512 MQ_GQA 2 program sits at 16 vec4 GPRs, where the
    // hoist alone crosses a residency step (+40%); together they stay at 16. gemma-4-26B global layers
    // on the X2-90: 3.06 -> 2.81 ms per call at depth 32768, tg64 +2% / +3.5% at 16384 / 32768; E4B
    // unchanged. GGML_OPENCL_FA_MQS_LEAN=0 opts out.
    static const bool mqs_lean = !ggml_cl_env_flag_zero("GGML_OPENCL_FA_MQS_LEAN");
    const std::string opts = ggml_opencl_fa_compile_opts(backend_ctx, cfg, FA_VARIANT_F32_F16) +
                             (mqs_lean && !k_img ? " -D FA_MQS_LEAN" : "") +
                             " -D FA_MQ_ONLY -D FA_MQ_SPLIT_ONLY -D MQ_GQA=" + std::to_string(mq_gqa) +
                             " -D MQ_NSG_SPLIT=" + std::to_string(nsg_split) +
                             " -D FA_HEAD_SUB=" + std::to_string(head_sub) +
                             (k_img ? " -D FA_MQ_KIMG" : "") +
                             (vpre ? " -D FA_MQS_VPRE" : "");
    const std::string tag = std::string("fa f32_f16 mq_split narrow") + (k_img ? " k_img" : "") +
                            " dk" + std::to_string(dk) +
                            " gqa" + std::to_string(gqa) + " mq" + std::to_string(mq_gqa) +
                            " hs" + std::to_string(head_sub) + " wg" + std::to_string(wg);
    cl_program prog = build_program_from_source_ex_cached(
        backend_ctx,
        ggml_opencl_fa_kernel_src(FA_VARIANT_F32_F16).c_str(), opts,
        /*fatal=*/false, tag.c_str(), /*bin_size=*/0, backend_ctx->queue);
    if (!prog) { failed.insert(fkey); return false; }

    cl_int err;
    cl_kernel k = clCreateKernel(prog,
        k_img ? "flash_attn_f32_f16_q1_vec_mq_split_k_img" : "flash_attn_f32_f16_q1_vec_mq_split", &err);
    if (err != CL_SUCCESS) { clReleaseProgram(prog); failed.insert(fkey); return false; }
    if (!ggml_opencl_fa_kernel_fits_wg(backend_ctx, k, wg, tag.c_str(), dk, dv)) {
        clReleaseKernel(k);
        clReleaseProgram(prog);
        failed.insert(fkey);
        return false;
    }
    target[key]                       = k;
    (k_img ? backend_ctx->fa.mq_narrow_k_img_wg : backend_ctx->fa.mq_narrow_wg)[key] = (int) wg;
    backend_ctx->fa.mq_narrow_hs[key] = head_sub;
    ggml_opencl_log_fa_kernel_spill(backend_ctx, k, tag.c_str(), dk, dv);
    clReleaseProgram(prog);
    return true;
}

// Build the narrow MQ split kernel at the widest workgroup this device will actually launch.
// Starts at the caller's preferred MQ_NSG_SPLIT and halves (4 -> 2 -> 1, i.e. 256 -> 128 -> 64
// threads) until one registers. Every width is a legal build of the same source; only the
// device's per-kernel ceiling decides. GGML_OPENCL_FA_MQN_NSG still pins a single width for A/B.
static bool ggml_opencl_ensure_fa_mq_narrow(ggml_backend_opencl_context * backend_ctx,
                                            int dk, int dv, int gqa, int head_sub, int nsg_split,
                                            bool k_img) {
    // The MQ decode block (FA_MQ_ONLY) segfaults the E17 compiler (Adreno 850).
    if (adreno_art_compiler_quirks(backend_ctx)) {
        return false;
    }
    static const int nsg_pin = []{
        const char * e = getenv("GGML_OPENCL_FA_MQN_NSG");
        return (e && e[0]) ? atoi(e) : 0;
    }();
    if (nsg_pin > 0) {
        return ggml_opencl_try_fa_mq_narrow(backend_ctx, dk, dv, gqa, head_sub, nsg_pin, k_img);
    }
    for (int nsg = nsg_split; nsg >= 1; nsg /= 2) {
        if (ggml_opencl_try_fa_mq_narrow(backend_ctx, dk, dv, gqa, head_sub, nsg, k_img)) {
            return true;
        }
    }
    return false;
}

// gqa=16 at DK=128 (Nemotron-H, muse-glimmer: 2 KV heads) on the cluster kernel that serves gqa=8:
// MQ_GQA=4 over four workgroups per KV head, with the fused multi-head reduce and V prefetch. The
// narrow program it replaces runs MQ_GQA=1 over sixteen, so every KV row is read sixteen times and
// every head pays its own reduce. Per call, dk=128 gqa=16 f16, 2 KV heads, kv 4096/16384 (us):
//   X2-90  423/1625 -> 132/440    840  1175/4590 -> 281/1033    X1-85  1060/4320 -> 252/964
// Nemotron-3.5-30B-A3B Q4_0 on the X2-90, tg128: d4096 31.9 -> 34.3, d16384 26.0 -> 31.9.
// Four is the split to keep: eight (MQ_GQA=2, no fused reduce) is ~20% slower on all three,
// and two (MQ_GQA=8) spills to 1216 B/WI on the 840 and runs 18x slower there.
// GGML_OPENCL_FA_G16_HS_DK128=0 opts out (back to the narrow program); _SUB=2/4/8 sets the split.
static bool ggml_opencl_ensure_fa_g16_hs(ggml_backend_opencl_context * backend_ctx, int dk, int dv) {
    // The MQ decode block (FA_MQ_ONLY) segfaults the E17 compiler (Adreno 850).
    if (adreno_art_compiler_quirks(backend_ctx)) {
        return false;
    }
    const std::pair<int, int> key = {dk, dv};
    if (backend_ctx->fa.f32_f16_q1_vec_mq_split_g16_hs.count(key) > 0) return true;
    static std::set<std::pair<int, int>> failed;
    if (failed.count(key) > 0) return false;

    const ggml_opencl_fa_dim * cfg = nullptr;
    for (const auto & d : g_opencl_fa_dims) {
        if (d.dk == dk && d.dv == dv) { cfg = &d; break; }
    }
    if (cfg == nullptr || backend_ctx->fa_c8_cluster == 0) { failed.insert(key); return false; }

    static const int hs_n = []{
        const char * e = std::getenv("GGML_OPENCL_FA_G16_HS_DK128_SUB");
        const int v = (e && e[0]) ? atoi(e) : 4;
        return (v == 2 || v == 4 || v == 8) ? v : 4;
    }();
    static const int hs_nsg = []{
        const char * e = std::getenv("GGML_OPENCL_FA_G16_HS_DK128_NSG");
        const int v = (e && e[0]) ? atoi(e) : 2;
        return (v >= 1 && v <= 4) ? v : 2;
    }();
    static const bool vpre  = !ggml_cl_env_flag_zero("GGML_OPENCL_FA_VPRE");
    static const bool mhred = !ggml_cl_env_flag_zero("GGML_OPENCL_FA_G16_HS_DK128_MHRED");
    const size_t wg = (size_t) (64 * hs_nsg);
    const std::string opts = ggml_opencl_fa_compile_opts(backend_ctx, cfg, FA_VARIANT_F32_F16) +
                             (vpre ? " -D FA_CL_VPRE" : "") + (mhred ? " -D FA_CL_MHRED=1" : "") +
                             " -D FA_MQ_ONLY -D MQ_GQA=" + std::to_string(16 / hs_n) +
                             " -D MQ_NSG=" + std::to_string(hs_nsg) +
                             " -D MQ_NSG_SPLIT=" + std::to_string(hs_nsg) +
                             " -D FA_HEAD_SUB=" + std::to_string(hs_n) +
                             " -D FA_CL_C=" + std::to_string(backend_ctx->fa_c8_cluster);
    const std::string tag = "fa f32_f16 MQ_GQA=" + std::to_string(16 / hs_n) + " dk" + std::to_string(dk) +
                            " g16 headsub" + std::to_string(hs_n) + " wg" + std::to_string(wg);
    cl_program prog = build_program_from_source_ex_cached(
        backend_ctx, ggml_opencl_fa_kernel_src(FA_VARIANT_F32_F16).c_str(), opts,
        /*fatal=*/false, tag.c_str(), /*bin_size=*/0, backend_ctx->queue);
    if (!prog) { failed.insert(key); return false; }
    cl_int err;
    cl_kernel k = clCreateKernel(prog, "flash_attn_f32_f16_q1_vec_mq_split_c8", &err);
    clReleaseProgram(prog);
    if (err != CL_SUCCESS) { failed.insert(key); return false; }
    if (!ggml_opencl_fa_kernel_fits_wg(backend_ctx, k, wg, tag.c_str(), dk, dv)) {
        clReleaseKernel(k);
        failed.insert(key);
        return false;
    }
    backend_ctx->fa.f32_f16_q1_vec_mq_split_g16_hs[key]     = k;
    backend_ctx->fa.f32_f16_q1_vec_mq_split_g16_hs_wg[key]  = (int) wg;
    backend_ctx->fa.f32_f16_q1_vec_mq_split_g16_hs_sub[key] = hs_n;
    ggml_opencl_log_fa_kernel_spill(backend_ctx, k, tag.c_str(), dk, dv);
    return true;
}

// q8_0-KV twin of the narrow MQ split program: flash_attn_f32_q8_0_q1_vec_mq_split alone
// (FA_MQ_SPLIT_ONLY), with the f16 program's MQ_GQA / MQ_NSG_SPLIT / FA_HEAD_SUB and dp4a QK
// against the raw q8_0 K bytes. Registers the merge kernel for (dk, dv) when none is there yet.
static bool ggml_opencl_try_fa_mq_narrow_q8(ggml_backend_opencl_context * backend_ctx,
                                            int dk, int dv, int gqa, int head_sub, int nsg_split) {
    const std::tuple<int, int, int> key = {dk, dv, gqa};
    if (backend_ctx->fa.mq_narrow_q8.count(key) > 0) return true;

    static std::set<std::tuple<int, int, int, int>> failed;
    const std::tuple<int, int, int, int> fkey = {dk, dv, gqa, nsg_split};
    if (failed.count(fkey) > 0) return false;

    const ggml_opencl_fa_dim * cfg = nullptr;
    for (const auto & d : g_opencl_fa_dims) {
        if (d.dk == dk && d.dv == dv) { cfg = &d; break; }
    }
    if (cfg == nullptr) { failed.insert(fkey); return false; }

    const size_t wg = (size_t) 64 * nsg_split;
    // The kernel takes the dp4a QK with two quartets per lane at DK=512 (FA_Q8MQ_NQ 2);
    // GGML_OPENCL_FA_MQN_Q8_IQK2=0 keeps that size on the float dequant + mad sweep.
    static const bool iqk2_off = ggml_cl_env_flag_zero("GGML_OPENCL_FA_MQN_Q8_IQK2");
    // V loads issued at the top of each KV row (FA_Q8MQ_VPRE); GGML_OPENCL_FA_MQN_Q8_VPRE=0 opts out.
    static const bool vpre_off = ggml_cl_env_flag_zero("GGML_OPENCL_FA_MQN_Q8_VPRE");
    const std::string opts = ggml_opencl_fa_compile_opts(backend_ctx, cfg, FA_VARIANT_Q8_0) +
                             " -D FA_MQ_SPLIT_ONLY -D MQ_GQA=" + std::to_string(gqa / head_sub) +
                             " -D MQ_NSG_SPLIT=" + std::to_string(nsg_split) +
                             " -D FA_HEAD_SUB=" + std::to_string(head_sub) +
                             (iqk2_off ? " -D FA_Q8MQ_IQK2_OFF" : "") +
                             (vpre_off ? "" : " -D FA_Q8MQ_VPRE");
    const std::string tag = "fa q8_0 mq_split narrow dk" + std::to_string(dk) + " gqa" + std::to_string(gqa) +
                            " hs" + std::to_string(head_sub) + " wg" + std::to_string(wg);
    cl_program prog = build_program_from_source_ex_cached(
        backend_ctx, ggml_opencl_fa_kernel_src(FA_VARIANT_Q8_0).c_str(), opts,
        /*fatal=*/false, tag.c_str(), /*bin_size=*/0, backend_ctx->queue);
    if (!prog) { failed.insert(fkey); return false; }

    cl_int err;
    cl_kernel k = clCreateKernel(prog, "flash_attn_f32_q8_0_q1_vec_mq_split", &err);
    if (err != CL_SUCCESS) { clReleaseProgram(prog); failed.insert(fkey); return false; }
    if (!ggml_opencl_fa_kernel_fits_wg(backend_ctx, k, wg, tag.c_str(), dk, dv)) {
        clReleaseKernel(k);
        clReleaseProgram(prog);
        failed.insert(fkey);
        return false;
    }
    if (!backend_ctx->fa.f32_merge.count({dk, dv})) {
        cl_kernel k_merge = clCreateKernel(prog, "flash_attn_f32_merge", &err);
        if (err == CL_SUCCESS) {
            backend_ctx->fa.f32_merge[{dk, dv}] = k_merge;
        }
    }
    backend_ctx->fa.mq_narrow_q8[key]    = k;
    backend_ctx->fa.mq_narrow_q8_wg[key] = (int) wg;
    backend_ctx->fa.mq_narrow_q8_hs[key] = head_sub;
    ggml_opencl_log_fa_kernel_spill(backend_ctx, k, tag.c_str(), dk, dv);
    clReleaseProgram(prog);
    return true;
}

static bool ggml_opencl_ensure_fa_mq_narrow_q8(ggml_backend_opencl_context * backend_ctx,
                                               int dk, int dv, int gqa, int head_sub, int nsg_split) {
    // The MQ decode block (FA_MQ_ONLY) segfaults the E17 compiler (Adreno 850).
    if (adreno_art_compiler_quirks(backend_ctx)) {
        return false;
    }
    static const int nsg_pin = []{
        const char * e = getenv("GGML_OPENCL_FA_MQN_NSG");
        return (e && e[0]) ? atoi(e) : 0;
    }();
    if (nsg_pin > 0) {
        return ggml_opencl_try_fa_mq_narrow_q8(backend_ctx, dk, dv, gqa, head_sub, nsg_pin);
    }
    for (int nsg = nsg_split; nsg >= 1; nsg /= 2) {
        if (ggml_opencl_try_fa_mq_narrow_q8(backend_ctx, dk, dv, gqa, head_sub, nsg)) {
            return true;
        }
    }
    return false;
}

// GQA 2 at head size 128 (Qwen3-1.7B): the cluster kernel as two workgroups per KV head, one query
// head each (FA_HEAD_SUB=2, MQ_GQA=1, FA_CL_C=16), as upstream's mq decode builds it (#36408).
// Returns nullptr when the kernel cannot be used; it is tried only once.
static cl_kernel ggml_opencl_ensure_fa_gqa2_c8(ggml_backend_opencl_context * backend_ctx, int dk, int dv,
                                               ggml_opencl_fa_variant variant) {
    auto & kernels = variant == FA_VARIANT_Q8_0 ? backend_ctx->fa.f32_q8_0_mq_decode_g2 :
                     variant == FA_VARIANT_Q4_0 ? backend_ctx->fa.f32_q4_0_mq_decode_g2 :
                                                  backend_ctx->fa.f32_f16_mq_decode_g2;
    const auto it = kernels.find({dk, dv});
    if (it != kernels.end()) {
        return it->second;
    }
    kernels[{dk, dv}] = nullptr;
    const ggml_opencl_fa_dim * cfg = nullptr;
    for (const auto & d : g_opencl_fa_dims) {
        if (d.dk == dk && d.dv == dv) { cfg = &d; break; }
    }
    if (cfg == nullptr) {
        return nullptr;
    }

    const char * kernel_name = variant == FA_VARIANT_Q8_0 ? "flash_attn_f32_q8_0_q1_vec_mq_split_c8" :
                               variant == FA_VARIANT_Q4_0 ? "flash_attn_f32_q4_0_q1_vec_mq_split_c8" :
                                                            "flash_attn_f32_f16_q1_vec_mq_split_c8";
    const char * tag = variant == FA_VARIANT_Q8_0 ? "fa q8_0 gqa2 c16 hs2" :
                       variant == FA_VARIANT_Q4_0 ? "fa q4_0 gqa2 c16 hs2" : "fa f32_f16 gqa2 c16 hs2";
    const std::string src  = ggml_opencl_fa_kernel_src(variant);
    std::string opts = ggml_opencl_fa_compile_opts(backend_ctx, cfg, variant);
    if (variant == FA_VARIANT_F32_F16) {
        opts += " -D FA_MQ_ONLY -D MQ_NSG=2";
    } else {
        opts += backend_ctx->has_qcom_subgroup_shuffle ? " -D cl_qcom_subgroup_shuffle=1"
                                                       : " -D cl_khr_subgroup_shuffle=1";
    }
    opts += " -D MQ_GQA=1 -D FA_HEAD_SUB=2 -D MQ_NSG_SPLIT=2 -D FA_CL_C=16";
    cl_program prog = ggml_opencl_fa_build_optional(backend_ctx, src.c_str(), opts, tag);
    if (!prog) {
        return nullptr;
    }
    ggml_opencl_fa_wg_keep keep;
    cl_int err;
    cl_kernel kernel = clCreateKernel(prog, kernel_name, &err);
    if (err == CL_SUCCESS &&
        (kernel = ggml_opencl_fa_keep_if_fits(keep, backend_ctx, kernel, 128, kernel_name, dk, dv, src.c_str(), opts))) {
        kernels[{dk, dv}] = kernel;
        ggml_opencl_log_fa_kernel_spill(backend_ctx, kernel, tag, dk, dv);
    }
    ggml_opencl_fa_cache_unused_program(backend_ctx, src.c_str(), opts, keep.kept, keep.stable);
    clReleaseProgram(prog);
    return kernels[{dk, dv}];
}

// DK=512 (Gemma-4 global layers) prefill BM-tile, built in its own minimal
// FA_PREFILL_ONLY program. The full f32_f16 program OOMs the Adreno compiler at
// DK=512; isolating the tile keeps it under the host-memory ceiling (see
// [[opencl_adreno_split_programs]]). split=false → N_SPLIT=1 → f32_f16;
// split=true → N_SPLIT=cfg → f32_f16_split. Returns true if the tile registered.
bool ggml_opencl_ensure_fa_f32_f16_prefill_512(ggml_backend_opencl_context * backend_ctx, int dk, int dv, bool split) {
    const std::pair<int, int> dk_dv = {dk, dv};
    auto & target = split ? backend_ctx->fa.f32_f16_split : backend_ctx->fa.f32_f16;
    if (target.count(dk_dv) > 0) return true;

    static std::set<std::pair<int, int>> failed_dims[2];
    auto & failed = failed_dims[split ? 1 : 0];
    if (failed.count(dk_dv) > 0) return false;

    // See the note in ggml_opencl_ensure_fa_f32_f16_vec_512 -- do not latch a failure
    // from a build attempted before the shared compile options exist.
    if (backend_ctx->kernel_compile_opts.empty()) return false;

    const ggml_opencl_fa_dim * cfg = nullptr;
    for (const auto & d : g_opencl_fa_dims) {
        if (d.dk == dk && d.dv == dv) { cfg = &d; break; }
    }
    if (cfg == nullptr) { failed.insert(dk_dv); return false; }
    if (split && cfg->n_split <= 1) { failed.insert(dk_dv); return false; }

    const ggml_opencl_fa_variant variant = split ? FA_VARIANT_F32_F16_SPLIT : FA_VARIANT_F32_F16;
    std::string opts = ggml_opencl_fa_compile_opts(backend_ctx, cfg, variant) + " -D FA_PREFILL_ONLY";
    cl_program prog = build_program_from_source_ex_cached(
        backend_ctx,
        ggml_opencl_fa_kernel_src(FA_VARIANT_F32_F16).c_str(), opts,
        /*fatal=*/false, split ? "fa f32_f16 prefill512 split" : "fa f32_f16 prefill512",
        /*bin_size=*/0, backend_ctx->queue);
    if (!prog) { failed.insert(dk_dv); return false; }

    cl_int err;
    cl_kernel k = clCreateKernel(prog, "flash_attn_f32_f16", &err);
    if (err != CL_SUCCESS) { clReleaseProgram(prog); failed.insert(dk_dv); return false; }
    target[dk_dv] = k;
    if (split) {
        backend_ctx->fa.f32_f16_split_wg_size[dk_dv]       = cfg->bm * cfg->n_split;
        backend_ctx->fa.f32_f16_split_nkv_threshold[dk_dv] = cfg->nkv_split_threshold;
    }
    ggml_opencl_log_fa_kernel_spill(backend_ctx, k,
        split ? "flash_attn_f32_f16 (prefill512 split)" : "flash_attn_f32_f16 (prefill512)", dk, dv);
    clReleaseProgram(prog);

    // K-image variant of the split tile (texture-cache K reads). MEASURED no
    // win on Gemma-4-26B (pp2048@d16k 66.1 buffer vs 65.7 image): the tile
    // already stages K into __local via coalesced global reads, and the 16 MB
    // K working set far exceeds the texture cache so there's no cross-query-block
    // reuse to accelerate. Kept opt-in for future revisit; only compiled when
    // GGML_OPENCL_FA_PREFILL_K_IMG is set so the default path pays nothing.
    static const char * pkimg_build_env = getenv("GGML_OPENCL_FA_PREFILL_K_IMG");
    const bool pkimg_build = (pkimg_build_env != NULL) && (pkimg_build_env[0] != '0');
    if (split && pkimg_build && backend_ctx->fa.f32_f16_split_k_img.count(dk_dv) == 0) {
        std::string opts_img = ggml_opencl_fa_compile_opts(backend_ctx, cfg, variant) +
            " -D FA_PREFILL_ONLY -D FA_K_IMG -D FA_TILE_NAME=flash_attn_f32_f16_k_img";
        cl_program prog_img = build_program_from_source_ex_cached(
            backend_ctx,
            ggml_opencl_fa_kernel_src(FA_VARIANT_F32_F16).c_str(), opts_img,
            /*fatal=*/false, "fa f32_f16 prefill512 split k_img", /*bin_size=*/0, backend_ctx->queue);
        if (prog_img) {
            cl_int err_img;
            cl_kernel k_img = clCreateKernel(prog_img, "flash_attn_f32_f16_k_img", &err_img);
            if (err_img == CL_SUCCESS) {
                backend_ctx->fa.f32_f16_split_k_img[dk_dv] = k_img;
                ggml_opencl_log_fa_kernel_spill(backend_ctx, k_img,
                    "flash_attn_f32_f16 (prefill512 split k_img)", dk, dv);
            }
            clReleaseProgram(prog_img);
        }
    }
    return true;
}

// Compile one (variant, dk, dv); memoised. false = compiler rejected.
static bool ggml_opencl_ensure_fa_variant(ggml_backend_opencl_context * backend_ctx, int dk, int dv, ggml_opencl_fa_variant variant) {
    const std::pair<int, int> dk_dv = {dk, dv};

    const ggml_opencl_fa_dim * cfg = nullptr;
    for (const auto & d : g_opencl_fa_dims) {
        if (d.dk == dk && d.dv == dv) {
            cfg = &d; break;
        }
    }
    if (cfg == nullptr) {
        return false;
    }

    // if a variant has already been compiled
    switch (variant) {
        case FA_VARIANT_F16: {
            if (backend_ctx->fa.f16.count(dk_dv)) {
                return true;
            }
            break;
        }
        case FA_VARIANT_F32: {
            if (backend_ctx->fa.f32.count(dk_dv)) {
                return true;
            }
            break;
        }
        case FA_VARIANT_F32_F16: {
            // DK=512 (Gemma-4 global layers) builds a decode-only program that
            // does NOT create the f32_f16 (BM-tile prefill) kernel — its
            // "compiled" marker is the q1 decode kernel. Checking f32_f16 here
            // would never hit for DK=512, so ensure_fa_variant would return an
            // INCONSISTENT result for the same op across calls (compile→true,
            // then variant_attempted-guard→false). supports_op is a purity
            // contract; that flip-flop corrupts scheduler op-placement across
            // reserve passes and crashes (stack overrun) before FA even
            // dispatches. Key the cache-hit on the map the build populates.
            const bool decode_only = ggml_opencl_fa_decode_only_dk(dk);
            if (decode_only ? (backend_ctx->fa.f32_f16_q1.count(dk_dv) > 0)
                            : (backend_ctx->fa.f32_f16.count(dk_dv)    > 0)) {
                return true;
            }
            break;
        }
        case FA_VARIANT_Q8_0: {
            if (backend_ctx->fa.f32_q8_0.count(dk_dv)) {
                return true;
            }
            break;
        }
        case FA_VARIANT_Q4_0: {
            if (backend_ctx->fa.f32_q4_0.count(dk_dv)) {
                return true;
            }
            break;
        }
        case FA_VARIANT_F32_F16_SPLIT: {
            if (backend_ctx->fa.f32_f16_split.count(dk_dv)) {
                return true;
            }
            break;
        }
        case FA_VARIANT_Q8_0_SPLIT: {
            if (backend_ctx->fa.f32_q8_0_split.count(dk_dv)) {
                return true;
            }
            break;
        }
        case FA_VARIANT_Q4_0_SPLIT: {
            if (backend_ctx->fa.f32_q4_0_split.count(dk_dv)) {
                return true;
            }
            break;
        }
        case FA_VARIANT_PRE: {
            ggml_opencl_ensure_fa_pre_kernels(backend_ctx, dk, dv);
            return true;
        }
    }

    // not registered but attempted - meaning these kernels failed to compile
    const auto attempt_key = std::make_pair(variant, dk_dv);
    if (backend_ctx->fa.variant_attempted.count(attempt_key)) {
        return false;
    }
    backend_ctx->fa.variant_attempted.insert(attempt_key);

    const bool is_split = variant == FA_VARIANT_F32_F16_SPLIT ||
                          variant == FA_VARIANT_Q8_0_SPLIT    ||
                          variant == FA_VARIANT_Q4_0_SPLIT;
    const bool is_quant = variant == FA_VARIANT_Q8_0 || variant == FA_VARIANT_Q8_0_SPLIT ||
                          variant == FA_VARIANT_Q4_0 || variant == FA_VARIANT_Q4_0_SPLIT;
    if (is_quant && (dk % 32 != 0 || dv % 32 != 0)) {
        return false;
    }
    if (is_split && cfg->n_split <= 1) {
        return false;
    }
    if ((variant == FA_VARIANT_Q8_0_SPLIT || variant == FA_VARIANT_Q4_0_SPLIT) &&
        ((dk / 32) % cfg->n_split != 0 || (dv / 4) % cfg->n_split != 0)) {
        return false;
    }

    const std::string src = ggml_opencl_fa_kernel_src(variant);
    if (src.empty()) return false;
    std::string opts = ggml_opencl_fa_compile_opts(backend_ctx, cfg, variant);

    // DK=512 (Gemma-4 global-attention layers): the full f32_f16 program OOMs
    // the Adreno shader compiler (CL_OUT_OF_HOST_MEMORY) — see
    // [[opencl_adreno_split_programs]]. Compile a decode-only program (q1 +
    // q1_split + merge) so single-token decode stays on the GPU; prefill
    // (n_q>1) is kept on CPU via the supports_op n_q gate.
    // The E17 compiler (Adreno 850) segfaults building the whole f32_f16 program, but
    // builds its decode half (-D FA_DECODE_ONLY: q1, q1_split, q1_vec, merge) and its
    // BM-tile half (-D FA_PREFILL_ONLY) as two programs. The vec/MQ/local-tile decode
    // variants and the extra MQ programs are skipped there, as for DK=512.
    const bool fa_e17_split = variant == FA_VARIANT_F32_F16 && !ggml_opencl_fa_decode_only_dk(dk) &&
                              adreno_art_compiler_quirks(backend_ctx);
    const bool fa_decode_only = (variant == FA_VARIANT_F32_F16 && ggml_opencl_fa_decode_only_dk(dk)) || fa_e17_split;
    if (fa_e17_split) {
        opts += " -D FA_DECODE_ONLY";
    } else if (variant == FA_VARIANT_F32_F16_SPLIT) {
        // The split variant only registers the BM tile (and its K-split twin).
        opts += " -D FA_PREFILL_ONLY";
    } else if (fa_decode_only) {
        // FA_DECODE_MINIMAL also drops q1_vec, shrinking the DK=512 program to
        // q1 + q1_split + merge so the Adreno shader compiler stops OOMing under
        // host-memory pressure (gemma-4 global layers). q1_vec at DV=512 was the
        // dominant compile-memory cost and is a fallback-only kernel on X1 anyway.
        opts += " -D FA_DECODE_ONLY -D FA_DECODE_MINIMAL";
    }


    // c8 cluster width: value = GQA4 cluster width (kernel default 8); the g8
    // programs use 2x the value (default 16). Wider clusters halve per-lane
    // o_acc at the cost of position streams per subgroup. Derived at init into
    // fa_c8_cluster (env GGML_OPENCL_FA_CL_C overrides; see the context-struct
    // comment): X2-class compiles GQA4 16 / g8 32, keeping per-lane o_acc at
    // 128B — at 256B (C=8/16) the X2 compiler spills 868/916B private and c8
    // LOSES e2e (2026-07-07: wide-C flips f16 g8 -27% -> +84% (Qwen3-30B
    // @d8k), f16 GQA4 +6% -> +50-93% (Mistral/Qwen3-4B, new @16k records
    // 12.38/14.11), quant-KV -16/-19% -> +45/+62%; C=32 GQA4 / C=64 g8
    // overshoot). X1E also compiles GQA4 16 — no spill there, but measured
    // C=16 wins +28-30% on DK128-GQA4 decode (hp-hamoa 2026-07-10), neutral
    // elsewhere.
    // Appended per-program (not to the shared base opts) to avoid a duplicate
    // -D FA_CL_C with the g8 programs' own define.
    // f16 GQA4-dense uses the (possibly wider) f16 width; quant-KV uses the
    // base width. See fa_c8_cluster / fa_c8_cluster_f16.
    const int fa_cl_c_gqa4 = (variant == FA_VARIANT_F32_F16)
        ? backend_ctx->fa_c8_cluster_f16
        : backend_ctx->fa_c8_cluster;

    // dp4a QK dot in the q8_0 decode kernels: +3% tg at depth on the A8X
    // (mq_split stays at the 512 B/WI boundary), -1..-2% on the X2E (its c8
    // kernel sits exactly AT the boundary and the packing state pushes it
    // over). Enable only where measured positive. The A8X check alone is not
    // enough: the Adreno 850 is A8X but ships the E17 compiler (parses as
    // version 0.0.0), which dies building these programs - require a real
    // E031 compiler as measured on the 840 (E031.50).
    // Forceable either way: re-measured on X2-90 the int path costs -48% at
    // d4096 for only +80 B/WI, so the old "512 B spill cliff" explanation does
    // not hold and the knob is kept for re-measurement.
    static const int fa_q8_int_env = []{
        const char * e = getenv("GGML_OPENCL_FA_Q8_INT_QK");
        if (e == NULL || e[0] == 0) { return -1; }
        return (e[0] != '0') ? 1 : 0;
    }();
    const bool fa_q8_int_qk = (fa_q8_int_env >= 0)
        ? (fa_q8_int_env == 1)
        : (backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X &&
           backend_ctx->adreno_cl_compiler_version.newer_than_or_same(E031, 38, 0, 0));
    const std::string opts_cl_c_gqa4 = fa_cl_c_gqa4
        ? " -D FA_CL_C=" + std::to_string(fa_cl_c_gqa4) : std::string();
    // The g8 (GQA8) program doubles the BASE width, never the f16 width — a
    // 2x of 32 gives 64, which trips the kernel's cluster divisibility guard.
    // Cap the base at 16 so g8 stays valid even under an explicit FA_CL_C=32.
    const int fa_cl_c_g8_base = backend_ctx->fa_c8_cluster > 16 ? 16 : backend_ctx->fa_c8_cluster;
    const std::string fa_cl_c_g8_val = std::to_string(fa_cl_c_g8_base ? fa_cl_c_g8_base * 2 : 16);

    const char * tag = nullptr;
    switch (variant) {
        case FA_VARIANT_F16:             tag = "fa f16";             break;
        case FA_VARIANT_F32:             tag = "fa f32";             break;
        case FA_VARIANT_F32_F16:         tag = "fa f32_f16";         break;
        case FA_VARIANT_Q8_0:            tag = "fa q8_0";            break;
        case FA_VARIANT_Q4_0:            tag = "fa q4_0";            break;
        case FA_VARIANT_F32_F16_SPLIT:   tag = "fa f32_f16 split";   break;
        case FA_VARIANT_Q8_0_SPLIT:      tag = "fa q8_0 split";      break;
        case FA_VARIANT_Q4_0_SPLIT:      tag = "fa q4_0 split";      break;
        default: break;
    }
    std::string opts_q8_int;
    if ((variant == FA_VARIANT_Q8_0 || variant == FA_VARIANT_Q8_0_SPLIT) && !fa_q8_int_qk) {
        opts_q8_int = " -D FA_Q8_INT_QK_OFF";
    }

    // with one kernel per program the main f32_f16 program holds the tile kernel
    const bool fa_split_programs = ggml_opencl_fa_split_programs(backend_ctx) && variant == FA_VARIANT_F32_F16;
    cl_program prog = build_program_from_source_ex_cached(
        backend_ctx, src.c_str(), opts + opts_cl_c_gqa4 + opts_q8_int + (fa_split_programs ? " -D GGML_CL_ONLY=1" : ""),
        /*fatal=*/false, tag, /*bin_size=*/0, backend_ctx->queue);
    if (!prog) return false;

    cl_int err;
    switch (variant) {
        case FA_VARIANT_F16: {
            cl_kernel k, kq1;
            CL_CHECK((k   = clCreateKernel(prog, "flash_attn_f16",    &err), err));
            CL_CHECK((kq1 = clCreateKernel(prog, "flash_attn_f16_q1", &err), err));
            backend_ctx->fa.f16[{dk, dv}]    = k;
            backend_ctx->fa.f16_q1[{dk, dv}] = kq1;
            break;
        }
        case FA_VARIANT_F32: {
            cl_kernel k, kq1;
            CL_CHECK((k   = clCreateKernel(prog, "flash_attn_f32",    &err), err));
            CL_CHECK((kq1 = clCreateKernel(prog, "flash_attn_f32_q1", &err), err));
            backend_ctx->fa.f32[{dk, dv}]    = k;
            backend_ctx->fa.f32_q1[{dk, dv}] = kq1;
            break;
        }
        case FA_VARIANT_F32_F16: {
            cl_kernel kq1;
            // BM-tile prefill kernel is excluded from the decode-only (DK=512)
            // program; only register it for the full build.
            if (!fa_decode_only) {
                cl_kernel k;
                CL_CHECK((k = clCreateKernel(prog, "flash_attn_f32_f16", &err), err));
                backend_ctx->fa.f32_f16[{dk, dv}] = k;
                ggml_opencl_log_fa_kernel_spill(backend_ctx, k, "flash_attn_f32_f16", dk, dv);
            } else if (fa_e17_split) {
                std::string opts_tile = opts;
                opts_tile.replace(opts_tile.find(" -D FA_DECODE_ONLY"), strlen(" -D FA_DECODE_ONLY"), " -D FA_PREFILL_ONLY");
                cl_program prog_tile = build_program_from_source_ex_cached(
                    backend_ctx, src.c_str(), opts_tile + opts_cl_c_gqa4 + opts_q8_int,
                    /*fatal=*/false, "fa f32_f16 prefill", /*bin_size=*/0, backend_ctx->queue);
                if (prog_tile) {
                    cl_kernel k = clCreateKernel(prog_tile, "flash_attn_f32_f16", &err);
                    if (err == CL_SUCCESS) {
                        backend_ctx->fa.f32_f16[{dk, dv}] = k;
                        ggml_opencl_log_fa_kernel_spill(backend_ctx, k, "flash_attn_f32_f16", dk, dv);
                    }
                    clReleaseProgram(prog_tile);
                }
            }
            CL_CHECK((kq1 = ggml_opencl_fa_create_kernel(backend_ctx, prog, src, opts, 2, "flash_attn_f32_f16_q1", &err), err));
            backend_ctx->fa.f32_f16_q1[{dk, dv}] = kq1;
            ggml_opencl_log_fa_kernel_spill(backend_ctx, kq1, "flash_attn_f32_f16_q1", dk, dv);
            cl_kernel k_split = ggml_opencl_fa_create_kernel(backend_ctx, prog, src, opts, 4, "flash_attn_f32_f16_q1_split", &err);
            if (err == CL_SUCCESS) {
                backend_ctx->fa.f32_f16_q1_split[{dk, dv}] = k_split;
                ggml_opencl_log_fa_kernel_spill(backend_ctx, k_split, "flash_attn_f32_f16_q1_split", dk, dv);
            }
            // q1_vec decode kernel (DV-split + subgroup reduce)
            cl_kernel k_q1_vec = ggml_opencl_fa_create_kernel(backend_ctx, prog, src, opts, 3, "flash_attn_f32_f16_q1_vec", &err);
            if (err == CL_SUCCESS) {
                if (ggml_opencl_fa_kernel_fits_wg(backend_ctx, k_q1_vec, 256,
                                                  "flash_attn_f32_f16_q1_vec", dk, dv)) {
                    backend_ctx->fa.f32_f16_q1_vec[{dk, dv}] = k_q1_vec;
                    ggml_opencl_log_fa_kernel_spill(backend_ctx, k_q1_vec, "flash_attn_f32_f16_q1_vec", dk, dv);
                } else {
                    clReleaseKernel(k_q1_vec);
                }
            }
            // q1_lmem decode kernel, reduces through local memory: sub-group reductions are slow on A6x
            static const char * q1_lmem_env = getenv("GGML_OPENCL_FA_Q1_LMEM");
            if (backend_ctx->adreno_gen == ADRENO_GPU_GEN::A6X && !fa_decode_only &&
                !(q1_lmem_env && q1_lmem_env[0] == '0')) {
                const std::string opts_lmem = opts + " -D GGML_CL_ONLY=6";
                cl_program prog_lmem = build_program_from_source_cached_ex(backend_ctx, src.c_str(), opts_lmem,
                    /*fatal=*/false, "fa f32_f16 q1_lmem", backend_ctx->queue);
                if (prog_lmem) {
                    cl_kernel k_q1_lmem = clCreateKernel(prog_lmem, "flash_attn_f32_f16_q1_lmem", &err);
                    if (err == CL_SUCCESS) {
                        if (ggml_opencl_fa_kernel_fits_wg(backend_ctx, k_q1_lmem, 256,
                                                          "flash_attn_f32_f16_q1_lmem", dk, dv,
                                                          src.c_str(), &opts_lmem)) {
                            backend_ctx->fa.f32_f16_q1_lmem[{dk, dv}] = k_q1_lmem;
                            ggml_opencl_log_fa_kernel_spill(backend_ctx, k_q1_lmem, "flash_attn_f32_f16_q1_lmem", dk, dv);
                        } else {
                            clReleaseKernel(k_q1_lmem);
                        }
                    }
                    CL_CHECK(clReleaseProgram(prog_lmem));
                }
            }
            // lmem prefill tile, the kernel lists the shape limits
            // here it is on by default on A6X only, GGML_OPENCL_FA_TILE_LMEM=1 turns it on for A7X / A8X
            static const char * tile_lmem_env = getenv("GGML_OPENCL_FA_TILE_LMEM");
            const bool tile_lmem_on = (tile_lmem_env && tile_lmem_env[0]) ? tile_lmem_env[0] != '0' :
                                      backend_ctx->adreno_gen == ADRENO_GPU_GEN::A6X;
            if (ggml_opencl_fa_use_tile_lmem(backend_ctx, dk) && !fa_decode_only &&
                dk <= 128 && dv <= 128 && dk % 8 == 0 && dv % 8 == 0 &&
                cfg->bm % 32 == 0 && 64 % cfg->bn == 0 &&
                tile_lmem_on) {
                const std::string opts_lmem = opts + " -D GGML_CL_ONLY=7";
                cl_program prog_lmem = build_program_from_source_cached_ex(backend_ctx, src.c_str(), opts_lmem,
                    /*fatal=*/false, "fa f32_f16 lmem", backend_ctx->queue);
                if (prog_lmem) {
                    cl_kernel k_lmem = clCreateKernel(prog_lmem, "flash_attn_f32_f16_lmem", &err);
                    if (err == CL_SUCCESS) {
                        if (ggml_opencl_fa_kernel_fits_wg(backend_ctx, k_lmem, 128,
                                                          "flash_attn_f32_f16_lmem", dk, dv,
                                                          src.c_str(), &opts_lmem)) {
                            backend_ctx->fa.f32_f16_lmem[{dk, dv}] = k_lmem;
                            ggml_opencl_log_fa_kernel_spill(backend_ctx, k_lmem, "flash_attn_f32_f16_lmem", dk, dv);
                        } else {
                            clReleaseKernel(k_lmem);
                        }
                    }
                    CL_CHECK(clReleaseProgram(prog_lmem));
                }
            }
            // KV-head-coalesced vec for high-GQA small models
            cl_kernel k_q1_vec_mq = clCreateKernel(prog, "flash_attn_f32_f16_q1_vec_mq", &err);
            if (err == CL_SUCCESS) {
                if (ggml_opencl_fa_kernel_fits_wg(backend_ctx, k_q1_vec_mq, 256,
                                                  "flash_attn_f32_f16_q1_vec_mq", dk, dv)) {
                    backend_ctx->fa.f32_f16_q1_vec_mq[{dk, dv}] = k_q1_vec_mq;
                    ggml_opencl_log_fa_kernel_spill(backend_ctx, k_q1_vec_mq, "flash_attn_f32_f16_q1_vec_mq", dk, dv);
                } else {
                    clReleaseKernel(k_q1_vec_mq);
                }
            }
            // KV-head-coalesced + flash-decoding split, reuses merge kernel
            cl_kernel k_q1_vec_mq_split = clCreateKernel(prog, "flash_attn_f32_f16_q1_vec_mq_split", &err);
            if (err == CL_SUCCESS) {
                if (ggml_opencl_fa_kernel_fits_wg(backend_ctx, k_q1_vec_mq_split, 256,
                                                  "flash_attn_f32_f16_q1_vec_mq_split", dk, dv)) {
                    backend_ctx->fa.f32_f16_q1_vec_mq_split[{dk, dv}] = k_q1_vec_mq_split;
                    ggml_opencl_log_fa_kernel_spill(backend_ctx, k_q1_vec_mq_split, "flash_attn_f32_f16_q1_vec_mq_split", dk, dv);
                } else {
                    clReleaseKernel(k_q1_vec_mq_split);
                }
            }
            // K-image variant of MQ_GQA=4 split
            cl_kernel k_q1_vec_mq_split_k_img = clCreateKernel(prog, "flash_attn_f32_f16_q1_vec_mq_split_k_img", &err);
            if (err == CL_SUCCESS) {
                if (ggml_opencl_fa_kernel_fits_wg(backend_ctx, k_q1_vec_mq_split_k_img, 256,
                                                  "flash_attn_f32_f16_q1_vec_mq_split_k_img", dk, dv)) {
                    backend_ctx->fa.f32_f16_q1_vec_mq_split_k_img[{dk, dv}] = k_q1_vec_mq_split_k_img;
                    ggml_opencl_log_fa_kernel_spill(backend_ctx, k_q1_vec_mq_split_k_img, "flash_attn_f32_f16_q1_vec_mq_split_k_img", dk, dv);
                } else {
                    clReleaseKernel(k_q1_vec_mq_split_k_img);
                }
            }
            // Cluster-parallel decode variant (opt-in, GGML_OPENCL_FA_C8=1).
            // Best-effort: needs subgroup shuffles + WG cap headroom.
            cl_kernel k_q1_vec_mq_split_c8 = clCreateKernel(prog, "flash_attn_f32_f16_q1_vec_mq_split_c8", &err);
            if (err == CL_SUCCESS) {
                if (ggml_opencl_fa_kernel_fits_wg(backend_ctx, k_q1_vec_mq_split_c8, 256,
                                                  "flash_attn_f32_f16_q1_vec_mq_split_c8", dk, dv)) {
                    backend_ctx->fa.f32_f16_q1_vec_mq_split_c8[{dk, dv}] = k_q1_vec_mq_split_c8;
                    ggml_opencl_log_fa_kernel_spill(backend_ctx, k_q1_vec_mq_split_c8, "flash_attn_f32_f16_q1_vec_mq_split_c8", dk, dv);
                } else {
                    clReleaseKernel(k_q1_vec_mq_split_c8);
                }
            }
            cl_kernel k_merge = ggml_opencl_fa_create_kernel(backend_ctx, prog, src, opts, 5, "flash_attn_f32_merge", &err);
            if (err == CL_SUCCESS) {
                backend_ctx->fa.f32_merge[{dk, dv}] = k_merge;
            }
            // the MQ and local-tile programs are not split per kernel
            if (fa_split_programs) {
                break;
            }
            // Local-tile decode variant (DK=DV=128 only; LT_WG=128).
            // Required WG = 128. Best-effort compile.
            if (dk == 128 && dv == 128) {
                cl_kernel k_lt = clCreateKernel(prog, "flash_attn_f32_f16_q1_local_tile", &err);
                if (err == CL_SUCCESS) {
                    if (ggml_opencl_fa_kernel_fits_wg(backend_ctx, k_lt, 128,
                                                      "flash_attn_f32_f16_q1_local_tile", dk, dv)) {
                        backend_ctx->fa.f32_f16_q1_local_tile[{dk, dv}] = k_lt;
                        ggml_opencl_log_fa_kernel_spill(backend_ctx, k_lt, "flash_attn_f32_f16_q1_local_tile", dk, dv);
                    } else {
                        clReleaseKernel(k_lt);
                    }
                }
                // Hybrid local-tile + MQ + FD-split. MQ_GQA=4 from default
                // compile. Required WG = 64 (1 subgroup).
                cl_kernel k_lmq = clCreateKernel(prog, "flash_attn_f32_f16_q1_local_mq_split", &err);
                if (err == CL_SUCCESS) {
                    if (ggml_opencl_fa_kernel_fits_wg(backend_ctx, k_lmq, 64,
                                                      "flash_attn_f32_f16_q1_local_mq_split", dk, dv)) {
                        backend_ctx->fa.f32_f16_q1_local_mq_split[{dk, dv}] = k_lmq;
                        ggml_opencl_log_fa_kernel_spill(backend_ctx, k_lmq, "flash_attn_f32_f16_q1_local_mq_split", dk, dv);
                    } else {
                        clReleaseKernel(k_lmq);
                    }
                }
            }
            // Second compile of the same source with -DMQ_GQA=8 for the
            // Qwen3-30B-A3B / Qwen3-4B class (GQA=8). Only the two MQ kernels
            // are extracted; everything else is identical to the MQ_GQA=4
            // program above and would just duplicate cache. Compile is
            // best-effort: if the larger __local Q stage (8 Q rows × DK_VEC)
            // doesn't fit or the WG cap drops, the dispatch falls back to
            // the legacy q1_vec path. Mirrors Metal's per-NQPSG template
            // specialization.
            // MQ_GQA=8 doubles per-thread state (o_acc[8][1], m_i[8], l_i[8],
            // slope[8], mask_base[8]) → Adreno's per-kernel WG cap drops from
            // 256 to 192 due to register pressure (measured on Adreno X2).
            // Compile with MQ_NSG=3 / MQ_NSG_SPLIT=3 so the
            // 192-thread cap is sufficient; the kernel's merge loops are
            // already NSG-agnostic.
            // Skip the GQA=8 program entirely for the decode-only (DK=512)
            // build — its MQ kernels are excluded from the source and DK=512
            // has no MQ decode dispatch path, so the second compile would be
            // pure waste (and another OOM risk).
            // FA_MQ_ONLY builds a minimal program with ONLY the 3 vec_mq kernels,
            // so the whole-file compile no longer OOMs the Adreno compiler at
            // DK>=256 (the full MQ_GQA=8 program did — err=-6 on X1 and X2 alike).
            // FA_CL_C=16 for the g8 program: MQ_GQA=8 doubles the c8 kernel's
            // per-lane o_acc, so widen the cluster (16 lanes/position, 4
            // streams) to keep it at 256B/lane and inside the 192-thread cap.
            const std::string opts_g8 = opts + " -D MQ_GQA=8 -D MQ_NSG=3 -D MQ_NSG_SPLIT=3 -D FA_MQ_ONLY -D FA_CL_C=" + fa_cl_c_g8_val;
            cl_program prog_g8 = fa_decode_only ? nullptr : build_program_from_source_ex_cached(
                backend_ctx, src.c_str(), opts_g8,
                /*fatal=*/false, "fa f32_f16 MQ_GQA=8", /*bin_size=*/0, backend_ctx->queue);
            if (prog_g8) {
                ggml_opencl_fa_wg_keep keep;
                const size_t mq_g8_required_wg = 192;  // Q1_WG_SIZE(64) * MQ_NSG_SPLIT(3)
                cl_kernel k_q1_vec_mq_g8 = clCreateKernel(prog_g8, "flash_attn_f32_f16_q1_vec_mq", &err);
                if (err == CL_SUCCESS &&
                    (k_q1_vec_mq_g8 = ggml_opencl_fa_keep_if_fits(keep, backend_ctx, k_q1_vec_mq_g8, mq_g8_required_wg,
                        "flash_attn_f32_f16_q1_vec_mq (g8)", dk, dv, src.c_str(), opts_g8))) {
                    backend_ctx->fa.f32_f16_q1_vec_mq_g8[{dk, dv}] = k_q1_vec_mq_g8;
                    ggml_opencl_log_fa_kernel_spill(backend_ctx, k_q1_vec_mq_g8, "flash_attn_f32_f16_q1_vec_mq_g8", dk, dv);
                }
                cl_kernel k_q1_vec_mq_split_g8 = clCreateKernel(prog_g8, "flash_attn_f32_f16_q1_vec_mq_split", &err);
                if (err == CL_SUCCESS &&
                    (k_q1_vec_mq_split_g8 = ggml_opencl_fa_keep_if_fits(keep, backend_ctx, k_q1_vec_mq_split_g8, mq_g8_required_wg,
                        "flash_attn_f32_f16_q1_vec_mq_split (g8)", dk, dv, src.c_str(), opts_g8))) {
                    backend_ctx->fa.f32_f16_q1_vec_mq_split_g8[{dk, dv}] = k_q1_vec_mq_split_g8;
                    ggml_opencl_log_fa_kernel_spill(backend_ctx, k_q1_vec_mq_split_g8, "flash_attn_f32_f16_q1_vec_mq_split_g8", dk, dv);
                }
                // K-image variant: same MQ_GQA=8 specialization but K is
                // bound as image1d_buffer_t (Adreno texture cache). Only
                // dispatched when GGML_OPENCL_FA_K_IMG=1. Same source, same
                // -DMQ_GQA=8 program, just a different __kernel entry.
                cl_kernel k_q1_vec_mq_split_g8_k_img = clCreateKernel(prog_g8, "flash_attn_f32_f16_q1_vec_mq_split_k_img", &err);
                if (err == CL_SUCCESS &&
                    (k_q1_vec_mq_split_g8_k_img = ggml_opencl_fa_keep_if_fits(keep, backend_ctx, k_q1_vec_mq_split_g8_k_img, mq_g8_required_wg,
                        "flash_attn_f32_f16_q1_vec_mq_split_k_img (g8)", dk, dv, src.c_str(), opts_g8))) {
                    backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_k_img[{dk, dv}] = k_q1_vec_mq_split_g8_k_img;
                    ggml_opencl_log_fa_kernel_spill(backend_ctx, k_q1_vec_mq_split_g8_k_img, "flash_attn_f32_f16_q1_vec_mq_split_g8_k_img", dk, dv);
                }
                // Cluster-parallel decode, MQ_GQA=8 / FA_CL_C=16 specialization.
                // Opt-in, GGML_OPENCL_FA_C8=1.
                cl_kernel k_q1_vec_mq_split_g8_c8 = clCreateKernel(prog_g8, "flash_attn_f32_f16_q1_vec_mq_split_c8", &err);
                if (err == CL_SUCCESS &&
                    (k_q1_vec_mq_split_g8_c8 = ggml_opencl_fa_keep_if_fits(keep, backend_ctx, k_q1_vec_mq_split_g8_c8, mq_g8_required_wg,
                        "flash_attn_f32_f16_q1_vec_mq_split_c8 (g8)", dk, dv, src.c_str(), opts_g8))) {
                    backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_c8[{dk, dv}] = k_q1_vec_mq_split_g8_c8;
                    ggml_opencl_log_fa_kernel_spill(backend_ctx, k_q1_vec_mq_split_g8_c8, "flash_attn_f32_f16_q1_vec_mq_split_g8_c8", dk, dv);
                }
                // Position-parallel block-softmax decode FA (MQ_GQA=8). WG=32=1
                // subgroup; compiled only for DK=DV=128 (DV_VEC==DK_VEC==FA_SG).
                // Env-gated GGML_OPENCL_FA_PPB=1 at dispatch, Intel only. Experimental.
                // Its source needs DK_VEC == FA_SG, so it is not in the Adreno program.
                if (backend_ctx->gpu_family == INTEL && dk == 128 && dv == 128) {
                    cl_kernel k_ppb_g8 = clCreateKernel(prog_g8, "flash_attn_f32_f16_q1_ppb", &err);
                    if (err == CL_SUCCESS) {
                        if (ggml_opencl_fa_kernel_fits_wg(backend_ctx, k_ppb_g8, 32,
                                                          "flash_attn_f32_f16_q1_ppb (g8)", dk, dv)) {
                            backend_ctx->fa.f32_f16_q1_ppb_g8[{dk, dv}] = k_ppb_g8;
                            ggml_opencl_log_fa_kernel_spill(backend_ctx, k_ppb_g8, "flash_attn_f32_f16_q1_ppb", dk, dv);
                        } else {
                            clReleaseKernel(k_ppb_g8);
                        }
                    } else {
                        GGML_LOG_WARN("ggml_opencl: flash_attn_f32_f16_q1_ppb (g8) clCreateKernel failed (err=%d)\n", err);
                    }
                }
                // Wider-WG ppb: 4 subgroups/WG (WG=128), head-split. Env-gated
                // GGML_OPENCL_FA_PPB4=1 at dispatch, Intel only. Experimental.
                if (backend_ctx->gpu_family == INTEL && dk == 128 && dv == 128) {
                    cl_kernel k_ppb4_g8 = clCreateKernel(prog_g8, "flash_attn_f32_f16_q1_ppb4", &err);
                    if (err == CL_SUCCESS) {
                        if (ggml_opencl_fa_kernel_fits_wg(backend_ctx, k_ppb4_g8, 128,
                                                          "flash_attn_f32_f16_q1_ppb4 (g8)", dk, dv)) {
                            backend_ctx->fa.f32_f16_q1_ppb4_g8[{dk, dv}] = k_ppb4_g8;
                            ggml_opencl_log_fa_kernel_spill(backend_ctx, k_ppb4_g8, "flash_attn_f32_f16_q1_ppb4", dk, dv);
                        } else {
                            clReleaseKernel(k_ppb4_g8);
                        }
                    } else {
                        GGML_LOG_WARN("ggml_opencl: flash_attn_f32_f16_q1_ppb4 (g8) clCreateKernel failed (err=%d)\n", err);
                    }
                }
                // Hybrid local-tile + MQ_GQA=8. WG=64 (1 subgroup); the
                // per-kernel WG cap should stay >= 64 even at high reg pressure.
                if (dk == 128 && dv == 128) {
                    cl_kernel k_lmq_g8 = clCreateKernel(prog_g8, "flash_attn_f32_f16_q1_local_mq_split", &err);
                    if (err == CL_SUCCESS &&
                        (k_lmq_g8 = ggml_opencl_fa_keep_if_fits(keep, backend_ctx, k_lmq_g8, 64,
                            "flash_attn_f32_f16_q1_local_mq_split (g8)", dk, dv, src.c_str(), opts_g8))) {
                        backend_ctx->fa.f32_f16_q1_local_mq_split_g8[{dk, dv}] = k_lmq_g8;
                        ggml_opencl_log_fa_kernel_spill(backend_ctx, k_lmq_g8, "flash_attn_f32_f16_q1_local_mq_split_g8", dk, dv);
                    }
                }
                ggml_opencl_fa_cache_unused_program(backend_ctx, src.c_str(), opts_g8, keep.kept, keep.stable);
                clReleaseProgram(prog_g8);
            }
            // dk=64 gqa8 (gpt-oss-class): a C=16 cluster-parallel g8 program.
            // Every lane stays active (DK_VEC=16 = one quartet per cluster
            // lane) and each K/V row is read once for all 8 heads, vs the
            // q1_split fallback's per-head WGs re-reading the same KV 8x.
            // Lighter than the fallback too (840: 784 vs 912 B/WI).
            // The plain mq_split was measured -48% here (48/64 lanes idle) -
            // the cluster layout is the only MQ shape that fits dk=64.
            // Same head split for the GQA4 DK=128 program (Qwen3/Llama/
            // Mistral class), which sits at exactly 512 B/WI. MQ_GQA=2 across two
            // workgroups per KV head halves o_acc/m/l/slope.
            // Default on; opt-out GGML_OPENCL_FA_HS_GQA4=0. Measured X2E +4.8%
            // (Qwen3-4B) / +3.2% (Llama-3-8B), X1E +18.0%, A8X +61/+42/+33% on
            // Qwen3-4B / Llama-3-8B / Mistral-7B; on the A8X it also makes FA-on
            // beat FA-off on this shape for the first time.
            // No device gate: E17 declines FLASH_ATTN_EXT outright, so the kernel is
            // unreachable on the 850. The A7X reaches it since its mixed and quantized
            // FA declines were dropped (#34836); A7X with E031 < .41 has no shuffle FA.
            if (!fa_decode_only && dk == 128 && dv == 128 && ggml_opencl_fa_shuffle_ok(backend_ctx) &&
                !(getenv("GGML_OPENCL_FA_HS_GQA4") && getenv("GGML_OPENCL_FA_HS_GQA4")[0] == '0')) {
                const std::string opts_hs4 = opts +
                    " -D FA_MQ_ONLY -D MQ_GQA=2 -D MQ_NSG=2 -D MQ_NSG_SPLIT=2"
                    " -D FA_CL_C=16 -D FA_HEAD_SUB=2 -D FA_CL_MHRED=1";
                cl_program prog_hs4 = build_program_from_source_ex_cached(
                    backend_ctx, src.c_str(), opts_hs4,
                    /*fatal=*/false, "fa f32_f16 MQ_GQA=2 c16 dk128 headsub2",
                    /*bin_size=*/0, backend_ctx->queue);
                if (prog_hs4) {
                    cl_kernel k = clCreateKernel(prog_hs4, "flash_attn_f32_f16_q1_vec_mq_split_c8", &err);
                    if (err == CL_SUCCESS) {
                        if (ggml_opencl_fa_kernel_fits_wg(backend_ctx, k, 128,
                                                          "flash_attn_f32_f16_q1_vec_mq_split_c8 (hs gqa4)", dk, dv)) {
                            backend_ctx->fa.f32_f16_q1_vec_mq_split_gqa4_hs2[{dk, dv}] = k;
                            ggml_opencl_log_fa_kernel_spill(backend_ctx, k,
                                "flash_attn_f32_f16_q1_vec_mq_split_gqa4_hs2", dk, dv);
                        } else {
                            clReleaseKernel(k);
                        }
                    }
                    clReleaseProgram(prog_hs4);
                }
            }
            if (!fa_decode_only && dk == 64 && dv == 64 && ggml_opencl_fa_shuffle_ok(backend_ctx)) {
                // Fold the 8 per-head cluster butterflies into one halving
                // butterfly: 15 shuffles per KV row instead of 32, with the
                // rounds ordered so each head's summation tree is unchanged
                // (bit-identical scores). Applied at this one build site, so
                // every other program compiles the byte-exact original.
                // Opt-out for diagnosis: GGML_OPENCL_FA_MHRED=0.
                // Tuning knobs for the head-split program (defaults = shipped config).
                static const int fa_head_sub_n = []{
                    const char * e = std::getenv("GGML_OPENCL_FA_HEAD_SUB_N");
                    const int v = (e && e[0]) ? atoi(e) : 2;
                    return (v == 2 || v == 4) ? v : 2;
                }();
                // One subgroup per workgroup. The kernel has a barrier (Q staging),
                // so WG=128 forces two waves co-resident on a CU; WG=64 lets the
                // scheduler pack independent workgroups instead. +1.5/+2.1/+4.4%
                // over MQ_NSG_SPLIT=2 at the same 368 B/WI.
                static const int fa_hs_nsg = []{
                    const char * e = std::getenv("GGML_OPENCL_FA_HS_NSG");
                    const int v = (e && e[0]) ? atoi(e) : 1;
                    return (v == 1 || v == 2) ? v : 1;
                }();
                static const bool mhred_on = []{
                    const char * e = std::getenv("GGML_OPENCL_FA_MHRED");
                    return !(e && e[0] == '0');
                }();
                const std::string opts_g8c16 = opts +
                    " -D FA_MQ_ONLY -D MQ_GQA=8 -D MQ_NSG=2 -D MQ_NSG_SPLIT=2 -D FA_CL_C=16"
                    " -D FA_CL_MASK_BCAST=1" +
                    (mhred_on ? " -D FA_CL_MHRED=1" : "");

                // gqa=8 served by an MQ_GQA=4 kernel across two workgroups per KV
                // head. Halves every per-lane per-head array (o_acc, m_i, l_i,
                // slope) and doubles the grid; costs a 2x KV re-read, which is
                // affordable while the kernel runs at ~34 GB/s against a measured
                // 136 GB/s streaming floor. Probe for the "waves resident per CU"
                // hypothesis -- register footprint is the only mechanism left after
                // spill, workgroup count, MLP and load path were all falsified.
                {
                    const std::string opts_hs2 = opts +
                        " -D FA_MQ_ONLY -D MQ_GQA=" + std::to_string(8 / fa_head_sub_n) +
                        " -D MQ_NSG=" + std::to_string(fa_hs_nsg) +
                        " -D MQ_NSG_SPLIT=" + std::to_string(fa_hs_nsg) +
                        " -D FA_CL_C=16 -D FA_HEAD_SUB=" + std::to_string(fa_head_sub_n) +
                        " -D FA_CL_MASK_BCAST=1" +
                        (mhred_on ? " -D FA_CL_MHRED=1" : "");
                    cl_program prog_hs2 = build_program_from_source_ex_cached(
                        backend_ctx, src.c_str(), opts_hs2,
                        /*fatal=*/false, "fa f32_f16 MQ_GQA=4 c16 dk64 headsub2",
                        /*bin_size=*/0, backend_ctx->queue);
                    if (prog_hs2) {
                        cl_kernel k_hs2 = clCreateKernel(prog_hs2, "flash_attn_f32_f16_q1_vec_mq_split_c8", &err);
                        if (err == CL_SUCCESS) {
                            if (ggml_opencl_fa_kernel_fits_wg(backend_ctx, k_hs2, (size_t)(64 * fa_hs_nsg),
                                                              "flash_attn_f32_f16_q1_vec_mq_split_c8 (hs2)", dk, dv)) {
                                backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_hs2[{dk, dv}] = k_hs2;
                                backend_ctx->fa.fa_hs_wg  = 64 * fa_hs_nsg;
                                backend_ctx->fa.fa_hs_sub = fa_head_sub_n;
                                ggml_opencl_log_fa_kernel_spill(backend_ctx, k_hs2,
                                    "flash_attn_f32_f16_q1_vec_mq_split_g8_hs2", dk, dv);
                            } else {
                                clReleaseKernel(k_hs2);
                            }
                        }
                        clReleaseProgram(prog_hs2);
                    }
                }

                // Same cluster kernel with K read through image1d_buffer_t. The buffer
                // path streams KV at ~22 GB/s while the GEMVs in the same graph reach
                // ~118 GB/s; the texture path is what those GEMVs use. Env-gated until
                // measured.
                const std::string opts_g8c16_kimg = opts_g8c16 + " -D FA_K_IMG";
                cl_program prog_g8c16_kimg = build_program_from_source_ex_cached(
                    backend_ctx, src.c_str(), opts_g8c16_kimg,
                    /*fatal=*/false, "fa f32_f16 MQ_GQA=8 c16 dk64 k_img", /*bin_size=*/0, backend_ctx->queue);
                if (prog_g8c16_kimg) {
                    cl_kernel k_g8c16_kimg = clCreateKernel(prog_g8c16_kimg, "flash_attn_f32_f16_q1_vec_mq_split_c8", &err);
                    if (err == CL_SUCCESS) {
                        if (ggml_opencl_fa_kernel_fits_wg(backend_ctx, k_g8c16_kimg, 128,
                                                          "fa f32_f16 MQ_GQA=8 c16 dk64 k_img", dk, dv)) {
                            backend_ctx->fa.f32_f16_q1_vec_mq_split_gqa_k_img[{dk, dv, 8}] = k_g8c16_kimg;
                            ggml_opencl_log_fa_kernel_spill(backend_ctx, k_g8c16_kimg, "fa f32_f16 MQ_GQA=8 c16 dk64 k_img", dk, dv);
                        } else {
                            clReleaseKernel(k_g8c16_kimg);
                        }
                    }
                    clReleaseProgram(prog_g8c16_kimg);
                }
                cl_program prog_g8c16 = build_program_from_source_ex_cached(
                    backend_ctx, src.c_str(), opts_g8c16,
                    /*fatal=*/false, "fa f32_f16 MQ_GQA=8 c16 dk64", /*bin_size=*/0, backend_ctx->queue);
                if (prog_g8c16) {
                    cl_kernel k_g8c16 = clCreateKernel(prog_g8c16, "flash_attn_f32_f16_q1_vec_mq_split_c8", &err);
                    if (err == CL_SUCCESS) {
                        if (ggml_opencl_fa_kernel_fits_wg(backend_ctx, k_g8c16, 128,
                                                          "fa f32_f16 MQ_GQA=8 c16 dk64", dk, dv)) {
                            backend_ctx->fa.f32_f16_q1_vec_mq_split_gqa[{dk, dv, 8}] = k_g8c16;
                            ggml_opencl_log_fa_kernel_spill(backend_ctx, k_g8c16, "fa f32_f16 MQ_GQA=8 c16 dk64", dk, dv);
                        } else {
                            clReleaseKernel(k_g8c16);
                        }
                    }
                    clReleaseProgram(prog_g8c16);
                }
            }
            // MQ_GQA=2/3 specializations (dk=dv=128 models only): give gqa=2/3
            // models the healthy MQ decode kernel instead of the spilled
            // q1_split fallback (1168 B/WI on DX.50, 192-thread cap).
            if (!fa_decode_only && dk == 128 && dv == 128) {
                for (int gqa_n = 2; gqa_n <= 3; ++gqa_n) {
                    const std::string opts_gn = opts + " -D FA_MQ_ONLY -D MQ_GQA=" + std::to_string(gqa_n);
                    const std::string tag_gn  = "fa f32_f16 MQ_GQA=" + std::to_string(gqa_n);
                    cl_program prog_gn = build_program_from_source_ex_cached(
                        backend_ctx, src.c_str(), opts_gn,
                        /*fatal=*/false, tag_gn.c_str(), /*bin_size=*/0, backend_ctx->queue);
                    if (prog_gn) {
                        cl_kernel k_gn = clCreateKernel(prog_gn, "flash_attn_f32_f16_q1_vec_mq_split", &err);
                        if (err == CL_SUCCESS) {
                            if (ggml_opencl_fa_kernel_fits_wg(backend_ctx, k_gn, 256,
                                                              tag_gn.c_str(), dk, dv)) {
                                backend_ctx->fa.f32_f16_q1_vec_mq_split_gqa[{dk, dv, gqa_n}] = k_gn;
                                ggml_opencl_log_fa_kernel_spill(backend_ctx, k_gn, tag_gn.c_str(), dk, dv);
                            } else {
                                clReleaseKernel(k_gn);
                            }
                        }
                        clReleaseProgram(prog_gn);
                    }
                    // gqa 3 (Llama-3.2-3B): also the cluster kernel, as upstream's mq decode builds it
                    // for this shape (one group per KV head, MQ_NSG 2 x FA_CL_C 16, 128 threads). The
                    // plain MQ_GQA=3 split above falls off with depth: X2-90 tg128 26.2 t/s at depth
                    // 4096, below -fa 0 (32.1). Needs subgroup shuffles; without them the kernel is
                    // absent from the program and the plain one stays.
                    if (gqa_n == 3) {
                        const std::string opts_c8 = opts + " -D FA_MQ_ONLY -D MQ_GQA=3 -D FA_HEAD_SUB=1"
                                                           " -D MQ_NSG=2 -D FA_CL_C=16 -D MQ_NSG_SPLIT=2";
                        cl_program prog_c8 = build_program_from_source_ex_cached(
                            backend_ctx, src.c_str(), opts_c8,
                            /*fatal=*/false, "fa f32_f16 MQ_GQA=3 c16", /*bin_size=*/0, backend_ctx->queue);
                        if (prog_c8) {
                            cl_kernel k_c8 = clCreateKernel(prog_c8, "flash_attn_f32_f16_q1_vec_mq_split_c8", &err);
                            if (err == CL_SUCCESS) {
                                if (ggml_opencl_fa_kernel_fits_wg(backend_ctx, k_c8, 128, "fa f32_f16 MQ_GQA=3 c16", dk, dv)) {
                                    backend_ctx->fa.f32_f16_q1_vec_mq_split_gqa_c8[{dk, dv, 3}] = k_c8;
                                    ggml_opencl_log_fa_kernel_spill(backend_ctx, k_c8, "fa f32_f16 MQ_GQA=3 c16", dk, dv);
                                } else {
                                    clReleaseKernel(k_c8);
                                }
                            }
                            clReleaseProgram(prog_c8);
                        }
                    }
                }
            }
            // gqa=8 at DK=128 served by an MQ_GQA=4 kernel spread over
            // FA_HEAD_SUB workgroups per KV head. That treatment exists only at
            // dk=64 today, and dk=64 is where it turned gpt-oss from a loss into
            // a win. The dk=128 evidence points the same way: every dk=128 model
            // that GAINS from -fa 1 at depth on the X2-90 (Qwen3-4B, Qwen3-8B,
            // Llama-3-8B, +11..17% tg @d8192) runs MQ_GQA=4, and the one that
            // LOSES ~20% there (Qwen3-30B-A3B) is the only dk=128 shape running
            // MQ_GQA=8. Cost is the usual head-split trade: per-lane o_acc/m_i/
            // l_i/slope halve and the grid doubles, paying one extra read of
            // each KV row.
            //
            // Deliberately the GQA4 c8 options plus FA_HEAD_SUB and nothing else
            // -- no MHRED, no mask broadcast -- so a measurement attributes to
            // the head split alone rather than to a bundle.
            // DEFAULT ON; opt out with GGML_OPENCL_FA_G8_HS_DK128=0. No device
            // predicate, matching the gqa 4 / 8 arms it sits beside: all three
            // generations that reach this dispatch were measured and none
            // inverts. Per-op (test-backend-ops perf, dk=128 gqa=8 f16, nb=1),
            // route off -> on:
            //
            //   X2-90       kv4096  552 ->  368 us (+50%)   kv8192 1100 ->  725 (+52%)
            //   840  (A8X)  kv4096 2082 -> 1144 us (+82%)   kv8192 3470 -> 2235 (+55%)
            //   X1-85 (X1E) kv4096 1596 ->  751 us (+112%)  kv8192 3214 -> 1466 (+119%)
            //
            // FLASH_ATTN_EXT is 0 FAIL in both routings on each, matching that
            // device's own unpatched baseline (X2 2696 OK, 840 2699, X1-85 2696).
            // End-to-end is X2-only on purpose: Qwen3-30B-A3B is the fleet's only
            // dk=128 gqa=8 model and neither the 840 (19.5 GB MemAvailable) nor
            // X1-85 (~6 GB per-context cap) can hold it, so the per-op number is
            // what carries the other two generations.
            if (!fa_decode_only && dk == 128 && dv == 128 &&
                ggml_opencl_fa_shuffle_ok(backend_ctx) &&
                !ggml_cl_env_flag_zero("GGML_OPENCL_FA_G8_HS_DK128")) {
                // Two workgroups per KV head (MQ_GQA=4), with the fused multi-head
                // cluster reduce (FA_CL_MHRED: 8 shuffles per KV row instead of 16,
                // same per-head summation order). MQ_GQA=2 has no fused reduce at
                // DK=128, so the head split to 4 that used to win here paid the full
                // reduce on every row and read each row 4 times. Per call, dk=128
                // gqa=8 f16 at kv 4096/8192/16384, FA_HEAD_SUB=4 -> 2 + MHRED:
                //   X2-90  159/310/596 -> 130/246/482 us
                //   840    370/714/1394 -> 316/634/1218 us
                //   X1-85  330/637/1220 -> 282/526/1022 us
                // 2 without MHRED lands in between on all three. Opt out of the
                // fused reduce with GGML_OPENCL_FA_G8_HS_DK128_MHRED=0.
                static const int hs_n = []{
                    const char * e = std::getenv("GGML_OPENCL_FA_G8_HS_DK128_SUB");
                    const int v = (e && e[0]) ? atoi(e) : 2;
                    return (v == 2 || v == 4 || v == 8) ? v : 2;
                }();
                static const bool hs_mhred = !ggml_cl_env_flag_zero("GGML_OPENCL_FA_G8_HS_DK128_MHRED");
                static const int hs_nsg = []{
                    const char * e = std::getenv("GGML_OPENCL_FA_G8_HS_DK128_NSG");
                    const int v = (e && e[0]) ? atoi(e) : 2;
                    return (v >= 1 && v <= 4) ? v : 2;
                }();
                const size_t hs_wg = (size_t) (64 * hs_nsg);
                // Cluster width: the BASE width, not the f16 GQA4-dense one. The two differ only on A8X
                // (16 vs 32), where the 32 that wins f16 GQA4-dense costs this program 36%: Qwen3-30B-A3B
                // on the 840, FA decode GPU time at d4096 28.8 ms/token at 32 vs 18.4 at 16.
                const std::string opts_cl_c_hs = backend_ctx->fa_c8_cluster
                    ? " -D FA_CL_C=" + std::to_string(backend_ctx->fa_c8_cluster) : std::string();
                // V loads hoisted to the top of the c8 loop (FA_CL_VPRE): same arithmetic, the loads no longer wait
                // behind the dot/reduce/exp chain. Qwen3-30B-A3B on X2-90: FA decode -12% per call at kv 8192 and
                // -9% at 32768; tg128 +5.0% @d8192, +8.9% @d32768. Opt out with GGML_OPENCL_FA_VPRE=0.
                static const bool hs_vpre = !ggml_cl_env_flag_zero("GGML_OPENCL_FA_VPRE");
                const std::string opts_hs = opts + (hs_vpre ? " -D FA_CL_VPRE" : "") +
                    (hs_mhred ? " -D FA_CL_MHRED=1" : "") +
                    " -D FA_MQ_ONLY -D MQ_GQA=" + std::to_string(8 / hs_n) +
                    " -D MQ_NSG=" + std::to_string(hs_nsg) +
                    " -D MQ_NSG_SPLIT=" + std::to_string(hs_nsg) +
                    " -D FA_HEAD_SUB=" + std::to_string(hs_n) + opts_cl_c_hs;
                const std::string tag_hs = "fa f32_f16 MQ_GQA=" + std::to_string(8 / hs_n) +
                    " dk128 g8 headsub" + std::to_string(hs_n) + " wg" + std::to_string(hs_wg);
                cl_program prog_hs = build_program_from_source_ex_cached(
                    backend_ctx, src.c_str(), opts_hs,
                    /*fatal=*/false, tag_hs.c_str(), /*bin_size=*/0, backend_ctx->queue);
                if (prog_hs) {
                    cl_kernel k_hs = clCreateKernel(prog_hs, "flash_attn_f32_f16_q1_vec_mq_split_c8", &err);
                    if (err == CL_SUCCESS) {
                        if (ggml_opencl_fa_kernel_fits_wg(backend_ctx, k_hs, hs_wg, tag_hs.c_str(), dk, dv)) {
                            backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_hs2[{dk, dv}]     = k_hs;
                            backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_hs2_wg[{dk, dv}]  = (int) hs_wg;
                            backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_hs2_sub[{dk, dv}] = hs_n;
                            ggml_opencl_log_fa_kernel_spill(backend_ctx, k_hs, tag_hs.c_str(), dk, dv);
                        } else {
                            clReleaseKernel(k_hs);
                        }
                    }
                    clReleaseProgram(prog_hs);
                }
            }
            // NSG_SPLIT=2 programs for the cluster-parallel kernel: its register
            // footprint caps the per-kernel WG at 128 on X2 (< the stock 256/192
            // requirement), so it can never register from the stock programs.
            // With FA_CL_NCL position streams per subgroup, 2 subgroups still
            // carry 16 in-flight rows per WG (baseline WG has 4). FA_MQ_ONLY
            // keeps these compiles minimal; skipped when the stock program c8
            // registered (some other device) or shuffles are absent.
            if (!fa_decode_only && ggml_opencl_fa_shuffle_ok(backend_ctx) &&
                backend_ctx->fa.f32_f16_q1_vec_mq_split_c8.count({dk, dv}) == 0) {
                // Fused multi-head cluster reduce for the GQA4 program too: at
                // DK=128 the cluster kernel sits at exactly 512 B/WI and spends
                // MQ_GQA*log2(FA_CL_C)=16 shuffles per KV row; the halving
                // butterfly does it in 8, bit-identically. Opt-out shares the
                // dk=64 knob.
                static const bool mhred_gqa4_on = []{
                    const char * e = std::getenv("GGML_OPENCL_FA_MHRED");
                    return !(e && e[0] == '0');
                }();
                const std::string opts_c8_ns2 = opts + " -D FA_MQ_ONLY -D MQ_GQA=4 -D MQ_NSG=2 -D MQ_NSG_SPLIT=2" + opts_cl_c_gqa4 +
                    (mhred_gqa4_on ? " -D FA_CL_MHRED=1" : "");
                cl_program prog_c8 = build_program_from_source_ex_cached(
                    backend_ctx, src.c_str(), opts_c8_ns2,
                    /*fatal=*/false, "fa f32_f16 c8 NSG2", /*bin_size=*/0, backend_ctx->queue);
                if (prog_c8) {
                    ggml_opencl_fa_wg_keep keep;
                    cl_kernel k_c8 = clCreateKernel(prog_c8, "flash_attn_f32_f16_q1_vec_mq_split_c8", &err);
                    if (err == CL_SUCCESS) {
                        // WG = MQ_NSG(2) × Q1_WG_SIZE(=FA_SG): 128 Adreno (64), 64 Intel (32).
                        const size_t c8_ns2_wg = backend_ctx->gpu_family == INTEL ? 64 : 128;
                        if ((k_c8 = ggml_opencl_fa_keep_if_fits(keep, backend_ctx, k_c8, c8_ns2_wg,
                                "flash_attn_f32_f16_q1_vec_mq_split_c8 (ns2)", dk, dv, src.c_str(), opts_c8_ns2))) {
                            backend_ctx->fa.f32_f16_q1_vec_mq_split_c8_ns2[{dk, dv}] = k_c8;
                            ggml_opencl_log_fa_kernel_spill(backend_ctx, k_c8, "flash_attn_f32_f16_q1_vec_mq_split_c8_ns2", dk, dv);
                        }
                    }
                    ggml_opencl_fa_cache_unused_program(backend_ctx, src.c_str(), opts_c8_ns2, keep.kept, keep.stable);
                    clReleaseProgram(prog_c8);
                }
            }
            // FA_CL_C=32 g8 program for the DK=DV=256 GQA=8 class
            // (Qwen3.5/3.6-35B-A3B). Only compiled at (256,256): the wide
            // cluster is pointless at DK=128 and underflows below DV=128.
            if (!fa_decode_only && ggml_opencl_fa_shuffle_ok(backend_ctx) &&
                dk == 256 && dv == 256) {
                const std::string opts_g8_c32 = opts + " -D FA_MQ_ONLY -D MQ_GQA=8 -D MQ_NSG=2 -D MQ_NSG_SPLIT=2 -D FA_CL_C=32";
                cl_program prog_g8_c32 = build_program_from_source_ex_cached(
                    backend_ctx, src.c_str(), opts_g8_c32,
                    /*fatal=*/false, "fa f32_f16 c32 g8 d256 NSG2", /*bin_size=*/0, backend_ctx->queue);
                if (prog_g8_c32) {
                    ggml_opencl_fa_wg_keep keep;
                    cl_kernel k_g8_c32 = clCreateKernel(prog_g8_c32, "flash_attn_f32_f16_q1_vec_mq_split_c8", &err);
                    if (err == CL_SUCCESS &&
                        (k_g8_c32 = ggml_opencl_fa_keep_if_fits(keep, backend_ctx, k_g8_c32, 128,
                            "flash_attn_f32_f16_q1_vec_mq_split_c8 (g8 c32 d256)", dk, dv, src.c_str(), opts_g8_c32))) {
                        backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_c32[{dk, dv}] = k_g8_c32;
                        ggml_opencl_log_fa_kernel_spill(backend_ctx, k_g8_c32, "flash_attn_f32_f16_q1_vec_mq_split_g8_c32", dk, dv);
                    }
                    ggml_opencl_fa_cache_unused_program(backend_ctx, src.c_str(), opts_g8_c32, keep.kept, keep.stable);
                    clReleaseProgram(prog_g8_c32);
                }
            }
            if (!fa_decode_only && ggml_opencl_fa_shuffle_ok(backend_ctx) &&
                backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_c8.count({dk, dv}) == 0) {
                const std::string opts_g8_c8_ns2 = opts + " -D FA_MQ_ONLY -D MQ_GQA=8 -D MQ_NSG=2 -D MQ_NSG_SPLIT=2 -D FA_CL_C=" + fa_cl_c_g8_val;
                cl_program prog_g8_c8 = build_program_from_source_ex_cached(
                    backend_ctx, src.c_str(), opts_g8_c8_ns2,
                    /*fatal=*/false, "fa f32_f16 c8 g8 NSG2", /*bin_size=*/0, backend_ctx->queue);
                if (prog_g8_c8) {
                    ggml_opencl_fa_wg_keep keep;
                    cl_kernel k_g8_c8 = clCreateKernel(prog_g8_c8, "flash_attn_f32_f16_q1_vec_mq_split_c8", &err);
                    if (err == CL_SUCCESS &&
                        (k_g8_c8 = ggml_opencl_fa_keep_if_fits(keep, backend_ctx, k_g8_c8, 128,
                            "flash_attn_f32_f16_q1_vec_mq_split_c8 (g8 ns2)", dk, dv, src.c_str(), opts_g8_c8_ns2))) {
                        backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_c8_ns2[{dk, dv}] = k_g8_c8;
                        ggml_opencl_log_fa_kernel_spill(backend_ctx, k_g8_c8, "flash_attn_f32_f16_q1_vec_mq_split_g8_c8_ns2", dk, dv);
                    }
                    ggml_opencl_fa_cache_unused_program(backend_ctx, src.c_str(), opts_g8_c8_ns2, keep.kept, keep.stable);
                    clReleaseProgram(prog_g8_c8);
                }
            }
            // MQ_GQA=1 c8 for the gqa=1 / MHA decode class (Intel only, DK=DV=128).
            // Cluster-parallelism is orthogonal to KV sharing, so the c8 kernel is
            // valid at MQ_GQA=1 (1 Q head/KV head); it replaces the two-pass q1 that
            // otherwise runs at ~13 GFLOPS. o_acc[1][FA_CL_DV] is the smallest of any
            // c8 variant, so the stock WG (MQ_NSG=4 -> 128 on Intel) registers freely.
            if (!fa_decode_only && ggml_opencl_fa_shuffle_ok(backend_ctx) &&
                backend_ctx->gpu_family == INTEL && dk == 128 && dv == 128) {
                const std::string opts_g1_c8 = opts + " -D FA_MQ_ONLY -D MQ_GQA=1";
                cl_program prog_g1_c8 = build_program_from_source_ex_cached(
                    backend_ctx, src.c_str(), opts_g1_c8,
                    /*fatal=*/false, "fa f32_f16 c8 g1 (gqa=1)", /*bin_size=*/0, backend_ctx->queue);
                if (prog_g1_c8) {
                    cl_kernel k_g1_c8 = clCreateKernel(prog_g1_c8, "flash_attn_f32_f16_q1_vec_mq_split_c8", &err);
                    if (err == CL_SUCCESS) {
                        if (ggml_opencl_fa_kernel_fits_wg(backend_ctx, k_g1_c8, 128,
                                                          "flash_attn_f32_f16_q1_vec_mq_split_c8 (g1)", dk, dv)) {
                            backend_ctx->fa.f32_f16_q1_vec_mq_split_g1_c8[{dk, dv}] = k_g1_c8;
                            ggml_opencl_log_fa_kernel_spill(backend_ctx, k_g1_c8, "flash_attn_f32_f16_q1_vec_mq_split_g1_c8", dk, dv);
                        } else {
                            clReleaseKernel(k_g1_c8);
                        }
                    }
                    clReleaseProgram(prog_g1_c8);
                }
            }
            break;
        }
        case FA_VARIANT_Q8_0:
        case FA_VARIANT_Q4_0: {
            const bool is_q8 = variant == FA_VARIANT_Q8_0;
            const std::string base = is_q8 ? "flash_attn_f32_q8_0" : "flash_attn_f32_q4_0";
            const std::string name_q1       = base + "_q1";
            const std::string name_q1_split = base + "_q1_split";
            auto & m_q1       = is_q8 ? backend_ctx->fa.f32_q8_0_q1       : backend_ctx->fa.f32_q4_0_q1;
            auto & m_prefill  = is_q8 ? backend_ctx->fa.f32_q8_0          : backend_ctx->fa.f32_q4_0;
            auto & m_q1_split = is_q8 ? backend_ctx->fa.f32_q8_0_q1_split : backend_ctx->fa.f32_q4_0_q1_split;

            cl_kernel k, kq1;
            CL_CHECK((kq1 = clCreateKernel(prog, name_q1.c_str(), &err), err));
            CL_CHECK((k   = clCreateKernel(prog, base.c_str(),    &err), err));
            m_q1[{dk, dv}]      = kq1;
            m_prefill[{dk, dv}] = k;
            ggml_opencl_log_fa_kernel_spill(backend_ctx, kq1, name_q1.c_str(), dk, dv);
            ggml_opencl_log_fa_kernel_spill(backend_ctx, k,   base.c_str(),    dk, dv);
            cl_kernel k_split = clCreateKernel(prog, name_q1_split.c_str(), &err);
            if (err == CL_SUCCESS) {
                m_q1_split[{dk, dv}] = k_split;
                ggml_opencl_log_fa_kernel_spill(backend_ctx, k_split, name_q1_split.c_str(), dk, dv);
            }

            // DV-split decode variant (q1_vec)
            auto & m_q1_vec = is_q8 ? backend_ctx->fa.f32_q8_0_q1_vec : backend_ctx->fa.f32_q4_0_q1_vec;
            const std::string name_q1_vec = name_q1 + "_vec";
            cl_kernel k_q1_vec = clCreateKernel(prog, name_q1_vec.c_str(), &err);
            if (err == CL_SUCCESS) {
                if (ggml_opencl_fa_kernel_fits_wg(backend_ctx, k_q1_vec, 256,
                                                  name_q1_vec.c_str(), dk, dv)) {
                    m_q1_vec[{dk, dv}] = k_q1_vec;
                    ggml_opencl_log_fa_kernel_spill(backend_ctx, k_q1_vec, name_q1_vec.c_str(), dk, dv);
                } else {
                    clReleaseKernel(k_q1_vec);
                }
            }

            // KV-head-coalesced + flash-decoding split
            auto & m_mq_split = is_q8 ? backend_ctx->fa.f32_q8_0_q1_vec_mq_split
                                      : backend_ctx->fa.f32_q4_0_q1_vec_mq_split;
            const std::string name_mq_split = name_q1 + "_vec_mq_split";
            cl_kernel k_q1_vec_mq_split = clCreateKernel(prog, name_mq_split.c_str(), &err);
            if (err == CL_SUCCESS) {
                if (ggml_opencl_fa_kernel_fits_wg(backend_ctx, k_q1_vec_mq_split, 256,
                                                  name_mq_split.c_str(), dk, dv)) {
                    m_mq_split[{dk, dv}] = k_q1_vec_mq_split;
                    ggml_opencl_log_fa_kernel_spill(backend_ctx, k_q1_vec_mq_split, name_mq_split.c_str(), dk, dv);
                } else {
                    clReleaseKernel(k_q1_vec_mq_split);
                }
            }
            if (!backend_ctx->fa.f32_merge.count({dk, dv})) {
                cl_kernel k_merge = clCreateKernel(prog, "flash_attn_f32_merge", &err);
                if (err == CL_SUCCESS) {
                    backend_ctx->fa.f32_merge[{dk, dv}] = k_merge;
                }
            }
            // Second compile with MQ_GQA=8 / MQ_NSG=3 / MQ_NSG_SPLIT=3 for the
            // Qwen3-30B-A3B / Qwen3-4B class. WG cap at MQ_GQA=8 drops to 192
            // on Adreno X2 due to register pressure; NSG=3 matches. Best-effort;
            // falls back to the legacy q1 path at dispatch if missing.
            auto & m_mq_split_g8 = is_q8 ? backend_ctx->fa.f32_q8_0_q1_vec_mq_split_g8
                                         : backend_ctx->fa.f32_q4_0_q1_vec_mq_split_g8;
            const std::string opts_mq_g8 = opts + " -D MQ_GQA=8 -D MQ_NSG=3 -D MQ_NSG_SPLIT=3" + opts_q8_int;
            cl_program prog_mq_g8 = build_program_from_source_ex_cached(
                backend_ctx, src.c_str(), opts_mq_g8,
                /*fatal=*/false, is_q8 ? "fa q8_0 MQ_GQA=8" : "fa q4_0 MQ_GQA=8",
                /*bin_size=*/0, backend_ctx->queue);
            if (prog_mq_g8) {
                ggml_opencl_fa_wg_keep keep;
                const size_t mq_g8_required_wg = 192;
                cl_kernel k_g8 = clCreateKernel(prog_mq_g8, name_mq_split.c_str(), &err);
                if (err == CL_SUCCESS &&
                    (k_g8 = ggml_opencl_fa_keep_if_fits(keep, backend_ctx, k_g8, mq_g8_required_wg,
                        name_mq_split.c_str(), dk, dv, src.c_str(), opts_mq_g8))) {
                    m_mq_split_g8[{dk, dv}] = k_g8;
                    ggml_opencl_log_fa_kernel_spill(backend_ctx, k_g8, name_mq_split.c_str(), dk, dv);
                }
                ggml_opencl_fa_cache_unused_program(backend_ctx, src.c_str(), opts_mq_g8, keep.kept, keep.stable);
                clReleaseProgram(prog_mq_g8);
            }
            // MQ_GQA=2/3 specializations (q8_0, dk=dv=128): replace the
            // spilled q1_split fallback for gqa=2/3 models.
            if (is_q8 && dk == 128 && dv == 128) {
                for (int gqa_n = 2; gqa_n <= 3; ++gqa_n) {
                    const std::string opts_gn = opts + " -D MQ_GQA=" + std::to_string(gqa_n) + opts_q8_int;
                    const std::string tag_gn  = "fa q8_0 MQ_GQA=" + std::to_string(gqa_n);
                    cl_program prog_gn = build_program_from_source_ex_cached(
                        backend_ctx, src.c_str(), opts_gn,
                        /*fatal=*/false, tag_gn.c_str(), /*bin_size=*/0, backend_ctx->queue);
                    if (prog_gn) {
                        cl_kernel k_gn = clCreateKernel(prog_gn, name_mq_split.c_str(), &err);
                        if (err == CL_SUCCESS) {
                            if (ggml_opencl_fa_kernel_fits_wg(backend_ctx, k_gn, 256,
                                                              tag_gn.c_str(), dk, dv)) {
                                backend_ctx->fa.f32_q8_0_q1_vec_mq_split_gqa[{dk, dv, gqa_n}] = k_gn;
                                ggml_opencl_log_fa_kernel_spill(backend_ctx, k_gn, tag_gn.c_str(), dk, dv);
                            } else {
                                clReleaseKernel(k_gn);
                            }
                        }
                        clReleaseProgram(prog_gn);
                    }
                }
            }
            // GQA=4 cluster-parallel program (NSG_SPLIT=2 / WG=128)
            if (ggml_opencl_fa_shuffle_ok(backend_ctx)) {
                auto & m_c8_gqa4 = is_q8 ? backend_ctx->fa.f32_q8_0_q1_vec_mq_split_c8
                                         : backend_ctx->fa.f32_q4_0_q1_vec_mq_split_c8;
                const std::string name_c8_gqa4 = name_q1 + "_vec_mq_split_c8";
                const std::string opts_c8_gqa4 = opts + " -D MQ_GQA=4 -D MQ_NSG=2 -D MQ_NSG_SPLIT=2" + opts_cl_c_gqa4 + opts_q8_int;
                cl_program prog_c8_gqa4 = build_program_from_source_ex_cached(
                    backend_ctx, src.c_str(), opts_c8_gqa4,
                    /*fatal=*/false, is_q8 ? "fa q8_0 c8 GQA4 NSG2" : "fa q4_0 c8 GQA4 NSG2",
                    /*bin_size=*/0, backend_ctx->queue);
                if (prog_c8_gqa4) {
                    ggml_opencl_fa_wg_keep keep;
                    cl_kernel k_c8_gqa4 = clCreateKernel(prog_c8_gqa4, name_c8_gqa4.c_str(), &err);
                    if (err == CL_SUCCESS &&
                        (k_c8_gqa4 = ggml_opencl_fa_keep_if_fits(keep, backend_ctx, k_c8_gqa4, 128,
                            name_c8_gqa4.c_str(), dk, dv, src.c_str(), opts_c8_gqa4))) {
                        m_c8_gqa4[{dk, dv}] = k_c8_gqa4;
                        ggml_opencl_log_fa_kernel_spill(backend_ctx, k_c8_gqa4, name_c8_gqa4.c_str(), dk, dv);
                    }
                    ggml_opencl_fa_cache_unused_program(backend_ctx, src.c_str(), opts_c8_gqa4, keep.kept, keep.stable);
                    clReleaseProgram(prog_c8_gqa4);
                }
            }
            // Cluster-parallel q8_0 GQA8 decode kernel. gpt-oss-class shapes
            // (dk=dv=64, gqa=8) had no q8_0 MQ route at all: every q8_0 gqa8 gate
            // required dk=128, so quantizing the KV cache dropped the model from
            // the C=16 f16 cluster kernel onto the spilled scalar q1_split. Same
            // FA_CL_C as the f16 dk=64 program -- at DK_VEC=16 a width of 8 would
            // double the per-lane o_acc for MQ_GQA=8.
            // These q8_0 GQA8 c16 programs are also built at dk=dv=128 (Qwen3-30B-A3B with a q8_0 KV cache), which
            // otherwise decodes on the older non-cluster f32_q8_0_q1_vec_mq_split_g8 kernel: X2-90 tg128 9.10 -> 24.16
            // @d8192 and 3.23 -> 10.68 @d32768. Opt out with GGML_OPENCL_FA_Q8_C8_DK128=0.
            static const bool q8_c8_dk128 = !ggml_cl_env_flag_zero("GGML_OPENCL_FA_Q8_C8_DK128");
            if (is_q8 && ((dk == 64 && dv == 64) || (q8_c8_dk128 && dk == 128 && dv == 128)) &&
                ggml_opencl_fa_shuffle_ok(backend_ctx)) {
                // Timing probes for the q8_0-vs-f16 decode gap. Numerically
                // WRONG -- they delete a load and keep everything else -- so
                // they measure where the gap lives, they do not ship.
                //   GGML_OPENCL_FA_Q8_PROBE=noscale  drop the per-lane scale load
                //   GGML_OPENCL_FA_Q8_PROBE=nodeq    drop the KV read entirely
                static const char * q8_probe = getenv("GGML_OPENCL_FA_Q8_PROBE");
                std::string opts_q8_probe;
                if (q8_probe != nullptr) {
                    if (strcmp(q8_probe, "noscale") == 0) {
                        opts_q8_probe = " -D FA_Q8_PROBE_NOSCALE";
                    } else if (strcmp(q8_probe, "nodeq") == 0) {
                        opts_q8_probe = " -D FA_Q8_PROBE_NODEQ";
                    } else if (strcmp(q8_probe, "nomask") == 0) {
                        opts_q8_probe = " -D FA_Q8_PROBE_NOMASK";
                    }
                }
                // The f16 g8/c16 program has carried FA_CL_MHRED since the
                // gpt-oss FD round; this fork never got it, and the shuffle
                // chain it removes is what this kernel is actually spending its
                // time on -- deleting the KV read outright (FA_Q8_PROBE=nodeq)
                // still left it behind f16, so the gap is not the dequant.
                // Opt out with GGML_OPENCL_FA_Q8_MHRED=0.
                static const bool q8_mhred_on = []{
                    const char * e = getenv("GGML_OPENCL_FA_Q8_MHRED");
                    return !(e && e[0] == '0');
                }();
                // Mask broadcast + hoist. The mask was read inside the per-head
                // score loop, after the cluster reduce: deleting it outright
                // (FA_Q8_PROBE=nomask) measured +8.8/+14.0% at d4096/d8192,
                // which is the entire remaining deficit against f16.
                // GGML_OPENCL_FA_Q8_MASK_BCAST=0 opts out.
                static const bool q8_maskb_on = []{
                    const char * e = getenv("GGML_OPENCL_FA_Q8_MASK_BCAST");
                    return !(e && e[0] == '0');
                }();
                const std::string opts_q8_maskb =
                    q8_maskb_on ? " -D FA_CL_MASK_BCAST=1" : "";
                // Stage the mask a subgroup-block at a time: over FA_CL_C
                // iterations the clusters touch Q1_WG_SIZE consecutive
                // positions, so one coalesced load plus shuffles replaces
                // FA_CL_C scattered ones. Needs the broadcast path (that is
                // what makes the value one-per-position). Costs no LDS, which
                // matters because this kernel is occupancy-bound.
                // GGML_OPENCL_FA_Q8_MASK_SG=0 opts out.
                static const bool q8_masksg_on = []{
                    const char * e = getenv("GGML_OPENCL_FA_Q8_MASK_SG");
                    return !(e && e[0] == '0');
                }();
                // The staging uses the indexed KHR sub_group_shuffle. Without it the c16 programs are not
                // built: the broadcast mask without the staging got sinks wrong on the 740 (q8_0 dk64 GQA8
                // decode), so those shapes take the other q8_0 kernels, as when the staging failed to compile.
                const bool q8_c16_ok = !(q8_maskb_on && q8_masksg_on) || ggml_opencl_fa_indexed_shuffle_ok(backend_ctx);
                const std::string opts_q8_masksg =
                    (q8_maskb_on && q8_masksg_on) ? " -D FA_CL_MASK_SG=1" : "";
                const std::string opts_q8_g8c16 = opts +
                    " -D MQ_GQA=8 -D MQ_NSG=2 -D MQ_NSG_SPLIT=2 -D FA_CL_C=16" +
                    (q8_mhred_on ? " -D FA_CL_MHRED=1" : "") + opts_q8_maskb + opts_q8_masksg +
                    opts_q8_int + opts_q8_probe;
                cl_program prog_q8_g8c16 = !q8_c16_ok ? nullptr : build_program_from_source_ex_cached(
                    backend_ctx, src.c_str(), opts_q8_g8c16,
                    /*fatal=*/false, "fa q8_0 c16 GQA8 dk64", /*bin_size=*/0, backend_ctx->queue);
                if (prog_q8_g8c16) {
                    cl_kernel k = clCreateKernel(prog_q8_g8c16, "flash_attn_f32_q8_0_q1_vec_mq_split_c8", &err);
                    if (err == CL_SUCCESS) {
                        if (ggml_opencl_fa_kernel_fits_wg(backend_ctx, k, 128,
                                                          "flash_attn_f32_q8_0_q1_vec_mq_split_c8 (g8 c16)", dk, dv)) {
                            backend_ctx->fa.f32_q8_0_q1_vec_mq_split_g8_c8[{dk, dv}] = k;
                            ggml_opencl_log_fa_kernel_spill(backend_ctx, k,
                                "flash_attn_f32_q8_0_q1_vec_mq_split_g8_c8", dk, dv);
                        } else {
                            clReleaseKernel(k);
                        }
                    }
                    clReleaseProgram(prog_q8_g8c16);
                }
                // Head-split sibling: FA_HEAD_SUB=2 runs the gqa=8 shape as two
                // MQ_GQA=4 workgroups per KV head. The measured reason to want
                // it -- the q8 g8/c16 kernel reports private_mem 592 B/WI where
                // the f16 head-split kernel for the same dk=64 gqa8 shape is at
                // 368, and that occupancy gap is what the FA_Q8_PROBE=nodeq
                // ceiling pinned the deficit on. Costs one extra read of each
                // KV row. Opt out with GGML_OPENCL_FA_Q8_HEAD_SUB=0.
                static const bool q8_hs_on = []{
                    const char * e = getenv("GGML_OPENCL_FA_Q8_HEAD_SUB");
                    return !(e && e[0] == '0');
                }();
                if (q8_hs_on && q8_c16_ok) {
                    // dk=64 keeps FA_HEAD_SUB=2; dk=128 starts at 4, the measured optimum of the f16 dk128 GQA8
                    // head-split program (GGML_OPENCL_FA_Q8_HS_DK128_SUB = 2/4/8 overrides).
                    static const int q8_hs_dk128_sub = []{
                        const char * e = std::getenv("GGML_OPENCL_FA_Q8_HS_DK128_SUB");
                        const int v = (e && e[0]) ? atoi(e) : 4;
                        return (v == 2 || v == 4 || v == 8) ? v : 4;
                    }();
                    const int q8_hs_n = dk == 128 ? q8_hs_dk128_sub : 2;
                    // V loads hoisted to the top of the loop in the head-split program (FA_CL_VPRE): same
                    // arithmetic, no longer behind the dot/reduce/exp chain. X2-90 tg64, q8_0 KV: Qwen3-30B-A3B
                    // (dk=128) +6.9% @d8192, +10.1% @d32768; gpt-oss-20b (dk=64) +4.1% @d16384, +6.0% @d32768.
                    // Opt out with GGML_OPENCL_FA_Q8_VPRE=0.
                    static const bool q8_vpre = !ggml_cl_env_flag_zero("GGML_OPENCL_FA_Q8_VPRE");
                    const std::string opts_q8_hs2 = opts + (q8_vpre ? " -D FA_CL_VPRE" : "") +
                        " -D MQ_GQA=" + std::to_string(8 / q8_hs_n) + " -D MQ_NSG=2 -D MQ_NSG_SPLIT=2 -D FA_CL_C=16"
                        " -D FA_HEAD_SUB=" + std::to_string(q8_hs_n) +
                        (q8_mhred_on ? " -D FA_CL_MHRED=1" : "") + opts_q8_maskb + opts_q8_masksg +
                        opts_q8_int + opts_q8_probe;
                    cl_program prog_q8_hs2 = build_program_from_source_ex_cached(
                        backend_ctx, src.c_str(), opts_q8_hs2,
                        /*fatal=*/false, "fa q8_0 c16 GQA4 hs2 dk64", /*bin_size=*/0, backend_ctx->queue);
                    if (prog_q8_hs2) {
                        cl_kernel k_hs = clCreateKernel(prog_q8_hs2, "flash_attn_f32_q8_0_q1_vec_mq_split_c8", &err);
                        if (err == CL_SUCCESS) {
                            if (ggml_opencl_fa_kernel_fits_wg(backend_ctx, k_hs, 128,
                                                              "flash_attn_f32_q8_0_q1_vec_mq_split_c8 (hs2)", dk, dv)) {
                                backend_ctx->fa.f32_q8_0_q1_vec_mq_split_g8_c8_hs2[{dk, dv}] = k_hs;
                                backend_ctx->fa.f32_q8_0_q1_vec_mq_split_g8_c8_hs2_sub[{dk, dv}] = q8_hs_n;
                                ggml_opencl_log_fa_kernel_spill(backend_ctx, k_hs,
                                    "flash_attn_f32_q8_0_q1_vec_mq_split_g8_c8_hs2", dk, dv);
                            } else {
                                clReleaseKernel(k_hs);
                            }
                        }
                        clReleaseProgram(prog_q8_hs2);
                    }
                }
            }
            // Cluster-parallel q4_0 decode kernel
            if (!is_q8 && ggml_opencl_fa_shuffle_ok(backend_ctx)) {
                const std::string opts_c8 = opts + " -D MQ_GQA=8 -D MQ_NSG=2 -D MQ_NSG_SPLIT=2";
                cl_program prog_c8 = build_program_from_source_ex_cached(
                    backend_ctx, src.c_str(), opts_c8,
                    /*fatal=*/false, "fa q4_0 c8 NSG2", /*bin_size=*/0, backend_ctx->queue);
                if (prog_c8) {
                    ggml_opencl_fa_wg_keep keep;
                    cl_kernel k_c8 = clCreateKernel(prog_c8, "flash_attn_f32_q4_0_q1_vec_mq_split_c8", &err);
                    if (err == CL_SUCCESS &&
                        (k_c8 = ggml_opencl_fa_keep_if_fits(keep, backend_ctx, k_c8, 128,
                            "flash_attn_f32_q4_0_q1_vec_mq_split_c8 (g8 ns2)", dk, dv, src.c_str(), opts_c8))) {
                        backend_ctx->fa.f32_q4_0_q1_vec_mq_split_g8_c8[{dk, dv}] = k_c8;
                        ggml_opencl_log_fa_kernel_spill(backend_ctx, k_c8, "flash_attn_f32_q4_0_q1_vec_mq_split_g8_c8", dk, dv);
                    }
                    ggml_opencl_fa_cache_unused_program(backend_ctx, src.c_str(), opts_c8, keep.kept, keep.stable);
                    clReleaseProgram(prog_c8);
                }
            }
            break;
        }
        case FA_VARIANT_F32_F16_SPLIT: {
            cl_kernel k;
            CL_CHECK((k = clCreateKernel(prog, "flash_attn_f32_f16", &err), err));
            // without the shuffle reductions the split tile may not fit its work-group
            if (!ggml_opencl_fa_kernel_fits_wg(backend_ctx, k, cfg->bm * cfg->n_split,
                                               "flash_attn_f32_f16 split", dk, dv)) {
                clReleaseKernel(k);
                break;
            }
            backend_ctx->fa.f32_f16_split[{dk, dv}]               = k;
            backend_ctx->fa.f32_f16_split_wg_size[{dk, dv}]       = cfg->bm * cfg->n_split;
            backend_ctx->fa.f32_f16_split_nkv_threshold[{dk, dv}] = cfg->nkv_split_threshold;

            // BM tile + flash-decoding KV split (see FA_TILE_KSPLIT in the .cl).
            // Opt-in while it is being measured, so the default build pays
            // neither the extra compile nor a routing change. The non-shuffle
            // N_SPLIT>1 epilogue keeps m/l in local memory rather than in every
            // lane, which the partial emit cannot use, so require shuffle.
            static const bool tile_ksplit_build = ggml_cl_env_flag("GGML_OPENCL_FA_TILE_KSPLIT");
            if (tile_ksplit_build && ggml_opencl_fa_shuffle_ok(backend_ctx) &&
                backend_ctx->fa.f32_f16_ksplit.count(dk_dv) == 0) {
                const std::string opts_ks = opts +
                    " -D FA_TILE_KSPLIT=1 -D FA_TILE_NAME=flash_attn_f32_f16_ksplit";
                cl_program prog_ks = build_program_from_source_ex_cached(
                    backend_ctx, src.c_str(), opts_ks,
                    /*fatal=*/false, "fa f32_f16 tile ksplit", /*bin_size=*/0, backend_ctx->queue);
                if (prog_ks) {
                    cl_int err_ks;
                    cl_kernel k_ks = clCreateKernel(prog_ks, "flash_attn_f32_f16_ksplit", &err_ks);
                    if (err_ks == CL_SUCCESS) {
                        if (ggml_opencl_fa_kernel_fits_wg(backend_ctx, k_ks, cfg->bm * cfg->n_split,
                                                          "flash_attn_f32_f16_ksplit", dk, dv)) {
                            backend_ctx->fa.f32_f16_ksplit[dk_dv] = k_ks;
                            ggml_opencl_log_fa_kernel_spill(backend_ctx, k_ks,
                                "flash_attn_f32_f16_ksplit", dk, dv);
                        } else {
                            clReleaseKernel(k_ks);
                        }
                    }
                    clReleaseProgram(prog_ks);
                }
            }
            break;
        }
        case FA_VARIANT_Q8_0_SPLIT:
        case FA_VARIANT_Q4_0_SPLIT: {
            const bool is_q8 = variant == FA_VARIANT_Q8_0_SPLIT;
            cl_kernel k;
            CL_CHECK((k = clCreateKernel(prog, is_q8 ? "flash_attn_f32_q8_0" : "flash_attn_f32_q4_0", &err), err));
            auto & split        = is_q8 ? backend_ctx->fa.f32_q8_0_split               : backend_ctx->fa.f32_q4_0_split;
            auto & split_wg     = is_q8 ? backend_ctx->fa.f32_q8_0_split_wg_size        : backend_ctx->fa.f32_q4_0_split_wg_size;
            auto & split_bm     = is_q8 ? backend_ctx->fa.f32_q8_0_split_bm             : backend_ctx->fa.f32_q4_0_split_bm;
            auto & split_thresh = is_q8 ? backend_ctx->fa.f32_q8_0_split_nkv_threshold  : backend_ctx->fa.f32_q4_0_split_nkv_threshold;
            split[{dk, dv}]        = k;
            split_wg[{dk, dv}]     = cfg->bm * cfg->n_split;
            split_bm[{dk, dv}]     = cfg->bm;
            split_thresh[{dk, dv}] = 0;  // quant prefill: always split
            break;
        }
        default:
            break;
    }
    CL_CHECK(clReleaseProgram(prog));
    return true;
}

// Compile a quant FA split kernel with a hand-picked (BLOCK_M, N_SPLIT) that
// overrides the default fa_dims tuning, for the DK values where the default
// N_SPLIT is degenerate for quant prefill:
//   DK=256: default N_SPLIT=16 leaves DK/32=8 blocks -> 0 blocks/split.
//           Override N_SPLIT=8 (1 block/split), BLOCK_M=16.
//   DK=96 : DK/32 = 3 blocks, not divisible by the default N_SPLIT=2 ->
//           override N_SPLIT=3. BLOCK_M must be 16, not 32: the N_SPLIT=3
//           QK-partial reduction uses sub_group_shuffle, so all 3 split
//           threads of a query must land in one subgroup — WG_SIZE =
//           BLOCK_M*N_SPLIT must be <= the 64-lane Adreno subgroup (16*3=48).
static bool ggml_opencl_ensure_fa_quant_split_override(
        ggml_backend_opencl_context * backend_ctx,
        int dk, int dv, int quant_bm, int quant_n_split, bool is_q8_0
) {
    const std::pair<int, int> dk_dv = {dk, dv};
    if (is_q8_0 && backend_ctx->fa.f32_q8_0_split.count(dk_dv)) {
        return true;
    }
    if (!is_q8_0 && backend_ctx->fa.f32_q4_0_split.count(dk_dv)) {
        return true;
    }
    // A non-power-of-2 N_SPLIT reduces with the indexed KHR sub_group_shuffle.
    if ((quant_n_split & (quant_n_split - 1)) != 0 && !ggml_opencl_fa_indexed_shuffle_ok(backend_ctx)) {
        return false;
    }
    // Without the KHR shuffle the N_SPLIT=3 split sums through local memory. That is
    // faster than the non-split kernel on A7X only; on A6X it is slower.
    if (backend_ctx->gpu_family == ADRENO && quant_n_split == 3 && !backend_ctx->has_khr_subgroup_shuffle &&
        backend_ctx->adreno_gen != ADRENO_GPU_GEN::A7X) {
        return false;
    }

    const ggml_opencl_fa_variant variant = is_q8_0 ? FA_VARIANT_Q8_0_SPLIT : FA_VARIANT_Q4_0_SPLIT;
    const auto attempt_key = std::make_pair(variant, dk_dv);
    if (backend_ctx->fa.variant_attempted.count(attempt_key)) {
        return false;
    }

    backend_ctx->fa.variant_attempted.insert(attempt_key);

    std::string shuffle_opts;
    if (ggml_opencl_fa_shuffle_ok(backend_ctx)) {
        shuffle_opts = backend_ctx->has_qcom_subgroup_shuffle
            ? " -D cl_qcom_subgroup_shuffle=1"
            : " -D cl_khr_subgroup_shuffle=1";
    }
    const ggml_opencl_fa_dim * cfg = nullptr;
    for (const auto & d : g_opencl_fa_dims) {
        if (d.dk == dk && d.dv == dv) {
            cfg = &d; break;
        }
    }
    if (cfg == nullptr) {
        return false;
    }

    // BLK_PREPASS_BM is the prepass-kernel BLOCK_M, needed so the quant kernel
    // indexes the blk[] classification buffer correctly.
    std::string opts = backend_ctx->kernel_compile_opts + shuffle_opts +
        " -D DK=" + std::to_string(dk) +
        " -D DV=" + std::to_string(dv) +
        " -D BLOCK_M=" + std::to_string(quant_bm) +
        " -D BLOCK_N=" + std::to_string(cfg->bn) +
        " -D N_SPLIT=" + std::to_string(quant_n_split) +
        " -D BLK_PREPASS_BM=" + std::to_string(cfg->bm);

    const std::string src = ggml_opencl_fa_kernel_src(variant);
    if (src.empty()) {
        return false;
    }

    const std::string tag = std::string("fa ") + (is_q8_0 ? "q8_0" : "q4_0") +
        " split DK=" + std::to_string(dk);
    cl_program prog = build_program_from_source_ex_cached(
        backend_ctx, src.c_str(), opts,
        /*fatal=*/false, tag.c_str(), /*bin_size=*/0, backend_ctx->queue);
    if (!prog) return false;
    cl_int err;
    cl_kernel k;
    if (is_q8_0) {
        CL_CHECK((k = clCreateKernel(prog, "flash_attn_f32_q8_0", &err), err));
        backend_ctx->fa.f32_q8_0_split[dk_dv]                = k;
        backend_ctx->fa.f32_q8_0_split_wg_size[dk_dv]        = quant_bm * quant_n_split;
        backend_ctx->fa.f32_q8_0_split_bm[dk_dv]             = quant_bm;
        backend_ctx->fa.f32_q8_0_split_nkv_threshold[dk_dv]  = 0;
    } else {
        CL_CHECK((k = clCreateKernel(prog, "flash_attn_f32_q4_0", &err), err));
        backend_ctx->fa.f32_q4_0_split[dk_dv]                = k;
        backend_ctx->fa.f32_q4_0_split_wg_size[dk_dv]        = quant_bm * quant_n_split;
        backend_ctx->fa.f32_q4_0_split_bm[dk_dv]             = quant_bm;
        backend_ctx->fa.f32_q4_0_split_nkv_threshold[dk_dv]  = 0;
    }
    CL_CHECK(clReleaseProgram(prog));
    return true;
}

// Resolve the source buffer + strides for an FA KV tensor: keep the
// caller-supplied AoS buffer if non-NULL, else fall back to tensor->extra.
static void ggml_cl_flash_attn_resolve_src(
        const ggml_tensor * tensor,
        cl_mem &   buf,
        cl_ulong & offset,
        cl_ulong & nb1,
        cl_ulong & nb2,
        cl_ulong & nb3) {
    if (buf != NULL) {
        return;
    }
    ggml_tensor_extra_cl * extra = (ggml_tensor_extra_cl *) tensor->extra;
    GGML_ASSERT(extra && extra->data_device);
    buf    = extra->data_device;
    offset = extra->offset + tensor->view_offs;
    nb1    = tensor->nb[1];
    nb2    = tensor->nb[2];
    nb3    = tensor->nb[3];
}

// Read a (possibly strided-view) tensor from device into a tight host buffer.
// dim 0 is always tight; a strided view is gathered row-by-row.
static void ggml_cl_flash_attn_read_tensor_host(
        ggml_backend_opencl_context * backend_ctx,
        const ggml_tensor *           tensor,
        cl_mem src_buffer, cl_ulong src_offset,
        cl_ulong src_nb1, cl_ulong src_nb2, cl_ulong src_nb3,
        size_t row_bytes, void * dst, size_t total_bytes
) {
    const bool contiguous_layout =
        src_nb1 == row_bytes &&
        src_nb2 == row_bytes * (cl_ulong) tensor->ne[1] &&
        src_nb3 == src_nb2   * (cl_ulong) tensor->ne[2];

    if (contiguous_layout) {
        CL_CHECK(clEnqueueReadBuffer(backend_ctx->queue, src_buffer, CL_TRUE,
                                     src_offset, total_bytes, dst, 0, NULL, NULL));
        return;
    }

    size_t dst_off = 0;
    for (int64_t i3 = 0; i3 < tensor->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < tensor->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < tensor->ne[1]; ++i1) {
                const cl_ulong row_src_off = src_offset +
                    (cl_ulong) i3 * src_nb3 +
                    (cl_ulong) i2 * src_nb2 +
                    (cl_ulong) i1 * src_nb1;
                CL_CHECK(clEnqueueReadBuffer(backend_ctx->queue, src_buffer, CL_TRUE,
                                             row_src_off, row_bytes,
                                             (uint8_t *) dst + dst_off, 0, NULL, NULL));
                dst_off += row_bytes;
            }
        }
    }
    GGML_ASSERT(dst_off == total_bytes);
}

// Rebuild AoS q8_0/q4_0 bytes from a SoA tensor into a temp buffer.
// Returns false if the tensor is not SoA-quantised (already AoS).
static bool ggml_cl_flash_attn_reconstruct_aos(
        ggml_backend_opencl_context *         backend_ctx,
        const ggml_tensor *                   tensor,
        ggml_cl_flash_attn_temp_buffer &      temp,
        cl_mem &                              out_buf,
        cl_ulong &                            out_offset,
        cl_ulong &                            out_nb1,
        cl_ulong &                            out_nb2,
        cl_ulong &                            out_nb3
) {
    if (tensor == nullptr) {
        return false;
    }
    const bool is_q8_0 = tensor->type == GGML_TYPE_Q8_0 && ggml_cl_is_q8_0_soa(tensor);
    const bool is_q4_0 = tensor->type == GGML_TYPE_Q4_0 && ggml_cl_is_q4_0_soa(tensor);
    if (!is_q8_0 && !is_q4_0) {
        return false;
    }

    // For views, SoA extra is on view_src (view->extra is pre-SoA).
    const ggml_tensor * soa_src = tensor->view_src ? tensor->view_src : tensor;

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    // set_tensor gives 2D tensors (ne2 == ne3 == 1) the weight layout
    // (transposed q8_0, noshuffle q4_0), and a K/V with a single KV head is 2D.
    // The restore kernels below read the plain SoA layout, so let get_tensor,
    // which knows every weight layout, rebuild the AoS bytes.
    const bool weight_layout = is_q8_0
        ? enable_adreno_trans_weight(backend_ctx, soa_src)
        : (use_adreno_kernels(backend_ctx, soa_src) || use_adreno_moe_kernels(backend_ctx, soa_src));
    if (weight_layout) {
        std::vector<uint8_t> host(ggml_nbytes(soa_src));
        ggml_backend_opencl_buffer_get_tensor(soa_src->buffer, soa_src, host.data(), 0, host.size());
        cl_int err;
        temp.data = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                   host.size(), host.data(), &err);
        CL_CHECK(err);
        out_buf    = temp.data;
        out_offset = tensor->view_offs;
        out_nb1    = tensor->nb[1];
        out_nb2    = tensor->nb[2];
        out_nb3    = tensor->nb[3];
        return true;
    }
#endif

    cl_mem extra_q = NULL;
    cl_mem extra_d = NULL;
    if (is_q8_0) {
        auto * e = (ggml_tensor_extra_cl_q8_0 *) soa_src->extra;
        GGML_ASSERT(e && e->q && e->d);
        extra_q = e->q;
        extra_d = e->d;
    } else {
        auto * e = (ggml_tensor_extra_cl_q4_0 *) soa_src->extra;
        GGML_ASSERT(e && e->q && e->d);
        extra_q = e->q;
        extra_d = e->d;
    }

    // Reconstruct the whole parent; view offsets then work naturally.
    const size_t parent_nbytes = ggml_nbytes(soa_src);
    cl_int err;
    temp.data = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE, parent_nbytes, NULL, &err);
    CL_CHECK(err);

    cl_kernel kernel = is_q8_0 ? backend_ctx->repack.kernel_restore_block_q8_0
                               : backend_ctx->repack.kernel_restore_block_q4_0;
    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &extra_q));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &extra_d));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &temp.data));

    const size_t n_blocks = (size_t) ggml_nelements(soa_src) / ggml_blck_size(soa_src->type);
    size_t global_work_size[] = { n_blocks, 1, 1 };
    size_t local_work_size[]  = { 1, 1, 1 };
    CL_CHECK(clEnqueueNDRangeKernel(backend_ctx->queue, kernel, 3, NULL,
                                    global_work_size, local_work_size, 0, NULL, NULL));

    out_buf    = temp.data;
    out_offset = tensor->view_offs;
    out_nb1    = tensor->nb[1];
    out_nb2    = tensor->nb[2];
    out_nb3    = tensor->nb[3];
    return true;
}

// GPU dequant of a contiguous q4_0/q8_0 KV tensor to f16/f32. Caller supplies
// src_buf when reconstructing from SoA. Returns false for non-contig layouts
// (the kernel indexes blocks tightly within ne[0]) so the caller can fall back
// to the host path.
static bool ggml_cl_flash_attn_dequant_kv_gpu(
        ggml_backend_opencl_context *    backend_ctx,
        const ggml_tensor *              tensor,
        ggml_type                        target_type,
        cl_mem                           in_src_buf,
        cl_ulong                         in_src_offset,
        cl_ulong                         in_src_nb1,
        cl_ulong                         in_src_nb2,
        cl_ulong                         in_src_nb3,
        ggml_cl_flash_attn_temp_buffer & temp,
        cl_mem &                         out_buf,
        cl_ulong &                       out_offset,
        cl_ulong &                       out_nb1,
        cl_ulong &                       out_nb2,
        cl_ulong &                       out_nb3
) {
    GGML_ASSERT(tensor->type == GGML_TYPE_Q8_0 || tensor->type == GGML_TYPE_Q4_0);
    GGML_ASSERT(target_type == GGML_TYPE_F16 || target_type == GGML_TYPE_F32);

    const bool is_q8_0 = tensor->type == GGML_TYPE_Q8_0;

    cl_mem   src_buf    = in_src_buf;
    cl_ulong src_offset = in_src_offset;
    cl_ulong src_nb1    = in_src_nb1;
    cl_ulong src_nb2    = in_src_nb2;
    cl_ulong src_nb3    = in_src_nb3;
    ggml_cl_flash_attn_resolve_src(tensor, src_buf, src_offset, src_nb1, src_nb2, src_nb3);

    if (tensor->nb[0] != (cl_ulong) ggml_type_size(tensor->type)) {
        return false;
    }

    const size_t n_blocks = (size_t) ggml_nelements(tensor) / 32; // block size is 32
    const size_t elem_size = ggml_type_size(target_type);
    const size_t out_bytes = n_blocks * 32 * elem_size;
    const cl_int nblk0_arg = (cl_int) (tensor->ne[0] / 32);
    const cl_int ne1_arg   = (cl_int) tensor->ne[1];
    const cl_int ne2_arg   = (cl_int) tensor->ne[2];
    const cl_int ne3_arg   = (cl_int) tensor->ne[3];

    // the caller may pass a buffer to fill
    if (temp.data == nullptr) {
        cl_int err;
        temp.data = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE, out_bytes, NULL, &err);
        CL_CHECK(err);
    }

    cl_kernel kernel;
    if (target_type == GGML_TYPE_F16) {
        kernel = is_q8_0 ? backend_ctx->repack.kernel_dequant_q8_0_f16_view_aos
                         : backend_ctx->repack.kernel_dequant_q4_0_f16_view_aos;
    } else {
        kernel = is_q8_0 ? backend_ctx->repack.kernel_dequant_q8_0_f32_view_aos
                         : backend_ctx->repack.kernel_dequant_q4_0_f32_view_aos;
    }

    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &src_buf));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_ulong), &src_offset));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_ulong), &src_nb1));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_ulong), &src_nb2));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_ulong), &src_nb3));
    CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_int),   &nblk0_arg));
    CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_int),   &ne1_arg));
    CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &ne2_arg));
    CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_int),   &ne3_arg));
    CL_CHECK(clSetKernelArg(kernel, 9, sizeof(cl_mem),   &temp.data));

    size_t global_ws[3] = { (size_t) nblk0_arg, (size_t) ne1_arg, (size_t) ne2_arg * (size_t) ne3_arg };
    CL_CHECK(clEnqueueNDRangeKernel(backend_ctx->queue, kernel, 3, NULL,
                                    global_ws, NULL, 0, NULL, NULL));

    out_buf    = temp.data;
    out_offset = 0;
    out_nb1    = (cl_ulong) tensor->ne[0] * elem_size;
    out_nb2    = out_nb1 * (cl_ulong) tensor->ne[1];
    out_nb3    = out_nb2 * (cl_ulong) tensor->ne[2];
    return true;
}

static bool ggml_cl_flash_attn_prepare_quantized_tensor(
        ggml_backend_opencl_context *         backend_ctx,
        const ggml_tensor *                   tensor,
        ggml_type                             target_type,
        ggml_cl_flash_attn_temp_buffer &      temp,
        cl_mem &                              data_device,
        cl_ulong &                            offset,
        cl_ulong &                            nb1,
        cl_ulong &                            nb2,
        cl_ulong &                            nb3
) {
    if (!ggml_is_quantized(tensor->type)) {
        return false;
    }

    // Caller-supplied AoS buffer wins over tensor->extra when present.
    cl_mem   src_buffer = data_device;
    cl_ulong src_offset = offset;
    cl_ulong src_nb1    = nb1;
    cl_ulong src_nb2    = nb2;
    cl_ulong src_nb3    = nb3;
    ggml_cl_flash_attn_resolve_src(tensor, src_buffer, src_offset, src_nb1, src_nb2, src_nb3);

    const int64_t n = ggml_nelements(tensor);
    const size_t  row_bytes = (size_t) (tensor->ne[0] / ggml_blck_size(tensor->type)) * ggml_type_size(tensor->type);
    // tight-packed byte count (ggml_nbytes includes stride gaps).
    const size_t  total_bytes = (size_t) (n / ggml_blck_size(tensor->type)) * ggml_type_size(tensor->type);
    std::vector<uint8_t> host_quant(total_bytes);

    sync_with_other_backends(backend_ctx);
    ggml_cl_flash_attn_read_tensor_host(backend_ctx, tensor, src_buffer, src_offset,
                                        src_nb1, src_nb2, src_nb3,
                                        row_bytes, host_quant.data(), total_bytes);

    std::vector<float> host_f32(n);
    ggml_get_type_traits(tensor->type)->to_float(host_quant.data(), host_f32.data(), n);

    const size_t bytes_per_elem = ggml_type_size(target_type);
    const size_t buffer_size = (size_t) n * bytes_per_elem;

    std::vector<uint8_t> host_linear(buffer_size);
    if (target_type == GGML_TYPE_F32) {
        memcpy(host_linear.data(), host_f32.data(), buffer_size);
    } else {
        GGML_ASSERT(target_type == GGML_TYPE_F16);
        ggml_fp32_to_fp16_row(host_f32.data(), (ggml_fp16_t *) host_linear.data(), n);
    }

    cl_int err;
    temp.data = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE, buffer_size, NULL, &err);
    CL_CHECK(err);
    CL_CHECK(clEnqueueWriteBuffer(backend_ctx->queue, temp.data, CL_TRUE, 0, buffer_size, host_linear.data(), 0, NULL, NULL));

    data_device = temp.data;
    offset = 0;
    nb1 = (cl_ulong) (tensor->ne[0] * bytes_per_elem);
    nb2 = (cl_ulong) (tensor->ne[1] * nb1);
    nb3 = (cl_ulong) (tensor->ne[2] * nb2);

    static bool warned = false;
    if (!warned) {
        GGML_LOG_WARN("ggml_opencl: OpenCL flash attention dequantizes GPU-resident quantized KV cache into temporary linear buffers; performance may be poor\n");
        warned = true;
    }

    return true;
}

// Host-side F16 -> F32 for the asymmetric-KV F32 fallback path.
static bool ggml_cl_flash_attn_convert_f16_to_f32(
        ggml_backend_opencl_context *         backend_ctx,
        const ggml_tensor *                   tensor,
        ggml_cl_flash_attn_temp_buffer &      temp,
        cl_mem &                              data_device,
        cl_ulong &                            offset,
        cl_ulong &                            nb1,
        cl_ulong &                            nb2,
        cl_ulong &                            nb3
) {
    if (tensor->type != GGML_TYPE_F16) {
        return false;
    }

    cl_mem   src_buffer = data_device;
    cl_ulong src_offset = offset;
    cl_ulong src_nb1    = nb1;
    cl_ulong src_nb2    = nb2;
    cl_ulong src_nb3    = nb3;
    ggml_cl_flash_attn_resolve_src(tensor, src_buffer, src_offset, src_nb1, src_nb2, src_nb3);

    const int64_t n = ggml_nelements(tensor);
    const size_t  row_bytes = (size_t) tensor->ne[0] * sizeof(ggml_fp16_t);
    const size_t  total_bytes = (size_t) n * sizeof(ggml_fp16_t);
    std::vector<uint8_t> host_f16(total_bytes);

    sync_with_other_backends(backend_ctx);
    ggml_cl_flash_attn_read_tensor_host(backend_ctx, tensor, src_buffer, src_offset,
                                        src_nb1, src_nb2, src_nb3,
                                        row_bytes, host_f16.data(), total_bytes);

    std::vector<float> host_f32(n);
    ggml_fp16_to_fp32_row((const ggml_fp16_t *) host_f16.data(), host_f32.data(), n);

    const size_t f32_bytes = (size_t) n * sizeof(float);
    cl_int err;
    temp.data = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE, f32_bytes, NULL, &err);
    CL_CHECK(err);
    CL_CHECK(clEnqueueWriteBuffer(backend_ctx->queue, temp.data, CL_TRUE, 0,
                                  f32_bytes, host_f32.data(), 0, NULL, NULL));

    data_device = temp.data;
    offset = 0;
    nb1 = (cl_ulong) (tensor->ne[0] * sizeof(float));
    nb2 = (cl_ulong) (tensor->ne[1] * nb1);
    nb3 = (cl_ulong) (tensor->ne[2] * nb2);

    static bool warned = false;
    if (!warned) {
        GGML_LOG_WARN("ggml_opencl: OpenCL flash attention asymmetric KV converts an F16 cache to F32 host-side; performance may be poor\n");
        warned = true;
    }

    return true;
}

// Flash-Decoding (K-split) dispatch thresholds. FD fires for non-causal
// attention with n_kv >= FD_MIN_N_KV and d_head <= FD_MAX_DK; the KV range is
// split into ~n_kv/FD_KV_PER_SPLIT partials, clamped to [FD_MIN_SPLITS,
// FD_MAX_SPLITS]. Multi-query FD is restricted to d_head <= FD_MAX_DK_MULTI
// and capped at FD_MAX_N_Q_MULTI queries, or FD_MAX_N_Q_MULTI_WIDE above
// FD_MAX_DK_MULTI_NARROW -- see the admission block in ggml_cl_flash_attn.
static constexpr int FD_MIN_N_KV      = 2048;
static constexpr int FD_KV_PER_SPLIT  = 2048;
// f16 KV decode wants more splits than the 2048 default; quantized KV keeps 2048.
static constexpr int FD_KV_PER_SPLIT_F16 = 512;
static constexpr int FD_MIN_SPLITS    = 2;
static constexpr int FD_MAX_SPLITS    = 16;
static constexpr int FD_MAX_DK        = 128;
static constexpr int FD_MAX_DK_MULTI  = 128;
// Query cap for multi-query FD. The split kernel replicates the whole KV sweep
// per query row while the fused tile amortises rows inside one BLOCK_M tile, so
// FD's cost is linear in n_q and the tile's is not: there is a crossover. On the
// X2-90 with Qwen3-30B-A3B (dk=dv=128, f16 KV) it sits between 4 and 5 at both
// d2048 and d4096, hence 4 for the wide band. The narrow band keeps the 8 it has
// shipped with since flash-decoding landed; that value is inherited, not
// measured (GGML_OPENCL_FA_MULTIQ_NQ sweeps it).
static constexpr int FD_MAX_DK_MULTI_NARROW = 64;
static constexpr int FD_MAX_N_Q_MULTI       = 8;
static constexpr int FD_MAX_N_Q_MULTI_WIDE  = 4;
// Decode-time split granularity for the Multi-Query (MQ) FD kernels. An MQ
// split work-group has only MQ_NSG_SPLIT (3-4) subgroups sweeping the KV
// range, so the online-softmax recurrence per subgroup is kv_per_split /
// MQ_NSG_SPLIT. The prefill-tuned FD_KV_PER_SPLIT=2048 leaves a ~512-deep
// serial chain → latency-bound. ~256 KV/split keeps the recurrence ~64 and
// measured +17-25% tg on Qwen3-4B q8_0 KV. The non-MQ split already spreads
// KV across 64 lanes (short recurrence) so it keeps FD_KV_PER_SPLIT.
static constexpr int FD_MQ_KV_PER_SPLIT = 256;
// The dk=128 GQA8 head-split route (Qwen3-30B-A3B class) wants longer slices: X2-90 tg128 +2.5% @d8192 and
// +5.8% @d32768 at 512 vs 256. As a global value 512 was mixed (Qwen3.5-35B -5%, E4B -2% at depth), so it
// applies to that route only.
static constexpr int FD_MQ_KV_PER_SPLIT_G8HS = 512;
static constexpr int FD_MQ_MAX_SPLITS   = 128;
// Position-parallel block-softmax (ppb) decode FA runs a WG of ONE 32-wide
// subgroup, so it needs ~3x more work-groups than the c8 MQ path (WG=96) to
// reach the same iGPU occupancy. Use a finer split (256/3 ≈ 64) so the win
// lands without the GGML_OPENCL_FD_KV_PER_SPLIT knob. Measured on Xe-LP
// (gqa8 DK128 f16): +15-21% per-op over c8 at kps=64 vs only +4-5% at 256.
static constexpr int FD_PPB_KV_PER_SPLIT = 64;

// Describe a slab of backend-owned scratch as a tensor so it can be fed to the
// existing tensor-driven dispatch paths. Only the fields those paths read are
// set; there is no ggml_context behind it and it must not outlive the call.
static void ggml_cl_fa_scratch_tensor(
    ggml_tensor & t, ggml_tensor_extra_cl & extra, cl_mem buffer, ggml_type type,
    ggml_op op, int64_t ne0, int64_t ne1, int64_t ne2, const char * name
) {
    memset(&t, 0, sizeof(t));
    t.type  = type;
    t.op    = op;
    t.ne[0] = ne0; t.ne[1] = ne1; t.ne[2] = ne2; t.ne[3] = 1;
    t.nb[0] = ggml_type_size(type);
    t.nb[1] = t.nb[0]*ne0;
    t.nb[2] = t.nb[1]*ne1;
    t.nb[3] = t.nb[2]*ne2;

    extra.data_device = buffer;
    extra.offset      = 0;
    extra.actual_size = 0;
    extra.dequant_scratch = false;
    t.extra = &extra;

    snprintf(t.name, sizeof(t.name), "%s", name);
}

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
struct ggml_cl_adreno_xmem_attn_schedule {
    int qk_lws0 = 256;
    int qk_lws2 = 1;
    int softmax_reduce_lws0 = 256;
    int softmax_apply_lws0 = 64;
    int softmax_apply_lws2 = 4;
    int pv_lws0 = 64;
    int pv_lws2 = 4;
};

static inline size_t ggml_cl_round_up(size_t x, size_t a) {
    return ((x + a - 1) / a) * a;
}

static inline int ggml_cl_round_up_div(int x, int y) {
    return (x + y - 1) / y;
}

static inline void ggml_cl_set_arg_int4(cl_kernel kernel, cl_uint index, int x, int y, int z, int w) {
    struct { int x, y, z, w; } value { x, y, z, w };
    CL_CHECK(clSetKernelArg(kernel, index, sizeof(value), &value));
}

static cl_mem ggml_cl_make_image2d_half4(cl_context context, cl_mem_flags flags, size_t width, size_t height) {
    cl_int err = CL_SUCCESS;
    cl_image_format format = { CL_RGBA, CL_HALF_FLOAT };
    cl_image_desc desc = {};
    desc.image_type = CL_MEM_OBJECT_IMAGE2D;
    desc.image_width = width;
    desc.image_height = height;
    cl_mem image = clCreateImage(context, flags, &format, &desc, nullptr, &err);
    CL_CHECK(err);
    return image;
}

static cl_mem ggml_cl_make_image1d_buffer_half4(cl_context context, cl_mem_flags flags, size_t width, cl_mem backing_buffer) {
    cl_int err = CL_SUCCESS;
    cl_image_format format = { CL_RGBA, CL_HALF_FLOAT };
    cl_image_desc desc = {};
    desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    desc.image_width = width;
    desc.buffer = backing_buffer;
    cl_mem image = clCreateImage(context, flags, &format, &desc, nullptr, &err);
    CL_CHECK(err);
    return image;
}

static void ggml_cl_release_mem(cl_mem & mem) {
    if (mem != nullptr) {
        CL_CHECK(clReleaseMemObject(mem));
        mem = nullptr;
    }
}

void ggml_cl_adreno_xmem_attn_release_scratch(ggml_backend_opencl_context * backend_ctx) {
    auto & s = backend_ctx->adreno_xmem_attn.scratch;
    ggml_cl_release_mem(s.q_img);
    ggml_cl_release_mem(s.k_img);
    ggml_cl_release_mem(s.v_img);
    ggml_cl_release_mem(s.out_img);
    ggml_cl_release_mem(s.k_transpose_img1d);
    ggml_cl_release_mem(s.k_transpose_buf);
    ggml_cl_release_mem(s.k_packed_buf);
    ggml_cl_release_mem(s.v_packed_buf);
    ggml_cl_release_mem(s.score_img1d);
    ggml_cl_release_mem(s.prob_img1d);
    ggml_cl_release_mem(s.score_buf);
    ggml_cl_release_mem(s.prob_buf);
    ggml_cl_release_mem(s.softmax_stats_img2d);
    ggml_cl_release_mem(s.xmem_qk);
    ggml_cl_release_mem(s.xmem_pv);
    s = {};
}

static ggml_cl_adreno_xmem_attn_schedule ggml_cl_adreno_xmem_attn_select_schedule(
        const ggml_backend_opencl_context * backend_ctx,
        int n_q,
        int n_kv,
        int heads_total,
        int q_width,
        int gqa_ratio) {
    const bool big_h = heads_total >= 8;
    ggml_cl_adreno_xmem_attn_schedule sched;

    if (gqa_ratio == 1) {
        if (n_q >= 512) { sched.qk_lws0 = 512; }
        else if (n_q >= 256) { sched.qk_lws0 = 128; }
        else { sched.qk_lws0 = 64; }
        sched.qk_lws2 = (big_h && n_q >= 512) ? 2 : 1;
    } else {
        if (q_width >= 2048) { sched.qk_lws0 = 512; }
        else if (q_width >= 256) { sched.qk_lws0 = 128; }
        else { sched.qk_lws0 = 64; }
        sched.qk_lws2 = MIN(8, (int) backend_ctx->max_workgroup_size / sched.qk_lws0);
    }

    if (n_kv >= 2048) { sched.softmax_reduce_lws0 = 1024; }
    else if (n_kv >= 512) { sched.softmax_reduce_lws0 = big_h ? 256 : 512; }
    else { sched.softmax_reduce_lws0 = 256; }

    if (n_kv < 256) { sched.softmax_apply_lws0 = 64; }
    else { sched.softmax_apply_lws0 = big_h ? 128 : 64; }
    sched.softmax_apply_lws2 = n_kv >= 512 ? 8 : 4;

    if (n_q < 256) { sched.pv_lws0 = 64; }
    else { sched.pv_lws0 = big_h ? 128 : 64; }
    sched.pv_lws2 = big_h ? 8 : (n_q <= 256 ? 8 : 4);

    const int max_wg = (int) backend_ctx->max_workgroup_size;
    auto fix = [&](int & l0, int & l2) {
        while (l0 * l2 > max_wg) {
            if (l2 > 1) { l2 /= 2; }
            else if (l0 > 32) { l0 /= 2; }
            else { break; }
        }
    };
    fix(sched.qk_lws0, sched.qk_lws2);
    fix(sched.softmax_apply_lws0, sched.softmax_apply_lws2);
    fix(sched.pv_lws0, sched.pv_lws2);
    while (sched.softmax_reduce_lws0 > max_wg) {
        sched.softmax_reduce_lws0 /= 2;
    }

    return sched;
}

static bool ggml_cl_adreno_xmem_attn_prepare(
        ggml_backend_opencl_context * backend_ctx,
        int n_q,
        int n_kv,
        int d_head_q,
        int d_head_v,
        int n_head,
        int n_head_kv,
        int n_batch) {
    auto & s = backend_ctx->adreno_xmem_attn.scratch;
    const int gqa_ratio = n_head / n_head_kv;
    const int q_width = n_q * gqa_ratio;
    const int kv_heads_total = n_head_kv * n_batch;
    const int n_kv_padded = (int) ggml_cl_round_up((size_t) n_kv, 32);
    if (s.q_img != nullptr &&
            s.n_q == n_q &&
            s.n_kv == n_kv &&
            s.n_kv_padded == n_kv_padded &&
            s.d_head_q == d_head_q &&
            s.d_head_v == d_head_v &&
            s.q_width == q_width &&
            s.kv_heads_total == kv_heads_total) {
        return true;
    }

    ggml_cl_adreno_xmem_attn_release_scratch(backend_ctx);

    const int qpack = d_head_q / 4;
    const int vpack = d_head_v / 4;
    const int npack = n_kv_padded / 4;
    const size_t q_img_h = (size_t) kv_heads_total * qpack;
    const size_t v_img_h = (size_t) kv_heads_total * vpack;

    s.q_img = ggml_cl_make_image2d_half4(backend_ctx->context, CL_MEM_READ_WRITE, (size_t) q_width, q_img_h);
    s.k_img = ggml_cl_make_image2d_half4(backend_ctx->context, CL_MEM_READ_WRITE, (size_t) n_kv_padded, q_img_h);
    s.v_img = ggml_cl_make_image2d_half4(backend_ctx->context, CL_MEM_READ_WRITE, (size_t) n_kv_padded, v_img_h);
    s.out_img = ggml_cl_make_image2d_half4(backend_ctx->context, CL_MEM_READ_WRITE, (size_t) q_width, v_img_h);

    const size_t k_transpose_half4_elems = (size_t) npack * kv_heads_total * d_head_q;
    s.k_transpose_buf = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE, k_transpose_half4_elems * sizeof(uint16_t) * 4, nullptr, nullptr);
    GGML_ASSERT(s.k_transpose_buf != nullptr);
    s.k_transpose_img1d = ggml_cl_make_image1d_buffer_half4(backend_ctx->context, CL_MEM_READ_ONLY, k_transpose_half4_elems, s.k_transpose_buf);

    const size_t k_groups16 = (size_t) ggml_cl_round_up_div(kv_heads_total * d_head_q, 16);
    const size_t v_groups16 = (size_t) ggml_cl_round_up_div(kv_heads_total * d_head_v, 16);
    const size_t k_packed_half4_elems = (size_t) n_kv_padded * k_groups16 * 4;
    const size_t v_packed_half4_elems = (size_t) n_kv_padded * v_groups16 * 4;
    s.k_packed_buf = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE, k_packed_half4_elems * sizeof(uint16_t) * 4, nullptr, nullptr);
    s.v_packed_buf = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE, v_packed_half4_elems * sizeof(uint16_t) * 4, nullptr, nullptr);
    GGML_ASSERT(s.k_packed_buf != nullptr && s.v_packed_buf != nullptr);

    const size_t score_half4_elems = (size_t) npack * kv_heads_total * q_width;
    const size_t score_bytes = score_half4_elems * sizeof(uint16_t) * 4;
    s.score_buf = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE, score_bytes, nullptr, nullptr);
    s.prob_buf = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE, score_bytes, nullptr, nullptr);
    GGML_ASSERT(s.score_buf != nullptr && s.prob_buf != nullptr);
    s.score_img1d = ggml_cl_make_image1d_buffer_half4(backend_ctx->context, CL_MEM_READ_ONLY, score_half4_elems, s.score_buf);
    s.prob_img1d = ggml_cl_make_image1d_buffer_half4(backend_ctx->context, CL_MEM_READ_ONLY, score_half4_elems, s.prob_buf);
    s.softmax_stats_img2d = ggml_cl_make_image2d_half4(backend_ctx->context, CL_MEM_READ_WRITE,
                                                       (size_t) q_width, (size_t) kv_heads_total);
    s.xmem_qk = clCreateBuffer(backend_ctx->context, CL_MEM_READ_ONLY, 6144, nullptr, nullptr);
    s.xmem_pv = clCreateBuffer(backend_ctx->context, CL_MEM_READ_ONLY, 6144, nullptr, nullptr);
    GGML_ASSERT(s.softmax_stats_img2d != nullptr && s.xmem_qk != nullptr && s.xmem_pv != nullptr);

    s.n_q = n_q;
    s.n_kv = n_kv;
    s.n_kv_padded = n_kv_padded;
    s.d_head_q = d_head_q;
    s.d_head_v = d_head_v;
    s.q_width = q_width;
    s.kv_heads_total = kv_heads_total;
    return true;
}

static bool ggml_cl_adreno_xmem_attn_can_use(
        const ggml_backend_opencl_context * backend_ctx,
        const ggml_tensor * q,
        const ggml_tensor * k,
        const ggml_tensor * dst) {
    static const char * xmem_sdpa_env = getenv("GGML_OPENCL_XMEM_SDPA");
    if (xmem_sdpa_env == nullptr || xmem_sdpa_env[0] == '0') {
        return false;
    }

    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    if (!backend_ctx->adreno_xmem_attn.compiled || backend_ctx->gpu_family != GPU_FAMILY::ADRENO) {
        return false;
    }
    if (q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        (k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_F32) ||
        (v->type != GGML_TYPE_F16 && v->type != GGML_TYPE_F32)) {
        return false;
    }
    if (sinks != nullptr) {
        return false;
    }
    if (q->nb[0] != ggml_type_size(q->type) || k->nb[0] != ggml_type_size(k->type) ||
        v->nb[0] != ggml_type_size(v->type) || dst->nb[0] != ggml_type_size(dst->type)) {
        return false;
    }
    if (mask != nullptr && (mask->type != GGML_TYPE_F16 || mask->nb[0] != sizeof(ggml_fp16_t))) {
        return false;
    }

    const int n_q = q->ne[1];
    const int n_kv = k->ne[1];
    const int d_head_q = q->ne[0];
    const int d_head_v = v->ne[0];
    const int n_head = q->ne[2];
    const int n_head_kv = k->ne[2];
    const int n_batch = q->ne[3];

    if (n_q <= 1 || n_kv <= 0 || n_kv > 8192) {
        return false;
    }
    if (d_head_q != k->ne[0] || d_head_v != v->ne[0] || k->ne[1] != v->ne[1] || k->ne[3] != v->ne[3]) {
        return false;
    }
    if (q->ne[3] != k->ne[3]) {
        return false;
    }
    if (n_head_kv <= 0 || n_head % n_head_kv != 0 || k->ne[2] != v->ne[2]) {
        return false;
    }
    if (dst->ne[0] != d_head_v || dst->ne[1] != n_head || dst->ne[2] != n_q || dst->ne[3] != n_batch) {
        return false;
    }
    if ((d_head_q % 8) != 0 || (d_head_v % 32) != 0) {
        return false;
    }
    if (mask != nullptr &&
        (mask->ne[0] < n_kv || mask->ne[1] < n_q || mask->ne[2] <= 0 || mask->ne[3] <= 0)) {
        return false;
    }

    float params[3];
    memcpy(params, dst->op_params, sizeof(params));
    if (params[1] != 0.0f || params[2] != 0.0f) {
        return false;
    }

    const int gqa_ratio = n_head / n_head_kv;
    const int q_width = n_q * gqa_ratio;
    const int kv_heads_total = n_head_kv * n_batch;
    const int n_kv_padded = (int) ggml_cl_round_up((size_t) n_kv, 32);
    const int qpack = d_head_q / 4;
    const int vpack = d_head_v / 4;
    const int npack = n_kv_padded / 4;

    if ((size_t) q_width > backend_ctx->image2d_max_width ||
        (size_t) n_kv_padded > backend_ctx->image2d_max_width) {
        return false;
    }
    if ((size_t) kv_heads_total * (size_t) qpack > backend_ctx->image2d_max_height ||
        (size_t) kv_heads_total * (size_t) vpack > backend_ctx->image2d_max_height) {
        return false;
    }
    if ((size_t) npack * (size_t) kv_heads_total * (size_t) d_head_q > backend_ctx->image_max_buffer_size ||
        (size_t) npack * (size_t) kv_heads_total * (size_t) q_width > backend_ctx->image_max_buffer_size) {
        return false;
    }

    return true;
}

static void ggml_cl_adreno_xmem_attn_run(
        ggml_backend_t backend,
        const ggml_tensor * q,
        const ggml_tensor * k,
        ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    auto & xstate = backend_ctx->adreno_xmem_attn;
    auto & s = xstate.scratch;
    if (!xstate.logged) {
        GGML_LOG_INFO("ggml_opencl: using Adreno xmem attention path\n");
        xstate.logged = true;
    }

    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    ggml_tensor_extra_cl * extra_q = (ggml_tensor_extra_cl *) q->extra;
    ggml_tensor_extra_cl * extra_k = (ggml_tensor_extra_cl *) k->extra;
    ggml_tensor_extra_cl * extra_v = (ggml_tensor_extra_cl *) v->extra;
    ggml_tensor_extra_cl * extra_o = (ggml_tensor_extra_cl *) dst->extra;
    ggml_tensor_extra_cl * extra_mask = mask ? (ggml_tensor_extra_cl *) mask->extra : nullptr;

    const cl_ulong offset_q = extra_q->offset + q->view_offs;
    const cl_ulong offset_k = extra_k->offset + k->view_offs;
    const cl_ulong offset_v = extra_v->offset + v->view_offs;
    const cl_ulong offset_o = extra_o->offset + dst->view_offs;
    const cl_ulong offset_mask = extra_mask ? extra_mask->offset + mask->view_offs : 0;

    const int n_q = q->ne[1];
    const int n_kv = k->ne[1];
    const int d_head_q = q->ne[0];
    const int d_head_v = v->ne[0];
    const int n_head = q->ne[2];
    const int n_head_kv = k->ne[2];
    const int n_batch = q->ne[3];
    const int heads_total = n_head * n_batch;
    const int gqa_ratio = n_head / n_head_kv;
    const int q_width = n_q * gqa_ratio;
    const int kv_heads_total = n_head_kv * n_batch;
    const int n_kv_padded = (int) ggml_cl_round_up((size_t) n_kv, 32);
    const int qpack = d_head_q / 4;
    const int opack = d_head_v / 4;
    const int npack = n_kv_padded / 4;
    const float scale = ((const float *) dst->op_params)[0];

    GGML_ASSERT(ggml_cl_adreno_xmem_attn_prepare(
        backend_ctx, n_q, n_kv, d_head_q, d_head_v, n_head, n_head_kv, n_batch));
    const ggml_cl_adreno_xmem_attn_schedule sched =
        ggml_cl_adreno_xmem_attn_select_schedule(
            backend_ctx, n_q, n_kv_padded, heads_total, q_width, gqa_ratio);

    {
        size_t gws[3] = {ggml_cl_round_up((size_t) n_q, 8), (size_t) heads_total, (size_t) qpack};
        size_t lws[3] = {8, 1, (size_t) ((qpack <= 32) ? qpack : 1)};
        cl_kernel kernel = xstate.kernel_q_f32_to_img_scaled;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extra_q->data_device));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_ulong), &offset_q));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &s.q_img));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(float),    &scale));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int),      &d_head_q));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(int),      &n_q));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(int),      &n_head));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(int),      &n_head_kv));
        CL_CHECK(clSetKernelArg(kernel, 8, sizeof(int),      &n_batch));
        CL_CHECK(clSetKernelArg(kernel, 9, sizeof(cl_ulong), &q->nb[1]));
        CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &q->nb[2]));
        CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &q->nb[3]));
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, gws, lws, dst);
    }

    {
        size_t gws[3] = {(size_t) n_kv_padded, (size_t) kv_heads_total, (size_t) qpack};
        size_t lws[3] = {8, 1, (size_t) ((qpack <= 32) ? qpack : 1)};
        cl_kernel kernel = k->type == GGML_TYPE_F16 ?
            xstate.kernel_kv_f16_to_img_gqa : xstate.kernel_kv_f32_to_img_gqa;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extra_k->data_device));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_ulong), &offset_k));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &s.k_img));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int),      &d_head_q));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int),      &n_kv));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(int),      &n_kv_padded));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(int),      &n_head_kv));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(int),      &n_batch));
        CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_ulong), &k->nb[1]));
        CL_CHECK(clSetKernelArg(kernel, 9, sizeof(cl_ulong), &k->nb[2]));
        CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &k->nb[3]));
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, gws, lws, dst);
    }

    {
        size_t gws[3] = {(size_t) n_kv_padded, (size_t) kv_heads_total, (size_t) opack};
        size_t lws[3] = {8, 1, (size_t) ((opack <= 32) ? opack : 1)};
        cl_kernel kernel = v->type == GGML_TYPE_F16 ?
            xstate.kernel_kv_f16_to_img_gqa : xstate.kernel_kv_f32_to_img_gqa;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extra_v->data_device));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_ulong), &offset_v));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &s.v_img));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int),      &d_head_v));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int),      &n_kv));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(int),      &n_kv_padded));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(int),      &n_head_kv));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(int),      &n_batch));
        CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_ulong), &v->nb[1]));
        CL_CHECK(clSetKernelArg(kernel, 9, sizeof(cl_ulong), &v->nb[2]));
        CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &v->nb[3]));
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, gws, lws, dst);
    }

    {
        size_t gws[3] = {(size_t) d_head_q, (size_t) kv_heads_total, (size_t) npack};
        size_t lws[3] = {(size_t) MIN(64, d_head_q), (size_t) (kv_heads_total >= 2 ? 2 : 1), (size_t) MIN(8, npack)};
        if (lws[0] * lws[1] * lws[2] > backend_ctx->max_workgroup_size) {
            lws[1] = 1;
        }
        cl_kernel kernel = xstate.kernel_k_gather;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &s.k_transpose_buf));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &s.k_img));
        ggml_cl_set_arg_int4(kernel, 2, n_kv_padded, kv_heads_total, npack, d_head_q);
        ggml_cl_set_arg_int4(kernel, 3, qpack, 0, 0, 0);
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, gws, lws, dst);
    }
    {
        const size_t groups16 = (size_t) ggml_cl_round_up_div(kv_heads_total * d_head_q, 16);
        const size_t packed_linear = (size_t) n_kv_padded * groups16;
        const size_t lws0 = MIN((size_t) 1024, backend_ctx->max_workgroup_size);
        size_t gws[3] = {ggml_cl_round_up(packed_linear, lws0), 1, 1};
        size_t lws[3] = {lws0, 1, 1};
        cl_kernel kernel = xstate.kernel_pack_k;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &s.k_packed_buf));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &s.k_transpose_img1d));
        ggml_cl_set_arg_int4(kernel, 2, 8, (int) packed_linear, qpack, d_head_q);
        ggml_cl_set_arg_int4(kernel, 3, kv_heads_total, kv_heads_total, kv_heads_total, npack);
        ggml_cl_set_arg_int4(kernel, 4, d_head_q, 0, 0, 0);
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, gws, lws, dst);
    }

    {
        size_t lws[3] = {(size_t) sched.qk_lws0, 1, (size_t) sched.qk_lws2};
        const int slices_per_group = sched.qk_lws2 * 8;
        const size_t groups_z = (size_t) ggml_cl_round_up_div(npack, slices_per_group);
        const size_t groups_x = (size_t) ggml_cl_round_up_div(q_width, sched.qk_lws0);
        size_t gws[3] = {
            lws[0] * groups_z,
            groups_x,
            (size_t) kv_heads_total * lws[2],
        };

        cl_kernel kernel = xstate.kernel_qk_gemm;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &s.score_buf));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &s.k_packed_buf));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &s.xmem_qk));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem), &s.q_img));
        ggml_cl_set_arg_int4(kernel, 4, kv_heads_total, npack, q_width, 32);
        ggml_cl_set_arg_int4(kernel, 5, qpack, 0, 0, kv_heads_total);
        ggml_cl_set_arg_int4(kernel, 6, qpack, 1, 1, 0);
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, gws, lws, dst);
    }
    cl_mem softmax_input_img = s.score_img1d;
    cl_mem softmax_output_buf = s.prob_buf;
    cl_mem pv_prob_img = s.prob_img1d;

    if (mask != nullptr) {
        const cl_ulong mask_nb1 = mask->nb[1];
        const cl_ulong mask_nb2 = mask->nb[2];
        const cl_ulong mask_nb3 = mask->nb[3];
        const int mask_ne2 = mask->ne[2];
        const int mask_ne3 = mask->ne[3];
        size_t lws[3] = {(size_t) sched.softmax_apply_lws0, 1, (size_t) sched.softmax_apply_lws2};
        size_t gws[3] = {
            ggml_cl_round_up((size_t) q_width, lws[0]),
            (size_t) kv_heads_total,
            ggml_cl_round_up((size_t) npack, lws[2]),
        };
        cl_kernel kernel = xstate.kernel_mask_scores;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &s.prob_buf));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &s.score_img1d));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &extra_mask->data_device));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_ulong), &offset_mask));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int), &q_width));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(int), &n_q));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(int), &n_kv));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(int), &n_kv_padded));
        CL_CHECK(clSetKernelArg(kernel, 8, sizeof(int), &kv_heads_total));
        CL_CHECK(clSetKernelArg(kernel, 9, sizeof(int), &n_head));
        CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int), &n_head_kv));
        CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &mask_nb1));
        CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &mask_nb2));
        CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &mask_nb3));
        CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int), &mask_ne2));
        CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int), &mask_ne3));
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, gws, lws, dst);

        softmax_input_img = s.prob_img1d;
        softmax_output_buf = s.score_buf;
        pv_prob_img = s.score_img1d;
    }

    {
        size_t lws[3] = {(size_t) sched.softmax_reduce_lws0, 1, 1};
        size_t gws[3] = {ggml_cl_round_up((size_t) q_width, lws[0]), (size_t) kv_heads_total, 1};
        cl_kernel kernel = xstate.kernel_softmax_reduce_basic;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &softmax_input_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &s.softmax_stats_img2d));
        ggml_cl_set_arg_int4(kernel, 2, kv_heads_total, 1, q_width, n_kv);
        ggml_cl_set_arg_int4(kernel, 3, kv_heads_total, q_width, 0, 0);
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, gws, lws, dst);
    }
    {
        size_t lws[3] = {(size_t) sched.softmax_apply_lws0, 1, (size_t) sched.softmax_apply_lws2};
        size_t gws[3] = {
            ggml_cl_round_up((size_t) q_width, lws[0]),
            (size_t) kv_heads_total,
            ggml_cl_round_up((size_t) npack, lws[2]),
        };
        cl_kernel kernel = xstate.kernel_softmax_apply_basic;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &softmax_output_buf));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &softmax_input_img));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &s.softmax_stats_img2d));
        ggml_cl_set_arg_int4(kernel, 3, kv_heads_total, npack, q_width, 1);
        ggml_cl_set_arg_int4(kernel, 4, kv_heads_total, q_width, n_kv, 0);
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, gws, lws, dst);
    }
    {
        const size_t groups16 = (size_t) ggml_cl_round_up_div(kv_heads_total * d_head_v, 16);
        const size_t packed_linear = (size_t) n_kv_padded * groups16;
        const size_t lws0 = MIN((size_t) 1024, backend_ctx->max_workgroup_size);
        size_t gws[3] = {ggml_cl_round_up(packed_linear, lws0), 1, 1};
        size_t lws[3] = {lws0, 1, 1};
        cl_kernel kernel = xstate.kernel_pack_v;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &s.v_packed_buf));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &s.v_img));
        ggml_cl_set_arg_int4(kernel, 2, 8, (int) packed_linear, npack, n_kv_padded);
        ggml_cl_set_arg_int4(kernel, 3, kv_heads_total, kv_heads_total, opack, 0);
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, gws, lws, dst);
    }

    {
        size_t lws[3] = {(size_t) sched.pv_lws0, 1, (size_t) sched.pv_lws2};
        const int blocks = ggml_cl_round_up_div(opack, 8);
        const size_t groups_z = (size_t) ggml_cl_round_up_div(blocks, sched.pv_lws2);
        const size_t groups_x = (size_t) ggml_cl_round_up_div(q_width, sched.pv_lws0);
        size_t gws[3] = {
            lws[0] * groups_z,
            groups_x,
            (size_t) kv_heads_total * lws[2],
        };

        cl_kernel kernel = xstate.kernel_pv_gemm;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &s.v_packed_buf));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &s.xmem_pv));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &pv_prob_img));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem), &s.out_img));
        ggml_cl_set_arg_int4(kernel, 4, kv_heads_total, opack, q_width, 32);
        ggml_cl_set_arg_int4(kernel, 5, npack, 0, 0, kv_heads_total);
        ggml_cl_set_arg_int4(kernel, 6, kv_heads_total * q_width, npack, q_width, 1);
        ggml_cl_set_arg_int4(kernel, 7, 1, 0, 0, 0);
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, gws, lws, dst);
    }

    {
        size_t gws[3] = {ggml_cl_round_up((size_t) n_q, 8), (size_t) heads_total, (size_t) opack};
        size_t lws[3] = {8, 1, (size_t) ((opack <= 32) ? opack : 1)};
        cl_kernel kernel = xstate.kernel_img_to_f32;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extra_o->data_device));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_ulong), &offset_o));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &s.out_img));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int),      &d_head_v));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int),      &n_q));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(int),      &n_head));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(int),      &n_head_kv));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(int),      &n_batch));
        CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_ulong), &dst->nb[1]));
        CL_CHECK(clSetKernelArg(kernel, 9, sizeof(cl_ulong), &dst->nb[2]));
        CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &dst->nb[3]));
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, gws, lws, dst);
    }
}

#endif // GGML_OPENCL_USE_ADRENO_KERNELS


// A region of buf as a sub-buffer. buf may itself be a sub-buffer, which cannot be divided again:
// the region is then taken from its parent.
static cl_mem ggml_cl_fa_sub_buffer(cl_mem buf, cl_buffer_region region, cl_int * err) {
    cl_mem parent = NULL;
    if (clGetMemObjectInfo(buf, CL_MEM_ASSOCIATED_MEMOBJECT, sizeof(parent), &parent, NULL) == CL_SUCCESS && parent != NULL) {
        size_t off = 0;
        CL_CHECK(clGetMemObjectInfo(buf, CL_MEM_OFFSET, sizeof(off), &off, NULL));
        region.origin += off;
        buf = parent;
    }
    return clCreateSubBuffer(buf, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, err);
}

// the folded cast that K or V is (or is a view of), nullptr when there is none
static ggml_cl_fa_cast_fold * ggml_cl_fa_cast_find(ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t) {
    const ggml_tensor * base = t->view_src != nullptr ? t->view_src : t;
    for (ggml_cl_fa_cast_fold & f : backend_ctx->fa_cast_folds) {
        if (f.cpy == base) {
            return &f;
        }
    }
    return nullptr;
}

// The f32 source of a folded cast as t (the cast, or a view of it) reads it: byte strides and
// span. A contiguous source has the layout of t at twice the strides; a strided one is read as
// the cast itself or through a PERMUTE of it.
static void ggml_cl_fa_cast_src_layout(const ggml_cl_fa_cast_fold * f, const ggml_tensor * t, cl_ulong * nb, size_t * nbytes) {
    const ggml_tensor * s = f->cpy->src[0];
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        nb[i] = 2 * t->nb[i];
    }
    *nbytes = 2 * ggml_nbytes(t);
    if (!ggml_is_contiguous(s)) {
        const int32_t   id[GGML_MAX_DIMS] = { 0, 1, 2, 3 };
        const int32_t * ax = t == f->cpy ? id : (const int32_t *) t->op_params;
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            nb[ax[i]] = s->nb[i];
        }
        *nbytes = ggml_nbytes(s);
    }
}

static void ggml_cl_flash_attn_prefill_bin(ggml_backend_t backend, const ggml_tensor * q, const ggml_tensor * k, ggml_tensor * dst) {
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    GGML_ASSERT(q->extra);
    GGML_ASSERT(k->extra);
    GGML_ASSERT(v->extra);
    GGML_ASSERT(dst->extra);
    if (mask) {
        GGML_ASSERT(mask->extra);
    }
    if (sinks) {
        GGML_ASSERT(sinks->extra);
    }

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;
    cl_context context = backend_ctx->context;

    const int n_q = q->ne[1];
    const int n_kv = k->ne[1];
    const int d_head_q = q->ne[0];
    const int d_head_v = v->ne[0];
    const int n_head = q->ne[2];
    const int n_head_kv = k->ne[2];
    const int n_batch = q->ne[3];

    const std::pair<int, int> dk_dv = {d_head_q, d_head_v};
    cl_kernel kernel = backend_ctx->fa.kernel_flash_attn_f32_f16_bin;
    GGML_ASSERT(kernel != NULL);

    ggml_tensor_extra_cl * extra_q = (ggml_tensor_extra_cl *)q->extra;
    ggml_tensor_extra_cl * extra_k = (ggml_tensor_extra_cl *)k->extra;
    ggml_tensor_extra_cl * extra_v = (ggml_tensor_extra_cl *)v->extra;
    ggml_tensor_extra_cl * extra_o = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl * extra_mask = mask ? (ggml_tensor_extra_cl *)mask->extra : NULL;
    ggml_tensor_extra_cl * extra_sinks = sinks ? (ggml_tensor_extra_cl *)sinks->extra : NULL;

    cl_ulong offset_q = extra_q->offset + q->view_offs;
    cl_ulong offset_o = extra_o->offset + dst->view_offs;

    cl_mem   mask_buffer = extra_mask ? extra_mask->data_device : NULL;
    cl_ulong offset_mask = extra_mask ? extra_mask->offset + mask->view_offs : 0;
    cl_mem   sinks_buffer = extra_sinks ? extra_sinks->data_device : NULL;
    cl_ulong offset_sinks = extra_sinks ? extra_sinks->offset + sinks->view_offs : 0;

    const cl_ulong q_nb1 = q->nb[1];
    const cl_ulong q_nb2 = q->nb[2];
    const cl_ulong q_nb3 = q->nb[3];

    cl_mem   k_data_device = extra_k->data_device;
    cl_ulong offset_k = extra_k->offset + k->view_offs;
    cl_ulong k_nb1 = k->nb[1];
    cl_ulong k_nb2 = k->nb[2];
    cl_ulong k_nb3 = k->nb[3];

    cl_mem   v_data_device = extra_v->data_device;
    cl_ulong offset_v = extra_v->offset + v->view_offs;
    cl_ulong v_nb1 = v->nb[1];
    cl_ulong v_nb2 = v->nb[2];
    cl_ulong v_nb3 = v->nb[3];

    const cl_ulong o_nb1 = dst->nb[1];
    const cl_ulong o_nb2 = dst->nb[2];
    const cl_ulong o_nb3 = dst->nb[3];

    const cl_ulong mask_nb1 = mask ? mask->nb[1] : 0;
    const cl_ulong mask_nb2 = mask ? mask->nb[2] : 0;
    const cl_ulong mask_nb3 = mask ? mask->nb[3] : 0;
    const int mask_ne2 = mask ? mask->ne[2] : 0;
    const int mask_ne3 = mask ? mask->ne[3] : 0;

    float * params      = (float *)dst->op_params;
    float scale         = params[0];
    float max_bias      = params[1];
    float logit_softcap = params[2];

    // NULL mask means full (bidirectional) attention; causal attention supplies an explicit mask (see #23800)
    const int is_causal = 0;

    const int n_head_log2_val = n_head > 0 ? 1u << (int)floorf(log2f((float)n_head)) : 0;
    const float n_head_log2_f = n_head_log2_val > 0 ? (float)n_head_log2_val : 1.0f;
    const float m0 = powf(2.0f, -(max_bias) / n_head_log2_f);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2_f);

    const bool is_q8_0 = q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_Q8_0 && v->type == GGML_TYPE_Q8_0;

    ggml_cl_flash_attn_temp_buffer temp_k;
    ggml_cl_flash_attn_temp_buffer temp_v;
    ggml_cl_flash_attn_temp_buffer temp_k_aos;
    ggml_cl_flash_attn_temp_buffer temp_v_aos;

    if (is_q8_0) {
        ggml_cl_flash_attn_reconstruct_aos(
            backend_ctx, k, temp_k_aos, k_data_device, offset_k, k_nb1, k_nb2, k_nb3);

        ggml_cl_flash_attn_reconstruct_aos(
            backend_ctx, v, temp_v_aos, v_data_device, offset_v, v_nb1, v_nb2, v_nb3);

        bool k_done = ggml_cl_flash_attn_dequant_kv_gpu(
            backend_ctx, k, GGML_TYPE_F16, k_data_device, offset_k, k_nb1, k_nb2, k_nb3,
            temp_k, k_data_device, offset_k, k_nb1, k_nb2, k_nb3);

        bool v_done = ggml_cl_flash_attn_dequant_kv_gpu(
            backend_ctx, v, GGML_TYPE_F16, v_data_device, offset_v, v_nb1, v_nb2, v_nb3,
            temp_v, v_data_device, offset_v, v_nb1, v_nb2, v_nb3);

        GGML_ASSERT(k_done && v_done);
    }

    // Allocate input/output memory buffers
    cl_mem mem_matrixQ;
    cl_mem mem_matrixK;
    cl_mem mem_matrixV;
    cl_mem mem_matrixO;
    cl_buffer_region region;
    cl_int err;

    region.origin = offset_q;
    region.size = ggml_nbytes(q);
    mem_matrixQ = ggml_cl_fa_sub_buffer(extra_q->data_device, region, &err);
    CL_CHECK(err);

    // a folded f32 -> f16 cast of K or V: repack from its f32 source
    cl_ulong rk_nb[GGML_MAX_DIMS] = { 0, k_nb1, k_nb2, k_nb3 };
    cl_ulong rv_nb[GGML_MAX_DIMS] = { 0, v_nb1, v_nb2, v_nb3 };
    size_t   k_nbytes = ggml_nbytes(k);
    size_t   v_nbytes = ggml_nbytes(v);
    ggml_cl_fa_cast_fold * cast_k = ggml_cl_fa_cast_find(backend_ctx, k);
    ggml_cl_fa_cast_fold * cast_v = ggml_cl_fa_cast_find(backend_ctx, v);
    const bool k_f32 = cast_k != nullptr && !cast_k->cast;
    const bool v_f32 = cast_v != nullptr && !cast_v->cast;
    if (k_f32) {
        const ggml_tensor * s = cast_k->cpy->src[0];
        const ggml_tensor_extra_cl * es = (const ggml_tensor_extra_cl *) s->extra;
        k_data_device = es->data_device;
        offset_k      = es->offset + s->view_offs + (k == cast_k->cpy ? 0 : 2 * k->view_offs);
        cast_k->done  = true;
        ggml_cl_fa_cast_src_layout(cast_k, k, rk_nb, &k_nbytes);
    }
    if (v_f32) {
        const ggml_tensor * s = cast_v->cpy->src[0];
        const ggml_tensor_extra_cl * es = (const ggml_tensor_extra_cl *) s->extra;
        v_data_device = es->data_device;
        offset_v      = es->offset + s->view_offs + (v == cast_v->cpy ? 0 : 2 * v->view_offs);
        cast_v->done  = true;
        ggml_cl_fa_cast_src_layout(cast_v, v, rv_nb, &v_nbytes);
    }

    region.origin = offset_k;
    region.size = is_q8_0 ? (size_t) k_nb3 * (size_t) k->ne[3] : k_nbytes;
    mem_matrixK = ggml_cl_fa_sub_buffer(k_data_device, region, &err);
    CL_CHECK(err);

    region.origin = offset_v;
    region.size = is_q8_0 ? (size_t) v_nb3 * (size_t) v->ne[3] : v_nbytes;
    mem_matrixV = ggml_cl_fa_sub_buffer(v_data_device, region, &err);
    CL_CHECK(err);

    region.origin = offset_o;
    region.size = ggml_nbytes(dst);
    mem_matrixO = ggml_cl_fa_sub_buffer(extra_o->data_device, region, &err);
    CL_CHECK(err);

    cl_image_format img_fmt_1d = { CL_RGBA, CL_FLOAT};
    cl_image_desc img_desc_1d;

    // use image 1d buffer used as fallback when on mask is applied
    cl_mem  mem_tex_mask_fallback_1dbuf;
    img_fmt_1d = { CL_RGBA, CL_HALF_FLOAT};
    memset(&img_desc_1d, 0, sizeof(img_desc_1d));
    img_desc_1d.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    img_desc_1d.image_width = 1;
    img_desc_1d.buffer = mem_matrixK;
    mem_tex_mask_fallback_1dbuf = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt_1d, &img_desc_1d, NULL, &err);
    CL_CHECK(err);

    cl_mem  mem_tex_matrixO_1dbuf;
    img_fmt_1d = { CL_RGBA, CL_FLOAT};
    memset(&img_desc_1d, 0, sizeof(img_desc_1d));
    img_desc_1d.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    img_desc_1d.image_width = ggml_nbytes(dst) / 4 / 4;
    img_desc_1d.buffer = mem_matrixO;
    mem_tex_matrixO_1dbuf = clCreateImage(context, CL_MEM_WRITE_ONLY, &img_fmt_1d, &img_desc_1d, NULL, &err);
    CL_CHECK(err);

    // The bin kernel requires 2d (or 3d) buffers packed for data loading/multiplication.
    // These repack kernels launch across all buffers to ensure compatibility
    cl_mem  mem_tex_matrixMask_1dbuf = NULL;
    cl_mem  mem_matrixMask = NULL;
    cl_mem  mem_matrixMask_padded = NULL;
    cl_ulong mask_nb1_padded = mask_nb1, mask_nb2_padded = mask_nb2, mask_nb3_padded = mask_nb3;
    if (extra_mask) {
        // allocate mem_matrixMask w/ new padded size
        size_t n_kv_padded = GGML_PAD(n_kv, 4);
        size_t mask_nb_padded = n_kv_padded * sizeof(cl_half) * mask->ne[1] * mask->ne[2] * mask->ne[3];

        // apply offset and create subBuffer for mask
        region.origin = offset_mask;
        region.size = ggml_nbytes(mask);
        mem_matrixMask = ggml_cl_fa_sub_buffer(extra_mask->data_device, region, &err);
        CL_CHECK(err);

        {
            // create padded mask to contain all data
            mem_matrixMask_padded = clCreateBuffer(context, CL_MEM_ALLOC_HOST_PTR, mask_nb_padded, NULL, &err);
            CL_CHECK(err);

            // pass extra_mask->data_device, mem_matrixMask to kernel for copying/padding
            mask_nb1_padded = (cl_ulong)n_kv_padded * sizeof(cl_half);
            mask_nb2_padded = mask_nb1_padded * (cl_ulong)mask->ne[1];
            mask_nb3_padded = mask_nb2_padded * (cl_ulong)mask->ne[2];

            cl_kernel repack_mask = backend_ctx->fa.kernel_repack_mask_for_wmm;
            CL_CHECK(clSetKernelArg(repack_mask, 0, sizeof(cl_mem),   &mem_matrixMask));
            CL_CHECK(clSetKernelArg(repack_mask, 1, sizeof(cl_ulong), &mask_nb1));
            CL_CHECK(clSetKernelArg(repack_mask, 2, sizeof(cl_ulong), &mask_nb2));
            CL_CHECK(clSetKernelArg(repack_mask, 3, sizeof(cl_ulong), &mask_nb3));
            CL_CHECK(clSetKernelArg(repack_mask, 4, sizeof(int),      &mask_ne2));
            CL_CHECK(clSetKernelArg(repack_mask, 5, sizeof(cl_mem),   &mem_matrixMask_padded));
            CL_CHECK(clSetKernelArg(repack_mask, 6, sizeof(cl_ulong), &mask_nb1_padded));
            CL_CHECK(clSetKernelArg(repack_mask, 7, sizeof(cl_ulong), &mask_nb2_padded));
            CL_CHECK(clSetKernelArg(repack_mask, 8, sizeof(cl_ulong), &mask_nb3_padded));

            size_t repack_mask_gws[3] = {(size_t)n_kv, (size_t)mask->ne[1], (size_t)mask_ne2 * (size_t)mask->ne[3]};
            backend_ctx->enqueue_ndrange_kernel(repack_mask, 3, repack_mask_gws, NULL, dst);
        }

        // use image 1d buffer for matrix Mask (padded row stride)
        cl_image_format img_fmt_mask_1d = { CL_RGBA, CL_HALF_FLOAT};
        cl_image_desc img_desc_mask_1d;
        memset(&img_desc_mask_1d, 0, sizeof(img_desc_mask_1d));
        img_desc_mask_1d.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc_mask_1d.image_width = mask_nb_padded / 2 / 4;
        img_desc_mask_1d.buffer = mem_matrixMask_padded;
        mem_tex_matrixMask_1dbuf = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt_mask_1d, &img_desc_mask_1d, NULL, &err);
        CL_CHECK(err);
    }

    // WMM QK uses repacked 3D images.
    // Q image: rows, heads, packed depth.
    cl_image_format img_fmt_3d = { CL_RGBA, CL_HALF_FLOAT };
    cl_image_desc   img_desc_3d;

    memset(&img_desc_3d, 0, sizeof(img_desc_3d));
    img_desc_3d.image_type   = CL_MEM_OBJECT_IMAGE3D;
    img_desc_3d.image_width  = (size_t)n_q;
    img_desc_3d.image_height = (size_t)n_batch * (size_t)n_head;
    img_desc_3d.image_depth  = (size_t)d_head_q / 4;
    cl_mem img_q_wmm = NULL;
    img_q_wmm = clCreateImage(context, CL_MEM_READ_WRITE, &img_fmt_3d, &img_desc_3d, NULL, &err);
    CL_CHECK(err);

    {
        cl_kernel repack_q = backend_ctx->fa.kernel_repack_q_for_wmm;
        CL_CHECK(clSetKernelArg(repack_q, 0, sizeof(cl_mem),   &mem_matrixQ));
        CL_CHECK(clSetKernelArg(repack_q, 1, sizeof(cl_ulong), &q_nb1));
        CL_CHECK(clSetKernelArg(repack_q, 2, sizeof(cl_ulong), &q_nb2));
        CL_CHECK(clSetKernelArg(repack_q, 3, sizeof(cl_ulong), &q_nb3));
        CL_CHECK(clSetKernelArg(repack_q, 4, sizeof(int),      &n_head));
        CL_CHECK(clSetKernelArg(repack_q, 5, sizeof(cl_mem),   &img_q_wmm));

        size_t repack_q_gws[3] = {(size_t)d_head_q / 4, (size_t)n_q, (size_t)n_batch * (size_t)n_head};
        backend_ctx->enqueue_ndrange_kernel(repack_q, 3, repack_q_gws, NULL, dst);
    }

    // K image: columns, row groups, KV heads.
    const size_t n_kv_row4 = ((size_t)n_kv + 3) / 4;

    memset(&img_desc_3d, 0, sizeof(img_desc_3d));
    img_desc_3d.image_type   = CL_MEM_OBJECT_IMAGE3D;
    img_desc_3d.image_width  = (size_t)d_head_q;
    img_desc_3d.image_height = n_kv_row4;
    img_desc_3d.image_depth  = (size_t)n_batch * (size_t)n_head_kv;
    cl_mem img_k_wmm = NULL;
    img_k_wmm = clCreateImage(context, CL_MEM_READ_WRITE, &img_fmt_3d, &img_desc_3d, NULL, &err);
    CL_CHECK(err);

    {
        cl_kernel repack_k = k_f32 ? backend_ctx->fa.kernel_repack_k_for_wmm_f32 : backend_ctx->fa.kernel_repack_k_for_wmm;
        CL_CHECK(clSetKernelArg(repack_k, 0, sizeof(cl_mem),   &mem_matrixK));
        CL_CHECK(clSetKernelArg(repack_k, 1, sizeof(cl_ulong), &rk_nb[1]));
        CL_CHECK(clSetKernelArg(repack_k, 2, sizeof(cl_ulong), &rk_nb[2]));
        CL_CHECK(clSetKernelArg(repack_k, 3, sizeof(cl_ulong), &rk_nb[3]));
        CL_CHECK(clSetKernelArg(repack_k, 4, sizeof(int),      &n_head_kv));
        CL_CHECK(clSetKernelArg(repack_k, 5, sizeof(int),      &n_kv));
        CL_CHECK(clSetKernelArg(repack_k, 6, sizeof(cl_mem),   &img_k_wmm));

        // the f32 kernel takes 4 values of 4 rows per work-item
        size_t repack_k_gws[3] = {(size_t)(k_f32 ? d_head_q / 4 : d_head_q), n_kv_row4, (size_t)n_batch * (size_t)n_head_kv};
        backend_ctx->enqueue_ndrange_kernel(repack_k, 3, repack_k_gws, NULL, dst);
    }

    // V image: kv-rows (contracted), packed head-dim groups, KV heads.
    memset(&img_desc_3d, 0, sizeof(img_desc_3d));
    img_desc_3d.image_type   = CL_MEM_OBJECT_IMAGE3D;
    img_desc_3d.image_width  = (size_t)n_kv;
    img_desc_3d.image_height = (size_t)d_head_v / 4;
    img_desc_3d.image_depth  = (size_t)n_batch * (size_t)n_head_kv;
    cl_mem img_v_wmm = NULL;
    img_v_wmm = clCreateImage(context, CL_MEM_READ_WRITE, &img_fmt_3d, &img_desc_3d, NULL, &err);
    CL_CHECK(err);

    {
        cl_kernel repack_v = v_f32 ? backend_ctx->fa.kernel_repack_v_for_wmm_f32 : backend_ctx->fa.kernel_repack_v_for_wmm;
        CL_CHECK(clSetKernelArg(repack_v, 0, sizeof(cl_mem),   &mem_matrixV));
        CL_CHECK(clSetKernelArg(repack_v, 1, sizeof(cl_ulong), &rv_nb[1]));
        CL_CHECK(clSetKernelArg(repack_v, 2, sizeof(cl_ulong), &rv_nb[2]));
        CL_CHECK(clSetKernelArg(repack_v, 3, sizeof(cl_ulong), &rv_nb[3]));
        CL_CHECK(clSetKernelArg(repack_v, 4, sizeof(int),      &n_head_kv));
        CL_CHECK(clSetKernelArg(repack_v, 5, sizeof(cl_mem),   &img_v_wmm));

        size_t repack_v_gws[3] = {(size_t)d_head_v / 4, (size_t)n_kv, (size_t)n_batch * (size_t)n_head_kv};
        backend_ctx->enqueue_ndrange_kernel(repack_v, 3, repack_v_gws, NULL, dst);
    }

    cl_int enable_mask = (extra_mask) ? 1 : 0;
    mask_buffer = extra_mask ? mem_tex_matrixMask_1dbuf : mem_tex_mask_fallback_1dbuf;

    cl_mem mem_sinksBuf = NULL;
    cl_mem mem_tex_sinks_1dbuf = NULL;
    cl_int enable_sinks = (sinks_buffer != NULL) ? 1 : 0;
    if (enable_sinks) {
        region.origin = offset_sinks;
        region.size = ggml_nbytes(sinks);
        mem_sinksBuf = ggml_cl_fa_sub_buffer(extra_sinks->data_device, region, &err);
        CL_CHECK(err);

        cl_image_format img_fmt_sinks_1d = { CL_R, CL_FLOAT };
        cl_image_desc img_desc_sinks_1d;
        memset(&img_desc_sinks_1d, 0, sizeof(img_desc_sinks_1d));
        img_desc_sinks_1d.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc_sinks_1d.image_width = (size_t)n_head;
        img_desc_sinks_1d.buffer = mem_sinksBuf;
        mem_tex_sinks_1dbuf = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt_sinks_1d, &img_desc_sinks_1d, NULL, &err);
        CL_CHECK(err);
    } else {
        // The image obj cannot be null so we back with buffer of size 1 and use matrixK to back because it always exists
        cl_image_format img_fmt_sinks_fallback = { CL_R, CL_FLOAT };
        cl_image_desc img_desc_sinks_fallback;
        memset(&img_desc_sinks_fallback, 0, sizeof(img_desc_sinks_fallback));
        img_desc_sinks_fallback.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc_sinks_fallback.image_width = 1;
        img_desc_sinks_fallback.buffer = mem_matrixK;
        mem_tex_sinks_1dbuf = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt_sinks_fallback, &img_desc_sinks_fallback, NULL, &err);
        CL_CHECK(err);
    }

    cl_uint arg = 0;

    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &mem_tex_matrixO_1dbuf));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(float),    &scale));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &n_q));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &n_kv));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &is_causal));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &n_head));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &q_nb1));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &q_nb2));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &q_nb3));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &k_nb1));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &k_nb2));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &k_nb3));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &v_nb1));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &v_nb2));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &v_nb3));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &o_nb1));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &o_nb2));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &o_nb3));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(float),    &max_bias));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(float),    &m0));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(float),    &m1));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &n_head_log2_val));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(float),    &logit_softcap));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &n_head_kv));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &mask_buffer));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &enable_mask));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &mask_nb1_padded));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &mask_nb2_padded));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &mask_nb3_padded));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &mask_ne2));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &mask_ne3));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &mem_tex_sinks_1dbuf));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &enable_sinks));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &img_q_wmm));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &img_k_wmm));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &img_v_wmm));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &d_head_q));

    size_t global_work_size[3], local_work_size[3];

    const int n_waves_v = d_head_q / 64;

    local_work_size[0] = 64;
    local_work_size[1] = n_waves_v;
    local_work_size[2] = 1;

    global_work_size[0] = 64;
    global_work_size[1] = ((n_q + 64 - 1) / 64) * n_waves_v;
    global_work_size[2] = n_batch * n_head;

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

    CL_CHECK(clReleaseMemObject(mem_tex_matrixO_1dbuf));
    CL_CHECK(clReleaseMemObject(mem_tex_mask_fallback_1dbuf));
    CL_CHECK(clReleaseMemObject(img_q_wmm));
    CL_CHECK(clReleaseMemObject(img_k_wmm));
    CL_CHECK(clReleaseMemObject(img_v_wmm));

    if (mem_tex_matrixMask_1dbuf) {
        CL_CHECK(clReleaseMemObject(mem_tex_matrixMask_1dbuf));
    }
    if (mem_matrixMask) {
        CL_CHECK(clReleaseMemObject(mem_matrixMask));
    }
    if (mem_matrixMask_padded) {
        CL_CHECK(clReleaseMemObject(mem_matrixMask_padded));
    }
    if (mem_tex_sinks_1dbuf) {
        CL_CHECK(clReleaseMemObject(mem_tex_sinks_1dbuf));
    }
    if (mem_sinksBuf) {
        CL_CHECK(clReleaseMemObject(mem_sinksBuf));
    }
    CL_CHECK(clReleaseMemObject(mem_matrixQ));
    CL_CHECK(clReleaseMemObject(mem_matrixK));
    CL_CHECK(clReleaseMemObject(mem_matrixV));
    CL_CHECK(clReleaseMemObject(mem_matrixO));
}

bool ggml_cl_flash_attn_sparse(ggml_backend_t backend, const ggml_tensor * q, const ggml_tensor * k, ggml_tensor * dst);
static bool ggml_cl_flash_attn_sparse_q8(ggml_backend_t backend, const ggml_tensor * q, const ggml_tensor * k, ggml_tensor * dst);
static bool ggml_cl_flash_attn_decompose_q4(ggml_backend_t backend, const ggml_tensor * q, const ggml_tensor * k, ggml_tensor * dst);

// coopmat FA kernel set for K / V head sizes dk / dv, -1 if there is none; the order matches the builder in
// mul_mat_adreno.cpp
static int ggml_cl_fa_coopmat_hd_idx(int64_t dk, int64_t dv) {
    static const int hds[11][2] = { { 64, 64 }, { 128, 128 }, { 256, 256 }, { 512, 512 }, { 80, 80 }, { 96, 96 }, { 112, 112 },
                                    { 96, 64 }, { 192, 128 }, { 320, 256 }, { 576, 512 } };
    for (int i = 0; i < 11; i++) {
        if (hds[i][0] == dk && hds[i][1] == dv) {
            return i;
        }
    }
    return -1;
}

static int ggml_cl_fa_coopmat_kv_idx(ggml_type t) {
    return t == GGML_TYPE_F16 ? 0 : t == GGML_TYPE_Q8_0 ? 1 : t == GGML_TYPE_Q4_0 ? 2 : -1;
}

// int8 Q K^T, GGML_OPENCL_FA_COOPMAT_I8=0 disables it
bool ggml_cl_fa_coopmat_i8_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_OPENCL_FA_COOPMAT_I8"); return !(e && e[0] == '0'); }();
    return on;
}

// Query and KV rows from which the int8 scores pay. Head 96 and 128: 2048 KV rows and 256 query rows, or more than
// 128 query rows when gqa (query heads per KV head) is 2 or more. Head 256 and 512: 64 / 256 (128 KV rows
// per step at head 512). GGML_OPENCL_FA_COOPMAT_I8_MIN_KV sets the KV bound and drops the query bound to 64.
static bool ggml_cl_fa_coopmat_i8_rows(int dk, int gqa, int n_q, int n_kv) {
    static const int min_kv = [] { const char * e = getenv("GGML_OPENCL_FA_COOPMAT_I8_MIN_KV"); return e ? atoi(e) : -1; }();
    return n_q >= (min_kv >= 0 || dk > 128 ? 64 : gqa >= 2 ? 129 : 256) &&
           n_kv >= (min_kv >= 0 ? min_kv : dk <= 128 ? 2048 : 256) && (dk != 512 || n_kv % 128 == 0);
}

// Fused coopmat flash attention (cl_qcom_kernel_cooperative_matrix, Adreno 850): DK = DV = 64, 128, 256, 512
// (+ 96, DK/DV 96/64, 192/128, 320/256, 576/512; 80 and 112 f16 only), f32 Q, f16 / q8_0 / q4_0 K/V, f16 mask or none, sinks, ALiBi, logit softcap, KV length a
// multiple of 64. K/V row lists (ggml_flash_attn_ext_rows): f16 and head sizes 64, 128, 256 only.
bool ggml_cl_fa_coopmat_can_use(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * op) {
    const ggml_tensor * rows = op->src[5];   // K/V row lists (ggml_flash_attn_ext_rows)
    const ggml_tensor * q    = op->src[0];
    const int hi = ggml_cl_fa_coopmat_hd_idx(q->ne[0], op->src[2]->ne[0]);
    const int ti = ggml_cl_fa_coopmat_kv_idx(op->src[1]->type);
    if (hi < 0 || ti < 0 || (ti != 0 && (hi == 4 || hi == 6)) || (rows && (ti != 0 || hi > 2))) {
        return false;
    }
    // kernels are built lazily (first buffer allocation), after supports_op is first asked:
    // gate on the device capability; ggml_cl_fa_coopmat_run checks that the kernel did build
    if (!backend_ctx || !backend_ctx->fa_coopmat_possible ||
        (backend_ctx->kernels_loaded && ((backend_ctx->fa.fa_coopmat[ti][hi].plain == nullptr &&
                                          !(!rows && ti == 0 && hi == 3 && backend_ctx->fa.fa_coopmat[ti][hi].i8 != nullptr)) ||
                                         (rows && backend_ctx->fa.fa_coopmat[ti][hi].rows == nullptr)))) {
        return false;
    }
    const ggml_tensor * k     = op->src[1];
    const ggml_tensor * v     = op->src[2];
    const ggml_tensor * mask  = op->src[3];
    const ggml_tensor * sinks = op->src[4];
    // f16 K/V: the generic kernels are faster for DK 256 decode and at DK 512 (gemma-4 E4B on the 850), except
    // for the DK 512 prefill that the int8 kernel takes
    if (!rows && k->type == GGML_TYPE_F16 && q->ne[0] == 512) {
        float softcap;
        memcpy(&softcap, (const float *) op->op_params + 2, sizeof(float));
        if (hi != 3 || !ggml_cl_fa_coopmat_i8_enabled() || softcap != 0.0f ||
            !ggml_cl_fa_coopmat_i8_rows(512, 1, (int) q->ne[1], (int) k->ne[1])) {
            return false;
        }
    }
    if (!rows && k->type == GGML_TYPE_F16 && q->ne[0] == 256 && q->ne[1] < 64) {
        return false;
    }
    // no n_kv_max hint (the decomposed path serves the gathered QSA cells)
    if (ggml_get_op_params_i32(op, 4) > 0 || ggml_flash_attn_ext_has_bias(op)) {
        return false;
    }
    if (sinks != nullptr && (sinks->type != GGML_TYPE_F32 || sinks->ne[0] != q->ne[2] || !ggml_is_contiguous(sinks))) {
        return false;
    }
    // with K/V rows: n_kv = the row list length, one q/mask slice per list, K/V shared by all slices
    const int64_t n_kv     = rows ? rows->ne[0] : k->ne[1];
    const int64_t n_slices = rows ? rows->ne[1] : 1;
    if (rows && (rows->type != GGML_TYPE_I32 || rows->nb[0] != sizeof(int32_t) || rows->ne[2] != 1 || rows->ne[3] != 1)) {
        return false;
    }
    // no mask (encoders): the kernel reads a zero row instead; K/V rows always come with a mask
    if (mask == nullptr ? rows != nullptr :
        (mask->type != GGML_TYPE_F16 || mask->ne[0] < n_kv || mask->ne[1] < q->ne[1] || mask->ne[2] != 1 ||
         mask->ne[3] != n_slices || mask->nb[0] != sizeof(ggml_fp16_t))) {
        return false;
    }
    if (q->type != GGML_TYPE_F32 || v->type != k->type || op->type != GGML_TYPE_F32) {
        return false;
    }
    // Single-token decode over a short cache stays on the decomposed decode, which is as fast or
    // faster there: Llama-3.2-3B tg64 at depth 0 is 37.9 vs 36.5 (Q4_0) and 35.5 vs 34.7 (Q4_K_M);
    // from 2048 cells on, coopmat is level or ahead. GGML_OPENCL_FA_COOPMAT_DECODE_MIN_KV overrides.
    // Head size 256 decode stays on the generic decode program at every depth (supports_op admits it
    // on E17): coopmat is 16.7 vs 19.3 t/s for gemma-3-4b tg32 @ d4096, 17.6 vs 19.9 for Qwen3.5-4B.
    // GGML_OPENCL_FA_COOPMAT_DECODE_MIN_KV_256 sets a threshold instead.
    // Only head sizes 128 and 256 take the generic decode: 64 has no FA decode path on E17, 80 / 96 / 112 are
    // far slower there (Phi-3.5 tg32 8.5 vs 32.4 at depth 0) and K/V head sizes that differ have none (576/512 MLA:
    // Youtu-LLM-2B tg32 9.8 vs 39).
    static const int64_t decode_min_kv = [] {
        const char * e = getenv("GGML_OPENCL_FA_COOPMAT_DECODE_MIN_KV");
        return e ? (int64_t) atoll(e) : (int64_t) 2048;
    }();
    static const int64_t decode_min_kv_256 = [] {
        const char * e = getenv("GGML_OPENCL_FA_COOPMAT_DECODE_MIN_KV_256");
        return e ? (int64_t) atoll(e) : INT64_MAX;
    }();
    if (!rows && k->type == GGML_TYPE_F16 && q->ne[1] == 1 && (q->ne[0] == 128 || q->ne[0] == 256) && q->ne[0] == v->ne[0] && n_kv < (q->ne[0] == 256 ? decode_min_kv_256 : decode_min_kv)) {
        return false;
    }
    // K/V rows are read 2 bytes at a time (f16 values, or q8_0 / q4_0 blocks)
    const size_t kv_ts = ggml_type_size(k->type);
    const int64_t n_head = q->ne[2], n_head_kv = k->ne[2];
    // KV tail: only the f16 prefill build of head 64 masks it (encoders)
    const bool kv_tail = !rows && hi == 0 && ti == 0 && n_kv > 64 && q->ne[1] >= 64;
    return k->ne[0] == q->ne[0] &&
           (n_kv % 64 == 0 || kv_tail) && v->ne[1] == k->ne[1] &&
           q->ne[3] == n_slices && k->ne[3] == 1 && v->ne[3] == 1 &&
           n_head_kv > 0 && n_head % n_head_kv == 0 && n_head / n_head_kv <= 64 && v->ne[2] == n_head_kv &&
           q->nb[0] == sizeof(float) && k->nb[0] == kv_ts && v->nb[0] == kv_ts &&
           (k->nb[1] % 2) == 0 && (v->nb[1] % 2) == 0 &&
           (k->nb[2] % 2) == 0 && (v->nb[2] % 2) == 0 && (k->view_offs % 2) == 0 && (v->view_offs % 2) == 0 &&
           ggml_is_contiguous(op);
}

// Prefill: the 64 query rows of a wave read their mask rows at the same KV position. llama pads n_kv to 256, so the
// rows are a multiple of 512 B apart and those reads share a few cache sets; at 2048 and 4096 KV rows (4096 B and
// 8192 B apart) one op takes 1.5-2x. The kernels read a copy with 64 B more per row instead, made once per graph
// and mask. GGML_OPENCL_FA_COOPMAT_MASK_PAD=0 reads the mask in place.
static void ggml_cl_fa_coopmat_mask_pad(ggml_backend_opencl_context * backend_ctx, const ggml_tensor * mask, const ggml_tensor * dst,
                                        int n_q, int n_kv, cl_mem & buf_m, cl_ulong & offm, cl_ulong & nbm1) {
    static const bool on = [] { const char * e = getenv("GGML_OPENCL_FA_COOPMAT_MASK_PAD"); return !(e && e[0] == '0'); }();
    cl_kernel kp = backend_ctx->fa_cm_mask_pad;
    const cl_ulong nbd1 = (cl_ulong) n_kv * sizeof(ggml_fp16_t) + 64;
    if (!on || kp == nullptr || n_q < 64 || n_kv % 64 != 0 || nbm1 % 128 == 64) {
        return;
    }
    const uint64_t graph = backend_ctx->graph_serial;
    auto * mc = backend_ctx->fa_cm_mask;
    int si = -1;
    for (int i = 0; i < 2; i++) {
        if (mc[i].mask == mask && mc[i].graph == graph && mc[i].n_q == n_q && mc[i].n_kv == n_kv) {
            si = i;
        }
    }
    if (si < 0) {
        // a copy of an earlier graph first, else the two of this graph in turn
        si = mc[0].graph != graph ? 0 : mc[1].graph != graph ? 1 : (backend_ctx->fa_cm_mask_evict ^= 1);
        mc[si].buf.allocate(backend_ctx->context, (size_t) n_q * nbd1);
        mc[si].mask  = mask;
        mc[si].graph = graph;
        mc[si].n_q   = n_q;
        mc[si].n_kv  = n_kv;
        cl_uint ai = 0;
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(cl_mem),   &buf_m));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(cl_ulong), &offm));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(cl_ulong), &nbm1));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(cl_mem),   &mc[si].buf.buffer));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(cl_ulong), &nbd1));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(int),      &n_q));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(int),      &n_kv));
        size_t g[3] = { ((size_t) n_q * (n_kv / 64) + 63) / 64 * 64, 1, 1 }, l[3] = { 64, 1, 1 };
        backend_ctx->enqueue_ndrange_kernel(kp, 1, g, l, dst);
    }
    buf_m = mc[si].buf.buffer;
    offm  = 0;
    nbm1  = nbd1;
}

static void ggml_cl_fa_coopmat_run(ggml_backend_t backend, ggml_tensor * dst) {
    auto * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    const ggml_tensor * q    = dst->src[0];
    const ggml_tensor * k    = dst->src[1];
    const ggml_tensor * v    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * rows = dst->src[5];

    const int dv = v->ne[0];
    const int hd_idx = ggml_cl_fa_coopmat_hd_idx(q->ne[0], dv);
    // q8_0 / q4_0 prefill: dequantize K and V to f16 once and run the f16 kernel, instead of every query
    // head and 64-row tile dequantizing the same blocks inside the kernel (which also spills). Costs one
    // layer's K and V in f16. Qwen3-4B pp512 @ d4096 on the 850: q8_0 K/V 468 -> 596 t/s, q4_0 479 -> 594
    // (f16 K/V 594). GGML_OPENCL_FA_COOPMAT_QDEQ=0 keeps the quantized build.
    static const bool qdeq_env = [] { const char * e = getenv("GGML_OPENCL_FA_COOPMAT_QDEQ"); return !(e && e[0] == '0'); }();
    // DK 512 has no f16 build, only the int8 prefill one
    const auto & f0 = backend_ctx->fa.fa_coopmat[0][hd_idx];
    const bool f16_512 = q->ne[0] == 512 && dv == 512 && f0.i8 != nullptr && ((const float *) dst->op_params)[2] == 0.0f &&
                         ggml_cl_fa_coopmat_i8_rows(512, 1, (int) q->ne[1], (int) k->ne[1]);
    const bool qdeq = qdeq_env && k->type != GGML_TYPE_F16 && q->ne[1] >= 64 &&
                      (q->ne[0] != 512 ? f0.plain != nullptr : f16_512) &&
                      backend_ctx->fa.fa_coopmat[ggml_cl_fa_coopmat_kv_idx(k->type)][hd_idx].deq != nullptr;
    const auto & fk = backend_ctx->fa.fa_coopmat[qdeq ? 0 : ggml_cl_fa_coopmat_kv_idx(k->type)][hd_idx];
    if (fk.plain == nullptr && (fk.i8 == nullptr || q->ne[0] != 512)) {
        GGML_ABORT("ggml_opencl: FLASH_ATTN_EXT was accepted for the coopmat kernel but it failed to build; "
                   "set GGML_OPENCL_FA_COOPMAT=0");
    }

    const int n_q       = q->ne[1];
    const int n_kv      = rows ? rows->ne[0] : k->ne[1];
    const int n_slices  = rows ? rows->ne[1] : 1;
    const int n_head    = q->ne[2];
    const int n_head_kv = k->ne[2];
    const int G         = n_head / n_head_kv;
    float scale, max_bias, softcap;
    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));
    if (softcap != 0.0f) {
        scale /= softcap;
    }
    const int   n_head_log2 = 1 << (int) floorf(log2f((float) n_head));
    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    // small batches (decode, spec verify): fold the G query heads sharing a kv head into one wave,
    // and split the KV across waves when there are too few of them to fill the GPU
    const int F       = (n_q < 64 && G > 1) ? G : 1;
    const int T       = 64 / F;
    const int n_rowwg = (n_q + T - 1) / T;
    const int n_waves = n_rowwg * (F == 1 ? n_head : n_head_kv) * n_slices * fk.ndv;
    int n_split = 1;
    if (n_waves < 48) {
        n_split = std::max(1, std::min(4, n_kv / 256));
    }
    int kv_per_split = (((n_kv + 63) / 64 + n_split - 1) / n_split) * 64;
    // n_q * G <= 4 query rows per kv head (decode at GQA 1-4, spec verify of up to 4 tokens at GQA 1) on the vector
    // kernel, split to about 512 waves: Phi-3.5-mini tg32 @ d4096 on the 850 13.0 -> 19.2 t/s, Llama-3.2-3B
    // 23.7 -> 25.7. More rows would need a second wave per kv head re-reading the KV: the matrix unit kernel,
    // which takes up to 64 rows per KV pass, is faster there.
    const bool use_vec = !rows && fk.vec && n_q * G <= 4;
    if (use_vec) {
        n_split = std::max(1, std::min(n_kv / 128, (512 + n_head_kv - 1) / n_head_kv));
        kv_per_split = ((n_kv / 64 + n_split - 1) / n_split) * 64;
    }

    // f16 DK 512 is only here for the int8 kernel, which takes the whole KV
    if (fk.plain == nullptr) {
        n_split = 1;
        kv_per_split = n_kv;
    }

    auto * eq = (ggml_tensor_extra_cl *) q->extra;
    auto * ek = (ggml_tensor_extra_cl *) k->extra;
    auto * ev = (ggml_tensor_extra_cl *) v->extra;
    auto * em = mask ? (ggml_tensor_extra_cl *) mask->extra : nullptr;
    auto * ed = (ggml_tensor_extra_cl *) dst->extra;
    const ggml_tensor * sinks = dst->src[4];
    auto * es = sinks ? (ggml_tensor_extra_cl *) sinks->extra : nullptr;
    // no mask: every row reads one zero row (stride 0), kept across calls; the FA_OPT_MASK build does not read it
    cl_mem   buf_m;
    cl_ulong offm, nbm1, nbm3;
    if (em) {
        buf_m = em->data_device;
        offm  = em->offset + mask->view_offs;
        nbm1  = mask->nb[1];
        nbm3  = mask->nb[3];
        if (!rows) {
            ggml_cl_fa_coopmat_mask_pad(backend_ctx, mask, dst, n_q, n_kv, buf_m, offm, nbm1);
        }
    } else {
        auto & zm = backend_ctx->prealloc_fa_cm_zero_mask;
        const size_t zm_size = (size_t) n_kv * sizeof(ggml_fp16_t);
        if (zm.size < zm_size) {
            zm.allocate(backend_ctx->context, zm_size);
            const cl_ushort zero = 0;
            CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, zm.buffer, &zero, sizeof(zero), 0, zm.size, 0, NULL, NULL));
        }
        buf_m = zm.buffer;
        offm  = 0;
        nbm1  = 0;
        nbm3  = 0;
    }
    // without sinks the mask buffer is passed as a placeholder
    cl_mem   buf_s     = es ? es->data_device : buf_m;
    cl_ulong offs      = es ? es->offset + sinks->view_offs : 0;
    cl_int   has_sinks = es ? 1 : 0;

    // base buffers + byte offsets: no per-call sub-buffers (host cost matters at decode)
    cl_ulong offq = eq->offset + q->view_offs;
    cl_ulong offk = ek->offset + k->view_offs;
    cl_ulong offv = ev->offset + v->view_offs;
    cl_ulong offd = ed->offset + dst->view_offs;

    const size_t part_rows = (size_t) n_split * n_head * n_q * n_slices;
    backend_ctx->prealloc_fa_cm_part_o.allocate(backend_ctx->context,  std::max<size_t>(16, n_split > 1 ? part_rows * dv * sizeof(float) : 16));
    backend_ctx->prealloc_fa_cm_part_ml.allocate(backend_ctx->context, std::max<size_t>(16, n_split > 1 ? part_rows * 2 * sizeof(float) : 16));

    cl_ulong nbq1 = q->nb[1], nbq2 = q->nb[2];
    cl_ulong nbk1 = k->nb[1], nbk2 = k->nb[2];
    cl_ulong nbv1 = v->nb[1], nbv2 = v->nb[2];

    // q8_0 / q4_0 K/V that set_tensor stored as SoA (not the KV cache, which set_rows keeps AoS): read an AoS copy
    cl_mem buf_k = ek->data_device;
    cl_mem buf_v = ev->data_device;
    ggml_cl_flash_attn_temp_buffer temp_k_aos;
    ggml_cl_flash_attn_temp_buffer temp_v_aos;
    cl_ulong nb3_unused;
    ggml_cl_flash_attn_reconstruct_aos(backend_ctx, k, temp_k_aos, buf_k, offk, nbk1, nbk2, nb3_unused);
    ggml_cl_flash_attn_reconstruct_aos(backend_ctx, v, temp_v_aos, buf_v, offv, nbv1, nbv2, nb3_unused);
    if (qdeq) {
        const auto & fq = backend_ctx->fa.fa_coopmat[ggml_cl_fa_coopmat_kv_idx(k->type)][hd_idx];
        auto deq = [&](const ggml_tensor * t, ggml_cl_buffer & out, cl_mem & buf, cl_ulong & off, cl_ulong & nb1, cl_ulong & nb2) {
            const cl_int nblk0 = (cl_int) (t->ne[0] / 32), ne1 = (cl_int) t->ne[1], n = nblk0 * ne1 * (cl_int) t->ne[2];
            out.allocate(backend_ctx->context, (size_t) n * 32 * sizeof(cl_half));
            cl_uint ai = 0;
            CL_CHECK(clSetKernelArg(fq.deq, ai++, sizeof(cl_mem),   &buf));
            CL_CHECK(clSetKernelArg(fq.deq, ai++, sizeof(cl_ulong), &off));
            CL_CHECK(clSetKernelArg(fq.deq, ai++, sizeof(cl_ulong), &nb1));
            CL_CHECK(clSetKernelArg(fq.deq, ai++, sizeof(cl_ulong), &nb2));
            CL_CHECK(clSetKernelArg(fq.deq, ai++, sizeof(cl_int),   &nblk0));
            CL_CHECK(clSetKernelArg(fq.deq, ai++, sizeof(cl_int),   &ne1));
            CL_CHECK(clSetKernelArg(fq.deq, ai++, sizeof(cl_int),   &n));
            CL_CHECK(clSetKernelArg(fq.deq, ai++, sizeof(cl_mem),   &out.buffer));
            size_t g[3] = { (size_t) (n + 63) / 64 * 64, 1, 1 }, l[3] = { 64, 1, 1 };
            backend_ctx->enqueue_ndrange_kernel(fq.deq, 1, g, l, dst);
            buf = out.buffer;
            off = 0;
            nb1 = (cl_ulong) t->ne[0] * sizeof(cl_half);
            nb2 = nb1 * ne1;
        };
        deq(k, backend_ctx->prealloc_fa_cm_k16, buf_k, offk, nbk1, nbk2);
        deq(v, backend_ctx->prealloc_fa_cm_v16, buf_v, offv, nbv1, nbv2);
    }

    cl_kernel kn;
    if (use_vec) {
        kn = fk.vec;
    } else if (rows) {
        kn = (F > 1 && fk.sb_rows) ? fk.sb_rows : fk.rows;
    } else {
        kn = (F > 1 && fk.sb) ? fk.sb : fk.plain;
    }
    // DV = 256 prefill: splitting O over two waves (each recomputing S, 1.5x the QK work) halves the
    // accumulators and wins in the models, pp512 @ d4096 on the 850: gemma-3-4b 855 -> 963,
    // Qwen3.5-4B 560 -> 593, gemma-3-1b 2415 -> 2782 (fa0: 846 / 533 / 2660). Reading Q from global
    // instead of local looked faster in test-backend-ops but loses 25% in the models, where Q is a
    // permuted view and the per-lane row reads stop coalescing.
    // GGML_OPENCL_FA_COOPMAT_256_SPLIT=0 keeps the plain build.
    static const bool split256 = !ggml_cl_env_flag_zero("GGML_OPENCL_FA_COOPMAT_256_SPLIT");
    int dv_waves = fk.ndv;
    if (!rows && !use_vec && F == 1 && fk.prefill && split256) {
        kn = fk.prefill;
        dv_waves = 2;
    }
    // without K/V rows the row-list argument is unused; q's buffer stands in
    auto * er = rows ? (ggml_tensor_extra_cl *) rows->extra : eq;
    cl_ulong offr = rows ? er->offset + rows->view_offs : 0;
    cl_ulong nbr1 = rows ? rows->nb[1] : 0;
    cl_ulong nbq3 = q->nb[3];
    // int8 Q K^T for head 96, 128 and 256 without softcap. Pays off from 256 query / 2048 KV rows (head 128)
    // and 128 / 256 (head 256); GGML_OPENCL_FA_COOPMAT_I8_MIN_KV overrides the bounds.
    cl_mem buf_q = eq->data_device;
    const auto & f8 = backend_ctx->fa.fa_coopmat[0][hd_idx];
    const bool i8 = f8.i8 != nullptr && !use_vec && !rows && n_slices == 1 && F == 1 && softcap == 0.0f &&
                    (k->type == GGML_TYPE_F16 || qdeq) && (dv != 256 || split256) &&
                    ggml_cl_fa_coopmat_i8_rows((int) q->ne[0], G, n_q, n_kv);
    GGML_ASSERT(i8 || kn != nullptr);
    if (i8) {
        const int dk = (int) q->ne[0];
        // once per head size
        static int i8_logged = 0;
        if (!(i8_logged & dk)) {
            i8_logged |= dk;
            GGML_LOG_INFO("ggml_opencl: coopmat FA with int8 scores (head %d, n_q %d, n_kv %d)\n", dk, n_q, n_kv);
        }
        // DK 512: Q as int8 rows, each followed by its f32 scale
        const size_t q_row = dk == 512 ? (size_t) dk + 32 : (size_t) dk * sizeof(float);
        const cl_int ns_k = (n_kv + 63) / 64, ns_q = (n_q + 63) / 64;
        auto & pk = backend_ctx->prealloc_fa_cm_i8_pk;
        auto & pq = backend_ctx->prealloc_fa_cm_i8_pq;
        auto & gn = backend_ctx->prealloc_fa_cm_i8_gain;
        auto & k8 = backend_ctx->prealloc_fa_cm_i8_k8;
        auto & qg = backend_ctx->prealloc_fa_cm_i8_qg;
        pk.allocate(backend_ctx->context, (size_t) ns_k * n_head_kv * dk * sizeof(float));
        pq.allocate(backend_ctx->context, (size_t) ns_q * n_head * dk * sizeof(float));
        gn.allocate(backend_ctx->context, (size_t) n_head_kv * (dk + 32) * sizeof(float));
        k8.allocate(backend_ctx->context, (size_t) n_head_kv * n_kv * dk);
        qg.allocate(backend_ctx->context, (size_t) n_head * n_q * q_row);
        const size_t nc = dk / 16;
        auto r64 = [](size_t x) { return (x + 63) / 64 * 64; };
        auto run = [&](cl_kernel kp, size_t g0, size_t g1) {
            size_t g[3] = { r64(g0), g1, 1 }, l[3] = { 64, 1, 1 };
            backend_ctx->enqueue_ndrange_kernel(kp, 2, g, l, dst);
        };
        cl_uint ai = 0;
        cl_kernel kp = f8.i8_pre[0];
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(cl_mem),   &buf_k));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(cl_ulong), &offk));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(cl_ulong), &nbk1));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(cl_ulong), &nbk2));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(cl_mem),   &pk.buffer));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(int),      &n_kv));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(int),      &n_head_kv));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(cl_int),   &ns_k));
        run(kp, (size_t) ns_k * n_head_kv * nc, 1);
        ai = 0;
        kp = f8.i8_pre[1];
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(cl_mem),   &buf_q));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(cl_ulong), &offq));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(cl_ulong), &nbq1));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(cl_ulong), &nbq2));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(cl_mem),   &pq.buffer));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(int),      &n_q));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(int),      &n_head));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(cl_int),   &ns_q));
        run(kp, ns_q * nc, n_head);
        ai = 0;
        kp = f8.i8_pre[2];
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(cl_mem),   &pk.buffer));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(cl_mem),   &pq.buffer));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(cl_mem),   &gn.buffer));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(int),      &n_head));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(int),      &n_head_kv));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(cl_int),   &ns_k));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(cl_int),   &ns_q));
        run(kp, 64, n_head_kv);
        ai = 0;
        kp = f8.i8_pre[3];
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(cl_mem),   &buf_k));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(cl_ulong), &offk));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(cl_ulong), &nbk1));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(cl_ulong), &nbk2));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(cl_mem),   &gn.buffer));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(cl_mem),   &k8.buffer));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(int),      &n_kv));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(int),      &n_head_kv));
        run(kp, (size_t) n_kv * n_head_kv * nc, 1);
        ai = 0;
        kp = f8.i8_pre[4];
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(cl_mem),   &buf_q));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(cl_ulong), &offq));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(cl_ulong), &nbq1));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(cl_ulong), &nbq2));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(cl_mem),   &gn.buffer));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(cl_mem),   &qg.buffer));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(int),      &n_q));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(int),      &n_head));
        CL_CHECK(clSetKernelArg(kp, ai++, sizeof(int),      &n_head_kv));
        run(kp, n_q * nc, n_head);
        // FA reads the scaled Q
        kn    = f8.i8;
        buf_q = qg.buffer;
        offq  = 0;
        nbq1  = (cl_ulong) q_row;
        nbq2  = nbq1 * n_q;
        dv_waves = dv == 512 ? 4 : dv == 256 ? 2 : 1;
    }
    cl_uint a = 0;
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(cl_mem),   &buf_q));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(cl_ulong), &offq));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(cl_ulong), &nbq1));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(cl_ulong), &nbq2));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(cl_mem),   &buf_k));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(cl_ulong), &offk));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(cl_ulong), &nbk1));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(cl_ulong), &nbk2));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(cl_mem),   &buf_v));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(cl_ulong), &offv));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(cl_ulong), &nbv1));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(cl_ulong), &nbv2));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(cl_mem),   &buf_m));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(cl_ulong), &offm));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(cl_ulong), &nbm1));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(cl_mem),   &ed->data_device));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(cl_ulong), &offd));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_cm_part_o.buffer));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_cm_part_ml.buffer));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(int),      &n_q));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(int),      &n_kv));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(int),      &n_head));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(int),      &n_head_kv));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(float),    &scale));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(int),      use_vec ? &G : &F));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(int),      &kv_per_split));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(cl_mem),   &er->data_device));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(cl_ulong), &offr));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(cl_ulong), &nbr1));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(cl_ulong), &nbq3));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(cl_ulong), &nbm3));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(int),      &n_slices));
    const int n_cells = k->ne[1];   // rows of the K/V cache
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(int),      &n_cells));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(cl_mem),   &buf_s));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(cl_ulong), &offs));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(cl_int),   &has_sinks));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(float),    &softcap));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(float),    &max_bias));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(float),    &m0));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(float),    &m1));
    CL_CHECK(clSetKernelArg(kn, a++, sizeof(int),      &n_head_log2));
    const cl_int call_id = ++backend_ctx->fa_cm_call_id;
    const cl_uint a_redo = a + 2;
    if (!use_vec) {
        const cl_int redo = 0;
        backend_ctx->prealloc_fa_cm_nonfinite.allocate(backend_ctx->context, sizeof(cl_int));
        CL_CHECK(clSetKernelArg(kn, a++, sizeof(cl_mem), &backend_ctx->prealloc_fa_cm_nonfinite.buffer));
        CL_CHECK(clSetKernelArg(kn, a++, sizeof(cl_int), &call_id));
        CL_CHECK(clSetKernelArg(kn, a++, sizeof(cl_int), &redo));
    }
    if (i8) {
        CL_CHECK(clSetKernelArg(kn, a++, sizeof(cl_mem), &backend_ctx->prealloc_fa_cm_i8_k8.buffer));
    }

    // the int8 kernel's DV waves (head 256 and 512) form one work group
    size_t lws[3] = { (size_t) (i8 ? 64 * dv_waves : fk.shared_s ? 64 * fk.ndv : 64), 1, 1 };
    size_t gws[3] = { (size_t) n_rowwg * 64 * dv_waves, (size_t) (F == 1 ? n_head : n_head_kv) * n_slices, (size_t) n_split };
    if (use_vec) {
        lws[0] = 64;
        gws[0] = 64;
        gws[1] = (size_t) n_head_kv;
    }
    backend_ctx->enqueue_ndrange_kernel(kn, 3, gws, lws, dst);

    // f16 V: a stale inf or nan in a masked row makes O nan (0 * inf). Then run again on a copy of V with those
    // read as zero; both dispatches return at once if the first pass was finite.
    if (k->type == GGML_TYPE_F16 && !use_vec) {
        cl_kernel kd = f8.deq;
        const cl_int nblk0 = dv / 16, ne1 = (cl_int) v->ne[1], n = nblk0 * ne1 * n_head_kv;
        backend_ctx->prealloc_fa_cm_v16.allocate(backend_ctx->context, (size_t) n * 16 * sizeof(cl_half));
        cl_uint ai = 0;
        CL_CHECK(clSetKernelArg(kd, ai++, sizeof(cl_mem),   &buf_v));
        CL_CHECK(clSetKernelArg(kd, ai++, sizeof(cl_ulong), &offv));
        CL_CHECK(clSetKernelArg(kd, ai++, sizeof(cl_ulong), &nbv1));
        CL_CHECK(clSetKernelArg(kd, ai++, sizeof(cl_ulong), &nbv2));
        CL_CHECK(clSetKernelArg(kd, ai++, sizeof(cl_int),   &nblk0));
        CL_CHECK(clSetKernelArg(kd, ai++, sizeof(cl_int),   &ne1));
        CL_CHECK(clSetKernelArg(kd, ai++, sizeof(cl_int),   &n));
        CL_CHECK(clSetKernelArg(kd, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_cm_v16.buffer));
        CL_CHECK(clSetKernelArg(kd, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_cm_nonfinite.buffer));
        CL_CHECK(clSetKernelArg(kd, ai++, sizeof(cl_int),   &call_id));
        size_t dgws[3] = { (size_t) (n + 63) / 64 * 64, 1, 1 }, dlws[3] = { 64, 1, 1 };
        backend_ctx->enqueue_ndrange_kernel(kd, 1, dgws, dlws, dst);

        const cl_ulong off0 = 0, nb1 = (cl_ulong) dv * sizeof(cl_half), nb2 = nb1 * ne1;
        const cl_int   redo = 1;
        CL_CHECK(clSetKernelArg(kn,  8, sizeof(cl_mem),   &backend_ctx->prealloc_fa_cm_v16.buffer));
        CL_CHECK(clSetKernelArg(kn,  9, sizeof(cl_ulong), &off0));
        CL_CHECK(clSetKernelArg(kn, 10, sizeof(cl_ulong), &nb1));
        CL_CHECK(clSetKernelArg(kn, 11, sizeof(cl_ulong), &nb2));
        CL_CHECK(clSetKernelArg(kn, a_redo, sizeof(cl_int), &redo));
        backend_ctx->enqueue_ndrange_kernel(kn, 3, gws, lws, dst);
    }

    if (n_split > 1) {
        cl_kernel kr = fk.reduce;
        a = 0;
        CL_CHECK(clSetKernelArg(kr, a++, sizeof(cl_mem), &backend_ctx->prealloc_fa_cm_part_o.buffer));
        CL_CHECK(clSetKernelArg(kr, a++, sizeof(cl_mem), &backend_ctx->prealloc_fa_cm_part_ml.buffer));
        CL_CHECK(clSetKernelArg(kr, a++, sizeof(cl_mem), &ed->data_device));
        CL_CHECK(clSetKernelArg(kr, a++, sizeof(cl_ulong), &offd));
        const int nq_all = n_q * n_slices;   // dst rows of all slices are contiguous
        CL_CHECK(clSetKernelArg(kr, a++, sizeof(int),    &nq_all));
        CL_CHECK(clSetKernelArg(kr, a++, sizeof(int),    &n_head));
        CL_CHECK(clSetKernelArg(kr, a++, sizeof(int),    &n_split));
        CL_CHECK(clSetKernelArg(kr, a++, sizeof(cl_mem), &buf_s));
        CL_CHECK(clSetKernelArg(kr, a++, sizeof(cl_ulong), &offs));
        CL_CHECK(clSetKernelArg(kr, a++, sizeof(cl_int), &has_sinks));
        size_t rgws[3] = { (size_t) dv, (size_t) n_head, (size_t) nq_all };
        size_t rlws[3] = { (size_t) (dv % 64 == 0 ? 64 : 16), 1, 1 };
        backend_ctx->enqueue_ndrange_kernel(kr, 3, rgws, rlws, dst);
    }
}

// Decomposed prefill flash-attention.
//
// The fused BM-tile kernel is roughly 4x less efficient at prefill than the
// KQ/KQV GEMMs it replaces. Measured on the X2-90 with gemma-4-26B (DK=DV=256,
// 2026-08-03): the tile sustains ~0.52 TFLOP/s against ~2.15 for the unfused
// pair, and `flash_attn_f32_f16` alone accounts for 55% of prefill GPU time --
// -6.4% end to end at pp256, growing to -37.2% at pp4096. Removing the tile's
// local-memory traffic entirely (a wrong-math probe) recovers only a third of
// that, so it is a kernel-quality gap, not a tuning or dispatch one.
//
// Flash attention's advantage at prefill is memory, not compute: it avoids
// materialising KQ. But that saving is a *graph-level* tensor, which ggml sizes
// for the whole ubatch and every head at once -- 4.99 GB of compute buffer at
// gemma-4's default context, which is why -fa 0 cannot even allocate there.
//
// So run the unfused math while keeping the FLASH_ATTN_EXT node: split the
// queries into chunks and, per chunk, do KQ -> soft_max -> KQV through the
// already-tuned kernels into backend-owned scratch. The scratch is bounded by
// the chunk rather than the ubatch, decode keeps the fused path, and the KV
// cache keeps flash attention's layout.
//
// Returns false when the shape or layout falls outside what the reused kernels
// accept; the caller then runs the fused tile exactly as before.
// Fused KQ + block softmax for the decomposed prefill: one mul_mm_f16_f32_kq_p8 dispatch
// over the query chunk (writes u8 P into prealloc_fa_pq and the per-32-block max/sum into
// prealloc_fa_bmax/bsum), then kernel_fa_p8_fixup (per-block f32 scales into prealloc_fa_pd,
// deferred-norm row sums into prealloc_fa_sums). A and B are bound exactly as
// ggml_cl_mul_mat_kq_kqv_adreno binds them for KQ: K as an RGBA-float image over the packed
// cache rows, the Q chunk as the raw [n][head][dk] buffer of the permuted view.
static void ggml_cl_fa_kq_p8_dispatch(ggml_backend_t backend,
                                      const ggml_tensor * k, const ggml_tensor * q,
                                      const ggml_tensor * mask, const ggml_tensor * sinks,
                                      const ggml_tensor * dst,
                                      int64_t q0, int64_t nqc, int64_t n_kv, int64_t dk,
                                      int64_t n_head, int64_t n_head_kv,
                                      float scale, float max_bias, bool kq_int8, int64_t p_pitch,
                                      int use_quantized_v) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    const int p_pitch_i = (int)p_pitch;
    const int row_blk   = (int)(p_pitch / 32);
    cl_context context = backend_ctx->context;
    cl_int status;

    ggml_tensor_extra_cl * extra_k = k->view_src ? (ggml_tensor_extra_cl *)k->view_src->extra
                                                 : (ggml_tensor_extra_cl *)k->extra;
    ggml_tensor_extra_cl * extra_q = (ggml_tensor_extra_cl *)q->extra;
    ggml_tensor_extra_cl * extra_m = (ggml_tensor_extra_cl *)mask->extra;

    const int M = (int)n_kv, K = (int)dk, N = (int)nqc;
    const int D_A = (int)n_head_kv, D_B = (int)n_head;
    const int nb01 = (int)k->nb[1];

    cl_buffer_region region;
    region.origin = extra_k->offset + k->view_offs;
    region.size   = (size_t)nb01 * (size_t)M;
    cl_mem A_sub = clCreateSubBuffer(extra_k->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
    CL_CHECK(status);
    cl_image_format fmt = {CL_RGBA, CL_FLOAT};
    cl_image_desc desc;
    memset(&desc, 0, sizeof(desc));
    desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    desc.image_width = ((size_t)nb01 * (size_t)M / 4) / 4;
    desc.buffer      = A_sub;
    cl_mem A_img = clCreateImage(context, CL_MEM_READ_ONLY, &fmt, &desc, NULL, &status);
    CL_CHECK(status);

    region.origin = extra_q->offset + q->view_offs + (size_t)q0 * q->nb[1];
    region.size   = (size_t)K * (size_t)N * (size_t)D_B * sizeof(float);
    cl_mem B_sub = clCreateSubBuffer(extra_q->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
    CL_CHECK(status);

    const cl_ulong off_mask = extra_m->offset + mask->view_offs + (size_t)q0 * mask->nb[1];
    const cl_ulong mask_nb1 = mask->nb[1];

    const int n_head_log2 = 1u << (unsigned)floorf(log2f((float)n_head));
    const float m0 = powf(2.0f, -(max_bias      ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    static const bool kqkv_trace = ggml_cl_env_flag("GGML_OPENCL_KQKV_TRACE");
    if (kqkv_trace) {
        // once per distinct shape, so a test log shows which cases reached this kernel
        static std::set<std::string> traced;
        char line[128];
        snprintf(line, sizeof(line), "kq_p8 M=%d N=%d K=%d heads=%d/%d sinks=%d kq=%s", M, N, K, D_B, D_A, sinks ? 1 : 0, kq_int8 ? "int8" : "f16");
        if (traced.insert(line).second) {
            GGML_LOG_INFO("ggml_opencl: %s\n", line);
        }
    }

    cl_uint a = 0;
    if (kq_int8) {
        // Q chunk -> int8 rows (same pre-pass as the separate int8 KQ), then the fused int8 GEMM.
        const cl_ulong q_nb1 = q->nb[1], q_nb2 = q->nb[2];
        const cl_ulong off_q = extra_q->offset + q->view_offs + (size_t)q0 * q->nb[1];
        const int nq_i = N, dk_i = K, nh_i = D_B, nhkv_i = D_A, nkv_i = M;
        {
            cl_kernel qq8 = backend_ctx->fa.kernel_fa_q8_rows_f32;
            cl_uint i = 0;
            CL_CHECK(clSetKernelArg(qq8, i++, sizeof(cl_mem),   &extra_q->data_device));
            CL_CHECK(clSetKernelArg(qq8, i++, sizeof(cl_ulong), &off_q));
            CL_CHECK(clSetKernelArg(qq8, i++, sizeof(cl_ulong), &q_nb1));
            CL_CHECK(clSetKernelArg(qq8, i++, sizeof(cl_ulong), &q_nb2));
            CL_CHECK(clSetKernelArg(qq8, i++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_qq_q.buffer));
            CL_CHECK(clSetKernelArg(qq8, i++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_qq_d.buffer));
            CL_CHECK(clSetKernelArg(qq8, i++, sizeof(int),      &dk_i));
            CL_CHECK(clSetKernelArg(qq8, i++, sizeof(int),      &nq_i));
            CL_CHECK(clSetKernelArg(qq8, i++, sizeof(int),      &nh_i));
            const size_t total = (size_t)(K/32)*N*D_B;
            size_t gws[3] = { (total + 63)/64*64, 1, 1 };
            size_t lws[3] = { 64, 1, 1 };
            backend_ctx->enqueue_ndrange_kernel(qq8, 3, gws, lws, dst);
        }
        cl_kernel kk = K > 256 ? backend_ctx->fa.kernel_mul_mm_q8_kq_p8_dk512 : backend_ctx->fa.kernel_mul_mm_q8_kq_p8;
        GGML_ASSERT(kk != nullptr);
        cl_uint i = 0;
        CL_CHECK(clSetKernelArg(kk, i++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_kq_q.buffer));
        CL_CHECK(clSetKernelArg(kk, i++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_kq_d.buffer));
        CL_CHECK(clSetKernelArg(kk, i++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_qq_q.buffer));
        CL_CHECK(clSetKernelArg(kk, i++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_qq_d.buffer));
        CL_CHECK(clSetKernelArg(kk, i++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_pq.buffer));
        CL_CHECK(clSetKernelArg(kk, i++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_bmax.buffer));
        CL_CHECK(clSetKernelArg(kk, i++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_bsum.buffer));
        CL_CHECK(clSetKernelArg(kk, i++, sizeof(cl_mem),   &extra_m->data_device));
        CL_CHECK(clSetKernelArg(kk, i++, sizeof(cl_ulong), &off_mask));
        CL_CHECK(clSetKernelArg(kk, i++, sizeof(cl_ulong), &mask_nb1));
        CL_CHECK(clSetKernelArg(kk, i++, sizeof(float),    &scale));
        CL_CHECK(clSetKernelArg(kk, i++, sizeof(float),    &max_bias));
        CL_CHECK(clSetKernelArg(kk, i++, sizeof(float),    &m0));
        CL_CHECK(clSetKernelArg(kk, i++, sizeof(float),    &m1));
        CL_CHECK(clSetKernelArg(kk, i++, sizeof(int),      &n_head_log2));
        CL_CHECK(clSetKernelArg(kk, i++, sizeof(int),      &dk_i));
        CL_CHECK(clSetKernelArg(kk, i++, sizeof(int),      &nkv_i));
        CL_CHECK(clSetKernelArg(kk, i++, sizeof(int),      &nq_i));
        CL_CHECK(clSetKernelArg(kk, i++, sizeof(int),      &nh_i));
        CL_CHECK(clSetKernelArg(kk, i++, sizeof(int),      &nhkv_i));
        CL_CHECK(clSetKernelArg(kk, i++, sizeof(int),      &p_pitch_i));
        const size_t gsz = (size_t)(D_B / D_A);
        const size_t tn  = 32;
        const size_t mb  = 64*(size_t)backend_ctx->fa_kq_mb;
        size_t gws[3] = { 64*gsz*(size_t)((N + tn - 1)/tn), (size_t)((M + mb - 1)/mb), (size_t)D_A };
        size_t lws[3] = { 64, 1, 1 };
        backend_ctx->enqueue_ndrange_kernel(kk, 3, gws, lws, dst);
        CL_CHECK(clReleaseMemObject(A_img));
        CL_CHECK(clReleaseMemObject(A_sub));
        CL_CHECK(clReleaseMemObject(B_sub));
    } else {
    cl_kernel kernel = backend_ctx->fa.kernel_mul_mm_f16_f32_kq_p8;
    const int zero = 0;
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &A_img));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &zero));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &B_sub));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &zero));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_pq.buffer));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_bmax.buffer));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_bsum.buffer));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &extra_m->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &off_mask));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &mask_nb1));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(float),    &scale));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(float),    &max_bias));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(float),    &m0));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(float),    &m1));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &n_head_log2));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &M));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &K));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &N));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &D_A));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &D_B));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &nb01));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &zero));   // kqv_mblock_fast: KQ is n-tile-fast
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &p_pitch_i));
    // A batch narrower than one 32-query n-tile (a speculative verify) folds the query heads of a
    // KV group into the tile columns: the tile fills instead of running mostly padding, and each
    // K row streams once per KV head instead of once per query head. gemma-4-E4B (8 queries,
    // GQA 4, DK 512) at depth 15360 on the X2-90: 2.5 -> 0.78 ms per global layer.
    // GGML_OPENCL_FA_KQ_P8_FOLD=0 opts out.
    static const bool fold_env = !ggml_cl_env_flag_zero("GGML_OPENCL_FA_KQ_P8_FOLD");
    const int gqa  = D_B / D_A;
    const int fold = (fold_env && gqa > 1 && N < 32) ? gqa : 1;
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &fold));

    // Same grid as the separate KQ: n-tiles on the fast axis, m-blocks x heads on the slow one
    // (KV heads when folded).
    const int n_tiles  = (N*fold + 31) / 32;
    const int m_blocks = (M + 63) / 64;
    const int n_tiles_per_wg = (n_tiles % 2) == 0 ? 2 : 1;
    size_t gws[3] = {64, (size_t)n_tiles, (size_t)m_blocks * (size_t)(fold > 1 ? D_A : D_B)};
    size_t lws[3] = {64, (size_t)n_tiles_per_wg, 1};
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, gws, lws, dst);

    CL_CHECK(clReleaseMemObject(A_img));
    CL_CHECK(clReleaseMemObject(A_sub));
    CL_CHECK(clReleaseMemObject(B_sub));
    } // !kq_int8

    // per-row fix-up: block scales + deferred-norm sums
    cl_kernel kf = backend_ctx->fa.kernel_fa_p8_fixup;
    ggml_tensor_extra_cl * extra_s = sinks ? (ggml_tensor_extra_cl *)sinks->extra : nullptr;
    const cl_ulong off_sinks = extra_s ? extra_s->offset + sinks->view_offs : 0;
    const int has_sinks = extra_s ? 1 : 0;
    const int nblk = M / 32;
    a = 0;
    CL_CHECK(clSetKernelArg(kf, a++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_bmax.buffer));
    CL_CHECK(clSetKernelArg(kf, a++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_bsum.buffer));
    CL_CHECK(clSetKernelArg(kf, a++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_pd.buffer));
    CL_CHECK(clSetKernelArg(kf, a++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_sums.buffer));
    CL_CHECK(clSetKernelArg(kf, a++, sizeof(cl_mem),   extra_s ? &extra_s->data_device : &backend_ctx->prealloc_fa_bmax.buffer));
    CL_CHECK(clSetKernelArg(kf, a++, sizeof(cl_ulong), &off_sinks));
    CL_CHECK(clSetKernelArg(kf, a++, sizeof(int),      &has_sinks));
    CL_CHECK(clSetKernelArg(kf, a++, sizeof(int),      &nblk));
    CL_CHECK(clSetKernelArg(kf, a++, sizeof(int),      &row_blk));
    CL_CHECK(clSetKernelArg(kf, a++, sizeof(int),      &N));
    CL_CHECK(clSetKernelArg(kf, a++, sizeof(int),      &use_quantized_v));
    size_t gws2[3] = {(size_t)64 * (size_t)N, (size_t)D_B, 1};
    size_t lws2[3] = {64, 1, 1};
    backend_ctx->enqueue_ndrange_kernel(kf, 3, gws2, lws2, dst);
}

// GGML_OPENCL_KQKV_TRACE=1: log a line once per distinct text, so a test-suite run shows
// which shapes reached the decomposed prefill and where the others left it.
static void ggml_cl_fa_trace_once(const char * fmt, ...) {
    static const bool on = ggml_cl_env_flag("GGML_OPENCL_KQKV_TRACE");
    if (!on) {
        return;
    }
    static std::set<std::string> seen;
    char line[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(line, sizeof(line), fmt, ap);
    va_end(ap);
    if (seen.insert(line).second) {
        GGML_LOG_INFO("ggml_opencl: fa-trace %s\n", line);
    }
}
// The fused int8 KQ built for heads up to 512 (q8_0 KV, and f16 KV on the default path). Built
// on first use so no other model pays the compile; a refused build leaves the shape declined.
cl_kernel ggml_cl_fa_kq_p8_dk512(ggml_backend_opencl_context * backend_ctx) {
    static bool tried = false;
    if (tried || backend_ctx->fa_kq_tn != 32) {
        return backend_ctx->fa.kernel_mul_mm_q8_kq_p8_dk512;
    }
    if (backend_ctx->kernel_compile_opts.empty()) {
        return nullptr;   // reachable from supports_op before load; do not latch the refusal
    }
    tried = true;
#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string kernel_src {
        #include "mul_mm_q8_kq.cl.h"
    };
#else
    const std::string kernel_src = read_file("mul_mm_q8_kq.cl");
#endif
    const std::string opts = ggml_opencl_make_compile_opts(backend_ctx) + " -DKQ_TN=32" +
        " -DKQ_MB=" + std::to_string(backend_ctx->fa_kq_mb) + " -DKQ_DK_MAX=512";
    cl_program prog = build_program_from_source_ex_cached(backend_ctx, kernel_src.c_str(), opts,
        /*fatal=*/false, "fa int8 kq_p8 dk512", /*bin_size=*/0, backend_ctx->queue);
    if (!prog) {
        return nullptr;
    }
    cl_int err;
    cl_kernel k = clCreateKernel(prog, "kernel_mul_mm_q8_kq_p8", &err);
    clReleaseProgram(prog);
    if (err != CL_SUCCESS) {
        return nullptr;
    }
    backend_ctx->fa.kernel_mul_mm_q8_kq_p8_dk512 = k;
    return k;
}

#define FA_DECLINE(reason) do { ggml_cl_fa_trace_once("decompose declined [%s] dk=%d dv=%d n_q=%d n_kv=%d heads=%d/%d", reason, (int)q->ne[0], (int)v->ne[0], (int)q->ne[1], (int)k->ne[1], (int)q->ne[2], (int)k->ne[2]); return false; } while (0)

// Decode with a wide GQA group (DK=512, 16 query heads per KV head) through the decomposition:
// its KQ folds the group's heads into one tile and the direct KQV reads V in row layout, so K and
// V stream once per KV head. It has a fixed per-call cost, so the default starts at n_kv 4096.
// GGML_OPENCL_FA_DECODE_DECOMPOSE=0 opts out; =1 forces it for any decode with GQA >= 8.
static bool ggml_cl_fa_decode_decompose(const ggml_backend_opencl_context * backend_ctx,
                                        const ggml_tensor * q, const ggml_tensor * k) {
    static const int env = []{
        const char * e = getenv("GGML_OPENCL_FA_DECODE_DECOMPOSE");
        if (!e || !e[0]) return -1;
        return atoi(e) != 0 ? 1 : 0;
    }();
    if (env == 0 || q->ne[1] != 1 || k->ne[2] <= 0 || q->ne[2] % k->ne[2] != 0) {
        return false;
    }
    const int64_t gqa = q->ne[2] / k->ne[2];
    if (env == 1) {
        return gqa >= 8;
    }
    return backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E && q->ne[0] == 512 && gqa >= 16 && k->ne[1] >= 4096;
}

// check_only: run the eligibility checks and return before any allocation or dispatch
// (backend may then be null).
static bool ggml_cl_flash_attn_decompose(
    ggml_backend_t backend, ggml_backend_opencl_context * backend_ctx,
    const ggml_tensor * q, const ggml_tensor * k,
    const ggml_tensor * v, const ggml_tensor * mask, const ggml_tensor * sinks,
    ggml_tensor * dst, bool check_only
) {

    if (backend_ctx->gpu_family != ADRENO) {
        return false;
    }
    ggml_cl_fa_trace_once("decompose enter dk=%d dv=%d n_q=%d n_kv=%d heads=%d/%d k.nb=%d/%d/%d q.nb=%d/%d/%d mask=%d sinks=%d",
        (int)q->ne[0], (int)v->ne[0], (int)q->ne[1], (int)k->ne[1], (int)q->ne[2], (int)k->ne[2],
        (int)k->nb[0], (int)k->nb[1], (int)k->nb[2], (int)q->nb[0], (int)q->nb[1], (int)q->nb[2],
        mask ? (int)mask->ne[0] : -1, sinks ? 1 : 0);

    // Default on for the two generations this was measured on -- X2E (X2-90)
    // and A8X (840) -- where it takes gemma-4-26B prefill from well behind the
    // unfused path to parity or better:
    //
    //   X2-90  pp1024 +31.3%, pp2048 +43.4%, pp4096 +61.1% vs the fused tile
    //   840    pp512  +15.5%, pp2048 +51.9%  (3/3 matched pairs agree)
    //
    // GGML_OPENCL_FA_PREFILL_DECOMPOSE=0 opts out, =1 opts in elsewhere.
    //
    // X1E is included too, and it is the interesting one: it DECLINES the tuned
    // image KQ/KQV GEMMs (they lose there, -2.8/-8.5/-18.4% against the generic
    // path), so on X1E this runs BOTH its GEMMs on the generic mul_mat. That is
    // a different code path from the one X2E/A8X exercise, which is why it was
    // held back until measured rather than assumed to follow. Measured on
    // hp-hamoa (Adreno X1-85), gemma-4, pp512/2048/4096 vs the fused tile:
    //
    //   E2B  +11.5%  +33.7%  +54.1%
    //   E4B   +7.4%  +20.2%  +32.6%
    //
    // So the win does not depend on the tuned kernels at all -- the fused tile
    // at dk>=256 is weak enough that even the generic GEMM beats it comfortably.
    //
    // E17 (850) never reaches this function: supports_op declines f16-KV flash
    // attention there. The A7X (740) does since #34836, and takes dk>=128 like A8X, on the
    // f16 GEMMs (its int8 GEMMs are slower): Qwen3-4B f16 KV pp512 105 -> 120, at depth 2048
    // 35 -> 68.
    static const int env_override = []{
        const char * e = getenv("GGML_OPENCL_FA_PREFILL_DECOMPOSE");
        if (e == nullptr || e[0] == '\0') return -1;
        return e[0] != '0' ? 1 : 0;
    }();
    const bool measured_gen = backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E ||
                              backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X ||
                              backend_ctx->adreno_gen == ADRENO_GPU_GEN::X1E ||
                              backend_ctx->adreno_gen == ADRENO_GPU_GEN::A7X;

    const int n_q       = q->ne[1];
    const int n_kv      = k->ne[1];
    const int dk        = q->ne[0];
    const int dv        = v->ne[0];
    const int n_head    = q->ne[2];
    const int n_head_kv = k->ne[2];

    // Head-size floor on the DEFAULT, for a reason that is structural rather
    // than "not measured yet".
    //
    // Decomposing re-introduces the KQ tensor flash attention exists to avoid.
    // That traffic scales as n_q*n_kv*n_head while the attention compute scales
    // as n_q*n_kv*n_head*(dk+dv), so the cost of this whole approach falls off
    // as 1/(dk+dv) -- independent of sequence length, batch and GQA. Against
    // the X2-90's measured ~2.15 TFLOP/s for the tuned GEMM pair and ~120 GB/s,
    // the re-introduced traffic is ~14% of the attention compute at dk=dv=512,
    // ~28% at 256 (where it was measured, and won by 43-61%), ~56% at 128, and
    // MORE THAN 100% at 64.
    //
    // The gain moves the same way: the fused tile is only badly structured at
    // large dk. fa_tune gives dk<=128 N_SPLIT=2 with BLOCK_M=64 -- one shuffle
    // step, 128-thread work-groups -- while dk=256 gets N_SPLIT=16/BLOCK_M=16
    // and dk=512 N_SPLIT=64/BLOCK_M=8. The per-KV-row cross-lane reduction that
    // makes the tile slow only exists at the large sizes.
    //
    // Both ends move against it as dk falls, so defaulting this on below the
    // sizes it was measured at would be extrapolating in the one direction the
    // mechanism says not to.
    //
    // The floor is PER-GENERATION, because at dk=128 the two measured devices
    // disagree -- and not marginally. Same model (Qwen3-4B-Q4_0, f16 KV), same
    // matched-pair method, decomposed vs the fused tile:
    //
    //             pp512    pp2048   pp4096
    //   X2-90     +4.1%     +5.6%    -1.1%   <- a wash that INVERTS with depth
    //   840       +4.6%    +14.5%   +20.6%   <- a real win that GROWS with depth
    //
    // so A8X takes dk>=128 while X2E keeps dk>=256. One number for both would
    // either give up ~20% on the 840 at the depth that matters most, or regress
    // the X2 there. X1E keeps 256 as well: it is only measured at dk=256/512
    // (gemma-4 E2B/E4B), and dk=128 there is untested, so it gets the
    // conservative floor rather than the 840's. dk=192 stays out of all three:
    // its tile runs a 16-thread
    // work-group (N_SPLIT=1, BLOCK_M=16), a quarter of a wave, so it may well
    // behave differently again -- but there is no dk=192 model on the fleet to
    // check it with, and an untested size does not belong in a default.
    //
    // GGML_OPENCL_FA_PREFILL_DECOMPOSE=1 still reaches every size, which is how
    // the smaller ones get measured; GGML_OPENCL_FA_DECOMPOSE_MIN_DK retunes
    // the floor without a rebuild.
    static const int min_dk_env = []{
        const char * e = getenv("GGML_OPENCL_FA_DECOMPOSE_MIN_DK");
        return (e && e[0]) ? atoi(e) : 0;
    }();
    // 🔴 The X2E half of the table above was an ARTIFACT of the chunk budget,
    // not a property of dk=128. Qwen3-4B's "-1.1% at pp4096" is what set X2E to
    // 256, and at pp4096 the old 32 MB budget handed that model a 64-query chunk
    // -- two n-tiles. With the tile floor in place (see the chunking below),
    // X2-90 fused -> decomposed at pp2048 / pp4096 is:
    //
    //   Qwen3-4B      449 / 334 -> 516 / 414   (+15% / +24%)
    //   Qwen3-8B      267 / 222 -> 288 / 253   (+8%  / +14%)
    //   Llama-3-8B    309 / 255 -> 336 / 294   (+8%  / +15%)
    //   Qwen3-30B-A3B 397 / 282 -> 472 / 365   (+19% / +29%)
    //
    // three dense models and one MoE, two reversed passes each, so X2E joins A8X
    // at dk>=128. X1E stays at 256: it runs BOTH GEMMs on the generic mul_mat
    // (it declines the tuned image kernels), and dk=128 has never been measured
    // there -- a different code path, not merely a different constant.
    // The int8 KQV GEMM moves the X2E floor down to dk=64, but only when it will actually run.
    // gpt-oss-20B (dk 64), pp16384 at depth 0 / pp4096 at depth 16384, X2-90:
    //
    //   fused tile                  376 / 215
    //   decomposed, f16 KQV         150 / 106   (-60% / -51%)
    //   decomposed, int8 KQV        455 / 257   (+21% / +20%)
    //
    // A 64-deep contraction gives the f16 GEMM nothing per byte of V^T it streams, so dk=64 is a
    // 2.5x loss unless the int8 gate below takes. The floor therefore follows that gate's
    // conditions rather than dk alone. A8X keeps 128: dk=64 is not measured there.
    //
    // The int8 tile reuses each V^T slice across the query heads of a KV group, so it needs a
    // group to reuse it with. SmolLM2-1.7B (dk 64, 32 heads, 32 KV heads) at dk=64:
    // pp16384 +1.8%, pp4096 at depth 16384 -21%; Llama-3.2-1B (GQA 4) and granite-3B (GQA 3)
    // on the same ladder: +35% / +34% at those two points. So dk=64 also wants n_head > n_head_kv.
    static const bool kqv_int8_set = getenv("GGML_OPENCL_FA_KQV_INT8") != nullptr;
    static const bool kqv_int8_env = []{
        const char * e = getenv("GGML_OPENCL_FA_KQV_INT8");
        return !e || !e[0] || atoi(e) != 0;
    }();
    static const bool defer_norm_env = []{
        const char * e = getenv("GGML_OPENCL_FA_SOFTMAX_DEFER_NORM");
        return (e && e[0]) ? atoi(e) != 0 : true;
    }();
    // Generations the int8 path is verified on: X2-90 (X2E), Adreno 840 (A8X) and X1-85 (X1E).
    // The X1E was excluded while its flash-attention cases with a sinks tensor failed; that was
    // the half-precision P block scale underflowing (X1E flushes half subnormals), fixed by the
    // f32 scale, and the X1E now passes the full suite with the path on.
    // The allow-list sits in this first decision because the fused-softmax gate, the int8 KQ
    // default and the dk=64 floor all build on it: a generation admitted here and declined later
    // trips the gate mismatch below and drops the decomposed prefill to the fused tile.
    const bool kqv_int8_gen = backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E ||
                              backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X ||
                              backend_ctx->adreno_gen == ADRENO_GPU_GEN::X1E;
    // Decode on the E17 compiler (Adreno 850): its flash-attention decode kernels spill
    // (368-1612 B of private memory) and run 2-7x slower than the unfused path, so a decode
    // or small verify batch runs here as the f16 KQ GEMM (the tuned decode kernels) + softmax
    // + the KQV that reads V in the cache's row layout. GGML_OPENCL_FA_E17_DECODE=0 opts out.
    static const bool e17_dec_env = !ggml_cl_env_flag_zero("GGML_OPENCL_FA_E17_DECODE");
    const bool e17_dec = e17_dec_env && n_q <= 8 && adreno_art_compiler_quirks(backend_ctx) &&
                         k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16;

    // A q8_0 KV cache feeds the int8 path directly: the int8 KQ quantises K the way q8_0 already
    // stores it (one half scale per 32 along dk), so its K pass becomes a bit-exact split of the
    // cached blocks, and the V^T pass rebuilds the scales along n_kv from the q8_0 values in
    // registers. Nothing goes through f16. Taken only when both int8 GEMMs run (declined below
    // otherwise, back to the fused q8_0 tile); GGML_OPENCL_FA_DECOMPOSE_Q8=0 opts out.
    static const bool kv_q8_env = !ggml_cl_env_flag_zero("GGML_OPENCL_FA_DECOMPOSE_Q8");
    const bool kv_q8 = k->type == GGML_TYPE_Q8_0 && v->type == GGML_TYPE_Q8_0;
    // A sparse mask (the n_kv_max hint) leaves masked entries in nearly every 32-entry block, and the
    // int8 KQV GEMM sums each such block again from the F16 V. A batch of at least one 32-query tile
    // uses the F16 path there; a batch that fits the direct KQV stays on int8, and so does a q8_0
    // cache that ggml_cl_flash_attn_sparse_q8 left as it is. GGML_OPENCL_FA_SPARSE_F16=0 keeps int8.
    static const bool sparse_f16_env = !ggml_cl_env_flag_zero("GGML_OPENCL_FA_SPARSE_F16");
    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);
    const bool sparse_f16 = sparse_f16_env && n_kv_max > 0 && n_kv_max < n_kv && !kv_q8 && n_q >= 32 &&
                            (int64_t)n_q*n_head > (int64_t)32*n_head_kv;
    const bool kqv_int8_possible = kqv_int8_env && defer_norm_env && kqv_int8_gen && (n_kv % 32 == 0) && (dv % 64 == 0) &&
                                   !sparse_f16 &&
                                   n_head_kv > 0 && mask != nullptr &&
                                   backend_ctx->fa.kernel_mul_mm_q8_kqv != nullptr &&
                                   backend_ctx->fa.kernel_mul_mm_q8_kq != nullptr &&
                                   (kv_q8 ? backend_ctx->fa.kernel_fa_v_transpose_q8_q8_0 != nullptr
                                          : backend_ctx->fa.kernel_fa_v_transpose_q8 != nullptr);
    // Fused KQ+softmax (mul_mm_f16_f32_kq_p8): the KQ GEMM writes the u8 P and the
    // per-block max/sum itself and kernel_fa_p8_fixup makes the scales, so the f32
    // score matrix and the two-pass softmax over it disappear. Needs the int8 KQV
    // consumer (it is the only reader of u8 P), the KQ tile's layouts (packed K rows,
    // Q in [n][head][dk] physical order, n_kv a multiple of the 64-row tile, dk a
    // multiple of the 16-deep k step) and the int8 KQ path off (it has its own KQ).
    // GGML_OPENCL_FA_KQ_P8=0 opts out and restores the separate KQ + softmax.
    static const bool kq_p8_env = []{
        const char * e = getenv("GGML_OPENCL_FA_KQ_P8");
        return !e || !e[0] || atoi(e) != 0;
    }();
    // int8 KQ: GGML_OPENCL_FA_KQ_INT8 unset = int8 whenever its fused-softmax kernel can take
    // the shape (head size <= 256 and a multiple of 32), "0" = f16, non-zero = int8 also on the
    // separate (non-fused) path, which is slower than the f16 image kernel at depth and exists
    // for A/B only. The int8 kernel is chosen only together with the fused epilogue by default:
    // without it the f32 score write is what made it lose.
    static const int kq_int8_env_val = []{
        const char * e = getenv("GGML_OPENCL_FA_KQ_INT8");
        if (!e || !e[0]) return -1;
        return atoi(e) != 0 ? 1 : 0;
    }();
    // f16 KV at DK=512 takes the same kernel: the K pre-pass quantises f16 rows of any head size.
    // Only for a batch of at least one 32-query tile - a narrower verify batch keeps the f16 KQ,
    // whose GQA fold streams each K row once per KV head. On by default on X2E;
    // GGML_OPENCL_FA_KQ_DK512_F16=0 opts out, any other value opts in elsewhere.
    static const int kq_dk512_f16_env = []{
        const char * e = getenv("GGML_OPENCL_FA_KQ_DK512_F16");
        if (!e || !e[0]) return -1;
        return atoi(e) != 0 ? 1 : 0;
    }();
    const bool kq_dk512_f16 = kq_dk512_f16_env == 1 ||
                              (kq_dk512_f16_env == -1 && backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E);
    const bool kv_f16 = k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16;
    const bool kq_dk512 = (kv_q8 || (kv_f16 && kq_dk512_f16 && n_q >= 32)) &&
                          dk > 256 && dk <= 512 && (dk % 32 == 0) &&
                          ggml_cl_fa_kq_p8_dk512(backend_ctx) != nullptr;
    const bool kq_p8_int8_shape = backend_ctx->fa.kernel_mul_mm_q8_kq_p8 != nullptr && (dk % 32 == 0) &&
                                  (dk <= 256 || kq_dk512);
    // A model with attention sinks at head size 64 declines the int8 KQ. The sink logit is fixed
    // while the scores move, so the score error of an int8 contraction re-weights sink against
    // keys instead of only reordering keys, and the softmax carries that into the output. It is
    // the sinks and not the head size: on a sinks-free model of the same geometry the same
    // comparison is an order of magnitude smaller, and head size 256 is unaffected either way.
    // The KQV side is untouched - it costs nothing on either model.
    // GGML_OPENCL_FA_KQ_INT8=1 still forces the kernel, for A/B.
    // A q8_0 KV cache is exempt wherever the WMM path cannot take the shape (past its image limits,
    // ~16k tokens of context on the X2-90): the q8_0 alternative there is the fused q8_0 tile, which
    // quantises Q to int8 and runs dp4a against the q8_0 K itself -- the same int8 Q.K error -- so
    // the decomposed int8 KQ adds nothing it was not already paying. The WMM path declines this
    // shape itself (use_fa_bin_kernels_prefill: it measured the heavier KL tail), so a q8_0 cache
    // with sinks lands here at every context. GGML_OPENCL_FA_Q8_SINKS_INT8=0 restores the decline.
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    const bool wmm_takes = use_fa_bin_kernels_prefill(backend_ctx, q, k, v, sinks);
#else
    const bool wmm_takes = false;
#endif
    static const bool q8_sinks_int8 = !ggml_cl_env_flag_zero("GGML_OPENCL_FA_Q8_SINKS_INT8");
    const bool kq_int8_sinks = sinks != nullptr && dk <= 64 && !(kv_q8 && q8_sinks_int8 && !wmm_takes);
    // With an f16 KV cache on the X2-90 the int8 KQ starts to pay for the quantisation only from
    // n_kv 2048 on (gemma-4-E4B pp512 at depth 0: -2%); below that the f16 KQ stays.
    // GGML_OPENCL_FA_KQ_INT8_MIN_KV moves the threshold, 0 takes int8 at every depth.
    static const int kq_int8_f16_min_kv = [&]{
        const char * e = getenv("GGML_OPENCL_FA_KQ_INT8_MIN_KV");
        if (e && e[0]) { return atoi(e); }
        return backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E ? 2048 : 0;
    }();
    const bool kq_int8_f16_shallow = k->type == GGML_TYPE_F16 && n_kv < kq_int8_f16_min_kv;
    const bool kq_int8_env_pre = kq_int8_env_val == 1 ||
                                 (kq_int8_env_val == -1 && !kq_int8_sinks && !kq_int8_f16_shallow &&
                                  kq_p8_env && kqv_int8_possible && kq_p8_int8_shape);
    const bool kq_p8_possible = !e17_dec && kq_p8_env && kqv_int8_possible &&
        (kq_int8_env_pre ? kq_p8_int8_shape
                         : backend_ctx->fa.kernel_mul_mm_f16_f32_kq_p8 != nullptr) &&
        backend_ctx->fa.kernel_fa_p8_fixup != nullptr &&
        (n_kv % 64 == 0) && dk >= 16 && (dk % 16 == 0) && n_head % n_head_kv == 0 &&
        // The packed-row K layout is for the f16 image GEMM; the int8 K pass reads strided rows.
        // f16 KV past head size 256 only reaches the fused path through the int8 KQ.
        (kv_q8 ? kq_int8_env_pre && k->nb[0] == ggml_type_size(GGML_TYPE_Q8_0)
         : (kq_dk512 && kq_int8_env_pre) ? k->nb[0] == sizeof(ggml_fp16_t)
               : k->nb[0] == sizeof(ggml_fp16_t) && k->nb[2] == (size_t)dk*sizeof(ggml_fp16_t) &&
                 k->nb[1] == (size_t)dk*n_head_kv*sizeof(ggml_fp16_t)) &&
        q->nb[0] == sizeof(float) && q->nb[2] == (size_t)dk*sizeof(float) &&
        q->nb[1] == (size_t)dk*n_head*sizeof(float) &&
        (mask->nb[1] % 2) == 0;
    const bool gqa_group = n_head_kv > 0 && n_head % n_head_kv == 0 && n_head / n_head_kv >= 2;
    // At short context the dk=64 decomposition does not amortise its per-chunk cost against a
    // fused tile that is already efficient there. Prefill arrives in 512-token ubatches, so n_kv
    // climbs through one call and the floor only moves the first chunk. gpt-oss-20B, floor 0 vs
    // 1024 vs 2048, vs the fused tile:
    //
    //   pp512    -2.5%   +0.1%   +0.1%
    //   pp1024   -1.3%   +2.3%   +0.1%
    //   pp2048   +2.1%   +6.1%   +3.0%
    //   pp4096   +7.9%  +11.1%  +10.0%
    //
    // Llama-3.2-1B and granite-3B give up at most 1.9 points at pp512/1024 under 1024 and lose
    // more under 2048. GGML_OPENCL_FA_DECOMPOSE_DK64_MIN_NKV retunes it without a rebuild.
    //
    // The 1024 floor was tuned for 512-query calls; with a wider ubatch the first call already
    // starts at n_kv = n_q and the decomposition loses there. Keep the floor at least 2*n_q, which
    // leaves -ub 512 unchanged. gpt-oss-20B at -ub 1024, floor 1024 -> 2*n_q (X2-90):
    //   pp1024 871 -> 948, pp2048 859 -> 895, pp4096 813 -> 830, pp16384 577 -> 581,
    //   pp4096 @ d16384 381 -> 381
    // which makes -ub 1024 at least as fast as -ub 512 everywhere measured. Setting the env var
    // replaces the whole rule with its fixed value.
    static const int dk64_min_nkv_env = []{
        const char * e = getenv("GGML_OPENCL_FA_DECOMPOSE_DK64_MIN_NKV");
        return (e && e[0]) ? atoi(e) : -1;
    }();
    const int dk64_min_nkv = dk64_min_nkv_env >= 0 ? dk64_min_nkv_env : std::max(1024, 2 * n_q);
    const bool dk64_ok = kqv_int8_possible && gqa_group && n_kv >= dk64_min_nkv;
    const int gen_min_dk = backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E ? (dk64_ok ? 64 : 128)
                         : (backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X ||
                            backend_ctx->adreno_gen == ADRENO_GPU_GEN::A7X) ? 128
                         : 256;
    const int min_dk = min_dk_env > 0 ? min_dk_env : gen_min_dk;
    const bool measured_shape = dk >= min_dk;

    if (!e17_dec && !(env_override >= 0 ? env_override == 1 : (measured_gen && measured_shape))) {
        FA_DECLINE("gen/dk");
    }

    // Decode (n_q == 1) never comes here. Everything wider does, including a speculative verify
    // batch (2-16 queries), which the per-query-row MQ routes serve by re-reading the whole KV range
    // once per query row, and which q8_0 KV otherwise sends to the fused q8_0 tile. The floor was 64;
    // at 2 speculative decoding with -fa 1 recovers most of what it lost against -fa 0 (X2-90,
    // spec speedup over plain decode, depth 1k / 4k / 8k / 15k):
    //   E4B Q4_K_M + MTP  f16  1.05 / 0.92 / 0.77 / 0.63x -> 1.27 / 1.27 / 1.25 / 1.04x
    //                     q8_0 1.07 / 0.88 / 0.66 / 0.49x -> 1.35 / 1.23 / 1.16 / 1.05x
    //   Qwen3.8 + DFlash2 q8_0 @ 8k / 15k 1.51 / 1.44x -> 2.23 / 2.69x (-fa 0 2.38 / 2.71x)
    // GGML_OPENCL_FA_DECOMPOSE_MIN_NQ restores any floor.
    static const int min_n_q = []{
        const char * e = getenv("GGML_OPENCL_FA_DECOMPOSE_MIN_NQ");
        return (e && e[0]) ? atoi(e) : 2;
    }();
    if (n_q < min_n_q && !e17_dec && !ggml_cl_fa_decode_decompose(backend_ctx, q, k)) {
        FA_DECLINE("n_q");
    }
    // A7X only takes prefill batches: a verify-width batch gave NaN there (n_q 4, n_kv 2560).
    if (backend_ctx->adreno_gen == ADRENO_GPU_GEN::A7X && n_q < 32 && env_override != 1) {
        FA_DECLINE("n_q (a7x)");
    }
    // Except where the sinks gate keeps the KQ in f16 at head size <= 64 (gpt-oss, f16 KV): there
    // the MQ route wins below a 64-query batch (pp16 @ d4096 134.4 against 130.1 decomposed).
    if (n_q < 64 && kq_int8_sinks) {
        FA_DECLINE("n_q (sinks, f16 KQ)");
    }

    if (q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        !((k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16) || kv_q8)) {
        FA_DECLINE("types");
    }
    // q8_0 KV needs both int8 GEMMs (the f16 ones cannot read it) and the AoS blocks the int8
    // passes index. Head sizes above 256 (the int8 KQ's local-memory bound) land here, as do
    // attention sinks at dk <= 64, where the int8 KQ is declined by default.
    if (kv_q8 && !(kv_q8_env && kq_p8_possible && kq_int8_env_pre &&
                   !ggml_cl_is_q8_0_soa(k) && !ggml_cl_is_q8_0_soa(v))) {
        FA_DECLINE("q8_0 kv without the int8 path");
    }
    // The kq/kqv kernels index three dimensions only, so a multi-sequence
    // ubatch would leave streams 1.. of dst unwritten (the same limitation the
    // mul_mat gate carries).
    if (q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 || dst->ne[3] != 1) {
        FA_DECLINE("ne3");
    }
    if (n_head_kv <= 0 || n_head % n_head_kv != 0) {
        FA_DECLINE("heads");
    }
    // soft_max applies scale, mask and the ALiBi slope, but not the softcap
    // tanh -- the fused kernel has to keep those shapes.
    const float * params = (const float *)dst->op_params;
    const float scale         = params[0];
    const float max_bias      = params[1];
    const float logit_softcap = params[2];
    if (logit_softcap != 0.0f) {
        FA_DECLINE("softcap");
    }
    // The V transpose reads whole rows of V and writes them contiguously.
    if (k->nb[0] != ggml_type_size(k->type) || v->nb[0] != ggml_type_size(v->type)) {
        FA_DECLINE("nb0");
    }
    // Non-contiguous mask rows are fine (soft_max takes nb11/nb12/nb13), but a
    // mask narrower than n_kv would read past the row.
    if (mask && (mask->type != GGML_TYPE_F16 || mask->ne[0] < n_kv)) {
        FA_DECLINE("mask");
    }

    const std::pair<int, int> dk_dv = {dk, dv};
    if (backend_ctx->fa.v_transpose_f16.count(dk_dv) == 0) {
        FA_DECLINE("no v_transpose kernel");
    }
    cl_kernel kernel_vt = backend_ctx->fa.v_transpose_f16.at(dk_dv);

    // Chunk the queries so the KQ scores stay bounded. Two ceilings: a byte
    // budget, and the element count of the image1d_buffer the KQ dispatch wraps
    // dst in -- overshooting the latter silently drops to the generic GEMM.
    // 🔴 The 32 MB this defaulted to was measured, and it is too small at depth.
    // n_q_chunk = budget / (n_kv * n_head * 4), so the chunk SHRINKS as the
    // context grows: Qwen3-30B-A3B (n_head 32) gets 128 queries at n_kv=2048 but
    // only 64 at 4096 -- two 32-wide n-tiles for GEMMs whose admission threshold
    // is 32. X2-90, decomposed pp4096: 32 MB -> 323/326 t/s, 128 MB -> 360/364,
    // 512 MB -> 364/364 (2 reversed passes). +12.2%, and it takes -fa 1 prefill
    // from -7.9% against -fa 0 to +4.0%. pp2048 moves only +0.9%, because there
    // the old budget already bought a usable chunk -- which is exactly why this
    // was never caught: it only bites past the depth anyone had measured.
    //
    // 128 MB was already enough at 4k and 512 added nothing, so the default sits
    // at 256 MB: one doubling of headroom for 8k, not four.
    static const size_t budget_bytes = []{
        const char * e = getenv("GGML_OPENCL_FA_DECOMPOSE_MB");
        const int mb = (e && e[0]) ? atoi(e) : 256;
        return (size_t)(mb > 0 ? mb : 256) * 1024 * 1024;
    }();
    // Hard floor in 32-wide n-tiles, and a hard ceiling that overrides it.
    // The floor is what stops the budget quietly starving the GEMM at long
    // context; the ceiling is what stops the floor allocating without bound
    // there (the whole point of this path is that its scratch is chunk-bounded).
    // Where they conflict the ceiling wins and the chunk shrinks -- that trade is
    // real and unavoidable, it was just sitting at a badly chosen point.
    static const int64_t min_tiles = []{
        const char * e = getenv("GGML_OPENCL_FA_DECOMPOSE_MIN_TILES");
        const int v = (e && e[0]) ? atoi(e) : 8;
        return (int64_t)(v > 0 ? v : 8);
    }();
    static const size_t max_bytes = []{
        const char * e = getenv("GGML_OPENCL_FA_DECOMPOSE_MAX_MB");
        const int mb = (e && e[0]) ? atoi(e) : 768;
        return (size_t)(mb > 0 ? mb : 768) * 1024 * 1024;
    }();
    const size_t kq_row_bytes = (size_t)n_kv * n_head * sizeof(float);
    if (kq_row_bytes == 0) {
        return false;
    }
    int64_t n_q_chunk = MIN((int64_t)(budget_bytes / kq_row_bytes), (int64_t)n_q);
    // ne1 >= 32 is the tuned KQ/KQV admission threshold. Treat the byte budget
    // as advisory and keep at least min_tiles full n-tiles even when that
    // exceeds it: n_kv grows with the context, so a fixed budget quietly shrinks
    // the chunk at depth, and a chunk of one or two tiles hands the tuned GEMM
    // shapes it is not tuned for (measured: 64 queries at pp4096 costs 12%).
    // Bounded by the chunk either way, which is the property that matters
    // against -fa 0's whole-ubatch allocation.
    n_q_chunk = MAX(n_q_chunk, MIN(min_tiles * 32, (int64_t)n_q));
    // ...but never past the hard scratch ceiling. KQ dominates the three
    // buffers, so size the cap off it.
    const int64_t ceil_chunk = (int64_t)(max_bytes / kq_row_bytes);
    if (ceil_chunk >= 32) {
        n_q_chunk = MIN(n_q_chunk, ceil_chunk);
    }
    // The image1d_buffer the KQ dispatch wraps dst in is a hard device limit,
    // so it caps the chunk after the floor rather than before it.
    const int64_t img_limit = (int64_t)backend_ctx->image_max_buffer_size / ((int64_t)n_kv * n_head);
    if (!kq_p8_possible) {
        // The fused path writes u8 P to a plain buffer; only the separate KQ wraps
        // its f32 dst in a CL_R image and inherits this device limit.
        n_q_chunk = MIN(n_q_chunk, img_limit);
    }
    // The int8 fused-softmax KQ GEMM wants FEWER query tiles per kv block once the cache is
    // long: with 8 tiles (256 queries) its cost per score doubles between 33k and 49k rows
    // of kv (135 -> 294 ps on the X2-90), with 3-4 tiles it stays flat. Measured on
    // Qwen3.5-35B-A3B, pp16384, against the uncapped sizing: chunk 96 is +19% at 32k and
    // +19% at 48k tokens of context, 128 is +17% / +14% (-0.5% at depth 0), 64 is below
    // 128 at depth and -1.8% at depth 0. Blocks per workgroup (KQ_MB 4 / 16) do not move
    // it, so it is the tile count, not the K footprint. Applied after the floors and
    // ceilings; GGML_OPENCL_FA_KQ_INT8_MAX_CHUNK overrides (512 restores the old sizing).
    static const int64_t kq_int8_max_chunk = []{
        const char * e = getenv("GGML_OPENCL_FA_KQ_INT8_MAX_CHUNK");
        const int v = (e && e[0]) ? atoi(e) : 96;
        return (int64_t)(v >= 32 ? (v / 32) * 32 : 96);
    }();
    if (kq_p8_possible && kq_int8_env_pre) {
        n_q_chunk = MIN(n_q_chunk, kq_int8_max_chunk);
    }
    // A batch narrower than one 32-query tile runs as a single short chunk (a speculative verify
    // batch is 2-16 queries): the kq/kqv kernels guard every query index against n_q. Only a
    // chunk forced below 32 while the batch is wider than it is declined.
    if (n_q_chunk < 32 && n_q_chunk < n_q) {
        FA_DECLINE("chunk<32");
    }
    // Even out the chunks so the tail is not a stub, then align to the 32-wide
    // n-tile the kq/kqv kernels step in.
    const int64_t n_chunks = (n_q + n_q_chunk - 1) / n_q_chunk;
    n_q_chunk = MIN(n_q_chunk, ((n_q + n_chunks - 1) / n_chunks + 31) & ~(int64_t)31);

    // The tuned image GEMMs address their operands in 64-row x 32-column tiles
    // and run past the exact tensor extent when a dimension does not divide.
    // In a graph that lands in tensor-allocator slack; a scratch buffer that
    // ends at the last element does not have any, and the overrun corrupts
    // whatever cl_mem follows -- which is how one prefill call silently breaks
    // an unrelated later one. Measured on the X2-90: an exactly-sized buffer
    // needs somewhere between 32 and 256 KB of tail before the FLASH_ATTN_EXT
    // suite stops failing, i.e. far more than the tile edge alone accounts for,
    // so do not try to shave this to the arithmetic minimum. Size every scratch
    // by the tile-rounded shape and add a further full plane.
    auto pad_up = [](int64_t v, int64_t a) { return ((v + a - 1) / a) * a; };
    const int64_t kq_m  = pad_up(n_kv,      64);   // KQ rows
    const int64_t kqv_m = pad_up(dv,        64);   // KQV rows
    const int64_t tile_n = pad_up(n_q_chunk, 32);  // shared column count

    const size_t vt_bytes  = (size_t)(n_kv * kqv_m * (n_head_kv + 1)) * sizeof(cl_half);
    const size_t kq_bytes  = (size_t)(kq_m  * tile_n * (n_head + 1))  * sizeof(float);
    const size_t kqv_bytes = (size_t)(kqv_m * tile_n * (n_head + 1))  * sizeof(float);
    if (!check_only) {
        backend_ctx->prealloc_fa_vt.allocate(backend_ctx->context, vt_bytes);
        if (!kq_p8_possible) {
            backend_ctx->prealloc_fa_kq.allocate(backend_ctx->context, kq_bytes);
        }
        backend_ctx->prealloc_fa_kqv.allocate(backend_ctx->context, kqv_bytes);
    }
    // One float per (query row, head) for the deferred softmax normalisation.
    if (!check_only) {
        backend_ctx->prealloc_fa_sums.allocate(backend_ctx->context,
            (size_t)n_q_chunk*n_head*sizeof(float));
    }

    // int8 KQV: P as u8 and V^T as int8, each with one scale per 32 elements along n_kv (f32 for
    // P, half for V^T).
    // n_kv must divide by 32 for the block layout; the gate below declines otherwise.
    // On by default; GGML_OPENCL_FA_KQV_INT8=0 opts out.
    // NOT ggml_cl_env_flag: that treats any non-empty value as true, so "=0" would enable
    // the path rather than disable it. An A/B run with the off arm set to "0" silently
    // compared this path against itself.
    // The int8 GEMM reads P from the deferred-norm softmax variant, so it needs that variant to
    // have run: with GGML_OPENCL_FA_SOFTMAX_DEFER_NORM=0 the plain kernel runs and P is never
    // written. kqv_int8_possible above carries every condition, including the generation
    // allow-list; dv == kqv_m restates its dv % 64 test against the padded row count.
    const bool kqv_int8 = kqv_int8_possible && dv == kqv_m;
    // Row pitch of the int8 scratch (V^T, P and their scales), in bytes. With the pitch equal to
    // n_kv, every row of a kv-strided stream lands on the same cache sets whenever n_kv is a
    // multiple of 4096 - one prefill ubatch in eight - and the int8 KQV then costs up to 2.4x per
    // score, the V^T quantise 5x (X2-90, kernel alone). One extra 64-byte line per row spreads
    // the rows and the cost is flat in n_kv. GGML_OPENCL_FA_KV_PITCH_PAD=0 restores the packed
    // pitch (A/B only).
    static const int64_t kv_pitch_pad = []{
        const char * e = getenv("GGML_OPENCL_FA_KV_PITCH_PAD");
        const int v = (e && e[0]) ? atoi(e) : 64;
        return (int64_t)(v > 0 ? (v / 32) * 32 : 0);
    }();
    // Beyond 16k rows the int8 KQV streams its 64 rows 2-3.5x slower per row unless the pitch is a
    // multiple of 32 KB plus the pad (the cost resets at n_kv = 32768 and nowhere else). Round the
    // pitch up to 32 KB before the pad from 16k rows on: gpt-oss-20B pp16384 @ d32768 184.7 -> 246.9
    // t/s on the X2-90, d0 unchanged. Costs at most 32 KB more per scratch row.
    // GGML_OPENCL_FA_KV_PITCH_ROUND=0 restores the packed pitch, another power of two changes the
    // granule; GGML_OPENCL_FA_KV_PITCH_ROUND_MIN moves the row floor (A/B only).
    static const int64_t kv_pitch_round = []{
        const char * e = getenv("GGML_OPENCL_FA_KV_PITCH_ROUND");
        const int64_t v = (e && e[0]) ? atoll(e) : 32768;
        return (v > 0 && (v & (v - 1)) == 0) ? v : (int64_t)0;
    }();
    static const int64_t kv_pitch_round_min = []{
        const char * e = getenv("GGML_OPENCL_FA_KV_PITCH_ROUND_MIN");
        return (e && e[0]) ? (int64_t)atoll(e) : (int64_t)16384;
    }();
    // The rounded pitch helps only where few V^T rows stream per kv head: the KQV GEMM reads dv
    // rows at the pitch, and at dv 512 a 32 KB multiple puts them back on the same cache sets -
    // the kernel then costs 32% more per call and gemma-4-26B loses 30% at depth, the same
    // sensitivity that the rounding removes at dv 64. Every geometry measured to gain is dv <= 256.
    // GGML_OPENCL_FA_KV_PITCH_ROUND_MAX_DV moves the bound (A/B only).
    static const int64_t kv_pitch_round_max_dv = []{
        const char * e = getenv("GGML_OPENCL_FA_KV_PITCH_ROUND_MAX_DV");
        return (e && e[0]) ? (int64_t)atoll(e) : (int64_t)256;
    }();
    const bool kv_pitch_do_round = kv_pitch_round > 0 && n_kv > kv_pitch_round_min && dv <= kv_pitch_round_max_dv;
    // The int8 KQV reads two ints after the last block scale of each P row (its first and last
    // block that mixes visible and masked rows), so that path keeps at least 64 bytes of pad.
    const int64_t kv_pitch = (kv_pitch_do_round ? ((n_kv + kv_pitch_round - 1) & ~(kv_pitch_round - 1)) : n_kv) +
                             (kqv_int8 ? MAX(kv_pitch_pad, (int64_t)64) : kv_pitch_pad);
    if (kqv_int8_set || kqv_int8) {
        // Report once why the path did or did not take: four conditions, and a silent decline
        // is indistinguishable from a kernel that ran and did nothing.
        static bool said = false;
        if (!said) {
            said = true;
            GGML_LOG_INFO("ggml_opencl: FA_KQV_INT8 %s n_kv=%d rem32=%d dv=%d kqv_m=%d n_head_kv=%d vt_q8=%s pitch=%d\n", kqv_int8 ? "ON" : "DECLINED", (int)n_kv, (int)(n_kv % 32), (int)dv, (int)kqv_m, (int)n_head_kv, backend_ctx->fa.kernel_fa_v_transpose_q8 ? "yes" : "NULL", (int)kv_pitch);
        }
    }
    if (kqv_int8 && !check_only) {
        const size_t nblk = (size_t)kv_pitch / 32;
        backend_ctx->prealloc_fa_vtq.allocate(backend_ctx->context, (size_t)kv_pitch*dv*n_head_kv);
        backend_ctx->prealloc_fa_vtd.allocate(backend_ctx->context, nblk*dv*n_head_kv*sizeof(cl_half));
        backend_ctx->prealloc_fa_pq.allocate(backend_ctx->context, (size_t)kv_pitch*n_q_chunk*n_head);
        backend_ctx->prealloc_fa_pd.allocate(backend_ctx->context, nblk*n_q_chunk*n_head*sizeof(float));
        if (kq_p8_possible) {
            backend_ctx->prealloc_fa_bmax.allocate(backend_ctx->context, nblk*n_q_chunk*n_head*sizeof(float));
            backend_ctx->prealloc_fa_bsum.allocate(backend_ctx->context, nblk*n_q_chunk*n_head*sizeof(float));
        }
    }

    // int8 KQ: K quantised once per call, the Q chunk once per chunk, both along dk. The separate
    // kernel sizes its local memory for dk <= 256; the fused one's 512 build stages dk in slices.
    const bool kq_int8_env = kq_int8_env_pre;
    // Past 256 only the fused kernel has a build sized for the head (the separate int8 KQ is
    // compiled for 256), so a head that cannot take the fused path stays on the f16 GEMM.
    const bool kq_int8 = !e17_dec && kq_int8_env && (dk % 32 == 0) && (dk <= 256 || (kq_dk512 && kq_p8_possible)) &&
                         n_head_kv > 0;
    if (kq_int8_env_val != -1 || kq_int8 || kq_int8_sinks) {
        static bool said = false;
        if (!said) {
            said = true;
            GGML_LOG_INFO("ggml_opencl: FA_KQ_INT8 %s dk=%d n_kv=%d n_head_kv=%d%s\n", kq_int8 ? "ON" : "DECLINED",
                          (int)dk, (int)n_kv, (int)n_head_kv, kq_int8_sinks && !kq_int8 ? " (declined: sinks at dk<=64)" : "");
        }
    }
    if (kq_int8 && !check_only) {
        const size_t nblk = (size_t)dk / 32;
        backend_ctx->prealloc_fa_kq_q.allocate(backend_ctx->context, (size_t)n_kv*dk*n_head_kv);
        backend_ctx->prealloc_fa_kq_d.allocate(backend_ctx->context, (size_t)n_kv*nblk*n_head_kv*sizeof(cl_half));
        backend_ctx->prealloc_fa_qq_q.allocate(backend_ctx->context, (size_t)n_q_chunk*dk*n_head);
        backend_ctx->prealloc_fa_qq_d.allocate(backend_ctx->context, (size_t)n_q_chunk*nblk*n_head*sizeof(cl_half));
    }

    static const bool generic_gemm = ggml_cl_env_flag("GGML_OPENCL_FA_DECOMPOSE_GENERIC");
    backend_ctx->fa_decompose_generic_gemm = generic_gemm;

    const bool kq_p8 = !e17_dec && kq_p8_possible && kqv_int8 && (kq_int8 == kq_int8_env_pre) && !generic_gemm;
    ggml_cl_fa_trace_once("decompose run dk=%d n_q=%d n_kv=%d heads=%d/%d chunk=%d kqv_int8=%d kq_int8=%d kq_p8_possible=%d kq_p8=%d",
        (int)dk, (int)n_q, (int)n_kv, (int)n_head, (int)n_head_kv, (int)n_q_chunk, (int)kqv_int8, (int)kq_int8, (int)kq_p8_possible, (int)kq_p8);
    if (kq_p8_possible != kq_p8) {
        // The chunk was sized without the image cap on the promise the fused path
        // would run; if it cannot, the separate KQ would overflow its dst image.
        GGML_LOG_WARN("ggml_opencl: FA_KQ_P8 gate mismatch (possible=%d final=%d), falling back\n", (int)kq_p8_possible, (int)kq_p8);
        return false;
    }
    if (kq_p8_env) {
        static bool said = false;
        if (!said) {
            said = true;
            GGML_LOG_INFO("ggml_opencl: FA_KQ_P8 %s n_kv=%d dk=%d chunk=%d kq=%s\n", kq_p8 ? "ON" : "DECLINED", (int)n_kv, (int)dk, (int)n_q_chunk, kq_int8 ? "int8" : "f16");
        }
    }

    // A batch whose (query, query head) pairs of one KV group fit one 32-column tile (a
    // speculative verify) reads V in the cache's row layout instead: the V^T rebuild streams the
    // whole V cache on every call, which such a batch cannot amortise.
    // GGML_OPENCL_FA_KQV_DIRECT=0 opts out.
    static const bool kqv_direct_env = !ggml_cl_env_flag_zero("GGML_OPENCL_FA_KQV_DIRECT");
    const bool kqv_direct = kqv_direct_env && (kq_p8 || (e17_dec && kqv_int8)) &&
                            (kv_q8 ? backend_ctx->fa.kernel_fa_kqv_direct_q8_0 : backend_ctx->fa.kernel_fa_kqv_direct_f16) != nullptr &&
                            n_q_chunk >= n_q && (int64_t)n_q*(n_head/n_head_kv) <= 32 &&
                            dv % 128 == 0 && (kv_q8 || ((v->nb[1] % 4) == 0 && (v->nb[2] % 4) == 0));
    ggml_cl_fa_trace_once("decompose kqv_direct=%d n_q=%d gqa=%d dv=%d", (int)kqv_direct, (int)n_q, (int)(n_head/n_head_kv), (int)dv);
    if (e17_dec && !kqv_direct) {
        FA_DECLINE("e17 decode without the direct KQV");
    }
    if (check_only) {
        return true;
    }
    // The S8 V^T scale of a 32-row block covers its masked rows too, so masked V (a stale or
    // non-finite cell) could change the result. The P producers mark the blocks that mix visible
    // and masked rows and the int8 KQV sums those again from the cache's own V.
    const int use_quantized_v = (kqv_int8 && !kqv_direct) ? 1 : 0;

    static const bool debug = ggml_cl_env_flag("GGML_OPENCL_FA_DECOMPOSE_DEBUG");
    if (debug) {
        // Once per (dk, dv): a model with more than one attention geometry
        // (gemma-4 pairs DK=256 sliding layers with DK=512 global ones) has to
        // show that each of them reaches this path, not just the first.
        static std::set<std::pair<int, int>> logged;
        if (logged.insert(dk_dv).second) {
            GGML_LOG_INFO("ggml_opencl: FA prefill decompose DK=%d DV=%d n_q=%d n_kv=%d "
                          "n_head=%d/%d chunk=%d (vt %.1f MB, kq %.1f MB)\n",
                          dk, dv, n_q, n_kv, n_head, n_head_kv, (int)n_q_chunk,
                          vt_bytes/1048576.0, kq_bytes/1048576.0);
        }
    }

    // ---- V^T, once for the whole call ------------------------------------
    if (!kqv_direct) {
        ggml_tensor_extra_cl * extra_v = (ggml_tensor_extra_cl *)v->extra;
        cl_ulong offset_v = extra_v->offset + v->view_offs;
        const cl_ulong v_nb1 = v->nb[1], v_nb2 = v->nb[2], v_nb3 = v->nb[3];

        cl_kernel kvt = !kqv_int8 ? kernel_vt
                      : kv_q8     ? backend_ctx->fa.kernel_fa_v_transpose_q8_q8_0
                                  : backend_ctx->fa.kernel_fa_v_transpose_q8;

        cl_uint idx = 0;
        CL_CHECK(clSetKernelArg(kvt, idx++, sizeof(cl_mem),   &extra_v->data_device));
        CL_CHECK(clSetKernelArg(kvt, idx++, sizeof(cl_ulong), &offset_v));
        if (kqv_int8) {
            CL_CHECK(clSetKernelArg(kvt, idx++, sizeof(cl_mem), &backend_ctx->prealloc_fa_vtq.buffer));
            CL_CHECK(clSetKernelArg(kvt, idx++, sizeof(cl_mem), &backend_ctx->prealloc_fa_vtd.buffer));
        } else {
            CL_CHECK(clSetKernelArg(kvt, idx++, sizeof(cl_mem), &backend_ctx->prealloc_fa_vt.buffer));
        }
        cl_kernel kernel_vt_use = kvt;
        CL_CHECK(clSetKernelArg(kernel_vt_use, idx++, sizeof(int),      &n_kv));
        CL_CHECK(clSetKernelArg(kernel_vt_use, idx++, sizeof(int),      &dv));
        CL_CHECK(clSetKernelArg(kernel_vt_use, idx++, sizeof(int),      &n_head_kv));
        CL_CHECK(clSetKernelArg(kernel_vt_use, idx++, sizeof(cl_ulong), &v_nb1));
        CL_CHECK(clSetKernelArg(kernel_vt_use, idx++, sizeof(cl_ulong), &v_nb2));
        CL_CHECK(clSetKernelArg(kernel_vt_use, idx++, sizeof(cl_ulong), &v_nb3));
        if (kqv_int8) {
            const int kv_pitch_i = (int)kv_pitch;
            CL_CHECK(clSetKernelArg(kernel_vt_use, idx++, sizeof(int), &kv_pitch_i));
        }

        const size_t nd  = (size_t)((dv   + 31) / 32);
        const size_t nkb = (size_t)((n_kv + 31) / 32);
        size_t gws[3] = { nd * 32, nkb * 8, (size_t)n_head_kv };
        size_t lws[3] = { 32, 8, 1 };
        backend_ctx->enqueue_ndrange_kernel(kernel_vt_use, 3, gws, lws, dst);
    }

    // ---- K as int8, once for the whole call --------------------------------
    if (kq_int8) {
        ggml_tensor_extra_cl * extra_k = (ggml_tensor_extra_cl *)k->extra;
        cl_ulong offset_k = extra_k->offset + k->view_offs;
        const cl_ulong k_nb1 = k->nb[1], k_nb2 = k->nb[2];
        const int dk_i = (int)dk, nkv_i = (int)n_kv, nhkv_i = (int)n_head_kv;
        cl_kernel kq8 = kv_q8 ? backend_ctx->fa.kernel_fa_q8_rows_q8_0 : backend_ctx->fa.kernel_fa_q8_rows_f16;
        cl_uint i = 0;
        CL_CHECK(clSetKernelArg(kq8, i++, sizeof(cl_mem),   &extra_k->data_device));
        CL_CHECK(clSetKernelArg(kq8, i++, sizeof(cl_ulong), &offset_k));
        CL_CHECK(clSetKernelArg(kq8, i++, sizeof(cl_ulong), &k_nb1));
        CL_CHECK(clSetKernelArg(kq8, i++, sizeof(cl_ulong), &k_nb2));
        CL_CHECK(clSetKernelArg(kq8, i++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_kq_q.buffer));
        CL_CHECK(clSetKernelArg(kq8, i++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_kq_d.buffer));
        CL_CHECK(clSetKernelArg(kq8, i++, sizeof(int),      &dk_i));
        CL_CHECK(clSetKernelArg(kq8, i++, sizeof(int),      &nkv_i));
        CL_CHECK(clSetKernelArg(kq8, i++, sizeof(int),      &nhkv_i));
        const size_t total = (size_t)(dk/32)*n_kv*n_head_kv;
        size_t gws[3] = { (total + 63)/64*64, 1, 1 };
        size_t lws[3] = { 64, 1, 1 };
        backend_ctx->enqueue_ndrange_kernel(kq8, 3, gws, lws, dst);
    }

    ggml_tensor_extra_cl extra_vt, extra_kq, extra_kqv;
    ggml_tensor vt, kq, kqv;
    ggml_cl_fa_scratch_tensor(vt, extra_vt, backend_ctx->prealloc_fa_vt.buffer,
                              GGML_TYPE_F16, GGML_OP_NONE, n_kv, dv, n_head_kv, "fa_vt");

    // Defer the softmax normalisation into the KQV result. The arithmetic is equivalent but not
    // bit-identical - 1/sum is applied once per output row instead of to every probability - so
    // it carries a perplexity check on two models: Qwen3.5-35B +0.047%, Qwen3.8-27B -0.047%,
    // opposite signs and a fourteenth of one standard error, i.e. rounding with no bias.
    // Set GGML_OPENCL_FA_SOFTMAX_DEFER_NORM=0 to opt out.
    
    // ggml_cl_soft_max_ex only has deferred-norm kernels for an f16 mask and a row length that
    // divides by 4. It still passes the sums argument for any other shape, which shifts the arg
    // indices against a kernel that has no such argument. Rows here are n_kv long, and a null
    // mask selects the f32 kernel. Real prefill always has an f16 mask and pads n_kv to 256, so
    // this only guards synthetic shapes.
    const bool softmax_can_defer = mask != nullptr && (n_kv % 4 == 0);
    const bool defer_norm = defer_norm_env && softmax_can_defer;

    for (int64_t q0 = 0; q0 < n_q; q0 += n_q_chunk) {
        const int64_t nqc = MIN(n_q_chunk, (int64_t)n_q - q0);

        // ---- KQ: [dk,n_kv,n_head_kv]^T x [dk,nqc,n_head] -> [n_kv,nqc,n_head]
        if (kq_p8) {
            GGML_ASSERT(defer_norm);
            ggml_cl_fa_kq_p8_dispatch(backend, k, q, mask, sinks, dst, q0, nqc, n_kv, dk, n_head, n_head_kv,
                                      scale, max_bias, kq_int8, kv_pitch, use_quantized_v);
        } else {
        ggml_cl_fa_scratch_tensor(kq, extra_kq, backend_ctx->prealloc_fa_kq.buffer,
                                  GGML_TYPE_F32, GGML_OP_MUL_MAT, n_kv, nqc, n_head, "fa_kq");
        {
            ggml_tensor q_chunk = *q;
            q_chunk.ne[1]     = nqc;
            q_chunk.view_offs = q->view_offs + (size_t)q0 * q->nb[1];
            if (kq_int8) {
                ggml_tensor_extra_cl * extra_q = (ggml_tensor_extra_cl *)q->extra;
                cl_ulong offset_q = extra_q->offset + q_chunk.view_offs;
                const cl_ulong q_nb1 = q->nb[1], q_nb2 = q->nb[2];
                const int dk_i = (int)dk, nkv_i = (int)n_kv, nq_i = (int)nqc;
                const int nh_i = (int)n_head, nhkv_i = (int)n_head_kv;
                {
                    cl_kernel qq8 = backend_ctx->fa.kernel_fa_q8_rows_f32;
                    cl_uint i = 0;
                    CL_CHECK(clSetKernelArg(qq8, i++, sizeof(cl_mem),   &extra_q->data_device));
                    CL_CHECK(clSetKernelArg(qq8, i++, sizeof(cl_ulong), &offset_q));
                    CL_CHECK(clSetKernelArg(qq8, i++, sizeof(cl_ulong), &q_nb1));
                    CL_CHECK(clSetKernelArg(qq8, i++, sizeof(cl_ulong), &q_nb2));
                    CL_CHECK(clSetKernelArg(qq8, i++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_qq_q.buffer));
                    CL_CHECK(clSetKernelArg(qq8, i++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_qq_d.buffer));
                    CL_CHECK(clSetKernelArg(qq8, i++, sizeof(int),      &dk_i));
                    CL_CHECK(clSetKernelArg(qq8, i++, sizeof(int),      &nq_i));
                    CL_CHECK(clSetKernelArg(qq8, i++, sizeof(int),      &nh_i));
                    const size_t total = (size_t)(dk/32)*nqc*n_head;
                    size_t gws[3] = { (total + 63)/64*64, 1, 1 };
                    size_t lws[3] = { 64, 1, 1 };
                    backend_ctx->enqueue_ndrange_kernel(qq8, 3, gws, lws, dst);
                }
                {
                    // Matched to kernel_mul_mm_q8_kq: query tile fastest across the heads of a
                    // GQA group, then the 64-row kv block, then the KV head.
                    cl_kernel kk = backend_ctx->fa.kernel_mul_mm_q8_kq;
                    ggml_tensor_extra_cl * ex = (ggml_tensor_extra_cl *)kq.extra;
                    const cl_ulong off_kq_i = ex->offset + kq.view_offs;
                    cl_uint i = 0;
                    CL_CHECK(clSetKernelArg(kk, i++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_kq_q.buffer));
                    CL_CHECK(clSetKernelArg(kk, i++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_kq_d.buffer));
                    CL_CHECK(clSetKernelArg(kk, i++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_qq_q.buffer));
                    CL_CHECK(clSetKernelArg(kk, i++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_qq_d.buffer));
                    CL_CHECK(clSetKernelArg(kk, i++, sizeof(cl_mem),   &ex->data_device));
                    CL_CHECK(clSetKernelArg(kk, i++, sizeof(cl_ulong), &off_kq_i));
                    CL_CHECK(clSetKernelArg(kk, i++, sizeof(int),      &dk_i));
                    CL_CHECK(clSetKernelArg(kk, i++, sizeof(int),      &nkv_i));
                    CL_CHECK(clSetKernelArg(kk, i++, sizeof(int),      &nq_i));
                    CL_CHECK(clSetKernelArg(kk, i++, sizeof(int),      &nh_i));
                    CL_CHECK(clSetKernelArg(kk, i++, sizeof(int),      &nhkv_i));
                    const size_t gsz = (size_t)(n_head / n_head_kv);
                    const size_t tn  = (size_t)backend_ctx->fa_kq_tn;
                    const size_t mb  = 64*(size_t)backend_ctx->fa_kq_mb;
                    size_t gws[3] = { 64*gsz*(size_t)((nqc + tn - 1)/tn), (size_t)((n_kv + mb - 1)/mb), (size_t)n_head_kv };
                    size_t lws[3] = { 64, 1, 1 };
                    backend_ctx->enqueue_ndrange_kernel(kk, 3, gws, lws, dst);
                }
            } else {
                ggml_cl_mul_mat(backend, k, &q_chunk, &kq);
            }
        }

        // ---- soft_max in place: scale, mask, ALiBi, sinks --------------------
        // Safe in place: each work-group owns one row and writes each element
        // only after reading it (see kernel_soft_max_4).
        {
            ggml_tensor kq_sm = kq;
            kq_sm.op = GGML_OP_SOFT_MAX;
            ((float *)kq_sm.op_params)[0] = scale;
            ((float *)kq_sm.op_params)[1] = max_bias;
            kq_sm.src[2] = (ggml_tensor *)sinks;

            ggml_tensor mask_chunk;
            const ggml_tensor * mask_arg = nullptr;
            if (mask) {
                mask_chunk = *mask;
                mask_chunk.ne[1]     = nqc;
                mask_chunk.view_offs = mask->view_offs + (size_t)q0 * mask->nb[1];
                mask_arg = &mask_chunk;
            }
            ggml_cl_soft_max_ex(backend, &kq, mask_arg, &kq_sm,
                                defer_norm ? backend_ctx->prealloc_fa_sums.buffer : nullptr,
                                kqv_int8 ? backend_ctx->prealloc_fa_pq.buffer : nullptr,
                                kqv_int8 ? backend_ctx->prealloc_fa_pd.buffer : nullptr,
                                (int)kv_pitch, use_quantized_v);
        }
        } // !kq_p8

        // ---- KQV: [n_kv,dv,n_head_kv]^T x [n_kv,nqc,n_head] -> [dv,nqc,n_head]
        ggml_cl_fa_scratch_tensor(kqv, extra_kqv, backend_ctx->prealloc_fa_kqv.buffer,
                                  GGML_TYPE_F32, GGML_OP_MUL_MAT, dv, nqc, n_head, "fa_kqv");
        if (kqv_direct) {
            // KV split sized for ~256 work-groups in all; each split takes whole 32-row blocks.
            const int nblk_i   = (int)(n_kv / 32);
            const int d_blocks = (int)(dv / 128);
            const int want     = MAX(1, 256 / (d_blocks*(int)n_head_kv));
            const int bps      = MAX(1, (nblk_i + want - 1) / want);
            const int n_split  = (nblk_i + bps - 1) / bps;
            const int n_elem   = (int)(n_head*nqc*dv);
            backend_ctx->prealloc_fa_kq.allocate(backend_ctx->context, (size_t)n_split*n_elem*sizeof(float));

            ggml_tensor_extra_cl * extra_v = (ggml_tensor_extra_cl *)v->extra;
            const cl_ulong off_v = extra_v->offset + v->view_offs;
            const cl_ulong v_nb1 = v->nb[1], v_nb2 = v->nb[2];
            const int dv_i = (int)dv, nq_i = (int)nqc, gqa_i = (int)(n_head/n_head_kv), nh_i = (int)n_head;
            const int p_pitch_i = (int)kv_pitch;
            cl_kernel kd = kv_q8 ? backend_ctx->fa.kernel_fa_kqv_direct_q8_0
                         : (n_q*(n_head/n_head_kv) <= 8 && backend_ctx->fa.kernel_fa_kqv_direct_f16_c8 != nullptr)
                         ? backend_ctx->fa.kernel_fa_kqv_direct_f16_c8 : backend_ctx->fa.kernel_fa_kqv_direct_f16;
            cl_uint i = 0;
            CL_CHECK(clSetKernelArg(kd, i++, sizeof(cl_mem),   &extra_v->data_device));
            CL_CHECK(clSetKernelArg(kd, i++, sizeof(cl_ulong), &off_v));
            CL_CHECK(clSetKernelArg(kd, i++, sizeof(cl_ulong), &v_nb1));
            CL_CHECK(clSetKernelArg(kd, i++, sizeof(cl_ulong), &v_nb2));
            CL_CHECK(clSetKernelArg(kd, i++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_pq.buffer));
            CL_CHECK(clSetKernelArg(kd, i++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_pd.buffer));
            CL_CHECK(clSetKernelArg(kd, i++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_kq.buffer));
            CL_CHECK(clSetKernelArg(kd, i++, sizeof(int),      &dv_i));
            CL_CHECK(clSetKernelArg(kd, i++, sizeof(int),      &nq_i));
            CL_CHECK(clSetKernelArg(kd, i++, sizeof(int),      &gqa_i));
            CL_CHECK(clSetKernelArg(kd, i++, sizeof(int),      &nh_i));
            CL_CHECK(clSetKernelArg(kd, i++, sizeof(int),      &nblk_i));
            CL_CHECK(clSetKernelArg(kd, i++, sizeof(int),      &bps));
            CL_CHECK(clSetKernelArg(kd, i++, sizeof(int),      &p_pitch_i));
            size_t gws[3] = { (size_t)d_blocks*64, (size_t)n_head_kv, (size_t)n_split };
            size_t lws[3] = { 64, 1, 1 };
            backend_ctx->enqueue_ndrange_kernel(kd, 3, gws, lws, dst);

            ggml_tensor_extra_cl * ex = (ggml_tensor_extra_cl *)kqv.extra;
            const cl_ulong off_kqv_i = ex->offset + kqv.view_offs;
            cl_kernel kr = backend_ctx->fa.kernel_fa_kqv_direct_reduce;
            i = 0;
            CL_CHECK(clSetKernelArg(kr, i++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_kq.buffer));
            CL_CHECK(clSetKernelArg(kr, i++, sizeof(cl_mem),   &ex->data_device));
            CL_CHECK(clSetKernelArg(kr, i++, sizeof(cl_ulong), &off_kqv_i));
            CL_CHECK(clSetKernelArg(kr, i++, sizeof(int),      &n_elem));
            CL_CHECK(clSetKernelArg(kr, i++, sizeof(int),      &n_split));
            size_t gws2[3] = { (size_t)((n_elem + 63)/64)*64, 1, 1 };
            size_t lws2[3] = { 64, 1, 1 };
            backend_ctx->enqueue_ndrange_kernel(kr, 3, gws2, lws2, dst);
        } else if (kqv_int8) {
            cl_kernel kk = backend_ctx->fa.kernel_mul_mm_q8_kqv;
            ggml_tensor_extra_cl * ex = (ggml_tensor_extra_cl *)kqv.extra;
            const cl_ulong z = 0;
            const cl_ulong off_kqv_i = ex->offset + kqv.view_offs;
            const int dv_i = (int)dv, nkv_i = (int)n_kv, nq_i = (int)nqc;
            const int nh_i = (int)n_head, nhkv_i = (int)n_head_kv;
            cl_uint i = 0;
            CL_CHECK(clSetKernelArg(kk, i++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_vtq.buffer));
            CL_CHECK(clSetKernelArg(kk, i++, sizeof(cl_ulong), &z));
            CL_CHECK(clSetKernelArg(kk, i++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_vtd.buffer));
            CL_CHECK(clSetKernelArg(kk, i++, sizeof(cl_ulong), &z));
            CL_CHECK(clSetKernelArg(kk, i++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_pq.buffer));
            CL_CHECK(clSetKernelArg(kk, i++, sizeof(cl_ulong), &z));
            CL_CHECK(clSetKernelArg(kk, i++, sizeof(cl_mem),   &backend_ctx->prealloc_fa_pd.buffer));
            CL_CHECK(clSetKernelArg(kk, i++, sizeof(cl_ulong), &z));
            CL_CHECK(clSetKernelArg(kk, i++, sizeof(cl_mem),   &ex->data_device));
            CL_CHECK(clSetKernelArg(kk, i++, sizeof(cl_ulong), &off_kqv_i));
            CL_CHECK(clSetKernelArg(kk, i++, sizeof(int),      &dv_i));
            CL_CHECK(clSetKernelArg(kk, i++, sizeof(int),      &nkv_i));
            CL_CHECK(clSetKernelArg(kk, i++, sizeof(int),      &nq_i));
            CL_CHECK(clSetKernelArg(kk, i++, sizeof(int),      &nh_i));
            CL_CHECK(clSetKernelArg(kk, i++, sizeof(int),      &nhkv_i));
            {
                const int kv_pitch_i = (int)kv_pitch;
                CL_CHECK(clSetKernelArg(kk, i++, sizeof(int), &kv_pitch_i));
            }
            {
                // the cache's own V, for the blocks that mix visible and masked rows
                ggml_tensor_extra_cl * extra_v = (ggml_tensor_extra_cl *)v->extra;
                const cl_ulong off_v = extra_v->offset + v->view_offs;
                const cl_ulong v_nb1 = v->nb[1], v_nb2 = v->nb[2];
                const int v_q8 = v->type == GGML_TYPE_Q8_0 ? 1 : 0;
                CL_CHECK(clSetKernelArg(kk, i++, sizeof(cl_mem),   &extra_v->data_device));
                CL_CHECK(clSetKernelArg(kk, i++, sizeof(cl_ulong), &off_v));
                CL_CHECK(clSetKernelArg(kk, i++, sizeof(cl_ulong), &v_nb1));
                CL_CHECK(clSetKernelArg(kk, i++, sizeof(cl_ulong), &v_nb2));
                CL_CHECK(clSetKernelArg(kk, i++, sizeof(int),      &v_q8));
            }
            // Matched to kernel_mul_mm_q8_kqv: 64 d rows x fa_kqv_tn queries per workgroup, d-block
            // fastest, then the query heads of one GQA group, then the query tile, then the KV
            // head. The kernel decodes the head from get_group_id(1); change both or neither.
            const size_t gsz = (size_t)(n_head / n_head_kv);
            const size_t tn  = (size_t)backend_ctx->fa_kqv_tn;
            size_t gws[3] = { (size_t)((dv + 63)/64)*64, gsz*(size_t)((nqc + tn - 1)/tn), (size_t)n_head_kv };
            size_t lws[3] = { 64, 1, 1 };
            backend_ctx->enqueue_ndrange_kernel(kk, 3, gws, lws, dst);
        } else {
            ggml_cl_mul_mat(backend, &vt, &kq, &kqv);
        }

        // ---- deferred normalisation: out[:, n, h] /= sum[n, h] -----------------
        // The softmax above left exp(x - max) in the scores and published the row sums, which
        // saves a whole read+write of the n_kv x nqc score matrix. Applying 1/sum here instead
        // costs one pass over the dv x nqc x n_head result - orders of magnitude smaller.
        if (defer_norm) {
            ggml_tensor_extra_cl * extra_kqv_s = (ggml_tensor_extra_cl *)kqv.extra;
            cl_kernel ks = backend_ctx->fa.kernel_fa_scale_rows_f32;
            cl_ulong  off_kqv = extra_kqv_s->offset + kqv.view_offs;
            cl_ulong  off_sums = 0;
            const int dv_i  = (int)dv;
            const int ne1_i = (int)nqc;
            CL_CHECK(clSetKernelArg(ks, 0, sizeof(cl_mem),   &extra_kqv_s->data_device));
            CL_CHECK(clSetKernelArg(ks, 1, sizeof(cl_ulong), &off_kqv));
            CL_CHECK(clSetKernelArg(ks, 2, sizeof(cl_mem),   &backend_ctx->prealloc_fa_sums.buffer));
            CL_CHECK(clSetKernelArg(ks, 3, sizeof(cl_ulong), &off_sums));
            CL_CHECK(clSetKernelArg(ks, 4, sizeof(int),      &dv_i));
            CL_CHECK(clSetKernelArg(ks, 5, sizeof(int),      &ne1_i));
            size_t gws[3] = {(size_t)64*nqc, (size_t)n_head, 1};
            size_t lws[3] = {64, 1, 1};
            backend_ctx->enqueue_ndrange_kernel(ks, 3, gws, lws, &kqv);
        }

        // ---- permute into dst: [dv,nqc,n_head] -> dst[dv,n_head,q0+nqc) ------
        {
            ggml_tensor kqv_perm = kqv;
            kqv_perm.op    = GGML_OP_CPY;
            kqv_perm.ne[1] = n_head; kqv_perm.ne[2] = nqc;
            kqv_perm.nb[1] = kqv.nb[2]; kqv_perm.nb[2] = kqv.nb[1];

            ggml_tensor dst_chunk = *dst;
            dst_chunk.ne[1]     = n_head;
            dst_chunk.ne[2]     = nqc;
            dst_chunk.view_offs = dst->view_offs + (size_t)q0 * dst->nb[2];

            ggml_cl_cpy(backend, &kqv_perm, &dst_chunk, nullptr);
        }
    }

    backend_ctx->fa_decompose_generic_gemm = false;
    return true;
}

// f16-KV DK=512 prefill for supports_op: the decomposed path takes the op whenever it can, so
// the fused BM-tile program is compiled only when it would actually run (#34148).
bool ggml_opencl_supports_fa_prefill_512(ggml_backend_opencl_context * backend_ctx, const ggml_tensor * op) {
    ggml_opencl_ensure_fa_pre_kernels(backend_ctx, 512, 512);
    if (ggml_cl_flash_attn_decompose(nullptr, backend_ctx, op->src[0], op->src[1], op->src[2], op->src[3],
                                     op->src[4], const_cast<ggml_tensor *>(op), /*check_only=*/true)) {
        return true;
    }
    return ggml_opencl_ensure_fa_f32_f16_prefill_512(backend_ctx, 512, 512, /*split=*/false);
}

// True when ggml_cl_flash_attn sends this node to the library (WMM) prefill: no earlier path takes
// it. Without a mask the sparse paths decline.
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
static bool ggml_cl_flash_attn_is_wmm_prefill(ggml_backend_t backend, const ggml_tensor * q, const ggml_tensor * k, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    const ggml_tensor * v = dst->src[2];
    if (q->ne[1] <= 1 || dst->src[3] != nullptr ||
        ggml_cl_adreno_xmem_attn_can_use(backend_ctx, q, k, dst) || ggml_cl_fa_gmem_supports(backend_ctx, dst) ||
        ggml_cl_fa_coopmat_can_use(backend_ctx, dst) || ggml_cl_fa_decompose_q4_ok(backend_ctx, dst)) {
        return false;
    }
    // the unfused prefill is asked first, after its kernels are built
    ggml_opencl_ensure_fa_pre_kernels(backend_ctx, q->ne[0], v->ne[0]);
    if (ggml_cl_flash_attn_decompose(backend, backend_ctx, q, k, v, dst->src[3], dst->src[4], dst, /*check_only=*/true)) {
        return false;
    }
    return use_fa_bin_kernels_prefill(backend_ctx, q, k, v, dst->src[4]);
}

// runs the folded casts of K and V that were not read from their sources
static void ggml_cl_fa_cast_run(ggml_backend_t backend, const ggml_tensor * k, const ggml_tensor * v) {
    ggml_backend_opencl_context * ctx = (ggml_backend_opencl_context *) backend->context;
    const ggml_tensor * base_k = k->view_src != nullptr ? k->view_src : k;
    const ggml_tensor * base_v = v->view_src != nullptr ? v->view_src : v;
    // in graph order: the list has the last node first
    for (auto it = ctx->fa_cast_folds.rbegin(); it != ctx->fa_cast_folds.rend(); ++it) {
        if ((it->cpy == base_k || it->cpy == base_v) && !it->done) {
            ggml_cl_cpy(backend, it->cpy->src[0], it->cpy->src[1], const_cast<ggml_tensor *>(it->cpy));
            it->cast = true;
            it->done = true;
        }
    }
}
#endif

void ggml_cl_flash_attn(ggml_backend_t backend, const ggml_tensor * q, const ggml_tensor * k, ggml_tensor * dst) {
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    {
        // folded K / V casts: only the library prefill reads the f32 sources, any other path gets the casts first
        ggml_backend_opencl_context * ctx = (ggml_backend_opencl_context *) backend->context;
        if (!ctx->fa_cast_folds.empty() &&
            (ggml_cl_fa_cast_find(ctx, k) != nullptr || ggml_cl_fa_cast_find(ctx, v) != nullptr) &&
            !ggml_cl_flash_attn_is_wmm_prefill(backend, q, k, dst)) {
            ggml_cl_fa_cast_run(backend, k, v);
        }
    }
#endif

    if (ggml_cl_flash_attn_sparse(backend, q, k, dst)) {
        return;
    }
    if (ggml_cl_flash_attn_sparse_q8(backend, q, k, dst)) {
        return;
    }

    GGML_ASSERT(q->extra);
    GGML_ASSERT(k->extra);
    GGML_ASSERT(v->extra);
    GGML_ASSERT(dst->extra);

    if (mask) {
        GGML_ASSERT(mask->extra);
    }
    if (sinks) {
        GGML_ASSERT(sinks->extra);
    }

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    const int n_q = q->ne[1];
    const int n_kv = k->ne[1];
    const int d_head_q = q->ne[0];
    const int d_head_v = v->ne[0];
    const int n_head = q->ne[2];
    const int n_head_kv = k->ne[2];
    const int n_batch = q->ne[3];

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    if (ggml_cl_adreno_xmem_attn_can_use(backend_ctx, q, k, dst)) {
        ggml_cl_adreno_xmem_attn_run(backend, q, k, dst);
        return;
    }
    if (ggml_cl_flash_attn_gmem(backend, q, k, dst)) {
        return;
    }
#endif

    if (ggml_cl_fa_coopmat_can_use(backend_ctx, dst)) {
        ggml_cl_fa_coopmat_run(backend, dst);
        return;
    }
    if (ggml_cl_flash_attn_decompose_q4(backend, q, k, dst)) {
        return;
    }

    // DK=512 (Gemma-4 global layers) runs decode-only (q1 / q1_split) on
    // Adreno — it never uses the BM-tile path, and the prepass + split-tile
    // programs OOM the shader compiler at DK=512. supports_op only admits
    // n_q==1 here, so prefill is already on CPU. See [[opencl_adreno_split_programs]].
    const bool fa_decode_only_512 = ggml_opencl_fa_decode_only_dk(d_head_q);

    // Per-variant lazy compile for this (dk, dv). DK=512 decode (n_q==1) needs
    // no prepass; DK=512 prefill (n_q>1) does, so compile it then.
    if (!fa_decode_only_512 || n_q > 1 || ggml_cl_fa_decode_decompose(backend_ctx, q, k)) {
        ggml_opencl_ensure_fa_pre_kernels(backend_ctx, d_head_q, d_head_v);
    }

    // Prefill can run the unfused KQ/soft_max/KQV path instead of the BM tile;
    // it declines and falls through here whenever the shape does not fit.
    // Placed after the prepass compile because the V transpose it needs ships in
    // that program.
    if ((n_q > 1 || adreno_art_compiler_quirks(backend_ctx) || ggml_cl_fa_decode_decompose(backend_ctx, q, k)) &&
        ggml_cl_flash_attn_decompose(backend, backend_ctx, q, k, v, mask, sinks, dst, /*check_only=*/false)) {
        return;
    }
    cl_kernel kernel = NULL;
    bool use_prefill_k_img = false;  // DK=512 prefill tile with K bound as image1d_buffer_t

    const bool is_f16 = q->type == GGML_TYPE_F16;
    // bf16 K/V is stored as f16 on the device
    const bool is_mixed = q->type == GGML_TYPE_F32 &&
                          (k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_BF16) &&
                          (v->type == GGML_TYPE_F16 || v->type == GGML_TYPE_BF16);
    const bool is_q8_0 = q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_Q8_0 && v->type == GGML_TYPE_Q8_0;
    const bool is_q4_0 = q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_Q4_0 && v->type == GGML_TYPE_Q4_0;

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    if (use_fa_bin_kernels_prefill(backend_ctx, q, k, v, sinks)) {
        // We support the prefill path of flash attn with a specialized d_head = 64/128/256
        ggml_cl_flash_attn_prefill_bin(backend, q, k, dst);
        return;
    }
    // the kernels below read K and V as stored
    if (!backend_ctx->fa_cast_folds.empty()) {
        ggml_cl_fa_cast_run(backend, k, v);
    }
#endif
    // q8_0 KV at DK=512 prefill has only the decomposed path and the WMM path above; supports_op
    // admits it for exactly those shapes (ggml_cl_fa_q8_dk512_prefill_ok, use_fa_bin_kernels_prefill).
    if (fa_decode_only_512 && n_q > 1 && is_q8_0) {
        GGML_ABORT("ggml_opencl: q8_0-KV DK=512 prefill was admitted but neither the decomposed nor the "
                   "WMM path took it (GGML_OPENCL_KQKV_TRACE=1 shows why the decomposed path declined)");
    }

    if (is_f16) {
        ggml_opencl_ensure_fa_variant(backend_ctx, d_head_q, d_head_v, FA_VARIANT_F16);
    } else if (is_mixed) {
        ggml_opencl_ensure_fa_variant(backend_ctx, d_head_q, d_head_v, FA_VARIANT_F32_F16);
        if (fa_decode_only_512) {
            // DK=512 decode: q1_vec lives in its own FA_VEC_ONLY program (the
            // shared decode program must drop it to stay under the compiler's
            // host-memory ceiling). Without it decode falls back to q1, which
            // spills 2 KB/work-item of o_acc at DV=512.
            if (n_q == 1 && d_head_q == 512 && d_head_v == 512) {
                ggml_opencl_ensure_fa_f32_f16_vec_512(backend_ctx);
            }
            // DK=512: the BM-tile prefill kernels come from their own minimal
            // FA_PREFILL_ONLY programs (the shared split variant would OOM).
            if (n_q > 1) {
                ggml_opencl_ensure_fa_f32_f16_prefill_512(backend_ctx, d_head_q, d_head_v, /*split=*/false);
                ggml_opencl_ensure_fa_f32_f16_prefill_512(backend_ctx, d_head_q, d_head_v, /*split=*/true);
            }
        } else {
            ggml_opencl_ensure_fa_variant(backend_ctx, d_head_q, d_head_v, FA_VARIANT_F32_F16_SPLIT);
        }
    } else if (is_q8_0 && fa_decode_only_512) {
        // DK=512: no shared q8_0 program fits the compiler. Decode runs q1_vec (+ the narrow MQ
        // split below); prefill never gets here (the int8 decomposed or the WMM path takes it).
        if (n_q == 1) {
            ggml_opencl_ensure_fa_q8_vec_512(backend_ctx);
        }
    } else if (is_q8_0) {
        ggml_opencl_ensure_fa_variant(backend_ctx, d_head_q, d_head_v, FA_VARIANT_Q8_0);
        if (d_head_q == 96 && d_head_v == 96) {
            ggml_opencl_ensure_fa_quant_split_override(backend_ctx, 96, 96, /*quant_bm=*/16, /*quant_n_split=*/3, /*is_q8_0=*/true);
        } else if (d_head_q == 256 && d_head_v == 256) {
            ggml_opencl_ensure_fa_quant_split_override(backend_ctx, 256, 256, /*quant_bm=*/16, /*quant_n_split=*/8, /*is_q8_0=*/true);
        } else {
            ggml_opencl_ensure_fa_variant(backend_ctx, d_head_q, d_head_v, FA_VARIANT_Q8_0_SPLIT);
        }
    } else if (is_q4_0) {
        ggml_opencl_ensure_fa_variant(backend_ctx, d_head_q, d_head_v, FA_VARIANT_Q4_0);
        if (d_head_q == 96 && d_head_v == 96) {
            ggml_opencl_ensure_fa_quant_split_override(backend_ctx, 96, 96, /*quant_bm=*/16, /*quant_n_split=*/3, /*is_q8_0=*/false);
        } else if (d_head_q == 256 && d_head_v == 256) {
            ggml_opencl_ensure_fa_quant_split_override(backend_ctx, 256, 256, /*quant_bm=*/16, /*quant_n_split=*/8, /*is_q8_0=*/false);
        } else {
            ggml_opencl_ensure_fa_variant(backend_ctx, d_head_q, d_head_v, FA_VARIANT_Q4_0_SPLIT);
        }
    } else {
        ggml_opencl_ensure_fa_variant(backend_ctx, d_head_q, d_head_v, FA_VARIANT_F32);
    }
    // q4_0 KV had no MQ kernel at this shape. f16 and q8_0 KV: the cluster kernel is 20% faster than the
    // MQ_GQA=2 split program on the A8X (Qwen3-1.7B at depth 4096); the other parts keep the split program.
    // GGML_OPENCL_FA_GQA2_C8=1 takes the cluster kernel for all three, 0 for none.
    cl_kernel fa_gqa2_c8 = nullptr;
    static const int gqa2_c8_env = ggml_cl_env_int("GGML_OPENCL_FA_GQA2_C8", -1);
    const bool gqa2_c8_all = gqa2_c8_env == 1 || (gqa2_c8_env < 0 && backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X);
    if (n_q == 1 && backend_ctx->gpu_family == ADRENO && !adreno_art_compiler_quirks(backend_ctx) &&
        d_head_q == 128 && d_head_v == 128 && n_head == 2 * n_head_kv && ggml_opencl_fa_shuffle_ok(backend_ctx) &&
        gqa2_c8_env != 0 && ((is_q4_0 && backend_ctx->has_integer_dot_product) ||
                             (gqa2_c8_all && (is_q8_0 || is_mixed)))) {
        fa_gqa2_c8 = ggml_opencl_ensure_fa_gqa2_c8(backend_ctx, d_head_q, d_head_v,
                                                   is_q4_0 ? FA_VARIANT_Q4_0 : is_q8_0 ? FA_VARIANT_Q8_0 : FA_VARIANT_F32_F16);
    }

    // Narrow (one-kernel) MQ split programs for the shapes where the shared
    // program cannot serve decode: gemma-4's DK=512 global layers (the MQ
    // family does not fit the compiler there) and its DK=256 gqa=8 SWA layers
    // (the stock g8 kernel needs a 192-thread workgroup, which the X2-90
    // refuses per-kernel). Both otherwise fall back to a per-query-head kernel
    // that re-reads the KV cache gqa times.
    // DK=128 is admitted for gqa==16 only. That fan-out has no MQ-split arm at
    // this head dim -- the f16 dk=128 arm below takes gqa 2/3, the gqa4/gqa8
    // arms take theirs -- so above FD_MIN_N_KV a gqa=16 dk=128 shape falls all
    // the way through to the scalar flash_attn_f32_f16_q1_split (1168 B/work-item
    // against 400 B for the MQ split and 192 B for q1_vec) and spills. Nemotron-H
    // (32 heads / 2 KV heads, 6 full-attention layers) sits exactly there and
    // pays -7.6% at d4096 and -17.2% at d16384 against -fa 0, the loss growing
    // with n_kv as the spill does. gemma-4-12B has the same gqa=16/dk=128
    // geometry and does NOT hit this only because its sliding window caps n_kv
    // below FD_MIN_N_KV, so it never leaves q1_vec.
    // Scoped to gqa==16 so every other dk=128 fan-out keeps its current routing.
    const bool mqn_dk_ok = d_head_q == 512 || d_head_q == 256 ||
                           (d_head_q == 128 && n_head_kv > 0 && n_head / n_head_kv == 16);
    if (n_q == 1 && is_mixed && d_head_q == d_head_v && !ggml_opencl_fa_split_programs(backend_ctx) &&
        mqn_dk_ok && n_head_kv > 0) {
        const int gqa = n_head / n_head_kv;
        // gqa == 2 is gemma-4-26B's SWA shape (n_head 16 / n_head_kv 8, 25 of its
        // 30 layers). Without this arm those layers take the per-query-head
        // kernel and re-read the KV cache twice, which is the whole of that
        // model's -fa 1 decode regression.
        //
        // On by default; GGML_OPENCL_FA_MQN_GQA2=0 opts out. It was opt-in while
        // the expectation was that only two query heads per KV read -- a quarter
        // of the gqa 8 sharing -- could not amortise it well enough to beat the
        // unfused path. Measurement says otherwise, so that reasoning is removed
        // rather than left standing next to a default it argues against.
        // X2-90, gemma-4-26B q4_0, tg128, one binary, this arm off -> on:
        //
        //   d0     36.16 -> 35.76    -1.1%   (inside run-to-run spread)
        //   d1024  27.55 -> 32.31   +17.3%
        //   d2048  26.56 -> 31.85   +19.9%
        //   d4096  25.81 -> 30.60   +18.6%
        //
        // A separate build of the same commit reproduces this to within 2%.
        //
        // and on the 840 (A8X) +4.7% at d0, +21.2% at d2048. Two generations, no
        // inversion at any depth measured. This only ever changes which decode
        // kernel is picked, so d0 parity is the floor rather than a risk.
        //
        // No device predicate, matching the gqa 4 and 8 arms it sits beside.
        // X1E is the one generation with no perf number, and it is deliberately
        // not gated out rather than silently included: this is the only gqa == 2
        // model on the fleet, and an X1-class per-context allocation cap (~6 GB)
        // stops it loading at full offload there, so the shape is unreachable on
        // X1E in practice rather than untested-and-risky. FLASH_ATTN_EXT coverage
        // does run there. E17 never reaches this function -- supports_op declines
        // f16-KV flash attention there. The A7X does since #34836.
        static const bool mqn_gqa2 = []{
            const char * e = getenv("GGML_OPENCL_FA_MQN_GQA2");
            return e == NULL || e[0] != '0';
        }();
        // gqa == 16 is gemma-4-12B's global-attention shape (n_head 16, n_head_kv 1,
        // DK=DV=512). It matches none of the arms above, so every one of its decode
        // dispatches lands on the legacy q1_vec kernel with no flash-decoding split
        // and no multi-query sharing -- dispatch-traced on the X2-90: 40/40 decode
        // FA calls were `q1_vec (dk=512 dv=512 gqa=16)`. That kernel re-reads the KV
        // cache once per query head, 16x here.
        // head_sub 8 (not 4) so the program is MQ_GQA=2: at DV=512 the per-head lane
        // state is what pushes this shape past the ~512 B/work-item occupancy cliff,
        // which is the same reason dk512/gqa8 runs head_sub 4 rather than 2.
        // On by default; GGML_OPENCL_FA_MQN_GQA16=0 opts out. Measured on two
        // generations, gemma-4-12B Q4_0 tg32 at d8192, this route off -> on:
        // X2-90 10.37 -> 13.79 (+33.0%), and A8X 3.63 -> 4.46 (+22.7%, three
        // matched pairs from the same start temperature, the on arms agreeing to
        // 0.2%). d0 is parity on the X2-90 (15.65 -> 15.72) because the MQ route
        // barely engages at shallow n_kv, so shallow contexts are the floor here
        // rather than a risk. Against `-fa 0` the same X2-90 arm turns -7.4% /
        // -16.0% at d4096 / d8192 into +8.9% / +11.7%.
        //
        // No device predicate, matching the gqa 4, 8 and 2 arms it sits beside.
        // X1E is the one generation with no usable number and is deliberately not
        // gated out: gemma-4-12B is 6.26 GiB against an X1-class per-context
        // allocation cap near 6 GB, so runs there abort in clCreateBuffer
        // non-deterministically (d1024 aborted while d2048 ran) and the survivors
        // carry a +-20% spread. The shape is unreachable in practice on X1E
        // rather than untested-and-risky, and the aborts reproduce with this
        // route off. E17 never reaches this function -- supports_op declines
        // f16-KV flash attention there. The A7X does since #34836.
        static const bool mqn_gqa16 = []{
            const char * e = getenv("GGML_OPENCL_FA_MQN_GQA16");
            return e == NULL || e[0] != '0';
        }();
        // gqa == 6 is Qwen3.8-27B (n_head 24, n_head_kv 4, dk=dv=256). Without an
        // mq_narrow kernel that shape matches NO MQ branch -- every dk=256 branch below
        // wants gqa 4 or a prebuilt mq_narrow entry -- and plain flash-decoding excludes
        // it via FD_MAX_DK=128, so decode gets NO KV split at all: one workgroup walks
        // the whole KV range while -fa 0 parallelises it across KQ/softmax/KQV. Measured
        // on the X2-90 at tg128 d16384, -fa 1 vs -fa 0: Q4_0 5.33 -> 4.35 (-18.3%),
        // Q4_K_M 4.92 -> 4.09 (-16.8%), while every dk=128 model is parity-or-better.
        // Raising FD_MAX_DK is NOT the alternative: q1_split at DK=256 spills 2208 B/WI
        // (vs 384 B for the q1_vec_mq_split family), which is why that cap exists.
        // DEFAULT-ON for X2E only. Measured on the X2-90, tg128 @ d16384, -fa 1, matched
        // pairs with the arm off either side (two passes each, controls agreeing to 0.01):
        //   Qwen3.8-27B-Q4_0    4.35 -> 5.41/5.42  (+24.5%), vs its -fa 0 baseline 5.33
        //   Qwen3.8-27B-Q4_K_M  4.09 -> 5.00       (+22.4%), vs its -fa 0 baseline 4.92
        // i.e. -fa 1 goes from -18.3%/-16.8% against -fa 0 to +1.5%/+1.6%. Shapes that do
        // not use this entry are unmoved on the same build: Qwen3.6-35B-MXFP4 (dk256 gqa8)
        // 19.56 -> 19.70 and Nemotron-30B-Q4_0 (dk128 gqa16) 20.10 -> 20.10, both still
        // registering the widths they had before (wg128 hs2 / wg256 hs4).
        // 🔴 X2E-SCOPED ON PURPOSE: gqa=6 exists on no other device in the fleet, so there is
        // no second-device evidence, and this fleet has repeatedly measured device-INVERTED
        // results (q4_K split-K: X2E +3.4%, X1-85 -0.7%, 840 -1.3%, 850 -20%). Widen only
        // after measuring a gqa=6 model elsewhere. GGML_OPENCL_FA_MQN_GQA6=0/1 forces it.
        // NOT static: the value depends on the DEVICE, and a function-local static would
        // freeze whichever device initialised it first for every later context.
        const bool mqn_gqa6 = [&]{
            const char * e = getenv("GGML_OPENCL_FA_MQN_GQA6");
            if (e && e[0]) { return e[0] != '0'; }
            return backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E;
        }();
        // gqa == 12 is qwen4exp (n_head 24, n_head_kv 2, dk=dv=256), whose QSA layers decode over
        // the gathered cells of the sparse path; without this it runs the per-query-head q1
        // kernel. QSA decode op (2048 visible cells), us/run, matched A/B/A/B:
        //   X2-90  587 -> 297 (hs 6; hs 3 318, hs 4 327, hs 2 429; hs 1 aborts the build)
        //   840    951-1030 -> 676-693
        // Both pass the 119 gqa-12 FLASH_ATTN_EXT cases. Default on for those two generations
        // only; the 850 (E17) takes the decomposed path and is not measured here.
        // GGML_OPENCL_FA_MQN_GQA12=0/1 forces it.
        // NOT static: the value depends on the DEVICE.
        const bool mqn_gqa12 = [&]{
            const char * e = getenv("GGML_OPENCL_FA_MQN_GQA12");
            if (e && e[0]) { return e[0] != '0'; }
            return backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E || backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X;
        }();
        static const bool g16_hs = !ggml_cl_env_flag_zero("GGML_OPENCL_FA_G16_HS_DK128");
        if (g16_hs && gqa == 16 && d_head_q == 128 && ggml_opencl_fa_shuffle_ok(backend_ctx)) {
            ggml_opencl_ensure_fa_g16_hs(backend_ctx, d_head_q, d_head_v);
        }
        if (gqa == 4 || gqa == 8 || (gqa == 2 && mqn_gqa2) || (gqa == 16 && mqn_gqa16) ||
            (gqa == 6 && mqn_gqa6) || (gqa == 12 && mqn_gqa12)) {
            // hs/nsg defaults are per-shape measurements on the X2-90; the env
            // knobs exist to re-tune them elsewhere. DK=256 gqa=8 must stay at
            // a 128-thread workgroup - the stock 192-thread g8 kernel is what
            // the X2-90 refuses per-kernel.
            // DK=128 gqa=16 runs head_sub 16, i.e. MQ_GQA=1. head_sub splits one gqa group
            // across that many sub-groups, and every one of them re-reads the whole KV range,
            // so the wide end looks wasteful -- but with only 2 KV heads the grid is otherwise
            // too small to fill the device, and the extra parallelism wins by more than the
            // re-reads cost. It is not close, and it holds at every batch width, so one width
            // serves decode and a speculative verify alike. test-backend-ops perf, X2-90,
            // dk=dv=128 / 2 KV heads / gqa 16, us/run:
            //                    hs 4     hs 8    hs 16
            //   kv  4096, nb 1   574.7    457.1    445.4
            //   kv 16384, nb 1  2539.9   1832.2   1783.9
            //   kv 16384, nb 4  9932.4   7108.8   6881.0
            // End to end, Nemotron-H Q4_0 tg128 after a 16384-token prompt, bracketed on one
            // binary: hs 8 22.852 against hs 16 23.113 / 23.146. muse-glimmer-30B, the only
            // other model of this shape here, agrees at tg64 / depth 16384: hs 4 4.862 and
            // 4.867, hs 8 5.219, hs 16 5.256. On a speculative verify at the same depth the
            // two widths produce byte-identical output at the same acceptance, so the
            // comparison is pure speed: round cost 113.88 / 113.85 ms at hs 8 against
            // 111.50 / 112.18 at hs 16.
            // 🔴 An earlier revision picked 8 here from a server run that set
            // GGML_OPENCL_ADRENO_USE_LARGE_BUFFER. That env appends -qcom-enable-large-buffer
            // to EVERY program. It costs this kernel about 4% at hs 4 and hs 8 but 32-40% at
            // hs 16 -- a cliff at MQ_GQA == 1, not a smooth scaling, and the reason for it is
            // not established -- which is enough to invert the ranking. Do not tune this shape
            // with that env set: it is not the default, and it is only worth paying when an
            // allocation actually exceeds the device cap.
            int hs  = (d_head_q == 512) ? ((gqa == 8) ? 4 : ((gqa == 16) ? 8 : 1))
                    : (d_head_q == 128 && gqa == 16) ? 16
                    : (gqa == 12) ? 6   // MQ_GQA 2; a 12-wide fold (hs 1) aborts the build on the X2-90
                    : ((gqa == 8) ? 2 : 1);
            int nsg = (d_head_q == 256 && gqa == 8) ? 2 : 4;
            static const int hs_env  = []{ const char * e = getenv("GGML_OPENCL_FA_MQN_HS");
                                           return (e && e[0]) ? atoi(e) : 0; }();
            static const int nsg_env = []{ const char * e = getenv("GGML_OPENCL_FA_MQN_NSG");
                                           return (e && e[0]) ? atoi(e) : 0; }();
            if (hs_env  > 0) hs  = hs_env;
            if (nsg_env > 0) nsg = nsg_env;
            // K through the texture cache (image1d_buffer_t) instead of a plain
            // buffer. Measured on the X2-90 (palindromed, non-overlapping):
            // E4B (gqa=4, head_sub=1) +3.5% @d4096 / +3.8% @d8192, but E2B
            // (gqa=8, head_sub=4) -4.5% / -9.3%. The split tracks head_sub: with
            // head_sub > 1 every KV row is re-read by that many workgroups, and
            // the texture path's per-access latency is paid on each re-read
            // instead of being amortised over one streaming pass. So enable it
            // only where one workgroup owns the whole gqa group.
            // Except DK=512 at gqa=2 (the gemma-4-E4B MTP drafter), where it loses even
            // with head_sub 1: test-backend-ops perf, X2-90, 2 KV heads, us/run at kv
            // 4096 / 16384, 200 / 719 with it against 170 / 592 without (upstream's
            // mq decode program: 170 / 597).
            // GGML_OPENCL_FA_MQN_KIMG=0/1 forces it either way.
            static const int mqn_kimg_env = []{
                const char * e = getenv("GGML_OPENCL_FA_MQN_KIMG");
                if (e == NULL || e[0] == 0) return -1;
                return (e[0] != '0') ? 1 : 0;
            }();
            const bool mqn_kimg = (mqn_kimg_env >= 0) ? (mqn_kimg_env == 1)
                                                      : (hs == 1 && !(d_head_q == 512 && gqa == 2));
            if (gqa % hs == 0) {
                ggml_opencl_ensure_fa_mq_narrow(backend_ctx, d_head_q, d_head_v, gqa, hs, nsg, false);
                if (mqn_kimg) {
                    ggml_opencl_ensure_fa_mq_narrow(backend_ctx, d_head_q, d_head_v, gqa, hs, nsg, true);
                }
            }
        }
    }

    // q8_0 KV: the same narrow program built from the q8_0 source, for the shapes whose only q8_0
    // decode route was the per-query-head q1 family (re-reading the cache gqa times): DK=256 at
    // any of these fan-outs (Qwen3.5 gqa 8, Qwen3.8 gqa 6, gemma-4 SWA) and DK=128 at gqa 16
    // (Nemotron-H, muse), and DK=512 (gemma-4 global layers, where q1_vec is the only other q8_0
    // decode kernel). Same head_sub / workgroup table as the f16 program except two head_subs,
    // measured on the X2-90 (q8_0 KV, tg128, bookended):
    //   DK=128 gqa 16: 16 -> 8. Nemotron-3.5 @ d16384 22.44 / 22.49 -> 24.86 (head_sub 4: 22.17);
    //                  the subgroup count moves nothing (nsg 2 / 4 / 8 = 22.53 / 22.44 / 22.01).
    //   DK=512 gqa 8:   4 -> 2. gemma-4-26B @ d16384 / d32768 22.60 / 17.25 -> 24.72 / 19.74 (again
    //                  24.87 / 19.66); head_sub 1 21.75 / 16.74; head_sub 2 on its DK=256 SWA
    //                  layers too 24.28 / 19.47, nsg 2 23.38 / 19.30.
    // GGML_OPENCL_FA_MQN_Q8=0 opts out; GGML_OPENCL_FA_MQN_Q8_HS overrides head_sub.
    static const bool mqn_q8 = !ggml_cl_env_flag_zero("GGML_OPENCL_FA_MQN_Q8");
    if (mqn_q8 && n_q == 1 && is_q8_0 && d_head_q == d_head_v && n_head_kv > 0 &&
        (d_head_q == 512 || d_head_q == 256 || (d_head_q == 128 && n_head / n_head_kv == 16))) {
        const int gqa = n_head / n_head_kv;
        if (n_head % n_head_kv == 0 && (gqa == 2 || gqa == 4 || gqa == 6 || gqa == 8 || gqa == 16)) {
            int hs  = (d_head_q == 512) ? ((gqa == 8) ? 2 : ((gqa == 16) ? 8 : 1))
                    : (d_head_q == 128 && gqa == 16) ? 8 : ((gqa == 8) ? 2 : 1);
            int nsg = (d_head_q == 256 && gqa == 8) ? 2 : 4;
            static const int q8_hs_env = []{ const char * e = getenv("GGML_OPENCL_FA_MQN_Q8_HS");
                                             return (e && e[0]) ? atoi(e) : 0; }();
            if (q8_hs_env > 0) hs = q8_hs_env;
            if (gqa % hs == 0) {
                ggml_opencl_ensure_fa_mq_narrow_q8(backend_ctx, d_head_q, d_head_v, gqa, hs, nsg);
            }
        }
    }

    const std::pair<int, int> dk_dv = {d_head_q, d_head_v};
    // DK=512 has q1_vec only (ggml_opencl_ensure_fa_q8_vec_512), no q1.
    const bool use_native_q8_0_q1 = is_q8_0 && n_q == 1 &&
                                    (backend_ctx->fa.f32_q8_0_q1.count(dk_dv) > 0 ||
                                     backend_ctx->fa.f32_q8_0_q1_vec.count(dk_dv) > 0);
    // Native q8_0 prefill — reads q8_0 directly, wg_size = cfg->bm.
    const bool use_native_q8_0 = is_q8_0 && n_q > 1 &&
                                 backend_ctx->fa.f32_q8_0.count(dk_dv) > 0;
    const bool use_native_q4_0_q1 = is_q4_0 && n_q == 1 &&
                                    backend_ctx->fa.f32_q4_0_q1.count(dk_dv) > 0;
    const bool use_native_q4_0    = is_q4_0 && n_q > 1 &&
                                    backend_ctx->fa.f32_q4_0.count(dk_dv) > 0;
    const int block_m = n_q > 1
        ? (is_mixed ? backend_ctx->fa.f32_f16_bm.at(dk_dv) : backend_ctx->fa.bm.at(dk_dv))
        : 0;
    // block_n (BM-tile KV width) is only consumed by the n_q>1 prefill/prepass
    // path; its map (f32_f16_bn / bn) is populated by ggml_opencl_ensure_fa_pre_
    // kernels, which is intentionally NOT called for DK=512 decode (n_q==1) —
    // the DK=512 prepass OOMs the Adreno compiler. Guard on n_q>1 so decode does
    // not throw std::out_of_range on the missing key (was crashing 0xC0000409 on
    // Gemma-4 global layers). For n_q==1 decode block_n is unused.
    const int block_n = (n_q > 1)
        ? (is_mixed ? backend_ctx->fa.f32_f16_bn.at(dk_dv)
                    : backend_ctx->fa.bn.at(dk_dv))
        : 0;
    // Pick split variant only when n_kv crosses the per-(dk,dv) threshold.
    // The N_SPLIT>1 prefill tile reduces DK partials via subgroup shuffle (64-wide
    // on Adreno); on Intel the baseline is the non-split BM tile (per-query-row,
    // one thread walks all n_kv serially -> the prefill analog of the decode-q1
    // serialization). EXPERIMENT (GGML_OPENCL_FA_PREFILL_SPLIT=1): route Intel to
    // the split tile too. The N_SPLIT lanes for a query are adjacent (split_idx =
    // tid % N_SPLIT) and the shuffle_xor reduction is subgroup-relative, so with
    // FA_SG=32 pinned the DK=128/N_SPLIT=2 reduction stays within one 32-wide
    // subgroup -> correct. Mirrors the c8 decode transfer (Adreno-gated cooperative
    // kernel + 32-wide pin). Default OFF pending A/B + correctness on Intel.
    // Intel prefill FA: DEFAULT-ON N_SPLIT tile for DK=128 (opt-out GGML_OPENCL_FA_PREFILL_SPLIT=0).
    // The Intel baseline was the non-split BM tile: one thread per query row walking
    // all n_kv serially (the prefill analog of the decode-q1 serialization). The
    // N_SPLIT=2 split tile cooperates 2 lanes/query on the DK dot via subgroup
    // shuffle_xor — the 2 lanes are adjacent (split_idx = tid % N_SPLIT) and, with
    // FA_SG=32 pinned, stay within one 32-wide subgroup, so the reduction is correct
    // (test-backend-ops: hsk=128 matches the split-off 2565/2565 fail-set exactly).
    // e2e (Qwen3-4B-Q4_K_M, dell-x64-hq Xe-LP, 2026-07-05): pp512 46->70 (+52%),
    // pp512@d8192 4.4->28.6 (+6.5x, now 1.8x AHEAD of SYCL's 15.9). n_split>2 is a
    // wash (68/68.6/68.9 short). DK=256 EXCLUDED: its N_SPLIT=16 config miscomputes
    // on the 32-wide subgroup (84 hsk=256 FAILs), so it keeps the non-split BM tile.
    static const char * intel_psplit_env = getenv("GGML_OPENCL_FA_PREFILL_SPLIT");
    const bool intel_psplit_on = (intel_psplit_env == NULL || intel_psplit_env[0] != '0') &&
                                 d_head_q == 128 && d_head_v == 128;
    const bool use_split_kernel = (n_q > 1 && is_mixed &&
        (backend_ctx->gpu_family != INTEL || intel_psplit_on) &&
        backend_ctx->fa.f32_f16_split.count(dk_dv) > 0 &&
        n_kv >= backend_ctx->fa.f32_f16_split_nkv_threshold.at(dk_dv));
    // Split prefill reduces DK partials via subgroup shuffle (64-wide on Adreno);
    // on Intel use the non-split native tile (per-query-row, sg-width-agnostic).
    const bool use_split_q8_0 = (use_native_q8_0 && backend_ctx->gpu_family != INTEL &&
        backend_ctx->fa.f32_q8_0_split.count(dk_dv) > 0 &&
        n_kv >= backend_ctx->fa.f32_q8_0_split_nkv_threshold.at(dk_dv));
    const bool use_split_q4_0 = (use_native_q4_0 && backend_ctx->gpu_family != INTEL &&
        backend_ctx->fa.f32_q4_0_split.count(dk_dv) > 0 &&
        n_kv >= backend_ctx->fa.f32_q4_0_split_nkv_threshold.at(dk_dv));
    const int wg_size_fa = (n_q > 1 && is_mixed)
        ? (use_split_kernel
            ? backend_ctx->fa.f32_f16_split_wg_size.at(dk_dv)
            : backend_ctx->fa.f32_f16_wg_size.at(dk_dv))
        : block_m;
    // BM tile + flash-decoding KV split. The per-row flash-decoding route this
    // band uses by default gives it KV-position parallelism but re-reads K/V
    // once per query row, so its cost is linear in n_q; the tile shares one K/V
    // LDS tile across BLOCK_M rows but has no KV parallelism. This variant is
    // both: the tile, with the KV range split across work-groups and reduced by
    // flash_attn_f32_merge. When on it takes the band from flash-decoding, which
    // is what makes the three routes A/B-able on one binary.
    //
    // 🔴 MEASURED, DOES NOT PAY -- kept opt-in for a future revisit at other
    // head dims, not because it won here. X2-90, Qwen3-30B-A3B-Q4_0, pp<n_q>:
    // against the BM=64 tile it is a fairly flat +6..8%, but nearly all of that
    // is recovered by narrowing the tile instead (see the dk=128 entry in
    // fa_tune.h), and against the NARROW tile it is +0..5% with overlapping
    // error bars -- i.e. inside noise. At small n_q it is far behind
    // flash-decoding (n_q=2 d2048 12.63 vs 18.20) because the binding cost
    // there is idle query lanes, not KV serialisation: a BM=64 tile running 2
    // query rows wastes 62 of 64 lanes, and splitting the KV range does not
    // give any of them work. Fix the tile shape first; KV-splitting it is
    // second-order.
    static const bool fa_tile_ksplit_on = ggml_cl_env_flag("GGML_OPENCL_FA_TILE_KSPLIT");
    const bool have_tile_ksplit = fa_tile_ksplit_on &&
                                  backend_ctx->fa.f32_f16_ksplit.count(dk_dv) > 0 &&
                                  backend_ctx->fa.f32_merge.count(dk_dv) > 0;
    const bool use_tile_ksplit = have_tile_ksplit && is_mixed && n_q > 1 &&
                                 use_split_kernel && n_kv >= FD_MIN_N_KV;

    ggml_tensor_extra_cl * extra_q = (ggml_tensor_extra_cl *)q->extra;
    ggml_tensor_extra_cl * extra_o = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl * extra_mask = mask ? (ggml_tensor_extra_cl *)mask->extra : NULL;
    ggml_tensor_extra_cl * extra_sinks = sinks ? (ggml_tensor_extra_cl *)sinks->extra : NULL;

    // SoA q8_0/q4_0 K/V: data_device aliases the `q` subbuffer; reconstruct
    // AoS into a temp buffer below. AoS tensors use extra_k/v->data_device.
    const bool k_soa = ggml_cl_is_q8_0_soa(k) || ggml_cl_is_q4_0_soa(k);
    const bool v_soa = ggml_cl_is_q8_0_soa(v) || ggml_cl_is_q4_0_soa(v);
    ggml_tensor_extra_cl * extra_k = k_soa ? nullptr : (ggml_tensor_extra_cl *)k->extra;
    ggml_tensor_extra_cl * extra_v = v_soa ? nullptr : (ggml_tensor_extra_cl *)v->extra;

    cl_ulong offset_q = extra_q->offset + q->view_offs;
    cl_ulong offset_k = k_soa ? 0 : extra_k->offset + k->view_offs;
    cl_ulong offset_v = v_soa ? 0 : extra_v->offset + v->view_offs;
    cl_ulong offset_o = extra_o->offset + dst->view_offs;
    cl_mem   mask_buffer = extra_mask ? extra_mask->data_device : NULL;
    cl_ulong offset_mask = extra_mask ? extra_mask->offset + mask->view_offs : 0;
    cl_mem   sinks_buffer = extra_sinks ? extra_sinks->data_device : NULL;
    cl_ulong offset_sinks = extra_sinks ? extra_sinks->offset + sinks->view_offs : 0;

    const cl_ulong q_nb1 = q->nb[1];
    const cl_ulong q_nb2 = q->nb[2];
    const cl_ulong q_nb3 = q->nb[3];

    cl_ulong k_nb1 = k->nb[1];
    cl_ulong k_nb2 = k->nb[2];
    cl_ulong k_nb3 = k->nb[3];

    cl_ulong v_nb1 = v->nb[1];
    cl_ulong v_nb2 = v->nb[2];
    cl_ulong v_nb3 = v->nb[3];

    const cl_ulong o_nb1 = dst->nb[1];
    const cl_ulong o_nb2 = dst->nb[2];
    const cl_ulong o_nb3 = dst->nb[3];

    const cl_ulong mask_nb1 = mask ? mask->nb[1] : 0;
    const cl_ulong mask_nb2 = mask ? mask->nb[2] : 0;
    const cl_ulong mask_nb3 = mask ? mask->nb[3] : 0;
    const int mask_ne2 = mask ? mask->ne[2] : 0;
    const int mask_ne3 = mask ? mask->ne[3] : 0;

    // lmem prefill tile, it reads K and V 16 bytes at a time as floats
    const bool use_tile_lmem = n_q > 1 && is_mixed && backend_ctx->fa.f32_f16_lmem.count(dk_dv) > 0 &&
        (offset_k | offset_v | k_nb1 | k_nb2 | k_nb3 | v_nb1 | v_nb2 | v_nb3) % 4 == 0;

    float scale;
    float max_bias;
    float logit_softcap;

    const float * params = (const float *)dst->op_params;
    scale         = params[0];
    max_bias      = params[1];
    logit_softcap = params[2];

    bool use_q1_vec = false;
    bool use_q1_lmem = false;
    bool use_q1_vec_mq = false;
    bool use_local_tile = false;
    // KV-head-coalesced gate: gqa_ratio == compile-time MQ_GQA
    // restricts to DK=DV=256 for now due to local memory size
    const int gqa_ratio_dispatch = n_head_kv > 0 ? (n_head / n_head_kv) : 0;
    if (n_q == 1) {
        if (use_native_q8_0_q1) {
            // q8_0 vec kernel (DV-split + per-lane dp4a K dot, like the q4_0 vec
            // path). Default-on for DV>=256 where the legacy q1 o_acc spills to
            // DDR. Opt-out GGML_OPENCL_FA_Q8_VEC=0 forces legacy q1 (A/B / safety).
            const char * q8vec_env = getenv("GGML_OPENCL_FA_Q8_VEC");
            const bool   q8vec_off = (q8vec_env != NULL) && (q8vec_env[0] == '0');
            if ((!q8vec_off || backend_ctx->fa.f32_q8_0_q1.count(dk_dv) == 0) && d_head_v >= 256 &&
                backend_ctx->fa.f32_q8_0_q1_vec.count(dk_dv) > 0) {
                kernel = backend_ctx->fa.f32_q8_0_q1_vec.at(dk_dv);
                use_q1_vec = true;
            } else {
                kernel = backend_ctx->fa.f32_q8_0_q1.at(dk_dv);
            }
        } else if (use_native_q4_0_q1) {
            // q4_0 vec kernel uses per-lane dp4a (cl_khr_integer_dot_product)
            // and DV-split across subgroups. The earlier "-10/-11% on
            // Qwen3.6-A3B MXFP4 / q4_0 KV" caveat was stale: re-measured
            // 2026-05-23 on X1-85 across four DV=256 targets (gemma-3-4b,
            // gemma-2-2b, Qwen3.5-9B, Qwen3.6-A3B MXFP4) the vec kernel
            // wins +25 to +71% end-to-end vs legacy q1; Qwen3.6-A3B at
            // per-FA-call profile is 3.6× faster (11.0 → 3.04 ms/call).
            // Default-on for DV>=256. Opt-out via GGML_OPENCL_FA_Q4_VEC=0
            // for diagnosis if a regression surfaces on an untested shape.
            const char * q4vec_env = getenv("GGML_OPENCL_FA_Q4_VEC");
            const bool   q4vec_off = (q4vec_env != NULL) && (q4vec_env[0] == '0');
            if (!q4vec_off && d_head_v >= 256 &&
                backend_ctx->fa.f32_q4_0_q1_vec.count(dk_dv) > 0) {
                kernel = backend_ctx->fa.f32_q4_0_q1_vec.at(dk_dv);
                use_q1_vec = true;
            } else {
                kernel = backend_ctx->fa.f32_q4_0_q1.at(dk_dv);
            }
        } else if (is_mixed) {
            // DV-split decode kernel (mirrors Metal vec FA) wins at large DV
            // where the standard q1 spills o_acc to DDR. Gate originally at
            // DV >= 256 (Qwen3.6 / Gemma-4), later lowered to DV >= 128
            // to cover Qwen3-30B-A3B (DK=DV=128 GQA 8:1). CUDA & Metal pick
            // the vec-style kernel for DK=128 with multi-Q-per-CTA, so this
            // is the expected portable shape. Fall back if the kernel
            // didn't compile (no-extension driver).
            // NOTE: single-WG MQ (q1_vec_mq) is registered but not dispatched.
            // At Gemma-3-1B / DK=DV=256 with WG=256 (4 subgroups, the max
            // viable on Adreno X2 for this kernel), it benches at ~60 t/s
            // vs legacy q1_vec at ~72 t/s — a regression — so there's no
            // reason to fire it over legacy at short context. The MQ win
            // comes from the FD-split path below (q1_vec_mq_split), which
            // pairs MQ coalescing with n_kv splitting across WGs for
            // occupancy. Left registered so the source is available for
            // future experimentation.
            // Gate the vec path. The default was lowered from DV >= 256 to
            // DV >= 128 after a 5-model regression sweep (Qwen3-30B-A3B,
            // Qwen3-8B Q8, Qwen3-4B Q4, Llama-3-8B Q4, Qwen2.5-7B Q4_K_M) showed
            // no regression and small wins (+0.3 to +3.2% tg128@d=8k fa=1 f16).
            // GGML_OPENCL_FA_F16_VEC_DK128=0 forces legacy q1 (opt-out for
            // diagnosis if a regression surfaces on an untested shape).
            // Opt-in: alternative local-tile decode kernel (DK=DV=128 only).
            // GGML_OPENCL_FA_LOCAL_TILE=1 routes to flash_attn_f32_f16_q1_local_tile
            // when registered; suppresses both vec and MQ FD-split paths.
            static const char * lt_env = getenv("GGML_OPENCL_FA_LOCAL_TILE");
            static const bool   lt_on  = (lt_env != NULL) && (lt_env[0] != '0');
            if (lt_on && d_head_q == 128 && d_head_v == 128 &&
                backend_ctx->fa.f32_f16_q1_local_tile.count(dk_dv) > 0) {
                kernel = backend_ctx->fa.f32_f16_q1_local_tile.at(dk_dv);
                use_local_tile = true;
            } else {
                static const char * f16_vec_dk128_env = getenv("GGML_OPENCL_FA_F16_VEC_DK128");
                static const bool   f16_vec_dk128_off = (f16_vec_dk128_env != NULL) && (f16_vec_dk128_env[0] == '0');
                const int dv_gate = f16_vec_dk128_off ? 256 : 128;
                // head 96: q1 is faster than q1_vec only on A6X
                const bool vec_dk96 = d_head_v == 96 && backend_ctx->adreno_gen != ADRENO_GPU_GEN::A6X;
                if (backend_ctx->fa.f32_f16_q1_lmem.count(dk_dv) > 0) {
                    // same launch shape as q1_vec
                    kernel = backend_ctx->fa.f32_f16_q1_lmem.at(dk_dv);
                    use_q1_vec = use_q1_lmem = true;
                } else if ((d_head_v >= dv_gate || vec_dk96) &&
                    backend_ctx->fa.f32_f16_q1_vec.count(dk_dv) > 0) {
                    kernel = backend_ctx->fa.f32_f16_q1_vec.at(dk_dv);
                    use_q1_vec = true;
                } else {
                    kernel = backend_ctx->fa.f32_f16_q1.at(dk_dv);
                }
            }
        } else if (is_f16) {
            kernel = backend_ctx->fa.f16_q1.at(dk_dv);
        } else {
            kernel = backend_ctx->fa.f32_q1.at(dk_dv);
        }
    } else {
        if (use_native_q8_0) {
            kernel = use_split_q8_0
                ? backend_ctx->fa.f32_q8_0_split.at(dk_dv)
                : backend_ctx->fa.f32_q8_0.at(dk_dv);
        } else if (use_native_q4_0) {
            kernel = use_split_q4_0
                ? backend_ctx->fa.f32_q4_0_split.at(dk_dv)
                : backend_ctx->fa.f32_q4_0.at(dk_dv);
        } else if (is_mixed) {
            if (use_tile_ksplit) {
                kernel = backend_ctx->fa.f32_f16_ksplit.at(dk_dv);
            } else if (use_tile_lmem) {
                kernel = backend_ctx->fa.f32_f16_lmem.at(dk_dv);
            } else if (use_split_kernel) {
                // DK=512 prefill: opt-in texture-cache K reads (image1d_buffer_t).
                static const char * pkimg_env = getenv("GGML_OPENCL_FA_PREFILL_K_IMG");
                const bool pkimg_on = (pkimg_env != NULL) && (pkimg_env[0] != '0');
                if (d_head_q == 512 && pkimg_on &&
                    backend_ctx->fa.f32_f16_split_k_img.count(dk_dv) > 0) {
                    kernel = backend_ctx->fa.f32_f16_split_k_img.at(dk_dv);
                    use_prefill_k_img = true;
                } else {
                    kernel = backend_ctx->fa.f32_f16_split.at(dk_dv);
                }
            } else {
                kernel = backend_ctx->fa.f32_f16.at(dk_dv);
            }
        } else if (is_f16) {
            kernel = backend_ctx->fa.f16.at(dk_dv);
        } else {
            kernel = backend_ctx->fa.f32.at(dk_dv);
        }
    }

    // Intel reference path: the vec/MQ/local-tile decode variants are tuned for
    // a 64-wide Adreno subgroup and miscompute on Intel's narrower (32) subgroup.
    // Route decode to the basic q1 kernel, which is parameterized on FA_SG and
    // pins the subgroup width via REQD_FA_SG. The MQ FD-split path is disabled on
    // Intel below; prefill uses the non-split BM tile (per-lane, sg-agnostic).
    if (backend_ctx->gpu_family == INTEL && n_q == 1) {
        use_q1_vec = use_q1_vec_mq = use_local_tile = false;
        if (is_mixed && backend_ctx->fa.f32_f16_q1.count(dk_dv))      { kernel = backend_ctx->fa.f32_f16_q1.at(dk_dv); }
        else if (is_f16 && backend_ctx->fa.f16_q1.count(dk_dv))       { kernel = backend_ctx->fa.f16_q1.at(dk_dv); }
        else if (is_q8_0 && backend_ctx->fa.f32_q8_0_q1.count(dk_dv)) { kernel = backend_ctx->fa.f32_q8_0_q1.at(dk_dv); }
        else if (is_q4_0 && backend_ctx->fa.f32_q4_0_q1.count(dk_dv)) { kernel = backend_ctx->fa.f32_q4_0_q1.at(dk_dv); }
        else if (backend_ctx->fa.f32_q1.count(dk_dv))                 { kernel = backend_ctx->fa.f32_q1.at(dk_dv); }
    }
    GGML_ASSERT(kernel != NULL);

    ggml_cl_flash_attn_temp_buffer temp_k;
    ggml_cl_flash_attn_temp_buffer temp_v;
    ggml_cl_flash_attn_temp_buffer temp_k_pad;
    ggml_cl_flash_attn_temp_buffer temp_v_pad;
    ggml_cl_flash_attn_temp_buffer temp_mask_pad;
    ggml_cl_flash_attn_temp_buffer temp_blk;
    const ggml_type kv_target_type = is_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32;

    cl_mem k_data_device = k_soa ? NULL : extra_k->data_device;
    cl_mem v_data_device = v_soa ? NULL : extra_v->data_device;

    // SoA q8_0/q4_0 -> reconstruct AoS for downstream kernels that expect
    // tight records (no-op when k/v is already AoS).
    ggml_cl_flash_attn_temp_buffer temp_k_aos;
    ggml_cl_flash_attn_temp_buffer temp_v_aos;
    ggml_cl_flash_attn_reconstruct_aos(backend_ctx, k, temp_k_aos,
                                       k_data_device, offset_k, k_nb1, k_nb2, k_nb3);
    ggml_cl_flash_attn_reconstruct_aos(backend_ctx, v, temp_v_aos,
                                       v_data_device, offset_v, v_nb1, v_nb2, v_nb3);

    // currently FA kernels support KV cache with f16, f32, q4_0 and q8_0.
    // there two cases that these kernels cannot cover,
    //   1. KV cache types are q4_0 or q8_0, but the FA kernels fail to compile
    //   2. KV cache types not currently supported by an FA kernel, e.g., q4_1
    // these two cases are supported here by dequantizing to f32/f16 and this
    // causes performance degradation.
    // For q4_0 or q8_0 cases that fail kernel compilation, dequant happens in GPU;
    // for types that do not have FA kernels, dequant happens on host.
    if (!use_native_q8_0_q1 && !use_native_q8_0 &&
        !use_native_q4_0_q1 && !use_native_q4_0) {
        // for q4_0, q8_0 FA kernels that fail to compile
        bool k_done = false;
        bool v_done = false;
        if (k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_Q4_0) {
            k_done = ggml_cl_flash_attn_dequant_kv_gpu(
                backend_ctx, k, kv_target_type, k_data_device, offset_k, k_nb1, k_nb2, k_nb3,
                temp_k, k_data_device, offset_k, k_nb1, k_nb2, k_nb3);
        }
        if (v->type == GGML_TYPE_Q8_0 || v->type == GGML_TYPE_Q4_0) {
            v_done = ggml_cl_flash_attn_dequant_kv_gpu(
                backend_ctx, v, kv_target_type, v_data_device, offset_v, v_nb1, v_nb2, v_nb3,
                temp_v, v_data_device, offset_v, v_nb1, v_nb2, v_nb3);
        }
        if (!k_done) {
            ggml_cl_flash_attn_prepare_quantized_tensor(
                backend_ctx, k, kv_target_type, temp_k, k_data_device, offset_k, k_nb1, k_nb2, k_nb3);
        }
        if (!v_done) {
            ggml_cl_flash_attn_prepare_quantized_tensor(
                backend_ctx, v, kv_target_type, temp_v, v_data_device, offset_v, v_nb1, v_nb2, v_nb3);
        }
        // Asymmetric KV on the F32 fallback path: convert the F16 side to F32
        // too. (Symmetric F16 / mixed paths handle F16 directly.)
        if (kv_target_type == GGML_TYPE_F32 && !is_mixed && !is_f16) {
            ggml_cl_flash_attn_convert_f16_to_f32(backend_ctx, k, temp_k, k_data_device, offset_k, k_nb1, k_nb2, k_nb3);
            ggml_cl_flash_attn_convert_f16_to_f32(backend_ctx, v, temp_v, v_data_device, offset_v, v_nb1, v_nb2, v_nb3);
        }
    }

    cl_mem k_pad_buffer = NULL;
    cl_mem v_pad_buffer = NULL;
    cl_mem mask_pad_buffer = NULL;
    cl_mem blk_buffer = NULL;
    cl_ulong mask_pad_nb1 = 0;
    cl_ulong mask_pad_nb2 = 0;
    cl_ulong mask_pad_nb3 = 0;

    // Flash-Decoding K-split decision. Resolved here, before the prefill
    // prepass, because KV-pad and blk prepass are pure overhead when FD fires.
    // Do not infer causality from tensor shapes: a NULL mask means full
    // (bidirectional) attention, e.g. ViT encoders, where n_q == n_kv as well.
    // Causal attention in llama.cpp always comes with an explicit KQ mask.
    // Inferring is_causal here corrupted mmproj output on OpenCL (see #23800).
    const int is_causal = 0;
    // Multi-query flash-decoding admission.
    //
    // The head-dim cap used to be 64, which dates from the commit that
    // introduced flash-decoding and carries no measurement. What it decided is
    // that 2 <= n_q < 64 at dk=128 stayed on the fused tile, and the tile has
    // no KV-position parallelism: its grid is ceil(n_q/BLOCK_M) *
    // (BLOCK_M*N_SPLIT), and N_SPLIT splits the DK reduction, not the KV loop,
    // so at n_q=2 a single query block walks the whole cache. Measured on the
    // X2-90 with Qwen3-30B-A3B (dk=dv=128, f16 KV), that is ~1.6 GB/s of
    // effective KV read against ~131 GB/s of bandwidth. The band is exactly
    // speculative/MTP verify and -np 2..8 multi-slot serving.
    //
    // The split kernel already serves n_q > 1 -- one work-group per (q_idx,
    // split) pair, gid(2) packing q_idx*n_splits + split_idx, partials and
    // merge both sized by n_q -- and its per-work-group footprint does not
    // depend on n_q, so dk=128 multi-query costs per work-group exactly what
    // dk=128 decode already pays on the same kernel.
    //
    // llama-bench pp<n_q>, X2-90, Qwen3-30B-A3B-Q4_0, t/s, tile -> FD, two
    // reversed passes, with tg32 carried as a null control (flat within 1%):
    //
    //          n_q=2          n_q=3          n_q=4     | n_q=5   n_q=8
    //   d2048  11.74 -> 18.20 16.86 -> 22.71 21.81 -> 23.56 | -7.0%  -28.1%
    //   d4096   6.66 -> 12.89  9.79 -> 13.66 12.78 -> 14.22 | -7.4%  -33.9%
    //
    // i.e. +55/+93% at n_q=2 falling to +8/+11% at n_q=4, and a loss from 5 up
    // -- FD is linear in n_q, the tile is not. Hence FD_MAX_N_Q_MULTI_WIDE = 4.
    //
    // The n_kv floor stays at the shipped FD_MIN_N_KV. Lowering it to 32 adds
    // +33.7% at d1024 n_q=2 but costs -15.7% at d0 n_q=2 and -19.9% at d0
    // n_q=4, so it is a knob, not a default, until it has a depth-aware form
    // and more than one model behind it. The floor is read only for n_q > 1, so
    // n_q == 1 decode routing is untouched by it either way.
    static const int fd_max_dk_multi = []{
        const char * e = getenv("GGML_OPENCL_FA_MULTIQ_DK");
        return (e && e[0]) ? atoi(e) : FD_MAX_DK_MULTI;
    }();
    static const int fd_max_n_q_env = []{
        const char * e = getenv("GGML_OPENCL_FA_MULTIQ_NQ");
        return (e && e[0]) ? atoi(e) : 0;
    }();
    static const int fd_multiq_min_n_kv = []{
        const char * e = getenv("GGML_OPENCL_FA_MULTIQ_MIN_N_KV");
        return (e && e[0]) ? atoi(e) : FD_MIN_N_KV;
    }();
    int fd_max_n_q = 1;
    if (d_head_q <= fd_max_dk_multi) {
        fd_max_n_q = (d_head_q <= FD_MAX_DK_MULTI_NARROW)
                       ? FD_MAX_N_Q_MULTI : FD_MAX_N_Q_MULTI_WIDE;
        if (fd_max_n_q_env > 0) {
            fd_max_n_q = fd_max_n_q_env;
        }
    }
    // The tile KV-split serves the same n_q > 1 band from the other direction.
    // When it is available for this shape, hand it the band outright rather than
    // letting both claim it -- otherwise the flash-decoding gate wins by order
    // and the tile variant would only ever be measured above its cap.
    if (have_tile_ksplit && is_mixed && use_split_kernel) {
        fd_max_n_q = 1;
    }
    const int fd_split_min_kv = (n_q > 1) ? fd_multiq_min_n_kv : FD_MIN_N_KV;
    cl_kernel fd_k_split = NULL;
    bool use_fd_mq = false;
    bool use_ppb   = false;  // position-parallel block-softmax kernel (finer split)
    bool fd_g8hs   = false;  // dk=128 GQA8 head-split route (takes FD_MQ_KV_PER_SPLIT_G8HS)
    size_t fd_mq_wg = 256;  // MQ_GQA=4 kernel: Q1_WG_SIZE(64) * MQ_NSG_SPLIT(4)
    int    fd_head_sub = 1; // workgroups per gqa group (FA_HEAD_SUB in the kernel)
    bool use_fa_k_img = false;  // K bound as image1d_buffer_t instead of (buf, offset)
    // MQ flash-decoding gate. Bypasses FD_MAX_DK because the MQ split kernel
    // uses NSG subgroups × 64 lanes, so o_acc is DV-split — no spill at DK=DV=256.
    // - gqa_ratio == 4 + DK=DV=256: Gemma-3 family, MQ_GQA=4 kernel.
    // - gqa_ratio == 8 + DK=DV=128: Qwen3-30B-A3B / Qwen3-4B class, MQ_GQA=8
    //   kernel (compiled alongside via a second program). Mirrors Metal's
    //   per-NQPSG template dispatch.
    {
        const char * mq_env = getenv("GGML_OPENCL_FA_MQ");
        const bool mq_enabled = (mq_env == NULL) ? true : (mq_env[0] != '0');
        const bool mq_kv_ok   = is_mixed || is_q8_0 || is_q4_0;

        const char * lmq_env = getenv("GGML_OPENCL_FA_LOCAL_MQ_SPLIT");
        const bool   lmq_on  = (lmq_env != NULL) && (lmq_env[0] != '0');

        // Upper n_q for the MQ (KV-sharing) routes. The MQ split kernel has
        // always handled n_q > 1 -- it offsets Q by q_idx*q_nb1, the mask by
        // q_idx*mask_nb1, and indexes its partial record by q_idx, with the
        // grid packing q_idx*n_splits + split_idx -- and the gqa==8 f16
        // branches below carry no n_q==1 gate. Only this constant kept the
        // whole band on the per-query-row routes, and it had no measurement
        // behind it.
        //
        // It matters because the MQ kernels fold the gqa group into one
        // work-group: K/V is read once per (query row, KV head) instead of
        // once per (query row, query head), i.e. 8x less KV traffic at gqa=8.
        // Every other backend does this for the same band -- CUDA folds heads
        // into the tile's columns (ncols2), Vulkan sets N = gqa_ratio when
        // N <= 8, Metal routes ne01 < 20 to its head-folding vec path.
        //
        // X2-90, Qwen3-30B-A3B-Q4_0 (dk=dv=128, gqa=8, f16 KV), llama-bench
        // pp<n_q>, per-row route -> MQ route, each arm bracketed by an off arm
        // either side (18.44 / 18.15 around 37.36):
        //
        //           n_q=2            n_q=3            n_q=4
        //   d2048   18.28 -> 37.39   22.43 -> 45.21   23.50 -> 50.98
        //   d4096   12.82 -> 28.73   13.44 -> 34.43   14.20 -> 37.96
        //
        // i.e. +105/+102/+117% at d2048 and +124/+156/+167% at d4096. In
        // decode-step units that takes a 4-token batch from 6.60 to 2.99, so
        // batching finally costs less than running the tokens through decode
        // one at a time (the break-even is V(k) < k) -- it did not, at any k
        // below ~8, before this.
        //
        // Scope: eight MQ branches lack the n_q==1 gate. Two are nested under a
        // parent that has it, so they cannot fire; every one of the remaining
        // six requires d_head_q == d_head_v == 128. Four are is_mixed with
        // gqa_ratio_dispatch == 8 -- the measured shape -- but two are q4_0-KV
        // branches (gqa 8 opt-in, gqa 4 default). Quant KV at dk=128 is neither
        // measured here nor covered by test-backend-ops, whose FA sweep only
        // builds quantized KV at hsk 64/72, so the multi-query widening is
        // restricted to is_mixed and quant-KV decode keeps n_q == 1 exactly as
        // before. Lift that when there is a measurement behind it.
        //
        // Confirmed by two null controls that must not move and do not:
        // Qwen3-4B (dk=128 but gqa=4) and gpt-oss-20b (gqa=8 but dk=64) are
        // flat within noise on the same sweep.
        // ⚠️ Only Qwen3-30B-A3B actually exercises the changed path so far.
        static const char * vec_nq_env = getenv("GGML_OPENCL_FA_VEC_NQ");
        static const int N_MAX_VEC_NQ  = (vec_nq_env != NULL && vec_nq_env[0] != '\0')
                                           ? atoi(vec_nq_env) : 8;

        const bool nq_in_vec_range = (n_q == 1) ||
                                     (is_mixed && n_q >= 1 && n_q <= N_MAX_VEC_NQ);
        const bool nq1_only        = (n_q == 1);
        // Cluster-parallel decode (c8): default derived at init into
        // fa_c8_default_on (gen_level >= X1: X1E/A8X/X2E and newer; see the
        // context-struct comment) for the f16 DK=128 MQ paths. X1E: stock
        // kernels compile unspilled at C=8/16 (hp-hamoa clean-build
        // re-validation, +17-56% f16 GQA4, +72/+128% quant-KV, 2026-07-04/05).
        // X2E: requires the WIDE cluster widths (GQA4 16 / g8 32 —
        // fa_c8_cluster, consumed in ensure_fa) that keep per-lane o_acc at
        // 128B; re-measured 2026-07-07 at those widths: f16 g8 +84% (Qwen3-30B
        // 9.0->16.6 @d8k), f16 GQA4 +50-93% (Mistral/Qwen3-4B, new @16k
        // records), quant-KV +45/+62%, TBO FLASH_ATTN_EXT 0 FAIL. (At the
        // original widths X2's compiler spills 868/916B private and c8 LOSES —
        // that spilled config shipped default-on 07-05..07-07 and caused a
        // customer-visible fa1-at-depth regression.) A8X (840): hphq 2026-07-09
        // c8 +296..563% tg @d4096/d8192, coherent; its width preference is
        // KV-type-dependent (f16 wants 32, quant 16 — see fa_c8_cluster in
        // ensure_fa).
        // GGML_OPENCL_FA_C8 overrides both ways (0 = off, non-0 = on — the
        // explicit-on also enables the opt-in q4_0 DK=64 path, which stays
        // default-off: measured -6..-10% on gpt-oss). Gens below X1 and Intel
        // stay default-off pending validation.
        static const int c8_env_state = []{
            const char * e = getenv("GGML_OPENCL_FA_C8");
            if (e == NULL || e[0] == '\0') return -1;
            return (e[0] != '0') ? 1 : 0;
        }();
        const bool c8_default_on = backend_ctx->fa_c8_default_on;
        const bool c8_f16_on = (c8_env_state >= 0) ? (c8_env_state == 1) : c8_default_on;
        // Quant-KV (q4_0/q8_0) GQA4 c8: default-on X2E + X1E (X2E re-measured
        // at C=16 2026-07-07: q4-KV +45/+62% @d8k/16k Mistral; X1-85 validated
        // by hp-hamoa 2026-07-05: q8-KV +128% (9.19 @d16k), q4-KV +72%, clean
        // TBO + coherence). NOTE the per-gen quant preference differs: X2 is
        // BW-bound (q4_0 fastest), X1 is dequant-ALU-bound (q8_0 fastest).
        const bool c8_quant_on = (c8_env_state >= 0) ? (c8_env_state == 1) : c8_default_on;
        // dk=64 gqa8 served by an MQ_GQA=4 kernel across two workgroups per KV
        // head: private_mem 576 -> 368 B/WI and twice the grid. Default on;
        // opt-out GGML_OPENCL_FA_HEAD_SUB=0.
        static const bool head_sub_on = []{
            const char * e = getenv("GGML_OPENCL_FA_HEAD_SUB");
            return !(e && e[0] == '0');
        }();
        // Minimum n_kv for the MQ (KV-sharing) decode routes. FD_MIN_N_KV is
        // tuned for the flash-decoding split, but the MQ kernels also buy a
        // gqa-fold of the KV reads, which pays below that: models with
        // alternating SWA layers (gpt-oss: swa_period=2, window 128) sit at
        // n_kv == 256 on half their layers and so never reach any KV-sharing
        // kernel at any depth -- they run the legacy per-head q1 instead.
        // This defaulted to FD_MIN_N_KV (2048) and was left opt-in on the grounds
        // that it changes decode routing for every model below that and had only
        // been measured on one. It has now been measured on four, and inheriting
        // the split-tuned constant was simply wrong: below 2048 the MQ routes --
        // including the dk=128 gqa=8 head split -- did not engage AT ALL, so a
        // model spent its whole shallow-context life on the legacy per-head q1.
        //
        // X2-90 tg128, floor 2048 -> 32, each arm bracketed by an off arm either
        // side:
        //
        //   Qwen3-30B-A3B  d0 41.3 -> 46.5 (+12%)  d1024 25.7 -> 41.8 (+63%)
        //   Qwen3-4B       d0 38.8 -> 42.6 (+10%)  d1024 27.2 -> 39.0 (+43%)
        //   gpt-oss-20b    d0 39.1 -> 39.6 (+1%)   d1024 35.8 -> 38.6 (+8%)
        //   gemma-4-26B    d0 37.7 -> 37.5         d1024 33.8 -> 33.4
        //
        // and d4096 is flat everywhere (-0.9% to +2.0%), which is the control:
        // above the old floor the routing is unchanged, so those columns should
        // not move and they do not. gemma-4-26B is the neutral case rather than a
        // regression -- its deltas sit inside the spread of its own two off arms.
        //
        // 32 rather than 128 because the d0 win needs a floor below n_kv there.
        // GGML_OPENCL_FD_MIN_N_KV_MQ restores any value, including the old 2048.
        static const int fd_min_n_kv_mq = []{
            const char * e = getenv("GGML_OPENCL_FD_MIN_N_KV_MQ");
            return (e && e[0]) ? atoi(e) : 32;
        }();
        // A shape with a narrow (purpose-built) MQ kernel carries its own,
        // much lower n_kv floor. Those kernels exist only for shapes whose
        // alternative is a per-query-head kernel re-reading the KV cache gqa
        // times, so the KV-sharing win starts well below the split-tuned
        // FD_MIN_N_KV -- and gemma-4's sliding window caps n_kv at 1024/256 on
        // most layers, which would otherwise never reach any MQ route. Scoped
        // to those shapes so no other model's decode routing changes.
        static const int mq_narrow_min_n_kv = []{
            const char * e = getenv("GGML_OPENCL_FA_MQN_MIN_N_KV");
            return (e && e[0]) ? atoi(e) : 128;
        }();
        // Widen the narrow MQ split route past n_q == 1.
        //   0 = off (n_q == 1 only), 1 = DK <= 256 only, 2 = every head_sub == 1 shape (default).
        //
        // Measured on the X2-90, one FA pass, matched arms from one binary:
        //   Qwen3.8-27B-Q4_0 d16384  n_q 2/4/5/8: -56.2 / -40.9 / -35.7 / -22.5%
        //   gemma-4-E4B      d4096   n_q 2/4/8:   -36.2 / -24.8 / -16.6%   (its DK=512 global
        //                                          layers are why mode 2 beats mode 1 here:
        //                                          -15.6 / -13.2 / -8.5% at mode 1)
        //   gemma-4-26B      d4096   n_q 4: -10.1%, but n_q 8: +3.0%
        //
        // 🔴 That last row is a real crossover, not noise (A/B/A/B, arms repeating to 0.2%):
        // this route's cost RISES with n_q -- the grid is n_splits * n_q, so each query row
        // re-reads the KV slice -- while the BM tile is flat in n_q. So a shape whose tile is
        // already efficient can pass it at the top of the band. Two of the three shapes still
        // win at n_q=8, and a speculative verify batch is typically 4-5 wide, which is where
        // the gains are largest; a per-shape crossover table is exactly the brittleness the
        // mq_narrow width search above exists to avoid. Left at n_q <= 8 deliberately.
        static const int mqn_nq_mode = []{
            const char * e = getenv("GGML_OPENCL_FA_MQN_NQ");
            return (e && e[0]) ? atoi(e) : 2;
        }();
        const bool have_mq_narrow =
            backend_ctx->fa.mq_narrow.count({d_head_q, d_head_v, gqa_ratio_dispatch}) > 0 ||
            (is_q8_0 && backend_ctx->fa.mq_narrow_q8.count({d_head_q, d_head_v, gqa_ratio_dispatch}) > 0);
        const int mq_n_kv_floor = have_mq_narrow
            ? std::min(fd_min_n_kv_mq, mq_narrow_min_n_kv)
            : fd_min_n_kv_mq;
        if (mq_enabled && mq_kv_ok && nq_in_vec_range && !is_causal &&
            backend_ctx->gpu_family != INTEL &&  // MQ FD-split is 64-wide-subgroup tuned; Intel uses basic q1
            !use_local_tile &&  // local-tile dispatches its own grid, skip MQ FD-split
            n_kv >= (fa_gqa2_c8 ? 32 : mq_n_kv_floor) &&
            backend_ctx->fa.f32_merge.count(dk_dv) > 0) {
            if (fa_gqa2_c8) {
                fd_k_split  = fa_gqa2_c8;
                use_fd_mq   = true;
                fd_mq_wg    = 128;
                fd_head_sub = 2;
            } else if (nq1_only && lmq_on && is_mixed && d_head_q == 128 && d_head_v == 128 &&
                gqa_ratio_dispatch == 8 &&
                backend_ctx->fa.f32_f16_q1_local_mq_split_g8.count(dk_dv) > 0) {
                fd_k_split = backend_ctx->fa.f32_f16_q1_local_mq_split_g8.at(dk_dv);
                use_fd_mq  = true;
                fd_mq_wg   = 64;  // LMQ_WG
            } else if (nq1_only && lmq_on && is_mixed && d_head_q == 128 && d_head_v == 128 &&
                gqa_ratio_dispatch == 4 &&
                backend_ctx->fa.f32_f16_q1_local_mq_split.count(dk_dv) > 0) {
                fd_k_split = backend_ctx->fa.f32_f16_q1_local_mq_split.at(dk_dv);
                use_fd_mq  = true;
                fd_mq_wg   = 64;
            } else if (nq1_only && is_mixed && gqa_ratio_dispatch == 4 &&
                d_head_q == 128 && d_head_v == 128 &&
                n_head == n_head_kv * 4 &&
                backend_ctx->fa.f32_f16_q1_vec_mq_split_gqa4_hs2.count(dk_dv) > 0) {
                fd_k_split  = backend_ctx->fa.f32_f16_q1_vec_mq_split_gqa4_hs2.at(dk_dv);
                use_fd_mq   = true;
                fd_mq_wg    = 128;
                fd_head_sub = 2;
            // gqa=16 at DK=128 on the cluster kernel (see ggml_opencl_ensure_fa_g16_hs). Decode
            // only: the narrow program below keeps the speculative-verify widths it was tuned for.
            } else if (nq1_only && is_mixed && gqa_ratio_dispatch == 16 &&
                d_head_q == 128 && d_head_v == 128 &&
                n_head == n_head_kv * 16 &&
                backend_ctx->fa.f32_f16_q1_vec_mq_split_g16_hs.count(dk_dv) > 0) {
                fd_k_split  = backend_ctx->fa.f32_f16_q1_vec_mq_split_g16_hs.at(dk_dv);
                use_fd_mq   = true;
                fd_mq_wg    = (size_t) backend_ctx->fa.f32_f16_q1_vec_mq_split_g16_hs_wg.at(dk_dv);
                fd_head_sub = backend_ctx->fa.f32_f16_q1_vec_mq_split_g16_hs_sub.at(dk_dv);
                fd_g8hs     = true;
            // Narrow one-kernel MQ split program (gemma-4 DK=512 global layers
            // and DK=256 gqa=8 SWA layers). Carries its own workgroup size and
            // FA_HEAD_SUB, both chosen when it was built.
            //
            // Serves n_q > 1 as well, bounded by nq_in_vec_range. The kernel is already
            // query-indexed -- get_global_id(2) is n_q * n_splits, and the Q row, the partial
            // record and the mask all key off q_idx -- so the multi-query widening that reached
            // the dk=128 branches simply never reached this one. Without it a dk=256 verify
            // batch left the MQ route at n_q=2 and landed on the generic BM tile, which at
            // depth 16384 on the X2-90 cost a FLAT +442 ms the moment the batch stopped being
            // width 1: 185.5 ms at n_q=1, 627.5 at n_q=2, 644.1 at n_q=8.
            //
            // head_sub is held at 1. The widening is only measured where one workgroup owns the
            // whole gqa group; FA_HEAD_SUB > 1 re-reads every KV row once per sub-group, which
            // is a different cost model at n_q > 1.
            // GGML_OPENCL_FA_MQN_NQ=0 restores the n_q == 1 gate.
            } else if (is_mixed &&
                backend_ctx->fa.mq_narrow.count({d_head_q, d_head_v, gqa_ratio_dispatch}) > 0 &&
                (nq1_only ||
                 ((mqn_nq_mode >= 2 || (mqn_nq_mode == 1 && d_head_q <= 256)) &&
                  // head_sub > 1 re-reads every KV row once per sub-group, which is a
                  // different cost model at n_q > 1, so the widening was held to hs == 1.
                  // At DK=128 that measured wrong: Nemotron-H (gqa 16, hs 8) spends 43.6%
                  // of a speculative verify in attention, and admitting it here takes that
                  // model from 13.48 to 19.81 t/s at depth 16384 (+46.9%). hs 8 is the
                  // width to pair with it -- hs 4 and hs 16 both measure ~2.5 t/s lower on
                  // the verify, the reverse of the hs 16 that wins plain decode.
                  // DK=512 keeps the old rule: gemma-4-12B's global layers are hs 8 there
                  // and have no measurement. muse-glimmer is DK=128/gqa 16 too but is
                  // unaffected either way -- its DFlash drafter proposes 16 tokens, so the
                  // verify batch is past the n_q <= 8 cap above and never reaches here
                  // (measured: identical output and 301.2 vs 301.4 ms per round).
                  // GGML_OPENCL_FA_MQN_NQ=3 forces it for every head dim, =0 restores n_q == 1.
                  (mqn_nq_mode >= 3 || d_head_q == 128 ||
                   backend_ctx->fa.mq_narrow_hs.at({d_head_q, d_head_v, gqa_ratio_dispatch}) == 1)))) {
                const std::tuple<int, int, int> nk = {d_head_q, d_head_v, gqa_ratio_dispatch};
                if (backend_ctx->fa.mq_narrow_k_img.count(nk) > 0) {
                    fd_k_split   = backend_ctx->fa.mq_narrow_k_img.at(nk);
                    use_fa_k_img = true;
                    fd_mq_wg     = (size_t) backend_ctx->fa.mq_narrow_k_img_wg.at(nk);
                } else {
                    fd_k_split   = backend_ctx->fa.mq_narrow.at(nk);
                    fd_mq_wg     = (size_t) backend_ctx->fa.mq_narrow_wg.at(nk);
                }
                use_fd_mq   = true;
                fd_head_sub = backend_ctx->fa.mq_narrow_hs.at(nk);
            } else if (nq1_only && is_mixed && gqa_ratio_dispatch == 4 &&
                ((d_head_q == 256 && d_head_v == 256) ||
                 (d_head_q == 128 && d_head_v == 128)) &&
                backend_ctx->fa.f32_f16_q1_vec_mq_split.count(dk_dv) > 0) {
                const bool k_img_on = d_head_q == 128 && d_head_v == 128 &&
                                      getenv("GGML_OPENCL_FA_K_IMG") != NULL &&
                                      getenv("GGML_OPENCL_FA_K_IMG")[0] != '0' &&
                                      backend_ctx->fa.f32_f16_q1_vec_mq_split_k_img.count(dk_dv) > 0;
                // Cluster-parallel decode
                const bool c8_env = d_head_q == 128 && d_head_v == 128 && c8_f16_on;
                if (c8_env && backend_ctx->fa.f32_f16_q1_vec_mq_split_c8.count(dk_dv) > 0) {
                    fd_k_split = backend_ctx->fa.f32_f16_q1_vec_mq_split_c8.at(dk_dv);
                    use_fd_mq  = true;
                } else if (c8_env && backend_ctx->fa.f32_f16_q1_vec_mq_split_c8_ns2.count(dk_dv) > 0) {
                    fd_k_split = backend_ctx->fa.f32_f16_q1_vec_mq_split_c8_ns2.at(dk_dv);
                    use_fd_mq  = true;
                    fd_mq_wg   = 128;
                } else if (k_img_on) {
                    fd_k_split   = backend_ctx->fa.f32_f16_q1_vec_mq_split_k_img.at(dk_dv);
                    use_fd_mq    = true;
                    use_fa_k_img = true;
                } else {
                    fd_k_split = backend_ctx->fa.f32_f16_q1_vec_mq_split.at(dk_dv);
                    use_fd_mq  = true;
                }
            // Cluster-parallel decode, DK=DV=256 GQA=8
            } else if (nq1_only && is_mixed && gqa_ratio_dispatch == 8 &&
                d_head_q == 256 && d_head_v == 256 &&
                c8_env_state == 1 &&
                backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_c32.count(dk_dv) > 0) {
                fd_k_split = backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_c32.at(dk_dv);
                use_fd_mq  = true;
                fd_mq_wg   = 128;
            // Head-split g8 at DK=128 (Qwen3-30B-A3B class): MQ_GQA=4 over
            // FA_HEAD_SUB workgroups per KV head. Checked BEFORE the stock g8
            // cluster branch below so the A/B is one route against the other in
            // the same binary; the program only exists when its build-side
            // opt-in is set, so the default path is untouched.
            } else if (nq1_only && is_mixed && gqa_ratio_dispatch == 8 &&
                d_head_q == 128 && d_head_v == 128 &&
                n_head == n_head_kv * 8 &&
                backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_hs2.count(dk_dv) > 0 &&
                backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_hs2_wg.count(dk_dv) > 0) {
                fd_k_split  = backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_hs2.at(dk_dv);
                use_fd_mq   = true;
                fd_mq_wg    = (size_t) backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_hs2_wg.at(dk_dv);
                fd_head_sub = backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_hs2_sub.at(dk_dv);
                fd_g8hs     = true;
            // Cluster-parallel decode for the g8
            } else if (is_mixed && gqa_ratio_dispatch == 8 &&
                d_head_q == 128 && d_head_v == 128 &&
                c8_f16_on &&
                (backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_c8.count(dk_dv) > 0 ||
                 backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_c8_ns2.count(dk_dv) > 0)) {
                if (backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_c8.count(dk_dv) > 0) {
                    fd_k_split = backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_c8.at(dk_dv);
                    fd_mq_wg   = 192;
                } else {
                    fd_k_split = backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_c8_ns2.at(dk_dv);
                    fd_mq_wg   = 128;
                }
                use_fd_mq  = true;
            // f16 KV — dense 7-8B class (Mistral-7B / Qwen3-8B / Llama-3-8B),
            // DK=DV=128 GQA=4. Plain q1_split is 3.5x slower per layer than
            // FA=0's image-fed l4_x8_gqa_r4_img KQ. MQ closes +60-90% of that
            // end-to-end at d=8k on X1-85 (Mistral 2.90→5.49, Qwen3-8B 2.37→3.80,
            // Llama-3-8B 2.56→4.68 t/s). K-image adds ~1-3% per-FA-call further,
            // opt-in via GGML_OPENCL_FA_K_IMG=1 (mirrors the g8 dispatch).
            } else if (nq1_only && is_mixed && gqa_ratio_dispatch == 4 &&
                d_head_q == 128 && d_head_v == 128 &&
                backend_ctx->fa.f32_f16_q1_vec_mq_split.count(dk_dv) > 0) {
                const bool k_img_on = getenv("GGML_OPENCL_FA_K_IMG") != NULL &&
                                      getenv("GGML_OPENCL_FA_K_IMG")[0] != '0';
                if (k_img_on &&
                    backend_ctx->fa.f32_f16_q1_vec_mq_split_k_img.count(dk_dv) > 0) {
                    fd_k_split   = backend_ctx->fa.f32_f16_q1_vec_mq_split_k_img.at(dk_dv);
                    use_fd_mq    = true;
                    use_fa_k_img = true;
                } else {
                    fd_k_split = backend_ctx->fa.f32_f16_q1_vec_mq_split.at(dk_dv);
                    use_fd_mq  = true;
                }
            // f16 KV — Qwen3-30B-A3B class (DK=DV=128 GQA=8); extended to n_q ∈ [1, N_MAX_VEC_NQ].
            // K-image variant: same MQ_G8 path but K bound via image1d_buffer_t.
            // Opt-in via GGML_OPENCL_FA_K_IMG=1; targets the long-context FA
            // K-read bandwidth bottleneck.
            // Cluster-parallel decode, DK=DV=256 GQA=8 class (Qwen3.5/3.6-35B
            // MoE: 16 Q heads / 2 KV heads). FA_CL_C=32 program; STRICT
            // opt-in pending A/B — the baseline fa1 path for this shape has
            // no MQ/FD at all (falls to q1_vec with an 8x KV re-read).
            } else if (nq1_only && is_mixed && gqa_ratio_dispatch == 8 &&
                d_head_q == 256 && d_head_v == 256 &&
                c8_env_state == 1 &&
                backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_c32.count(dk_dv) > 0) {
                fd_k_split = backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_c32.at(dk_dv);
                use_fd_mq  = true;
                fd_mq_wg   = 128;
            // Cluster-parallel decode for the g8 class (default-on X2E/X1E;
            // checked before K_IMG so the experiments don't compose silently).
            // Stock program (WG 192) first, NSG_SPLIT=2 fallback (WG 128).
            } else if (is_mixed && gqa_ratio_dispatch == 8 &&
                d_head_q == 128 && d_head_v == 128 &&
                c8_f16_on &&
                (backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_c8.count(dk_dv) > 0 ||
                 backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_c8_ns2.count(dk_dv) > 0)) {
                if (backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_c8.count(dk_dv) > 0) {
                    fd_k_split = backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_c8.at(dk_dv);
                    fd_mq_wg   = 192;
                } else {
                    fd_k_split = backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_c8_ns2.at(dk_dv);
                    fd_mq_wg   = 128;
                }
                use_fd_mq  = true;
            } else if (is_mixed && gqa_ratio_dispatch == 8 &&
                d_head_q == 128 && d_head_v == 128 &&
                getenv("GGML_OPENCL_FA_K_IMG") != NULL &&
                getenv("GGML_OPENCL_FA_K_IMG")[0] != '0' &&
                backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_k_img.count(dk_dv) > 0) {
                fd_k_split   = backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_k_img.at(dk_dv);
                use_fd_mq    = true;
                fd_mq_wg     = 192;
                use_fa_k_img = true;
            // NOTE (2026-07-29): routing dk=64 gqa8 (gpt-oss-class) to a g8
            // NSG2 mq_split was measured at −48% vs the spilled q1_split
            // fallback on the 840: at DK_VEC=16 the mq kernel idles 75% of
            // each subgroup, and full lane utilization beats spill relief.
            // The C=16 cluster kernel below keeps every lane active instead.
            } else if (nq1_only && is_mixed && gqa_ratio_dispatch == 8 &&
                d_head_q == 64 && d_head_v == 64 &&
                n_head == n_head_kv * 8 &&
                head_sub_on &&
                backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_hs2.count({64, 64}) > 0) {
                fd_k_split   = backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_hs2.at({64, 64});
                use_fd_mq    = true;
                fd_mq_wg     = (size_t) backend_ctx->fa.fa_hs_wg;
                fd_head_sub  = backend_ctx->fa.fa_hs_sub;
            } else if (nq1_only && is_mixed && gqa_ratio_dispatch == 8 &&
                d_head_q == 64 && d_head_v == 64 &&
                n_head == n_head_kv * 8 &&
                backend_ctx->fa.f32_f16_q1_vec_mq_split_gqa.count({64, 64, 8}) > 0) {
                static const bool gqa_k_img_env = []{
                    const char * e = std::getenv("GGML_OPENCL_FA_GQA_K_IMG");
                    return e && e[0] && e[0] != '0';
                }();
                if (gqa_k_img_env &&
                    backend_ctx->fa.f32_f16_q1_vec_mq_split_gqa_k_img.count({64, 64, 8}) > 0) {
                    fd_k_split   = backend_ctx->fa.f32_f16_q1_vec_mq_split_gqa_k_img.at({64, 64, 8});
                    use_fa_k_img = true;
                } else {
                    fd_k_split = backend_ctx->fa.f32_f16_q1_vec_mq_split_gqa.at({64, 64, 8});
                }
                use_fd_mq  = true;
                fd_mq_wg   = 128;
            } else if (is_mixed && gqa_ratio_dispatch == 8 &&
                d_head_q == 128 && d_head_v == 128 &&
                backend_ctx->fa.f32_f16_q1_vec_mq_split_g8.count(dk_dv) > 0) {
                fd_k_split = backend_ctx->fa.f32_f16_q1_vec_mq_split_g8.at(dk_dv);
                use_fd_mq  = true;
                fd_mq_wg   = 192;
            // q8_0 KV narrow MQ split (DK=256, DK=128 gqa 16); built above only for those shapes.
            } else if (nq1_only && is_q8_0 &&
                backend_ctx->fa.mq_narrow_q8.count({d_head_q, d_head_v, gqa_ratio_dispatch}) > 0) {
                const std::tuple<int, int, int> nk = {d_head_q, d_head_v, gqa_ratio_dispatch};
                fd_k_split  = backend_ctx->fa.mq_narrow_q8.at(nk);
                use_fd_mq   = true;
                fd_mq_wg    = (size_t) backend_ctx->fa.mq_narrow_q8_wg.at(nk);
                fd_head_sub = backend_ctx->fa.mq_narrow_q8_hs.at(nk);
            // q8_0 KV — DK=DV=128 GQA=8 (Qwen3-30B-A3B q8 KV path); n_q==1 only for now
            } else if (nq1_only && is_q8_0 && gqa_ratio_dispatch == 8 &&
                ((d_head_q == 64 && d_head_v == 64) || (d_head_q == 128 && d_head_v == 128)) &&
                n_head == n_head_kv * 8 &&
                (backend_ctx->fa.f32_q8_0_q1_vec_mq_split_g8_c8.count(dk_dv) > 0 ||
                 backend_ctx->fa.f32_q8_0_q1_vec_mq_split_g8_c8_hs2.count(dk_dv) > 0)) {
                // gpt-oss-class q8_0 KV: without this the model falls all the way
                // back to the spilled scalar q1_split.
                //
                // Prefer the head-split sibling where it built: the GQA8 form
                // reports private_mem 592 B/WI against the f16 head-split
                // kernel's 368 for this same dk=64 gqa8 shape, and that
                // occupancy gap -- not the dequant -- is what the nodeq probe
                // left unexplained.
                if (backend_ctx->fa.f32_q8_0_q1_vec_mq_split_g8_c8_hs2.count(dk_dv) > 0) {
                    fd_k_split   = backend_ctx->fa.f32_q8_0_q1_vec_mq_split_g8_c8_hs2.at(dk_dv);
                    fd_head_sub  = backend_ctx->fa.f32_q8_0_q1_vec_mq_split_g8_c8_hs2_sub.count(dk_dv) > 0
                                 ? backend_ctx->fa.f32_q8_0_q1_vec_mq_split_g8_c8_hs2_sub.at(dk_dv) : 2;
                } else {
                    fd_k_split   = backend_ctx->fa.f32_q8_0_q1_vec_mq_split_g8_c8.at(dk_dv);
                }
                use_fd_mq  = true;
                fd_mq_wg   = 128;
            } else if (nq1_only && is_q8_0 && gqa_ratio_dispatch == 8 &&
                d_head_q == 128 && d_head_v == 128 &&
                backend_ctx->fa.f32_q8_0_q1_vec_mq_split_g8.count(dk_dv) > 0) {
                fd_k_split = backend_ctx->fa.f32_q8_0_q1_vec_mq_split_g8.at(dk_dv);
                use_fd_mq  = true;
                fd_mq_wg   = 192;
            // q8_0 KV — DK=DV=128 GQA=4 (Gemma-3 q8, Llama q8 class); n_q==1 only for now
            } else if (nq1_only && is_q8_0 && gqa_ratio_dispatch == 4 &&
                d_head_q == 128 && d_head_v == 128 &&
                backend_ctx->fa.f32_q8_0_q1_vec_mq_split.count(dk_dv) > 0) {
                // Cluster-parallel q8_0 GQA4 (default-on X2E; measured +78/+100%).
                if (c8_quant_on &&
                    backend_ctx->fa.f32_q8_0_q1_vec_mq_split_c8.count(dk_dv) > 0) {
                    fd_k_split = backend_ctx->fa.f32_q8_0_q1_vec_mq_split_c8.at(dk_dv);
                    fd_mq_wg   = 128;
                } else {
                    fd_k_split = backend_ctx->fa.f32_q8_0_q1_vec_mq_split.at(dk_dv);
                }
                use_fd_mq  = true;
            } else if (nq1_only && is_mixed &&
                (gqa_ratio_dispatch == 2 || gqa_ratio_dispatch == 3) &&
                n_head == n_head_kv * gqa_ratio_dispatch &&
                d_head_q == 128 && d_head_v == 128 &&
                backend_ctx->fa.f32_f16_q1_vec_mq_split_gqa.count({d_head_q, d_head_v, gqa_ratio_dispatch}) > 0) {
                // GGML_OPENCL_FA_GQA3_C8=0 keeps gqa 3 on the plain split kernel.
                static const bool gqa3_c8 = !ggml_cl_env_flag_zero("GGML_OPENCL_FA_GQA3_C8");
                const std::tuple<int, int, int> gk = {d_head_q, d_head_v, gqa_ratio_dispatch};
                if (gqa3_c8 && backend_ctx->fa.f32_f16_q1_vec_mq_split_gqa_c8.count(gk) > 0) {
                    fd_k_split = backend_ctx->fa.f32_f16_q1_vec_mq_split_gqa_c8.at(gk);
                    fd_mq_wg   = 128;
                } else {
                    fd_k_split = backend_ctx->fa.f32_f16_q1_vec_mq_split_gqa.at(gk);
                }
                use_fd_mq  = true;
            } else if (nq1_only && is_q8_0 &&
                (gqa_ratio_dispatch == 2 || gqa_ratio_dispatch == 3) &&
                n_head == n_head_kv * gqa_ratio_dispatch &&
                d_head_q == 128 && d_head_v == 128 &&
                backend_ctx->fa.f32_q8_0_q1_vec_mq_split_gqa.count({d_head_q, d_head_v, gqa_ratio_dispatch}) > 0) {
                fd_k_split = backend_ctx->fa.f32_q8_0_q1_vec_mq_split_gqa.at({d_head_q, d_head_v, gqa_ratio_dispatch});
                use_fd_mq  = true;
            // q4_0 KV — MQ-split dispatch is split by GQA fan-out:
            //   GQA=4 (MQ_GQA=4 kernel): default-on. Dense 4/8-class targets
            //     (Mistral-7B, Qwen3-4B/8B, Llama-3-8B) measure +72-151%
            //     decode at d=8k/16k vs plain q1_split on Adreno X1-85.
            //   GQA=8 (g8 / MQ_GQA=8 kernel): opt-in. Regressed on
            //     Qwen3-30B-A3B (per-FA-call +20% on X1-85): q4_0 K at
            //     4 b/e gives less K-BW saving than q8/f16 while the
            //     occupancy drop + per-head dp4a + LDS overhead cost
            //     more than they save on that shape.
            //     Enable for measurement via GGML_OPENCL_FA_Q4_MQ=1.
            } else if (nq1_only && is_q4_0) {
                const char * q4_mq_env = getenv("GGML_OPENCL_FA_Q4_MQ");
                const bool   q4_mq_on  = (q4_mq_env != NULL) && (q4_mq_env[0] != '0');
                // Cluster-parallel q4_0
                const bool q4_c8_on = c8_env_state == 1 &&
                                      backend_ctx->fa.f32_q4_0_q1_vec_mq_split_g8_c8.count(dk_dv) > 0;
                if (q4_c8_on && gqa_ratio_dispatch == 8 &&
                    d_head_q == 64 && d_head_v == 64) {
                    fd_k_split = backend_ctx->fa.f32_q4_0_q1_vec_mq_split_g8_c8.at(dk_dv);
                    use_fd_mq  = true;
                    fd_mq_wg   = 128;
                } else if (q4_mq_on && gqa_ratio_dispatch == 8 &&
                    d_head_q == 128 && d_head_v == 128 &&
                    backend_ctx->fa.f32_q4_0_q1_vec_mq_split_g8.count(dk_dv) > 0) {
                    fd_k_split = backend_ctx->fa.f32_q4_0_q1_vec_mq_split_g8.at(dk_dv);
                    use_fd_mq  = true;
                    fd_mq_wg   = 192;
                } else if (gqa_ratio_dispatch == 4 &&
                    d_head_q == 128 && d_head_v == 128 &&
                    backend_ctx->fa.f32_q4_0_q1_vec_mq_split.count(dk_dv) > 0) {
                    // Cluster-parallel q4_0 GQA4 (default-on X2E; measured +89/+110%).
                    if (c8_quant_on &&
                        backend_ctx->fa.f32_q4_0_q1_vec_mq_split_c8.count(dk_dv) > 0) {
                        fd_k_split = backend_ctx->fa.f32_q4_0_q1_vec_mq_split_c8.at(dk_dv);
                        fd_mq_wg   = 128;
                    } else {
                        fd_k_split = backend_ctx->fa.f32_q4_0_q1_vec_mq_split.at(dk_dv);
                    }
                    use_fd_mq  = true;
                }
            }
        }
    }
    // dell-x64-hq c8 port: Intel cluster-parallel decode FA (DEFAULT-ON, opt-out GGML_OPENCL_FA_C8=0).
    // The MQ block above is gpu_family!=INTEL-gated; reach x2's c8 path here for Intel.
    // Xe-LP q1_vec FA is 1.5-6% of the 74.5 GB/s streaming floor -> MLP-starved; c8's
    // per-lane KV streams fill the pipe (+2x per-op, 16->33 GFLOPS @kv8-16k). f16 KV,
    // DK=DV=128, GQA=4, n_q==1. WG: stock c8 = MQ_NSG(4)xFA_SG(32)=128; ns2 = 64.
    // e2e (Qwen3-4B-Q4_K_M, dell-x64-hq Xe-LP, 2026-07-05): tg128@d8192 1.47->2.16 (+47%),
    // closing the long-context decode gap vs SYCL (4.28) from 2.9x to 2.0x. Only fires at
    // n_kv>=FD_MIN_N_KV(2048), so short-context decode is unaffected by construction.
    const char * fa_c8_env = getenv("GGML_OPENCL_FA_C8");
    const bool   fa_c8_on  = (fa_c8_env == NULL || fa_c8_env[0] != '0');  // default-on, opt-out with =0
    if (fd_k_split == NULL && backend_ctx->gpu_family == INTEL && n_q == 1 && !is_causal &&
        is_mixed && gqa_ratio_dispatch == 4 && d_head_q == 128 && d_head_v == 128 &&
        n_kv >= FD_MIN_N_KV && fa_c8_on &&
        backend_ctx->fa.f32_merge.count(dk_dv) > 0) {
        if (backend_ctx->fa.f32_f16_q1_vec_mq_split_c8.count(dk_dv) > 0) {
            fd_k_split = backend_ctx->fa.f32_f16_q1_vec_mq_split_c8.at(dk_dv);
            use_fd_mq  = true;
            fd_mq_wg   = 128;
        } else if (backend_ctx->fa.f32_f16_q1_vec_mq_split_c8_ns2.count(dk_dv) > 0) {
            fd_k_split = backend_ctx->fa.f32_f16_q1_vec_mq_split_c8_ns2.at(dk_dv);
            use_fd_mq  = true;
            fd_mq_wg   = 64;
        }
    }
    // Intel g8 position-parallel block-softmax decode FA (EXPERIMENTAL, opt-in
    // GGML_OPENCL_FA_PPB=1). Mirrors SYCL fattn-tile: KV positions across the
    // 32-wide subgroup (full-DK dot, no per-position reduce) + one block-softmax
    // per FA_SG positions — targets the ~6x FP-instruction gap (VTune 2026-07-06).
    // WG=32 (1 subgroup); occupancy from the FD KV-split. Same partial/merge as c8.
    // Wider-WG ppb (EXPERIMENTAL, opt-in GGML_OPENCL_FA_PPB4=1): 4 subgroups/WG
    // head-split. Same ppb math, but 4 subgroups share one q_shared → ~4x the
    // occupancy that ppb's 1-subgroup WG reaches (VTune 23% work-size limit).
    // WG=128; same finer split as ppb. Preempts the ppb branch when set.
    const char * fa_ppb4_env = getenv("GGML_OPENCL_FA_PPB4");
    if (fd_k_split == NULL && backend_ctx->gpu_family == INTEL && n_q == 1 && !is_causal &&
        is_mixed && gqa_ratio_dispatch == 8 && d_head_q == 128 && d_head_v == 128 &&
        n_kv >= FD_MIN_N_KV && fa_ppb4_env != NULL && fa_ppb4_env[0] != '0' &&
        backend_ctx->fa.f32_f16_q1_ppb4_g8.count(dk_dv) > 0 &&
        backend_ctx->fa.f32_merge.count(dk_dv) > 0) {
        fd_k_split = backend_ctx->fa.f32_f16_q1_ppb4_g8.at(dk_dv);
        use_fd_mq  = true;
        use_ppb    = true;
        fd_mq_wg   = 128;
    }
    const char * fa_ppb_env = getenv("GGML_OPENCL_FA_PPB");
    if (fd_k_split == NULL && backend_ctx->gpu_family == INTEL && n_q == 1 && !is_causal &&
        is_mixed && gqa_ratio_dispatch == 8 && d_head_q == 128 && d_head_v == 128 &&
        n_kv >= FD_MIN_N_KV && fa_ppb_env != NULL && fa_ppb_env[0] != '0' &&
        backend_ctx->fa.f32_f16_q1_ppb_g8.count(dk_dv) > 0 &&
        backend_ctx->fa.f32_merge.count(dk_dv) > 0) {
        fd_k_split = backend_ctx->fa.f32_f16_q1_ppb_g8.at(dk_dv);
        use_fd_mq  = true;
        use_ppb    = true;
        fd_mq_wg   = 32;
    }
    // Intel g8 (GQA=8) cluster-parallel decode FA — same c8 transfer as the GQA=4
    // block above, widened to the Qwen2.5/Qwen3 GQA=8 DK=DV=128 f16-KV class (falls
    // to the two-pass q1 otherwise). WG is the 32-wide-subgroup analog of Adreno's:
    // stock g8 = MQ_NSG_SPLIT(3)*FA_SG(32)=96, ns2 = MQ_NSG_SPLIT(2)*32=64.
    if (fd_k_split == NULL && backend_ctx->gpu_family == INTEL && n_q == 1 && !is_causal &&
        is_mixed && gqa_ratio_dispatch == 8 && d_head_q == 128 && d_head_v == 128 &&
        n_kv >= FD_MIN_N_KV && fa_c8_on &&
        backend_ctx->fa.f32_merge.count(dk_dv) > 0) {
        if (backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_c8.count(dk_dv) > 0) {
            fd_k_split = backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_c8.at(dk_dv);
            use_fd_mq  = true;
            fd_mq_wg   = 96;
        } else if (backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_c8_ns2.count(dk_dv) > 0) {
            fd_k_split = backend_ctx->fa.f32_f16_q1_vec_mq_split_g8_c8_ns2.at(dk_dv);
            use_fd_mq  = true;
            fd_mq_wg   = 64;
        }
    }
    // Intel gqa=1 (MHA) cluster-parallel decode FA — the c8 transfer for the
    // no-KV-sharing shape that otherwise falls to the two-pass q1 (~13 GFLOPS vs
    // SYCL ~62). MQ_GQA=1 program, stock WG = MQ_NSG(4)*FA_SG(32) = 128.
    if (fd_k_split == NULL && backend_ctx->gpu_family == INTEL && n_q == 1 && !is_causal &&
        is_mixed && gqa_ratio_dispatch == 1 && d_head_q == 128 && d_head_v == 128 &&
        n_kv >= FD_MIN_N_KV && fa_c8_on &&
        backend_ctx->fa.f32_f16_q1_vec_mq_split_g1_c8.count(dk_dv) > 0 &&
        backend_ctx->fa.f32_merge.count(dk_dv) > 0) {
        fd_k_split = backend_ctx->fa.f32_f16_q1_vec_mq_split_g1_c8.at(dk_dv);
        use_fd_mq  = true;
        fd_mq_wg   = 128;
    }
    // A7X, or head 96: q1_vec is faster than q1_split at all measured n_kv, so do not switch to q1_split.
    const bool fd_keep_q1_vec = (use_q1_vec && (backend_ctx->adreno_gen == ADRENO_GPU_GEN::A7X || d_head_v == 96)) || use_q1_lmem;
    if (fd_k_split == NULL && !fd_keep_q1_vec &&
        n_q >= 1 && n_q <= fd_max_n_q && n_kv >= fd_split_min_kv && !is_causal &&
        // NB: DK=512 (Gemma-4 global) is intentionally NOT routed here. Measured
        // 2026-05-29: the scalar q1_split flash-decoding path regressed DK=512
        // decode (tg@d16k 6.96→6.61) — the decode is K/V-read-bandwidth-bound,
        // not occupancy-bound, so inter-WG split + merge only adds overhead.
        // Re-checked 2026-08-03 with DK=512 decode back on the GPU: still a
        // large loss (-68%), because q1_split carries the same DV=512 private
        // array. The DK=512 answer is the MQ narrow route below, not this one.
        d_head_q <= FD_MAX_DK &&
        backend_ctx->fa.f32_merge.count(dk_dv) > 0) {
        if (is_mixed && backend_ctx->fa.f32_f16_q1_split.count(dk_dv) > 0) {
            fd_k_split = backend_ctx->fa.f32_f16_q1_split.at(dk_dv);
        } else if (is_q8_0 && backend_ctx->fa.f32_q8_0_q1_split.count(dk_dv) > 0) {
            fd_k_split = backend_ctx->fa.f32_q8_0_q1_split.at(dk_dv);
        } else if (is_q4_0 && backend_ctx->fa.f32_q4_0_q1_split.count(dk_dv) > 0) {
            fd_k_split = backend_ctx->fa.f32_q4_0_q1_split.at(dk_dv);
        }
    }
    const bool use_fd = (fd_k_split != NULL);

    static const bool fa_debug = getenv("GGML_OPENCL_FA_DEBUG") != NULL;
    if (fa_debug && use_fd) {
        char fd_kname[128] = {0};
        clGetKernelInfo(fd_k_split, CL_KERNEL_FUNCTION_NAME, sizeof(fd_kname) - 1, fd_kname, NULL);
        GGML_LOG_INFO("ggml_opencl: FA-decode kernel: %s (n_q=%d n_kv=%d dk=%d dv=%d gqa=%d)\n",
                      fd_kname, n_q, n_kv, d_head_q, d_head_v, gqa_ratio_dispatch);
    } else if (fa_debug) {
        // Print the non-FD dispatch too. Without this, "no line" reads as
        // "path not taken" when it can equally mean "fell back to the generic
        // kernel", which is what hid half of gpt-oss's layers on the legacy q1.
        char kname[128] = {0};
        clGetKernelInfo(kernel, CL_KERNEL_FUNCTION_NAME, sizeof(kname) - 1, kname, NULL);
        GGML_LOG_INFO("ggml_opencl: FA kernel (no FD): %s (n_q=%d n_kv=%d dk=%d dv=%d gqa=%d)\n",
                      kname, n_q, n_kv, d_head_q, d_head_v, gqa_ratio_dispatch);
    }

    const int n_q_blocks = n_q > 1 ? (n_q + block_m - 1) / block_m : 0;
    const int n_kv_blocks = (n_kv > 0 && block_n > 0) ? (n_kv + block_n - 1) / block_n : 0;
    // KV pad + blk prepass are pure overhead when FD will fire — skip them.
    const bool use_mixed_prepass = is_mixed && n_q > 1 && !use_fd;
    // Prepass kernels may be absent if their program failed to compile (e.g. the
    // DK=512 prepass OOMs the Adreno compiler). Gate on presence so the tile
    // path declines the (optional) pad/blk-classify steps instead of throwing at
    // .at(); the tile kernel already handles the no-prepass case (n_kv aligned /
    // no tile-class hint), as it does whenever mask_buffer == NULL.
    const bool have_kv_pad = backend_ctx->fa.kv_pad_f16.count(dk_dv) > 0;
    const bool have_blk    = backend_ctx->fa.blk_f16.count(dk_dv) > 0;
    // the lmem tile reads the ragged last tile in place
    const bool use_kv_pad = use_mixed_prepass && (n_kv % block_n != 0) && have_kv_pad && !use_tile_lmem;
    // blk prepass: per-KV-tile mask class (0=masked, 1=mixed, 2=unmasked).
    // Consumed identically by f32_f16, q8_0 and q4_0 prefill kernels.
    const bool use_quant_prepass = (use_native_q8_0 || use_native_q4_0) && !use_fd;
    const bool use_blk_mask = (use_mixed_prepass || use_quant_prepass) && mask_buffer != NULL && have_blk;

    if (use_kv_pad) {
        cl_int err;

        const size_t k_pad_size = (size_t) k_nb1 * (size_t) block_n * (size_t) n_head_kv * (size_t) n_batch;
        temp_k_pad.data = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE, k_pad_size, NULL, &err);
        CL_CHECK(err);
        k_pad_buffer = temp_k_pad.data;

        const size_t v_pad_size = (size_t) v_nb1 * (size_t) block_n * (size_t) n_head_kv * (size_t) n_batch;
        temp_v_pad.data = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE, v_pad_size, NULL, &err);
        CL_CHECK(err);
        v_pad_buffer = temp_v_pad.data;

        cl_kernel kernel_kv_pad = backend_ctx->fa.kv_pad_f16.at(dk_dv);
        CL_CHECK(clSetKernelArg(kernel_kv_pad, 0, sizeof(cl_mem),    &k_data_device));
        CL_CHECK(clSetKernelArg(kernel_kv_pad, 1, sizeof(cl_ulong),  &offset_k));
        CL_CHECK(clSetKernelArg(kernel_kv_pad, 2, sizeof(cl_mem),    &v_data_device));
        CL_CHECK(clSetKernelArg(kernel_kv_pad, 3, sizeof(cl_ulong),  &offset_v));
        CL_CHECK(clSetKernelArg(kernel_kv_pad, 4, sizeof(cl_mem),    &k_pad_buffer));
        CL_CHECK(clSetKernelArg(kernel_kv_pad, 5, sizeof(cl_mem),    &v_pad_buffer));
        CL_CHECK(clSetKernelArg(kernel_kv_pad, 6, sizeof(int),       &n_kv));
        CL_CHECK(clSetKernelArg(kernel_kv_pad, 7, sizeof(int),       &n_head_kv));
        CL_CHECK(clSetKernelArg(kernel_kv_pad, 8, sizeof(int),       &n_batch));
        CL_CHECK(clSetKernelArg(kernel_kv_pad, 9, sizeof(cl_ulong),  &k_nb1));
        CL_CHECK(clSetKernelArg(kernel_kv_pad, 10, sizeof(cl_ulong), &k_nb2));
        CL_CHECK(clSetKernelArg(kernel_kv_pad, 11, sizeof(cl_ulong), &k_nb3));
        CL_CHECK(clSetKernelArg(kernel_kv_pad, 12, sizeof(cl_ulong), &v_nb1));
        CL_CHECK(clSetKernelArg(kernel_kv_pad, 13, sizeof(cl_ulong), &v_nb2));
        CL_CHECK(clSetKernelArg(kernel_kv_pad, 14, sizeof(cl_ulong), &v_nb3));

        size_t global_work_size[] = { (size_t) block_n, (size_t) n_head_kv, (size_t) n_batch };
        backend_ctx->enqueue_ndrange_kernel(kernel_kv_pad, 3, global_work_size, NULL, dst);

        if (mask_buffer != NULL) {
            mask_pad_nb1 = (cl_ulong) block_n * (cl_ulong) sizeof(ggml_fp16_t);
            mask_pad_nb2 = (cl_ulong) n_q * mask_pad_nb1;
            mask_pad_nb3 = (cl_ulong) mask_ne2 * mask_pad_nb2;

            const size_t mask_pad_size = (size_t) mask_ne3 * (size_t) mask_pad_nb3;
            temp_mask_pad.data = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE, mask_pad_size, NULL, &err);
            CL_CHECK(err);
            mask_pad_buffer = temp_mask_pad.data;

            cl_kernel kernel_mask_pad = backend_ctx->fa.mask_pad_f16.at(dk_dv);
            CL_CHECK(clSetKernelArg(kernel_mask_pad, 0, sizeof(cl_mem),    &mask_buffer));
            CL_CHECK(clSetKernelArg(kernel_mask_pad, 1, sizeof(cl_ulong),  &offset_mask));
            CL_CHECK(clSetKernelArg(kernel_mask_pad, 2, sizeof(cl_mem),    &mask_pad_buffer));
            CL_CHECK(clSetKernelArg(kernel_mask_pad, 3, sizeof(int),       &n_q));
            CL_CHECK(clSetKernelArg(kernel_mask_pad, 4, sizeof(int),       &n_kv));
            CL_CHECK(clSetKernelArg(kernel_mask_pad, 5, sizeof(cl_ulong),  &mask_nb1));
            CL_CHECK(clSetKernelArg(kernel_mask_pad, 6, sizeof(cl_ulong),  &mask_nb2));
            CL_CHECK(clSetKernelArg(kernel_mask_pad, 7, sizeof(cl_ulong),  &mask_nb3));
            CL_CHECK(clSetKernelArg(kernel_mask_pad, 8, sizeof(int),       &mask_ne2));
            CL_CHECK(clSetKernelArg(kernel_mask_pad, 9, sizeof(int),       &mask_ne3));

            size_t global_work_size_mask[] = { (size_t) block_n, (size_t) n_q, (size_t) (mask_ne2 * mask_ne3) };
            backend_ctx->enqueue_ndrange_kernel(kernel_mask_pad, 3, global_work_size_mask, NULL, dst);
        }
    }

    if (use_blk_mask) {
        cl_int err;
        const size_t blk_size = (size_t) n_kv_blocks * (size_t) n_q_blocks * (size_t) mask_ne2 * (size_t) mask_ne3;
        temp_blk.data = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE, blk_size, NULL, &err);
        if (err != CL_SUCCESS) {
            // Flush before retry — reclaim deferred driver deallocations.
            CL_CHECK(clFinish(backend_ctx->queue));
            temp_blk.data = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE, blk_size, NULL, &err);
        }
        CL_CHECK(err);
        blk_buffer = temp_blk.data;

        cl_kernel kernel_blk = backend_ctx->fa.blk_f16.at(dk_dv);
        CL_CHECK(clSetKernelArg(kernel_blk, 0, sizeof(cl_mem),    &mask_buffer));
        CL_CHECK(clSetKernelArg(kernel_blk, 1, sizeof(cl_ulong),  &offset_mask));
        CL_CHECK(clSetKernelArg(kernel_blk, 2, sizeof(cl_mem),    &blk_buffer));
        CL_CHECK(clSetKernelArg(kernel_blk, 3, sizeof(int),       &n_q));
        CL_CHECK(clSetKernelArg(kernel_blk, 4, sizeof(int),       &n_kv));
        CL_CHECK(clSetKernelArg(kernel_blk, 5, sizeof(cl_ulong),  &mask_nb1));
        CL_CHECK(clSetKernelArg(kernel_blk, 6, sizeof(cl_ulong),  &mask_nb2));
        CL_CHECK(clSetKernelArg(kernel_blk, 7, sizeof(cl_ulong),  &mask_nb3));
        CL_CHECK(clSetKernelArg(kernel_blk, 8, sizeof(int),       &mask_ne2));
        CL_CHECK(clSetKernelArg(kernel_blk, 9, sizeof(int),       &mask_ne3));

        size_t global_work_size_blk[] = { (size_t) n_kv_blocks, (size_t) n_q_blocks, (size_t) (mask_ne2 * mask_ne3) };
        backend_ctx->enqueue_ndrange_kernel(kernel_blk, 3, global_work_size_blk, NULL, dst);
    }

    const int n_head_log2_val = n_head > 0 ? 1u << (int)floorf(log2f((float)n_head)) : 0;
    const float n_head_log2_f = n_head_log2_val > 0 ? (float)n_head_log2_val : 1.0f;
    const float m0 = powf(2.0f, -(max_bias) / n_head_log2_f);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2_f);

    if (use_fd) {
        // MQ FD split kernels are latency-bound on a deep per-subgroup
        // online-softmax recurrence at the prefill-tuned FD_KV_PER_SPLIT;
        // use a finer decode granularity for them (see FD_MQ_KV_PER_SPLIT).
        // Env overrides (read once) keep the granularity sweepable.
        static const int fd_env_kv_per_split = []{
            const char * e = getenv("GGML_OPENCL_FD_KV_PER_SPLIT");
            return (e && e[0]) ? atoi(e) : 0;
        }();
        static const int fd_env_max_splits = []{
            const char * e = getenv("GGML_OPENCL_FD_MAX_SPLITS");
            return (e && e[0]) ? atoi(e) : 0;
        }();
        int fd_kv_per_split = use_ppb ? FD_PPB_KV_PER_SPLIT
                                      : (use_fd_mq ? (fd_g8hs ? FD_MQ_KV_PER_SPLIT_G8HS : FD_MQ_KV_PER_SPLIT)
                                                   : FD_KV_PER_SPLIT);
        int fd_max_splits   = use_fd_mq ? FD_MQ_MAX_SPLITS   : FD_MAX_SPLITS;
        if (fd_env_kv_per_split > 0) fd_kv_per_split = fd_env_kv_per_split;
        if (fd_env_max_splits   > 0) fd_max_splits   = fd_env_max_splits;
        int n_splits = (n_kv + fd_kv_per_split - 1) / fd_kv_per_split;
        if (n_splits < FD_MIN_SPLITS) n_splits = FD_MIN_SPLITS;
        if (n_splits > fd_max_splits) n_splits = fd_max_splits;

        // Workgroup floor for the MQ routes. Their grid is
        // (n_head_kv * n_batch) x n_splits workgroups, NOT one per query head:
        // MQ_GQA query heads share a workgroup, so an 8-KV-head model at a
        // short n_kv lands on 8 * FD_MIN_SPLITS = 16 workgroups, which is at
        // or below the compute-unit count and leaves the device idle. Split
        // the KV range further until every SP has work, but only while the
        // slices stay wide enough to keep the cluster's lanes busy -- the
        // split count is otherwise tuned for the deep layers, where raising
        // it costs merge work and redundant Q loads (measured: a blanket
        // kv_per_split of 64 is -2.5% at d4096, 32 is -8.7%).
        if (use_fd_mq && backend_ctx->compute_units > 0) {
            // 🔴 This counted n_head_kv * n_batch while the grid it is sizing is
            // (n_head_kv * fd_head_sub * n_batch) x n_splits -- see fd_gws below.
            // With head_sub > 1 it therefore under-counts the grid and raises
            // n_splits further than intended. That is NOT obviously a bug to fix:
            // this round measured that more work-groups is exactly what wins on
            // this part (head_sub 2 -> 4 is +6.1% at d4096), so the miscount may be
            // carrying some of the gain.
            //
            // It is. Correcting the count is neutral on Qwen3-30B-A3B -- 4 KV heads
            // x head_sub 4, i.e. 16 head-groups -- but costs Qwen3.6-35B-A3B 5.4%
            // of tg128 at d4096 (25.47 -> 24.15, both arms bracketed either side).
            // That model has 2 KV heads and head_sub 2, so with the correct count
            // the loop's work-group target is met with half as many splits and it
            // ends up with half the work-groups. The under-count is load-bearing
            // exactly where the grid is smallest, which is where it is most needed.
            //
            // So this stays OFF: the arithmetic is wrong but the behaviour is
            // right, and fixing it properly means giving the MQ paths a work-group
            // target that is not derived from a miscount, not flipping this bool.
            // GGML_OPENCL_FD_WG_HEADSUB=1 applies the corrected count.
            static const bool wg_headsub = ggml_cl_env_flag("GGML_OPENCL_FD_WG_HEADSUB");
            const int wg_per_split = n_head_kv * n_batch * (wg_headsub ? fd_head_sub : 1);
            static const int wg_mult = []{
                const char * e = getenv("GGML_OPENCL_FD_MQ_WG_MULT");
                return (e && e[0]) ? atoi(e) : 4;
            }();
            const int wg_target    = wg_mult * (int) backend_ctx->compute_units;
            const int min_kv_per_split = 32;
            while (wg_per_split * n_splits < wg_target &&
                   n_splits < fd_max_splits &&
                   n_kv / (n_splits + 1) >= min_kv_per_split) {
                n_splits++;
            }
        }

        const int kv_per_split = (n_kv + n_splits - 1) / n_splits;

        const int fa_partial_floats = 2 + d_head_v;
        const size_t partial_size_bytes =
            (size_t) n_batch * n_head * n_q * n_splits * fa_partial_floats * sizeof(float);

        // Opt-out for diagnosis. Force-disabled while recordable queues are in
        // use: a recording bakes the cl_mem handle into the captured dispatch,
        // and a pool that grows afterwards would leave the replay pointing at a
        // released buffer.
        static const bool fd_pool_env_on = []{
            const char * e = getenv("GGML_OPENCL_FD_PARTIAL_POOL");
            return !(e && e[0] == '0');
        }();
        const bool fd_pool_on = fd_pool_env_on && !backend_ctx->rec_enabled;

        ggml_cl_flash_attn_temp_buffer temp_partial;  // unused when pooling
        cl_mem partial_buffer = NULL;
        cl_int err;
        if (fd_pool_on) {
            // Grow-only, so a context whose split count varies per layer does
            // not thrash the allocator.
            if (backend_ctx->fa.fd_partial_pool_size < partial_size_bytes) {
                if (backend_ctx->fa.fd_partial_pool != nullptr) {
                    CL_CHECK(clFinish(backend_ctx->queue));
                    CL_CHECK(clReleaseMemObject(backend_ctx->fa.fd_partial_pool));
                    backend_ctx->fa.fd_partial_pool      = nullptr;
                    backend_ctx->fa.fd_partial_pool_size = 0;
                }
                cl_mem grown = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE,
                                              partial_size_bytes, NULL, &err);
                if (err != CL_SUCCESS) {
                    CL_CHECK(clFinish(backend_ctx->queue));
                    grown = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE,
                                           partial_size_bytes, NULL, &err);
                }
                CL_CHECK(err);
                backend_ctx->fa.fd_partial_pool      = grown;
                backend_ctx->fa.fd_partial_pool_size = partial_size_bytes;
            }
            partial_buffer = backend_ctx->fa.fd_partial_pool;
        } else {
            temp_partial.data = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE,
                                               partial_size_bytes, NULL, &err);
            if (err != CL_SUCCESS) {
                CL_CHECK(clFinish(backend_ctx->queue));
                temp_partial.data = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE,
                                                   partial_size_bytes, NULL, &err);
            }
            CL_CHECK(err);
            partial_buffer = temp_partial.data;
        }

        cl_kernel k_split = fd_k_split;
        int argi = 0;
        CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(cl_mem),   &extra_q->data_device));
        CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(cl_ulong), &offset_q));
        if (use_fa_k_img) {
            // K via image1d_buffer_t. Pool keyed on (parent_buffer, offset_k);
            // image is sub-buffer-backed (origin=offset_k), so the kernel reads
            // pixels relative to sub-buffer start — no k_offset arg.
            // Byte-span must cover the FULL strided extent (the K view at FA
            // decode is often head-major permuted on Adreno, so head/batch
            // strides can dominate). Round up to 8 B (pixel size = 1 half4).
            const size_t nb00_bytes  = sizeof(uint16_t);
            const size_t k_bytes_span =
                (size_t)(n_kv > 0 ? n_kv - 1 : 0) * (size_t)k_nb1 +
                (size_t)(n_head_kv > 0 ? n_head_kv - 1 : 0) * (size_t)k_nb2 +
                (size_t)(n_batch > 0 ? n_batch - 1 : 0) * (size_t)k_nb3 +
                (size_t)d_head_q * nb00_bytes;
            const size_t k_bytes  = (k_bytes_span + 7) & ~(size_t)7;
            const size_t k_pixels = k_bytes >> 3;
            cl_mem k_img = nullptr;
            if (k_pixels > 0 && k_pixels <= backend_ctx->image_max_buffer_size) {
                k_img = ggml_cl_img_pool_get_or_create(
                    backend_ctx, backend_ctx->kq_img_pool,
                    k_data_device, offset_k, k_bytes, CL_HALF_FLOAT);
            }
            // Fallback: if image creation failed (over max pixels, alloc fail),
            // re-route through the matching non-image MQ path. Rare; keeps the
            // run alive instead of crashing. gqa==4 → default MQ kernel,
            // gqa==8 → MQ_G8 kernel.
            if (getenv("GGML_OPENCL_FA_DEBUG")) {
                GGML_LOG_INFO("ggml_opencl: FA k_img %s (pixels=%zu max=%zu)\n",
                    k_img ? "CREATED -> texture path" : "FAILED -> buffer fallback",
                    k_pixels, (size_t) backend_ctx->image_max_buffer_size);
            }
            if (k_img == nullptr) {
                if (backend_ctx->fa.mq_narrow.count({d_head_q, d_head_v, gqa_ratio_dispatch}) > 0) {
                    k_split  = backend_ctx->fa.mq_narrow.at({d_head_q, d_head_v, gqa_ratio_dispatch});
                    fd_mq_wg = (size_t) backend_ctx->fa.mq_narrow_wg.at({d_head_q, d_head_v, gqa_ratio_dispatch});
                } else if (backend_ctx->fa.f32_f16_q1_vec_mq_split_gqa.count({d_head_q, d_head_v, gqa_ratio_dispatch}) > 0) {
                    k_split = backend_ctx->fa.f32_f16_q1_vec_mq_split_gqa.at({d_head_q, d_head_v, gqa_ratio_dispatch});
                } else if (gqa_ratio_dispatch == 4 &&
                    backend_ctx->fa.f32_f16_q1_vec_mq_split.count(dk_dv) > 0) {
                    k_split = backend_ctx->fa.f32_f16_q1_vec_mq_split.at(dk_dv);
                } else {
                    k_split = backend_ctx->fa.f32_f16_q1_vec_mq_split_g8.at(dk_dv);
                }
                use_fa_k_img = false;
                // Q was bound on the image kernel above; bind it again on the kernel
                // that actually runs (unset args = CL_INVALID_KERNEL_ARGS at enqueue).
                argi = 0;
                CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(cl_mem),   &extra_q->data_device));
                CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(cl_ulong), &offset_q));
                CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(cl_mem),   &k_data_device));
                CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(cl_ulong), &offset_k));
            } else {
                CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(cl_mem),   &k_img));
                // k_offset is baked into the sub-buffer; no separate arg.
            }
        } else {
            CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(cl_mem),   &k_data_device));
            CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(cl_ulong), &offset_k));
        }
        CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(cl_mem),   &v_data_device));
        CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(cl_ulong), &offset_v));
        CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(float),    &scale));
        CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(int),      &n_q));
        CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(int),      &n_kv));
        CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(int),      &n_head));
        CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(cl_ulong), &q_nb1));
        CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(cl_ulong), &q_nb2));
        CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(cl_ulong), &q_nb3));
        CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(cl_ulong), &k_nb1));
        CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(cl_ulong), &k_nb2));
        CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(cl_ulong), &k_nb3));
        CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(cl_ulong), &v_nb1));
        CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(cl_ulong), &v_nb2));
        CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(cl_ulong), &v_nb3));
        CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(float),    &max_bias));
        CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(float),    &m0));
        CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(float),    &m1));
        CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(int),      &n_head_log2_val));
        CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(float),    &logit_softcap));
        CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(int),      &n_head_kv));
        CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(cl_mem),   &mask_buffer));
        CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(cl_ulong), &offset_mask));
        CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(cl_ulong), &mask_nb1));
        CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(cl_ulong), &mask_nb2));
        CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(cl_ulong), &mask_nb3));
        CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(int),      &mask_ne2));
        CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(int),      &mask_ne3));
        CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(cl_mem),   &partial_buffer));
        CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(int),      &n_splits));
        CL_CHECK(clSetKernelArg(k_split, argi++, sizeof(int),      &kv_per_split));

        // MQ split kernel uses MQ_NSG_SPLIT subgroups and one WG per (kv_head, batch, split)
        // matches Q1_WG_SIZE * NSG (MQ_GQA=4 -> 256; MQ_GQA=8 -> 192)
        // the non-MQ split kernels run one Q1_WG_SIZE (= FA_SG) work-group: 32 on Intel, 64 otherwise
        const size_t fd_wg = use_fd_mq ? fd_mq_wg : (backend_ctx->gpu_family == INTEL ? 32 : 64);
        const size_t fd_head_dim = use_fd_mq
            ? (size_t)(n_head_kv * fd_head_sub * n_batch)
            : (size_t)(n_head     * n_batch);
        size_t fd_lws[3] = { fd_wg, 1, 1 };
        // gid(2) packs q_idx * n_splits + split_idx.
        size_t fd_gws[3] = { fd_wg, fd_head_dim, (size_t)(n_splits * n_q) };
        backend_ctx->enqueue_ndrange_kernel(k_split, 3, fd_gws, fd_lws, dst);

        cl_kernel k_merge = backend_ctx->fa.f32_merge.at(dk_dv);
        argi = 0;
        CL_CHECK(clSetKernelArg(k_merge, argi++, sizeof(cl_mem),   &partial_buffer));
        CL_CHECK(clSetKernelArg(k_merge, argi++, sizeof(cl_mem),   &extra_o->data_device));
        CL_CHECK(clSetKernelArg(k_merge, argi++, sizeof(cl_ulong), &offset_o));
        CL_CHECK(clSetKernelArg(k_merge, argi++, sizeof(int),      &n_head));
        CL_CHECK(clSetKernelArg(k_merge, argi++, sizeof(int),      &n_splits));
        CL_CHECK(clSetKernelArg(k_merge, argi++, sizeof(cl_ulong), &o_nb1));
        CL_CHECK(clSetKernelArg(k_merge, argi++, sizeof(cl_ulong), &o_nb2));
        CL_CHECK(clSetKernelArg(k_merge, argi++, sizeof(cl_ulong), &o_nb3));
        CL_CHECK(clSetKernelArg(k_merge, argi++, sizeof(cl_mem),   &sinks_buffer));
        CL_CHECK(clSetKernelArg(k_merge, argi++, sizeof(cl_ulong), &offset_sinks));
        CL_CHECK(clSetKernelArg(k_merge, argi++, sizeof(int),      &n_q));

        const size_t merge_wg  = (size_t) (d_head_v / 4); // one lane per float4
        size_t merge_lws[3] = { merge_wg, 1, 1 };
        size_t merge_gws[3] = { merge_wg, (size_t)(n_head * n_batch), (size_t) n_q };
        backend_ctx->enqueue_ndrange_kernel(k_merge, 3, merge_gws, merge_lws, dst);
        return;
    }

    // DK=512 prefill K-image: create/pool the texture-cache view of K up front.
    // Decide before arg binding so a fallback can swap to the buffer tile cleanly.
    cl_mem prefill_k_img = nullptr;
    if (use_prefill_k_img) {
        const size_t nb00_bytes = sizeof(uint16_t);
        const size_t k_bytes_span =
            (size_t)(n_kv > 0 ? n_kv - 1 : 0) * (size_t)k_nb1 +
            (size_t)(n_head_kv > 0 ? n_head_kv - 1 : 0) * (size_t)k_nb2 +
            (size_t)(n_batch > 0 ? n_batch - 1 : 0) * (size_t)k_nb3 +
            (size_t)d_head_q * nb00_bytes;
        const size_t k_bytes  = (k_bytes_span + 7) & ~(size_t)7;
        const size_t k_pixels = k_bytes >> 3;
        if (k_pixels > 0 && k_pixels <= backend_ctx->image_max_buffer_size) {
            prefill_k_img = ggml_cl_img_pool_get_or_create(
                backend_ctx, backend_ctx->kq_img_pool,
                k_data_device, offset_k, k_bytes, CL_HALF_FLOAT);
        }
        if (prefill_k_img == nullptr) {
            // Image unavailable → revert to the plain buffer split tile.
            kernel = backend_ctx->fa.f32_f16_split.at(dk_dv);
            use_prefill_k_img = false;
        }
    }

    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),    &extra_q->data_device));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_ulong),  &offset_q));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),    use_prefill_k_img ? &prefill_k_img : &k_data_device));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_ulong),  &offset_k));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),    &v_data_device));
    CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_ulong),  &offset_v));
    CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_mem),    &extra_o->data_device));
    CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_ulong),  &offset_o));
    CL_CHECK(clSetKernelArg(kernel, 8, sizeof(float),     &scale));
    CL_CHECK(clSetKernelArg(kernel, 9, sizeof(int),       &n_q));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &n_kv));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &is_causal));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &n_head));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &q_nb1));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &q_nb2));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_ulong), &q_nb3));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong), &k_nb1));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(cl_ulong), &k_nb2));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(cl_ulong), &k_nb3));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(cl_ulong), &v_nb1));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(cl_ulong), &v_nb2));
    CL_CHECK(clSetKernelArg(kernel, 21, sizeof(cl_ulong), &v_nb3));
    CL_CHECK(clSetKernelArg(kernel, 22, sizeof(cl_ulong), &o_nb1));
    CL_CHECK(clSetKernelArg(kernel, 23, sizeof(cl_ulong), &o_nb2));
    CL_CHECK(clSetKernelArg(kernel, 24, sizeof(cl_ulong), &o_nb3));
    CL_CHECK(clSetKernelArg(kernel, 25, sizeof(float),    &max_bias));
    CL_CHECK(clSetKernelArg(kernel, 26, sizeof(float),    &m0));
    CL_CHECK(clSetKernelArg(kernel, 27, sizeof(float),    &m1));
    CL_CHECK(clSetKernelArg(kernel, 28, sizeof(int),      &n_head_log2_val));
    CL_CHECK(clSetKernelArg(kernel, 29, sizeof(float),    &logit_softcap));
    CL_CHECK(clSetKernelArg(kernel, 30, sizeof(int),      &n_head_kv));
    CL_CHECK(clSetKernelArg(kernel, 31, sizeof(cl_mem),   &mask_buffer));
    CL_CHECK(clSetKernelArg(kernel, 32, sizeof(cl_ulong), &offset_mask));
    CL_CHECK(clSetKernelArg(kernel, 33, sizeof(cl_ulong), &mask_nb1));
    CL_CHECK(clSetKernelArg(kernel, 34, sizeof(cl_ulong), &mask_nb2));
    CL_CHECK(clSetKernelArg(kernel, 35, sizeof(cl_ulong), &mask_nb3));
    CL_CHECK(clSetKernelArg(kernel, 36, sizeof(int),      &mask_ne2));
    CL_CHECK(clSetKernelArg(kernel, 37, sizeof(int),      &mask_ne3));
    CL_CHECK(clSetKernelArg(kernel, 38, sizeof(cl_mem),   &sinks_buffer));
    CL_CHECK(clSetKernelArg(kernel, 39, sizeof(cl_ulong), &offset_sinks));
    if (n_q > 1 && is_mixed) {
        CL_CHECK(clSetKernelArg(kernel, 40, sizeof(cl_mem),    &k_pad_buffer));
        CL_CHECK(clSetKernelArg(kernel, 41, sizeof(cl_mem),    &v_pad_buffer));
        CL_CHECK(clSetKernelArg(kernel, 42, sizeof(cl_mem),    &mask_pad_buffer));
        CL_CHECK(clSetKernelArg(kernel, 43, sizeof(cl_mem),    &blk_buffer));
        CL_CHECK(clSetKernelArg(kernel, 44, sizeof(int),       &n_kv_blocks));
        CL_CHECK(clSetKernelArg(kernel, 45, sizeof(cl_ulong),  &mask_pad_nb1));
        CL_CHECK(clSetKernelArg(kernel, 46, sizeof(cl_ulong),  &mask_pad_nb2));
        CL_CHECK(clSetKernelArg(kernel, 47, sizeof(cl_ulong),  &mask_pad_nb3));
    } else if (use_native_q8_0 || use_native_q4_0) {
        // arg 40 = blk classification buffer (NULL disables prepass opt).
        CL_CHECK(clSetKernelArg(kernel, 40, sizeof(cl_mem),    &blk_buffer));
    }

    if (n_q == 1) {
        if (use_local_tile) {
            // Local-tile decode: 3D grid (LT_WG, n_head, n_batch).
            // One WG per (q_idx, q_head, batch); LT_WG=128 lanes per WG
            // co-compute one Q-row's attention via __local tile + tree-reduce.
            const size_t lt_wg = 128;
            size_t local_work_size[]  = { lt_wg, 1, 1 };
            size_t global_work_size[] = { lt_wg, (size_t) n_head, (size_t) n_batch };
            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
        } else {
            // q1_vec dispatches with NSG subgroups
            const size_t q1_wg = backend_ctx->gpu_family == INTEL ? 32 : 64;
            const size_t wg_size = use_q1_vec ? 256 : q1_wg;
            const size_t head_dim_global = use_q1_vec_mq
                ? (size_t)(n_head_kv * n_batch)
                : (size_t)(n_head     * n_batch);
            size_t local_work_size[] = { wg_size, 1 };
            size_t global_work_size[] = { wg_size, head_dim_global };
            backend_ctx->enqueue_ndrange_kernel(kernel, 2, global_work_size, local_work_size, dst);
        }
    } else if (use_native_q8_0 || use_native_q4_0) {
        // Native quant prefill. The split variant may override BLOCK_M
        // (e.g. DK=96 quant uses BM=16).
        const bool use_split = use_native_q8_0 ? use_split_q8_0 : use_split_q4_0;
        int    bm;
        size_t wg_size;
        if (use_split) {
            bm      = use_native_q8_0 ? backend_ctx->fa.f32_q8_0_split_bm.at(dk_dv)
                                      : backend_ctx->fa.f32_q4_0_split_bm.at(dk_dv);
            wg_size = use_native_q8_0 ? backend_ctx->fa.f32_q8_0_split_wg_size.at(dk_dv)
                                      : backend_ctx->fa.f32_q4_0_split_wg_size.at(dk_dv);
        } else {
            bm      = backend_ctx->fa.bm.at(dk_dv);
            wg_size = (size_t) bm;
        }
        size_t local_work_size[]  = { wg_size, 1 };
        size_t global_work_size[] = { (size_t)((n_q + bm - 1) / bm) * wg_size, (size_t)(n_head * n_batch) };
        backend_ctx->enqueue_ndrange_kernel(kernel, 2, global_work_size, local_work_size, dst);
    } else if (use_tile_ksplit) {
        // Split the KV range across work-groups, then reduce the per-split
        // partials with the flash-decoding merge kernel.
        //
        // kv_per_split is rounded UP to a multiple of block_n so a split
        // boundary never lands inside a KV tile: the kernel's blk-class lookup
        // and its ragged-tail kv_pad handling both index by whole tiles, and a
        // mid-tile boundary would misalign them.
        static const int ks_kv_env = []{
            const char * e = getenv("GGML_OPENCL_FA_TILE_KSPLIT_KV");
            return (e && e[0]) ? atoi(e) : 0;
        }();
        const int ks_kv_target = ks_kv_env > 0 ? ks_kv_env : FD_KV_PER_SPLIT_F16;
        int kv_per_split = ((ks_kv_target + block_n - 1) / block_n) * block_n;
        int n_splits     = (n_kv + kv_per_split - 1) / kv_per_split;
        if (n_splits > FD_MAX_SPLITS) {
            n_splits     = FD_MAX_SPLITS;
            kv_per_split = ((n_kv + n_splits - 1) / n_splits + block_n - 1) / block_n * block_n;
            n_splits     = (n_kv + kv_per_split - 1) / kv_per_split;
        }
        if (n_splits < 1) {
            n_splits = 1;
        }

        const int    fa_partial_floats  = 2 + d_head_v;
        const size_t partial_size_bytes =
            (size_t) n_batch * n_head * n_q * n_splits * fa_partial_floats * sizeof(float);

        cl_int err;
        ggml_cl_flash_attn_temp_buffer temp_partial;  // unused when pooling
        cl_mem partial_buffer = NULL;
        const bool ks_pool_on = !backend_ctx->rec_enabled;
        if (ks_pool_on) {
            if (backend_ctx->fa.fd_partial_pool_size < partial_size_bytes) {
                if (backend_ctx->fa.fd_partial_pool != nullptr) {
                    CL_CHECK(clFinish(backend_ctx->queue));
                    CL_CHECK(clReleaseMemObject(backend_ctx->fa.fd_partial_pool));
                    backend_ctx->fa.fd_partial_pool      = nullptr;
                    backend_ctx->fa.fd_partial_pool_size = 0;
                }
                cl_mem grown = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE,
                                              partial_size_bytes, NULL, &err);
                if (err != CL_SUCCESS) {
                    CL_CHECK(clFinish(backend_ctx->queue));
                    grown = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE,
                                           partial_size_bytes, NULL, &err);
                }
                CL_CHECK(err);
                backend_ctx->fa.fd_partial_pool      = grown;
                backend_ctx->fa.fd_partial_pool_size = partial_size_bytes;
            }
            partial_buffer = backend_ctx->fa.fd_partial_pool;
        } else {
            temp_partial.data = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE,
                                               partial_size_bytes, NULL, &err);
            CL_CHECK(err);
            partial_buffer = temp_partial.data;
        }

        CL_CHECK(clSetKernelArg(kernel, 48, sizeof(cl_mem), &partial_buffer));
        CL_CHECK(clSetKernelArg(kernel, 49, sizeof(int),    &n_splits));
        CL_CHECK(clSetKernelArg(kernel, 50, sizeof(int),    &kv_per_split));

        const size_t wg_size = (size_t) wg_size_fa;
        size_t local_work_size[]  = { wg_size, 1, 1 };
        size_t global_work_size[] = { (size_t)((n_q + block_m - 1) / block_m) * wg_size,
                                      (size_t)(n_head * n_batch),
                                      (size_t) n_splits };
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        cl_kernel k_merge = backend_ctx->fa.f32_merge.at(dk_dv);
        int argi = 0;
        CL_CHECK(clSetKernelArg(k_merge, argi++, sizeof(cl_mem),   &partial_buffer));
        CL_CHECK(clSetKernelArg(k_merge, argi++, sizeof(cl_mem),   &extra_o->data_device));
        CL_CHECK(clSetKernelArg(k_merge, argi++, sizeof(cl_ulong), &offset_o));
        CL_CHECK(clSetKernelArg(k_merge, argi++, sizeof(int),      &n_head));
        CL_CHECK(clSetKernelArg(k_merge, argi++, sizeof(int),      &n_splits));
        CL_CHECK(clSetKernelArg(k_merge, argi++, sizeof(cl_ulong), &o_nb1));
        CL_CHECK(clSetKernelArg(k_merge, argi++, sizeof(cl_ulong), &o_nb2));
        CL_CHECK(clSetKernelArg(k_merge, argi++, sizeof(cl_ulong), &o_nb3));
        CL_CHECK(clSetKernelArg(k_merge, argi++, sizeof(cl_mem),   &sinks_buffer));
        CL_CHECK(clSetKernelArg(k_merge, argi++, sizeof(cl_ulong), &offset_sinks));
        CL_CHECK(clSetKernelArg(k_merge, argi++, sizeof(int),      &n_q));

        const size_t merge_wg = (size_t) (d_head_v / 4);
        size_t merge_lws[3] = { merge_wg, 1, 1 };
        size_t merge_gws[3] = { merge_wg, (size_t)(n_head * n_batch), (size_t) n_q };
        backend_ctx->enqueue_ndrange_kernel(k_merge, 3, merge_gws, merge_lws, dst);
    } else {
        // the lmem tile has its own block and workgroup size (LMT_BM, LMT_WG)
        const size_t wg_size = use_tile_lmem ? 128 : (size_t) wg_size_fa;
        const int    bm      = use_tile_lmem ? 32 : block_m;
        size_t local_work_size[] = { wg_size, 1 };
        size_t global_work_size[] = { (size_t)((n_q + bm - 1) / bm) * wg_size, (size_t)(n_head * n_batch) };
        backend_ctx->enqueue_ndrange_kernel(kernel, 2, global_work_size, local_work_size, dst);
    }
}

static void load_cl_kernels_fa_sparse(ggml_backend_opencl_context * backend_ctx) {
    if (backend_ctx->kernels_loaded_fa_sparse) {
        return;
    }
    backend_ctx->kernels_loaded_fa_sparse = true;

#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string kernel_src {
        #include "fa_sparse.cl.h"
    };
#else
    const std::string kernel_src = read_file("fa_sparse.cl");
#endif

    // no fast math: visibility is a test for -inf
    const std::string opts = std::string("-cl-std=CL") + std::to_string(backend_ctx->opencl_c_version.major) + "." +
        std::to_string(backend_ctx->opencl_c_version.minor);
    cl_program prog = build_program_from_source_ex(
        backend_ctx->context, backend_ctx->device, kernel_src.c_str(), opts, /*fatal=*/false, "fa_sparse");
    if (!prog) {
        return;
    }
    cl_int err;
    cl_kernel compact = clCreateKernel(prog, "kernel_fa_sparse_compact", &err);
    if (err != CL_SUCCESS) {
        return;
    }
    cl_kernel gather = clCreateKernel(prog, "kernel_fa_sparse_gather", &err);
    if (err != CL_SUCCESS) {
        return;
    }
    backend_ctx->argsort.kernel_fa_sparse_compact = compact;
    backend_ctx->argsort.kernel_fa_sparse_gather  = gather;
}

// The f16 stand-in of a quantized K or V, rows and heads swapped so that it has the packed
// [dk, n_head_kv, n_kv] order of the KV cache: the f16 KQ GEMM needs it. No data yet.
static ggml_tensor ggml_cl_flash_attn_kv_f16_view(const ggml_tensor * t) {
    ggml_tensor res = *t;
    res.type      = GGML_TYPE_F16;
    res.nb[0]     = sizeof(ggml_fp16_t);
    res.nb[2]     = res.nb[0]*t->ne[0];
    res.nb[1]     = res.nb[2]*t->ne[2];
    res.nb[3]     = res.nb[1]*t->ne[1];
    res.view_src  = nullptr;
    res.view_offs = 0;
    res.extra     = nullptr;
    return res;
}

// Dequantize a q8_0 / q4_0 K and V to f16 once and run the op over the copies. The scratch holds one
// layer's K and V and is reused: the queue is in order.
static void ggml_cl_flash_attn_run_kv_f16(ggml_backend_t backend, const ggml_tensor * q, const ggml_tensor * k, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

    ggml_cl_flash_attn_temp_buffer aos[2], f16[2];
    ggml_tensor_extra_cl extra[2] = {};
    ggml_tensor kv[2];
    for (int i = 0; i < 2; ++i) {
        const ggml_tensor * t = i == 0 ? k : dst->src[2];
        ggml_tensor_extra_cl * extra_t = (ggml_tensor_extra_cl *) t->extra;

        cl_mem   buf = extra_t->data_device;
        cl_ulong off = extra_t->offset + t->view_offs;
        cl_ulong nb1 = t->nb[1], nb2 = t->nb[2], nb3 = t->nb[3];
        ggml_cl_flash_attn_reconstruct_aos(backend_ctx, t, aos[i], buf, off, nb1, nb2, nb3);

        ggml_cl_buffer & scratch = i == 0 ? backend_ctx->prealloc_fa_k16 : backend_ctx->prealloc_fa_v16;
        scratch.allocate(backend_ctx->context, ggml_nelements(t)*sizeof(ggml_fp16_t));
        CL_CHECK(clRetainMemObject(scratch.buffer));
        f16[i].data = scratch.buffer;

        ggml_tensor ts = *t;
        std::swap(ts.ne[1], ts.ne[2]);
        const bool done = ggml_cl_flash_attn_dequant_kv_gpu(backend_ctx, &ts, GGML_TYPE_F16, buf, off, nb2, nb1, nb3,
                                                            f16[i], buf, off, nb2, nb1, nb3);
        GGML_ASSERT(done);

        extra[i].data_device = buf;
        extra[i].offset      = off;
        kv[i]       = ggml_cl_flash_attn_kv_f16_view(t);
        kv[i].extra = &extra[i];
    }

    ggml_tensor dst_f16 = *dst;
    dst_f16.src[1] = &kv[0];
    dst_f16.src[2] = &kv[1];
    ggml_cl_flash_attn(backend, q, &kv[0], &dst_f16);
}

// A prefill batch with a sparse mask over a q8_0 cache: dequantize K and V to f16 once and run the f16
// path, for the same reason as sparse_f16 in ggml_cl_flash_attn_decompose. Costs one layer's K and V in
// f16. Head size 256 only: at 128 the int8 path is faster (512 tokens, n_kv 4096: 29.3 vs 39.7 ms).
// GGML_OPENCL_FA_SPARSE_Q8=0 keeps the int8 path.
static bool ggml_cl_flash_attn_sparse_q8(ggml_backend_t backend, const ggml_tensor * q, const ggml_tensor * k, ggml_tensor * dst) {
    static const bool enabled = !ggml_cl_env_flag_zero("GGML_OPENCL_FA_SPARSE_Q8");
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    if (!enabled || backend_ctx->adreno_gen != ADRENO_GPU_GEN::X2E) {
        return false;
    }

    const ggml_tensor * v    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);
    const int64_t n_q      = q->ne[1];
    if (n_kv_max <= 0 || n_kv_max >= k->ne[1] || mask == nullptr || n_q < 32 || n_q*q->ne[2] <= 32*k->ne[2]) {
        return false;
    }
    if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_Q8_0 || v->type != GGML_TYPE_Q8_0 ||
        k->ne[0] != 256 || v->ne[0] != 256 ||
        q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 ||
        k->nb[0] != ggml_type_size(k->type) || v->nb[0] != ggml_type_size(v->type)) {
        return false;
    }

    ggml_cl_flash_attn_run_kv_f16(backend, q, k, dst);
    return true;
}

// A q4_0 cache has no decomposed path of its own and the fused q4_0 tile dequantizes each block again
// for every group of queries: take the f16 path over a dequantized copy wherever it is decomposed.
// pp512 at depth 2048: X2-90 Qwen3-4B 155 -> 718, 840 Qwen3-1.7B 102 -> 566, X1-85 Qwen3.5-4B 226 -> 380,
// 740 Llama-3.2-3B 50 (CPU) -> 75.
// GGML_OPENCL_FA_DECOMPOSE_Q4=0 keeps the q4_0 tile, 1 takes this path on the other generations too.
bool ggml_cl_fa_decompose_q4_ok(ggml_backend_opencl_context * backend_ctx, const ggml_tensor * op) {
    static const int env = []{
        const char * e = getenv("GGML_OPENCL_FA_DECOMPOSE_Q4");
        return (e && e[0]) ? (atoi(e) != 0 ? 1 : 0) : -1;
    }();
    const bool measured_gen = (backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E ||
                               backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X ||
                               backend_ctx->adreno_gen == ADRENO_GPU_GEN::A7X ||
                               backend_ctx->adreno_gen == ADRENO_GPU_GEN::X1E) && !adreno_art_compiler_quirks(backend_ctx);
    if (env == 0 || (env == -1 && !measured_gen)) {
        return false;
    }
    const ggml_tensor * q = op->src[0];
    const ggml_tensor * k = op->src[1];
    const ggml_tensor * v = op->src[2];
    // a small batch over a short cache does not pay for the copy (8 queries, 256 cells: -8%)
    if (q->ne[1] < 64 && k->ne[1] <= 256) {
        return false;
    }

    if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_Q4_0 || v->type != GGML_TYPE_Q4_0 || q->ne[1] < 2 ||
        q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 ||
        k->nb[0] != ggml_type_size(k->type) || v->nb[0] != ggml_type_size(v->type)) {
        return false;
    }

    ggml_tensor k16 = ggml_cl_flash_attn_kv_f16_view(k);
    ggml_tensor v16 = ggml_cl_flash_attn_kv_f16_view(v);
    ggml_opencl_ensure_fa_pre_kernels(backend_ctx, q->ne[0], v->ne[0]);
    return ggml_cl_flash_attn_decompose(nullptr, backend_ctx, q, &k16, &v16, op->src[3], op->src[4],
                                        const_cast<ggml_tensor *>(op), /*check_only=*/true);
}

static bool ggml_cl_flash_attn_decompose_q4(ggml_backend_t backend, const ggml_tensor * q, const ggml_tensor * k, ggml_tensor * dst) {
    if (!ggml_cl_fa_decompose_q4_ok((ggml_backend_opencl_context *) backend->context, dst)) {
        return false;
    }

    ggml_cl_flash_attn_run_kv_f16(backend, q, k, dst);
    return true;
}

// FLASH_ATTN_EXT with n_kv_max (op param 4): every mask row sees at most n_kv_max cells, so the
// queries together see at most n_q*n_kv_max of them. When that bound is well below n_kv, gather the
// visible cells into dense scratch K/V/mask and run the ordinary kernels over them instead of the
// whole cache. GGML_OPENCL_FA_SPARSE=0 keeps the dense path.
bool ggml_cl_flash_attn_sparse(ggml_backend_t backend, const ggml_tensor * q, const ggml_tensor * k, ggml_tensor * dst) {
    static const bool enabled = []{
        const char * e = getenv("GGML_OPENCL_FA_SPARSE");
        return !(e && e[0] == '0');
    }();
    if (!enabled) {
        return false;
    }

    const ggml_tensor * v    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);
    if (n_kv_max <= 0 || mask == nullptr) {
        return false;
    }
    if (k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 || mask->type != GGML_TYPE_F16) {
        return false;
    }
    // one sequence, rows of whole 8-element chunks with unit element stride
    if (k->ne[3] != 1 || v->ne[3] != 1 || q->ne[3] != 1 || mask->ne[2] != 1 || mask->ne[3] != 1 ||
        k->ne[0] % 8 != 0 || v->ne[0] % 8 != 0 ||
        k->nb[0] != sizeof(ggml_fp16_t) || v->nb[0] != sizeof(ggml_fp16_t) || mask->nb[0] != sizeof(ggml_fp16_t)) {
        return false;
    }

    const int64_t n_kv = k->ne[1];
    const int64_t n_q  = q->ne[1];
    // padded to a multiple of 256 so the dense kernels see a well-shaped KV length
    const int64_t cap  = (std::min<int64_t>(n_kv, n_q*int64_t(n_kv_max)) + 255) / 256 * 256;
    if (2*cap > n_kv) {
        return false;
    }

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    load_cl_kernels_fa_sparse(backend_ctx);
    if (backend_ctx->argsort.kernel_fa_sparse_compact == nullptr || backend_ctx->argsort.kernel_fa_sparse_gather == nullptr) {
        return false;
    }

    const int64_t dk       = k->ne[0];
    const int64_t dv       = v->ne[0];
    const int64_t n_hkv    = k->ne[2];
    const int64_t n_mrows  = mask->ne[1];

    // scratch layout: count | idx[cap] | K [dk, cap, n_hkv] | V [dv, cap, n_hkv] | mask [cap, n_mrows]
    const size_t align   = 4096; // covers CL_DEVICE_MEM_BASE_ADDR_ALIGN for sub-buffer origins
    const size_t off_idx = align;
    const size_t off_k   = GGML_PAD(off_idx + cap*sizeof(int32_t), align);
    const size_t off_v   = GGML_PAD(off_k + cap*dk*n_hkv*sizeof(ggml_fp16_t), align);
    const size_t off_m   = GGML_PAD(off_v + cap*dv*n_hkv*sizeof(ggml_fp16_t), align);
    const size_t total   = off_m + cap*n_mrows*sizeof(ggml_fp16_t);

    backend_ctx->prealloc_fa_sparse.allocate(backend_ctx->context, total);
    cl_mem scratch = backend_ctx->prealloc_fa_sparse.buffer;

    // sub-buffers keep the kernels' pointer arithmetic local; origins honour the device alignment
    auto sub = [&](size_t off, size_t size) {
        cl_buffer_region region = { off, size };
        cl_int err;
        cl_mem m = clCreateSubBuffer(scratch, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
        CL_CHECK(err);
        return m;
    };
    cl_mem m_count = sub(0,       sizeof(int32_t));
    cl_mem m_idx   = sub(off_idx, cap*sizeof(int32_t));
    cl_mem m_k     = sub(off_k,   cap*dk*n_hkv*sizeof(ggml_fp16_t));
    cl_mem m_v     = sub(off_v,   cap*dv*n_hkv*sizeof(ggml_fp16_t));
    cl_mem m_m     = sub(off_m,   cap*n_mrows*sizeof(ggml_fp16_t));

    const cl_int zero = 0;
    CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, m_count, &zero, sizeof(zero), 0, sizeof(zero), 0, NULL, NULL));

    ggml_tensor_extra_cl * extrak = (ggml_tensor_extra_cl *) k->extra;
    ggml_tensor_extra_cl * extrav = (ggml_tensor_extra_cl *) v->extra;
    ggml_tensor_extra_cl * extram = (ggml_tensor_extra_cl *) mask->extra;
    cl_ulong offk = extrak->offset + k->view_offs;
    cl_ulong offv = extrav->offset + v->view_offs;
    cl_ulong offm = extram->offset + mask->view_offs;

    {
        cl_kernel kernel = backend_ctx->argsort.kernel_fa_sparse_compact;
        const int      n_kv_i = (int) n_kv;
        const int      n_q_i  = (int) n_q;
        const int      cap_i  = (int) cap;
        const cl_ulong nbm1   = mask->nb[1];
        int i = 0;
        CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &extram->data_device));
        CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &offm));
        CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &m_idx));
        CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &m_count));
        CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),      &n_kv_i));
        CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),      &n_q_i));
        CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &nbm1));
        CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),      &cap_i));
        size_t gws[] = { (size_t) (n_kv + 63) / 64 * 64 };
        size_t lws[] = { 64 };
        backend_ctx->enqueue_ndrange_kernel(kernel, 1, gws, lws, dst);
    }
    {
        cl_kernel kernel = backend_ctx->argsort.kernel_fa_sparse_gather;
        const int      dk8      = (int) (dk/8);
        const int      dv8      = (int) (dv/8);
        const int      cap_i    = (int) cap;
        const int      n_mrow_i = (int) n_mrows;
        const cl_ulong nbk1 = k->nb[1], nbk2 = k->nb[2];
        const cl_ulong nbv1 = v->nb[1], nbv2 = v->nb[2];
        const cl_ulong nbm1 = mask->nb[1];
        int i = 0;
        CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &extrak->data_device));
        CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &offk));
        CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &extrav->data_device));
        CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &offv));
        CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &extram->data_device));
        CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &offm));
        CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &m_idx));
        CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &m_count));
        CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &m_k));
        CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &m_v));
        CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &m_m));
        CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),      &dk8));
        CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),      &dv8));
        CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),      &cap_i));
        CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),      &n_mrow_i));
        CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &nbk1));
        CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &nbk2));
        CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &nbv1));
        CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &nbv2));
        CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &nbm1));
        size_t gws[] = { (size_t) std::max(dk8, dv8), (size_t) cap, (size_t) n_hkv };
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, gws, nullptr, dst);
    }

    // dense stand-ins over the gathered cells; they share the originals' types and backend buffer
    ggml_tensor_extra_cl extra_kc = {}, extra_vc = {}, extra_mc = {};
    extra_kc.data_device = m_k;
    extra_vc.data_device = m_v;
    extra_mc.data_device = m_m;

    ggml_tensor kc = *k;
    kc.ne[1] = cap;
    kc.nb[1] = dk*sizeof(ggml_fp16_t);
    kc.nb[2] = kc.nb[1]*cap;
    kc.nb[3] = kc.nb[2]*n_hkv;
    kc.view_src = nullptr;
    kc.view_offs = 0;
    kc.extra = &extra_kc;

    ggml_tensor vc = *v;
    vc.ne[1] = cap;
    vc.nb[1] = dv*sizeof(ggml_fp16_t);
    vc.nb[2] = vc.nb[1]*cap;
    vc.nb[3] = vc.nb[2]*n_hkv;
    vc.view_src = nullptr;
    vc.view_offs = 0;
    vc.extra = &extra_vc;

    ggml_tensor mc = *mask;
    mc.ne[0] = cap;
    mc.nb[1] = cap*sizeof(ggml_fp16_t);
    mc.nb[2] = mc.nb[1]*n_mrows;
    mc.nb[3] = mc.nb[2];
    mc.view_src = nullptr;
    mc.view_offs = 0;
    mc.extra = &extra_mc;

    ggml_tensor dst_c = *dst;
    dst_c.src[1] = &kc;
    dst_c.src[2] = &vc;
    dst_c.src[3] = &mc;
    ggml_set_op_params_i32(&dst_c, 4, 0);

    ggml_cl_flash_attn(backend, q, &kc, &dst_c);

    // the queue keeps the sub-buffers alive until the kernels that use them have run
    CL_CHECK(clReleaseMemObject(m_count));
    CL_CHECK(clReleaseMemObject(m_idx));
    CL_CHECK(clReleaseMemObject(m_k));
    CL_CHECK(clReleaseMemObject(m_v));
    CL_CHECK(clReleaseMemObject(m_m));
    return true;
}
