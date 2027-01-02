#include "../cl-common.h"
#include "../ops.h"

#include <climits>

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS

// Cooperative-matrix (cl_qcom_kernel_cooperative_matrix) GEMMs for the Adreno 850 (upstream #32686).
// GGML_OPENCL_COOPMAT=0 skips loading them, which also keeps the weight layout used without them.
static void load_cl_kernels_coopmat(ggml_backend_opencl_context * backend_ctx) {
    if (backend_ctx->gpu_family != GPU_FAMILY::ADRENO || !strstr(backend_ctx->device_name.c_str(), "850")) {
        return;
    }
    const char * env = getenv("GGML_OPENCL_COOPMAT");
    if (env != nullptr && env[0] != '\0' && atoi(env) == 0) {
        return;
    }

    cl_int err;
    const std::string opts = "-cl-std=CL" + std::to_string(backend_ctx->opencl_c_version.major) + "." +
                             std::to_string(backend_ctx->opencl_c_version.minor) + " -qcom-ray-tracing-kernel" +
                             (backend_ctx->adreno_use_large_buffer ? " -qcom-enable-large-buffer" : "");
    // q8_0 is built without the ray-tracing flag (6.6 vs 8.0-8.5 ms at 4096x512x14336)
    const std::string opts_nort = "-cl-std=CL" + std::to_string(backend_ctx->opencl_c_version.major) + "." +
                                  std::to_string(backend_ctx->opencl_c_version.minor) +
                                  (backend_ctx->adreno_use_large_buffer ? " -qcom-enable-large-buffer" : "");

    // pack_b_f16_coopmat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "pack_b_f16_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("pack_b_f16_coopmat.cl");
#endif
        cl_program prog = build_program_from_source_ex(backend_ctx->context, backend_ctx->device, kernel_src.c_str(), opts, false);
        if (!prog) {
            return;
        }
        CL_CHECK((backend_ctx->mul_mat.kernel_pack_b_f16_coopmat = clCreateKernel(prog, "kernel_pack_b_f16_coopmat", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_q8_0_flat_to_ns_pad = clCreateKernel(prog, "kernel_q8_0_flat_to_ns_pad", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_q8_0_flat_to_ns_pad_d = clCreateKernel(prog, "kernel_q8_0_flat_to_ns_pad_d", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_copy_rows_unpad_f32 = clCreateKernel(prog, "kernel_copy_rows_unpad_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        prog = build_program_from_source(backend_ctx, kernel_src.c_str(), opts + " -DPACK_CLAMP", false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat.kernel_pack_b_f16_coopmat_clamp = clCreateKernel(prog, "kernel_pack_b_f16_coopmat_clamp", &err), err));
            CL_CHECK(clReleaseProgram(prog));
        }
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q4_0_f32_coopmat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q4_0_f32_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q4_0_f32_coopmat.cl");
#endif
        cl_program prog = build_program_from_source_ex(backend_ctx->context, backend_ctx->device, kernel_src.c_str(), opts, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_coopmat = clCreateKernel(prog, "kernel_gemm_noshuffle_q4_0_f32_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
        // the same kernel reading the 16-bit transposed quants of the plain Q4_0 layout, so that loading
        // coopmat does not move Q4_0 weights to the binary layout (decode keeps the plain GEMV)
        cl_program prog16 = build_program_from_source_ex(backend_ctx->context, backend_ctx->device, kernel_src.c_str(), opts + " -DQ40_Q16", false);
        if (prog16) {
            CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_coopmat_q16 = clCreateKernel(prog16, "kernel_gemm_noshuffle_q4_0_f32_coopmat_q16", &err), err));
            CL_CHECK(clReleaseProgram(prog16));
            GGML_LOG_CONT(".");
        }
    }

    // gemm_noshuffle_q4_1_f32_coopmat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q4_1_f32_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q4_1_f32_coopmat.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), opts, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_1_f32_coopmat = clCreateKernel(prog, "kernel_gemm_noshuffle_q4_1_f32_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
        // again without the ray-tracing flag, for the row counts that are slower with it
        cl_program prog_nort = build_program_from_source_ex(backend_ctx->context, backend_ctx->device, kernel_src.c_str(), opts_nort, false);
        if (prog_nort) {
            CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_1_f32_coopmat_nort = clCreateKernel(prog_nort, "kernel_gemm_noshuffle_q4_1_f32_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog_nort));
            GGML_LOG_CONT(".");
        }
    }

    // gemm_noshuffle_q5_0_f32_coopmat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q5_0_f32_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q5_0_f32_coopmat.cl");
#endif
        cl_program prog = build_program_from_source_ex(backend_ctx->context, backend_ctx->device, kernel_src.c_str(), opts, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_0_f32_coopmat = clCreateKernel(prog, "kernel_gemm_noshuffle_q5_0_f32_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
    }

    // gemm_noshuffle_q8_0_f32_coopmat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q8_0_f32_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q8_0_f32_coopmat.cl");
#endif
        cl_program prog = build_program_from_source_ex(backend_ctx->context, backend_ctx->device, kernel_src.c_str(), opts_nort, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_coopmat = clCreateKernel(prog, "kernel_gemm_noshuffle_q8_0_f32_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
        // again with 32 of K per iteration, for wide matrices
        cl_program prog_k32 = build_program_from_source(backend_ctx, kernel_src.c_str(), opts_nort + " -DQ8_K32", false);
        if (prog_k32) {
            CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_coopmat_k32 = clCreateKernel(prog_k32, "kernel_gemm_noshuffle_q8_0_f32_coopmat_k32", &err), err));
            CL_CHECK(clReleaseProgram(prog_k32));
            GGML_LOG_CONT(".");
        }
    }

    // gemm_noshuffle_q4_k_f32_coopmat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q4_k_f32_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q4_k_f32_coopmat.cl");
#endif
        cl_program prog = build_program_from_source_ex(backend_ctx->context, backend_ctx->device, kernel_src.c_str(), opts, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_coopmat = clCreateKernel(prog, "kernel_gemm_noshuffle_q4_k_f32_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
        // the same kernel reading the 16-bit transposed quants of the plain Q4_K layout, so that loading
        // coopmat does not move Q4_K weights to the binary layout (decode keeps its GEMV and fused GLU kernels)
        cl_program prog16 = build_program_from_source(backend_ctx, kernel_src.c_str(), opts + " -DQ4K_Q16", false);
        if (prog16) {
            CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_coopmat_q16 = clCreateKernel(prog16, "kernel_gemm_noshuffle_q4_k_f32_coopmat_q16", &err), err));
            CL_CHECK(clReleaseProgram(prog16));
            GGML_LOG_CONT(".");
        }
        // both layouts again with 128 of K per iteration, for short batches of narrow matrices
        cl_program prog_k128 = build_program_from_source(backend_ctx, kernel_src.c_str(), opts + " -DQ4K_K128", false);
        if (prog_k128) {
            CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_coopmat_k128 = clCreateKernel(prog_k128, "kernel_gemm_noshuffle_q4_k_f32_coopmat_k128", &err), err));
            CL_CHECK(clReleaseProgram(prog_k128));
            GGML_LOG_CONT(".");
        }
        cl_program prog16_k128 = build_program_from_source(backend_ctx, kernel_src.c_str(), opts + " -DQ4K_Q16 -DQ4K_K128", false);
        if (prog16_k128) {
            CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_coopmat_q16_k128 = clCreateKernel(prog16_k128, "kernel_gemm_noshuffle_q4_k_f32_coopmat_q16_k128", &err), err));
            CL_CHECK(clReleaseProgram(prog16_k128));
            GGML_LOG_CONT(".");
        }
    }

    // mul_mm_f16_f32_attn_coopmat (attention KQ / KQV)
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_f16_f32_attn_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_f16_f32_attn_coopmat.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), opts, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat.kernel_pack_b_f16_attn_coopmat = clCreateKernel(prog, "kernel_pack_b_f16_attn_coopmat", &err), err));
            CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_f16_f32_attn_coopmat = clCreateKernel(prog, "kernel_mul_mm_f16_f32_attn_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
    }

    // flash_attn_coopmat (fused FA, DK = DV = 64, 128, 256, 512; f16, q8_0 or q4_0 K/V; 80, 96, 112 (80, 112 f16) on the 128
    // tile); GGML_OPENCL_FA_COOPMAT=0 skips it, GGML_OPENCL_FA_COOPMAT_HD=128,256 (say) builds only those head sizes.
    // The softmax is exp-bound, -cl-fast-relaxed-math is 1.6x at the same error.
    if (const char * e = getenv("GGML_OPENCL_FA_COOPMAT"); !(e && e[0] == '0')) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "flash_attn_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("flash_attn_coopmat.cl");
#endif
        const char * hd_env = getenv("GGML_OPENCL_FA_COOPMAT_HD");
        static const char * kv_defs[3] = { "", " -DFA_KV_Q8_0", " -DFA_KV_Q4_0" };
        // same order as ggml_cl_fa_coopmat_hd_idx
        static const int hds[11][2] = { { 64, 64 }, { 128, 128 }, { 256, 256 }, { 512, 512 }, { 80, 80 }, { 96, 96 }, { 112, 112 },
                                        { 96, 64 }, { 192, 128 }, { 320, 256 }, { 576, 512 } };
        for (int i = 0; i < 33; i++) {
            const int ti = i / 11, hi = i % 11;
            const int hd = hds[hi][0], dv = hds[hi][1];
            if (hd_env && !strstr(hd_env, std::to_string(hd).c_str())) {
                continue;
            }
            // f16 DK 512: only the int8 prefill build below, the rest goes to the generic kernels
            const bool i8_only = ti == 0 && hd == 512;
            if (ti != 0 && (hi == 4 || hi == 6)) {
                continue; // 80, 112: f16 K/V only (not a whole number of q8_0 / q4_0 blocks)
            }
            auto & fk = backend_ctx->fa.fa_coopmat[ti][hi];
            // 80, 96, 112 run on the 128 tile
            const int dk = hd % 64 == 0 ? hd : 128;
            const std::string hopts = opts + " -cl-fast-relaxed-math" + kv_defs[ti] + " -DDK=" + std::to_string(dk) +
                (dk != hd ? " -DDR=" + std::to_string(hd) : "") + (dv != hd ? " -DDVO=" + std::to_string(dv) : "");
            auto build = [&](const char * defs, cl_kernel * kn, cl_kernel * kr, cl_kernel * kv = nullptr, cl_kernel * kd = nullptr) {
                if (i8_only) {
                    return;
                }
                cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), hopts + defs, false);
                if (!prog) {
                    return;
                }
                CL_CHECK((*kn = clCreateKernel(prog, "kernel_fa_coopmat", &err), err));
                if (kr) {
                    CL_CHECK((*kr = clCreateKernel(prog, "kernel_fa_coopmat_reduce", &err), err));
                }
                if (kv) {
                    CL_CHECK((*kv = clCreateKernel(prog, "kernel_fa_vec_dec", &err), err));
                }
                if (kv && backend_ctx->fa_cm_mask_pad == nullptr) {
                    CL_CHECK((backend_ctx->fa_cm_mask_pad = clCreateKernel(prog, "kernel_fa_mask_pad", &err), err));
                }
                if (kd) {
                    CL_CHECK((*kd = clCreateKernel(prog, "kernel_fa_coopmat_deq", &err), err));
                }
                if (getenv("GGML_OPENCL_FA_COOPMAT_STATS")) {
                    // private memory is scratch (spills), not the register count
                    cl_ulong pm = 0, lm = 0;
                    clGetKernelWorkGroupInfo(*kn, backend_ctx->device, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof(pm), &pm, NULL);
                    clGetKernelWorkGroupInfo(*kn, backend_ctx->device, CL_KERNEL_LOCAL_MEM_SIZE,   sizeof(lm), &lm, NULL);
                    GGML_LOG_INFO("\nggml_opencl: coopmat FA hd %d%s%s: private %llu, local %llu\n", hd, kv_defs[ti], defs,
                                  (unsigned long long) pm, (unsigned long long) lm);
                }
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            };
            // DV 512 with f16 K/V (MLA 576/512): the 4 DV waves share one S instead of each computing Q.K over
            // all 576 dims. Youtu-LLM-2B pp512 @ d4096 on the 850: 121 -> 181 t/s
            fk.shared_s = ti == 0 && dv == 512;
            const char * shs = fk.shared_s ? " -DFA_SHARED_S" : "";
            // head 64 with f16 K/V: the prefill build takes a KV length that is not a multiple of 64 and skips a missing mask (encoders)
            const std::string pls = std::string(shs) + (ti == 0 && hi == 0 ? " -DFA_KV_TAIL -DFA_OPT_MASK" : "");
            build(pls.c_str(), &fk.plain, &fk.reduce, dk <= 128 ? &fk.vec : nullptr, &fk.deq);
            // small-batch build (decode / spec verify): P streamed one chunk at a time into P.V
            build((std::string(" -DFA_STREAM_P") + shs).c_str(), &fk.sb, nullptr);
            // K/V row lists (llama-server's unified KV cache): K and V rows gathered through kv_rows
            if (ti == 0 && hi < 3) {
                build(" -DFA_KV_ROWS", &fk.rows, nullptr);
                build(" -DFA_STREAM_P -DFA_KV_ROWS", &fk.sb_rows, nullptr);
            }
            if (hd == 256) {
                build(" -DFA_DV_SPLIT", &fk.prefill, nullptr);
            }
            // int8 Q K^T variant, GGML_OPENCL_FA_COOPMAT_I8=0 disables it
            if (ggml_cl_fa_coopmat_i8_enabled() && ti == 0 && dv == hd && (hd == 96 || hd == 128 || hd == 256 || hd == 512)) {
                cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(),
                    hopts + " -DFA_QK_I8" + (hd == 256 ? " -DFA_DV_SPLIT" : ""), false);
                if (prog) {
                    // DK 512 reads Q as int8 rows
                    const char * pre_names[5] = { "kernel_fa_i8_kstat", "kernel_fa_i8_qstat", "kernel_fa_i8_gain",
                                                  "kernel_fa_i8_kpack", hd == 512 ? "kernel_fa_i8_qpack" : "kernel_fa_i8_qgain" };
                    CL_CHECK((fk.i8 = clCreateKernel(prog, "kernel_fa_coopmat", &err), err));
                    if (!fk.deq) {
                        CL_CHECK((fk.deq = clCreateKernel(prog, "kernel_fa_coopmat_deq", &err), err));
                    }
                    for (int pi = 0; pi < 5; pi++) {
                        CL_CHECK((fk.i8_pre[pi] = clCreateKernel(prog, pre_names[pi], &err), err));
                    }
                    CL_CHECK(clReleaseProgram(prog));
                    GGML_LOG_CONT(".");
                }
            }
            fk.ndv = dv == 512 ? 4 : 1;
        }
    }

    // gemm_noshuffle_q5_k_f32_coopmat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q5_k_f32_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q5_k_f32_coopmat.cl");
#endif
        cl_program prog = build_program_from_source_ex(backend_ctx->context, backend_ctx->device, kernel_src.c_str(), opts, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_coopmat = clCreateKernel(prog, "kernel_gemm_noshuffle_q5_k_f32_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
    }

    // gemm_noshuffle_q6_k_f32_coopmat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q6_k_f32_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q6_k_f32_coopmat.cl");
#endif
        cl_program prog = build_program_from_source_ex(backend_ctx->context, backend_ctx->device, kernel_src.c_str(), opts, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_f32_coopmat = clCreateKernel(prog, "kernel_gemm_noshuffle_q6_k_f32_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
        // again without the ray-tracing flag, for long batches of wide matrices
        cl_program prog_nort = build_program_from_source_ex(backend_ctx->context, backend_ctx->device, kernel_src.c_str(), opts_nort, false);
        if (prog_nort) {
            CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_f32_coopmat_nort = clCreateKernel(prog_nort, "kernel_gemm_noshuffle_q6_k_f32_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog_nort));
            GGML_LOG_CONT(".");
        }
    }
    GGML_LOG_CONT("[coopmat]");

    // MoE GEMM v2 (gemm_moe_f32_ns_coopmat2.cl): A from registers, f16 dequant, scales per super-block.
    // A type whose v2 build fails falls back to its *_f32_ns_coopmat kernel below. GGML_OPENCL_MOE_COOPMAT_V2=0 turns v2 off.
    backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_f32_ns_coopmat = nullptr;
    backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_f32_ns_coopmat  = nullptr;
    backend_ctx->mul_mat_id.kernel_gemm_moe_q5_0_f32_ns_coopmat  = nullptr;
    backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_f32_ns_coopmat  = nullptr;
    backend_ctx->mul_mat_id.kernel_gemm_moe_q5_k_f32_ns_coopmat  = nullptr;
    backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_f32_ns_coopmat  = nullptr;
    backend_ctx->mul_mat_id.kernel_gemm_moe_q8_0_f32_ns_coopmat  = nullptr;
    static const char * moe_coopmat_v2_env = getenv("GGML_OPENCL_MOE_COOPMAT_V2");
    if (moe_coopmat_v2_env == nullptr || atoi(moe_coopmat_v2_env) != 0) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_f32_ns_coopmat2.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_f32_ns_coopmat2.cl");
#endif
        struct { const char * def; const char * name; cl_kernel * k; } v2[] = {
            { "T_Q4_0",  "kernel_gemm_moe_q4_0_f32_ns_coopmat2",  &backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_f32_ns_coopmat  },
            { "T_Q5_0",  "kernel_gemm_moe_q5_0_f32_ns_coopmat2",  &backend_ctx->mul_mat_id.kernel_gemm_moe_q5_0_f32_ns_coopmat  },
            { "T_Q4_K",  "kernel_gemm_moe_q4_k_f32_ns_coopmat2",  &backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_f32_ns_coopmat  },
            { "T_Q5_K",  "kernel_gemm_moe_q5_k_f32_ns_coopmat2",  &backend_ctx->mul_mat_id.kernel_gemm_moe_q5_k_f32_ns_coopmat  },
            { "T_Q6_K",  "kernel_gemm_moe_q6_k_f32_ns_coopmat2",  &backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_f32_ns_coopmat  },
            { "T_MXFP4", "kernel_gemm_moe_mxfp4_f32_ns_coopmat2", &backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_f32_ns_coopmat },
            { "T_Q8_0",  "kernel_gemm_moe_q8_0_f32_ns_coopmat2",  &backend_ctx->mul_mat_id.kernel_gemm_moe_q8_0_f32_ns_coopmat  },
        };
        for (auto & e : v2) {
            const std::string opts = std::string(" -cl-std=CL3.0 -qcom-ray-tracing-kernel -qcom-disable-promote-pointer-to-texture -D") + e.def;
            cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), opts, false);
            if (prog) {
                CL_CHECK((*e.k = clCreateKernel(prog, e.name, &err), err));
                backend_ctx->mul_mat.moe_coopmat_v2[*e.k] = true;
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_mxfp4_f32_ns_coopmat
    // built only on A850 (see the check above), a failed build is not fatal.
    if (backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_f32_ns_coopmat == nullptr) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_mxfp4_f32_ns_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_mxfp4_f32_ns_coopmat.cl");
#endif
        // the router buffers are sub-buffers; read through texture promotion they give wrong values
        std::string coopmat_opts =
            " -cl-std=CL3.0 "
            " -qcom-ray-tracing-kernel "
            " -qcom-disable-promote-pointer-to-texture ";

        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), coopmat_opts, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_f32_ns_coopmat = clCreateKernel(prog, "kernel_gemm_moe_mxfp4_f32_ns_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
    }
    // gemm_moe_mxfp4_f32_ns_coopmat_rp: the same GEMM with A dequantized into registers and a packed B,
    // in its own program for the reason given in the kernel source
    backend_ctx->mul_mat.kernel_gemm_moe_mxfp4_f32_ns_coopmat_rp = nullptr;
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_mxfp4_f32_ns_coopmat_rp.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_mxfp4_f32_ns_coopmat_rp.cl");
#endif
        std::string coopmat_opts =
            " -cl-std=CL3.0 "
            " -qcom-ray-tracing-kernel "
            " -qcom-disable-promote-pointer-to-texture ";

        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), coopmat_opts, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat.kernel_gemm_moe_mxfp4_f32_ns_coopmat_rp = clCreateKernel(prog, "kernel_gemm_moe_mxfp4_f32_ns_coopmat_rp", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
    }
    // gemm_moe_q4_0_f32_ns_coopmat, same options as the mxfp4 one
    if (backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_f32_ns_coopmat == nullptr) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q4_0_f32_ns_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q4_0_f32_ns_coopmat.cl");
#endif
        std::string q4_0_coopmat_opts =
            " -cl-std=CL3.0 "
            " -qcom-ray-tracing-kernel "
            " -qcom-disable-promote-pointer-to-texture ";

        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), q4_0_coopmat_opts, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_f32_ns_coopmat = clCreateKernel(prog, "kernel_gemm_moe_q4_0_f32_ns_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
        // the same kernel with A from registers and a packed B (MOE_RP in the source)
        cl_program prog_rp = backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_f32_ns_coopmat ? build_program_from_source(backend_ctx, kernel_src.c_str(), q4_0_coopmat_opts + " -DMOE_RP", false) : nullptr;
        if (prog_rp) {
            cl_kernel k_rp = clCreateKernel(prog_rp, "kernel_gemm_moe_q4_0_f32_ns_coopmat", &err);
            CL_CHECK(err);
            backend_ctx->mul_mat.moe_coopmat_rp[backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_f32_ns_coopmat] = k_rp;
            CL_CHECK(clReleaseProgram(prog_rp));
            GGML_LOG_CONT(".");
        }
    }

    // gemm_moe_q4_1_f32_ns_coopmat, same options as the mxfp4 one
    backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_f32_ns_coopmat = nullptr;
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q4_1_f32_ns_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q4_1_f32_ns_coopmat.cl");
#endif
        std::string q4_1_coopmat_opts =
            " -cl-std=CL3.0 "
            " -qcom-ray-tracing-kernel "
            " -qcom-disable-promote-pointer-to-texture ";

        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), q4_1_coopmat_opts, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_f32_ns_coopmat = clCreateKernel(prog, "kernel_gemm_moe_q4_1_f32_ns_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
        // the same kernel with A from registers and a packed B (MOE_RP in the source)
        cl_program prog_rp = backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_f32_ns_coopmat ? build_program_from_source(backend_ctx, kernel_src.c_str(), q4_1_coopmat_opts + " -DMOE_RP", false) : nullptr;
        if (prog_rp) {
            cl_kernel k_rp = clCreateKernel(prog_rp, "kernel_gemm_moe_q4_1_f32_ns_coopmat", &err);
            CL_CHECK(err);
            backend_ctx->mul_mat.moe_coopmat_rp[backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_f32_ns_coopmat] = k_rp;
            CL_CHECK(clReleaseProgram(prog_rp));
            GGML_LOG_CONT(".");
        }
    }

    // gemm_moe_q5_0_f32_ns_coopmat, same options as the mxfp4 one
    if (backend_ctx->mul_mat_id.kernel_gemm_moe_q5_0_f32_ns_coopmat == nullptr) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q5_0_f32_ns_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q5_0_f32_ns_coopmat.cl");
#endif
        std::string q5_0_coopmat_opts =
            " -cl-std=CL3.0 "
            " -qcom-ray-tracing-kernel "
            " -qcom-disable-promote-pointer-to-texture ";

        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), q5_0_coopmat_opts, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q5_0_f32_ns_coopmat = clCreateKernel(prog, "kernel_gemm_moe_q5_0_f32_ns_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
        // the same kernel with A from registers and a packed B (MOE_RP in the source)
        cl_program prog_rp = backend_ctx->mul_mat_id.kernel_gemm_moe_q5_0_f32_ns_coopmat ? build_program_from_source(backend_ctx, kernel_src.c_str(), q5_0_coopmat_opts + " -DMOE_RP", false) : nullptr;
        if (prog_rp) {
            cl_kernel k_rp = clCreateKernel(prog_rp, "kernel_gemm_moe_q5_0_f32_ns_coopmat", &err);
            CL_CHECK(err);
            backend_ctx->mul_mat.moe_coopmat_rp[backend_ctx->mul_mat_id.kernel_gemm_moe_q5_0_f32_ns_coopmat] = k_rp;
            CL_CHECK(clReleaseProgram(prog_rp));
            GGML_LOG_CONT(".");
        }
    }

    // gemm_moe_q5_1_f32_ns_coopmat, same options as the mxfp4 one
    backend_ctx->mul_mat_id.kernel_gemm_moe_q5_1_f32_ns_coopmat = nullptr;
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q5_1_f32_ns_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q5_1_f32_ns_coopmat.cl");
#endif
        std::string q5_1_coopmat_opts =
            " -cl-std=CL3.0 "
            " -qcom-ray-tracing-kernel "
            " -qcom-disable-promote-pointer-to-texture ";

        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), q5_1_coopmat_opts, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q5_1_f32_ns_coopmat = clCreateKernel(prog, "kernel_gemm_moe_q5_1_f32_ns_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
        // the same kernel with A from registers and a packed B (MOE_RP in the source)
        cl_program prog_rp = backend_ctx->mul_mat_id.kernel_gemm_moe_q5_1_f32_ns_coopmat ? build_program_from_source(backend_ctx, kernel_src.c_str(), q5_1_coopmat_opts + " -DMOE_RP", false) : nullptr;
        if (prog_rp) {
            cl_kernel k_rp = clCreateKernel(prog_rp, "kernel_gemm_moe_q5_1_f32_ns_coopmat", &err);
            CL_CHECK(err);
            backend_ctx->mul_mat.moe_coopmat_rp[backend_ctx->mul_mat_id.kernel_gemm_moe_q5_1_f32_ns_coopmat] = k_rp;
            CL_CHECK(clReleaseProgram(prog_rp));
            GGML_LOG_CONT(".");
        }
    }

    // gemm_moe_q4_k_f32_ns_coopmat, same options as the mxfp4 one
    if (backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_f32_ns_coopmat == nullptr) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q4_k_f32_ns_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q4_k_f32_ns_coopmat.cl");
#endif
        std::string q4_k_coopmat_opts =
            " -cl-std=CL3.0 "
            " -qcom-ray-tracing-kernel "
            " -qcom-disable-promote-pointer-to-texture ";

        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), q4_k_coopmat_opts, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_f32_ns_coopmat = clCreateKernel(prog, "kernel_gemm_moe_q4_k_f32_ns_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
        // the same kernel with A from registers and a packed B (MOE_RP in the source)
        cl_program prog_rp = backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_f32_ns_coopmat ? build_program_from_source(backend_ctx, kernel_src.c_str(), q4_k_coopmat_opts + " -DMOE_RP", false) : nullptr;
        if (prog_rp) {
            cl_kernel k_rp = clCreateKernel(prog_rp, "kernel_gemm_moe_q4_k_f32_ns_coopmat", &err);
            CL_CHECK(err);
            backend_ctx->mul_mat.moe_coopmat_rp[backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_f32_ns_coopmat] = k_rp;
            CL_CHECK(clReleaseProgram(prog_rp));
            GGML_LOG_CONT(".");
        }
    }

    // gemm_moe_q5_k_f32_ns_coopmat, same options as the mxfp4 one
    if (backend_ctx->mul_mat_id.kernel_gemm_moe_q5_k_f32_ns_coopmat == nullptr) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q5_k_f32_ns_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q5_k_f32_ns_coopmat.cl");
#endif
        std::string q5_k_coopmat_opts =
            " -cl-std=CL3.0 "
            " -qcom-ray-tracing-kernel "
            " -qcom-disable-promote-pointer-to-texture ";

        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), q5_k_coopmat_opts, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q5_k_f32_ns_coopmat = clCreateKernel(prog, "kernel_gemm_moe_q5_k_f32_ns_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
        // the same kernel with A from registers and a packed B (MOE_RP in the source)
        cl_program prog_rp = backend_ctx->mul_mat_id.kernel_gemm_moe_q5_k_f32_ns_coopmat ? build_program_from_source(backend_ctx, kernel_src.c_str(), q5_k_coopmat_opts + " -DMOE_RP", false) : nullptr;
        if (prog_rp) {
            cl_kernel k_rp = clCreateKernel(prog_rp, "kernel_gemm_moe_q5_k_f32_ns_coopmat", &err);
            CL_CHECK(err);
            backend_ctx->mul_mat.moe_coopmat_rp[backend_ctx->mul_mat_id.kernel_gemm_moe_q5_k_f32_ns_coopmat] = k_rp;
            CL_CHECK(clReleaseProgram(prog_rp));
            GGML_LOG_CONT(".");
        }
    }

    // gemm_moe_q6_k_f32_ns_coopmat, same options as the mxfp4 one
    if (backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_f32_ns_coopmat == nullptr) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q6_k_f32_ns_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q6_k_f32_ns_coopmat.cl");
#endif
        std::string q6_k_coopmat_opts =
            " -cl-std=CL3.0 "
            " -qcom-ray-tracing-kernel "
            " -qcom-disable-promote-pointer-to-texture ";

        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), q6_k_coopmat_opts, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_f32_ns_coopmat = clCreateKernel(prog, "kernel_gemm_moe_q6_k_f32_ns_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
        // the same kernel with A from registers and a packed B (MOE_RP in the source)
        cl_program prog_rp = backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_f32_ns_coopmat ? build_program_from_source(backend_ctx, kernel_src.c_str(), q6_k_coopmat_opts + " -DMOE_RP", false) : nullptr;
        if (prog_rp) {
            cl_kernel k_rp = clCreateKernel(prog_rp, "kernel_gemm_moe_q6_k_f32_ns_coopmat", &err);
            CL_CHECK(err);
            backend_ctx->mul_mat.moe_coopmat_rp[backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_f32_ns_coopmat] = k_rp;
            CL_CHECK(clReleaseProgram(prog_rp));
            GGML_LOG_CONT(".");
        }
    }

    // gemm_moe_q8_0_f32_ns_coopmat, same options as the mxfp4 one
    if (backend_ctx->mul_mat_id.kernel_gemm_moe_q8_0_f32_ns_coopmat == nullptr) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q8_0_f32_ns_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q8_0_f32_ns_coopmat.cl");
#endif
        const std::string q8_0_coopmat_opts =
            " -cl-std=CL3.0 "
            " -qcom-ray-tracing-kernel "
            " -qcom-disable-promote-pointer-to-texture ";

        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), q8_0_coopmat_opts, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q8_0_f32_ns_coopmat = clCreateKernel(prog, "kernel_gemm_moe_q8_0_f32_ns_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
    }

    // gemm_moe_iq_f32_coopmat: AoS IQ experts (unsloth UD quants), one program per type.
    // Not fatal: a type whose build fails keeps the tiled f32 GEMM.
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_iq_f32_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_iq_f32_coopmat.cl");
#endif
        const std::string iq_opts =
            " -cl-std=CL3.0 "
            " -qcom-ray-tracing-kernel "
            " -qcom-disable-promote-pointer-to-texture ";
        for (int t = 0; t < 4; ++t) {
            backend_ctx->mul_mat_id.kernel_gemm_moe_iq_coopmat[t] = nullptr;
            cl_program prog = build_program_from_source_ex(backend_ctx->context, backend_ctx->device, kernel_src.c_str(),
                                                           iq_opts + " -DIQ_TYPE=" + std::to_string(t + 1), false);
            if (prog) {
                cl_kernel k = clCreateKernel(prog, "kernel_gemm_moe_iq_f32_coopmat", &err);
                backend_ctx->mul_mat_id.kernel_gemm_moe_iq_coopmat[t] = err == CL_SUCCESS ? k : nullptr;
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }
}
#endif

// Whether the dp4a plane PREFILL GEMM may run. It is declined on A7X and older:
// that compiler generation miscompiles these two kernels, and the defect is
// SHAPE dependent, so it hides. A tinyllama-Q2_K matches the CPU there because
// all of its Q2_K tensors are K = 2048; what exposes it is an ffn_down at
// K = 5632. Declining only the GEMM still leaves those parts the plane GEMV,
// which is the half that carries the decode win.
//
// The dp4a plane GEMM costs a STEP PER PADDED COLUMN TILE and is flat within
// one, so a batch narrower than the tile pays for the whole tile. One tile
// therefore cannot serve both ends: measured on an X2-90, narrowing the tile to
// 8 is worth +78% at ne11 = 8 but costs 44% of pp512.
//
// So the program is built twice and the dispatch picks. Thresholds and tiles are
// overridable because they are a per-device tuning, not a contract.
//
//   ne11 <= 3        the plane GEMV; the GEMM cannot beat it this narrow
//   4 <= ne11 <= 16  the NARROW tile
//   ne11 > 16        the WIDE tile
static int ggml_cl_kquant_plane_gemm_ts_narrow() {
    const int v = ggml_cl_env_int("GGML_OPENCL_KQUANT_PLANE_GEMM_TS_NARROW", 8);
    return (v == 8 || v == 16 || v == 32) ? v : 8;
}

static int ggml_cl_kquant_plane_gemm_ts_wide() {
    const int v = ggml_cl_env_int("GGML_OPENCL_KQUANT_PLANE_GEMM_TS_WIDE", 32);
    return (v == 8 || v == 16 || v == 32) ? v : 32;
}

// Two-channel twin of ggml_cl_make_grid_image. One texel carries two uints, which
// is the whole point where it is used: a table that has to deliver a PAIR of dp4a
// operands per lookup still costs one fetch, so a gather-bound kernel does not pay
// twice for it.
static void ggml_cl_make_grid_image_rg(ggml_backend_opencl_context * backend_ctx,
                                       cl_program prog, const char * export_name,
                                       size_t n_texels, cl_mem * out_buf, cl_mem * out_img) {
    if (*out_img) {
        return;
    }
    cl_int err;
    cl_kernel k;
    CL_CHECK((k = clCreateKernel(prog, export_name, &err), err));
    CL_CHECK((*out_buf = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE,
                                        n_texels * 2 * sizeof(cl_uint), NULL, &err), err));
    CL_CHECK(clSetKernelArg(k, 0, sizeof(cl_mem), out_buf));
    size_t gws = n_texels;
    size_t lws = 64;
    CL_CHECK(clEnqueueNDRangeKernel(backend_ctx->queue, k, 1, NULL, &gws, &lws, 0, NULL, NULL));
    CL_CHECK(clFinish(backend_ctx->queue));
    CL_CHECK(clReleaseKernel(k));

    cl_image_format fmt = { CL_RG, CL_UNSIGNED_INT32 };
    cl_image_desc   desc;
    memset(&desc, 0, sizeof(desc));
    desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    desc.image_width = n_texels;
    desc.buffer      = *out_buf;
    CL_CHECK((*out_img = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY,
                                       &fmt, &desc, NULL, &err), err));
}

// The prefill GEMM twin of the decode knob below. The GEMMs all read their grid
// from __constant, which nobody ever revisited after the image won on every one
// of the decode GEMVs -- and a GEMM gathers MORE divergently, one row per lane.
static int ggml_cl_iq3s_gemm_gridimg(const ggml_backend_opencl_context * backend_ctx) {
    return ggml_cl_gridimg_default(backend_ctx, "GGML_OPENCL_IQ3S_GEMM_GRIDIMG");
}

static int ggml_cl_iq3xxs_gemm_gridimg(const ggml_backend_opencl_context * backend_ctx) {
    return ggml_cl_gridimg_default(backend_ctx, "GGML_OPENCL_IQ3XXS_GEMM_GRIDIMG");
}

static int ggml_cl_iq2s_gemm_gridimg(const ggml_backend_opencl_context * backend_ctx) {
    return ggml_cl_gridimg_default(backend_ctx, "GGML_OPENCL_IQ2S_GEMM_GRIDIMG");
}

static int ggml_cl_iq1s_gemm_gridimg(const ggml_backend_opencl_context * backend_ctx) {
    return ggml_cl_gridimg_default(backend_ctx, "GGML_OPENCL_IQ1S_GEMM_GRIDIMG");
}

static int ggml_cl_iq1m_gemm_gridimg(const ggml_backend_opencl_context * backend_ctx) {
    return ggml_cl_gridimg_default(backend_ctx, "GGML_OPENCL_IQ1M_GEMM_GRIDIMG");
}

static bool ggml_cl_has_rg_uint32_image(ggml_backend_opencl_context * backend_ctx) {
    static int cached = -1;
    if (cached >= 0) {
        return cached != 0;
    }
    cached = 0;
    cl_uint n = 0;
    if (clGetSupportedImageFormats(backend_ctx->context, CL_MEM_READ_ONLY,
                                   CL_MEM_OBJECT_IMAGE1D_BUFFER, 0, NULL, &n) == CL_SUCCESS && n > 0) {
        std::vector<cl_image_format> fmts(n);
        if (clGetSupportedImageFormats(backend_ctx->context, CL_MEM_READ_ONLY,
                                       CL_MEM_OBJECT_IMAGE1D_BUFFER, n, fmts.data(), NULL) == CL_SUCCESS) {
            for (const auto & f : fmts) {
                if (f.image_channel_order == CL_RG && f.image_channel_data_type == CL_UNSIGNED_INT32) {
                    cached = 1;
                    break;
                }
            }
        }
    }
    if (!cached) {
        GGML_LOG_WARN("ggml_opencl: no CL_RG/UINT32 image1d_buffer; IQ1_M biased operand unavailable\n");
    }
    return cached != 0;
}

static int ggml_cl_iq1m_gemm_bias(ggml_backend_opencl_context * backend_ctx) {
    if (!ggml_cl_has_rg_uint32_image(backend_ctx)) {
        return 0;
    }
    return ggml_cl_gridimg_default(backend_ctx, "GGML_OPENCL_IQ1M_GEMM_BIAS");
}

static int ggml_cl_iq1m_gemm_fold() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ1M_GEMM_FOLD", 1);
    return v;
}

static int ggml_cl_iq2xxs_gemm_gridimg(const ggml_backend_opencl_context * backend_ctx) {
    return ggml_cl_gridimg_default(backend_ctx, "GGML_OPENCL_IQ2XXS_GEMM_GRIDIMG");
}

static int ggml_cl_iq2xs_gemm_gridimg(const ggml_backend_opencl_context * backend_ctx) {
    return ggml_cl_gridimg_default(backend_ctx, "GGML_OPENCL_IQ2XS_GEMM_GRIDIMG");
}



// Token tile for the low-bit plane dp4a prefill GEMMs, per DEVICE rather than per
// kernel. TILESIZE_N sets both the accumulator count and the LDS staging width, so
// the X2-tuned 32 costs an X1-85 1088-1344 B of LDS per workgroup and starves it of
// resident ones; at 8 the same kernel needs 272 B and its workgroup ceiling rises
// from 256 to 384. q4_K already ships exactly this, X1E-only, for +57% pp512, and
// these types simply never got it -- their TILESIZE_N was hard-coded rather than
// #ifndef-guarded, so the -D was silently inert. That is the fourth recurrence of
// that guard defect.
//
// ⚠ q2_K is NOT in this set: it maps a lane straight onto (column, half), so it is
// only correct at 32. See the note in its kernel.
static int ggml_cl_lowbit_dp4a_ts(const ggml_backend_opencl_context * backend_ctx) {
    int ts = (backend_ctx->adreno_gen == ADRENO_GPU_GEN::X1E) ? 8 : 32;
    if (const char * e = getenv("GGML_OPENCL_LOWBIT_DP4A_TS")) {
        ts = atoi(e);
    }
    return ts;
}

static int ggml_cl_iq1m_gemm_ldsgrid() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ1M_GEMM_LDSGRID", 0);
    return v;
}

static int ggml_cl_iq1s_gemm_ldsgrid() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ1S_GEMM_LDSGRID", 0);
    return v;
}

// Same for the prefill GEMM. Off by default -- see the kernel header.
static int ggml_cl_iq2s_gemm_ldsgrid() {
    static const int v = ggml_cl_env_int("GGML_OPENCL_IQ2S_GEMM_LDSGRID", 0);
    return v;
}

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
static void load_a7_dp4a_gemm(ggml_backend_opencl_context * backend_ctx, ggml_cl_a7_dp4a_gemm & g, const char * name,
                              int tile_words, bool tn_first, int k_align, int order, int bias) {
    size_t bin_size = 0;
    const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel(name, &bin_size);
    if (!kernel_bin || bin_size == 0) {
        return;
    }
    cl_int err;
    cl_program bin_prog = build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, "", bin_size);
    CL_CHECK((g.gemm = clCreateKernel(bin_prog, (std::string("kernel_") + name).c_str(), &err), err));
    CL_CHECK(clReleaseProgram(bin_prog));
    GGML_LOG_CONT(".");

    std::vector<uint32_t> cm_zeros(128 + 2 * tile_words, 0);
    CL_CHECK((g.cm = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
        cm_zeros.size() * sizeof(uint32_t), cm_zeros.data(), &err), err));

    g.tile_words = tile_words;
    g.tn_first   = tn_first;
    g.k_align    = k_align;
    g.order      = order;
    g.bias       = bias;
}
#endif

void ggml_cl_load_kernels_mul_mat_adreno(ggml_backend_opencl_context * backend_ctx) {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    cl_int err;
    const std::string & compile_opts = backend_ctx->kernel_compile_opts;
    const auto opencl_c_std =
        std::string("CL") + std::to_string(backend_ctx->opencl_c_version.major) + "." +
        std::to_string(backend_ctx->opencl_c_version.minor);

    // transpose
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "transpose.cl.h"
        };
#else
        const std::string kernel_src = read_file("transpose.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_transpose_32_16 = clCreateKernel(prog, "kernel_transpose_32_16", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_transpose_32    = clCreateKernel(prog, "kernel_transpose_32", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_transpose_16    = clCreateKernel(prog, "kernel_transpose_16", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_transpose_8_buf  = clCreateKernel(prog, "kernel_transpose_8_buf", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_transpose_16_buf = clCreateKernel(prog, "kernel_transpose_16_buf", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_transpose_32_buf = clCreateKernel(prog, "kernel_transpose_32_buf", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_transpose_16_4x1 = clCreateKernel(prog, "kernel_transpose_16_4x1", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q1_0_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q1_0_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q1_0_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q1_0_f32 = clCreateKernel(prog, "kernel_gemm_noshuffle_q1_0_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_q1_0_f32
    {
        std::string CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std +
                                       " -cl-mad-enable "
                                       " -DSIMDGROUP_WIDTH=" +
                                       std::to_string(backend_ctx->adreno_wave_size);

#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src_CL_gemv_general {
            #include "gemv_noshuffle_q1_0_f32.cl.h"
        };
#else
        const std::string kernel_src_CL_gemv_general = read_file("gemv_noshuffle_q1_0_f32.cl");
#endif

        cl_program prog = build_program_from_source(backend_ctx, kernel_src_CL_gemv_general.c_str(), CL_gemv_compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q1_0_f32 = clCreateKernel(prog, "kernel_gemv_noshuffle_q1_0_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));

        // Same source with the K-split off; tall-M shapes do not need it.
        {
            std::string ns1_opts = CL_gemv_compile_opts + " -DN_SIMDGROUP=1";
            cl_program prog_ns1 = build_program_from_source(backend_ctx, kernel_src_CL_gemv_general.c_str(), ns1_opts);
            CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q1_0_f32_ns1 = clCreateKernel(prog_ns1, "kernel_gemv_noshuffle_q1_0_f32", &err), err));
            CL_CHECK(clReleaseProgram(prog_ns1));
        }
        GGML_LOG_CONT(".");
    }

#ifdef GGML_OPENCL_EMBED_KERNELS
#else
#endif

    // gemv_noshuffle_q2_0_f32
    {
        std::string CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std +
                                       " -cl-mad-enable "
                                       " -DSIMDGROUP_WIDTH=" +
                                       std::to_string(backend_ctx->adreno_wave_size);

#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_q2_0_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_q2_0_f32.cl");
#endif

        CL_gemv_compile_opts += " -DQ2_ROWS=" + std::to_string(ggml_cl_q2_0_gemv_rows());
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), CL_gemv_compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q2_0_f32 = clCreateKernel(prog, "kernel_gemv_noshuffle_q2_0_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));

        std::string ns1_opts = CL_gemv_compile_opts + " -DN_SIMDGROUP=1";
        cl_program prog_ns1 = build_program_from_source(backend_ctx, kernel_src.c_str(), ns1_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q2_0_f32_ns1 = clCreateKernel(prog_ns1, "kernel_gemv_noshuffle_q2_0_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog_ns1));

        std::string ns8_opts = CL_gemv_compile_opts + " -DN_SIMDGROUP=8";
        cl_program prog_ns8 = build_program_from_source(backend_ctx, kernel_src.c_str(), ns8_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q2_0_f32_ns8 = clCreateKernel(prog_ns8, "kernel_gemv_noshuffle_q2_0_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog_ns8));
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_q2_0_q8_mc: 2..8 columns, dp4a
    if (backend_ctx->has_integer_dot_product && ggml_cl_q2_0_gemv_rows() == 2) {
        std::string opts = std::string("-cl-std=") + opencl_c_std +
                           " -cl-mad-enable -DSIMDGROUP_WIDTH=" + std::to_string(backend_ctx->adreno_wave_size);
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_q2_0_q8_mc.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_q2_0_q8_mc.cl");
#endif
        cl_program p2 = build_program_from_source_ex(backend_ctx->context, backend_ctx->device, kernel_src.c_str(),
                                                     opts + " -DN_COLS=2", /*fatal=*/false, "q2_0_q8_mc2");
        cl_program p4 = build_program_from_source_ex(backend_ctx->context, backend_ctx->device, kernel_src.c_str(),
                                                     opts + " -DN_COLS=4", /*fatal=*/false, "q2_0_q8_mc4");
        cl_program p2w = build_program_from_source_ex(backend_ctx->context, backend_ctx->device, kernel_src.c_str(),
                                                      opts + " -DN_COLS=2 -DN_SIMDGROUP=8", /*fatal=*/false, "q2_0_q8_mc2_ns8");
        cl_program p4w = build_program_from_source_ex(backend_ctx->context, backend_ctx->device, kernel_src.c_str(),
                                                      opts + " -DN_COLS=4 -DN_SIMDGROUP=8", /*fatal=*/false, "q2_0_q8_mc4_ns8");
        if (p2 && p4 && p2w && p4w) {
            CL_CHECK((backend_ctx->mul_mat.kernel_quant_q2a_f32 = clCreateKernel(p2, "kernel_quant_q2a_f32", &err), err));
            CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q2_0_q8_mc2 = clCreateKernel(p2, "kernel_gemv_noshuffle_q2_0_q8_mc", &err), err));
            CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q2_0_q8_mc4 = clCreateKernel(p4, "kernel_gemv_noshuffle_q2_0_q8_mc", &err), err));
            CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q2_0_q8_mc2_ns8 = clCreateKernel(p2w, "kernel_gemv_noshuffle_q2_0_q8_mc", &err), err));
            CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q2_0_q8_mc4_ns8 = clCreateKernel(p4w, "kernel_gemv_noshuffle_q2_0_q8_mc", &err), err));
        }
        for (cl_program p : { p2, p4, p2w, p4w }) {
            if (p) { CL_CHECK(clReleaseProgram(p)); }
        }
        GGML_LOG_CONT(".");
    }



    // gemm_noshuffle_iq2_s_q8_1_dp4a (dp4a dense IQ2_S prefill GEMM, plane split)
    if (backend_ctx->has_integer_dot_product) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_iq2_s_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_iq2_s_q8_1_dp4a.cl");
#endif
        std::string opts = compile_opts;
        opts += " -DIQ2S_GEMM_LDSGRID=" + std::to_string(ggml_cl_iq2s_gemm_ldsgrid());
        opts += " -DIQ2S_GEMM_GRIDIMG=" + std::to_string(ggml_cl_iq2s_gemm_gridimg(backend_ctx));
        const std::string ts_opts = opts
            + " -DTILESIZE_N=" + std::to_string(ggml_cl_lowbit_dp4a_ts(backend_ctx));
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), ts_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq2_s_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_iq2_s_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_iq2_xs_q8_1_dp4a (dp4a dense IQ2_XS prefill GEMM, plane split)
    if (backend_ctx->has_integer_dot_product) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_iq2_xs_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_iq2_xs_q8_1_dp4a.cl");
#endif
        std::string opts_g = compile_opts
            + " -DIQ2XS_GEMM_GRIDIMG=" + std::to_string(ggml_cl_iq2xs_gemm_gridimg(backend_ctx));
        const std::string ts_opts = opts_g
            + " -DTILESIZE_N=" + std::to_string(ggml_cl_lowbit_dp4a_ts(backend_ctx));
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), ts_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq2_xs_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_iq2_xs_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_iq2_xxs_q8_1_dp4a (dp4a dense IQ2_XXS prefill GEMM, plane split)
    if (backend_ctx->has_integer_dot_product) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_iq2_xxs_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_iq2_xxs_q8_1_dp4a.cl");
#endif
        std::string opts_g = compile_opts
            + " -DIQ2XXS_GEMM_GRIDIMG=" + std::to_string(ggml_cl_iq2xxs_gemm_gridimg(backend_ctx));
        const std::string ts_opts = opts_g
            + " -DTILESIZE_N=" + std::to_string(ggml_cl_lowbit_dp4a_ts(backend_ctx));
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), ts_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq2_xxs_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_iq2_xxs_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_iq1_s_q8_1_dp4a (dp4a dense IQ1_S prefill GEMM, plane split)
    if (backend_ctx->has_integer_dot_product) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_iq1_s_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_iq1_s_q8_1_dp4a.cl");
#endif
        std::string opts = compile_opts;
        opts += " -DIQ1S_GEMM_LDSGRID=" + std::to_string(ggml_cl_iq1s_gemm_ldsgrid());
        opts += " -DIQ1S_GEMM_GRIDIMG=" + std::to_string(ggml_cl_iq1s_gemm_gridimg(backend_ctx));
        const std::string ts_opts = opts
            + " -DTILESIZE_N=" + std::to_string(ggml_cl_lowbit_dp4a_ts(backend_ctx));
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), ts_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq1_s_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_iq1_s_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_iq1_m_q8_1_dp4a (dp4a dense IQ1_M prefill GEMM, plane split)
    if (backend_ctx->has_integer_dot_product) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_iq1_m_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_iq1_m_q8_1_dp4a.cl");
#endif
        std::string opts = compile_opts;
        opts += " -DIQ1M_GEMM_LDSGRID=" + std::to_string(ggml_cl_iq1m_gemm_ldsgrid());
        opts += " -DIQ1M_GEMM_GRIDIMG=" + std::to_string(ggml_cl_iq1m_gemm_gridimg(backend_ctx));
        opts += " -DIQ1M_GEMM_FOLD=" + std::to_string(ggml_cl_iq1m_gemm_fold());
        opts += " -DIQ1M_GEMM_BIAS=" + std::to_string(ggml_cl_iq1m_gemm_bias(backend_ctx));
        const std::string ts_opts = opts
            + " -DTILESIZE_N=" + std::to_string(ggml_cl_lowbit_dp4a_ts(backend_ctx));
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), ts_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq1_m_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_iq1_m_q8_1_dp4a", &err), err));
        // 4096 texels = 2048 grid entries x 2 delta signs, 32 KB, built once
        if (ggml_cl_iq1m_gemm_bias(backend_ctx)) {
            ggml_cl_make_grid_image_rg(backend_ctx, prog, "kernel_iq1m_bias_export", 4096,
                                       &backend_ctx->iq1m_bias_buf, &backend_ctx->iq1m_bias_img);
        }
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_iq4_xs_q8_1_dp4a (dp4a dense IQ4_XS prefill GEMM)
    if (backend_ctx->has_integer_dot_product) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_iq4_xs_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_iq4_xs_q8_1_dp4a.cl");
#endif
        const std::string ts_opts = compile_opts
            + " -DTILESIZE_N=" + std::to_string(ggml_cl_lowbit_dp4a_ts(backend_ctx));
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), ts_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_iq4_xs_q8_1_dp4a = clCreateKernel(prog, "kernel_mul_mm_iq4_xs_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_iq3_s_q8_1_dp4a (dp4a dense IQ3_S prefill GEMM, plane split)
    if (backend_ctx->has_integer_dot_product) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_iq3_s_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_iq3_s_q8_1_dp4a.cl");
#endif
        std::string opts_i3g = compile_opts
            + " -DIQ3S_GEMM_GRIDIMG=" + std::to_string(ggml_cl_iq3s_gemm_gridimg(backend_ctx));
        const std::string ts_opts = opts_i3g
            + " -DTILESIZE_N=" + std::to_string(ggml_cl_lowbit_dp4a_ts(backend_ctx));
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), ts_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq3_s_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_iq3_s_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_iq3_xxs_q8_1_dp4a (dp4a dense IQ3_XXS prefill GEMM, plane split)
    if (backend_ctx->has_integer_dot_product) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_iq3_xxs_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_iq3_xxs_q8_1_dp4a.cl");
#endif
        std::string opts_g = compile_opts
            + " -DIQ3XXS_GEMM_GRIDIMG=" + std::to_string(ggml_cl_iq3xxs_gemm_gridimg(backend_ctx));
        const std::string ts_opts = opts_g
            + " -DTILESIZE_N=" + std::to_string(ggml_cl_lowbit_dp4a_ts(backend_ctx));
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), ts_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq3_xxs_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_iq3_xxs_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_iq4_xs_q8_1_dp4a (dp4a dense IQ4_XS prefill GEMM, plane split)
    if (backend_ctx->has_integer_dot_product) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_iq4_xs_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_iq4_xs_q8_1_dp4a.cl");
#endif
        backend_ctx->lowbit_dp4a_ts = ggml_cl_lowbit_dp4a_ts(backend_ctx);
        const std::string ts_opts = compile_opts
            + " -DTILESIZE_N=" + std::to_string(backend_ctx->lowbit_dp4a_ts);
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), ts_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq4_xs_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_iq4_xs_q8_1_dp4a", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq4_xs_q8_1_dp4a_wimg = clCreateKernel(prog, "kernel_gemm_noshuffle_iq4_xs_q8_1_dp4a_wimg", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // topk_moe (fused router top-k + late softmax)
    {
    #ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "topk_moe.cl.h"
        };
    #else
        const std::string kernel_src = read_file("topk_moe.cl");
    #endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_topk_moe_late_softmax =
                    clCreateKernel(prog, "kernel_topk_moe_late_softmax", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_general
    {
        std::string CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std +
                                       " -cl-mad-enable "
                                       " -DSIMDGROUP_WIDTH=" +
                                       std::to_string(backend_ctx->adreno_wave_size);
        if (backend_ctx->has_vector_subgroup_broadcast) {
            CL_gemv_compile_opts += " -DVECTOR_SUB_GROUP_BROADCAST ";
        }
        if (backend_ctx->adreno_gen == ADRENO_GPU_GEN::A6X) {
            CL_gemv_compile_opts += " -DGGML_CL_A6X_CONSTFOLD_FIX";
        }

#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src_CL_gemv_general {
            #include "gemv_noshuffle_q4_0_f32.cl.h"
        };
#else
        const std::string kernel_src_CL_gemv_general = read_file("gemv_noshuffle_q4_0_f32.cl");
#endif

        cl_program prog = build_program_from_source(backend_ctx, kernel_src_CL_gemv_general.c_str(), CL_gemv_compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32 = clCreateKernel(prog, "kernel_gemv_noshuffle_q4_0_f32", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_mc3 = clCreateKernel(prog, "kernel_gemv_noshuffle_q4_0_f32_mc3", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_mc3_splitk = clCreateKernel(prog, "kernel_gemv_noshuffle_q4_0_f32_mc3_splitk", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_splitk = clCreateKernel(prog, "kernel_gemv_noshuffle_q4_0_f32_splitk", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_glu = clCreateKernel(prog, "kernel_gemv_noshuffle_q4_0_f32_glu", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_o4 = clCreateKernel(prog, "kernel_gemv_noshuffle_q4_0_f32_o4", &err), err));
        CL_CHECK(clReleaseProgram(prog));

        // The same kernels over the bin (32b-transposed) plane that a QPM kernel library's
        // q4_0 GEMMs use: only the weight fetch differs (Q40_LD2 in the kernel source).
        if (backend_ctx->gpu_family == GPU_FAMILY::ADRENO) {
            cl_program prog_bin = build_program_from_source(backend_ctx, kernel_src_CL_gemv_general.c_str(),
                                                            CL_gemv_compile_opts + " -DQ40_BIN");
            if (prog_bin) {
                backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_bin        = clCreateKernel(prog_bin, "kernel_gemv_noshuffle_q4_0_f32", &err);
                if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_bin = nullptr; }
                backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_splitk_bin = clCreateKernel(prog_bin, "kernel_gemv_noshuffle_q4_0_f32_splitk", &err);
                if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_splitk_bin = nullptr; }
                backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_glu_bin    = clCreateKernel(prog_bin, "kernel_gemv_noshuffle_q4_0_f32_glu", &err);
                if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_glu_bin = nullptr; }
                CL_CHECK(clReleaseProgram(prog_bin));
            }
        }
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_q4_0_f32_o8 - 8-output-per-WI variant for A6X
    if (backend_ctx->adreno_gen == ADRENO_GPU_GEN::A6X) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_q4_0_f32_o8.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_q4_0_f32_o8.cl");
#endif

        std::string CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std +
                                       " -cl-mad-enable ";

        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_gemv_compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_o8 = clCreateKernel(prog, "kernel_gemv_noshuffle_q4_0_f32_o8", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        // runs 64x8 work-groups
        if (backend_ctx->get_kernel_workgroup_size(backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_o8) < 512) {
            CL_CHECK(clReleaseKernel(backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_o8));
            backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_o8 = nullptr;
        }
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_q4_0_f32_o4_dp4a - 4-output-per-WI dp4a variant for narrow weights on the Adreno 650
    if (backend_ctx->use_q40_gemv_dp4a) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_q4_0_f32_o4_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_q4_0_f32_o4_dp4a.cl");
#endif

        std::string CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std +
                                       " -cl-mad-enable ";

        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_gemv_compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_o4_dp4a = clCreateKernel(prog, "kernel_gemv_noshuffle_q4_0_f32_o4_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        // runs 64x8 work-groups
        if (backend_ctx->get_kernel_workgroup_size(backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_o4_dp4a) < 512) {
            CL_CHECK(clReleaseKernel(backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_o4_dp4a));
            backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_o4_dp4a = nullptr;
        }
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle
    {
        // Gemv 2048, 16384
        std::string CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std +
            " -cl-mad-enable "
            " -DLINE_STRIDE_A=2048 "
            " -DBLOCK_STRIDE_A=16384 "
            " -DSIMDGROUP_WIDTH=" +
            std::to_string(backend_ctx->adreno_wave_size);
        if (backend_ctx->has_vector_subgroup_broadcast) {
            CL_gemv_compile_opts += " -DVECTOR_SUB_GROUP_BROADCAST ";
        }

#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src_CL_gemv {
            #include "gemv_noshuffle_q4_0_f32_spec.cl.h"
        };
#else
        const std::string kernel_src_CL_gemv = read_file("gemv_noshuffle_q4_0_f32_spec.cl");
#endif

        cl_program prog = build_program_from_source(backend_ctx, kernel_src_CL_gemv.c_str(), CL_gemv_compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_4096_1_4096 = clCreateKernel(prog, "kernel_gemv_noshuffle_q4_0_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");

        // Gemv 2048, 16384
        CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std +
            " -cl-mad-enable "
            " -DLINE_STRIDE_A=2048 "
            " -DBLOCK_STRIDE_A=16384 "
            " -DSIMDGROUP_WIDTH=" +
            std::to_string(backend_ctx->adreno_wave_size);
        if (backend_ctx->has_vector_subgroup_broadcast) {
            CL_gemv_compile_opts += " -DVECTOR_SUB_GROUP_BROADCAST ";
        }

        prog = build_program_from_source(backend_ctx, kernel_src_CL_gemv.c_str(), CL_gemv_compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_4096_1_11008 = clCreateKernel(prog, "kernel_gemv_noshuffle_q4_0_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");

        // Gemv 5504, 44032
        CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std +
            " -cl-mad-enable "
            " -DLINE_STRIDE_A=5504 "
            " -DBLOCK_STRIDE_A=44032 "
            " -DSIMDGROUP_WIDTH=" +
            std::to_string(backend_ctx->adreno_wave_size);
        if (backend_ctx->has_vector_subgroup_broadcast) {
            CL_gemv_compile_opts += " -DVECTOR_SUB_GROUP_BROADCAST ";
        }

        prog = build_program_from_source(backend_ctx, kernel_src_CL_gemv.c_str(), CL_gemv_compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_11008_1_4096 = clCreateKernel(prog, "kernel_gemv_noshuffle_q4_0_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");

        // Gemv 16000, 128000
        CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std +
            " -cl-mad-enable "
            " -DLINE_STRIDE_A=16000 "
            " -DBLOCK_STRIDE_A=128000 "
            " -DSIMDGROUP_WIDTH=" +
            std::to_string(backend_ctx->adreno_wave_size);

        if (backend_ctx->has_vector_subgroup_broadcast) {
            CL_gemv_compile_opts += " -DVECTOR_SUB_GROUP_BROADCAST ";
        }

        prog = build_program_from_source(backend_ctx, kernel_src_CL_gemv.c_str(), CL_gemv_compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_32000_1_4096 = clCreateKernel(prog, "kernel_gemv_noshuffle_q4_0_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mat_Ab_Bi_8x4
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src_CL_gemm {
            #include "gemm_noshuffle_q4_0_f32.cl.h"
        };
#else
        const std::string kernel_src_CL_gemm = read_file("gemm_noshuffle_q4_0_f32.cl");
#endif
        // COK_NSG sets workgroup size (64 x NSG), reduction depth and LDS together, and
        // was fixed at 8 here. The q4_K twin measured -16..19% at 6 on shapes launching
        // more than one workgroup per compute unit, and q6_K measured the OPPOSITE, so
        // this must be swept rather than assumed either way.
        static const char * q40_cok_nsg_env = getenv("GGML_OPENCL_Q40_COK_NSG");
        // Swept on the Q4_0 targets' own shapes (Qwen3.8-27B, ne1 5..8): 10 beats the
        // old 8 at EVERY shape -- 17408x5120 -10.7/-11.4%, 5120x17408 -8.2/-6.9%,
        // 6144x5120 -5.9%, and even 1024x5120 (4 workgroups) -5.1%. Unlike q4_K there is
        // no crossover with workgroup count, so this is a plain default rather than an
        // adaptive rule. 12 (768 work items) is refused by the program cap and narrows.
        // ggml_cl_build_cok_program narrows for devices that cannot launch 640.
        const int q40_cok_nsg_req = q40_cok_nsg_env ? atoi(q40_cok_nsg_env) : 10;
        cl_program prog = ggml_cl_build_cok_program(backend_ctx, kernel_src_CL_gemm.c_str(),
                                                    compile_opts, q40_cok_nsg_req, &backend_ctx->q40_cok_nsg_eff);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32 = clCreateKernel(prog, "kernel_gemm_noshuffle_q4_0_f32", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_cok = clCreateKernel(prog, "kernel_gemm_noshuffle_q4_0_f32_cok", &err), err));
        // 4-rows-per-lane variant. Not fatal: falls back to the 1-row kernel.
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_cok_r4 =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q4_0_f32_cok_r4", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_cok_r4 = nullptr; }
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_cok_r4_splitk =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q4_0_f32_cok_r4_splitk", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_cok_r4_splitk = nullptr; }
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_32b_trans = nullptr;
    backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_32b_trans_ila_a8_bin = nullptr;
    backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_32b_trans_ila_a7_bin = nullptr;
    backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a_ila_a8_bin = nullptr;
    {
        {
            std::string opts = std::string("-cl-std=") + opencl_c_std +
                                           " -cl-mad-enable "
                                           " -DSIMDGROUP_WIDTH=" +
                                           std::to_string(backend_ctx->adreno_wave_size);
#ifdef GGML_OPENCL_EMBED_KERNELS
            const std::string kernel_src {
                #include "gemv_noshuffle_q4_0_f32_32b_trans.cl.h"
            };
#else
            const std::string kernel_src = read_file("gemv_noshuffle_q4_0_f32_32b_trans.cl");
#endif
            cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), opts);
            CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_32b_trans =
                clCreateKernel(prog, "kernel_gemv_noshuffle_q4_0_f32_32b_trans", &err), err));
            backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_32b_trans_splitk =
                clCreateKernel(prog, "kernel_gemv_noshuffle_q4_0_f32_32b_trans_splitk", &err);
            if (err != CL_SUCCESS) {
                backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_32b_trans_splitk = nullptr;
            }
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }

        if (use_adreno_bin_kernels(backend_ctx)) {
            size_t bin_size = 0;
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_noshuffle_q4_0_f32_32b_trans_ila_a8", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program bin_prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, "", bin_size);

                CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_32b_trans_ila_a8_bin =
                    clCreateKernel(bin_prog, "kernel_gemm_noshuffle_q4_0_f32_32b_trans_ila_a8", &err), err));
                CL_CHECK(clReleaseProgram(bin_prog));
                GGML_LOG_CONT(".");
            }

            kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_noshuffle_q4_0_q8_1_dp4a_ila_a8", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program bin_prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, "", bin_size);

                CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a_ila_a8_bin =
                    clCreateKernel(bin_prog, "kernel_gemm_noshuffle_q4_0_q8_1_dp4a_ila_a8", &err), err));
                CL_CHECK(clReleaseProgram(bin_prog));
                GGML_LOG_CONT(".");
            }

            kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_noshuffle_q4_0_f32_32b_trans_ila_a7", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program bin_prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, "", bin_size);

                CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_32b_trans_ila_a7_bin =
                    clCreateKernel(bin_prog, "kernel_gemm_noshuffle_q4_0_f32_32b_trans_ila_a7", &err), err));
                CL_CHECK(clReleaseProgram(bin_prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_noshuffle_q4_1_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q4_1_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q4_1_f32.cl");
#endif
        cl_program prog = ggml_cl_build_cok_program(backend_ctx, kernel_src.c_str(), compile_opts, 8,
                                                    &backend_ctx->q41_cok_nsg_eff);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_1_f32 = clCreateKernel(prog, "kernel_gemm_noshuffle_q4_1_f32", &err), err));
        // Non-fatal: a compiler that rejects these must fall back, not abort. The q6_K r4
        // kernel once failed to build on Adreno 850 and took its whole program down with it.
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_1_f32_cok =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q4_1_f32_cok", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_1_f32_cok = nullptr; }
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_1_f32_cok_r4 =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q4_1_f32_cok_r4", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_1_f32_cok_r4 = nullptr; }
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_1_f32_cok_r4_splitk =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q4_1_f32_cok_r4_splitk", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_1_f32_cok_r4_splitk = nullptr; }
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_q4_1_f32
    {
        std::string CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std +
                                       " -cl-mad-enable ";
        if (backend_ctx->has_vector_subgroup_broadcast) {
            CL_gemv_compile_opts += " -DVECTOR_SUB_GROUP_BROADCAST ";
        }

#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_q4_1_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_q4_1_f32.cl");
#endif

        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), CL_gemv_compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_1_f32 = clCreateKernel(prog, "kernel_gemv_noshuffle_q4_1_f32", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_1_f32_mc3 = clCreateKernel(prog, "kernel_gemv_noshuffle_q4_1_f32_mc3", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q5_0_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q5_0_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q5_0_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_0_f32 = clCreateKernel(prog, "kernel_gemm_noshuffle_q5_0_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q5_0_q8_1_dp4a (dp4a dense q5_0 prefill GEMM)
    if (backend_ctx->has_integer_dot_product) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q5_0_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q5_0_q8_1_dp4a.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_0_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_q5_0_q8_1_dp4a", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_0_q8_1_dp4a_wimg = clCreateKernel(prog, "kernel_gemm_noshuffle_q5_0_q8_1_dp4a_wimg", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_q5_0_f32
    {
        std::string CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std +
                                       " -cl-mad-enable ";
        if (backend_ctx->has_vector_subgroup_broadcast) {
            CL_gemv_compile_opts += " -DVECTOR_SUB_GROUP_BROADCAST ";
        }

#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_q5_0_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_q5_0_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), CL_gemv_compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q5_0_f32 = clCreateKernel(prog, "kernel_gemv_noshuffle_q5_0_f32", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q5_0_f32_splitk = clCreateKernel(prog, "kernel_gemv_noshuffle_q5_0_f32_splitk", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q5_1_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q5_1_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q5_1_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_1_f32 = clCreateKernel(prog, "kernel_gemm_noshuffle_q5_1_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_q5_1_f32
    {
        std::string CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std +
                                       " -cl-mad-enable ";
        if (backend_ctx->has_vector_subgroup_broadcast) {
            CL_gemv_compile_opts += " -DVECTOR_SUB_GROUP_BROADCAST ";
        }

#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_q5_1_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_q5_1_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), CL_gemv_compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q5_1_f32 = clCreateKernel(prog, "kernel_gemv_noshuffle_q5_1_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_iq4_nl_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_iq4_nl_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_iq4_nl_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq4_nl_f32 = clCreateKernel(prog, "kernel_gemm_noshuffle_iq4_nl_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_iq4_nl_q8_1_dp4a (dp4a dense IQ4_NL prefill GEMM)
    if (backend_ctx->has_integer_dot_product) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_iq4_nl_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_iq4_nl_q8_1_dp4a.cl");
#endif
        const std::string ts_opts = compile_opts
            + " -DTILESIZE_N=" + std::to_string(ggml_cl_lowbit_dp4a_ts(backend_ctx));
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), ts_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq4_nl_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_iq4_nl_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q4_0_q8_1_dp4a (dp4a dense q4_0 prefill GEMM)
    if (backend_ctx->has_integer_dot_product) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q4_0_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q4_0_q8_1_dp4a.cl");
#endif
        // E17 (Adreno 850) reads wrong values from the start of the local tiles: pad them.
        const std::string q40_dp4a_opts = adreno_art_compiler_quirks(backend_ctx)
            ? compile_opts + " -DGEMM_LM_PAD=1" : compile_opts;
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), q40_dp4a_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_q4_0_q8_1_dp4a", &err), err));
        // Weights-as-texture. q4_K has had one since c06213299; q4_0 never did, which is
        // why a smaller q4_0 drafter measured slower than the q4_K_M one. Non-fatal.
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a_wimg =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q4_0_q8_1_dp4a_wimg", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a_wimg = nullptr; }
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a_alds4 =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q4_0_q8_1_dp4a_alds4", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a_alds4 = nullptr; }
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a_wimg_alds4 =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q4_0_q8_1_dp4a_wimg_alds4", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a_wimg_alds4 = nullptr; }
        CL_CHECK(clReleaseProgram(prog));

        // Narrow tile for the verify band. DEFAULT OFF, and note this one is INERT in
        // any shipped config: the q4_0 dense dp4a HOST PATH is itself default-off
        // (q4_0_dense_dp4a_on, see ggml_cl_mul_mat_q4_0_f32) because q4_0's dequant is
        // trivial, so the f16 GEMM is already weight-BW-bound and the int8 ALU win has
        // nothing to beat (qwen2-7B pp256/1024/4096: +0.8%/-1.5%/-1.3%). This tile can
        // only ever matter behind GGML_OPENCL_Q4_0_DENSE_DP4A=1, which is a path nobody
        // runs. Kept for symmetry with q4_K/q5_K/q6_K, costs nothing (no second program
        // is built while ts_narrow == 32). Opt in: GGML_OPENCL_Q40_DP4A_TS_NARROW=16.
        int ts_narrow = 32;
        if (const char * e = getenv("GGML_OPENCL_Q40_DP4A_TS_NARROW")) { ts_narrow = atoi(e); }
        if (const char * e = getenv("GGML_OPENCL_Q40_DP4A_NARROW_MAX")) {
            backend_ctx->q40_dp4a_narrow_max = atoi(e);
        }
        backend_ctx->q40_dp4a_ts_narrow = ts_narrow;
        if (ts_narrow != 32) {
            std::string narrow_opts = q40_dp4a_opts + " -DTILESIZE_N=" + std::to_string(ts_narrow);
            cl_program nprog = build_program_from_source(backend_ctx, kernel_src.c_str(), narrow_opts);
            CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a_narrow = clCreateKernel(nprog, "kernel_gemm_noshuffle_q4_0_q8_1_dp4a", &err), err));
            backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a_narrow_wimg =
                clCreateKernel(nprog, "kernel_gemm_noshuffle_q4_0_q8_1_dp4a_wimg", &err);
            if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a_narrow_wimg = nullptr; }
            backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a_narrow_alds4 =
                clCreateKernel(nprog, "kernel_gemm_noshuffle_q4_0_q8_1_dp4a_alds4", &err);
            if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a_narrow_alds4 = nullptr; }
            backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a_narrow_wimg_alds4 =
                clCreateKernel(nprog, "kernel_gemm_noshuffle_q4_0_q8_1_dp4a_wimg_alds4", &err);
            if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a_narrow_wimg_alds4 = nullptr; }
            CL_CHECK(clReleaseProgram(nprog));
        }
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_iq4_nl_f32
    {
        std::string CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std +
                                       " -cl-mad-enable ";
        if (backend_ctx->has_vector_subgroup_broadcast) {
            CL_gemv_compile_opts += " -DVECTOR_SUB_GROUP_BROADCAST ";
        }

#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_iq4_nl_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_iq4_nl_f32.cl");
#endif

        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), CL_gemv_compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_iq4_nl_f32 = clCreateKernel(prog, "kernel_gemv_noshuffle_iq4_nl_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_q8_0_f32_8x4
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q8_0_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q8_0_f32.cl");
#endif
        cl_program prog = ggml_cl_build_cok_program(backend_ctx, kernel_src.c_str(), compile_opts, 8,
                                                    &backend_ctx->q80_cok_nsg_eff, "Q80_COK_NSG");
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32 = clCreateKernel(prog, "kernel_gemm_noshuffle_q8_0_f32", &err), err));
        // Cooperative-K twin for the verify band. Non-fatal: without it ne1 2..8 keeps
        // falling to the prefill GEMM, which is what shipped until now.
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_cok =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q8_0_f32_cok", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_cok = nullptr; }
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q8_0_f32_bin
    {
        size_t bin_size = 0;
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_bin = nullptr;
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_32b_trans_ila_a7_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_noshuffle_q8_0_f32_ila", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_bin = clCreateKernel(prog, "kernel_gemm_noshuffle_q8_0_f32_ila", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }

            kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_noshuffle_q8_0_f32_32b_trans_ila_a7", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program bin_prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, "", bin_size);

                CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_32b_trans_ila_a7_bin =
                    clCreateKernel(bin_prog, "kernel_gemm_noshuffle_q8_0_f32_32b_trans_ila_a7", &err), err));
                CL_CHECK(clReleaseProgram(bin_prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    if (backend_ctx->has_integer_dot_product) {
        size_t bin_size = 0;
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a_ila_a8_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_noshuffle_q8_0_q8_1_dp4a_ila_a8", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a_ila_a8_bin = clCreateKernel(prog, "kernel_gemm_noshuffle_q8_0_q8_1_dp4a_ila_a8", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemv_noshuffle_general_q8_0_f32
    {
        std::string CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std +
                                       " -cl-mad-enable "
                                       " -DSIMDGROUP_WIDTH=" +
                                       std::to_string(backend_ctx->adreno_wave_size);
        if (backend_ctx->has_vector_subgroup_broadcast) {
            CL_gemv_compile_opts += " -DVECTOR_SUB_GROUP_BROADCAST ";
        }

#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src_CL_gemv_general {
            #include "gemv_noshuffle_q8_0_f32.cl.h"
        };
#else
        const std::string kernel_src_CL_gemv_general = read_file("gemv_noshuffle_q8_0_f32.cl");
#endif

        cl_program prog = build_program_from_source(backend_ctx, kernel_src_CL_gemv_general.c_str(), CL_gemv_compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q8_0_f32 = clCreateKernel(prog, "kernel_gemv_noshuffle_q8_0_f32", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q8_0_f32_splitk = clCreateKernel(prog, "kernel_gemv_noshuffle_q8_0_f32_splitk", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q8_0_f32_mc = clCreateKernel(prog, "kernel_gemv_noshuffle_q8_0_f32_mc", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q8_0_f32_glu = clCreateKernel(prog, "kernel_gemv_noshuffle_q8_0_f32_glu", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q8_0_f32_r4 = clCreateKernel(prog, "kernel_gemv_noshuffle_q8_0_f32_r4", &err), err));
        for (int n = 2; n <= 4; ++n) {
            const std::string name = "kernel_gemv_noshuffle_q8_0_f32_r4_mc" + std::to_string(n);
            CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q8_0_f32_r4_mc[n] = clCreateKernel(prog, name.c_str(), &err), err));
            const std::string name_glu = "kernel_gemv_noshuffle_q8_0_f32_glu_mc" + std::to_string(n);
            CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q8_0_f32_glu_mc[n] = clCreateKernel(prog, name_glu.c_str(), &err), err));
        }
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q8_0_f32_hc_pre = clCreateKernel(prog, "kernel_gemv_noshuffle_q8_0_f32_hc_pre", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q4_k_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q4_k_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q4_k_f32.cl");
#endif
        // K-split width for the cooperative-K kernels. It sets three things at once --
        // workgroup size (64 x NSG), reduction depth, and LDS (64*(NSG-1)*32 B) -- and has
        // never been swept for the 4-row kernel. GGML_OPENCL_Q4K_COK_NSG overrides.
        static const char * q4k_cok_nsg_env = getenv("GGML_OPENCL_Q4K_COK_NSG");
        const int q4k_cok_nsg = q4k_cok_nsg_env ? atoi(q4k_cok_nsg_env) : 8;
        backend_ctx->q4k_cok_nsg = q4k_cok_nsg;
        cl_program prog = ggml_cl_build_cok_program(backend_ctx, kernel_src.c_str(), compile_opts,
                                                    q4k_cok_nsg, &backend_ctx->q4k_cok_nsg);
        // the 642L's compiler (E031.38) gives wrong results for this one in a program with the others
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32 = clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, prog, 1), "kernel_gemm_noshuffle_q4_k_f32", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_r1 = clCreateKernel(prog, "kernel_gemm_noshuffle_q4_k_f32_r1", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_kimg = clCreateKernel(prog, "kernel_gemm_noshuffle_q4_k_f32_kimg", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok = clCreateKernel(prog, "kernel_gemm_noshuffle_q4_k_f32_cok", &err), err));
        // Weights-as-texture cok. Not fatal: a driver that will not build it just
        // leaves the buffer kernel in place.
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_wimg =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q4_k_f32_cok_wimg", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_wimg = nullptr; }
        // 4-rows-per-lane cok. Not fatal either: falls back to the 1-row kernel.
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4 =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q4_k_f32_cok_r4", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4 = nullptr; }
        // 4-rows-per-lane cok with vectorised scale reads. Non-fatal; falls back to r4.
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_sv =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q4_k_f32_cok_r4_sv", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_sv = nullptr; }
        // 4-rows-per-lane cok with the scale/min folded out of the inner loop.
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_ma =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q4_k_f32_cok_r4_ma", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_ma = nullptr; }
        // 4-rows-per-lane cok reading weights through the texture path.
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_wimg =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q4_k_f32_cok_r4_wimg", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_wimg = nullptr; }
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_wimg_nr =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q4_k_f32_cok_r4_wimg_nr", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_wimg_nr = nullptr; }
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_wimg_nr_bin =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q4_k_f32_cok_r4_wimg_nr_bin", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_wimg_nr_bin = nullptr; }
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_wimg_nr_bin_r32 =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q4_k_f32_cok_r4_wimg_nr_bin_r32", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_wimg_nr_bin_r32 = nullptr; }
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r2_wimg_nr =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q4_k_f32_cok_r2_wimg_nr", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r2_wimg_nr = nullptr; }
        // Named-register variants (no private float8 out[4]).
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_nr =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q4_k_f32_cok_r4_nr", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_nr = nullptr; }
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_nrh =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q4_k_f32_cok_r4_nrh", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_nrh = nullptr; }
        // 8-rows-per-lane cok. Also non-fatal; the r4/1-row kernels remain.
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r8 =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q4_k_f32_cok_r8", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r8 = nullptr; }
        // Register footprint of the small-batch verify GEMMs. The `ne1 <= 8` gate on
        // the cok path is a KERNEL limit, not a tuning constant -- the accumulator is a
        // fixed half8 -- so widening it to 16 means a second accumulator, and on Adreno
        // private memory per work-item is what sets occupancy. Print the current
        // footprint so that trade is decided on a number rather than an assumption.
        if (getenv("GGML_OPENCL_MC3_PROBE")) {
            // Whether these kernels SPILL is the load-bearing question for the whole
            // family: three separate optimisations have now been beaten by register
            // pressure, every time inferred from timings rather than measured.
            // CL_KERNEL_PRIVATE_MEM_SIZE is the driver's own answer. The flat GEMV is
            // the reference point -- it moves the same bytes at 117 GB/s where these
            // manage 88.
            struct { const char * name; cl_kernel k; } probes[] = {
                { "q4K_gemv_flat", backend_ctx->mul_mat.kernel_mul_mv_q4_K_f32_flat },
                { "q4K_cok_1row ", backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok },
                { "q4K_cok_r4   ", backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4 },
                { "q4K_cok_r4_sv", backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_sv },
                { "q4K_cok_r4_ma", backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_ma },
                { "q4K_cok_r4wim", backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_wimg },
                { "q4K_r4wimg_nr", backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_wimg_nr },
                { "q4K_r2wimg_nr", backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r2_wimg_nr },
                { "q4K_cok_r4_nr", backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_nr },
                { "q4K_cok_r4nrh", backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_nrh },
                { "q4K_cok_r8   ", backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r8 },
            };
            for (size_t pi = 0; pi < sizeof(probes)/sizeof(probes[0]); pi++) {
                if (probes[pi].k == nullptr) {
                    fprintf(stderr, "[COK-PROBE] %s  (not built)\n", probes[pi].name);
                    continue;
                }
                cl_ulong pmc = 0, lmc = 0; size_t wgc = 0, multc = 0;
                clGetKernelWorkGroupInfo(probes[pi].k, backend_ctx->device, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof(pmc), &pmc, NULL);
                clGetKernelWorkGroupInfo(probes[pi].k, backend_ctx->device, CL_KERNEL_LOCAL_MEM_SIZE, sizeof(lmc), &lmc, NULL);
                clGetKernelWorkGroupInfo(probes[pi].k, backend_ctx->device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(wgc), &wgc, NULL);
                clGetKernelWorkGroupInfo(probes[pi].k, backend_ctx->device, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE, sizeof(multc), &multc, NULL);
                fprintf(stderr, "[COK-PROBE] %s private=%5llu local=%6llu wg_cap=%4zu pref_mult=%zu\n",
                              probes[pi].name, (unsigned long long)pmc, (unsigned long long)lmc, wgc, multc);
            }
            fflush(stderr);
        }
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }


    // gemm_noshuffle_q4_k_q8_1_dp4a (dp4a dense prefill GEMM)
    if (backend_ctx->has_integer_dot_product) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q4_k_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q4_k_q8_1_dp4a.cl");
#endif
        // Per-device dp4a dense tile. The X2-tuned TILESIZE_N=32 over-occupies LDS on
        // X1 (1152 B/WG -> few resident WGs); TILESIZE_N=8 (288 B) lifts occupancy for
        // +57% pp512 on X1-85, byte-identical. X2E keeps 32. Env override wins.
        int q4k_dp4a_ts = (backend_ctx->adreno_gen == ADRENO_GPU_GEN::X1E) ? 8 : 32;
        if (const char * e = getenv("GGML_OPENCL_Q4K_DP4A_TS")) { q4k_dp4a_ts = atoi(e); }
        std::string dp4a_opts = compile_opts + " -DTILESIZE_N=" + std::to_string(q4k_dp4a_ts);
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), dp4a_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_q4_k_q8_1_dp4a", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_wimg = clCreateKernel(prog, "kernel_gemm_noshuffle_q4_k_q8_1_dp4a_wimg", &err), err));
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_wimg_aimg =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q4_k_q8_1_dp4a_wimg_aimg", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_wimg_aimg = nullptr; }
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_wimg_alds4 =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q4_k_q8_1_dp4a_wimg_alds4", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_wimg_alds4 = nullptr; }
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_wimg_agm =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q4_k_q8_1_dp4a_wimg_agm", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_wimg_agm = nullptr; }
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_alds4 =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q4_k_q8_1_dp4a_alds4", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_alds4 = nullptr; }
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_q4_k_splitk_reduce_f32 = clCreateKernel(prog, "kernel_gemm_q4_k_splitk_reduce_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        backend_ctx->q4k_dp4a_ts = q4k_dp4a_ts;

        // Narrow tile for the spec/MTP verify band. TILESIZE_N is compile-time: it
        // fixes the accumulator count (float4 acc[TILESIZE_N/4]) and the LDS staging
        // width, and token slots past ne1 are staged as zeros and computed anyway --
        // so one 32-wide tile does 2x the work at ne1=16 and 3.5x at ne1=9, which is
        // exactly the band a speculative verify lands in. Measured on X2-90 /
        // muse-glimmer-30B Q4_K_M: TILESIZE_N=16 is pp9 +28.8% / pp16 +27.9%, while
        // prefill still wants 32 (pp512 -14.1% at 16). So compile both and pick by
        // ne1. Tiling only -- padded columns are discarded -- so output is unchanged.
        int ts_narrow = (q4k_dp4a_ts > 16) ? 16 : q4k_dp4a_ts;
        if (const char * e = getenv("GGML_OPENCL_Q4K_DP4A_TS_NARROW")) { ts_narrow = atoi(e); }
        if (const char * e = getenv("GGML_OPENCL_Q4K_DP4A_NARROW_MAX")) {
            backend_ctx->q4k_dp4a_narrow_max = atoi(e);
        }
        backend_ctx->q4k_dp4a_ts_narrow = ts_narrow;
        if (ts_narrow != q4k_dp4a_ts) {
            std::string narrow_opts = compile_opts + " -DTILESIZE_N=" + std::to_string(ts_narrow);
            cl_program nprog = build_program_from_source(backend_ctx, kernel_src.c_str(), narrow_opts);
            CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_narrow = clCreateKernel(nprog, "kernel_gemm_noshuffle_q4_k_q8_1_dp4a", &err), err));
            CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_narrow_wimg = clCreateKernel(nprog, "kernel_gemm_noshuffle_q4_k_q8_1_dp4a_wimg", &err), err));
            backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_narrow_wimg_aimg =
                clCreateKernel(nprog, "kernel_gemm_noshuffle_q4_k_q8_1_dp4a_wimg_aimg", &err);
            if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_narrow_wimg_aimg = nullptr; }
            backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_narrow_wimg_alds4 =
                clCreateKernel(nprog, "kernel_gemm_noshuffle_q4_k_q8_1_dp4a_wimg_alds4", &err);
            if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_narrow_wimg_alds4 = nullptr; }
            backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_narrow_wimg_agm =
                clCreateKernel(nprog, "kernel_gemm_noshuffle_q4_k_q8_1_dp4a_wimg_agm", &err);
            if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_narrow_wimg_agm = nullptr; }
            backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_narrow_alds4 =
                clCreateKernel(nprog, "kernel_gemm_noshuffle_q4_k_q8_1_dp4a_alds4", &err);
            if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_narrow_alds4 = nullptr; }
            CL_CHECK(clReleaseProgram(nprog));
        }
        // Mid tile, for ne1 in (narrow_max, mid_max]. Same compile-time TILESIZE_N trick as the
        // narrow program above, one step wider: without it a 17-column batch pays for 32.
        // Built non-fatally -- a compiler that rejects a non-power-of-two TILESIZE_N leaves the
        // handles null and the dispatch falls back to the wide tile rather than aborting.
        {
            int ts_mid = backend_ctx->q4k_dp4a_ts_mid;
            if (const char * e = getenv("GGML_OPENCL_Q4K_DP4A_TS_MID"))  { ts_mid = atoi(e); }
            if (const char * e = getenv("GGML_OPENCL_Q4K_DP4A_MID_MAX")) {
                backend_ctx->q4k_dp4a_mid_max = atoi(e);
            }
            backend_ctx->q4k_dp4a_ts_mid = ts_mid;
            if (backend_ctx->q4k_dp4a_mid_max > backend_ctx->q4k_dp4a_narrow_max &&
                ts_mid != q4k_dp4a_ts && ts_mid != ts_narrow && ts_mid > 0) {
                std::string mid_opts = compile_opts + " -DTILESIZE_N=" + std::to_string(ts_mid);
                cl_program mprog = build_program_from_source_ex_cached(
                    backend_ctx, kernel_src.c_str(), mid_opts, /*fatal=*/false,
                    "gemm_noshuffle_q4_k_q8_1_dp4a_mid");
                if (mprog == nullptr) {
                    GGML_LOG_WARN("ggml_opencl: q4_K mid dp4a tile (TILESIZE_N=%d) did not build; "
                                  "ne1 in (%d, %d] falls back to the %d-wide tile\n",
                                  ts_mid, backend_ctx->q4k_dp4a_narrow_max,
                                  backend_ctx->q4k_dp4a_mid_max, q4k_dp4a_ts);
                } else {
                    auto mk = [&](const char * name) {
                        cl_int e2 = CL_SUCCESS;
                        cl_kernel k = clCreateKernel(mprog, name, &e2);
                        return e2 == CL_SUCCESS ? k : nullptr;
                    };
                    backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_mid            = mk("kernel_gemm_noshuffle_q4_k_q8_1_dp4a");
                    backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_mid_wimg       = mk("kernel_gemm_noshuffle_q4_k_q8_1_dp4a_wimg");
                    backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_mid_wimg_aimg  = mk("kernel_gemm_noshuffle_q4_k_q8_1_dp4a_wimg_aimg");
                    backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_mid_wimg_alds4 = mk("kernel_gemm_noshuffle_q4_k_q8_1_dp4a_wimg_alds4");
                    backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_mid_wimg_agm   = mk("kernel_gemm_noshuffle_q4_k_q8_1_dp4a_wimg_agm");
                    backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_mid_alds4      = mk("kernel_gemm_noshuffle_q4_k_q8_1_dp4a_alds4");
                    CL_CHECK(clReleaseProgram(mprog));
                }
                // The plain kernel is the one the dispatch always has a use for; if it did not
                // build, disable the mid tile entirely so selection stays consistent.
                if (backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_mid == nullptr) {
                    backend_ctx->q4k_dp4a_mid_max = backend_ctx->q4k_dp4a_narrow_max;
                }
            } else {
                backend_ctx->q4k_dp4a_mid_max = backend_ctx->q4k_dp4a_narrow_max;
            }
        }
        // Same question the cok family needed answered: does a variant spill? A
        // texture read has to be held in a register until its dp4a consumes it, so
        // an activation path that looks cheaper in instruction count can be paid for
        // in private memory - which on this device is uncached.
        if (getenv("GGML_OPENCL_DP4A_PROBE_RES")) {
            struct { const char * name; cl_kernel k; } dprobes[] = {
                { "q4K_dp4a       ", backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a },
                { "q4K_dp4a_wimg  ", backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_wimg },
                { "q4K_dp4a_aimg  ", backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_wimg_aimg },
                { "q4K_dp4a_alds4 ", backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_wimg_alds4 },
                { "q4K_nrw        ", backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_narrow },
                { "q4K_nrw_wimg   ", backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_narrow_wimg },
                { "q4K_nrw_aimg   ", backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_narrow_wimg_aimg },
                { "q4K_nrw_alds4  ", backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_narrow_wimg_alds4 },
                { "q4K_alds4_buf  ", backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_alds4 },
                { "q4K_nrw_alds4b ", backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_narrow_alds4 },
                { "q4K_agm        ", backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_wimg_agm },
                { "q4K_nrw_agm    ", backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_narrow_wimg_agm },
            };
            for (size_t pi = 0; pi < sizeof(dprobes)/sizeof(dprobes[0]); pi++) {
                if (dprobes[pi].k == nullptr) {
                    fprintf(stderr, "[DP4A-RES] %s (not built)\n", dprobes[pi].name);
                    continue;
                }
                cl_ulong pmc = 0, lmc = 0; size_t wgc = 0;
                clGetKernelWorkGroupInfo(dprobes[pi].k, backend_ctx->device, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof(pmc), &pmc, NULL);
                clGetKernelWorkGroupInfo(dprobes[pi].k, backend_ctx->device, CL_KERNEL_LOCAL_MEM_SIZE, sizeof(lmc), &lmc, NULL);
                clGetKernelWorkGroupInfo(dprobes[pi].k, backend_ctx->device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(wgc), &wgc, NULL);
                fprintf(stderr, "[DP4A-RES] %s private=%5llu local=%6llu wg_cap=%4zu\n",
                        dprobes[pi].name, (unsigned long long)pmc, (unsigned long long)lmc, wgc);
            }
            fflush(stderr);
        }
        GGML_LOG_CONT(".");
    }

    // the q8_0 row padding of pack_b_f16_coopmat, for the dp4a GEMM (load_cl_kernels_coopmat builds it on the 850)
    if (backend_ctx->has_integer_dot_product && backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E &&
        backend_ctx->mul_mat.kernel_q8_0_flat_to_ns_pad == nullptr) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "pack_b_f16_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("pack_b_f16_coopmat.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_q8_0_flat_to_ns_pad = clCreateKernel(prog, "kernel_q8_0_flat_to_ns_pad", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_q8_0_flat_to_ns_pad_d = clCreateKernel(prog, "kernel_q8_0_flat_to_ns_pad_d", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_copy_rows_unpad_f32 = clCreateKernel(prog, "kernel_copy_rows_unpad_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q8_0_q8_1_dp4a (dp4a dense q8_0 prefill GEMM)
    if (backend_ctx->has_integer_dot_product) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q8_0_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q8_0_q8_1_dp4a.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_q8_0_q8_1_dp4a", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a_wimg = clCreateKernel(prog, "kernel_gemm_noshuffle_q8_0_q8_1_dp4a_wimg", &err), err));
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a_alds4 =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q8_0_q8_1_dp4a_alds4", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a_alds4 = nullptr; }
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a_wimg_alds4 =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q8_0_q8_1_dp4a_wimg_alds4", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a_wimg_alds4 = nullptr; }
        CL_CHECK(clReleaseProgram(prog));

        // Narrow tile for the verify band. q8_0 had NO small-batch kernel at all: no mc3, no
        // cok, and the dp4a is gated N > 8, so a width-16 matmul paid a full 32-column tile.
        // The tell is in test-backend-ops perf (m=4096 k=14336): q8_0 runs 86.4 / 84.1 / 83.0 /
        // 82.4 / 81.3 GB/s at n=2/3/4/5/8 - FLAT, i.e. the same wall time for 2 columns as for
        // 8, which is fixed tile cost rather than proportional work. The same change was worth
        // +28% on q4_K at pp16. Opt-in via GGML_OPENCL_Q80_DP4A_TS_NARROW=16 while measured.
        // DEFAULT 16. Measured on X2-90 with the muse Q8_0 DFlash drafter, which decodes its
        // whole 16-token block in one pass so every matmul is ne1=16: 65.1 -> 59.0 ms per
        // drafter call (+10.3%), both 32-arms landing on 65.1 exactly. Set 32 to opt out.
        // NOTE: measure this at ne1 >= 9 only. The dp4a is gated N > 8, so an A/B at n<=8
        // moves nothing and reads as a null - that mistake was made here first.
        int q80_ts_narrow = 16;
        if (const char * e = getenv("GGML_OPENCL_Q80_DP4A_TS_NARROW")) { q80_ts_narrow = atoi(e); }
        if (const char * e = getenv("GGML_OPENCL_Q80_DP4A_NARROW_MAX")) {
            backend_ctx->q80_dp4a_narrow_max = atoi(e);
        }
        backend_ctx->q80_dp4a_ts_narrow = q80_ts_narrow;
        if (q80_ts_narrow != 32) {
            std::string nopts = compile_opts + " -DTILESIZE_N=" + std::to_string(q80_ts_narrow);
            cl_program nprog = build_program_from_source(backend_ctx, kernel_src.c_str(), nopts);
            backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a_narrow =
                clCreateKernel(nprog, "kernel_gemm_noshuffle_q8_0_q8_1_dp4a", &err);
            if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a_narrow = nullptr; }
            backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a_narrow_wimg =
                clCreateKernel(nprog, "kernel_gemm_noshuffle_q8_0_q8_1_dp4a_wimg", &err);
            if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a_narrow_wimg = nullptr; }
            backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a_narrow_alds4 =
                clCreateKernel(nprog, "kernel_gemm_noshuffle_q8_0_q8_1_dp4a_alds4", &err);
            if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a_narrow_alds4 = nullptr; }
            backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a_narrow_wimg_alds4 =
                clCreateKernel(nprog, "kernel_gemm_noshuffle_q8_0_q8_1_dp4a_wimg_alds4", &err);
            if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a_narrow_wimg_alds4 = nullptr; }
            CL_CHECK(clReleaseProgram(nprog));
        }
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q5_k_q8_1_dp4a (dp4a dense prefill GEMM for q5_K)
    if (backend_ctx->has_integer_dot_product) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q5_k_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q5_k_q8_1_dp4a.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_q5_k_q8_1_dp4a", &err), err));
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_q8_1_dp4a_act_vload4 =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q5_k_q8_1_dp4a_act_vload4", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_q8_1_dp4a_act_vload4 = nullptr; }
        CL_CHECK(clReleaseProgram(prog));

        // Narrow tile for the verify band. DEFAULT OFF -- UNMEASURABLE so far, not
        // "untried". The host path IS live (q5k_dense_dp4a_on defaults on for X2E), but
        // the only q5_K model available is a 2.7B mamba2, and llama-bench on it drifts
        // 4-11% between two IDENTICAL control arms -- larger than the effect. pp512 is
        // a built-in control there (ne1=512 cannot reach this tile) and it moved 3.8%.
        // A one-shot run suggested -7.9%; bracketing showed that was drift, not signal.
        // Settling this needs a real Q5_K_M model or fixed-shape q5_K perf cases, not a
        // whole-model bench. Opt in: GGML_OPENCL_Q5K_DP4A_TS_NARROW=16.
        int ts_narrow = 32;
        if (const char * e = getenv("GGML_OPENCL_Q5K_DP4A_TS_NARROW")) { ts_narrow = atoi(e); }
        if (const char * e = getenv("GGML_OPENCL_Q5K_DP4A_NARROW_MAX")) {
            backend_ctx->q5k_dp4a_narrow_max = atoi(e);
        }
        backend_ctx->q5k_dp4a_ts_narrow = ts_narrow;
        if (ts_narrow != 32) {
            std::string narrow_opts = compile_opts + " -DTILESIZE_N=" + std::to_string(ts_narrow);
            cl_program nprog = build_program_from_source(backend_ctx, kernel_src.c_str(), narrow_opts);
            CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_q8_1_dp4a_narrow = clCreateKernel(nprog, "kernel_gemm_noshuffle_q5_k_q8_1_dp4a", &err), err));
            CL_CHECK(clReleaseProgram(nprog));
        }
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q6_k_q8_1_dp4a (dp4a dense prefill GEMM for q6_K ffn_down/output)
    if (backend_ctx->has_integer_dot_product) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q6_k_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q6_k_q8_1_dp4a.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_q6_k_q8_1_dp4a", &err), err));
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_alds4 =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q6_k_q8_1_dp4a_alds4", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_alds4 = nullptr; }
        CL_CHECK(clReleaseProgram(prog));

        // Narrow tile for the verify band, same as q4_K: the kernel computes a full
        // TILESIZE_N columns whatever N is (slots past n_no_padding are staged as zeros),
        // so a 32-wide tile is 2x the work at N=16.
        //
        // DEFAULT ON (16). The earlier note here read "DEFAULT OFF: MEASURED A REGRESSION
        // ... adding q6_K costs 1.06% against q4_K alone" -- that measured NOTHING. This
        // kernel defined TILESIZE_N unconditionally, so the -DTILESIZE_N=16 below was
        // silently overridden and the "narrow" program compiled at 32, byte-identical to
        // the wide one. Guard added 2026-08-19; the tile is only now real, and it shows up
        // in the resource probe as local 1088 -> 544 B, private 320 -> 256, workgroup cap
        // 384 -> 512.
        //
        // Measured after the guard fix, muse-glimmer-30B Q4_K_M on Adreno X2-90, DFlash
        // agentic traffic at --spec-draft-p-min 0.3, 4 arms x 2 interleaved passes, every
        // arm's built-variant table captured from its own server log:
        //     base                 17.777    (17.811 / 17.744)
        //     narrow tile          17.959    (17.887 / 18.032)  +1.02%
        // The arms separate cleanly -- the narrow tile's worst pass beats the base's best.
        // Prefill is untouched (this band is N <= 16; the long-prompt prefill rate moves
        // 97.003 -> 97.029), and test-backend-ops MUL_MAT is unchanged at 1006 OK / 0 FAIL.
        // Opt out with GGML_OPENCL_Q6K_DP4A_TS_NARROW=32.
        int ts_narrow = 16;
        if (const char * e = getenv("GGML_OPENCL_Q6K_DP4A_TS_NARROW")) { ts_narrow = atoi(e); }
        if (const char * e = getenv("GGML_OPENCL_Q6K_DP4A_NARROW_MAX")) {
            backend_ctx->q6k_dp4a_narrow_max = atoi(e);
        }
        backend_ctx->q6k_dp4a_ts_narrow = ts_narrow;
        if (ts_narrow != 32) {
            // NON-FATAL. Until the guard above was added this program never once compiled
            // on any device, so turning it on by default introduces genuinely new code to
            // every Adreno at init -- and one part in the fleet has a compiler that
            // refuses K-quant kernels the others build. A variant that does not build
            // leaves its handles null, `use_narrow` stays false and the dispatch takes the
            // wide tile, rather than taking the whole backend down at load time.
            std::string narrow_opts = compile_opts + " -DTILESIZE_N=" + std::to_string(ts_narrow);
            cl_program nprog = build_program_from_source_ex_cached(
                backend_ctx, kernel_src.c_str(), narrow_opts, /*fatal=*/false,
                "gemm_noshuffle_q6_k_q8_1_dp4a_narrow");
            if (nprog == nullptr) {
                GGML_LOG_WARN("ggml_opencl: q6_K narrow dp4a tile (TILESIZE_N=%d) did not build; "
                              "the verify band falls back to the 32-wide tile\n", ts_narrow);
            } else {
                backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_narrow =
                    clCreateKernel(nprog, "kernel_gemm_noshuffle_q6_k_q8_1_dp4a", &err);
                if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_narrow = nullptr; }
                backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_narrow_alds4 =
                    clCreateKernel(nprog, "kernel_gemm_noshuffle_q6_k_q8_1_dp4a_alds4", &err);
                if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_narrow_alds4 = nullptr; }
                CL_CHECK(clReleaseProgram(nprog));
            }
        }
        // Mid tile, same non-fatal treatment as the narrow one above.
        {
            int ts_mid = backend_ctx->q6k_dp4a_ts_mid;
            if (const char * e = getenv("GGML_OPENCL_Q6K_DP4A_TS_MID"))  { ts_mid = atoi(e); }
            if (const char * e = getenv("GGML_OPENCL_Q6K_DP4A_MID_MAX")) {
                backend_ctx->q6k_dp4a_mid_max = atoi(e);
            }
            backend_ctx->q6k_dp4a_ts_mid = ts_mid;
            if (backend_ctx->q6k_dp4a_mid_max > backend_ctx->q6k_dp4a_narrow_max &&
                ts_mid > 0 && ts_mid != 32 && ts_mid != ts_narrow) {
                std::string mid_opts = compile_opts + " -DTILESIZE_N=" + std::to_string(ts_mid);
                cl_program mprog = build_program_from_source_ex_cached(
                    backend_ctx, kernel_src.c_str(), mid_opts, /*fatal=*/false,
                    "gemm_noshuffle_q6_k_q8_1_dp4a_mid");
                if (mprog == nullptr) {
                    GGML_LOG_WARN("ggml_opencl: q6_K mid dp4a tile (TILESIZE_N=%d) did not build; "
                                  "that band falls back to the 32-wide tile\n", ts_mid);
                } else {
                    backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_mid =
                        clCreateKernel(mprog, "kernel_gemm_noshuffle_q6_k_q8_1_dp4a", &err);
                    if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_mid = nullptr; }
                    CL_CHECK(clReleaseProgram(mprog));
                }
            }
        }

        // Weight-as-texture twins. The q4_K dense dp4a GEMM reads its weight plane
        // through an image1d_buffer and the q6_K MoE dp4a GEMM reads `ql` the same way;
        // the q6_K DENSE GEMM was the one left reading it as a plain buffer. Profiling
        // the verify pass at --spec-draft-p-min 0.3 put every dense GEMM on this device
        // at ~86 GB/s except this one, at 65.7 -- and its band (ne1 9..16) is now 48.7%
        // of the verify pass. Same -DQ6K_WIMG=1 body, so the two stay A/B-able.
        //
        // ⛔ MEASURED, AND IT IS NOT A DECODE WIN -- kept default OFF, kept in tree as the
        // recorded negative result. Same run as the narrow tile above (4 arms x 2
        // interleaved passes, reachability verified per arm):
        //     base 17.777 | narrow 17.959 (+1.02%) | texture 17.705 (-0.41%)
        //     | narrow+texture 17.901 (+0.70%, i.e. the texture SUBTRACTS from the tile)
        // The one thing it does help is prefill, where the wide kernel serves N > 16:
        // long-prompt prefill 97.003 -> 97.524 (+0.54%), and +0.68% stacked on the tile.
        // Not enough to pay for the decode loss on this model.
        //
        // 🔑 So the q6_K dp4a GEMM's 65.7 GB/s (against ~86 for every other dense GEMM
        // here) is NOT explained by the weight read path, and NOT by register pressure
        // either -- the resource probe puts q6_K at the SMALLEST private footprint in the
        // family, 320/304 B against q4_K's 400/336. Both obvious causes are now excluded;
        // whatever is left is in the unpack (16 narrow strided loads per 32-K step: 8
        // ushort ql + 8 uchar qh, the qh at one byte per lane) rather than the tile shape.
        //
        // OFF, and the extra programs are only COMPILED when it is on: an Adreno program
        // build is not free at startup and this doubles the count.
        static const char * q6k_wimg_env = getenv("GGML_OPENCL_Q6K_DENSE_DP4A_WIMG");
        backend_ctx->q6k_dense_wimg_on = q6k_wimg_env && (atoi(q6k_wimg_env) != 0);
        if (backend_ctx->q6k_dense_wimg_on) {
            const std::string wimg_opts = compile_opts + " -DQ6K_WIMG=1";
            cl_program wprog = build_program_from_source(backend_ctx, kernel_src.c_str(), wimg_opts);
            CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_wimg = clCreateKernel(wprog, "kernel_gemm_noshuffle_q6_k_q8_1_dp4a", &err), err));
            backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_wimg_alds4 =
                clCreateKernel(wprog, "kernel_gemm_noshuffle_q6_k_q8_1_dp4a_alds4", &err);
            if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_wimg_alds4 = nullptr; }
            CL_CHECK(clReleaseProgram(wprog));
            if (ts_narrow != 32) {
                const std::string nw_opts = wimg_opts + " -DTILESIZE_N=" + std::to_string(ts_narrow);
                cl_program nwprog = build_program_from_source(backend_ctx, kernel_src.c_str(), nw_opts);
                CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_narrow_wimg = clCreateKernel(nwprog, "kernel_gemm_noshuffle_q6_k_q8_1_dp4a", &err), err));
                backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_narrow_wimg_alds4 =
                    clCreateKernel(nwprog, "kernel_gemm_noshuffle_q6_k_q8_1_dp4a_alds4", &err);
                if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_narrow_wimg_alds4 = nullptr; }
                CL_CHECK(clReleaseProgram(nwprog));
            }
        }
        // q6_K is the ONLY dense format where the uint4 staging tile regressed at the wide
        // tile, and the only one whose inner loop holds a per-work-item array (uint qw[8],
        // on top of float4 acc[NGROUPS]). On the cok kernel that exact symptom was a spill:
        // replacing float8 out[4] with four named float8 took private 400 -> 272 B and the
        // workgroup cap 640 -> 896. Same probe as the q4_K family above, so the two are
        // directly comparable.
        if (getenv("GGML_OPENCL_DP4A_PROBE_RES")) {
            struct { const char * name; cl_kernel k; } q6probes[] = {
                { "q6K_dp4a       ", backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a },
                { "q6K_dp4a_alds4 ", backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_alds4 },
                { "q6K_nrw        ", backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_narrow },
                { "q6K_nrw_alds4  ", backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_narrow_alds4 },
                { "q6K_wimg       ", backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_wimg },
                { "q6K_wimg_alds4 ", backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_wimg_alds4 },
                { "q6K_nrw_wimg   ", backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_narrow_wimg },
                { "q6K_nrw_wimg_a4", backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_narrow_wimg_alds4 },
            };
            for (size_t pi = 0; pi < sizeof(q6probes)/sizeof(q6probes[0]); pi++) {
                if (q6probes[pi].k == nullptr) {
                    fprintf(stderr, "[DP4A-RES] %s (not built)\n", q6probes[pi].name);
                    continue;
                }
                cl_ulong pmc = 0, lmc = 0; size_t wgc = 0;
                clGetKernelWorkGroupInfo(q6probes[pi].k, backend_ctx->device, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof(pmc), &pmc, NULL);
                clGetKernelWorkGroupInfo(q6probes[pi].k, backend_ctx->device, CL_KERNEL_LOCAL_MEM_SIZE, sizeof(lmc), &lmc, NULL);
                clGetKernelWorkGroupInfo(q6probes[pi].k, backend_ctx->device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(wgc), &wgc, NULL);
                fprintf(stderr, "[DP4A-RES] %s private=%5llu local=%6llu wg_cap=%4zu\n",
                        q6probes[pi].name, (unsigned long long)pmc, (unsigned long long)lmc, wgc);
            }
            fflush(stderr);
        }
        GGML_LOG_CONT(".");
    }


    // gemm_noshuffle_q2_k_q8_1_dp4a / q3_k (dp4a dense prefill GEMMs over the planes).
    // Only dispatched with has_integer_dot_product, and a compiler without it rejects dp4a.
    if (backend_ctx->has_integer_dot_product) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q2_k_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q2_k_q8_1_dp4a.cl");
#endif
        backend_ctx->kquant_plane_gemm_ts_wide   = ggml_cl_kquant_plane_gemm_ts_wide();
        backend_ctx->kquant_plane_gemm_ts_narrow = ggml_cl_kquant_plane_gemm_ts_narrow();

        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(),
            compile_opts + " -DTILESIZE_N=" + std::to_string(backend_ctx->kquant_plane_gemm_ts_wide));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q2_k_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_q2_k_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));

        if (backend_ctx->kquant_plane_gemm_ts_narrow != backend_ctx->kquant_plane_gemm_ts_wide) {
            cl_program prog_n = build_program_from_source(backend_ctx, kernel_src.c_str(),
                compile_opts + " -DTILESIZE_N=" + std::to_string(backend_ctx->kquant_plane_gemm_ts_narrow));
            CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q2_k_q8_1_dp4a_narrow = clCreateKernel(prog_n, "kernel_gemm_noshuffle_q2_k_q8_1_dp4a", &err), err));
            CL_CHECK(clReleaseProgram(prog_n));
        } else {
            backend_ctx->mul_mat.kernel_gemm_noshuffle_q2_k_q8_1_dp4a_narrow =
                backend_ctx->mul_mat.kernel_gemm_noshuffle_q2_k_q8_1_dp4a;
        }
        GGML_LOG_CONT(".");
    }

    if (backend_ctx->has_integer_dot_product) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q3_k_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q3_k_q8_1_dp4a.cl");
#endif
        backend_ctx->kquant_plane_gemm_ts_wide   = ggml_cl_kquant_plane_gemm_ts_wide();
        backend_ctx->kquant_plane_gemm_ts_narrow = ggml_cl_kquant_plane_gemm_ts_narrow();

        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(),
            compile_opts + " -DTILESIZE_N=" + std::to_string(backend_ctx->kquant_plane_gemm_ts_wide));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q3_k_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_q3_k_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));

        if (backend_ctx->kquant_plane_gemm_ts_narrow != backend_ctx->kquant_plane_gemm_ts_wide) {
            cl_program prog_n = build_program_from_source(backend_ctx, kernel_src.c_str(),
                compile_opts + " -DTILESIZE_N=" + std::to_string(backend_ctx->kquant_plane_gemm_ts_narrow));
            CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q3_k_q8_1_dp4a_narrow = clCreateKernel(prog_n, "kernel_gemm_noshuffle_q3_k_q8_1_dp4a", &err), err));
            CL_CHECK(clReleaseProgram(prog_n));
        } else {
            backend_ctx->mul_mat.kernel_gemm_noshuffle_q3_k_q8_1_dp4a_narrow =
                backend_ctx->mul_mat.kernel_gemm_noshuffle_q3_k_q8_1_dp4a;
        }
        GGML_LOG_CONT(".");
    }

    // quant_a_q8_1 (plain activation q8_1 pre-pass for the dense dp4a GEMM)
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "quant_a_q8_1.cl.h"
        };
#else
        const std::string kernel_src = read_file("quant_a_q8_1.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_quant_a_q8_1 = clCreateKernel(prog, "kernel_quant_a_q8_1", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_quant_a_q8_1_clamp = clCreateKernel(prog, "kernel_quant_a_q8_1_clamp", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_quant_a_q8_1_geglu = clCreateKernel(prog, "kernel_quant_a_q8_1_geglu", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_quant_a_q8_1_gelu = clCreateKernel(prog, "kernel_quant_a_q8_1_gelu", &err), err));
        if (use_adreno_bin_kernels(backend_ctx)) {
            CL_CHECK((backend_ctx->mul_mat.kernel_quant_b_q8_1_dp4a_a7 = clCreateKernel(prog, "kernel_quant_b_q8_1_dp4a_a7", &err), err));
            ggml_cl_a7_dp4a_gemm & g_q4_0 = backend_ctx->mul_mat.a7_dp4a_q4_0;
            load_a7_dp4a_gemm(backend_ctx, g_q4_0, "gemm_noshuffle_q4_0_q8_1_dp4a_ila_a7", 320, false, 32, 0, 8);
            if (g_q4_0.gemm) {
                cl_uint zero = 0;
                CL_CHECK(clSetKernelArg(g_q4_0.gemm,  9, sizeof(cl_uint), &zero));
                CL_CHECK(clSetKernelArg(g_q4_0.gemm, 10, sizeof(cl_uint), &zero));
            }
            load_a7_dp4a_gemm(backend_ctx, backend_ctx->mul_mat.a7_dp4a_q4_K, "gemm_noshuffle_q4_k_q8_1_dp4a_ila_a7", 320, false, 256, 0, 0);
            load_a7_dp4a_gemm(backend_ctx, backend_ctx->mul_mat.a7_dp4a_q6_K, "gemm_noshuffle_q6_k_q8_1_dp4a_ila_a7", 384, true,  256, 2, 32);
            load_a7_dp4a_gemm(backend_ctx, backend_ctx->mul_mat.a7_dp4a_q5_K, "gemm_noshuffle_q5_k_q8_1_dp4a_ila_a7", 320, false, 256, 0, 0);
            load_a7_dp4a_gemm(backend_ctx, backend_ctx->mul_mat.a7_dp4a_q8_0, "gemm_noshuffle_q8_0_q8_1_dp4a_ila_a7", 320, true,  256, 1, 128);
        }
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_q4_k_f32
    {
        std::string CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std +
                                       " -cl-mad-enable ";
        if (backend_ctx->has_vector_subgroup_broadcast) {
            CL_gemv_compile_opts += " -DVECTOR_SUB_GROUP_BROADCAST ";
        }
        // Opt-in: dequant-once-per-block mc3 verify GEMV (factors q4_K dequant
        // out of the 3-column loop; byte-identical, lower spill). A/B vs the
        // shipped inline mc3 in the same binary.
        if (getenv("GGML_OPENCL_Q4K_MC3_DQ")) {
            CL_gemv_compile_opts += " -DQ4K_MC3_DEQUANT_ONCE ";
        }
        // Opt-in: LDS-staged dequant mc3 verify GEMV (stages the dequantized
        // q4_K weights in __local instead of private regs that spill to slow
        // global on Adreno; byte-identical). A/B vs inline + dequant-once.
        if (getenv("GGML_OPENCL_Q4K_MC3_LDS")) {
            CL_gemv_compile_opts += " -DQ4K_MC3_DEQUANT_LDS ";
        }
        if (getenv("GGML_OPENCL_MEGA_REGULAR")) {
            CL_gemv_compile_opts += " -DMEGA_REGULAR ";   // megakernel: regular scratch r/w (no atomics)
        }
        if (backend_ctx->adreno_gen == ADRENO_GPU_GEN::A6X) {
            CL_gemv_compile_opts += " -DGGML_CL_A6X_CONSTFOLD_FIX";
        }

#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_q4_k_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_q4_k_f32.cl");
#endif

        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), CL_gemv_compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32 = clCreateKernel(prog, "kernel_gemv_noshuffle_q4_k_f32", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_mc3 = clCreateKernel(prog, "kernel_gemv_noshuffle_q4_k_f32_mc3", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemma4_perlayer_block = clCreateKernel(prog, "kernel_gemma4_perlayer_block", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemma4_perlayer_block_f32 = clCreateKernel(prog, "kernel_gemma4_perlayer_block_f32", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_splitk = clCreateKernel(prog, "kernel_gemv_noshuffle_q4_k_f32_splitk", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32 = clCreateKernel(prog, "kernel_gemv_splitk_reduce_f32", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_glu = clCreateKernel(prog, "kernel_gemv_noshuffle_q4_k_f32_glu", &err), err));
        CL_CHECK(clReleaseProgram(prog));

        // The base and fused GLU GEMVs over the bin (32b-transposed) plane of the q4_K bin
        // kernels: only the weight fetch differs (Q4K_LD2 in the kernel source). Not fatal; a
        // null kernel keeps the one-row bin GEMV and the unfused GLU.
        backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_bin     = nullptr;
        backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_glu_bin = nullptr;
        if (backend_ctx->gpu_family == GPU_FAMILY::ADRENO) {
            cl_program prog_bin = build_program_from_source_ex_cached(backend_ctx, kernel_src.c_str(),
                CL_gemv_compile_opts + " -DQ4K_BIN", /*fatal=*/false, "gemv_noshuffle_q4_k_f32 bin");
            if (prog_bin) {
                backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_bin     = clCreateKernel(prog_bin, "kernel_gemv_noshuffle_q4_k_f32", &err);
                if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_bin = nullptr; }
                backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_glu_bin = clCreateKernel(prog_bin, "kernel_gemv_noshuffle_q4_k_f32_glu", &err);
                if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_glu_bin = nullptr; }
                // Four rows per lane, all operands images: default on X1E (on the 850 the fused
                // GLU above decodes faster); GGML_OPENCL_Q4K_BIN_R4=0/1 turns it off/on.
                const char * r4_env = getenv("GGML_OPENCL_Q4K_BIN_R4");
                const bool r4 = (r4_env && r4_env[0]) ? r4_env[0] != '0' : backend_ctx->adreno_gen == ADRENO_GPU_GEN::X1E;
                if (r4) {
                    cl_kernel k4  = clCreateKernel(prog_bin, "kernel_gemv_q4_k_bin_r4", &err);
                    cl_kernel k4g = err == CL_SUCCESS ? clCreateKernel(prog_bin, "kernel_gemv_q4_k_bin_r4_glu", &err) : nullptr;
                    if (err == CL_SUCCESS) {
                        backend_ctx->mul_mat.kernel_gemv_q4_k_bin_r4     = k4;
                        backend_ctx->mul_mat.kernel_gemv_q4_k_bin_r4_glu = k4g;
                    } else if (k4) {
                        clReleaseKernel(k4);
                    }
                }
                CL_CHECK(clReleaseProgram(prog_bin));
            }
        }
        GGML_LOG_CONT(".");
    }

    backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_32b_trans = nullptr;
    backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_32b_trans_ila_a8_bin = nullptr;
    backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_32b_trans_ila_a7_bin = nullptr;
    backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_ila_a8_bin = nullptr;
    {
        if (backend_ctx->has_vector_subgroup_broadcast) {
            std::string opts = std::string("-cl-std=") + opencl_c_std +
                                           " -cl-mad-enable "
                                           " -DSIMDGROUP_WIDTH=" +
                                           std::to_string(backend_ctx->adreno_wave_size);
#ifdef GGML_OPENCL_EMBED_KERNELS
            const std::string kernel_src {
                #include "gemv_noshuffle_q4_k_f32_32b_trans.cl.h"
            };
#else
            const std::string kernel_src = read_file("gemv_noshuffle_q4_k_f32_32b_trans.cl");
#endif
            cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), opts);
            CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_32b_trans =
                clCreateKernel(prog, "gemv_noshuffle_q4_k_f32_32b_trans", &err), err));
            backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_32b_trans_splitk =
                clCreateKernel(prog, "gemv_noshuffle_q4_k_f32_32b_trans_splitk", &err);
            if (err != CL_SUCCESS) {
                backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_32b_trans_splitk = nullptr;
            }
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }

        if (use_adreno_bin_kernels(backend_ctx)) {
            size_t bin_size = 0;
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_noshuffle_q4_k_f32_32b_trans_ila_a8", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program bin_prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, "", bin_size);

                CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_32b_trans_ila_a8_bin =
                    clCreateKernel(bin_prog, "kernel_gemm_noshuffle_q4_k_f32_32b_trans_ila_a8", &err), err));
                CL_CHECK(clReleaseProgram(bin_prog));
                GGML_LOG_CONT(".");
            }

            kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_noshuffle_q4_k_f32_32b_trans_ila_a7", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program bin_prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, "", bin_size);

                CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_32b_trans_ila_a7_bin =
                    clCreateKernel(bin_prog, "kernel_gemm_noshuffle_q4_k_f32_32b_trans_ila_a7", &err), err));
                CL_CHECK(clReleaseProgram(bin_prog));
                GGML_LOG_CONT(".");
            }

            kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_noshuffle_q4_k_q8_1_dp4a_ila_a8", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program bin_prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, "", bin_size);

                CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_ila_a8_bin =
                    clCreateKernel(bin_prog, "kernel_gemm_noshuffle_q4_k_q8_1_dp4a_ila_a8", &err), err));
                CL_CHECK(clReleaseProgram(bin_prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    std::string CL_moe_compile_opts = std::string("-cl-std=") + opencl_c_std +
            " -cl-mad-enable "
            " -cl-fast-relaxed-math";

    // gemv_noshuffle_q4_k_f32_o4 - 4-output-per-WI variant for the long-vocab
    // q4_K lm_head/embed GEMV (shares one activation read across 4 output rows).
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_q4_k_f32_o4.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_q4_k_f32_o4.cl");
#endif
        std::string CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std + " -cl-mad-enable ";
        if (backend_ctx->has_vector_subgroup_broadcast) {
            CL_gemv_compile_opts += " -DVECTOR_SUB_GROUP_BROADCAST ";
        }
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), CL_gemv_compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_o4 = clCreateKernel(prog, "kernel_gemv_noshuffle_q4_k_f32_o4", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_q4_k_f32_tiled — tiled-wide canonical layout, default ON on X2E
    // (GGML_OPENCL_Q4K_GEMV_TILED forces either way; separate convert + GEMV; weights via
    // __global). use_q4k_tiled() restricts it to ne1 >= 32768 (vocab-scale heads only).
    // int-dot-only kernel.
    if (backend_ctx->has_integer_dot_product) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_q4_k_f32_tiled.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_q4_k_f32_tiled.cl");
#endif
        std::string compile_opts = std::string("-cl-std=") + opencl_c_std + " -cl-mad-enable ";
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_tiled =
            clCreateKernel(prog, "kernel_gemv_noshuffle_q4_k_f32_tiled", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_tiled2 =
            clCreateKernel(prog, "kernel_gemv_noshuffle_q4_k_f32_tiled2", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_K_f32_tiled_dp4a =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q4_K_f32_tiled_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_moe_q4_1_f32_ns
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_moe_q4_1_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_moe_q4_1_f32_ns.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemv_moe_q4_1_f32_ns = clCreateKernel(prog, "kernel_gemv_moe_q4_1_f32_ns", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_moe_q4_1_f32_ns
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q4_1_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q4_1_f32_ns.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_f32_ns = clCreateKernel(prog, "kernel_gemm_moe_q4_1_f32_ns", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_moe_q4_1_f32_ns_bin
    {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_f32_ns_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q4_1_f32_ns_ila", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_f32_ns_bin = clCreateKernel(prog, "kernel_gemm_moe_q4_1_f32_ns_ila", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemv_moe_mxfp4_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_moe_mxfp4_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_moe_mxfp4_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemv_moe_mxfp4_f32 = clCreateKernel(prog, "kernel_gemv_moe_mxfp4_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_moe_mxfp4_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_mxfp4_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_mxfp4_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_f32 = clCreateKernel(prog, "kernel_gemm_moe_mxfp4_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_moe_q4_0_f32_ns
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_moe_q4_0_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_moe_q4_0_f32_ns.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemv_moe_q4_0_f32_ns = clCreateKernel(prog, "kernel_gemv_moe_q4_0_f32_ns", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_moe_q4_0_f32_ns
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q4_0_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q4_0_f32_ns.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_f32_ns = clCreateKernel(prog, "kernel_gemm_moe_q4_0_f32_ns", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_moe_q4_0_f32_ns_bin
    {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_f32_ns_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q4_0_f32_ns_ila", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_f32_ns_bin = clCreateKernel(prog, "kernel_gemm_moe_q4_0_f32_ns_ila", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_q8_0_f32_ns
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q8_0_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q8_0_f32_ns.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q8_0_f32_ns = clCreateKernel(prog, "kernel_gemm_moe_q8_0_f32_ns", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_moe_f16_f32_ns (f16 / bf16 experts)
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_f16_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_f16_f32_ns.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_f16_f32_ns = clCreateKernel(prog, "kernel_gemm_moe_f16_f32_ns", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_moe_q5_0_f32_ns
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_moe_q5_0_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_moe_q5_0_f32_ns.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemv_moe_q5_0_f32_ns = clCreateKernel(prog, "kernel_gemv_moe_q5_0_f32_ns", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_moe_q5_0_f32_ns
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q5_0_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q5_0_f32_ns.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q5_0_f32_ns = clCreateKernel(prog, "kernel_gemm_moe_q5_0_f32_ns", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_moe_q5_1_f32_ns
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_moe_q5_1_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_moe_q5_1_f32_ns.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemv_moe_q5_1_f32_ns = clCreateKernel(prog, "kernel_gemv_moe_q5_1_f32_ns", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_moe_q5_1_f32_ns
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q5_1_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q5_1_f32_ns.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q5_1_f32_ns = clCreateKernel(prog, "kernel_gemm_moe_q5_1_f32_ns", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_moe_q4_k_f32_ns
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_moe_q4_k_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_moe_q4_k_f32_ns.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemv_moe_q4_k_f32_ns = clCreateKernel(prog, "kernel_gemv_moe_q4_k_f32_ns", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_moe_q4_k_f32_ns_glu = clCreateKernel(prog, "kernel_gemv_moe_q4_k_f32_ns_glu", &err), err));
        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemv_moe_q4_k_f32_ns_wimg = clCreateKernel(prog, "kernel_gemv_moe_q4_k_f32_ns_wimg", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_moe_q4_k_f32_ns_glu_wimg = clCreateKernel(prog, "kernel_gemv_moe_q4_k_f32_ns_glu_wimg", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_moe_q4_k_f32_ns_glu2 = clCreateKernel(prog, "kernel_gemv_moe_q4_k_f32_ns_glu2", &err), err));
        backend_ctx->mul_mat.kernel_gemv_moe_q4_k_f32_ns_glu_cs = clCreateKernel(prog, "kernel_gemv_moe_q4_k_f32_ns_glu_cs", &err);
        if (err != CL_SUCCESS) {
            backend_ctx->mul_mat.kernel_gemv_moe_q4_k_f32_ns_glu_cs = nullptr;
        }
        backend_ctx->mul_mat.kernel_gemv_moe_q4_k_f32_ns_glu2_cs = clCreateKernel(prog, "kernel_gemv_moe_q4_k_f32_ns_glu2_cs", &err);
        if (err != CL_SUCCESS) {
            backend_ctx->mul_mat.kernel_gemv_moe_q4_k_f32_ns_glu2_cs = nullptr;
        }
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_moe_q4_k_f32_ns
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q4_k_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q4_k_f32_ns.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_f32_ns = clCreateKernel(prog, "kernel_gemm_moe_q4_k_f32_ns", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_moe_q4_k_f32_ns_bin
    {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_f32_ns_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q4_k_f32_ns_ila", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_f32_ns_bin = clCreateKernel(prog, "kernel_gemm_moe_q4_k_f32_ns_ila", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_q4_k_q8_1_dp4a (dp4a prefill GEMM)
    if (backend_ctx->has_integer_dot_product) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q4_k_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q4_k_q8_1_dp4a.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_moe_q4_k_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));

        // Two-rows-per-lane build (-DMOE_RB2), taken where the 128-row tile divides ne01.
        // GGML_OPENCL_MOE_RB2=0 opts out.
        if (!ggml_cl_env_flag_zero("GGML_OPENCL_MOE_RB2")) {
            const std::string o_rb2 = CL_moe_compile_opts + " -DMOE_RB2";
            cl_program p_rb2 = build_program_from_source(backend_ctx, kernel_src.c_str(), o_rb2.c_str());
            CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_q8_1_dp4a_rb2 = clCreateKernel(p_rb2, "kernel_gemm_moe_q4_k_q8_1_dp4a", &err), err));
            CL_CHECK(clReleaseProgram(p_rb2));
        }
        GGML_LOG_CONT(".");
    }

    // gemm_moe_iq4_xs_q8_1_dp4a (dp4a prefill GEMM over AoS iq4_xs experts)
    if (backend_ctx->has_integer_dot_product) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_iq4_xs_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_iq4_xs_q8_1_dp4a.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_iq4_xs_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_moe_iq4_xs_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_moe_q4_k_q8_1_dp4a_bin (dp4a prefill GEMM)
    if (backend_ctx->has_integer_dot_product) {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_q8_1_dp4a_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q4_k_q8_1_dp4a_ila", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_q8_1_dp4a_bin = clCreateKernel(prog, "kernel_gemm_moe_q4_k_q8_1_dp4a_ila", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_mxfp4_q8_1_dp4a (dp4a prefill GEMM)
    if (backend_ctx->has_integer_dot_product) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_mxfp4_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_mxfp4_q8_1_dp4a.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_moe_mxfp4_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_moe_mxfp4_q8_1_dp4a_bin (dp4a prefill GEMM)
    if (backend_ctx->has_integer_dot_product) {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_q8_1_dp4a_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_mxfp4_q8_1_dp4a_ila", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_q8_1_dp4a_bin = clCreateKernel(prog, "kernel_gemm_moe_mxfp4_q8_1_dp4a_ila", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_mxfp4_q8_1_dp4a_ldck_bin (dp4a prefill GEMM, X1; the kernel library
    // serves it only where the plain mxfp4 dp4a bin kernel is absent)
    if (backend_ctx->has_integer_dot_product) {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_q8_1_dp4a_ldck_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_mxfp4_q8_1_dp4a_ila_ldck", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_q8_1_dp4a_ldck_bin = clCreateKernel(prog, "kernel_gemm_moe_mxfp4_q8_1_dp4a_ila_ldck", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_mxfp4_q8_1_dp4a_malu_bin (malu int8 prefill GEMM, A850)
    if (backend_ctx->has_integer_dot_product) {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_q8_1_dp4a_malu_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_mxfp4_q8_1_dp4a_ila_malu", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_q8_1_dp4a_malu_bin = clCreateKernel(prog, "kernel_gemm_moe_mxfp4_q8_1_dp4a_ila_malu", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_q4_0_q8_1_dp4a_malu_bin (malu int8 prefill GEMM, A850)
    if (backend_ctx->has_integer_dot_product) {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_q8_1_dp4a_malu_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q4_0_q8_1_dp4a_ila_malu", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_q8_1_dp4a_malu_bin = clCreateKernel(prog, "kernel_gemm_moe_q4_0_q8_1_dp4a_ila_malu", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_q4_1_q8_1_dp4a_bin (dp4a prefill GEMM)
    if (backend_ctx->has_integer_dot_product) {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_q8_1_dp4a_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q4_1_q8_1_dp4a_ila", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_q8_1_dp4a_bin = clCreateKernel(prog, "kernel_gemm_moe_q4_1_q8_1_dp4a_ila", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_q5_0_q8_1_dp4a_bin (dp4a prefill GEMM)
    if (backend_ctx->has_integer_dot_product) {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q5_0_q8_1_dp4a_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q5_0_q8_1_dp4a_ila", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q5_0_q8_1_dp4a_bin = clCreateKernel(prog, "kernel_gemm_moe_q5_0_q8_1_dp4a_ila", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_q5_1_q8_1_dp4a_bin (dp4a prefill GEMM)
    if (backend_ctx->has_integer_dot_product) {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q5_1_q8_1_dp4a_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q5_1_q8_1_dp4a_ila", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q5_1_q8_1_dp4a_bin = clCreateKernel(prog, "kernel_gemm_moe_q5_1_q8_1_dp4a_ila", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_q5_k_q8_1_dp4a_bin (dp4a prefill GEMM)
    if (backend_ctx->has_integer_dot_product) {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q5_k_q8_1_dp4a_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q5_k_q8_1_dp4a_ila", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q5_k_q8_1_dp4a_bin = clCreateKernel(prog, "kernel_gemm_moe_q5_k_q8_1_dp4a_ila", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_q4_1_q8_1_dp4a_malu_bin (malu int8 prefill GEMM, A850)
    if (backend_ctx->has_integer_dot_product) {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_q8_1_dp4a_malu_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q4_1_q8_1_dp4a_ila_malu", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_q8_1_dp4a_malu_bin = clCreateKernel(prog, "kernel_gemm_moe_q4_1_q8_1_dp4a_ila_malu", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_q5_0_q8_1_dp4a_malu_bin (malu int8 prefill GEMM, A850)
    if (backend_ctx->has_integer_dot_product) {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q5_0_q8_1_dp4a_malu_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q5_0_q8_1_dp4a_ila_malu", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q5_0_q8_1_dp4a_malu_bin = clCreateKernel(prog, "kernel_gemm_moe_q5_0_q8_1_dp4a_ila_malu", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_q5_1_q8_1_dp4a_malu_bin (malu int8 prefill GEMM, A850)
    if (backend_ctx->has_integer_dot_product) {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q5_1_q8_1_dp4a_malu_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q5_1_q8_1_dp4a_ila_malu", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q5_1_q8_1_dp4a_malu_bin = clCreateKernel(prog, "kernel_gemm_moe_q5_1_q8_1_dp4a_ila_malu", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_q4_k_q8_1_dp4a_malu_bin (malu int8 prefill GEMM, A850)
    if (backend_ctx->has_integer_dot_product) {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_q8_1_dp4a_malu_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q4_k_q8_1_dp4a_ila_malu", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_q8_1_dp4a_malu_bin = clCreateKernel(prog, "kernel_gemm_moe_q4_k_q8_1_dp4a_ila_malu", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_q5_k_q8_1_dp4a_malu_bin (malu int8 prefill GEMM, A850)
    if (backend_ctx->has_integer_dot_product) {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q5_k_q8_1_dp4a_malu_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q5_k_q8_1_dp4a_ila_malu", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q5_k_q8_1_dp4a_malu_bin = clCreateKernel(prog, "kernel_gemm_moe_q5_k_q8_1_dp4a_ila_malu", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_q6_k_q8_1_dp4a_malu_bin (malu int8 prefill GEMM, A850)
    if (backend_ctx->has_integer_dot_product) {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_q8_1_dp4a_malu_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q6_k_q8_1_dp4a_ila_malu", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_q8_1_dp4a_malu_bin = clCreateKernel(prog, "kernel_gemm_moe_q6_k_q8_1_dp4a_ila_malu", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_q4_0_q8_1_dp4a (dp4a prefill GEMM)
    if (backend_ctx->has_integer_dot_product) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q4_0_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q4_0_q8_1_dp4a.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_moe_q4_0_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));

        const std::string opts_q41 = CL_moe_compile_opts + " -DMOE_Q41";
        cl_program prog_q41 =
            build_program_from_source(backend_ctx, kernel_src.c_str(), opts_q41.c_str());
        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_q8_1_dp4a = clCreateKernel(prog_q41, "kernel_gemm_moe_q4_1_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog_q41));

        // Two-rows-per-lane builds of both (-DMOE_RB2), taken where the 128-row tile divides ne01.
        // GGML_OPENCL_MOE_RB2=0 opts out.
        if (!ggml_cl_env_flag_zero("GGML_OPENCL_MOE_RB2")) {
            const std::string o40 = CL_moe_compile_opts + " -DMOE_RB2";
            const std::string o41 = CL_moe_compile_opts + " -DMOE_RB2 -DMOE_Q41";
            cl_program p40 = build_program_from_source(backend_ctx, kernel_src.c_str(), o40.c_str());
            cl_program p41 = build_program_from_source(backend_ctx, kernel_src.c_str(), o41.c_str());
            CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_q8_1_dp4a_rb2 = clCreateKernel(p40, "kernel_gemm_moe_q4_0_q8_1_dp4a", &err), err));
            CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_q8_1_dp4a_rb2 = clCreateKernel(p41, "kernel_gemm_moe_q4_1_q8_1_dp4a", &err), err));
            CL_CHECK(clReleaseProgram(p40));
            CL_CHECK(clReleaseProgram(p41));
        }
        GGML_LOG_CONT(".");
    }

    // gemm_moe_q4_0_q8_1_dp4a_bin (dp4a prefill GEMM)
    if (backend_ctx->has_integer_dot_product) {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_q8_1_dp4a_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q4_0_q8_1_dp4a_ila", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_q8_1_dp4a_bin = clCreateKernel(prog, "kernel_gemm_moe_q4_0_q8_1_dp4a_ila", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }


    // gemm_moe_q8_1_dp4a (generic dp4a MoE GEMM; MOE_QT=80 -> q8_0 expert variant, opt-in)
    if (backend_ctx->has_integer_dot_product) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q8_1_dp4a.cl");
#endif
        const std::string opts80 = CL_moe_compile_opts + " -DMOE_QT=80";
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), opts80.c_str());
        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q8_1_dp4a_q80 = clCreateKernel(prog, "kernel_gemm_moe_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));

        const std::string opts50 = CL_moe_compile_opts + " -DMOE_QT=50";
        cl_program prog50 =
            build_program_from_source(backend_ctx, kernel_src.c_str(), opts50.c_str());
        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q8_1_dp4a_q50 = clCreateKernel(prog50, "kernel_gemm_moe_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog50));

        const std::string opts5 = CL_moe_compile_opts + " -DMOE_QT=5";
        cl_program prog5 =
            build_program_from_source(backend_ctx, kernel_src.c_str(), opts5.c_str());
        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q8_1_dp4a_q5k = clCreateKernel(prog5, "kernel_gemm_moe_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog5));
        GGML_LOG_CONT(".");
    }

    // moe_reorder_quant_a_q8_1 (fused reorder + q8_1 quant)
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "moe_reorder_quant_a_q8_1.cl.h"
        };
#else
        const std::string kernel_src = read_file("moe_reorder_quant_a_q8_1.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_moe_reorder_quant_a_q8_1 = clCreateKernel(prog, "kernel_moe_reorder_quant_a_q8_1", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // transpose_activation_q8 (per-tile transpose of q8_1 activations for the ldck
    // dp4a GEMM); only the ldck bin kernel consumes it
    if (backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_q8_1_dp4a_ldck_bin) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "transpose_activation_q8.cl.h"
        };
#else
        const std::string kernel_src = read_file("transpose_activation_q8.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_transpose_activation_q8 = clCreateKernel(prog, "kernel_transpose_activation_q8", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_moe_q5_k_f32_ns
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_moe_q5_k_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_moe_q5_k_f32_ns.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemv_moe_q5_k_f32_ns = clCreateKernel(prog, "kernel_gemv_moe_q5_k_f32_ns", &err), err));
        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemv_moe_q5_k_f32_ns_glu2 = clCreateKernel(prog, "kernel_gemv_moe_q5_k_f32_ns_glu2", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_moe_q5_k_f32_ns
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q5_k_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q5_k_f32_ns.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q5_k_f32_ns = clCreateKernel(prog, "kernel_gemm_moe_q5_k_f32_ns", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_moe_q6_k_f32_ns
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_moe_q6_k_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_moe_q6_k_f32_ns.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemv_moe_q6_k_f32_ns = clCreateKernel(prog, "kernel_gemv_moe_q6_k_f32_ns", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_moe_q6_k_f32_ns
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q6_k_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q6_k_f32_ns.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_f32_ns = clCreateKernel(prog, "kernel_gemm_moe_q6_k_f32_ns", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_moe_q6_k_f32_ns_bin
    {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_f32_ns_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q6_k_f32_ns_ila", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_f32_ns_bin = clCreateKernel(prog, "kernel_gemm_moe_q6_k_f32_ns_ila", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_q6_k_q8_1_dp4a (dp4a q6_K MoE prefill GEMM)
    if (backend_ctx->has_integer_dot_product) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q6_k_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q6_k_q8_1_dp4a.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_moe_q6_k_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_moe_q6_k_q8_1_dp4a_bin (dp4a prefill GEMM)
    if (backend_ctx->has_integer_dot_product) {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_q8_1_dp4a_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q6_k_q8_1_dp4a_ila", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_q8_1_dp4a_bin = clCreateKernel(prog, "kernel_gemm_moe_q6_k_q8_1_dp4a_ila", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemv_moe_mxfp4_f32_ns
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_moe_mxfp4_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_moe_mxfp4_f32_ns.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemv_moe_mxfp4_f32_ns = clCreateKernel(prog, "kernel_gemv_moe_mxfp4_f32_ns", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_moe_mxfp4_f32_ns_glu = clCreateKernel(prog, "kernel_gemv_moe_mxfp4_f32_ns_glu", &err), err));
        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemv_moe_mxfp4_f32_ns_wimg = clCreateKernel(prog, "kernel_gemv_moe_mxfp4_f32_ns_wimg", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_moe_mxfp4_f32_ns_glu_wimg = clCreateKernel(prog, "kernel_gemv_moe_mxfp4_f32_ns_glu_wimg", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_moe_mxfp4_f32_ns
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_mxfp4_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_mxfp4_f32_ns.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

            CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_f32_ns = clCreateKernel(prog, "kernel_gemm_moe_mxfp4_f32_ns", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
    }

    // gemm_moe_mxfp4_f32_ns_bin
    {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_f32_ns_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_mxfp4_f32_ns_ila", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_f32_ns_bin = clCreateKernel(prog, "kernel_gemm_moe_mxfp4_f32_ns_ila", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // moe_reorder_b
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "moe_reorder_b.cl.h"
        };
#else
        const std::string kernel_src = read_file("moe_reorder_b.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_moe_reorder_b = clCreateKernel(prog, "kernel_moe_reorder_b", &err), err));
        CL_CHECK((backend_ctx->mul_mat_id.kernel_moe_reorder_b_f16 = clCreateKernel(prog, "kernel_moe_reorder_b_f16", &err), err));
        CL_CHECK((backend_ctx->mul_mat_id.kernel_moe_reorder_b_f16_packed = clCreateKernel(prog, "kernel_moe_reorder_b_f16_packed", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_k_f32_32b_trans = nullptr;
    backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_f32_32b_trans_ila_a8_bin = nullptr;
    backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_f32_32b_trans_ila_a7_bin = nullptr;
    backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_ila_a8_bin = nullptr;
    {
        if (backend_ctx->has_vector_subgroup_broadcast) {
            std::string opts = std::string("-cl-std=") + opencl_c_std +
                                           " -cl-mad-enable "
                                           " -DSIMDGROUP_WIDTH=" +
                                           std::to_string(backend_ctx->adreno_wave_size);
#ifdef GGML_OPENCL_EMBED_KERNELS
            const std::string kernel_src {
                #include "gemv_noshuffle_q6_k_f32_32b_trans.cl.h"
            };
#else
            const std::string kernel_src = read_file("gemv_noshuffle_q6_k_f32_32b_trans.cl");
#endif
            cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), opts);
            CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_k_f32_32b_trans =
                clCreateKernel(prog, "kernel_gemv_noshuffle_q6_k_f32_32b_trans", &err), err));
            CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_k_f32_32b_trans_sb =
                clCreateKernel(prog, "kernel_gemv_noshuffle_q6_k_f32_32b_trans_sb", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }

        if (use_adreno_bin_kernels(backend_ctx)) {
            size_t bin_size = 0;
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_noshuffle_q6_k_f32_32b_trans_ila_a8", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program bin_prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, "", bin_size);

                CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_f32_32b_trans_ila_a8_bin =
                    clCreateKernel(bin_prog, "kernel_gemm_noshuffle_q6_k_f32_32b_trans_ila_a8", &err), err));
                CL_CHECK(clReleaseProgram(bin_prog));
                GGML_LOG_CONT(".");
            }

            kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_noshuffle_q6_k_q8_1_dp4a_ila_a8", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program bin_prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, "", bin_size);

                CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_ila_a8_bin =
                    clCreateKernel(bin_prog, "kernel_gemm_noshuffle_q6_k_q8_1_dp4a_ila_a8", &err), err));
                CL_CHECK(clReleaseProgram(bin_prog));
                GGML_LOG_CONT(".");
            }

            kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_noshuffle_q6_k_f32_32b_trans_ila_a7", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program bin_prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, "", bin_size);

                CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_f32_32b_trans_ila_a7_bin =
                    clCreateKernel(bin_prog, "kernel_gemm_noshuffle_q6_k_f32_32b_trans_ila_a7", &err), err));
                CL_CHECK(clReleaseProgram(bin_prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    backend_ctx->mul_mat.kernel_gemv_noshuffle_q5_k_f32_32b_trans = nullptr;
    backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_32b_trans_ila_a8_bin = nullptr;
    backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_32b_trans_ila_a7_bin = nullptr;
    backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_q8_1_dp4a_ila_a8_bin = nullptr;
    {
        if (backend_ctx->has_vector_subgroup_broadcast) {
            std::string opts = std::string("-cl-std=") + opencl_c_std +
                                           " -cl-mad-enable "
                                           " -DSIMDGROUP_WIDTH=" +
                                           std::to_string(backend_ctx->adreno_wave_size);
#ifdef GGML_OPENCL_EMBED_KERNELS
            const std::string kernel_src {
                #include "gemv_noshuffle_q5_k_f32_32b_trans.cl.h"
            };
#else
            const std::string kernel_src = read_file("gemv_noshuffle_q5_k_f32_32b_trans.cl");
#endif
            cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), opts);
            CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q5_k_f32_32b_trans =
                clCreateKernel(prog, "gemv_noshuffle_q5_k_f32_32b_trans", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }

        if (use_adreno_bin_kernels(backend_ctx)) {
            size_t bin_size = 0;
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_noshuffle_q5_k_f32_32b_trans_ila_a8", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program bin_prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, "", bin_size);

                CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_32b_trans_ila_a8_bin =
                    clCreateKernel(bin_prog, "kernel_gemm_noshuffle_q5_k_f32_32b_trans_ila_a8", &err), err));
                CL_CHECK(clReleaseProgram(bin_prog));
                GGML_LOG_CONT(".");
            }

            kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_noshuffle_q5_k_f32_32b_trans_ila_a7", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program bin_prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, "", bin_size);

                CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_32b_trans_ila_a7_bin =
                    clCreateKernel(bin_prog, "kernel_gemm_noshuffle_q5_k_f32_32b_trans_ila_a7", &err), err));
                CL_CHECK(clReleaseProgram(bin_prog));
                GGML_LOG_CONT(".");
            }

            kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_noshuffle_q5_k_q8_1_dp4a_ila_a8", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program bin_prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, "", bin_size);

                CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_q8_1_dp4a_ila_a8_bin =
                    clCreateKernel(bin_prog, "kernel_gemm_noshuffle_q5_k_q8_1_dp4a_ila_a8", &err), err));
                CL_CHECK(clReleaseProgram(bin_prog));
                GGML_LOG_CONT(".");
            }
        }
    }
    // The MoE GEMMs (f32 and dp4a) get wrong values from the start of their local tiles on
    // the E17 compiler (Adreno 850); see MOE_LM_PAD in those kernels.
    if (adreno_art_compiler_quirks(backend_ctx)) {
        CL_moe_compile_opts += " -DMOE_LM_PAD=1";
    }

    // Diagnostic: build the ragged MoE GEMM partial-tile loop with the same
    // fully-unrolled compile-time-constant token index the full-tile loop uses,
    // instead of the runtime-indexed `for t < n_real` form. Isolates whether the
    // ragged/non-ragged numeric difference comes from that loop's codegen
    // (private-array indexing and/or mad contraction under -cl-fast-relaxed-math)
    // rather than from the data the tile is fed. GGML_OPENCL_MOE_RAGGED_STATICIDX=1.
    if (const char * e = getenv("GGML_OPENCL_MOE_RAGGED_STATICIDX")) {
        if (e[0] != '0') {
            CL_moe_compile_opts += " -DMOE_RAGGED_STATICIDX=1";
        }
    }

    // gemv_noshuffle_q6_k_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_q6_k_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_q6_k_f32.cl");
#endif

        std::string CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std +
                                       " -cl-mad-enable ";
        if (backend_ctx->has_vector_subgroup_broadcast) {
            CL_gemv_compile_opts += " -DVECTOR_SUB_GROUP_BROADCAST ";
        }

        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_gemv_compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32 = clCreateKernel(prog, "kernel_gemv_noshuffle_q6_K_f32", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_mc3 = clCreateKernel(prog, "kernel_gemv_noshuffle_q6_K_f32_mc3", &err), err));

        // The plain kernel over the bin plane (Q6K_BIN in the kernel source) for the bin q6_K
        // decode at large M. Not fatal: without it that decode keeps the bin GEMV.
        backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_bin = nullptr;
        if (backend_ctx->gpu_family == GPU_FAMILY::ADRENO) {
            cl_program prog_bin = build_program_from_source_ex_cached(backend_ctx, kernel_src.c_str(),
                                                                      CL_gemv_compile_opts + " -DQ6K_BIN", false);
            if (prog_bin) {
                backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_bin = clCreateKernel(prog_bin, "kernel_gemv_noshuffle_q6_K_f32", &err);
                if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_bin = nullptr; }
                CL_CHECK(clReleaseProgram(prog_bin));
            }
        }
        if (getenv("GGML_OPENCL_MC3_PROBE")) {
            cl_ulong pm6 = 0, pm4 = 0; size_t wg6 = 0, wg4 = 0, mult = 0;
            clGetKernelWorkGroupInfo(backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_mc3, backend_ctx->device, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof(pm6), &pm6, NULL);
            clGetKernelWorkGroupInfo(backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_mc3, backend_ctx->device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(wg6), &wg6, NULL);
            clGetKernelWorkGroupInfo(backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_mc3, backend_ctx->device, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof(pm4), &pm4, NULL);
            clGetKernelWorkGroupInfo(backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_mc3, backend_ctx->device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(wg4), &wg4, NULL);
            clGetKernelWorkGroupInfo(backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_mc3, backend_ctx->device, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE, sizeof(mult), &mult, NULL);
            fprintf(stderr, "[MC3-PROBE] q4K_mc3 private=%llu wg_cap=%zu | q6K_mc3 private=%llu wg_cap=%zu | pref_mult=%zu\n",
                          (unsigned long long)pm4, wg4, (unsigned long long)pm6, wg6, mult);
            cl_ulong pmb = 0, pms = 0; size_t wgb = 0, wgs = 0;
            clGetKernelWorkGroupInfo(backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_mc3, backend_ctx->device, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof(pmb), &pmb, NULL);
            clGetKernelWorkGroupInfo(backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_mc3, backend_ctx->device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(wgb), &wgb, NULL);
            clGetKernelWorkGroupInfo(backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_mc3_splitk, backend_ctx->device, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof(pms), &pms, NULL);
            clGetKernelWorkGroupInfo(backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_mc3_splitk, backend_ctx->device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(wgs), &wgs, NULL);
            fprintf(stderr, "[MC3-PROBE] q40_mc3 private=%llu wg_cap=%zu | q40_mc3_splitk private=%llu wg_cap=%zu\n",
                          (unsigned long long)pmb, wgb, (unsigned long long)pms, wgs);
            fflush(stderr);
        }
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_q6_k_f32_o4 - 4-output-per-WI variant, opt-in via
    // GGML_OPENCL_Q6K_GEMV_O4=1 (~3x fewer dispatches on long-vocab lm_head).
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_q6_k_f32_o4.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_q6_k_f32_o4.cl");
#endif

        std::string CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std +
                                       " -cl-mad-enable ";
        if (backend_ctx->has_vector_subgroup_broadcast) {
            CL_gemv_compile_opts += " -DVECTOR_SUB_GROUP_BROADCAST ";
        }

        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_gemv_compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_o4 = clCreateKernel(prog, "kernel_gemv_noshuffle_q6_K_f32_o4", &err), err));
        CL_CHECK(clReleaseProgram(prog));

        // Global-read variant: weights read from __global coalesced instead of
        // image1d_buffer (the texture cache caps the streaming lm_head read at
        // ~22 GB/s). Opt-in via GGML_OPENCL_Q6K_GEMV_O4_GLOBAL.
        cl_program prog_g = build_program_from_source(backend_ctx, kernel_src.c_str(), CL_gemv_compile_opts + " -DQ6K_O4_GLOBAL");
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_o4_global =
            clCreateKernel(prog_g, "kernel_gemv_noshuffle_q6_K_f32_o4_global", &err), err));
        CL_CHECK(clReleaseProgram(prog_g));

        // The o4 reductions are written for exactly 4 subgroups (lws 64x4). Register pressure
        // on the A6X compilers puts the __global variant's per-kernel ceiling at 128, where the
        // enqueue is refused with -54, so record whether each variant fits and let the
        // dispatch decline to the next kernel instead.
        backend_ctx->q6k_o4_fits =
            backend_ctx->get_kernel_workgroup_size(backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_o4) >= 256;
        backend_ctx->q6k_o4_global_fits =
            backend_ctx->get_kernel_workgroup_size(backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_o4_global) >= 256;
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_q6_k_f32_o8 - 8-output-per-WI variant for the lm_head on A6X
    if (backend_ctx->adreno_gen == ADRENO_GPU_GEN::A6X) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_q6_k_f32_o8.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_q6_k_f32_o8.cl");
#endif

        std::string CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std +
                                       " -cl-mad-enable ";

        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_gemv_compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_o8 = clCreateKernel(prog, "kernel_gemv_noshuffle_q6_K_f32_o8", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        // runs 64x4 work-groups
        if (backend_ctx->get_kernel_workgroup_size(backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_o8) < 256) {
            CL_CHECK(clReleaseKernel(backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_o8));
            backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_o8 = nullptr;
        }
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_q6_k_f32_tiled - tiled-wide canonical layout, default ON
    // (opt out: GGML_OPENCL_Q6K_GEMV_TILED=0; separate convert + GEMV; weights via __global).
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_q6_k_f32_tiled.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_q6_k_f32_tiled.cl");
#endif
        std::string compile_opts = std::string("-cl-std=") + opencl_c_std + " -cl-mad-enable ";
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_tiled =
            clCreateKernel(prog, "kernel_gemv_noshuffle_q6_K_f32_tiled", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_tiled_h =
            clCreateKernel(prog, "kernel_gemv_noshuffle_q6_K_f32_tiled_h", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_tiled_mc3 =
            clCreateKernel(prog, "kernel_gemv_noshuffle_q6_K_f32_tiled_mc3", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        // N 5..8 GEMV, opt-in (GGML_OPENCL_Q6K_TILED_MC8=1); a build failure leaves it null
        if (ggml_cl_env_int("GGML_OPENCL_Q6K_TILED_MC8", 0) != 0) {
            cl_program prog8 = build_program_from_source_ex_cached(backend_ctx, kernel_src.c_str(),
                compile_opts + " -DQ6K_TILED_MC8", /*fatal=*/false, "q6_K tiled mc8");
            if (prog8 != nullptr) {
                cl_kernel k = clCreateKernel(prog8, "kernel_gemv_noshuffle_q6_K_f32_tiled_mc8", &err);
                backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_tiled_mc8 = err == CL_SUCCESS ? k : nullptr;
                CL_CHECK(clReleaseProgram(prog8));
            }
        }
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q6_k_f32_tiled - batched (N>1) GEMM over the same tiled-wide
    // canonical layout, so batched lm_head/embed stays correct + on GPU.
    // int-dot-only kernel; gate the load on the runtime flag (mirrors use_q6k_tiled).
    if (backend_ctx->has_integer_dot_product) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q6_k_f32_tiled.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q6_k_f32_tiled.cl");
#endif
        std::string compile_opts = std::string("-cl-std=") + opencl_c_std + " -cl-mad-enable ";
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_tiled =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q6_K_f32_tiled", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_tiled_dp4a =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q6_K_f32_tiled_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));

        // image-qa variant (qa read from an image1d_buffer; decode/dot-bound experiment)
        const std::string compile_opts_imga = compile_opts + " -DQA_IMAGE";
        cl_program prog_imga =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts_imga);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_tiled_dp4a_imga =
            clCreateKernel(prog_imga, "kernel_gemm_noshuffle_q6_K_f32_tiled_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog_imga));

        // NTILES=4 launches local {64,4,1} = 256 threads. Some compilers reject
        // that with CL_INVALID_WORK_GROUP_SIZE. NTILES is compile-time, so the
        // smaller launches are separate programs, built only when 256 is illegal.
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_tiled_nt2 = nullptr;
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_tiled_nt1 = nullptr;
        backend_ctx->mul_mat.q6k_tiled_gemm_ntiles = 4;
        const size_t max4 = backend_ctx->get_kernel_workgroup_size(
            backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_tiled);
        if (max4 < 256) {
            const auto build_ntiles = [&](int ntiles) -> cl_kernel {
                const std::string opts = compile_opts + " -DNTILES=" + std::to_string(ntiles);
                cl_program variant = build_program_from_source(
                    backend_ctx, kernel_src.c_str(), opts);
                if (variant == nullptr) {
                    return nullptr;
                }
                cl_int variant_err = CL_SUCCESS;
                cl_kernel variant_kernel = clCreateKernel(variant, "kernel_gemm_noshuffle_q6_K_f32_tiled", &variant_err);
                CL_CHECK(clReleaseProgram(variant));
                if (variant_err != CL_SUCCESS) {
                    if (variant_kernel) {
                        clReleaseKernel(variant_kernel);
                    }
                    return nullptr;
                }
                return variant_kernel;
            };

            int chosen = 0;
            size_t max2 = 0;
            size_t max1 = 0;
            backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_tiled_nt2 = build_ntiles(2);
            if (backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_tiled_nt2 != nullptr) {
                max2 = backend_ctx->get_kernel_workgroup_size(backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_tiled_nt2);
                if (max2 >= 128) {
                    chosen = 2;
                }
            }
            if (chosen == 0) {
                backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_tiled_nt1 = build_ntiles(1);
                if (backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_tiled_nt1 != nullptr) {
                    max1 = backend_ctx->get_kernel_workgroup_size(backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_tiled_nt1);
                    if (max1 >= 64) {
                        chosen = 1;
                    }
                }
            }
            backend_ctx->mul_mat.q6k_tiled_gemm_ntiles = chosen;
            if (chosen == 0) {
                GGML_LOG_ERROR("ggml_opencl: q6_K tiled GEMM has no legal work-group (max4=%zu max2=%zu max1=%zu)\n",
                               max4, max2, max1);
            } else {
                GGML_LOG_WARN("ggml_opencl: q6_K tiled GEMM NTILES=4 local {64,4,1} exceeds kernel max work-group; selected NTILES=%d (max4=%zu max2=%zu max1=%zu)\n",
                              chosen, max4, max2, max1);
            }
        }
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q6_k_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q6_k_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q6_k_f32.cl");
#endif
        // COK_NSG sets workgroup size (64 x NSG), reduction depth and LDS together. The
        // q4_K twin of this knob measured -16..19% at 6 rather than 8 on shapes launching
        // more than one workgroup per compute unit; q6_K is unswept, so expose it.
        static const char * q6k_cok_nsg_env = getenv("GGML_OPENCL_Q6K_COK_NSG");
        const int q6k_cok_nsg_req = q6k_cok_nsg_env ? atoi(q6k_cok_nsg_env) : 8;
        cl_program prog = ggml_cl_build_cok_program(backend_ctx, kernel_src.c_str(),
                                                    CL_moe_compile_opts, q6k_cok_nsg_req,
                                                    &backend_ctx->q6k_cok_nsg_eff);

        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32 = clCreateKernel(prog, "kernel_gemm_noshuffle_q6_K_f32", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_cok = clCreateKernel(prog, "kernel_gemm_noshuffle_q6_K_f32_cok", &err), err));
        // 4-rows-per-lane q6_K cok. Not fatal: falls back to the 1-row kernel.
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_cok_r4 =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q6_K_f32_cok_r4", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_cok_r4 = nullptr; }
        backend_ctx->mul_mat.q6k_noshuffle_gemm_max_wg =
            backend_ctx->get_kernel_workgroup_size(backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32);
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_q5_k_f32
    {
        std::string CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std +
                                       " -cl-mad-enable ";
        if (backend_ctx->has_vector_subgroup_broadcast) {
            CL_gemv_compile_opts += " -DVECTOR_SUB_GROUP_BROADCAST ";
        }

#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_q5_k_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_q5_k_f32.cl");
#endif

        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), CL_gemv_compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q5_k_f32 = clCreateKernel(prog, "kernel_gemv_noshuffle_q5_k_f32", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q5_k_f32_mc3 = clCreateKernel(prog, "kernel_gemv_noshuffle_q5_k_f32_mc3", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q5_k_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q5_k_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q5_k_f32.cl");
#endif
        cl_program prog = ggml_cl_build_cok_program(backend_ctx, kernel_src.c_str(), compile_opts, 8,
                                                    &backend_ctx->q5k_cok_nsg_eff);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32 = clCreateKernel(prog, "kernel_gemm_noshuffle_q5_k_f32", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_cok = clCreateKernel(prog, "kernel_gemm_noshuffle_q5_k_f32_cok", &err), err));
        // Non-fatal: a compiler that rejects r4 must fall back to the 1-row kernel, not abort.
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_cok_r4 =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q5_k_f32_cok_r4", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_cok_r4 = nullptr; }
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_cok_r4_splitk =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q5_k_f32_cok_r4_splitk", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_cok_r4_splitk = nullptr; }
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_xmem_f16_f32_os8
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_xmem_f16_f32_os8.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_xmem_f16_f32_os8.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_adreno_xmem_pack_src_f32 =
            clCreateKernel(prog, "adreno_xmem_pack_src_f32", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_adreno_xmem_prepack_weight_f16 =
            clCreateKernel(prog, "adreno_xmem_prepack_weight_f16", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_xmem_f16_f32_os8 =
            clCreateKernel(prog, "kernel_gemm_xmem_f16_f32_os8", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_adreno_xmem_store_dst_f32 =
            clCreateKernel(prog, "adreno_xmem_store_dst_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_f16_f32_kq_kqv
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_f16_f32_kq_kqv.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_f16_f32_kq_kqv.cl");
#endif
        backend_ctx->program_mul_mm_f16_f32_kqv =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts+" -DKQV ");
        backend_ctx->program_mul_mm_f16_f32_kq =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_f16_f32_kqv = clCreateKernel(backend_ctx->program_mul_mm_f16_f32_kqv, "mul_mm_f16_f32_kqv", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_f16_f32_kq = clCreateKernel(backend_ctx->program_mul_mm_f16_f32_kq, "mul_mm_f16_f32_kq", &err), err));
        // Same GEMM with the softmax folded into its epilogue (u8 P + per-block max/sum).
        backend_ctx->program_mul_mm_f16_f32_kq_p8 =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts+" -DKQ_P8 ");
        CL_CHECK((backend_ctx->fa.kernel_mul_mm_f16_f32_kq_p8 = clCreateKernel(backend_ctx->program_mul_mm_f16_f32_kq_p8, "mul_mm_f16_f32_kq_p8", &err), err));
        GGML_LOG_CONT(".");
    }

    // mul_mm_q8_0_f32_kq_dp4a (dp4a fa=0 prefill KQ off a q8_0 K cache)
    // int-dot-only (raw dot_acc_sat_4x8packed_ss_int, no fallback); gate the load on the
    // runtime flag — an Adreno that #defines the extension macro without runtime support
    // (642L) otherwise fails to build it (err=-11).
    if (backend_ctx->has_integer_dot_product) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_q8_0_f32_kq_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_q8_0_f32_kq_dp4a.cl");
#endif
        // dp4a leaves the inner loop LDS-read-issue-bound, so each lane holds several K rows
        // and feeds that many dp4a ops per Q fetch. Rows x cols is an accumulator budget:
        // keep the product at 64 or the compiler spills (4x32 = 128 accumulators regresses).
        //
        // Do NOT buy a better dp4a:LDS ratio by shrinking the column tile: K is re-streamed
        // once per n-tile, so global K traffic scales as N/KQ_COLS. 4x16 halves the LDS reads
        // but doubles K row-loads and lands 50% SLOWER than 2x32 (2.23 vs 1.48 ms/op) -- and
        // 2x16 measures the same, which rules out register pressure and pins it on K traffic.
        int kq_rows = 2;
        int kq_cols = 32;
        if (const char * e = getenv("GGML_OPENCL_KQ_ROWS")) { kq_rows = atoi(e); }
        if (const char * e = getenv("GGML_OPENCL_KQ_COLS")) { kq_cols = atoi(e); }
        backend_ctx->kq_dp4a_rows = kq_rows;
        backend_ctx->kq_dp4a_cols = kq_cols;

        std::string kq_opts = compile_opts +
            " -DKQ_ROWS=" + std::to_string(kq_rows) +
            " -DKQ_COLS=" + std::to_string(kq_cols);
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(),
            (kq_opts + " -DKQ_KTYPE=80").c_str());

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_q8_0_f32_kq_dp4a =
            clCreateKernel(prog, "mul_mm_q8_0_f32_kq_dp4a", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_kq_quant_q_i8 =
            clCreateKernel(prog, "kernel_kq_quant_q_i8", &err), err));
        CL_CHECK(clReleaseProgram(prog));

        // Same kernel against a q4_0 K cache: 18-byte blocks, nibbles unpacked to 0..15,
        // and the +8 bias removed via the block-sum term. The dp4a chain is identical.
        cl_program prog_q4 = build_program_from_source(backend_ctx, kernel_src.c_str(),
            (kq_opts + " -DKQ_KTYPE=40").c_str());

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_q4_0_f32_kq_dp4a =
            clCreateKernel(prog_q4, "mul_mm_q8_0_f32_kq_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog_q4));
        GGML_LOG_CONT(".");
    }
    load_cl_kernels_coopmat(backend_ctx);
#else
    cl_int err;
    const std::string & compile_opts = backend_ctx->kernel_compile_opts;
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

    // mul_mv_q4_0_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q4_0_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q4_0_f32.cl");
#endif
        backend_ctx->program_mul_mv_q4_0_f32 = nullptr;

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32 = clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, backend_ctx->program_mul_mv_q4_0_f32, 1), "kernel_mul_mat_q4_0_f32", &err), err));
        // GQA-coalesced decode KQ for a q4_0 K-cache (DK=128, r2=8). nullptr-on-fail.
        // Generic decode KQ for a q4_0 K-cache: any GQA ratio, any DK <= 512.
        cl_int err_q4gen = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_kq_gen =
            clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, backend_ctx->program_mul_mv_q4_0_f32, 10), "kernel_mul_mat_q4_0_f32_kq_gen", &err_q4gen);
        if (err_q4gen != CL_SUCCESS) backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_kq_gen = nullptr;
        cl_int err_q4gqa = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_gqa8_dk128 =
            clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, backend_ctx->program_mul_mv_q4_0_f32, 2), "kernel_mul_mat_q4_0_f32_gqa8_dk128", &err_q4gqa);
        if (err_q4gqa != CL_SUCCESS) backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_gqa8_dk128 = nullptr;
        cl_int err_q4gqai = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_gqa8_dk128_img =
            clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, backend_ctx->program_mul_mv_q4_0_f32, 3), "kernel_mul_mat_q4_0_f32_gqa8_dk128_img", &err_q4gqai);
        if (err_q4gqai != CL_SUCCESS) backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_gqa8_dk128_img = nullptr;
        cl_int err_q4gqa_r4 = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_gqa_r4_dk128 =
            clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, backend_ctx->program_mul_mv_q4_0_f32, 8), "kernel_mul_mat_q4_0_f32_gqa_r4_dk128", &err_q4gqa_r4);
        if (err_q4gqa_r4 != CL_SUCCESS) backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_gqa_r4_dk128 = nullptr;
        cl_int err_q4gqa_r4i = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_gqa_r4_dk128_img =
            clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, backend_ctx->program_mul_mv_q4_0_f32, 9), "kernel_mul_mat_q4_0_f32_gqa_r4_dk128_img", &err_q4gqa_r4i);
        if (err_q4gqa_r4i != CL_SUCCESS) backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_gqa_r4_dk128_img = nullptr;
        // r2=8 DK=256 variants for Qwen3.6-35B-A3B (n_head_kv=2, head_dim=256).
        cl_int err_q4gqa256 = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_gqa8_dk256 =
            clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, backend_ctx->program_mul_mv_q4_0_f32, 4), "kernel_mul_mat_q4_0_f32_gqa8_dk256", &err_q4gqa256);
        if (err_q4gqa256 != CL_SUCCESS) backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_gqa8_dk256 = nullptr;
        cl_int err_q4gqa256i = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_gqa8_dk256_img =
            clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, backend_ctx->program_mul_mv_q4_0_f32, 5), "kernel_mul_mat_q4_0_f32_gqa8_dk256_img", &err_q4gqa256i);
        if (err_q4gqa256i != CL_SUCCESS) backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_gqa8_dk256_img = nullptr;
        // r2=4 DK=256 variants for Qwen3.5-9B (n_head_kv=4, head_dim=256) -- memory-footprint.
        cl_int err_q4gqar4256 = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_gqa_r4_dk256 =
            clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, backend_ctx->program_mul_mv_q4_0_f32, 6), "kernel_mul_mat_q4_0_f32_gqa_r4_dk256", &err_q4gqar4256);
        if (err_q4gqar4256 != CL_SUCCESS) backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_gqa_r4_dk256 = nullptr;
        cl_int err_q4gqar4256i = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_gqa_r4_dk256_img =
            clCreateKernel(cl_program_for_kernel(backend_ctx, kernel_src, compile_opts, backend_ctx->program_mul_mv_q4_0_f32, 7), "kernel_mul_mat_q4_0_f32_gqa_r4_dk256_img", &err_q4gqar4256i);
        if (err_q4gqar4256i != CL_SUCCESS) backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_gqa_r4_dk256_img = nullptr;
        GGML_LOG_CONT(".");
    }
}

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
bool ggml_cl_can_use_adreno_xmem_gemm_f16_f32(
        const ggml_backend_opencl_context * backend_ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * dst) {
    if (!backend_ctx->adreno_xmem_gemm_enabled) {
        return false;
    }
    if (backend_ctx->gpu_family != GPU_FAMILY::ADRENO) {
        return false;
    }
    if ((src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_BF16) ||
        src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 ||
        src1->ne[2] != 1 || src1->ne[3] != 1 ||
        dst->ne[2]  != 1 || dst->ne[3]  != 1) {
        return false;
    }
    const int K = src0->ne[0];
    const int M = src0->ne[1];
    const int N = src1->ne[1];
    if (src1->ne[0] != K || dst->ne[0] != M || dst->ne[1] != N) {
        return false;
    }
    if (N <= 1 || M < 64 || N < 16 || K < 64) {
        return false;
    }
    if ((K % 8) != 0) {
        return false;
    }
    const int kpack = K / 4;
    const int npack = CEIL_DIV(M, 4);
    if (static_cast<size_t>(N) > backend_ctx->image2d_max_width ||
        static_cast<size_t>(kpack) > backend_ctx->image2d_max_height) {
        return false;
    }
    if (static_cast<size_t>(N) > backend_ctx->image2d_max_width ||
        static_cast<size_t>(npack) > backend_ctx->image2d_max_height) {
        return false;
    }
    return true;
}

void ggml_cl_mul_mat_f16_f32_adreno_xmem(
        ggml_backend_t backend,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    const cl_ulong offset0 = extra0->offset + src0->view_offs;
    const cl_ulong offset1 = extra1->offset + src1->view_offs;
    const cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int K = src0->ne[0];
    const int M = src0->ne[1];
    const int N = src1->ne[1];
    const int kpack = K / 4;
    const int npack = CEIL_DIV(M, 4);
    const int os = 8;
    // Pad weights to the 32-row tiles read by the xmem kernel.
    const int npack_padded = CEIL_DIV(npack, os)*os;

    const size_t xmem_bytes = 6144;
    const size_t weight_bytes = static_cast<size_t>(kpack) * static_cast<size_t>(npack_padded) * 4u * sizeof(cl_half4);

    backend_ctx->prealloc_adreno_xmem_const.allocate(backend_ctx->context, xmem_bytes);

    cl_image_format fmt = {};
    fmt.image_channel_order = CL_RGBA;
    fmt.image_channel_data_type = CL_HALF_FLOAT;

    // Scratch kept in the context: a fresh buffer the size of the packed weight on every call
    // costs far more host time than the GEMM itself takes on the GPU.
    cl_mem src_img = backend_ctx->adreno_xmem_src_img.get(backend_ctx->context, fmt, static_cast<size_t>(N), static_cast<size_t>(kpack));
    cl_mem dst_img = backend_ctx->adreno_xmem_dst_img.get(backend_ctx->context, fmt, static_cast<size_t>(N), static_cast<size_t>(npack));
    backend_ctx->prealloc_adreno_xmem_weight.allocate(backend_ctx->context, weight_bytes);
    cl_mem weights = backend_ctx->prealloc_adreno_xmem_weight.buffer;

    cl_kernel prepack = backend_ctx->mul_mat.kernel_adreno_xmem_prepack_weight_f16;
    CL_CHECK(clSetKernelArg(prepack, 0, sizeof(cl_mem),   &weights));
    CL_CHECK(clSetKernelArg(prepack, 1, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(prepack, 2, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(prepack, 3, sizeof(int),      &K));
    CL_CHECK(clSetKernelArg(prepack, 4, sizeof(int),      &M));
    CL_CHECK(clSetKernelArg(prepack, 5, sizeof(int),      &kpack));
    CL_CHECK(clSetKernelArg(prepack, 6, sizeof(int),      &npack_padded));
    CL_CHECK(clSetKernelArg(prepack, 7, sizeof(int),      &os));
    size_t lws = 256;
    size_t max_wg = backend_ctx->get_kernel_workgroup_size(prepack);
    if (lws > max_wg) {
        lws = max_wg;
    }
    size_t gws = CEIL_DIV(static_cast<size_t>(kpack) * static_cast<size_t>(npack_padded), lws) * lws;
    backend_ctx->enqueue_ndrange_kernel(prepack, 1, &gws, &lws, dst);

    cl_kernel pack_src = backend_ctx->mul_mat.kernel_adreno_xmem_pack_src_f32;
    CL_CHECK(clSetKernelArg(pack_src, 0, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(pack_src, 1, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(pack_src, 2, sizeof(cl_mem),   &src_img));
    CL_CHECK(clSetKernelArg(pack_src, 3, sizeof(int),      &K));
    CL_CHECK(clSetKernelArg(pack_src, 4, sizeof(int),      &N));
    size_t pack_src_lws[2] = { 16, 16 };
    size_t pack_src_gws[2] = {
        CEIL_DIV(static_cast<size_t>(N), pack_src_lws[0])*pack_src_lws[0],
        CEIL_DIV(static_cast<size_t>(kpack), pack_src_lws[1])*pack_src_lws[1]
    };
    backend_ctx->enqueue_ndrange_kernel(pack_src, 2, pack_src_gws, pack_src_lws, dst);

    cl_kernel gemm = backend_ctx->mul_mat.kernel_gemm_xmem_f16_f32_os8;
    CL_CHECK(clSetKernelArg(gemm, 0, sizeof(cl_mem), &weights));
    CL_CHECK(clSetKernelArg(gemm, 1, sizeof(cl_mem), &backend_ctx->prealloc_adreno_xmem_const.buffer));
    CL_CHECK(clSetKernelArg(gemm, 2, sizeof(cl_mem), &src_img));
    CL_CHECK(clSetKernelArg(gemm, 3, sizeof(cl_mem), &dst_img));
    CL_CHECK(clSetKernelArg(gemm, 4, sizeof(int),    &N));
    CL_CHECK(clSetKernelArg(gemm, 5, sizeof(int),    &npack));
    CL_CHECK(clSetKernelArg(gemm, 6, sizeof(int),    &kpack));
    const size_t z_values = CEIL_DIV(static_cast<size_t>(npack), static_cast<size_t>(os));
    size_t gemm_lws[3] = { 64, 1, 1 };
    size_t gemm_gws[3] = {
        z_values*gemm_lws[0],
        CEIL_DIV(static_cast<size_t>(N), gemm_lws[0]),
        1
    };
    backend_ctx->enqueue_ndrange_kernel(gemm, 3, gemm_gws, gemm_lws, dst);

    cl_kernel store_dst = backend_ctx->mul_mat.kernel_adreno_xmem_store_dst_f32;
    CL_CHECK(clSetKernelArg(store_dst, 0, sizeof(cl_mem),   &dst_img));
    CL_CHECK(clSetKernelArg(store_dst, 1, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(store_dst, 2, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(store_dst, 3, sizeof(int),      &M));
    CL_CHECK(clSetKernelArg(store_dst, 4, sizeof(int),      &N));
    size_t store_lws[2] = { 16, 16 };
    size_t store_gws[2] = {
        CEIL_DIV(static_cast<size_t>(N), store_lws[0])*store_lws[0],
        CEIL_DIV(static_cast<size_t>(npack), store_lws[1])*store_lws[1]
    };
    backend_ctx->enqueue_ndrange_kernel(store_dst, 2, store_gws, store_lws, dst);
}
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

// is_kq selects which of the two products this call is, and it is decided by the
// CALLER -- the two admission arms in ggml_cl_mul_mat, each of which knows which
// one it matched. It used to be re-derived here from nb01 > nb02, i.e. "K is
// head-major, V^T is not". That discriminator COLLAPSES at n_head_kv == 1, where
// the two strides are equal because there is only one head to order, so a KQ
// arrived here and was served as a KQV. Nothing downstream can tell them apart
// either, so the choice has to be passed in rather than inferred.
void ggml_cl_mul_mat_kq_kqv_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, bool is_kq) {
    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    const int  ne00 = src0->ne[0];
    const int  ne01 = src0->ne[1];
    const int  ne02 = src0->ne[2];

    const cl_ulong nb01 = src0->nb[1];
    const cl_ulong nb02 = src0->nb[2];

    const int  ne10 = src1->ne[0];
    const int  ne11 = src1->ne[1];
    const int  ne12 = src1->ne[2];

    const cl_ulong nb10 = src1->nb[0];

    const int  ne0 = dst->ne[0];
    const int  ne1 = dst->ne[1];

    GGML_ASSERT(ne00 == ne10);

    // Which of the two kernels served a given shape is not observable from
    // outside: both produce a plausible result for an attention shape, and one
    // of them did serve KQ at n_head_kv == 1 for as long as the split was
    // inferred from strides. Print it once per distinct shape under
    // GGML_OPENCL_KQKV_TRACE=1, so a routing claim can be checked instead of
    // reasoned about.
    static const bool kqkv_trace = ggml_cl_env_flag("GGML_OPENCL_KQKV_TRACE");
    if (kqkv_trace) {
        static std::set<std::string> traced;
        char line[256];
        snprintf(line, sizeof(line),
                 "%-3s A=[%d,%d,%d] nb01=%llu nb02=%llu B=[%d,%d,%d] N=%d",
                 is_kq ? "kq" : "kqv", ne00, ne01, ne02,
                 (unsigned long long) nb01, (unsigned long long) nb02,
                 ne10, ne11, ne12, ne1);
        if (traced.insert(line).second) {
            GGML_LOG_INFO("ggml_opencl: kqkv dispatch %s\n", line);
        }
    }

    cl_kernel kernel;
    cl_context context = backend_ctx->context;

    cl_int              status;
    cl_image_format     img_fmt_1d;
    cl_image_desc       img_desc_1d;
    cl_buffer_region    region;
    cl_mem              A_image1d;
    cl_mem              A_sub_buffer;
    cl_mem              B_sub_buffer;
    cl_mem              D_image1d;
    cl_mem              D_sub_buffer;

    int M = ne01;
    int N = ne1;
    int K = ne00;

    kernel = is_kq ? backend_ctx->mul_mat.kernel_mul_mm_f16_f32_kq
                   : backend_ctx->mul_mat.kernel_mul_mm_f16_f32_kqv;
    // create sub-buffer for A
    // <--------------------------------------------> //
    extra0 = src0->view_src ? (ggml_tensor_extra_cl *)src0->view_src->extra : (ggml_tensor_extra_cl *)src0->extra;

    // src0 (K/V) is a view into the KV cache, and view_offs is what selects this sequence's
    // stream inside it. Dropping it makes every sequence read stream 0's cache: correct for
    // a single stream (offset 0), silently wrong for any multi-sequence server.
    region.origin = extra0->offset + src0->view_offs;
    if (is_kq) {
        // KQ
        region.size = nb01 * ne01;
    } else {
        // KQV. The kernel walks A with a per-head stride of nb01*M (it receives only
        // nb01), so the gate only admits layouts where that walk is correct: packed
        // heads (nb02 == nb01*ne01) or a single head (ne02 == 1). Under those layouts
        // the span the kernel touches is nb01*ne01*ne02 bytes. nb02*ne02 is NOT that
        // span when ne02 == 1 with a degenerate view stride (gemma's V collapses
        // nb02 to nb01, sizing the image to a single row -- every m>0 read garbage).
        region.size = nb01 * ne01 * ne02;
    }

    A_sub_buffer = clCreateSubBuffer((extra0->data_device), 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
    CL_CHECK(status);

    // <--------------------------------------------> //

    // create sub-buffer for B
    // <--------------------------------------------> //
    // Both kernels read B without stride arguments, but they expect DIFFERENT layouts:
    //   - KQ reads the PHYSICAL Q buffer of the permuted view and does the permutation
    //     arithmetic itself, so a non-contiguous src1 must be bound raw. Packing it to
    //     logical order rewrites the physical layout under the kernel and corrupts every
    //     KQ (this exact mistake shipped once: single-stream PPL 8.67 -> 26039).
    //   - KQV reads B as a fully packed [D_B,N,K] buffer via vload4, so a non-contiguous
    //     src1 (gemma's permuted probs view) must be packed into contiguous scratch
    //     first. That is the same copy the generic l4_lm fallback performs, so it is not
    //     new overhead versus the path it replaces.
    cl_mem   b_data_device = extra1->data_device;
    cl_ulong b_origin      = extra1->offset + src1->view_offs;
    if (!is_kq && !ggml_is_contiguous(src1)) {
        // KQV only -- never repack B for KQ.
        backend_ctx->prealloc_src1.allocate(backend_ctx->context, ggml_nbytes(src1));
        cl_ulong cnb0, cnb1, cnb2, cnb3;
        ggml_cl_copy_to_contiguous(backend, src1, backend_ctx->prealloc_src1.buffer,
            cnb0, cnb1, cnb2, cnb3);
        b_data_device = backend_ctx->prealloc_src1.buffer;
        b_origin      = 0;
    }
    region.origin = b_origin;
    region.size = nb10 * ne10 * ne11 * ne12;
    B_sub_buffer = clCreateSubBuffer(b_data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
    CL_CHECK(status);
    // <--------------------------------------------> //

    img_fmt_1d = {CL_RGBA, CL_FLOAT};
    memset(&img_desc_1d, 0, sizeof(img_desc_1d));
    img_desc_1d.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    if (is_kq) {
        img_desc_1d.image_width = (nb01 * ne01 / 4)/4;
    }
    else {
        // KQV: match the A span used for the sub-buffer above.
        img_desc_1d.image_width = (nb01 * ne01 * ne02 / 4)/4;
    }
    img_desc_1d.buffer = A_sub_buffer;
    A_image1d = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt_1d, &img_desc_1d, NULL, &status);
    CL_CHECK(status);

    // create sub-buffer for output C
    // <--------------------------------------------> //
    region.origin = extrad->offset + dst->view_offs;
    region.size = ne0 * ne1 * dst->ne[2] * dst->nb[0]; // size of C in bytes
    D_sub_buffer = clCreateSubBuffer((extrad->data_device), 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
    CL_CHECK(status);
    // <--------------------------------------------> //

    // create image for C output
    // <--------------------------------------------> //
    img_fmt_1d = {CL_R, CL_FLOAT};
    memset(&img_desc_1d, 0, sizeof(img_desc_1d));
    img_desc_1d.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    img_desc_1d.image_width = ne0 * ne1 * dst->ne[2] * dst->nb[0] / 4;
    img_desc_1d.buffer = D_sub_buffer;

    // Adreno 6xx: a later read of dst can miss what was written through the sub-buffer
    int offset_dst = 0;
    const size_t dst_end = (region.origin + region.size) / 4;
    if (backend_ctx->adreno_gen == ADRENO_GPU_GEN::A6X && dst_end <= backend_ctx->image_max_buffer_size) {
        offset_dst = region.origin / 4;
        img_desc_1d.image_width = dst_end;
        img_desc_1d.buffer = extrad->data_device;
    }
    D_image1d = clCreateImage(context, CL_MEM_WRITE_ONLY, &img_fmt_1d, &img_desc_1d, NULL, &status);
    CL_CHECK(status);
    // <--------------------------------------------> //

    int offset_src0 = 0;
    int offset_src1 = 0;

    // set kernel args
    // <--------------------------------------------> //
    cl_uint k_arg = 0;
    CL_CHECK(clSetKernelArg(kernel,  k_arg++, sizeof(cl_mem), &A_image1d));
    CL_CHECK(clSetKernelArg(kernel,  k_arg++, sizeof(int),    &offset_src0));
    CL_CHECK(clSetKernelArg(kernel,  k_arg++, sizeof(cl_mem), &B_sub_buffer));
    CL_CHECK(clSetKernelArg(kernel,  k_arg++, sizeof(int),    &offset_src1));
    CL_CHECK(clSetKernelArg(kernel,  k_arg++, sizeof(cl_mem), &D_image1d));
    CL_CHECK(clSetKernelArg(kernel,  k_arg++, sizeof(int),    &offset_dst));
    CL_CHECK(clSetKernelArg(kernel,  k_arg++, sizeof(int),    &M));
    CL_CHECK(clSetKernelArg(kernel,  k_arg++, sizeof(int),    &K));
    CL_CHECK(clSetKernelArg(kernel,  k_arg++, sizeof(int),    &N));
    CL_CHECK(clSetKernelArg(kernel,  k_arg++, sizeof(int),    &ne02));
    CL_CHECK(clSetKernelArg(kernel,  k_arg++, sizeof(int),    &ne12));
    CL_CHECK(clSetKernelArg(kernel,  k_arg++, sizeof(int),    &nb01));

    const int n_tiles  = (N + 31) / 32;
    const int m_blocks = (M + 63) / 64;

    // KQ ONLY: the n-tiles go on the fast-varying axis so that the A panel of an m-block is
    // reused across every n-tile while it is still cache-hot (see the kernel). A workgroup
    // takes two adjacent n-tiles, one per subgroup, so both share that A panel while keeping
    // their own local-memory B partition; an odd tile count falls back to one subgroup.
    const int n_tiles_per_wg = (n_tiles % 2) == 0 ? 2 : 1;

    // 🔴 KQV takes the m-block-fast ordering instead. Its A panel is 64 x K with K = n_kv
    // (6.3 MB at n_kv 49152), not 64 x head_dim, so it is never cache-resident and the KQ
    // ordering costs 2.22x per dispatch at depth -- more than the entire x2ue-vs-upstream
    // gap on Qwen3.5-35B-A3B pp16384 @ d32768. Measurement in the kernel's own comment.
    //
    // 🔑 GEOMETRY AND KERNEL ARE A MATCHED PAIR. mul_mm_f16_f32_kq_kqv.cl derives its
    // block_id_m/n from these axes under #ifdef KQV; changing one side alone does not run
    // slower, it computes the WRONG ELEMENTS. Change both or neither.
    // KQV block ordering, chosen at runtime. 890350037 made m-block-fast unconditional for
    // KQV on the strength of a d32768 profile. Measured 2026-09-12, that is right at depth
    // (+36.8% Qwen3.5-35B pp16384 @ d32k) and on low GQA ratios (+2.4% gemma-4-26B at d0) but
    // WRONG for wide-n prefill: -5.0% muse, -8.8% Nemotron at pp16384 d0, both restored
    // exactly by reverting it. Those are the r2=16 models, where the GQA fold makes
    // N = ne11*16 and the n-axis 256 tiles against 2 m-blocks.
    // Default is the shipped behaviour; GGML_OPENCL_MM_KQV_MBLOCK_FAST=0/1 selects an arm so
    // the gate threshold can be fitted from measurement instead of guessed.
    // The A panel of an m-block is 64 * K * 2 bytes, and K here IS n_kv. With m_blocks >= 4
    // there is enough reuse along the m-axis to hide it however large it gets -- gemma-4-26B
    // (M=256) prefers m-block-fast at every K measured, by a margin that GROWS with K. With
    // only 2 m-blocks there is not, and once the panel passes ~1 MiB the n-axis has to carry
    // the reuse instead: muse and Nemotron (M=128) lose 5.2% and 10.2% at K=16384.
    //
    // Measured X2-90, both arms from one binary, -ub 512 (n_tiles 16), 2026-09-12:
    //   M=128  K 2048/4096  wash        K 8192  +1.5..1.8%   K 16384  +5.2/+10.2%  n-tile-fast
    //   M=256  K 2048 +1.6% .. K 16384 +3.5%                               m-block-fast
    // Threshold set where the effect is ESTABLISHED (K 8192), not at K 4096 where the arms are
    // indistinguishable -- flipping the default where it makes no difference is not a fix.
    //
    // 🔴 The K term is a CACHE constant measured on X2-90; the m_blocks term is structural.
    // GGML_OPENCL_MM_KQV_NTILE_MIN_K retunes the former per device (0 disables the exception).
    static const int kqv_ntile_min_k = []{
        const char * e = getenv("GGML_OPENCL_MM_KQV_NTILE_MIN_K");
        return e ? atoi(e) : 8192;
    }();
    static const char * kqv_mbf_env = getenv("GGML_OPENCL_MM_KQV_MBLOCK_FAST");
    const bool kqv_small_m_deep = m_blocks <= 2 && kqv_ntile_min_k > 0 && K >= kqv_ntile_min_k;
    const int kqv_mblock_fast = is_kq ? 0
        : (kqv_mbf_env ? (atoi(kqv_mbf_env) != 0) : (kqv_small_m_deep ? 0 : 1));
    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int), &kqv_mblock_fast));

    if (getenv("GGML_OPENCL_KQKV_TRACE")) {
        fprintf(stderr, "[KQKV] %s M=%d N=%d K=%d ne12=%d n_tiles=%d m_blocks=%d -> %s\n",
                is_kq ? "KQ" : "KQV", M, N, K, ne12, n_tiles, m_blocks,
                is_kq ? "n-tile-fast" : (kqv_mblock_fast ? "m-block-fast" : "n-tile-fast"));
        fflush(stderr);
    }

    // The grid MUST agree with the flag above -- see the kernel's matching warning.
    const bool ntile_fast = is_kq || !kqv_mblock_fast;
    size_t global_work_size[3] = {64,
        static_cast<size_t>(ntile_fast ? n_tiles : m_blocks),
        static_cast<size_t>(ntile_fast ? m_blocks*ne12 : n_tiles*ne12)};
    size_t local_work_size[3]  = {64,
        static_cast<size_t>(ntile_fast ? n_tiles_per_wg : 1),
        static_cast<size_t>(ntile_fast ? 1 : 2)};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

    // deallocate sub buffers and images
    // <--------------------------------------------> //
    CL_CHECK(clReleaseMemObject(A_image1d));
    CL_CHECK(clReleaseMemObject(D_image1d));
    CL_CHECK(clReleaseMemObject(A_sub_buffer));
    CL_CHECK(clReleaseMemObject(B_sub_buffer));
    CL_CHECK(clReleaseMemObject(D_sub_buffer));
}

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
void ggml_cl_mul_mat_q1_0_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    GGML_ASSERT(src0->type == GGML_TYPE_Q1_0);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl_q1_0 * extra0_q1_0 = (ggml_tensor_extra_cl_q1_0 *)src0->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    GGML_ASSERT(src1->view_offs == 0);
    GGML_ASSERT(dst->view_offs == 0);

    const int  ne00 = src0->ne[0];
    const int  ne01 = src0->ne[1];
    const int  ne02 = src0->ne[2];

    const int  ne10 = src1->ne[0];
    const int  ne12 = src1->ne[2];

    const int  ne0 = dst->ne[0];
    const int  ne1 = dst->ne[1];

    GGML_ASSERT(ne00 == ne10);
    GGML_ASSERT((ne00 % 128) == 0);
    GGML_ASSERT(ne0 == ne01);

    cl_context context = backend_ctx->context;
    cl_kernel kernel;

    cl_int              err;
    cl_image_format     img_fmt;
    cl_image_desc       img_desc;
    cl_buffer_region    region;

    int M = ne01;
    int N = ne1;
    int K = ne00;

    if (ne1 == 1) {
        cl_mem q_img = nullptr;
        cl_mem b_sub_buf = nullptr;
        cl_mem b_img = nullptr;

        // image for q (uint32: each texel packs 32 sign bits)
        img_fmt = { CL_R, CL_UNSIGNED_INT32};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = M * K / 32;
        img_desc.buffer = extra0_q1_0->q;
        CL_CHECK((q_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // create a sub_buffer for B
        region.origin = offset1;
        region.size = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer((extra1->data_device), 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for activations
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // Tall M has ample row parallelism, so skip the K-split and its reduction.
        // Measured: ffn gate/up (M=17408, K=5120) ran 48 GB/s against 75 for
        // ffn_down (M=5120, K=17408) on identical bytes -- the split had only 10
        // K-iterations to amortise the reduction over.
        static const char * ns1_env = getenv("GGML_OPENCL_Q10_GEMV_NS1_MIN_M");
        const int ns1_min_m = ns1_env ? atoi(ns1_env) : 8192;
        const bool use_ns1 = backend_ctx->mul_mat.kernel_gemv_noshuffle_q1_0_f32_ns1 && (int)M >= ns1_min_m;
        kernel = use_ns1 ? backend_ctx->mul_mat.kernel_gemv_noshuffle_q1_0_f32_ns1
                         : backend_ctx->mul_mat.kernel_gemv_noshuffle_q1_0_f32;

        int r2 = 1;
        int r3 = 1;

        CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &q_img));
        CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q1_0->d));
        CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &b_img));
        CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &extra1->offset));
        CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &extrad->offset));
        CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
        CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
        CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
        CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne10));
        CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
        CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne0));
        CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne1));
        CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &r2));
        CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &r3));

        size_t wavesize = backend_ctx->adreno_wave_size;
        const size_t nsg = use_ns1 ? 1 : 4;
        size_t local_work_size[]  = { wavesize, nsg, 1 };
        size_t global_work_size[] = { CEIL_DIV(M, wavesize)*wavesize, nsg, 1 };

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(q_img));
        CL_CHECK(clReleaseMemObject(b_img));
        CL_CHECK(clReleaseMemObject(b_sub_buf));
    } else {
        cl_mem b_sub_buf = nullptr;
        cl_mem b_sub_buf_trans = nullptr;
        cl_mem b_img = nullptr;
        cl_mem b_img_trans = nullptr;

        // subbuffer for activations
        region.origin = offset1;
        region.size = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for activations
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // pad N to multiple of 8
        int extra_elements = N % 8;
        int padding = 0;
        if (extra_elements > 0){
            padding = 8 - extra_elements;
        }

        // subbuffer for transposed activations
        region.origin = 0;
        region.size = K * (N + padding) * sizeof(float)/2;
        backend_ctx->prealloc_act_trans.allocate(context, region.size);
        CL_CHECK((b_sub_buf_trans = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for transposed activations
        img_fmt = {CL_RGBA, CL_HALF_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * (N + padding) / 4;
        img_desc.buffer = b_sub_buf_trans;
        CL_CHECK((b_img_trans = clCreateImage(context, 0, &img_fmt, &img_desc, NULL, &err), err));

        // transpose activations
        int height_B = N/4;
        if (height_B == 0) {
            height_B = 1;
        }
        int width_B = K/4;
        int padded_height_B = (N + padding)/4;

        kernel = backend_ctx->mul_mat.kernel_transpose_32_16;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &b_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int),    &height_B));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int),    &width_B));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int),    &padded_height_B));

        size_t local_work_size_t[2] = { 1, 16 };
        size_t global_work_size_t[2] = { (size_t)width_B, (size_t)padded_height_B };
        backend_ctx->enqueue_ndrange_kernel(kernel, 2, global_work_size_t, local_work_size_t, dst);

        // gemm
        kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q1_0_f32;
        int padded_N = N + padding;

        CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q1_0->q));
        CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q1_0->d));
        CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel,  4, sizeof(int),      &K));
        CL_CHECK(clSetKernelArg(kernel,  5, sizeof(int),      &M));
        CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &padded_N));
        CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &N));
        CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &offsetd));

        size_t global_work_size[] = { (size_t)CEIL_DIV(N, 8), (size_t)CEIL_DIV(M, 4), 1 };
        size_t local_work_size[]  = { 2, 128, 1 };

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(b_img_trans));
        CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
        CL_CHECK(clReleaseMemObject(b_img));
        CL_CHECK(clReleaseMemObject(b_sub_buf));
    }
}

// Workgroup-level K split for the cooperative-K GEMMs.
//
// The cok_r4 kernels launch exactly ne01/256 workgroups whatever COK_NSG is, because their K
// split lives INSIDE a workgroup. A low-M shape therefore runs a short tail on an idle device.
// Splitting K across workgroups fixes that, but the objective is the TAIL, not a workgroup
// count: the partial write plus the reduce pass cost ksplit * M * n, so a shape that already
// fills the device gets slower when split.
//
// Adreno X2-90 (16 CUs), test-backend-ops perf, q4_0, us/run at n=5 with ksplit pinned:
//
//     shape            base wg   eff    k=1     k=2     k=4
//     4096  x 14336      16     100%   363.0   368.9   387.2   <- splitting COSTS 6.7%
//     5120  x 17408      20    62.5%   841.3   649.2   590.4   <- -29.8%
//     17408 x  5120      68    85.0%   669.1   622.5   622.3   <- -7.0%
//
// So: maximise wg / (ceil(wg/CU) * CU), preferring the SMALLER ksplit unless a larger one gains
// real occupancy. The 6-point margin reproduces every optimum above -- base 16 -> 1,
// base 20 -> 4, base 68 -> 2.
static int ggml_opencl_cok_ksplit(const ggml_backend_opencl_context * backend_ctx,
                                  int base_wg, int n_32blk) {
    static const int pin = []{
        const char * e = getenv("GGML_OPENCL_Q40_COK_SPLITK_K"); return e ? atoi(e) : 0;
    }();

    int ksplit = 1;
    if (pin > 0) {
        ksplit = pin;
    } else {
        const int cu = backend_ctx->compute_units > 0 ? (int) backend_ctx->compute_units : 16;
        float best_eff = -1.0f;
        for (int kk = 1; kk <= 8; ++kk) {
            const int   wg    = base_wg * kk;
            const int   waves = (wg + cu - 1) / cu;
            const float eff   = (float) wg / (float) (waves * cu);
            if (eff > best_eff + 0.06f) { best_eff = eff; ksplit = kk; }
        }
    }
    ksplit = ksplit < 1 ? 1 : (ksplit > 8 ? 8 : ksplit);
    // at least one 32-block per slice, or a slice would be empty work
    if (ksplit > n_32blk) { ksplit = n_32blk > 0 ? n_32blk : 1; }
    return ksplit;
}

// RGBA32UI image1d_buffer view over a prealloc buffer for the cok8 kernels' texture
// reads of their wave-uniform operands; rebuilt only when allocate() replaced the buffer.
static void ggml_cl_cok8_view(cl_context context, ggml_cl_buffer & buf, cl_mem & img, cl_mem & img_buf) {
    if (img_buf == buf.buffer) { return; }
    if (img) {
        CL_CHECK(clReleaseMemObject(img));
        img = nullptr;
    }
    cl_int err;
    cl_image_format fmt8 = { CL_RGBA, CL_UNSIGNED_INT32 };
    cl_image_desc   desc8;
    memset(&desc8, 0, sizeof(desc8));
    desc8.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    desc8.image_width = buf.size / 16;
    desc8.buffer      = buf.buffer;
    CL_CHECK((img = clCreateImage(context, CL_MEM_READ_ONLY, &fmt8, &desc8, nullptr, &err), err));
    img_buf = buf.buffer;
}
#endif

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS

// q2_0 x f32 on the transposed q2_0 layout (see ggml_cl_q2_0_is_trans): the noshuffle GEMV,
// one dispatch for ne1 1..31 with the src1 columns on the z axis.
void ggml_cl_mul_mat_q2_0_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    GGML_ASSERT(src0->type == GGML_TYPE_Q2_0);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl_q1_0 * extra0_q2_0 = (ggml_tensor_extra_cl_q1_0 *)src0->extra;

    const cl_ulong offset1 = extra1->offset + src1->view_offs;
    const cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];
    const int ne02 = src0->ne[2];
    const int ne10 = src1->ne[0];
    const int ne12 = src1->ne[2];
    const int ne0  = dst->ne[0];
    const int ne1  = dst->ne[1];

    GGML_ASSERT(ne00 == ne10);
    GGML_ASSERT((ne00 % 64) == 0);
    GGML_ASSERT(ne0 == ne01);

    const int M = ne01;
    const int N = ne1;
    const int K = ne00;

    cl_context context = backend_ctx->context;
    cl_int           err;
    cl_image_format  img_fmt;
    cl_image_desc    img_desc;
    cl_buffer_region region;

    cl_mem q_img     = nullptr;
    cl_mem b_sub_buf = nullptr;
    cl_mem b_img     = nullptr;

    // image for q: one texel is the same uint32 quant word (16 weights) of `rows` adjacent rows
    const int rows = ggml_cl_q2_0_gemv_rows();
    GGML_ASSERT(M % rows == 0);

    // 2..8 columns: read the weights once per 4 (or 2) columns on int8 activations
    static const bool mc_on = ggml_cl_env_int("GGML_OPENCL_Q20_MC", 1) != 0;
    if (mc_on && N >= 2 && N <= 8 && backend_ctx->mul_mat.kernel_gemv_noshuffle_q2_0_q8_mc4 && rows == 2) {
        backend_ctx->prealloc_q2a_q.allocate(context, (size_t)N * K);
        backend_ctx->prealloc_q2a_d.allocate(context, (size_t)N * (K / 64) * sizeof(cl_float2));

        cl_kernel kq = backend_ctx->mul_mat.kernel_quant_q2a_f32;
        CL_CHECK(clSetKernelArg(kq, 0, sizeof(cl_mem),   &extra1->data_device));
        CL_CHECK(clSetKernelArg(kq, 1, sizeof(cl_ulong), &offset1));
        CL_CHECK(clSetKernelArg(kq, 2, sizeof(cl_mem),   &backend_ctx->prealloc_q2a_q.buffer));
        CL_CHECK(clSetKernelArg(kq, 3, sizeof(cl_mem),   &backend_ctx->prealloc_q2a_d.buffer));
        CL_CHECK(clSetKernelArg(kq, 4, sizeof(int),      &K));
        size_t lq[] = { 64, 1 };
        size_t gq[] = { (size_t)CEIL_DIV(K / 64, 64) * 64, (size_t)N };
        backend_ctx->enqueue_ndrange_kernel(kq, 2, gq, lq, dst);

        img_fmt = { CL_RG, CL_UNSIGNED_INT32 };
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = (size_t)M * K / 16 / 2;
        img_desc.buffer      = extra0_q2_0->q;
        CL_CHECK((q_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // columns add no waves here, so a short matrix takes the 8-wave K-split (as for one column)
        static const char * mc_ns8_env = getenv("GGML_OPENCL_Q20_MC_NS8_MAX_M");
        const bool wide = M <= (mc_ns8_env ? atoi(mc_ns8_env) : 4096);
        const size_t nsg = wide ? 8 : 4;
        const size_t wavesize = backend_ctx->adreno_wave_size;
        for (int col0 = 0; col0 < N; ) {
            // groups of 4; a ragged 3 or 1 at the end runs as 4 or 2 with the rest not stored
            const int rem = N - col0;
            const int nc  = rem >= 3 ? 4 : 2;
            const int nv  = rem < nc ? rem : nc;
            cl_kernel k = nc == 4 ? (wide ? backend_ctx->mul_mat.kernel_gemv_noshuffle_q2_0_q8_mc4_ns8 : backend_ctx->mul_mat.kernel_gemv_noshuffle_q2_0_q8_mc4)
                                  : (wide ? backend_ctx->mul_mat.kernel_gemv_noshuffle_q2_0_q8_mc2_ns8 : backend_ctx->mul_mat.kernel_gemv_noshuffle_q2_0_q8_mc2);
            const int c0 = col0;
            CL_CHECK(clSetKernelArg(k, 0, sizeof(cl_mem),   &q_img));
            CL_CHECK(clSetKernelArg(k, 1, sizeof(cl_mem),   &extra0_q2_0->d));
            CL_CHECK(clSetKernelArg(k, 2, sizeof(cl_mem),   &backend_ctx->prealloc_q2a_q.buffer));
            CL_CHECK(clSetKernelArg(k, 3, sizeof(cl_mem),   &backend_ctx->prealloc_q2a_d.buffer));
            CL_CHECK(clSetKernelArg(k, 4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(k, 5, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(k, 6, sizeof(int),      &K));
            CL_CHECK(clSetKernelArg(k, 7, sizeof(int),      &M));
            CL_CHECK(clSetKernelArg(k, 8, sizeof(int),      &c0));
            CL_CHECK(clSetKernelArg(k, 9, sizeof(int),      &nv));
            CL_CHECK(clSetKernelArg(k, 10, sizeof(int),     &ne0));
            size_t lw[] = { wavesize, nsg, 1 };
            size_t gw[] = { CEIL_DIV(M / 2, wavesize) * wavesize, nsg, 1 };
            backend_ctx->enqueue_ndrange_kernel(k, 3, gw, lw, dst);
            col0 += nv;
        }
        CL_CHECK(clReleaseMemObject(q_img));
        return;
    }
    img_fmt = { (cl_channel_order)(rows == 4 ? CL_RGBA : rows == 2 ? CL_RG : CL_R), CL_UNSIGNED_INT32 };
    memset(&img_desc, 0, sizeof(img_desc));
    img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    img_desc.image_width = (size_t)M * K / 16 / rows;
    img_desc.buffer      = extra0_q2_0->q;
    CL_CHECK((q_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

    // image for the N activation columns
    region.origin = offset1;
    region.size   = (size_t)K * N * sizeof(float);
    CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

    img_fmt = { CL_RGBA, CL_FLOAT };
    memset(&img_desc, 0, sizeof(img_desc));
    img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    img_desc.image_width = (size_t)K * N / 4;
    img_desc.buffer      = b_sub_buf;
    CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

    // the K-split is faster at every M measured, tall M included (X2-90 4B decode +19%, 840 and
    // 850 up to +4%), so the no-split variant is opt-in by row count
    static const char * ns1_env = getenv("GGML_OPENCL_Q20_GEMV_NS1_MIN_M");
    const int ns1_min_m = ns1_env ? atoi(ns1_env) : INT_MAX;
    const bool use_ns1 = backend_ctx->mul_mat.kernel_gemv_noshuffle_q2_0_f32_ns1 && M >= ns1_min_m;
    // a single column of a short matrix has too few waves to keep the memory busy with the
    // 4-way K-split (2560 x 9216: 80 GB/s on the X2-90 against ~120 for tall M); 8 waves
    // fill it. More columns, or more rows, already give enough waves and lose with 8.
    static const char * ns8_env = getenv("GGML_OPENCL_Q20_GEMV_NS8_MAX_M");
    const int ns8_max_m = ns8_env ? atoi(ns8_env) : 4096;
    const bool use_ns8 = !use_ns1 && backend_ctx->mul_mat.kernel_gemv_noshuffle_q2_0_f32_ns8 && N == 1 && M <= ns8_max_m;
    cl_kernel kernel = use_ns1 ? backend_ctx->mul_mat.kernel_gemv_noshuffle_q2_0_f32_ns1
                     : use_ns8 ? backend_ctx->mul_mat.kernel_gemv_noshuffle_q2_0_f32_ns8
                               : backend_ctx->mul_mat.kernel_gemv_noshuffle_q2_0_f32;

    const int r2 = 1;
    const int r3 = 1;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &q_img));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q2_0->d));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &b_img));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne10));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &r3));

    const size_t wavesize = backend_ctx->adreno_wave_size;
    const size_t nsg = use_ns1 ? 1 : use_ns8 ? 8 : 4;
    size_t local_work_size[]  = { wavesize, nsg, 1 };
    size_t global_work_size[] = { CEIL_DIV(M / rows, wavesize)*wavesize, nsg, (size_t)N };

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

    CL_CHECK(clReleaseMemObject(q_img));
    CL_CHECK(clReleaseMemObject(b_img));
    CL_CHECK(clReleaseMemObject(b_sub_buf));
#else
    GGML_UNUSED(backend);
    GGML_UNUSED(src0);
    GGML_UNUSED(src1);
    GGML_UNUSED(dst);
#endif // GGML_OPENCL_USE_ADRENO_KERNELS
}


struct ggml_cl_a7_dp4a_plane {
    cl_mem           buf;
    cl_channel_order order;
    cl_channel_type  type;
    size_t           width;
};

// X1E: the library dp4a GEMM also takes 2 to 31 tokens, ahead of the cooperative-K kernels
static bool ggml_cl_a7_dp4a_few_tokens(const ggml_backend_opencl_context * backend_ctx, const ggml_cl_a7_dp4a_gemm & g) {
    static const char * env = getenv("GGML_OPENCL_A7_DP4A_FEW_TOKENS");
    if (g.gemm == nullptr) {
        return false;
    }
    return env ? atoi(env) != 0 : backend_ctx->adreno_gen == ADRENO_GPU_GEN::X1E;
}

static bool ggml_cl_mul_mat_a7_dp4a(ggml_backend_opencl_context * backend_ctx, ggml_cl_a7_dp4a_gemm & g,
                                    std::initializer_list<ggml_cl_a7_dp4a_plane> planes,
                                    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int64_t M = src0->ne[1];
    const int64_t K = src0->ne[0];
    const int64_t N = src1->ne[1];

    const int64_t n_min = ggml_cl_a7_dp4a_few_tokens(backend_ctx, g) ? 2 : 32;

    if (!g.gemm || src0->view_src != nullptr || N < n_min || M % 2 != 0 || K % g.k_align != 0 ||
        src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
        src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) || dst->nb[1] != (size_t)M * sizeof(float)) {
        return false;
    }

    cl_mem  imgs[5] = {};
    cl_uint n_img   = 0;
    GGML_ASSERT(planes.size() <= 5);
    for (const ggml_cl_a7_dp4a_plane & p : planes) {
        if (p.width > backend_ctx->image_max_buffer_size) {
            break;
        }
        cl_image_format fmt  = { p.order, p.type };
        cl_image_desc   desc = {};
        desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        desc.image_width = p.width;
        desc.buffer      = p.buf;
        cl_int err;
        cl_mem img = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &fmt, &desc, NULL, &err);
        if (err != CL_SUCCESS) {
            break;
        }
        imgs[n_img++] = img;
    }
    if (n_img != planes.size()) {
        for (cl_uint i = 0; i < n_img; i++) {
            CL_CHECK(clReleaseMemObject(imgs[i]));
        }
        return false;
    }

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    cl_ulong nb11    = src1->nb[1];

    cl_int nb  = (cl_int)(K / 32);
    cl_int nt  = (cl_int)CEIL_DIV(N, 32);
    cl_int n_i = (cl_int)N;

    ggml_cl_buffer & qb = backend_ctx->prealloc_act_trans;
    qb.allocate(backend_ctx->context, (size_t)nt * nb * g.tile_words * sizeof(cl_uint));

    cl_kernel qk = backend_ctx->mul_mat.kernel_quant_b_q8_1_dp4a_a7;
    CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem),   &qb.buffer));
    CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_int),   &n_i));
    CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int),   &nb));
    CL_CHECK(clSetKernelArg(qk, 5, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(qk, 6, sizeof(cl_int),   &g.tile_words));
    CL_CHECK(clSetKernelArg(qk, 7, sizeof(cl_int),   &g.order));
    CL_CHECK(clSetKernelArg(qk, 8, sizeof(cl_int),   &g.bias));
    size_t q_gws[3] = { 256, (size_t)nb, (size_t)nt };
    size_t q_lws[3] = { 256, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(qk, 3, q_gws, q_lws, dst);

    cl_mem   c_buf = extrad->data_device;
    cl_ulong c_off = offsetd / sizeof(float);
    cl_uint  Mu = (cl_uint)M;
    cl_uint  Nu = (cl_uint)N;
    cl_uint  Ku = (cl_uint)K;

    cl_uint arg = 0;
    for (cl_uint i = 0; i < n_img; i++) {
        CL_CHECK(clSetKernelArg(g.gemm, arg++, sizeof(cl_mem), &imgs[i]));
    }
    CL_CHECK(clSetKernelArg(g.gemm, arg++, sizeof(cl_mem),   &qb.buffer));
    CL_CHECK(clSetKernelArg(g.gemm, arg++, sizeof(cl_mem),   &g.cm));
    CL_CHECK(clSetKernelArg(g.gemm, arg++, sizeof(cl_mem),   &c_buf));
    CL_CHECK(clSetKernelArg(g.gemm, arg++, sizeof(cl_uint),  &Mu));
    CL_CHECK(clSetKernelArg(g.gemm, arg++, sizeof(cl_uint),  &Nu));
    CL_CHECK(clSetKernelArg(g.gemm, arg++, sizeof(cl_uint),  &Ku));
    CL_CHECK(clSetKernelArg(g.gemm, arg++, sizeof(cl_ulong), &c_off));

    size_t g_lws[3] = { 64, 4, 1 };
    size_t g_gws[3];
    if (g.tn_first) {
        g_gws[0] = 64; g_gws[1] = (size_t)nt * 4; g_gws[2] = (size_t)CEIL_DIV(M, 512);
    } else {
        g_gws[0] = 64; g_gws[1] = (size_t)CEIL_DIV(CEIL_DIV(M, 128), 4) * 4; g_gws[2] = (size_t)nt;
    }
    backend_ctx->enqueue_ndrange_kernel(g.gemm, 3, g_gws, g_lws, dst);

    for (cl_uint i = 0; i < n_img; i++) {
        CL_CHECK(clReleaseMemObject(imgs[i]));
    }
    return true;
}

static bool ggml_cl_q8_act_reuse(ggml_backend_opencl_context * backend_ctx, const ggml_cl_src_read & act, int n, int k, int path);

// act_fold: read the activation through a folded CLAMP (the pack applies it) and keep the packed
// activation for a following GEMM of the same input (q8_0 only, see ggml_cl_q8_0_int8_gemm_path)
static bool ggml_cl_mul_mat_coopmat(ggml_backend_opencl_context * backend_ctx, cl_kernel kernel,
                                    std::initializer_list<cl_mem> weights,
                                    const ggml_tensor * src1, ggml_tensor * dst, int K, int M, int N,
                                    bool act_fold = false) {
    if (kernel == nullptr || M % 64 != 0 || N < 2) {
        return false;
    }
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    cl_mem   mem1    = extra1->data_device;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    float    lo = -INFINITY, hi = INFINITY;
    bool     packed = false;
    if (act_fold) {
        const ggml_cl_src_read act = ggml_cl_read_src(backend_ctx, src1);
        mem1    = act.mem;
        offset1 = act.offset;
        lo      = act.lo;
        hi      = act.hi;
        packed  = ggml_cl_q8_act_reuse(backend_ctx, act, N, K, 3);
    }
    const bool clamped = lo != -INFINITY || hi != INFINITY;

    const int n_tiles = CEIL_DIV(N, 64);

    backend_ctx->prealloc_act_trans.allocate(backend_ctx->context, (size_t)n_tiles * 64 * K * sizeof(cl_half));

    if (!packed) {
        cl_kernel pk = clamped ? backend_ctx->mul_mat.kernel_pack_b_f16_coopmat_clamp : backend_ctx->mul_mat.kernel_pack_b_f16_coopmat;
        CL_CHECK(clSetKernelArg(pk, 0, sizeof(cl_mem),   &mem1));
        CL_CHECK(clSetKernelArg(pk, 1, sizeof(cl_ulong), &offset1));
        CL_CHECK(clSetKernelArg(pk, 2, sizeof(cl_mem),   &backend_ctx->prealloc_act_trans.buffer));
        CL_CHECK(clSetKernelArg(pk, 3, sizeof(int),      &K));
        CL_CHECK(clSetKernelArg(pk, 4, sizeof(int),      &N));
        if (clamped) {
            CL_CHECK(clSetKernelArg(pk, 5, sizeof(float), &lo));
            CL_CHECK(clSetKernelArg(pk, 6, sizeof(float), &hi));
        }
        size_t p_local[2]  = { 64, 4 };
        size_t p_global[2] = { (size_t)n_tiles * 64, (size_t)CEIL_DIV(K, 64) * 4 };
        backend_ctx->enqueue_ndrange_kernel(pk, 2, p_global, p_local, dst);
    }

    cl_uint ka = 0;
    for (cl_mem w : weights) {
        CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(cl_mem), &w));
    }
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(cl_mem),   &backend_ctx->prealloc_act_trans.buffer));
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(int),      &K));
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(int),      &M));
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(int),      &N));

    size_t c_local[3]  = { 64, 1, 4 };
    size_t c_global[3] = { 64, (size_t)(M / 64), (size_t)CEIL_DIV(n_tiles, 4) * 4 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, c_global, c_local, dst);
    return true;
}

static bool ggml_cl_cok_dp4a_narrow_on(const ggml_backend_opencl_context * backend_ctx,
                                       int64_t ne1, int64_t ne01, int64_t ne00, int rows) {
    static const char * const e = getenv("GGML_OPENCL_COK_DP4A");
    if (e && *e && atoi(e) == 0) {
        return false;
    }
    return backend_ctx->has_integer_dot_product
        && !(backend_ctx->gpu_family == GPU_FAMILY::ADRENO
             && backend_ctx->gen_level <= GEN_LEVEL_A7X)
        && !adreno_art_compiler_quirks(backend_ctx)
        && ne1 >= 2 && ne1 <= 4
        && rows > 0 && (ne01 % (64 * rows)) == 0
        && (ne00 % 32) == 0;
}

// q4_0 eight-column cok+dp4a (ne1 = 5..8). Same device declines as the narrow family.
// On by default: 474 vs 566 us for 17408x5120 n=8 against the f16 r4 cok on the X2-90,
// -6.7% per DFlash2 round end to end. GGML_OPENCL_Q40_COK8_DP4A=0 puts the band back.
static bool ggml_cl_cok8_dp4a_on(const ggml_backend_opencl_context * backend_ctx,
                                 int64_t ne1, int64_t ne01, int64_t ne00, int rows) {
    static const char * const e = getenv("GGML_OPENCL_Q40_COK8_DP4A");
    if (e && *e && atoi(e) == 0) {
        return false;
    }
    return backend_ctx->has_integer_dot_product
        && !(backend_ctx->gpu_family == GPU_FAMILY::ADRENO
             && backend_ctx->gen_level <= GEN_LEVEL_A7X)
        && !adreno_art_compiler_quirks(backend_ctx)
        && ne1 >= 5 && ne1 <= 8
        && rows > 0 && (ne01 % (64 * rows)) == 0
        && (ne00 % 32) == 0;
}

// The bin cok8 build that takes this weight: the default rows-per-lane build, or the two-row one
// for row counts that are a multiple of 128 but not of the default tile.
static bool ggml_cl_q40_cok8_bin_pick(const ggml_backend_opencl_context * backend_ctx, int64_t ne01, int64_t ne00,
                                      cl_kernel & kernel, int & rows, int & nsg) {
    if (backend_ctx->kernel_gemm_cok8_q4_0_q8_1_dp4a_bin != nullptr &&
        ggml_cl_cok8_dp4a_on(backend_ctx, 5, ne01, ne00, backend_ctx->q40_cok8_rows)) {
        kernel = backend_ctx->kernel_gemm_cok8_q4_0_q8_1_dp4a_bin;
        rows   = backend_ctx->q40_cok8_rows;
        nsg    = backend_ctx->q40_cok8_bin_nsg;
        return true;
    }
    if (backend_ctx->kernel_gemm_cok8_q4_0_q8_1_dp4a_bin_r2 != nullptr &&
        ggml_cl_cok8_dp4a_on(backend_ctx, 5, ne01, ne00, 2)) {
        kernel = backend_ctx->kernel_gemm_cok8_q4_0_q8_1_dp4a_bin_r2;
        rows   = 2;
        nsg    = backend_ctx->q40_cok8_bin_r2_nsg;
        return true;
    }
    return false;
}

// gemm_cok_q4_0_q8_1_dp4a (q4_0 twin; ne1 = 2..4)
static void ggml_cl_cok_build_q40(ggml_backend_opencl_context * backend_ctx) {
    cl_int err;
    const std::string compile_opts = ggml_opencl_make_compile_opts(backend_ctx);
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_cok_q4_0_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_cok_q4_0_q8_1_dp4a.cl");
#endif
        int rows40 = 4;
        if (const char * e = getenv("GGML_OPENCL_Q40_COK_DP4A_ROWS")) { rows40 = atoi(e); }
        int nsg40 = 8;
        if (const char * e = getenv("GGML_OPENCL_Q40_COK_DP4A_NSG")) { nsg40 = atoi(e); }
        const std::string base40 = compile_opts + " -DCOK_ROWS=" + std::to_string(rows40);
        for (int cols : {4, 2}) {
            int nsg_eff = nsg40;
            cl_program prog = ggml_cl_build_cok_program(
                backend_ctx, kernel_src.c_str(),
                base40 + " -DCOK_COLS=" + std::to_string(cols), nsg_eff, &nsg_eff);
            cl_kernel kk = clCreateKernel(prog, "kernel_gemm_cok_q4_0_q8_1_dp4a", &err);
            if (err != CL_SUCCESS) {
                fprintf(stderr, "[COK-DP4A-q40] cols=%d clCreateKernel FAILED err=%d\n", cols, err);
                kk = nullptr;
            }
            if (kk) {
                cl_ulong pmc = 0, lmc = 0; size_t wgc = 0;
                clGetKernelWorkGroupInfo(kk, backend_ctx->device, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof(pmc), &pmc, NULL);
                clGetKernelWorkGroupInfo(kk, backend_ctx->device, CL_KERNEL_LOCAL_MEM_SIZE,   sizeof(lmc), &lmc, NULL);
                clGetKernelWorkGroupInfo(kk, backend_ctx->device, CL_KERNEL_WORK_GROUP_SIZE,  sizeof(wgc), &wgc, NULL);
                fprintf(stderr, "[COK-DP4A-q40] rows=%d cols=%d nsg=%d  private=%5llu (spill) local=%6llu wg_cap=%4zu\n",
                        rows40, cols, nsg_eff, (unsigned long long)pmc,
                        (unsigned long long)lmc, wgc);
            }
            if (cols == 4) { backend_ctx->mul_mat.kernel_gemm_cok_q4_0_q8_1_dp4a    = kk;
                             backend_ctx->q40_cok_dp4a_nsg = nsg_eff; }
            else           { backend_ctx->mul_mat.kernel_gemm_cok_q4_0_q8_1_dp4a_c2 = kk;
                             backend_ctx->q40_cok_dp4a_nsg_c2 = nsg_eff; }
            CL_CHECK(clReleaseProgram(prog));
        }
        fflush(stderr);
        backend_ctx->q40_cok_dp4a_rows = rows40;
        for (int cols : {4, 2}) {
            int nsg_eff = nsg40;
            cl_program prog = ggml_cl_build_cok_program(
                backend_ctx, kernel_src.c_str(),
                base40 + " -DCOK_Q_BIN=1 -DCOK_COLS=" + std::to_string(cols), nsg_eff, &nsg_eff);
            if (prog == nullptr) { continue; }
            cl_kernel kk = clCreateKernel(prog, "kernel_gemm_cok_q4_0_q8_1_dp4a", &err);
            if (err != CL_SUCCESS) { kk = nullptr; }
            if (cols == 4) { backend_ctx->mul_mat.kernel_gemm_cok_q4_0_q8_1_dp4a_bin    = kk; backend_ctx->q40_cok_dp4a_bin_nsg    = nsg_eff; }
            else           { backend_ctx->mul_mat.kernel_gemm_cok_q4_0_q8_1_dp4a_bin_c2 = kk; backend_ctx->q40_cok_dp4a_bin_nsg_c2 = nsg_eff; }
            CL_CHECK(clReleaseProgram(prog));
        }
        GGML_LOG_INFO("ggml_opencl: q4_0 cok+dp4a narrow GEMM %s (rows=%d COK_NSG=%d)\n",
                      backend_ctx->mul_mat.kernel_gemm_cok_q4_0_q8_1_dp4a ? "loaded" : "UNAVAILABLE",
                      backend_ctx->q40_cok_dp4a_rows, backend_ctx->q40_cok_dp4a_nsg);
}

static bool ggml_cl_cok_have_q40(ggml_backend_opencl_context * backend_ctx) {
    if (!backend_ctx->q40_cok_built) {
        backend_ctx->q40_cok_built = true;
        if (backend_ctx->has_integer_dot_product && ggml_cl_cok_dp4a_build_on()) {
            ggml_cl_cok_build_q40(backend_ctx);
        }
    }
    return backend_ctx->mul_mat.kernel_gemm_cok_q4_0_q8_1_dp4a != nullptr;
}

// gemm_cok8_q4_0_q8_1_dp4a (q4_0, eight columns, ne1 = 5..8) and its activation quant.
// Built lazily like the narrow programs. GGML_OPENCL_Q40_COK8_ROWS / _NSG size the build.
static void ggml_cl_cok_build_q40_cok8(ggml_backend_opencl_context * backend_ctx) {
    cl_int err;
    const std::string compile_opts = ggml_opencl_make_compile_opts(backend_ctx);
#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string kernel_src {
        #include "gemm_cok8_q4_0_q8_1_dp4a.cl.h"
    };
#else
    const std::string kernel_src = read_file("gemm_cok8_q4_0_q8_1_dp4a.cl");
#endif
    int rows = 4;
    if (const char * e = getenv("GGML_OPENCL_Q40_COK8_ROWS")) { rows = atoi(e); }
    if (rows != 2) { rows = 4; }
    // Six subgroups is the X2-90 workgroup cap (384) for the 4-row build, and it is worth
    // 17% over the four the fit loop would halve an oversized request down to: one
    // workgroup of six waves per CU hides the weight stream, four do not.
    int nsg = 6;
    if (const char * e = getenv("GGML_OPENCL_Q40_COK8_NSG")) { nsg = atoi(e); }
    int nsg_eff = nsg;
    cl_program prog = ggml_cl_build_cok_program(
        backend_ctx, kernel_src.c_str(),
        compile_opts + " -DCOK_ROWS=" + std::to_string(rows), nsg, &nsg_eff);
    if (prog == nullptr) { return; }
    cl_kernel kk = clCreateKernel(prog, "kernel_gemm_cok8_q4_0_q8_1_dp4a", &err);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "[COK8-DP4A-q40] clCreateKernel FAILED err=%d\n", err);
        kk = nullptr;
    }
    cl_kernel kq = clCreateKernel(prog, "kernel_quant_a_q8_1_eo", &err);
    if (err != CL_SUCCESS) { kq = nullptr; }
    if (kk && kq) {
        cl_ulong pmc = 0, lmc = 0; size_t wgc = 0;
        clGetKernelWorkGroupInfo(kk, backend_ctx->device, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof(pmc), &pmc, NULL);
        clGetKernelWorkGroupInfo(kk, backend_ctx->device, CL_KERNEL_LOCAL_MEM_SIZE,   sizeof(lmc), &lmc, NULL);
        clGetKernelWorkGroupInfo(kk, backend_ctx->device, CL_KERNEL_WORK_GROUP_SIZE,  sizeof(wgc), &wgc, NULL);
        fprintf(stderr, "[COK8-DP4A-q40] rows=%d cols=8 nsg=%d  private=%5llu (spill) local=%6llu wg_cap=%4zu\n",
                rows, nsg_eff, (unsigned long long)pmc, (unsigned long long)lmc, wgc);
        fflush(stderr);
    }
    backend_ctx->mul_mat.kernel_gemm_cok8_q4_0_q8_1_dp4a = (kk && kq) ? kk : nullptr;
    if (kk && kq) {
        // The same build over the bin plane (QPM kernel library layout).
        int nsg_bin = nsg;
        cl_program pb = ggml_cl_build_cok_program(
            backend_ctx, kernel_src.c_str(),
            compile_opts + " -DCOK_Q_BIN=1 -DCOK_ROWS=" + std::to_string(rows), nsg_bin, &nsg_bin);
        if (pb != nullptr) {
            cl_kernel kb = clCreateKernel(pb, "kernel_gemm_cok8_q4_0_q8_1_dp4a", &err);
            backend_ctx->kernel_gemm_cok8_q4_0_q8_1_dp4a_bin = (err == CL_SUCCESS) ? kb : nullptr;
            backend_ctx->q40_cok8_bin_nsg = nsg_bin;
            CL_CHECK(clReleaseProgram(pb));
        }
        // A two-row bin build for weights whose row count is a multiple of 128 but not of the
        // four-row tile (Qwen4-Turbo's 384-row projections); they would otherwise take the bin GEMM.
        if (rows != 2) {
            int nsg_r2 = nsg;
            cl_program pr2 = ggml_cl_build_cok_program(
                backend_ctx, kernel_src.c_str(),
                compile_opts + " -DCOK_Q_BIN=1 -DCOK_ROWS=2", nsg_r2, &nsg_r2);
            if (pr2 != nullptr) {
                cl_kernel kr2 = clCreateKernel(pr2, "kernel_gemm_cok8_q4_0_q8_1_dp4a", &err);
                backend_ctx->kernel_gemm_cok8_q4_0_q8_1_dp4a_bin_r2 = (err == CL_SUCCESS) ? kr2 : nullptr;
                backend_ctx->q40_cok8_bin_r2_nsg = nsg_r2;
                CL_CHECK(clReleaseProgram(pr2));
            }
        }
    }
    backend_ctx->mul_mat.kernel_quant_a_q8_1_eo          = (kk && kq) ? kq : nullptr;
    backend_ctx->q40_cok8_nsg  = nsg_eff;
    backend_ctx->q40_cok8_rows = rows;
    CL_CHECK(clReleaseProgram(prog));
    GGML_LOG_INFO("ggml_opencl: q4_0 cok8+dp4a GEMM %s (rows=%d COK_NSG=%d)\n",
                  backend_ctx->mul_mat.kernel_gemm_cok8_q4_0_q8_1_dp4a ? "loaded" : "UNAVAILABLE",
                  rows, nsg_eff);
}

static bool ggml_cl_cok_have_q40_cok8(ggml_backend_opencl_context * backend_ctx) {
    if (!backend_ctx->q40_cok8_built) {
        backend_ctx->q40_cok8_built = true;
        if (backend_ctx->has_integer_dot_product && ggml_cl_cok_dp4a_build_on()) {
            ggml_cl_cok_build_q40_cok8(backend_ctx);
        }
    }
    return backend_ctx->mul_mat.kernel_gemm_cok8_q4_0_q8_1_dp4a != nullptr;
}

static void ggml_cl_mul_mat_q4_0_f32_adreno_ila(ggml_backend_t backend, const ggml_tensor * src0,
                                                const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl_q4_0 * extra0_q4_0 = (ggml_tensor_extra_cl_q4_0 *)src0->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];

    const int ne1 = dst->ne[1];

    GGML_ASSERT(ne00 % ggml_blck_size(src0->type) == 0);

    cl_context context = backend_ctx->context;
    cl_kernel kernel;

    cl_int              err;
    cl_image_format     img_fmt;
    cl_image_desc       img_desc;
    cl_buffer_region    region;

    int M = ne01;
    int N = ne1;
    int K = ne00;

    // Verify widths 2..4 on the bin layout through the int8 narrow cooperative-K GEMM. OPT-IN
    // (GGML_OPENCL_Q4_0_BIN_DP4AN=1): on this layout the eight-column kernel below serves
    // these widths faster (X2-90 test-backend-ops perf, ne1 2..4: 0.43-0.99x the noshuffle
    // dispatch, against 1.02-1.15x for this kernel).
    static const bool bin_dp4an_on = ggml_cl_env_flag("GGML_OPENCL_Q4_0_BIN_DP4AN") &&
                                     !ggml_cl_env_flag_zero("GGML_OPENCL_Q4_0_BIN_DP4AN");
    if (bin_dp4an_on && ne1 >= 2 && ne1 <= 4 &&
        ggml_cl_cok_have_q40(backend_ctx) &&
        ggml_cl_cok_dp4a_narrow_on(backend_ctx, ne1, ne01, ne00, backend_ctx->q40_cok_dp4a_rows) &&
        ((ne1 <= 2) ? backend_ctx->mul_mat.kernel_gemm_cok_q4_0_q8_1_dp4a_bin_c2
                    : backend_ctx->mul_mat.kernel_gemm_cok_q4_0_q8_1_dp4a_bin) != nullptr) {

            const int N40 = (int)ne1, K40 = (int)ne00;
            const int w40 = (N40 <= 2) ? 2 : 4;

            cl_mem a_sub40 = nullptr;
            region.origin = offset1;
            region.size   = (size_t)K40 * N40 * sizeof(float);
            CL_CHECK((a_sub40 = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            // Allocated at the KERNEL's width so no column index is clamped -- clamping made
            // several lanes load the same address and cost 20% at one width.
            const size_t nb40  = (size_t)w40 * (K40 / 32);
            const size_t qa40  = (size_t)w40 * K40 * sizeof(cl_char);
            const size_t was40 = backend_ctx->prealloc_moe_qa.size;
            const size_t wasd40 = backend_ctx->prealloc_moe_da.size;
            backend_ctx->prealloc_moe_qa.allocate(context, qa40);
            backend_ctx->prealloc_moe_da.allocate(context, nb40 * sizeof(cl_half));
            backend_ctx->prealloc_moe_sa.allocate(context, nb40 * sizeof(cl_half));
            if (backend_ctx->prealloc_moe_qa.size != was40) {
                const cl_char z8 = 0;
                CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, backend_ctx->prealloc_moe_qa.buffer,
                                             &z8, sizeof(z8), 0, backend_ctx->prealloc_moe_qa.size, 0, NULL, NULL));
            }
            if (backend_ctx->prealloc_moe_da.size != wasd40) {
                const cl_half z16 = 0;
                CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, backend_ctx->prealloc_moe_da.buffer,
                                             &z16, sizeof(z16), 0, backend_ctx->prealloc_moe_da.size, 0, NULL, NULL));
                CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, backend_ctx->prealloc_moe_sa.buffer,
                                             &z16, sizeof(z16), 0, backend_ctx->prealloc_moe_sa.size, 0, NULL, NULL));
            }

            cl_int tbq40 = (cl_int)((size_t)N40 * (K40 / 32));
            cl_kernel qk40 = backend_ctx->mul_mat.kernel_quant_a_q8_1;
            CL_CHECK(clSetKernelArg(qk40, 0, sizeof(cl_mem), &a_sub40));
            CL_CHECK(clSetKernelArg(qk40, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(qk40, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(qk40, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(qk40, 4, sizeof(cl_int), &tbq40));
            size_t q40_local[1]  = { 64 };
            size_t q40_global[1] = { (size_t)((((size_t)tbq40 + 63) / 64) * 64) };
            backend_ctx->enqueue_ndrange_kernel(qk40, 1, q40_global, q40_local, dst);

            cl_kernel ck40 = (N40 <= 2) ? backend_ctx->mul_mat.kernel_gemm_cok_q4_0_q8_1_dp4a_bin_c2
                                        : backend_ctx->mul_mat.kernel_gemm_cok_q4_0_q8_1_dp4a_bin;
            const cl_int clamp40 = w40;
            CL_CHECK(clSetKernelArg(ck40, 0, sizeof(cl_mem),   &extra0_q4_0->q));
            CL_CHECK(clSetKernelArg(ck40, 1, sizeof(cl_mem),   &extra0_q4_0->d));
            CL_CHECK(clSetKernelArg(ck40, 2, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(ck40, 3, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(ck40, 4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(ck40, 5, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(ck40, 6, sizeof(cl_int),   &ne01));
            CL_CHECK(clSetKernelArg(ck40, 7, sizeof(cl_int),   &clamp40));
            CL_CHECK(clSetKernelArg(ck40, 8, sizeof(cl_int),   &ne00));
            CL_CHECK(clSetKernelArg(ck40, 9, sizeof(cl_int),   &ne1));

            const size_t nsg40d = (size_t)((N40 <= 2) ? backend_ctx->q40_cok_dp4a_bin_nsg_c2
                                                      : backend_ctx->q40_cok_dp4a_bin_nsg);
            size_t c40_local[3]  = { 64, nsg40d, 1 };
            size_t c40_global[3] = { (size_t)(ne01 / backend_ctx->q40_cok_dp4a_rows), nsg40d, 1 };
            backend_ctx->enqueue_ndrange_kernel(ck40, 3, c40_global, c40_local, dst);

            CL_CHECK(clReleaseMemObject(a_sub40));
            return;
            }

    // Speculative-verify widths on a weight in the bin layout: this backend's eight-column
    // cooperative-K dp4a GEMM over the bin plane, instead of the bin GEMM padded to its tile.
    // Same host sequence as the noshuffle path. GGML_OPENCL_Q4_0_BIN_COK=0 turns it off;
    // GGML_OPENCL_Q4_0_BIN_COK_MINN sets the narrowest width it takes (default 2: it computes
    // eight columns regardless, and still beats the noshuffle dispatch at 2..4).
    static const bool bin_cok_off  = ggml_cl_env_flag_zero("GGML_OPENCL_Q4_0_BIN_COK");
    static const int  bin_cok_minn = ggml_cl_env_int("GGML_OPENCL_Q4_0_BIN_COK_MINN", 2);
    cl_kernel ck8   = nullptr;
    int       rows8 = 0;
    int       nsg8  = 0;
    if (!ggml_cl_a7_dp4a_few_tokens(backend_ctx, backend_ctx->mul_mat.a7_dp4a_q4_0) &&
        !bin_cok_off && ne1 >= bin_cok_minn && ne1 <= 8 &&
        ggml_cl_cok_have_q40_cok8(backend_ctx) &&
        ggml_cl_q40_cok8_bin_pick(backend_ctx, ne01, ne00, ck8, rows8, nsg8)) {

            const int K8 = (int)ne00, kb8 = K8 / 32;

            cl_mem a_sub8 = nullptr;
            region.origin = offset1;
            region.size   = (size_t)K8 * ne1 * sizeof(float);
            CL_CHECK((a_sub8 = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            // Allocated at the kernel's width of 8 columns; the surplus columns compute on
            // whatever the buffer holds and are dropped at the store.
            backend_ctx->prealloc_moe_qa.allocate(context, (size_t)8 * K8 * sizeof(cl_char));
            backend_ctx->prealloc_moe_da.allocate(context, (size_t)8 * kb8 * sizeof(cl_half));

            // The kernel reads its wave-uniform operands (activations, block scales) through
            // the texture path; keep one RGBA32UI view over each buffer and rebuild it only
            // when allocate() replaced the buffer.
            ggml_cl_cok8_view(context, backend_ctx->prealloc_moe_qa, backend_ctx->q40_cok8_qa_img, backend_ctx->q40_cok8_qa_img_buf);
            ggml_cl_cok8_view(context, backend_ctx->prealloc_moe_da, backend_ctx->q40_cok8_da_img, backend_ctx->q40_cok8_da_img_buf);

            const cl_int tbq8 = (cl_int)(ne1 * kb8);
            const cl_int kb8_arg = (cl_int)kb8;
            cl_kernel qk8 = backend_ctx->mul_mat.kernel_quant_a_q8_1_eo;
            CL_CHECK(clSetKernelArg(qk8, 0, sizeof(cl_mem), &a_sub8));
            CL_CHECK(clSetKernelArg(qk8, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(qk8, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(qk8, 3, sizeof(cl_int), &tbq8));
            CL_CHECK(clSetKernelArg(qk8, 4, sizeof(cl_int), &kb8_arg));
            size_t q8_local[1]  = { 64 };
            size_t q8_global[1] = { (size_t)((((size_t)tbq8 + 63) / 64) * 64) };
            backend_ctx->enqueue_ndrange_kernel(qk8, 1, q8_global, q8_local, dst);

            const int base_wg8 = (int)(ne01 / (64 * rows8));
            static const bool cok8_splitk_on = []{
                const char * e = getenv("GGML_OPENCL_Q40_COK_SPLITK"); return !(e && atoi(e) == 0);
            }();
            const int ksplit8 = cok8_splitk_on ? ggml_opencl_cok_ksplit(backend_ctx, base_wg8, kb8) : 1;

            if (getenv("GGML_OPENCL_Q40_COK_PROBE")) {
                static int n_cok8_probe = 0;
                if (n_cok8_probe < 24) {
                    n_cok8_probe++;
                    fprintf(stderr, "[Q40-COK-PROBE] M=%d N=%d K=%d -> q40_cok8_dp4a (rows=%d nsg=%d ksplit=%d)\n",
                            (int)ne01, (int)ne1, (int)ne00, rows8, nsg8, ksplit8);
                    fflush(stderr);
                }
            }

            cl_mem   out8   = extrad->data_device;
            cl_ulong outoff = offsetd;
            if (ksplit8 > 1) {
                backend_ctx->prealloc_splitk_partial.allocate(
                    context, (size_t)ksplit8 * (size_t)ne01 * (size_t)ne1 * sizeof(float));
                out8   = backend_ctx->prealloc_splitk_partial.buffer;
                outoff = 0;
            }

            const cl_int ksplit8_arg = ksplit8;
            CL_CHECK(clSetKernelArg(ck8, 0, sizeof(cl_mem),   &extra0_q4_0->q));
            CL_CHECK(clSetKernelArg(ck8, 1, sizeof(cl_mem),   &extra0_q4_0->d));
            CL_CHECK(clSetKernelArg(ck8, 2, sizeof(cl_mem),   &backend_ctx->q40_cok8_qa_img));
            CL_CHECK(clSetKernelArg(ck8, 3, sizeof(cl_mem),   &backend_ctx->q40_cok8_da_img));
            CL_CHECK(clSetKernelArg(ck8, 4, sizeof(cl_mem),   &out8));
            CL_CHECK(clSetKernelArg(ck8, 5, sizeof(cl_ulong), &outoff));
            CL_CHECK(clSetKernelArg(ck8, 6, sizeof(cl_int),   &ne01));
            CL_CHECK(clSetKernelArg(ck8, 7, sizeof(cl_int),   &ne00));
            CL_CHECK(clSetKernelArg(ck8, 8, sizeof(cl_int),   &ne1));
            CL_CHECK(clSetKernelArg(ck8, 9, sizeof(cl_int),   &ksplit8_arg));

            size_t c8_local[3]  = { 64, (size_t)nsg8, 1 };
            size_t c8_global[3] = { (size_t)(ne01 / rows8), (size_t)(nsg8 * ksplit8), 1 };
            backend_ctx->enqueue_ndrange_kernel(ck8, 3, c8_global, c8_local, dst);

            if (ksplit8 > 1) {
                const cl_int rows_r = (cl_int)(ne01 * ne1);
                cl_kernel kr = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
                CL_CHECK(clSetKernelArg(kr, 0, sizeof(cl_mem),   &out8));
                CL_CHECK(clSetKernelArg(kr, 1, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kr, 2, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kr, 3, sizeof(cl_int),   &rows_r));
                CL_CHECK(clSetKernelArg(kr, 4, sizeof(cl_int),   &ksplit8_arg));
                size_t lr[3] = {64, 1, 1};
                size_t gr[3] = {(size_t)CEIL_DIV(rows_r, 64) * 64, 1, 1};
                backend_ctx->enqueue_ndrange_kernel(kr, 3, gr, lr, dst);
            }

            CL_CHECK(clReleaseMemObject(a_sub8));
            return;
            }

    if (ne1 == 1) {
        cl_mem b_sub_buf = nullptr;
        cl_mem b_img     = nullptr;

        region.origin = offset1;
        region.size   = (size_t)K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        img_fmt = { CL_RGBA, CL_FLOAT };
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = (size_t)K * N / 4;
        img_desc.buffer      = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // This backend's two-rows-per-lane q4_0 GEMV family, built over the bin plane: it
        // shares each broadcast of B across two rows where the one-row bin GEMV does not,
        // and splits K across workgroups with the noshuffle rule (X2E, m <= 4096).
        // GGML_OPENCL_Q4_0_BIN_GEMV2=0 keeps the one-row kernel.
        static const bool bin_gemv2_off = ggml_cl_env_flag_zero("GGML_OPENCL_Q4_0_BIN_GEMV2");
        if (!bin_gemv2_off && (M % 2) == 0 &&
            backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_bin && backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_splitk_bin) {
            // Target ~1.5 workgroups per CU: 24 on the 16-CU X2-90, 18 on the 12-CU A8X parts
            // (840/850), where the M ceiling follows the noshuffle q4_0 split-K rule (2560).
            const bool is_x2e = backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E;
            const bool is_a8x = backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X;
            // X1E takes the noshuffle rule as is (24 workgroups, M <= 2560): without the split the
            // bin layout cost X1-85 decode 4% (Qwen3-4B Q4_0).
            const bool is_x1e = backend_ctx->adreno_gen == ADRENO_GPU_GEN::X1E;
            static const int bin_split_wgs  = []{ const char * e = getenv("GGML_OPENCL_Q4_0_BIN_SPLITK_WGS");  return e ? atoi(e) : 0; }();
            static const int bin_split_maxm = []{ const char * e = getenv("GGML_OPENCL_Q4_0_BIN_SPLITK_MAXM"); return e ? atoi(e) : 0; }();
            const int  target_wg = bin_split_wgs > 0 ? bin_split_wgs : ((is_x2e || is_x1e) ? 24 : 18);
            const int  max_m     = bin_split_maxm > 0 ? bin_split_maxm : (is_x2e ? 4096 : 2560);
            const int  base_wg = (int)CEIL_DIV(M / 2, 64);
            int ksplit = (target_wg + base_wg - 1) / base_wg;
            ksplit = ksplit < 1 ? 1 : (ksplit > 8 ? 8 : ksplit);
            const bool split = (is_x2e || is_a8x || is_x1e) && M <= max_m && ksplit > 1;
            const size_t gx = (size_t)CEIL_DIV(M / 2, 64) * 64;
            if (split) {
                backend_ctx->prealloc_splitk_partial.allocate(context, (size_t)ksplit * M * sizeof(float));
                cl_mem partial = backend_ctx->prealloc_splitk_partial.buffer;
                cl_kernel ks = backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_splitk_bin;
                CL_CHECK(clSetKernelArg(ks, 0, sizeof(cl_mem), &extra0_q4_0->q_img));
                CL_CHECK(clSetKernelArg(ks, 1, sizeof(cl_mem), &extra0_q4_0->d));
                CL_CHECK(clSetKernelArg(ks, 2, sizeof(cl_mem), &b_img));
                CL_CHECK(clSetKernelArg(ks, 3, sizeof(cl_mem), &partial));
                CL_CHECK(clSetKernelArg(ks, 4, sizeof(cl_int), &K));
                CL_CHECK(clSetKernelArg(ks, 5, sizeof(cl_int), &M));
                size_t lsk[3] = { 64, 4, 1 };
                size_t gsk[3] = { gx, (size_t)(4 * ksplit), 1 };
                backend_ctx->enqueue_ndrange_kernel(ks, 3, gsk, lsk, dst);

                const cl_int ks_arg = ksplit;
                cl_kernel kr = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
                CL_CHECK(clSetKernelArg(kr, 0, sizeof(cl_mem),   &partial));
                CL_CHECK(clSetKernelArg(kr, 1, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kr, 2, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kr, 3, sizeof(cl_int),   &M));
                CL_CHECK(clSetKernelArg(kr, 4, sizeof(cl_int),   &ks_arg));
                size_t lr[3] = { 64, 1, 1 };
                size_t gr[3] = { (size_t)CEIL_DIV(M, 64) * 64, 1, 1 };
                backend_ctx->enqueue_ndrange_kernel(kr, 3, gr, lr, dst);
            } else {
                const int      one = 1;
                const cl_ulong zero = 0;
                cl_kernel kb = backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_bin;
                CL_CHECK(clSetKernelArg(kb,  0, sizeof(cl_mem),   &extra0_q4_0->q_img));
                CL_CHECK(clSetKernelArg(kb,  1, sizeof(cl_mem),   &extra0_q4_0->d));
                CL_CHECK(clSetKernelArg(kb,  2, sizeof(cl_mem),   &b_img));
                CL_CHECK(clSetKernelArg(kb,  3, sizeof(cl_ulong), &zero));
                CL_CHECK(clSetKernelArg(kb,  4, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kb,  5, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kb,  6, sizeof(int),      &K));
                CL_CHECK(clSetKernelArg(kb,  7, sizeof(int),      &M));
                CL_CHECK(clSetKernelArg(kb,  8, sizeof(int),      &one));
                CL_CHECK(clSetKernelArg(kb,  9, sizeof(int),      &K));
                CL_CHECK(clSetKernelArg(kb, 10, sizeof(int),      &one));
                CL_CHECK(clSetKernelArg(kb, 11, sizeof(int),      &M));
                CL_CHECK(clSetKernelArg(kb, 12, sizeof(int),      &one));
                CL_CHECK(clSetKernelArg(kb, 13, sizeof(int),      &one));
                CL_CHECK(clSetKernelArg(kb, 14, sizeof(int),      &one));
                size_t lb[3] = { 64, 4, 1 };
                size_t gb[3] = { gx, 4, 1 };
                backend_ctx->enqueue_ndrange_kernel(kb, 3, gb, lb, dst);
            }
            CL_CHECK(clReleaseMemObject(b_sub_buf));
            CL_CHECK(clReleaseMemObject(b_img));
            return;
        }

        kernel = backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_32b_trans;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extra0_q4_0->q_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q4_0->d));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &b_img));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_int),   &K));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_int),   &M));

        size_t wavesize = backend_ctx->adreno_wave_size;
        size_t local_work_size[3]  = { wavesize, 4, 1 };
        size_t global_work_size[3] = { (size_t)CEIL_DIV(M, 64) * 64, 4, 1 };
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(b_sub_buf));
        CL_CHECK(clReleaseMemObject(b_img));
    } else {
        const bool have_a8 = backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_32b_trans_ila_a8_bin != nullptr;
        const int gemm_tile_n = have_a8 ? 64 : 32;
        int N_pad = (N + gemm_tile_n - 1) & ~(gemm_tile_n - 1);

        cl_mem a_img = extra0_q4_0->q_img;
        cl_mem s_img = extra0_q4_0->d_img;
        GGML_ASSERT(a_img && s_img && "ILA Q4_0 weight images missing; set_tensor should have built them");

        if (ggml_cl_mul_mat_a7_dp4a(backend_ctx, backend_ctx->mul_mat.a7_dp4a_q4_0, {
                { extra0_q4_0->q, CL_R, CL_UNSIGNED_INT32, (size_t)M * K / 8 },
                { extra0_q4_0->d, CL_R, CL_HALF_FLOAT,     (size_t)M * K / 32 } }, src0, src1, dst)) {
            return;
        }

        static const char * q4_0_bin_dp4a_env = getenv("GGML_OPENCL_Q4_0_BIN_DP4A");
                     bool   q4_0_bin_dp4a_on  = q4_0_bin_dp4a_env
                                                  ? (atoi(q4_0_bin_dp4a_env) != 0)
                                                  : true;
        // dot prod has to be available
        q4_0_bin_dp4a_on = backend_ctx->has_integer_dot_product && q4_0_bin_dp4a_on;

        if (q4_0_bin_dp4a_on && backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a_ila_a8_bin) {
            const int    dp4a_N_pad = CEIL_DIV(N, 32) * 32;
            const size_t n_blocks   = (size_t)dp4a_N_pad * (K / 32);

            backend_ctx->prealloc_moe_qa.allocate(context, (size_t)dp4a_N_pad * K * sizeof(cl_char));
            backend_ctx->prealloc_moe_da.allocate(context, n_blocks * sizeof(cl_half));
            backend_ctx->prealloc_moe_sa.allocate(context, n_blocks * sizeof(cl_half));

            cl_mem b_sub = nullptr;
            region.origin = offset1;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((b_sub = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            cl_int    tb = (cl_int)((size_t)N * (K / 32));
            cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
            CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &b_sub));
            CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
            size_t q_local[1]  = { 64 };
            size_t q_global[1] = { (size_t)CEIL_DIV(tb, 64) * 64 };
            backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

            cl_mem d_sub = nullptr;
            cl_mem d_img = nullptr;
            region.origin = offsetd;
            region.size   = (size_t)M * N * sizeof(float);
            CL_CHECK((d_sub = clCreateSubBuffer(extrad->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            img_fmt = { CL_R, CL_FLOAT };
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = (size_t)M * N;
            img_desc.buffer      = d_sub;
            CL_CHECK((d_img = clCreateImage(context, CL_MEM_WRITE_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a_ila_a8_bin;

            cl_uint k_arg = 0;
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &a_img));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &extra0_q4_0->d));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &d_img));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),    &K));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),    &M));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),    &N));

            size_t local_work_size[3]  = { 64, 1, 1 };
            size_t global_work_size[3] = { 64, (size_t)(M / 64), (size_t)(dp4a_N_pad / 32) };
            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

            CL_CHECK(clReleaseMemObject(b_sub));
            CL_CHECK(clReleaseMemObject(d_img));
            CL_CHECK(clReleaseMemObject(d_sub));
            return;
        }

        // Pad B through a zero-filled scratch buffer when N needs
        // padding, since the GEMM kernel always reads a full N-tile.
        const bool need_pad = N_pad > N;
        cl_mem b_sub_buf = nullptr;
        cl_mem b_padded  = nullptr;
        if (need_pad) {
            CL_CHECK((b_padded = clCreateBuffer(context, CL_MEM_READ_WRITE,
                (size_t)K * N_pad * sizeof(float), NULL, &err), err));
            const float zero = 0.0f;
            CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, b_padded, &zero, sizeof(zero),
                0, (size_t)K * N_pad * sizeof(float), 0, NULL, NULL));
            CL_CHECK(clEnqueueCopyBuffer(backend_ctx->queue, extra1->data_device, b_padded,
                offset1, 0, (size_t)K * N * sizeof(float), 0, NULL, NULL));
        } else {
            region.origin = offset1;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
        }

        img_fmt = { CL_R, CL_FLOAT };
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = need_pad ? (size_t)K * N_pad : (size_t)K * N;
        img_desc.buffer      = need_pad ? b_padded : b_sub_buf;
        cl_mem b_img;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        int line_stride_matrix_A_in_bytes = M * 4;
        int line_stride_matrix_S_in_bytes = M * 2;
        int line_stride_matrix_B_in_bytes = K * 4;
        int line_stride_matrix_C_in_bytes = M * 4;

        const int b_offset_for_kernel = 0;

        if (!have_a8) {
            const int c_offset_for_kernel = (int)offsetd;

            kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_32b_trans_ila_a7_bin;

            cl_uint k_arg = 0;
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &a_img));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &extra0_q4_0->d));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &b_img));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),    &b_offset_for_kernel));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),    &c_offset_for_kernel));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),    &K));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),    &line_stride_matrix_A_in_bytes));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),    &line_stride_matrix_S_in_bytes));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),    &line_stride_matrix_B_in_bytes));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),    &line_stride_matrix_C_in_bytes));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),    &M));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),    &N));

            size_t m_tiles = (size_t)CEIL_DIV(M, 64);
            if ((m_tiles % 2) != 0) {
                // keep the work-group count in y even so every work-group is full
                m_tiles += 1;
            }

            size_t local_work_size[3]  = { 64, 2, 4 };
            size_t global_work_size[3] = { 64, m_tiles, (size_t)CEIL_DIV(N_pad, gemm_tile_n) };
            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

            CL_CHECK(clReleaseMemObject(b_img));
            if (b_sub_buf) {
                CL_CHECK(clReleaseMemObject(b_sub_buf));
            }
            if (b_padded) {
                CL_CHECK(clReleaseMemObject(b_padded));
            }
            return;
        }

        region.origin = offsetd;
        region.size   = (size_t)M * N * sizeof(float);
        cl_mem d_sub_buf;
        CL_CHECK((d_sub_buf = clCreateSubBuffer(extrad->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        img_fmt = { CL_R, CL_FLOAT };
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = (size_t)M * N;
        img_desc.buffer      = d_sub_buf;
        cl_mem d_img;
        CL_CHECK((d_img = clCreateImage(context, CL_MEM_WRITE_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        const int c_offset_for_kernel = 0;

        kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_32b_trans_ila_a8_bin;

        cl_uint k_arg = 0;
        CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &a_img));
        CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &s_img));
        CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &b_img));
        CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),    &b_offset_for_kernel));
        CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &d_img));
        CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int), &c_offset_for_kernel));
        CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int), &K));
        CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int), &line_stride_matrix_A_in_bytes));
        CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int), &line_stride_matrix_S_in_bytes));
        CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int), &line_stride_matrix_B_in_bytes));
        CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int), &line_stride_matrix_C_in_bytes));
        CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int), &M));
        CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int), &N));

        size_t local_work_size[3]  = { 64, 2, 2 };
        size_t global_work_size[3] = { 64, (size_t)CEIL_DIV(M, 64), (size_t)CEIL_DIV(N_pad, gemm_tile_n) };
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(d_img));
        CL_CHECK(clReleaseMemObject(d_sub_buf));
        CL_CHECK(clReleaseMemObject(b_img));

        if (b_sub_buf) {
            CL_CHECK(clReleaseMemObject(b_sub_buf));
        }
        if (b_padded) {
            CL_CHECK(clReleaseMemObject(b_padded));
        }
    }
}

// Default gate for the *dense* dp4a prefill GEMMs (gemm_noshuffle_*_q8_1_dp4a).
//
// Two questions, not one. The capability level says the ISA generation wants the
// path; it does not say the driver's compiler can build it. The art.api37 / E17
// compiler (Adreno 850) miscompiles these kernels at ne1>8 while building the
// same source correctly on every other Adreno, so a level-only gate silently
// enables a wrong-result path there. The 850 is rostered at A8X, i.e. X2-class,
// precisely so it inherits the tuned paths — which is why this one has to be
// keyed on the compiler instead.
//
// Measured on the 850 (E17.51.05.00, art.api37): with the dense dp4a defaults on,
// any Q4_K_M model emits garbage for prompts over 8 tokens (q6_K is the ffn_down /
// output weight of every Q4_K_M quant); decode and short prompts are unaffected,
// which is why casual testing misses it. Turning these back on via the per-type
// env overrides reproduces it on demand.
//
// This is a negative workaround for one known compiler, so it must NOT be
// inherited by a newer generation — hence the compiler-type check rather than a
// level comparison. The per-type GGML_OPENCL_*_DENSE_DP4A env overrides still
// force either way, so the paths stay measurable on the 850.
static bool adreno_dense_dp4a_default_on(const ggml_backend_opencl_context *backend_ctx) {
    return backend_ctx && backend_ctx->adreno_x2_class() && !adreno_art_compiler_quirks(backend_ctx);
}

void ggml_cl_mul_mat_q4_0_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl_q4_0 * extra0_q4_0 = (ggml_tensor_extra_cl_q4_0 *)src0->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];
    const int ne02 = src0->ne[2];

    const int ne10 = src1->ne[0];
    const int ne12 = src1->ne[2];

    const int ne0 = dst->ne[0];
    const int ne1 = dst->ne[1];

    GGML_ASSERT(ne00 % ggml_blck_size(src0->type) == 0);

    cl_context context = backend_ctx->context;
    cl_kernel kernel;

    cl_int              err;
    cl_image_format     img_fmt;
    cl_image_desc       img_desc;
    cl_buffer_region    region;

    int M = ne01;
    int N = ne1;
    int K = ne00;

    // Multi-column (N=3) verify GEMV for q4_0: route the spec/MTP verify batch
    // (ne1==3) onto the efficient GEMV path instead of the transposed-GEMM dead-
    // zone (gemm_noshuffle_q4_0 is ~50% of MTP decode on a Q4_0 model since q4_0
    // weights have no cok/mc3, unlike q4_K). Reuses the ne1==1 GEMV image setup
    // (activation image already sized by N=ne1). Byte-identical. Opt-in via
    // Per-layer only (ne01 < 32768); q4_0 lm_head doesn't occur (token_embd/output
    // stay Q6_K), guard kept for parity with q4_K mc3.
    //
    // DEFAULT ON, except on the art/E17 compiler -- same gate as the small-N f32
    // route, for the same reason (that part is host-round-trip bound, so trading a
    // degenerate launch for many workgroups cannot pay there).
    //
    // Profiled cause (gemma-4-E4B-it-Q4_0, X2-90): the tiled kernel this displaces,
    // gemm_noshuffle_q4_0_f32, launches gws=1x128x1 -- ONE workgroup -- for a
    // 512x4 output, and its cost is INDEPENDENT of problem size (0.3620 ms at
    // out=512x4 vs 0.3638 ms at out=10240x4: 20x the output, same time). Per
    // dispatch that is 0.513 ms batched vs 0.088 ms for the decode GEMV = 5.8x,
    // which is exactly the measured verify-cost ratio V ~= 5. It is a fixed launch
    // cost, not arithmetic -- dp4a would have nothing to accelerate here.
    //
    // Verify cost V4 (k*tg/pp_k, V(1)=0.97-1.00 on every row):
    //   12B-q4_0 4.10 -> 1.84   E2B-q4_0 5.36 -> 1.77   E4B-q4_0 5.13 -> 2.04
    // gemma-4-12b-it-Q4_0 + matched assistant, MTP k=3, 192 tok, 3 reps:
    //   plain 15.43 | MTP without 11.63 (-24.6%) | MTP with 23.77 (+54.1%)
    // Output is byte-identical to plain greedy (the tiled GEMM's is NOT): this is
    // the decode GEMV extended to N columns, so the reduction order matches decode
    // exactly, where the tile reduces differently and flips near-ties.
    //
    // GGML_OPENCL_Q40_MC3=0 forces off, =1 forces on (overrides the gate).
    static const int q40_mc3_env = []{
        const char * e = std::getenv("GGML_OPENCL_Q40_MC3");
        return e ? atoi(e) : -1;
    }();
    const bool q40_mc3 = (q40_mc3_env >= 0)
        ? (q40_mc3_env != 0)
        : !adreno_art_compiler_quirks(backend_ctx);
    // Upper bound = the mc3|cooperative-K crossover, and the 4-rows-per-lane
    // cooperative-K kernel moved it, exactly as for q4_K and q6_K. That kernel always
    // computes a padded 8-column tile so its cost is flat across ne1 2..8, while mc3's
    // rises per column. X2-90, q4_0 m=4096 k=14336, us/run:
    //     ne1        2       3       4
    //     mc3      301.7   386.9   477.3
    //     cok r4   349.5   353.0   353.2
    // The GEMV wins only at ne1==2. Applied only where the r4 kernel will actually
    // run, since the 1-row fallback is slower than mc3 at 3 and 4. Override with
    // GGML_OPENCL_Q40_MC3_MAXN, clamped to 4 (the GEMV emits at most 4 columns).
    static const char * q40_cok_env_m    = getenv("GGML_OPENCL_Q40_GEMM_COK");
    static const char * q40_cok_r4_env_m = getenv("GGML_OPENCL_Q40_GEMM_COK_R4");
    static const bool q40_cok_r4_enabled =
        ((q40_cok_env_m    == nullptr) || (atoi(q40_cok_env_m)    != 0)) &&
        ((q40_cok_r4_env_m == nullptr) || (atoi(q40_cok_r4_env_m) != 0));
    const bool q40_cok_r4_would_run = q40_cok_r4_enabled &&
        (ne01 % 64 == 0) && (ne00 % 32 == 0) &&
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_cok_r4 != nullptr;
    static const char * q40_mc3_maxn_env = getenv("GGML_OPENCL_Q40_MC3_MAXN");
    const int q40_mc3_maxn = q40_mc3_maxn_env ? MIN(atoi(q40_mc3_maxn_env), 4)
                                             : (q40_cok_r4_would_run ? 2 : 4);
    // Same yield as the q4_K path: the narrow cok+dp4a GEMM is downstream of this branch.
    const bool q40_cok_dp4a_takes_it =
        ggml_cl_cok_dp4a_narrow_on(backend_ctx, ne1, ne01, ne00, backend_ctx->q40_cok_dp4a_rows)
        && ggml_cl_cok_have_q40(backend_ctx)
        && ((ne1 <= 2) ? backend_ctx->mul_mat.kernel_gemm_cok_q4_0_q8_1_dp4a_c2
                       : backend_ctx->mul_mat.kernel_gemm_cok_q4_0_q8_1_dp4a) != nullptr;
    const bool use_q40_mc3 = ggml_cl_mc_gemv_ok(backend_ctx) && q40_mc3 && !q40_cok_dp4a_takes_it
                          && (ne1 >= 2 && ne1 <= q40_mc3_maxn) && (ne01 < 32768);

    const bool use_bin = use_q4_0_bin_kernels(backend_ctx, src0);

    if (use_bin && ggml_cl_mul_mat_coopmat(backend_ctx, backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_coopmat,
            { extra0_q4_0->q, extra0_q4_0->d }, src1, dst, K, M, N)) {
        return;
    }
    // coopmat GEMM on the plain (16-bit transposed) layout, so decode keeps the plain GEMV
    if (!use_bin && use_adreno_kernels(backend_ctx, src0) && !use_adreno_moe_kernels(backend_ctx, src0) &&
        src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        ggml_cl_mul_mat_coopmat(backend_ctx, backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_coopmat_q16,
            { extra0_q4_0->q, extra0_q4_0->d }, src1, dst, K, M, N)) {
        return;
    }

    if (use_bin) {
        if (use_q40_mc3) {
            static bool warned = false;
            if (!warned) {
                GGML_LOG_WARN("ggml_opencl: GGML_OPENCL_Q40_MC3 is bypassed by Q4_0 binary kernels\n");
                warned = true;
            }
        }
        ggml_cl_mul_mat_q4_0_f32_adreno_ila(backend, src0, src1, dst);
        return;
    }

    if (ne1 == 1 || use_q40_mc3) {
        cl_mem q_img = nullptr;
        cl_mem b_sub_buf = nullptr;
        cl_mem b_img = nullptr;

        // A6X: 8 outputs per WI, reads 4 row pairs per texel (GGML_OPENCL_Q40_GEMV_O8=0 opts out)
        static const bool q40_o8_env = []{
            const char * e = std::getenv("GGML_OPENCL_Q40_GEMV_O8");
            return !e || e[0] == '\0' || e[0] != '0';
        }();
        // up to 1536 rows the o8 kernel launches too few work-groups, use 4 outputs per WI with dp4a
        // (GGML_OPENCL_Q40_GEMV_DP4A=0 opts out)
        static const bool q40_dp4a_env = []{
            const char * e = std::getenv("GGML_OPENCL_Q40_GEMV_DP4A");
            return !e || e[0] == '\0' || e[0] != '0';
        }();
        const bool use_o4_dp4a = !use_q40_mc3 && q40_dp4a_env && ne01 % 4 == 0 && ne01 <= 1536 &&
                                 backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_o4_dp4a != nullptr;
        const bool use_o8 = !use_o4_dp4a && !use_q40_mc3 && q40_o8_env && ne01 % 8 == 0 &&
                            backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_o8 != nullptr;

        // image for q
        img_fmt = { (cl_channel_order)(use_o8 ? CL_RGBA : use_o4_dp4a ? CL_RG : CL_R), CL_UNSIGNED_INT32};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = M * K / 2 / 4 / (use_o8 ? 4 : use_o4_dp4a ? 2 : 1);
        img_desc.buffer = extra0_q4_0->q;
        CL_CHECK((q_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // subbuffer for activations
        region.origin = offset1;
        region.size = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for activations
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // Split-K across workgroups for small-M q4_0 decode GEMVs (ffn_down, attn
        // projections). A single-token GEMV makes only CEIL_DIV(M/2,64) workgroups;
        // for small M those under-fill the 16 CUs so the matmul is bandwidth-starved.
        // A ksplit second grid dim spreads K across more WGs (+ a reduce pass) to raise
        // in-flight bytes toward the DRAM streaming rate. Same layout/dequant as the
        // base kernel -> coherent. Default ON for validated gens (gen_level >= X1E:
        // X1E / A8X / X2E and newer); opt-in on A7X/A6X (unvalidated -- A7X compiler
        // quirks). Env overrides: GGML_OPENCL_Q40_GEMV_SPLITK=1 forces on, =0 forces
        // off, unset = per-gen default.
        static const int q40_splitk_env = []{
            const char * e = std::getenv("GGML_OPENCL_Q40_GEMV_SPLITK");
            return (e && e[0] != '\0') ? (e[0] != '0' ? 1 : 0) : -1;   // -1 = per-gen default
        }();
        const bool q40_splitk_on = q40_splitk_env < 0
            ? (backend_ctx->gen_level >= GEN_LEVEL_X1E)
            : (q40_splitk_env == 1);
        static const int q40_splitk_maxm = []{ const char*e=std::getenv("GGML_OPENCL_Q40_SPLITK_MAXM"); return e?atoi(e):0; }();
        // Default M ceiling for split-K. 2560 excludes the two projections that need
        // it most on a 16-CU part: attn_output and ffn_down are both M = n_embd = 2816,
        // which is CEIL_DIV(2816/2,64) = 22 workgroups -- one full 16-CU wave plus a
        // 6-CU tail with 10 CUs idle. Measured on X2-90, gemma-4-26B-A4B Q4_0: those
        // two run at 100-106 GB/s against 124-127 GB/s for M=4096 Qcur, which moves the
        // same bytes but lands on exactly 32 workgroups. Raising the ceiling to 4096
        // routes them through split-K and recovers most of the gap. Kept to X2E because
        // that is where it is measured; the tail arithmetic is CU-count dependent and
        // GEN_LEVEL_X2 is shared with the 12-CU A8X parts.
        const int    splitk_maxm_def = backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E ? 4096 : 2560;
        const int    splitk_maxm = q40_splitk_maxm > 0 ? q40_splitk_maxm : splitk_maxm_def;
        const bool use_q40_splitk = q40_splitk_on && !use_q40_mc3 && !use_o8 && !use_o4_dp4a && ne1 == 1
                                    && ne01 <= splitk_maxm && (ne01 % 2 == 0);
        if (use_q40_splitk) {
            static const int nsg_env = []{ const char*e=std::getenv("GGML_OPENCL_Q40_SPLITK_NSG"); return e?atoi(e):0; }();
            static const int ks_env  = []{ const char*e=std::getenv("GGML_OPENCL_Q40_SPLITK_K");   return e?atoi(e):0; }();
            const int    nsg    = nsg_env > 0 ? nsg_env : 4;
            // Target ~24 total workgroups (~1.5 per CU on the 16-CU X2-90): more splits
            // add reduce overhead and over-subscribe (K6/K8 measured at or below the
            // non-split baseline). base_wg = CEIL_DIV(M/2,64); ksplit = ceil(24/base_wg),
            // clamped [1,8] (M=1536->2, 2560->2, 2048->2, 512->6). Override with
            // GGML_OPENCL_Q40_SPLITK_K.
            const int    base_wg = (int)CEIL_DIV(ne01/2, 64);
            int          ksplit_def = (24 + base_wg - 1) / base_wg;
            ksplit_def = ksplit_def < 1 ? 1 : (ksplit_def > 8 ? 8 : ksplit_def);
            const int    ksplit = ks_env > 0 ? ks_env : ksplit_def;
            const size_t gx     = (size_t)CEIL_DIV(ne01/2, 64) * 64;

            backend_ctx->prealloc_splitk_partial.allocate(
                backend_ctx->context, (size_t)ksplit * ne01 * sizeof(float));
            cl_mem partial = backend_ctx->prealloc_splitk_partial.buffer;

            cl_kernel ks = backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_splitk;
            CL_CHECK(clSetKernelArg(ks, 0, sizeof(cl_mem), &q_img));
            CL_CHECK(clSetKernelArg(ks, 1, sizeof(cl_mem), &extra0_q4_0->d));
            CL_CHECK(clSetKernelArg(ks, 2, sizeof(cl_mem), &b_img));
            CL_CHECK(clSetKernelArg(ks, 3, sizeof(cl_mem), &partial));
            CL_CHECK(clSetKernelArg(ks, 4, sizeof(cl_int), &ne00));
            CL_CHECK(clSetKernelArg(ks, 5, sizeof(cl_int), &ne01));
            size_t lsk[3] = {64, (size_t)nsg, 1};
            size_t gsk[3] = {gx, (size_t)(nsg * ksplit), 1};
            backend_ctx->enqueue_ndrange_kernel(ks, 3, gsk, lsk, dst);

            cl_kernel kr = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
            CL_CHECK(clSetKernelArg(kr, 0, sizeof(cl_mem),   &partial));
            CL_CHECK(clSetKernelArg(kr, 1, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kr, 2, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kr, 3, sizeof(cl_int),   &ne01));
            CL_CHECK(clSetKernelArg(kr, 4, sizeof(cl_int),   &ksplit));
            size_t lr[3] = {64, 1, 1};
            size_t gr[3] = {(size_t)CEIL_DIV(ne01, 64) * 64, 1, 1};
            backend_ctx->enqueue_ndrange_kernel(kr, 3, gr, lr, dst);

            CL_CHECK(clReleaseMemObject(q_img));
            CL_CHECK(clReleaseMemObject(b_sub_buf));
            CL_CHECK(clReleaseMemObject(b_img));
            return;
        }

        // Spread the mc3 verify GEMV's K-split ACROSS workgroups. mc3 keeps its split
        // inside one workgroup, so its launch is CEIL_DIV(M/2,64) workgroups whatever
        // nsg is: gemma-4-26B-A4B's dense projections (ne01=2816) make 22, i.e. ~1.4
        // per CU on the 16-CU X2-90, and the 08-07 verify profile puts that term at
        // 1.85x its bandwidth floor (21.8 ms/cycle vs 11.8) -- the last GPU-side excess
        // after the MoE router fix. Raising nsg cannot help (it buys parallelism inside
        // a workgroup, and CU-scaling it measured -9.5% on the 840); more workgroups is
        // the lever, exactly as it was for the router.
        //
        // Each slice's partial region is the whole column-major [M x n_cols] output, so
        // kernel_gemv_splitk_reduce_f32 is reused verbatim with ne01 = n_cols*M.
        // Reassociates the K-sum across slices => coherent but not byte-identical, so
        // this is OPT-IN pending the A/B (GGML_OPENCL_Q40_MC3_SPLITK=1).
        static const int mc3_sk_env = []{
            const char * e = std::getenv("GGML_OPENCL_Q40_MC3_SPLITK");
            return (e && e[0] != '\0') ? atoi(e) : -1;
        }();
        // Workgroup target the split aims for; ksplit is chosen to reach it.
        static const int mc3_sk_wg = []{
            const char * e = std::getenv("GGML_OPENCL_Q40_MC3_SPLITK_WG");
            return e ? atoi(e) : 48;
        }();
        static const int mc3_sk_kforce = []{
            const char * e = std::getenv("GGML_OPENCL_Q40_MC3_SPLITK_K");
            return e ? atoi(e) : 0;
        }();
        if (use_q40_mc3 && mc3_sk_env > 0) {
            cl_kernel ks = backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_mc3_splitk;

            // Same nsg policy (and the same per-kernel WG-size clamp) as the base mc3.
            int nsg = (ne01 < 4096) ? 8 : 4;
            {
                size_t kwg = backend_ctx->max_workgroup_size;
                clGetKernelWorkGroupInfo(ks, backend_ctx->device, CL_KERNEL_WORK_GROUP_SIZE,
                                         sizeof(kwg), &kwg, NULL);
                while (nsg > 1 && (size_t)(64 * nsg) > kwg) nsg /= 2;
            }
            const int base_wg = (int)CEIL_DIV(ne01/2, 64);
            const int wg_target = mc3_sk_wg > 0 ? mc3_sk_wg : 48;
            int ksplit = mc3_sk_kforce > 0
                       ? mc3_sk_kforce
                       : (wg_target + base_wg - 1) / base_wg;
            ksplit = ksplit < 1 ? 1 : (ksplit > 8 ? 8 : ksplit);
            // Nothing to gain if we would not add workgroups, and do not create slices
            // with no K-blocks to walk.
            const int n_kblk = ne00 / 32;   // q4_0 block size
            if (ksplit > 1 && n_kblk >= ksplit * nsg) {
                // An env-gated route is only believable if it is seen to fire: print the
                // first dispatch of each distinct shape so an A/B cannot silently be two
                // runs of the base kernel.
                if (ggml_cl_env_flag("GGML_OPENCL_Q40_MC3_SPLITK_TRACE")) {
                    static std::set<std::tuple<int,int,int>> seen;
                    if (seen.insert(std::make_tuple(ne01, ne00, (int)ne1)).second) {
                        fprintf(stderr, "[MC3-SPLITK] M=%d K=%d N=%d nsg=%d ksplit=%d wgs=%d (base %d)\n",
                                ne01, ne00, (int)ne1, nsg, ksplit, base_wg * ksplit, base_wg);
                    }
                }
                const size_t n_out = (size_t)ne1 * ne01;   // column-major [M x n_cols]
                backend_ctx->prealloc_splitk_partial.allocate(
                    backend_ctx->context, (size_t)ksplit * n_out * sizeof(float));
                cl_mem partial = backend_ctx->prealloc_splitk_partial.buffer;

                CL_CHECK(clSetKernelArg(ks, 0, sizeof(cl_mem), &q_img));
                CL_CHECK(clSetKernelArg(ks, 1, sizeof(cl_mem), &extra0_q4_0->d));
                CL_CHECK(clSetKernelArg(ks, 2, sizeof(cl_mem), &b_img));
                CL_CHECK(clSetKernelArg(ks, 3, sizeof(cl_mem), &partial));
                CL_CHECK(clSetKernelArg(ks, 4, sizeof(cl_int), &ne00));
                CL_CHECK(clSetKernelArg(ks, 5, sizeof(cl_int), &ne01));
                CL_CHECK(clSetKernelArg(ks, 6, sizeof(cl_int), &ne1));
                size_t lsk[3] = {64, (size_t)nsg, 1};
                size_t gsk[3] = {(size_t)base_wg * 64, (size_t)(nsg * ksplit), 1};
                backend_ctx->enqueue_ndrange_kernel(ks, 3, gsk, lsk, dst);

                cl_int n_out_i = (cl_int)n_out;
                cl_kernel kr = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
                CL_CHECK(clSetKernelArg(kr, 0, sizeof(cl_mem),   &partial));
                CL_CHECK(clSetKernelArg(kr, 1, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kr, 2, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kr, 3, sizeof(cl_int),   &n_out_i));
                CL_CHECK(clSetKernelArg(kr, 4, sizeof(cl_int),   &ksplit));
                size_t lr[3] = {64, 1, 1};
                size_t gr[3] = {(size_t)CEIL_DIV(n_out, 64) * 64, 1, 1};
                backend_ctx->enqueue_ndrange_kernel(kr, 3, gr, lr, dst);

                CL_CHECK(clReleaseMemObject(q_img));
                CL_CHECK(clReleaseMemObject(b_sub_buf));
                CL_CHECK(clReleaseMemObject(b_img));
                return;
            }
        }

        // 4-output-per-WI o4 variant for the long-vocab lm_head/embed GEMV
        // (ne01 = vocab, e.g. 256K on Gemma). Shares one activation read across
        // 4 output rows. Decode only, default on; opt-out GGML_OPENCL_Q4_0_O4=0.
        static const bool q4_0_o4_env = []{
            const char * e = std::getenv("GGML_OPENCL_Q4_0_O4");
            return !e || e[0] == '\0' || e[0] != '0';
        }();
        if (ne1 == 1 && !use_q40_mc3 && !use_o8 && q4_0_o4_env &&
            backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_o4 != nullptr &&
            (ne01 % 4 == 0) && (ne01 >= 32768)) {
            cl_kernel k_o4 = backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_o4;
            CL_CHECK(clSetKernelArg(k_o4, 0, sizeof(cl_mem),   &q_img));
            CL_CHECK(clSetKernelArg(k_o4, 1, sizeof(cl_mem),   &extra0_q4_0->d));
            CL_CHECK(clSetKernelArg(k_o4, 2, sizeof(cl_mem),   &b_img));
            CL_CHECK(clSetKernelArg(k_o4, 3, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(k_o4, 4, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(k_o4, 5, sizeof(cl_int),   &K));
            CL_CHECK(clSetKernelArg(k_o4, 6, sizeof(cl_int),   &M));
            // N_SIMDGROUP is 4 in the o4 kernel
            size_t o4_local_work_size[3]  = { 64, 4, 1 };
            size_t o4_global_work_size[3] = { (size_t)CEIL_DIV(ne01 / 4, 64) * 64, 4, 1 };
            backend_ctx->enqueue_ndrange_kernel(k_o4, 3, o4_global_work_size, o4_local_work_size, dst);

            CL_CHECK(clReleaseMemObject(q_img));
            CL_CHECK(clReleaseMemObject(b_sub_buf));
            CL_CHECK(clReleaseMemObject(b_img));
            return;
        }

        if (use_o8 || use_o4_dp4a) {
            kernel = use_o8 ? backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_o8
                            : backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_o4_dp4a;
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &q_img));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q4_0->d));
            CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &b_img));
            CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel, 5, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel, 6, sizeof(int),      &ne01));
        } else if (use_q40_mc3) {
            kernel = backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_mc3;
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &q_img));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q4_0->d));
            CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &b_img));
            CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel, 5, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel, 6, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel, 7, sizeof(int),      &ne1));
        } else {
            kernel = backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32;
            if (M == 4096 && K == 4096) {
                kernel = backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_4096_1_4096;
            } else if (M == 4096 && K == 11008) {
                kernel = backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_4096_1_11008;
            } else if (M == 11008 && K == 4096) {
                kernel = backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_11008_1_4096;
            } else if (M == 32000 && K == 4096) {
                kernel = backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_32000_1_4096;
            }

            int r2 = 1;
            int r3 = 1;

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &q_img));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q4_0->d));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &b_img));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne10));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne0));
            CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne1));
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &r3));
        }

        // Small-M mc3 verify is occupancy/latency-bound (too few WGs, e.g. M=2560 ->
        // ~20 WGs at ~17 GB/s vs ffn ~68 GB/s). Use 8 subgroups (512-WI WGs, half the
        // per-lane K-walk) for small M. Layout stride is fixed (4 uints/block), so only
        // the K-split count changes; the mc3 kernel reads it via get_local_size(1). The
        // ne1==1 base kernel hardcodes N_SIMDGROUP=4, so it always stays at 4.
        // Widen the K-split when the launch cannot fill the device. The workgroup
        // count here is CEIL_DIV(ne01/2, 64) and does NOT depend on the K-split, so
        // when it falls short of the device we buy parallelism inside each workgroup
        // instead. Scale off CL_DEVICE_MAX_COMPUTE_UNITS rather than a hardcoded M:
        // the old `ne01 < 4096` threshold was tuned on a 16-CU part and said nothing
        // about any other. (On 16 CUs this reproduces it: ne01=2816 -> 22 WGs < 32.)
        // ❌ A CU-scaled form of this threshold was tried and MEASURED WORSE -- do not
        // "generalise" the constant again without re-measuring.
        //
        // On the 16-CU part this was tuned on, `ne01 < 4096` is exactly
        // `wgs < 2*compute_units`, so replacing it with the CU-relative form looks
        // like a strict generalisation. It is not: on the 12-CU Adreno 840 the 12B's
        // projections are ne01 ~= 3840 -> 30 workgroups, so the CU form picks nsg=4
        // where the constant picks nsg=8 -- and nsg=8 measures **+9.5%** there
        // (auto 12.91/13.37/12.48 vs pinned 14.12/14.18/14.16, arms disjoint, 3 reps).
        // The reasoning behind the CU form ("if the launch cannot fill the device,
        // buy parallelism inside the workgroup") predicts the wrong direction: nsg
        // sets work PER workgroup, and workgroup count is not what it trades against.
        // GGML_OPENCL_Q40_MC3_NSG pins the value for A/B if this is revisited.
        static const int mc3_nsg_force = []{
            const char * e = std::getenv("GGML_OPENCL_Q40_MC3_NSG");
            return e ? atoi(e) : 0;
        }();
        int mc3_nsg = mc3_nsg_force > 0 ? mc3_nsg_force
                                        : ((use_q40_mc3 && ne01 < 4096) ? 8 : 4);
        // Clamp the K-split (get_local_size(1)) so 64*mc3_nsg fits the per-kernel
        // WG cap. On Adreno X1-85 the q4_0 mc3 kernel's CL_KERNEL_WORK_GROUP_SIZE
        // is < 512, so the 8-subgroup small-M path returns CL_INVALID_WORK_GROUP_SIZE.
        // X2-90 keeps nsg=8; X1-85 drops to 4. The kernel reads the split count via
        // get_local_size(1), so clamping is safe.
        if (use_q40_mc3) {
            size_t kwg = backend_ctx->max_workgroup_size;
            clGetKernelWorkGroupInfo(kernel, backend_ctx->device, CL_KERNEL_WORK_GROUP_SIZE,
                                     sizeof(kwg), &kwg, NULL);
            while (mc3_nsg > 1 && (size_t)(64 * mc3_nsg) > kwg) mc3_nsg /= 2;
        }
        const int    n_out = use_o8 ? 8 : use_o4_dp4a ? 4 : 2;
        const size_t nsg   = use_o8 || use_o4_dp4a ? 8 : (size_t)mc3_nsg;
        size_t local_work_size[3] = {64, nsg, 1};
        size_t global_work_size[3] = {(size_t)CEIL_DIV(ne01/n_out, 64)*64, nsg, 1};

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(q_img));
        CL_CHECK(clReleaseMemObject(b_sub_buf));
        CL_CHECK(clReleaseMemObject(b_img));
    } else {
        // dp4a (int8) dense prefill GEMM: quant activations to q8_1, then the int8
        // dp4a inner-loop GEMM, in place of the transpose + f16 half-dot kernel.
        // q4_0 = d*(q-8); mirrors the IQ4_NL/q8_0 dense dp4a paths (+ the sum term).
        // OPT-IN / DEFAULT OFF: validated correct, but NEUTRAL-to-slightly-negative
        // on X2E (qwen2-7B-Q4_0 pp256/1024/4096: +0.8% / -1.5% / -1.3%). q4_0's
        // dequant ((q-8)*scale) is already trivial so the f16 GEMM is weight-BW-bound
        // and the int8 ALU win has nothing to beat -- same as q5_0 dense (cf. IQ4_NL
        // +20%, whose codebook dequant is expensive). Kept for A/B; force on with
        // GGML_OPENCL_Q4_0_DENSE_DP4A=1. Needs N>8, K%32==0, M%64==0.
        // Was hard-coded off: against the scalar-staging kernel the dp4a path won the
        // verify band but LOST 3.9% at prefill, so it was not worth defaulting on. The
        // uint4 staging tile below removes that loss. Qwen3.8-27B-Q4_0 on Adreno X2-90,
        // bracketed, controls agreeing to 0.14%:
        //     pp16   28.05 -> 31.56 (dp4a) -> 34.35 (+ uint4 tile) -> 35.46 (+ texture)
        //     pp512  96.00 -> 92.28 (dp4a) -> 105.57            -> 110.43
        // i.e. +26.4% and +15.0% against the previous default. Now follows the same
        // per-device gate as the q4_K / q6_K / q8_0 dense dp4a paths.
        // q4_0 cok+dp4a for the narrow band (ne1 = 2..4), third of the family.
        //
        // Same sizing and the same two declines as the q4_K and q6_K twins: A7X and older
        // (E031.41) and the 850's E17 compiler both miscompile this kernel family, and the
        // 850 is classed A8X so the capability-level test alone does not catch it.
        //
        // q4_0 is the simplest of the three: (q - 8) * d with one scale per 32-K block and
        // no min, so no sum_act correction and a single dot flush per block.

        if (ggml_cl_cok_dp4a_narrow_on(backend_ctx, ne1, ne01, ne00, backend_ctx->q40_cok_dp4a_rows)
            && ggml_cl_cok_have_q40(backend_ctx)
            && ((ne1 <= 2) ? backend_ctx->mul_mat.kernel_gemm_cok_q4_0_q8_1_dp4a_c2
                           : backend_ctx->mul_mat.kernel_gemm_cok_q4_0_q8_1_dp4a) != nullptr) {
            const int N40 = (int)ne1, K40 = (int)ne00;
            const int w40 = (N40 <= 2) ? 2 : 4;

            cl_mem a_sub40 = nullptr;
            region.origin = offset1;
            region.size   = (size_t)K40 * N40 * sizeof(float);
            CL_CHECK((a_sub40 = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            // Allocated at the KERNEL's width so no column index is clamped -- clamping made
            // several lanes load the same address and cost 20% at one width.
            const size_t nb40  = (size_t)w40 * (K40 / 32);
            const size_t qa40  = (size_t)w40 * K40 * sizeof(cl_char);
            const size_t was40 = backend_ctx->prealloc_moe_qa.size;
            const size_t wasd40 = backend_ctx->prealloc_moe_da.size;
            backend_ctx->prealloc_moe_qa.allocate(context, qa40);
            backend_ctx->prealloc_moe_da.allocate(context, nb40 * sizeof(cl_half));
            backend_ctx->prealloc_moe_sa.allocate(context, nb40 * sizeof(cl_half));
            if (backend_ctx->prealloc_moe_qa.size != was40) {
                const cl_char z8 = 0;
                CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, backend_ctx->prealloc_moe_qa.buffer,
                                             &z8, sizeof(z8), 0, backend_ctx->prealloc_moe_qa.size, 0, NULL, NULL));
            }
            if (backend_ctx->prealloc_moe_da.size != wasd40) {
                const cl_half z16 = 0;
                CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, backend_ctx->prealloc_moe_da.buffer,
                                             &z16, sizeof(z16), 0, backend_ctx->prealloc_moe_da.size, 0, NULL, NULL));
                CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, backend_ctx->prealloc_moe_sa.buffer,
                                             &z16, sizeof(z16), 0, backend_ctx->prealloc_moe_sa.size, 0, NULL, NULL));
            }

            cl_int tbq40 = (cl_int)((size_t)N40 * (K40 / 32));
            cl_kernel qk40 = backend_ctx->mul_mat.kernel_quant_a_q8_1;
            CL_CHECK(clSetKernelArg(qk40, 0, sizeof(cl_mem), &a_sub40));
            CL_CHECK(clSetKernelArg(qk40, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(qk40, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(qk40, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(qk40, 4, sizeof(cl_int), &tbq40));
            size_t q40_local[1]  = { 64 };
            size_t q40_global[1] = { (size_t)((((size_t)tbq40 + 63) / 64) * 64) };
            backend_ctx->enqueue_ndrange_kernel(qk40, 1, q40_global, q40_local, dst);

            cl_kernel ck40 = (N40 <= 2) ? backend_ctx->mul_mat.kernel_gemm_cok_q4_0_q8_1_dp4a_c2
                                        : backend_ctx->mul_mat.kernel_gemm_cok_q4_0_q8_1_dp4a;
            const cl_int clamp40 = w40;
            CL_CHECK(clSetKernelArg(ck40, 0, sizeof(cl_mem),   &extra0_q4_0->q));
            CL_CHECK(clSetKernelArg(ck40, 1, sizeof(cl_mem),   &extra0_q4_0->d));
            CL_CHECK(clSetKernelArg(ck40, 2, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(ck40, 3, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(ck40, 4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(ck40, 5, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(ck40, 6, sizeof(cl_int),   &ne01));
            CL_CHECK(clSetKernelArg(ck40, 7, sizeof(cl_int),   &clamp40));
            CL_CHECK(clSetKernelArg(ck40, 8, sizeof(cl_int),   &ne00));
            CL_CHECK(clSetKernelArg(ck40, 9, sizeof(cl_int),   &ne1));

            const size_t nsg40d = (size_t)((N40 <= 2) ? backend_ctx->q40_cok_dp4a_nsg_c2
                                                      : backend_ctx->q40_cok_dp4a_nsg);
            size_t c40_local[3]  = { 64, nsg40d, 1 };
            size_t c40_global[3] = { (size_t)(ne01 / backend_ctx->q40_cok_dp4a_rows), nsg40d, 1 };
            backend_ctx->enqueue_ndrange_kernel(ck40, 3, c40_global, c40_local, dst);

            CL_CHECK(clReleaseMemObject(a_sub40));
            return;
        }

        // q4_0 eight-column cok+dp4a for ne1 = 5..8, the DFlash2 verify width. Replaces the
        // f16 r4 cok (+splitk) kernel below on this band (GGML_OPENCL_Q40_COK8_DP4A=0 restores it).
        // Same in-workgroup + across-workgroup K-split geometry as that kernel, so it reuses
        // ggml_opencl_cok_ksplit and the splitk reduce; the activation goes through its own
        // even/odd q8_1 quant instead of the f16 transpose + image.
        if (ggml_cl_cok8_dp4a_on(backend_ctx, ne1, ne01, ne00, backend_ctx->q40_cok8_rows)
            && ggml_cl_cok_have_q40_cok8(backend_ctx)) {
            const int K8 = (int)ne00, kb8 = K8 / 32;
            const int rows8 = backend_ctx->q40_cok8_rows;
            const int nsg8  = backend_ctx->q40_cok8_nsg;

            cl_mem a_sub8 = nullptr;
            region.origin = offset1;
            region.size   = (size_t)K8 * ne1 * sizeof(float);
            CL_CHECK((a_sub8 = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            // Allocated at the kernel's width of 8 columns; the surplus columns compute on
            // whatever the buffer holds and are dropped at the store.
            backend_ctx->prealloc_moe_qa.allocate(context, (size_t)8 * K8 * sizeof(cl_char));
            backend_ctx->prealloc_moe_da.allocate(context, (size_t)8 * kb8 * sizeof(cl_half));

            // The kernel reads its wave-uniform operands (activations, block scales) through
            // the texture path; keep one RGBA32UI view over each buffer and rebuild it only
            // when allocate() replaced the buffer.
            ggml_cl_cok8_view(context, backend_ctx->prealloc_moe_qa, backend_ctx->q40_cok8_qa_img, backend_ctx->q40_cok8_qa_img_buf);
            ggml_cl_cok8_view(context, backend_ctx->prealloc_moe_da, backend_ctx->q40_cok8_da_img, backend_ctx->q40_cok8_da_img_buf);

            const cl_int tbq8 = (cl_int)(ne1 * kb8);
            const cl_int kb8_arg = (cl_int)kb8;
            cl_kernel qk8 = backend_ctx->mul_mat.kernel_quant_a_q8_1_eo;
            CL_CHECK(clSetKernelArg(qk8, 0, sizeof(cl_mem), &a_sub8));
            CL_CHECK(clSetKernelArg(qk8, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(qk8, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(qk8, 3, sizeof(cl_int), &tbq8));
            CL_CHECK(clSetKernelArg(qk8, 4, sizeof(cl_int), &kb8_arg));
            size_t q8_local[1]  = { 64 };
            size_t q8_global[1] = { (size_t)((((size_t)tbq8 + 63) / 64) * 64) };
            backend_ctx->enqueue_ndrange_kernel(qk8, 1, q8_global, q8_local, dst);

            const int base_wg8 = (int)(ne01 / (64 * rows8));
            static const bool cok8_splitk_on = []{
                const char * e = getenv("GGML_OPENCL_Q40_COK_SPLITK"); return !(e && atoi(e) == 0);
            }();
            const int ksplit8 = cok8_splitk_on ? ggml_opencl_cok_ksplit(backend_ctx, base_wg8, kb8) : 1;

            if (getenv("GGML_OPENCL_Q40_COK_PROBE")) {
                static int n_cok8_probe = 0;
                if (n_cok8_probe < 24) {
                    n_cok8_probe++;
                    fprintf(stderr, "[Q40-COK-PROBE] M=%d N=%d K=%d -> q40_cok8_dp4a (rows=%d nsg=%d ksplit=%d)\n",
                            (int)ne01, (int)ne1, (int)ne00, rows8, nsg8, ksplit8);
                    fflush(stderr);
                }
            }

            cl_mem   out8   = extrad->data_device;
            cl_ulong outoff = offsetd;
            if (ksplit8 > 1) {
                backend_ctx->prealloc_splitk_partial.allocate(
                    context, (size_t)ksplit8 * (size_t)ne01 * (size_t)ne1 * sizeof(float));
                out8   = backend_ctx->prealloc_splitk_partial.buffer;
                outoff = 0;
            }

            const cl_int ksplit8_arg = ksplit8;
            cl_kernel ck8 = backend_ctx->mul_mat.kernel_gemm_cok8_q4_0_q8_1_dp4a;
            CL_CHECK(clSetKernelArg(ck8, 0, sizeof(cl_mem),   &extra0_q4_0->q));
            CL_CHECK(clSetKernelArg(ck8, 1, sizeof(cl_mem),   &extra0_q4_0->d));
            CL_CHECK(clSetKernelArg(ck8, 2, sizeof(cl_mem),   &backend_ctx->q40_cok8_qa_img));
            CL_CHECK(clSetKernelArg(ck8, 3, sizeof(cl_mem),   &backend_ctx->q40_cok8_da_img));
            CL_CHECK(clSetKernelArg(ck8, 4, sizeof(cl_mem),   &out8));
            CL_CHECK(clSetKernelArg(ck8, 5, sizeof(cl_ulong), &outoff));
            CL_CHECK(clSetKernelArg(ck8, 6, sizeof(cl_int),   &ne01));
            CL_CHECK(clSetKernelArg(ck8, 7, sizeof(cl_int),   &ne00));
            CL_CHECK(clSetKernelArg(ck8, 8, sizeof(cl_int),   &ne1));
            CL_CHECK(clSetKernelArg(ck8, 9, sizeof(cl_int),   &ksplit8_arg));

            size_t c8_local[3]  = { 64, (size_t)nsg8, 1 };
            size_t c8_global[3] = { (size_t)(ne01 / rows8), (size_t)(nsg8 * ksplit8), 1 };
            backend_ctx->enqueue_ndrange_kernel(ck8, 3, c8_global, c8_local, dst);

            if (ksplit8 > 1) {
                const cl_int rows_r = (cl_int)(ne01 * ne1);
                cl_kernel kr = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
                CL_CHECK(clSetKernelArg(kr, 0, sizeof(cl_mem),   &out8));
                CL_CHECK(clSetKernelArg(kr, 1, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kr, 2, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kr, 3, sizeof(cl_int),   &rows_r));
                CL_CHECK(clSetKernelArg(kr, 4, sizeof(cl_int),   &ksplit8_arg));
                size_t lr[3] = {64, 1, 1};
                size_t gr[3] = {(size_t)CEIL_DIV(rows_r, 64) * 64, 1, 1};
                backend_ctx->enqueue_ndrange_kernel(kr, 3, gr, lr, dst);
            }

            CL_CHECK(clReleaseMemObject(a_sub8));
            return;
        }

        // On E17 (Adreno 850), with its local tiles padded (GEMM_LM_PAD), take the dp4a GEMM at
        // every width. It used to start at M >= 2048, which left narrower outputs on the f16 GEMM
        // below; its half-precision activations cost gemma-4-E2B-Q4_0 ~2% perplexity (ffn_down,
        // M = 1536: 125.0 vs 122.8 here, CPU 122.6), and dp4a now measures equal or faster there
        // (pp512 gemma-4-E2B 722 -> 771, Llama-3.2-1B 1438 -> 1452, Qwen3-4B 479 -> 481).
        static const char * q4_0_dense_dp4a_env = getenv("GGML_OPENCL_Q4_0_DENSE_DP4A");
        bool q4_0_dense_dp4a_on = q4_0_dense_dp4a_env
            ? (atoi(q4_0_dense_dp4a_env) != 0)
            : (adreno_dense_dp4a_default_on(backend_ctx) || adreno_art_compiler_quirks(backend_ctx));
        // dot prod has to be available
        q4_0_dense_dp4a_on = backend_ctx->has_integer_dot_product && q4_0_dense_dp4a_on;

        // Ragged M: every variant guards rows past m (row_valid) and the texture half-select
        // needs an even m, so the last 64-row tile runs partly idle. qwen4exp's 260-row
        // hc_*_down_inject took the f16 GEMM plus an activation transpose here.
        if (q4_0_dense_dp4a_on && backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a
                && N > 8 && (K % 32 == 0) && (M % 2 == 0)) {
            cl_mem a_sub = nullptr;
            region.origin = offset1;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((a_sub = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            const size_t n_blocks = (size_t)N * (K / 32);
            backend_ctx->prealloc_moe_qa.allocate(context, (size_t)N * K * sizeof(cl_char));
            backend_ctx->prealloc_moe_da.allocate(context, n_blocks * sizeof(cl_half));
            backend_ctx->prealloc_moe_sa.allocate(context, n_blocks * sizeof(cl_half));

            cl_int tb = (cl_int)n_blocks;
            cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
            CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &a_sub));
            CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
            size_t q_local[1]  = { 64 };
            size_t q_global[1] = { (size_t)(((n_blocks + 63) / 64) * 64) };
            backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

            const bool use_narrow = (backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a_narrow != nullptr)
                                 && (N <= backend_ctx->q40_dp4a_narrow_max);

            // Read the weight plane through a texture, as q4_K does. Opt-in while it is
            // measured; needs an even m for the constant-parity half-select and the texel
            // count must fit the device image-buffer cap.
            // DEFAULT ON alongside the uint4 staging tile: +3.2% pp16 / +4.6% pp512 on
            // Qwen3.8-27B-Q4_0, measured on top of it. Opting out of the tile restores
            // the old opt-in behaviour, so the pair stays A/B-able as a pair.
            static const char * q40_alds4_env0 = getenv("GGML_OPENCL_Q4_0_DP4A_ALDS4");
            const bool q40_alds4_default_on = (q40_alds4_env0 == nullptr)
                                           || (atoi(q40_alds4_env0) != 0);
            static const char * q40_wimg_env = getenv("GGML_OPENCL_Q4_0_DENSE_DP4A_WIMG");
            const bool q40_wimg_on = q40_wimg_env ? (atoi(q40_wimg_env) != 0)
                                                  : q40_alds4_default_on;
            cl_kernel wk = use_narrow ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a_narrow_wimg
                                      : backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a_wimg;
            const size_t q40_tex = (size_t)M * (size_t)K / 8;   // uint32 texels = bytes/4
            bool use_wimg = q40_wimg_on && (wk != nullptr) && (M % 2 == 0)
                         && q40_tex > 0 && q40_tex <= backend_ctx->image_max_buffer_size;

            cl_mem q40_img = nullptr;
            if (use_wimg) {
                img_fmt = { CL_R, CL_UNSIGNED_INT32 };
                memset(&img_desc, 0, sizeof(img_desc));
                img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
                img_desc.image_width = q40_tex;
                img_desc.buffer      = extra0_q4_0->q;
                q40_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err);
                if (err != CL_SUCCESS || q40_img == nullptr) { q40_img = nullptr; use_wimg = false; }
            }

            cl_kernel dk = use_wimg   ? wk
                         : use_narrow ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a_narrow
                                      : backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a;
            // uint4 staging tile (see the kernel header). DEFAULT ON; opt out with
            // GGML_OPENCL_Q4_0_DP4A_ALDS4=0.
            const bool q40_alds4_on = q40_alds4_default_on;
            cl_kernel q40_alds4_k = use_wimg
                ? (use_narrow ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a_narrow_wimg_alds4
                              : backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a_wimg_alds4)
                : (use_narrow ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a_narrow_alds4
                              : backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a_alds4);
            if (q40_alds4_on && q40_alds4_k != nullptr) { dk = q40_alds4_k; }
            if (getenv("GGML_OPENCL_DP4A_ROUTE_PROBE")) {
                fprintf(stderr, "[DP4A-ROUTE] q4_0 M=%d N=%d K=%d -> %s%s%s\n", M, N, K,
                        use_narrow ? "narrow" : "wide", use_wimg ? "+wimg" : "",
                        (q40_alds4_on && q40_alds4_k != nullptr) ? "+alds4" : "");
                fflush(stderr);
            }
            int ai = 0;
            if (use_wimg) {
                CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem), &q40_img));
            } else {
                CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem), &extra0_q4_0->q));
            }
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_q4_0->d));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &M));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &N));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &K));
            // Must match the compile-time TILESIZE_N of the kernel picked above.
            const int q40_ts = use_narrow ? backend_ctx->q40_dp4a_ts_narrow : 32;
            size_t d_local[3]  = { 64, 1, 1 };
            size_t d_global[3] = { 64, (size_t)CEIL_DIV(M, 64), (size_t)CEIL_DIV(N, q40_ts) };
            backend_ctx->enqueue_ndrange_kernel(dk, 3, d_global, d_local, dst);

            if (q40_img != nullptr) {
                CL_CHECK(clReleaseMemObject(q40_img));
            }
            CL_CHECK(clReleaseMemObject(a_sub));
            return;
        }

        // 2..8 columns that no narrow kernel takes: the cooperative-K GEMMs need
        // ne01 % 64 == 0 and the mc3 GEMV is off where it miscompiles (the 850), so a
        // 260-row qwen4exp hc_*_down_inject at the MTP verify width fell to the prefill
        // GEMM below with a single workgroup column: 1.09 ms per call on the 850 against
        // ~20 us for one single-column GEMV. Run that GEMV once per column instead.
        // GGML_OPENCL_Q40_SMALLN_GEMV=0 opts out; =N sets the widest batch it serves.
        static const int q40_smalln = ggml_cl_env_int("GGML_OPENCL_Q40_SMALLN_GEMV", 8);
        static const char * q40_cok_env_s = getenv("GGML_OPENCL_Q40_GEMM_COK");
        const bool q40_cok_takes_it = ((q40_cok_env_s == nullptr) || (atoi(q40_cok_env_s) != 0))
                                   && (ne01 % 64 == 0) && (ne00 % 32 == 0);
        if (ne1 >= 2 && ne1 <= q40_smalln && !q40_cok_takes_it &&
            src1->ne[2] == 1 && src1->ne[3] == 1 && dst->ne[2] == 1 && dst->ne[3] == 1 &&
            src1->nb[1] == (size_t) K * sizeof(float) && dst->nb[1] == (size_t) M * sizeof(float) &&
            ((size_t) K * sizeof(float)) % backend_ctx->alignment == 0 && offset1 % backend_ctx->alignment == 0) {
            for (int c = 0; c < ne1; ++c) {
                ggml_tensor src1_c = *src1;
                ggml_tensor dst_c  = *dst;
                src1_c.ne[1] = 1;
                dst_c.ne[1]  = 1;
                src1_c.view_offs += (size_t) c * src1->nb[1];
                dst_c.view_offs  += (size_t) c * dst->nb[1];
                ggml_cl_mul_mat_q4_0_f32_adreno(backend, src0, &src1_c, &dst_c);
            }
            return;
        }

        cl_mem b_sub_buf = nullptr;
        cl_mem b_sub_buf_trans = nullptr;
        cl_mem b_img = nullptr;
        cl_mem b_img_trans = nullptr;

        // subbuffer for activations
        region.origin = offset1;
        region.size = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for activations
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // pad N to multiple of 8
        int extra_elements = N % 8;
        int padding = 0;
        if (extra_elements > 0){
            padding = 8 - extra_elements;
        }

        // subbuffer for transposed activations
        region.origin = 0;
        region.size = K * (N + padding) * sizeof(float)/2;
        backend_ctx->prealloc_act_trans.allocate(context, region.size);
        CL_CHECK((b_sub_buf_trans = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for transposed activations
        img_fmt = {CL_RGBA, CL_HALF_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * (N + padding) / 4;
        img_desc.buffer = b_sub_buf_trans;
        CL_CHECK((b_img_trans = clCreateImage(context, 0, &img_fmt, &img_desc, NULL, &err), err));

        // transpose activations
        int height_B = N/4;
        if (height_B == 0) {
            height_B = 1;
        }
        int width_B = K/4;
        int padded_height_B = (N + padding)/4;

        kernel = backend_ctx->mul_mat.kernel_transpose_32_16;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &b_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int),    &height_B));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int),    &width_B));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int),    &padded_height_B));

        size_t local_work_size_t[2] = { 1, 16 };
        size_t global_work_size_t[2] = { (size_t)width_B, (size_t)padded_height_B };
        if (ne0 == 4096 && ne1 == 128 && ne10 == 4096) {
            local_work_size_t[0]=4;
            local_work_size_t[1]=8;
        } else if (ne0 == 11008 && ne1 == 128 && ne10 == 4096) {
            local_work_size_t[0]=2;
            local_work_size_t[1]=8;
        } else if(ne0 == 4096 && ne1 == 128 && ne10 == 11008) {
            local_work_size_t[0]=1;
            local_work_size_t[1]=8;
        } else if(ne0 == 32000 && ne1 == 128 && ne10 == 4096) {
            local_work_size_t[0]=2;
            local_work_size_t[1]=8;
        }
        backend_ctx->enqueue_ndrange_kernel(kernel, 2, global_work_size_t, local_work_size_t, dst);

        // gemm
        // Cooperative-K (intra-WG K-split + reduction) for the small-batch
        // (n_q in [2..8]) path — the q4_0 twin of the q4_K _cok gate above.
        // DEFAULT ON, opt out with GGML_OPENCL_Q40_GEMM_COK=0 -- same as the q4_K
        // twin. Without it q4_0 has NO kernel at all for n_q 5..8: mc3 covers 2..4
        // and the dense dp4a needs N > 8, so the band fell through to the prefill
        // GEMM. Measured on X2-90, test-backend-ops perf, m=4096 k=14336, GB/s of
        // weight traffic: n=5 16.1 -> 56.4 and n=8 16.1 -> 55.7, a 3.5x cliff, and
        // q4_0 goes from 70% BEHIND q4_K to 5% ahead. It matches the old note that
        // q4_0's verify-batch cost was flat in k (V=5.78 at k=2/4/8) while q4_K sat
        // at ~2.7 -- that flatness WAS this hole.
        // Requires ne01 % 64 == 0 (one row per lane, 64 lanes/WG) and ne00 % 32 == 0.
        static const char * q40_cok_env = getenv("GGML_OPENCL_Q40_GEMM_COK");
        static const bool   q40_gemm_cok = (q40_cok_env == nullptr) || (atoi(q40_cok_env) != 0);
        const bool use_q40_cok = q40_gemm_cok && (ne1 <= 8) && (ne01 % 64 == 0) && (ne00 % 32 == 0);

        // 4 output rows per lane, the change that took the q4_K cooperative-K kernel
        // +32.9%: the 1-row kernel loads 2 bytes per lane where the GEMV loads 16, so
        // it is issue bound. Four adjacent rows vector-load as one 8-byte read and
        // share the activation vector.
        // DEFAULT ON; opt out with GGML_OPENCL_Q40_GEMM_COK_R4=0. Adreno X2-90,
        // m=4096 k=14336: ne1=5 587 -> 356 us, ne1=8 598 -> 357 us, both 1.66x,
        // control arms within 1.2%. test-backend-ops MUL_MAT: 63 q4_0 pass, 0 fail.
        static const char * q40_cok_r4_env = getenv("GGML_OPENCL_Q40_GEMM_COK_R4");
        const bool use_q40_cok_r4 = use_q40_cok
                                 && ((q40_cok_r4_env == nullptr) || (atoi(q40_cok_r4_env) != 0))
                                 && backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_cok_r4 != nullptr;

        // Spread the cooperative-K split ACROSS workgroups when the row axis alone cannot
        // fill the device. The r4 kernel launches exactly ne01/256 workgroups whatever COK_NSG
        // is -- its split lives INSIDE a workgroup -- so a low-M shape runs a short tail on an
        // idle device. The same FFN weight in both orientations, X2-90 (16 CUs), us/run:
        //
        //     n                    2       4       5       8
        //     M=5120  K=17408   624.1   839.2   841.3   848.3   (20 workgroups)
        //     M=17408 K=5120    486.1   661.5   664.5   675.0   (68 workgroups)
        //
        // Identical element counts and identical weight traffic; the 1.27x is 20 workgroups
        // being 1.25 waves on 16 CUs. Same lever as the mc3 GEMV's split: more workgroups, not
        // wider ones.
        //
        // ksplit comes from ggml_opencl_cok_ksplit(); see it for the measurements.
        // DEFAULT ON; GGML_OPENCL_Q40_COK_SPLITK=0 opts out, ..._K pins ksplit.
        static const int q40_cok_splitk_env = []{
            const char * e = getenv("GGML_OPENCL_Q40_COK_SPLITK"); return e ? atoi(e) : -1;
        }();
        const int cok_base_wg = (int)(ne01 / 256);
        int cok_ksplit = 1;
        if (use_q40_cok_r4 && q40_cok_splitk_env != 0 && cok_base_wg > 0 &&
            backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_cok_r4_splitk != nullptr) {
            cok_ksplit = ggml_opencl_cok_ksplit(backend_ctx, cok_base_wg, (int)(ne00 / 32));
        }
        const bool use_q40_cok_splitk = (cok_ksplit > 1);

        // Which small-batch kernel this q4_0 shape actually gets, and at what K-split.
        // Its q4_K twin caught an A/B that had never dispatched the kernel under test, and
        // several results on this file have been vacuous for exactly that reason -- so the
        // probe has to name the arm AND the launch geometry, including the splitk arm.
        if (getenv("GGML_OPENCL_Q40_COK_PROBE")) {
            static int n_q40_probe = 0;
            if (n_q40_probe < 24) {
                n_q40_probe++;
                fprintf(stderr, "[Q40-COK-PROBE] M=%d N=%d K=%d -> %s (nsg=%d ksplit=%d)\n",
                        (int)ne01, (int)ne1, (int)ne00,
                        use_q40_cok_splitk ? "q40_cok_r4_splitk"
                        : use_q40_cok_r4   ? "q40_cok_r4"
                        : use_q40_cok      ? "q40_cok" : "other",
                        backend_ctx->q40_cok_nsg_eff, cok_ksplit);
                fflush(stderr);
            }
        }

        kernel = use_q40_cok_splitk ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_cok_r4_splitk
               : use_q40_cok_r4     ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_cok_r4
               : use_q40_cok        ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_cok
                                    : backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32;
        int padded_N = N + padding;

        cl_mem cok_partial = nullptr;
        if (use_q40_cok_splitk) {
            backend_ctx->prealloc_splitk_partial.allocate(
                backend_ctx->context, (size_t)cok_ksplit * (size_t)ne01 * (size_t)ne1 * sizeof(float));
            cok_partial = backend_ctx->prealloc_splitk_partial.buffer;
        }

        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extra0_q4_0->q));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q4_0->d));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &b_img_trans));
        // the parent buffer and an offset, not a sub-buffer: the A6x drops some stores to a dst sub-buffer
        const cl_ulong gemm_offd = use_q40_cok_splitk ? 0 : offsetd;
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   use_q40_cok_splitk ? &cok_partial : &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_ulong), &gemm_offd));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_int),   &ne01));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_int),   &padded_N));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_int),   &ne1));
        if (use_q40_cok_splitk) {
            CL_CHECK(clSetKernelArg(kernel, 9, sizeof(cl_int), &cok_ksplit));
        }

        size_t global_work_size[3] = {(size_t)CEIL_DIV(ne1, 8), (size_t)CEIL_DIV(ne01, 4), 1};
        size_t local_work_size[3] = {1, 128, 1};
        if (use_q40_cok) {
            // (COK_SG lanes x COK_NSG subgroups): one row per lane, K split
            // across the COK_NSG subgroups.
            // The r4 variant gives each lane 4 rows, so the row axis shrinks 4x.
            // COK_NSG comes from the program, not a literal: the device may have
            // refused 64x8 at build time and been given a narrower workgroup.
            global_work_size[0] = use_q40_cok_r4 ? (size_t)(ne01 / 4) : (size_t)ne01;
            // COK_NSG x K slices. The 8 was the value the program was built with before
            // GGML_OPENCL_Q40_COK_NSG made it configurable; take it from the build so the
            // launch cannot disagree with the compiled K stride.
            global_work_size[1] = (size_t)(backend_ctx->q40_cok_nsg_eff * cok_ksplit);
            global_work_size[2] = 1;
            local_work_size[0]  = 64;             // COK_SG
            local_work_size[1]  = (size_t)backend_ctx->q40_cok_nsg_eff;   // COK_NSG
            local_work_size[2]  = 1;
        } else if (ne0 == 4096 && ne1 == 128 && ne10 == 4096) {
            local_work_size[0] = 1;
            local_work_size[1] = 128;
        } else if (ne0 == 11008 && ne1 == 128 && ne10 == 4096) {
            local_work_size[0] = 2;
            local_work_size[1] = 64;
        } else if (ne0 == 4096 && ne1 == 128 && ne10 == 11008) {
            local_work_size[0] = 2;
            local_work_size[1] = 64;
        } else if (ne0 == 32000 && ne1 == 128 && ne10 == 4096) {
            local_work_size[0] = 2;
            local_work_size[1] = 64;
        }

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        if (use_q40_cok_splitk) {
            // Sum the per-slice partials. The output region is [ne1][ne01] with the same
            // row-contiguous layout the non-split kernel writes, so the GEMV reduce is reused
            // verbatim with ne01 = ne1 * ne01.
            const cl_int rows = (cl_int)(ne01 * ne1);
            cl_kernel kr = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
            CL_CHECK(clSetKernelArg(kr, 0, sizeof(cl_mem),   &cok_partial));
            CL_CHECK(clSetKernelArg(kr, 1, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kr, 2, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kr, 3, sizeof(cl_int),   &rows));
            CL_CHECK(clSetKernelArg(kr, 4, sizeof(cl_int),   &cok_ksplit));
            size_t lr[3] = {64, 1, 1};
            size_t gr[3] = {(size_t)CEIL_DIV(rows, 64) * 64, 1, 1};
            backend_ctx->enqueue_ndrange_kernel(kr, 3, gr, lr, dst);
        }

        CL_CHECK(clReleaseMemObject(b_sub_buf));
        CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
        CL_CHECK(clReleaseMemObject(b_img));
        CL_CHECK(clReleaseMemObject(b_img_trans));
    }
}
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
void ggml_cl_mul_mat_q4_1_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl_q4_1 * extra0_q4_1 = (ggml_tensor_extra_cl_q4_1 *)src0->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int  ne00 = src0->ne[0];
    const int  ne01 = src0->ne[1];

    const int  ne1 = dst->ne[1];

    GGML_ASSERT(ne00 % ggml_blck_size(src0->type) == 0);

    cl_context context = backend_ctx->context;
    cl_kernel kernel;

    cl_int              err;
    cl_image_format     img_fmt;
    cl_image_desc       img_desc;
    cl_buffer_region    region;

    int M = ne01;
    int N = ne1;
    int K = ne00;

    // these row counts are faster without the ray-tracing flag
    const bool coopmat_nort = (M > 4608 && M <= 6144) || (M > 9216 && M <= 12288);
    if (ggml_cl_mul_mat_coopmat(backend_ctx,
            coopmat_nort && backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_1_f32_coopmat_nort
                ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_1_f32_coopmat_nort
                : backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_1_f32_coopmat,
            { extra0_q4_1->q, extra0_q4_1->d, extra0_q4_1->m }, src1, dst, K, M, N)) {
        return;
    }

    // Multi-column verify GEMV for q4_1: route the small-N batch onto the GEMV
    // path instead of the transposed GEMM, which launches a degenerate workgroup
    // count for a narrow output. Reuses the ne1==1 GEMV image setup. Per-layer
    // only (ne01 < 32768).
    //
    // STAYS OPT-IN (GGML_OPENCL_Q41_MC3=1), unlike the q4_0 sibling -- defaulting it
    // on was tried and MEASURED AS A REGRESSION.
    //
    // The workgroup-occupancy scan (llama-shared/tools/wg_scan.py) flagged the q4_1
    // tiled GEMM as the largest remaining under-occupied launch once q4_0's mc3 was
    // on: 5 workgroups, 10.1% of GPU on gemma-4-E4B-it-Q4_0. Routing it here anyway
    // costs -4.2% at p=2 and -3.9% at p=4 (X2-90, 2 reps, arms disjoint, reps within
    // 0.1%). Unlike the q4_0 kernel this one does not read its K-split from
    // get_local_size(1), so it cannot trade workgroup count for intra-group
    // parallelism the way the q4_0 path does -- which is the likely reason.
    //
    // Keep as a worked example: a low workgroup count is a SUSPICION, not a defect.
    static const bool q41_mc3 = (getenv("GGML_OPENCL_Q41_MC3") != nullptr);
    const bool use_q41_mc3 = ggml_cl_mc_gemv_ok(backend_ctx) && q41_mc3 && (ne1 >= 2 && ne1 <= 4) && (ne01 < 32768);

    if (ne1 == 1 || use_q41_mc3) {
        cl_mem q_img = nullptr;
        cl_mem b_sub_buf = nullptr;
        cl_mem b_img = nullptr;

        // image for q
        img_fmt = { CL_R, CL_UNSIGNED_INT32};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = M * K / 2 / 4;
        img_desc.buffer = extra0_q4_1->q;
        CL_CHECK((q_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // subbuffer for activations
        region.origin = offset1;
        region.size = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for activations
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        kernel = use_q41_mc3 ? backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_1_f32_mc3
                             : backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_1_f32;

        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &q_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q4_1->d));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra0_q4_1->m));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &b_img));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &ne01));
        if (use_q41_mc3) {
            CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_int), &ne1));  // n_cols
        }

        // NOTE: unlike the q4_0 sibling, this kernel does NOT read the split
        // count via get_local_size(1) -- its K-split is fixed. Do not scale the
        // second dimension here to chase occupancy; it would silently compute the
        // wrong result. Widening it requires changing the kernel first.
        size_t local_work_size[3] = {64, 4, 1};
        size_t global_work_size[3] = {(size_t)CEIL_DIV(ne01/2, 64)*64, 4, 1};

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(q_img));
        CL_CHECK(clReleaseMemObject(b_sub_buf));
        CL_CHECK(clReleaseMemObject(b_img));
    } else {
        cl_mem b_sub_buf = nullptr;
        cl_mem b_sub_buf_trans = nullptr;
        cl_mem b_img = nullptr;
        cl_mem b_img_trans = nullptr;

        // subbuffer for activations
        region.origin = offset1;
        region.size = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for activations
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // pad N to multiple of 8
        int extra_elements = N % 8;
        int padding = 0;
        if (extra_elements > 0){
            padding = 8 - extra_elements;
        }

        // subbuffer for transposed activations
        region.origin = 0;
        region.size = K * (N + padding) * sizeof(float)/2;
        backend_ctx->prealloc_act_trans.allocate(context, region.size);
        CL_CHECK((b_sub_buf_trans = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for transposed activations
        img_fmt = {CL_RGBA, CL_HALF_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * (N + padding) / 4;
        img_desc.buffer = b_sub_buf_trans;
        CL_CHECK((b_img_trans = clCreateImage(context, 0, &img_fmt, &img_desc, NULL, &err), err));

        // transpose activations
        int height_B = N/4;
        if (height_B == 0) {
            height_B = 1;
        }
        int width_B = K/4;
        int padded_height_B = (N + padding)/4;

        kernel = backend_ctx->mul_mat.kernel_transpose_32_16;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &b_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int),    &height_B));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int),    &width_B));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int),    &padded_height_B));

        size_t local_work_size_t[2] = { 1, 16 };
        size_t global_work_size_t[2] = { (size_t)width_B, (size_t)padded_height_B };
        backend_ctx->enqueue_ndrange_kernel(kernel, 2, global_work_size_t, local_work_size_t, dst);

        // gemm
        // Cooperative-K (intra-WG K-split + reduction) for the small-batch (n_q in [2..8])
        // path -- the q4_1 twin of the q4_0 gate. DEFAULT ON, opt out with
        // GGML_OPENCL_Q41_GEMM_COK=0.
        //
        // Without it q4_1 has NO kernel for that band at all: its mc3 GEMV covers 2..4 but is
        // opt-in and measured as a regression when defaulted on, and the dense dp4a path needs
        // N > 8, so the whole band fell through to the tiled GEMM above. That matters well
        // beyond q4_1-labelled files: llama.cpp promotes some ffn_down tensors to q4_1 inside
        // an otherwise q4_0 quantisation, so a "Q4_0" model carries a handful of them on the
        // slow path. On Qwen3.8-27B-Q4_0 the eight such tensors are 2.8% of the weights and
        // were 8.1% of decode GPU time.
        //
        // Requires ne01 % 64 == 0 (one row per lane, 64 lanes/WG) and ne00 % 32 == 0.
        static const char * q41_cok_env = getenv("GGML_OPENCL_Q41_GEMM_COK");
        static const bool   q41_gemm_cok = (q41_cok_env == nullptr) || (atoi(q41_cok_env) != 0);
        const bool use_q41_cok = q41_gemm_cok && (ne1 <= 8) && (ne01 % 64 == 0) && (ne00 % 32 == 0)
                              && backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_1_f32_cok != nullptr;

        // 4 output rows per lane: the 1-row kernel loads 2 bytes per lane per 4 K-values where
        // a GEMV loads 16, so it is issue bound. Four adjacent rows vector-load as one 8-byte
        // read and share the activation vector.
        // DEFAULT ON; opt out with GGML_OPENCL_Q41_GEMM_COK_R4=0.
        static const char * q41_cok_r4_env = getenv("GGML_OPENCL_Q41_GEMM_COK_R4");
        const bool use_q41_cok_r4 = use_q41_cok
                                 && ((q41_cok_r4_env == nullptr) || (atoi(q41_cok_r4_env) != 0))
                                 && backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_1_f32_cok_r4 != nullptr;

        // Workgroup-level K split, same rule and same reason as the q4_0 twin -- and it matters
        // MORE here, because the tensors a q4_0 quantisation promotes to q4_1 are ffn_down,
        // i.e. exactly the low-M orientation that leaves the tail idle (M=5120 K=17408 is 20
        // workgroups on a 16-CU part). See ggml_opencl_cok_ksplit().
        // DEFAULT ON; GGML_OPENCL_Q41_COK_SPLITK=0 opts out.
        static const int q41_cok_splitk_env = []{
            const char * e = getenv("GGML_OPENCL_Q41_COK_SPLITK"); return e ? atoi(e) : -1;
        }();
        const int q41_base_wg = (int)(ne01 / 256);
        int q41_ksplit = 1;
        if (use_q41_cok_r4 && q41_cok_splitk_env != 0 && q41_base_wg > 0 &&
            backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_1_f32_cok_r4_splitk != nullptr) {
            q41_ksplit = ggml_opencl_cok_ksplit(backend_ctx, q41_base_wg, (int)(ne00 / 32));
        }
        const bool use_q41_cok_splitk = (q41_ksplit > 1);

        kernel = use_q41_cok_splitk ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_1_f32_cok_r4_splitk
               : use_q41_cok_r4     ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_1_f32_cok_r4
               : use_q41_cok        ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_1_f32_cok
                                    : backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_1_f32;
        int padded_N = N + padding;

        cl_mem q41_partial = nullptr;
        const cl_ulong q41_zero = 0;
        if (use_q41_cok_splitk) {
            backend_ctx->prealloc_splitk_partial.allocate(
                backend_ctx->context, (size_t)q41_ksplit * (size_t)ne01 * (size_t)ne1 * sizeof(float));
            q41_partial = backend_ctx->prealloc_splitk_partial.buffer;
        }

        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extra0_q4_1->q));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q4_1->d));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra0_q4_1->m));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   use_q41_cok_splitk ? &q41_partial : &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_ulong), use_q41_cok_splitk ? &q41_zero : &offsetd));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_int),   &ne01));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &padded_N));
        CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(kernel, 9, sizeof(cl_int),   &ne1));
        if (use_q41_cok_splitk) {
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_int), &q41_ksplit));
        }

        size_t global_work_size[3] = {(size_t)CEIL_DIV(ne1, 8), (size_t)CEIL_DIV(ne01, 4), 1};
        size_t local_work_size[3] = {1, 128, 1};
        if (use_q41_cok) {
            // (COK_SG lanes x COK_NSG subgroups): one row per lane, K split across the
            // COK_NSG subgroups. The r4 variant gives each lane 4 rows, so the row axis
            // shrinks 4x, and ksplit spreads the K split across workgroups as well.
            global_work_size[0] = use_q41_cok_r4 ? (size_t)(ne01 / 4) : (size_t)ne01;
            // Take COK_NSG from the build: ggml_cl_build_cok_program narrows it against
            // CL_KERNEL_WORK_GROUP_SIZE, so a device that cannot launch 64x8 compiles a
            // different K stride than a hardcoded 8 would launch.
            global_work_size[1] = (size_t)(backend_ctx->q41_cok_nsg_eff * q41_ksplit);
            global_work_size[2] = 1;
            local_work_size[0]  = 64;             // COK_SG
            local_work_size[1]  = (size_t)backend_ctx->q41_cok_nsg_eff;   // COK_NSG
            local_work_size[2]  = 1;
        }

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        if (use_q41_cok_splitk) {
            // Sum the per-slice partials; the GEMV reduce is reused verbatim over the
            // [ne1][ne01] output region.
            const cl_int rows = (cl_int)(ne01 * ne1);
            cl_kernel kr = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
            CL_CHECK(clSetKernelArg(kr, 0, sizeof(cl_mem),   &q41_partial));
            CL_CHECK(clSetKernelArg(kr, 1, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kr, 2, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kr, 3, sizeof(cl_int),   &rows));
            CL_CHECK(clSetKernelArg(kr, 4, sizeof(cl_int),   &q41_ksplit));
            size_t lr[3] = {64, 1, 1};
            size_t gr[3] = {(size_t)CEIL_DIV(rows, 64) * 64, 1, 1};
            backend_ctx->enqueue_ndrange_kernel(kr, 3, gr, lr, dst);
        }

        CL_CHECK(clReleaseMemObject(b_sub_buf));
        CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
        CL_CHECK(clReleaseMemObject(b_img));
        CL_CHECK(clReleaseMemObject(b_img_trans));
    }
}
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
// Single-column q5_0 noshuffle GEMV. A narrow weight (Qwen4-35B-A3B q5_0 shared-expert gate/up,
// 512 rows) gives the plain kernel only CEIL_DIV(M/2, 64) = 4 workgroups, ~21 GB/s on the X2-90;
// those split K across a z-dimension into partials that kernel_gemv_splitk_reduce_f32 sums.
// GGML_OPENCL_Q5_MV_KSPLIT: 0/1 = off, N = force N slices.
static void ggml_cl_gemv_noshuffle_q5_0(ggml_backend_opencl_context * backend_ctx, const ggml_tensor_extra_cl_q5_0 * extra0,
        cl_mem qs_img, cl_mem b_img, cl_mem d_buf, cl_ulong offd, int ne00, int ne01, ggml_tensor * dst) {
    const int wgs = (int) CEIL_DIV(ne01/2, 64);
    const int nb  = ne00 / 32;
    static const int env_ks = ggml_cl_env_int("GGML_OPENCL_Q5_MV_KSPLIT", -1);
    int s = 1;
    if (backend_ctx->mul_mat.kernel_gemv_noshuffle_q5_0_f32_splitk && backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32) {
        if (env_ks > 1) {
            s = env_ks;
        } else if (env_ks < 0) {
            while (wgs * s * 2 <= 16 && nb / (s * 2) >= 16) {
                s *= 2;
            }
        }
        s = std::min(s, nb);
    }

    size_t local_work_size[3] = {64, 4, 1};
    if (s <= 1) {
        cl_kernel kernel = backend_ctx->mul_mat.kernel_gemv_noshuffle_q5_0_f32;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &qs_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0->qh));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra0->d));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &b_img));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &d_buf));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_ulong), &offd));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &ne01));
        size_t global_work_size[3] = {(size_t) wgs * 64, 4, 1};
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
        return;
    }

    const int kbs = CEIL_DIV(nb, s);
    s = CEIL_DIV(nb, kbs);
    backend_ctx->prealloc_splitk_partial.allocate(backend_ctx->context, (size_t) s * ne01 * sizeof(float));
    cl_mem partial = backend_ctx->prealloc_splitk_partial.buffer;

    cl_kernel kernel = backend_ctx->mul_mat.kernel_gemv_noshuffle_q5_0_f32_splitk;
    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &qs_img));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &extra0->qh));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &extra0->d));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem), &b_img));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem), &partial));
    CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_int), &ne00));
    CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_int), &ne01));
    CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int), &kbs));
    size_t global_work_size[3] = {(size_t) wgs * 64, 4, (size_t) s};
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

    cl_kernel kr = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
    CL_CHECK(clSetKernelArg(kr, 0, sizeof(cl_mem),   &partial));
    CL_CHECK(clSetKernelArg(kr, 1, sizeof(cl_mem),   &d_buf));
    CL_CHECK(clSetKernelArg(kr, 2, sizeof(cl_ulong), &offd));
    CL_CHECK(clSetKernelArg(kr, 3, sizeof(cl_int),   &ne01));
    CL_CHECK(clSetKernelArg(kr, 4, sizeof(cl_int),   &s));
    size_t lr[3] = {64, 1, 1};
    size_t gr[3] = {(size_t) CEIL_DIV(ne01, 64) * 64, 1, 1};
    backend_ctx->enqueue_ndrange_kernel(kr, 3, gr, lr, dst);
}
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
void ggml_cl_mul_mat_q5_0_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl_q5_0 * extra0_q5_0 = (ggml_tensor_extra_cl_q5_0 *)src0->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];

    const int ne1 = dst->ne[1];

    GGML_ASSERT(ne00 % ggml_blck_size(src0->type) == 0);

    cl_context context = backend_ctx->context;
    cl_kernel kernel;

    cl_int              err;
    cl_image_format     img_fmt;
    cl_image_desc       img_desc;
    cl_buffer_region    region;

    int M = ne01;
    int N = ne1;
    int K = ne00;

    if (ggml_cl_mul_mat_coopmat(backend_ctx, backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_0_f32_coopmat,
            { extra0_q5_0->qs, extra0_q5_0->qh, extra0_q5_0->d }, src1, dst, K, M, N)) {
        return;
    }

    // 2..8 columns (MTP / speculative verify, multi-slot decode): the single-column GEMV once per
    // column. The prefill GEMM below runs ~10x the GEMV's time per call on small weights at this
    // width (Qwen4-35B-A3B Q4_0 q5_0 shared experts, 2048x512 / 512x2048: ~255 us against ~26 us on
    // the X2-90, 15 ms of a 2-token forward). GGML_OPENCL_Q5_SMALLN_GEMV=0 opts out; =N sets the
    // widest batch it serves (default 8).
    static const int q5_smalln = ggml_cl_env_int("GGML_OPENCL_Q5_SMALLN_GEMV", 8);
    if (ne1 >= 2 && ne1 <= q5_smalln && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        src1->nb[1] == (size_t) K * sizeof(float) && dst->nb[1] == (size_t) M * sizeof(float) &&
        ((size_t) K * sizeof(float)) % backend_ctx->alignment == 0 && offset1 % backend_ctx->alignment == 0) {
        cl_mem qs_img = nullptr;
        img_fmt = { CL_R, CL_UNSIGNED_INT32 };
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = M * K / 2 / 4;
        img_desc.buffer = extra0_q5_0->qs;
        CL_CHECK((qs_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        for (int c = 0; c < N; ++c) {
            cl_mem b_sub_buf = nullptr;
            cl_mem b_img = nullptr;
            region.origin = offset1 + (size_t) c * K * sizeof(float);
            region.size   = (size_t) K * sizeof(float);
            CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
            img_fmt = {CL_RGBA, CL_FLOAT};
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = K / 4;
            img_desc.buffer = b_sub_buf;
            CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            const cl_ulong offd_c = offsetd + (cl_ulong) c * M * sizeof(float);
            ggml_cl_gemv_noshuffle_q5_0(backend_ctx, extra0_q5_0, qs_img, b_img, extrad->data_device, offd_c, ne00, ne01, dst);

            CL_CHECK(clReleaseMemObject(b_img));
            CL_CHECK(clReleaseMemObject(b_sub_buf));
        }
        CL_CHECK(clReleaseMemObject(qs_img));
        return;
    }

    if (ne1 == 1) {
        cl_mem qs_img = nullptr;
        cl_mem b_sub_buf = nullptr;
        cl_mem b_img = nullptr;

        // image for qs
        img_fmt = { CL_R, CL_UNSIGNED_INT32 };
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = M * K / 2 / 4;
        img_desc.buffer = extra0_q5_0->qs;
        CL_CHECK((qs_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // subbuffer for activations
        region.origin = offset1;
        region.size = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for activations
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        ggml_cl_gemv_noshuffle_q5_0(backend_ctx, extra0_q5_0, qs_img, b_img, extrad->data_device, offsetd, ne00, ne01, dst);

        CL_CHECK(clReleaseMemObject(qs_img));
        CL_CHECK(clReleaseMemObject(b_sub_buf));
        CL_CHECK(clReleaseMemObject(b_img));
    } else {
        // dp4a (int8) dense q5_0 prefill GEMM. Quantizes the [N,K] activations to
        // q8_1 and runs the int8 dot instead of the f16 half-dot. Large-batch
        // (ne1>8) only. q5_0 weight = (x-16)*d (x = nibble | hi<<4); x packed as a
        // 0..31 byte (dp4a), the -16 centering folded into a single min term
        // (d*16) via the q8_1 block sum. Reads the qs/qh/d buffers byte-identically
        // to the f16 kernel (greedy byte-identical, MUL_MAT NMSE-OK).
        //
        // OPT-IN / DEFAULT OFF. Unlike q8_0/q4_K dense, dp4a is NOT a measured win
        // for q5_0 on X2-90: qwen2-7B-Q5_0 (fa1) pp512 57.8->54.3 (-6%), pp2048
        // 52.9->53.4 (+1%) vs the f16 path — marginal/mixed. The q5_0 stack is
        // bottlenecked elsewhere (whole-model pp ~57 t/s vs ~300 for Q4_K_M), so
        // the dense-GEMM int8 win has nothing to surface and the q8_1 prepass
        // slightly hurts. Kept correct + opt-in for the X1 A/B (different
        // texture-cache dynamic) and the future weight-texture variant. Env:
        // GGML_OPENCL_Q5_DENSE_DP4A=1.
        // Weight-as-texture variant (X1 lever): routes the dominant qs nibble plane
        // through an image1d_buffer (qh stays a buffer). Opt-in
        // GGML_OPENCL_Q5_DENSE_DP4A_WIMG; when set it also forces the dp4a path on.
        static const char * q5_dense_dp4a_env = getenv("GGML_OPENCL_Q5_DENSE_DP4A");
        static const char * q5_dense_wimg_env = getenv("GGML_OPENCL_Q5_DENSE_DP4A_WIMG");
        const bool q5_dense_wimg_on = q5_dense_wimg_env && (atoi(q5_dense_wimg_env) != 0);
              bool q5_dense_dp4a_on = q5_dense_wimg_on
            ? true
            : (q5_dense_dp4a_env && (atoi(q5_dense_dp4a_env) != 0));
        // dot prod has to be available
        q5_dense_dp4a_on = backend_ctx->has_integer_dot_product && q5_dense_dp4a_on;

        if (q5_dense_dp4a_on && backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_0_q8_1_dp4a
                && N > 8 && (K % 32 == 0) && (M % 64 == 0)) {
            cl_mem a_sub = nullptr;
            region.origin = offset1;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((a_sub = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            const size_t n_blocks = (size_t)N * (K / 32);
            backend_ctx->prealloc_moe_qa.allocate(context, (size_t)N * K * sizeof(cl_char));
            backend_ctx->prealloc_moe_da.allocate(context, n_blocks * sizeof(cl_half));
            backend_ctx->prealloc_moe_sa.allocate(context, n_blocks * sizeof(cl_half));

            cl_int tb = (cl_int)n_blocks;
            cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
            CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &a_sub));
            CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
            size_t q_local[1]  = { 64 };
            size_t q_global[1] = { (size_t)(((n_blocks + 63) / 64) * 64) };
            backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

            // optional qs texture (image1d_buffer over the nibble plane; the same
            // CL_R/UINT32 view, width M*K/8, the GEMV path builds).
            cl_mem q5_qs_img = nullptr;
            bool use_wimg = q5_dense_wimg_on;
            if (use_wimg) {
                const size_t tex = (size_t)M * (size_t)K / 8;  // uint32 texels (2 ushorts/texel)
                if (tex == 0 || tex > backend_ctx->image_max_buffer_size) {
                    use_wimg = false;
                } else {
                    img_fmt = { CL_R, CL_UNSIGNED_INT32 };
                    memset(&img_desc, 0, sizeof(img_desc));
                    img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
                    img_desc.image_width = tex;
                    img_desc.buffer      = extra0_q5_0->qs;
                    q5_qs_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err);
                    if (err != CL_SUCCESS || q5_qs_img == nullptr) { use_wimg = false; q5_qs_img = nullptr; }
                }
            }

            cl_kernel dk = use_wimg ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_0_q8_1_dp4a_wimg
                                    : backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_0_q8_1_dp4a;
            int ai = 0;
            if (use_wimg) {
                CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem), &q5_qs_img));
            } else {
                CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem), &extra0_q5_0->qs));
            }
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_q5_0->qh));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_q5_0->d));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &M));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &N));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &K));
            size_t d_local[3]  = { 64, 1, 1 };
            size_t d_global[3] = { 64, (size_t)(M / 64), (size_t)CEIL_DIV(N, 32) };
            backend_ctx->enqueue_ndrange_kernel(dk, 3, d_global, d_local, dst);

            if (q5_qs_img != nullptr) {
                CL_CHECK(clReleaseMemObject(q5_qs_img));
            }
            CL_CHECK(clReleaseMemObject(a_sub));
            return;
        }

        cl_mem b_sub_buf = nullptr;
        cl_mem b_sub_buf_trans = nullptr;
        cl_mem b_img = nullptr;
        cl_mem b_img_trans = nullptr;

        // subbuffer for activations
        region.origin = offset1;
        region.size = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for activations
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // pad N to multiple of 8
        int extra_elements = N % 8;
        int padding = 0;
        if (extra_elements > 0){
            padding = 8 - extra_elements;
        }

        // subbuffer for transposed activations
        region.origin = 0;
        region.size = K * (N + padding) * sizeof(float)/2;
        backend_ctx->prealloc_act_trans.allocate(context, region.size);
        CL_CHECK((b_sub_buf_trans = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for transposed activations
        img_fmt = {CL_RGBA, CL_HALF_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * (N + padding) / 4;
        img_desc.buffer = b_sub_buf_trans;
        CL_CHECK((b_img_trans = clCreateImage(context, 0, &img_fmt, &img_desc, NULL, &err), err));

        // transpose activations
        int height_B = N/4;
        if (height_B == 0) {
            height_B = 1;
        }
        int width_B = K/4;
        int padded_height_B = (N + padding)/4;

        kernel = backend_ctx->mul_mat.kernel_transpose_32_16;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &b_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int),    &height_B));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int),    &width_B));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int),    &padded_height_B));

        size_t local_work_size_t[2] = { 1, 16 };
        size_t global_work_size_t[2] = { (size_t)width_B, (size_t)padded_height_B };
        backend_ctx->enqueue_ndrange_kernel(kernel, 2, global_work_size_t, local_work_size_t, dst);

        // gemm
        kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_0_f32;
        int padded_N = N + padding;

        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extra0_q5_0->qs));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q5_0->qh));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra0_q5_0->d));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_int),   &ne01));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &padded_N));
        CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(kernel, 9, sizeof(cl_int),   &ne1));

        size_t global_work_size[3] = {(size_t)CEIL_DIV(ne1, 8), (size_t)CEIL_DIV(ne01, 4), 1};
        size_t local_work_size[3] = {1, 128, 1};

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(b_sub_buf));
        CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
        CL_CHECK(clReleaseMemObject(b_img));
        CL_CHECK(clReleaseMemObject(b_img_trans));
    }
}
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
void ggml_cl_mul_mat_q5_1_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl_q5_1 * extra0_q5_1 = (ggml_tensor_extra_cl_q5_1 *)src0->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];

    const int ne1 = dst->ne[1];

    GGML_ASSERT(ne00 % ggml_blck_size(src0->type) == 0);

    cl_context context = backend_ctx->context;
    cl_kernel kernel;

    cl_int              err;
    cl_image_format     img_fmt;
    cl_image_desc       img_desc;
    cl_buffer_region    region;

    int M = ne01;
    int N = ne1;
    int K = ne00;

    if (ne1 == 1) {
        cl_mem qs_img = nullptr;
        cl_mem b_sub_buf = nullptr;
        cl_mem b_img = nullptr;

        // image for qs
        img_fmt = { CL_R, CL_UNSIGNED_INT32 };
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = M * K / 2 / 4;
        img_desc.buffer = extra0_q5_1->qs;
        CL_CHECK((qs_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // subbuffer for activations
        region.origin = offset1;
        region.size = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for activations
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        kernel = backend_ctx->mul_mat.kernel_gemv_noshuffle_q5_1_f32;

        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &qs_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q5_1->qh));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra0_q5_1->d));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extra0_q5_1->m));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &b_img));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_int),   &ne01));

        size_t local_work_size[3] = {64, 4, 1};
        size_t global_work_size[3] = {(size_t)CEIL_DIV(ne01/2, 64)*64, 4, 1};

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(qs_img));
        CL_CHECK(clReleaseMemObject(b_sub_buf));
        CL_CHECK(clReleaseMemObject(b_img));
    } else {
        cl_mem b_sub_buf = nullptr;
        cl_mem b_sub_buf_trans = nullptr;
        cl_mem b_img = nullptr;
        cl_mem b_img_trans = nullptr;

        // subbuffer for activations
        region.origin = offset1;
        region.size = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for activations
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // pad N to multiple of 8
        int extra_elements = N % 8;
        int padding = 0;
        if (extra_elements > 0){
            padding = 8 - extra_elements;
        }

        // subbuffer for transposed activations
        region.origin = 0;
        region.size = K * (N + padding) * sizeof(float)/2;
        backend_ctx->prealloc_act_trans.allocate(context, region.size);
        CL_CHECK((b_sub_buf_trans = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for transposed activations
        img_fmt = {CL_RGBA, CL_HALF_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * (N + padding) / 4;
        img_desc.buffer = b_sub_buf_trans;
        CL_CHECK((b_img_trans = clCreateImage(context, 0, &img_fmt, &img_desc, NULL, &err), err));

        // transpose activations
        int height_B = N/4;
        if (height_B == 0) {
            height_B = 1;
        }
        int width_B = K/4;
        int padded_height_B = (N + padding)/4;

        kernel = backend_ctx->mul_mat.kernel_transpose_32_16;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &b_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int),    &height_B));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int),    &width_B));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int),    &padded_height_B));

        size_t local_work_size_t[2] = { 1, 16 };
        size_t global_work_size_t[2] = { (size_t)width_B, (size_t)padded_height_B };
        backend_ctx->enqueue_ndrange_kernel(kernel, 2, global_work_size_t, local_work_size_t, dst);

        // gemm
        kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_1_f32;
        int padded_N = N + padding;

        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extra0_q5_1->qs));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q5_1->qh));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra0_q5_1->d));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extra0_q5_1->m));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &ne01));
        CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_int),   &padded_N));
        CL_CHECK(clSetKernelArg(kernel, 9, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_int),   &ne1));

        size_t global_work_size[3] = {(size_t)CEIL_DIV(ne1, 8), (size_t)CEIL_DIV(ne01, 4), 1};
        size_t local_work_size[3] = {1, 128, 1};

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(b_sub_buf));
        CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
        CL_CHECK(clReleaseMemObject(b_img));
        CL_CHECK(clReleaseMemObject(b_img_trans));
    }
}
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
void ggml_cl_mul_mat_iq4_nl_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl_iq4_nl * extra0_iq4_nl = (ggml_tensor_extra_cl_iq4_nl *)src0->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int  ne00 = src0->ne[0];
    const int  ne01 = src0->ne[1];

    const int  ne1 = dst->ne[1];

    GGML_ASSERT(ne00 % 32 == 0);

    cl_context context = backend_ctx->context;
    cl_kernel kernel;

    cl_int              err;
    cl_image_format     img_fmt;
    cl_image_desc       img_desc;
    cl_buffer_region    region;

    int M = ne01;
    int N = ne1;
    int K = ne00;

    if (ne1 == 1) {
        cl_mem q_img = nullptr;
        cl_mem b_sub_buf = nullptr;
        cl_mem b_img = nullptr;

        // image for q
        img_fmt = { CL_R, CL_UNSIGNED_INT32};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = M * K / 2 / 4;
        img_desc.buffer = extra0_iq4_nl->q;
        CL_CHECK((q_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // subbuffer for activations
        region.origin = offset1;
        region.size = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for activations
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        kernel = backend_ctx->mul_mat.kernel_gemv_noshuffle_iq4_nl_f32;

        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &q_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_iq4_nl->d));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &b_img));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_int),   &ne01));

        size_t local_work_size[3] = {64, 4, 1};
        size_t global_work_size[3] = {(size_t)CEIL_DIV(ne01/2, 64)*64, 4, 1};

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(q_img));
        CL_CHECK(clReleaseMemObject(b_sub_buf));
        CL_CHECK(clReleaseMemObject(b_img));
    } else {
        // dp4a (int8) dense IQ4_NL prefill GEMM. Quantizes the [N,K] activations to
        // q8_1 and runs the int8 dot instead of the f16 half-dot. Large-batch
        // (ne1>8) only. Also on for A8X (the 850 from E17.52): 52 -> 21 ms at 4096x512x14336 there.
        static const char * iq4nl_dense_dp4a_env = getenv("GGML_OPENCL_IQ4NL_DENSE_DP4A");
        bool iq4nl_dense_dp4a_on = iq4nl_dense_dp4a_env
            ? (atoi(iq4nl_dense_dp4a_env) != 0)
            : (adreno_dense_dp4a_default_on(backend_ctx) ||
               (backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X && !adreno_e17_plane_gemm_bad(backend_ctx)));
        if (iq4nl_dense_dp4a_on && backend_ctx->mul_mat.kernel_gemm_noshuffle_iq4_nl_q8_1_dp4a
                && N > 8 && (K % 32 == 0) && (M % 64 == 0)) {
            cl_mem a_sub = nullptr;
            region.origin = offset1;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((a_sub = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            const size_t n_blocks = (size_t)N * (K / 32);
            backend_ctx->prealloc_moe_qa.allocate(context, (size_t)N * K * sizeof(cl_char));
            backend_ctx->prealloc_moe_da.allocate(context, n_blocks * sizeof(cl_half));
            backend_ctx->prealloc_moe_sa.allocate(context, n_blocks * sizeof(cl_half));

            cl_int tb = (cl_int)n_blocks;
            cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
            CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &a_sub));
            CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
            size_t q_local[1]  = { 64 };
            size_t q_global[1] = { (size_t)(((n_blocks + 63) / 64) * 64) };
            backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

            cl_kernel dk = backend_ctx->mul_mat.kernel_gemm_noshuffle_iq4_nl_q8_1_dp4a;
            int ai = 0;
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_iq4_nl->q));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_iq4_nl->d));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &M));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &N));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &K));
            size_t d_local[3]  = { 64, 1, 1 };
            // columns per workgroup == the tile the program was COMPILED with;
            // a literal here silently under-launches when that tile is narrowed
            size_t d_global[3] = { 64, (size_t)(M / 64),
                                   (size_t)CEIL_DIV(N, backend_ctx->lowbit_dp4a_ts) };
            backend_ctx->enqueue_ndrange_kernel(dk, 3, d_global, d_local, dst);

            CL_CHECK(clReleaseMemObject(a_sub));
            return;
        }

        cl_mem b_sub_buf = nullptr;
        cl_mem b_sub_buf_trans = nullptr;
        cl_mem b_img = nullptr;
        cl_mem b_img_trans = nullptr;

        // subbuffer for activations
        region.origin = offset1;
        region.size = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for activations
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // pad N to multiple of 8
        int extra_elements = N % 8;
        int padding = 0;
        if (extra_elements > 0){
            padding = 8 - extra_elements;
        }

        // subbuffer for transposed activations
        region.origin = 0;
        region.size = K * (N + padding) * sizeof(float)/2;
        backend_ctx->prealloc_act_trans.allocate(context, region.size);
        CL_CHECK((b_sub_buf_trans = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for transposed activations
        img_fmt = {CL_RGBA, CL_HALF_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * (N + padding) / 4;
        img_desc.buffer = b_sub_buf_trans;
        CL_CHECK((b_img_trans = clCreateImage(context, 0, &img_fmt, &img_desc, NULL, &err), err));

        // transpose activations
        int height_B = N/4;
        if (height_B == 0) {
            height_B = 1;
        }
        int width_B = K/4;
        int padded_height_B = (N + padding)/4;

        kernel = backend_ctx->mul_mat.kernel_transpose_32_16;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &b_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int),    &height_B));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int),    &width_B));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int),    &padded_height_B));

        size_t local_work_size_t[2] = { 1, 16 };
        size_t global_work_size_t[2] = { (size_t)width_B, (size_t)padded_height_B };
        backend_ctx->enqueue_ndrange_kernel(kernel, 2, global_work_size_t, local_work_size_t, dst);

        // gemm
        kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_iq4_nl_f32;
        int padded_N = N + padding;

        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extra0_iq4_nl->q));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_iq4_nl->d));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_int),   &ne01));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_int),   &padded_N));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_int),   &ne1));

        size_t global_work_size[3] = {(size_t)CEIL_DIV(ne1, 8), (size_t)CEIL_DIV(ne01, 4), 1};
        size_t local_work_size[3] = {1, 128, 1};

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(b_sub_buf));
        CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
        CL_CHECK(clReleaseMemObject(b_img));
        CL_CHECK(clReleaseMemObject(b_img_trans));
    }
}
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
// [offset, end) of buf. The SoA planes are sub-buffers themselves, so the region is taken from the parent.
static cl_mem ggml_cl_sub_buffer_from(cl_mem buf, size_t offset) {
    cl_mem parent = nullptr;
    size_t origin = 0;
    size_t size   = 0;
    CL_CHECK(clGetMemObjectInfo(buf, CL_MEM_ASSOCIATED_MEMOBJECT, sizeof(parent), &parent, NULL));
    CL_CHECK(clGetMemObjectInfo(buf, CL_MEM_OFFSET, sizeof(origin), &origin, NULL));
    CL_CHECK(clGetMemObjectInfo(buf, CL_MEM_SIZE, sizeof(size), &size, NULL));
    cl_int err;
    cl_buffer_region region = { origin + offset, size - offset };
    cl_mem res = clCreateSubBuffer(parent ? parent : buf, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);
    return res;
}

// mul_mat(gate weight, x) + DSV4_HC_PRE(gated) for one token, see kernel_gemv_noshuffle_q8_0_f32_hc_pre
bool ggml_cl_mul_mat_q8_0_hc_pre_fused(ggml_backend_t backend, const ggml_tensor * mm, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const ggml_tensor * x    = dst->src[0];

    const int   K      = src0->ne[0];
    const int   n_embd = x->ne[0];
    cl_kernel   kernel = backend_ctx->mul_mat.kernel_gemv_noshuffle_q8_0_f32_hc_pre;

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrax = (ggml_tensor_extra_cl *)x->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    const cl_ulong offset1 = extra1->offset + src1->view_offs;
    const cl_ulong offsetx = extrax->offset + x->view_offs;
    const cl_ulong offsetd = extrad->offset + dst->view_offs;

    if (backend_ctx->adreno_gen != ADRENO_GPU_GEN::X2E || backend_ctx->adreno_wave_size != 64 || kernel == nullptr ||
        src0->type != GGML_TYPE_Q8_0 || !enable_adreno_trans_weight(backend_ctx, src0) ||
        src0->ne[1] != n_embd*4 || n_embd % 128 != 0 || offset1 % backend_ctx->alignment != 0 ||
        (size_t)K*n_embd/4 > backend_ctx->image_max_buffer_size ||
        backend_ctx->get_kernel_workgroup_size(kernel) < 512) {
        return false;
    }
    ggml_tensor_extra_cl_q8_0 * extra0_q8_0 = (ggml_tensor_extra_cl_q8_0 *)src0->extra;

    cl_int err;
    cl_image_format img_fmt = { CL_RGBA, CL_UNSIGNED_INT32 };
    cl_image_desc   img_desc = {};
    img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    img_desc.image_width = (size_t)K*n_embd/4;
    img_desc.buffer      = extra0_q8_0->q;
    cl_mem q_img = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err);
    CL_CHECK(err);

    cl_buffer_region region = { (size_t)offset1, K*sizeof(float) };
    cl_mem b_sub = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);
    img_fmt = { CL_RGBA, CL_FLOAT };
    img_desc.image_width = K/4;
    img_desc.buffer      = b_sub;
    cl_mem b_img = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err);
    CL_CHECK(err);

    const float scale = ggml_get_op_params_f32(dst, 0);
    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &q_img));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q8_0->d));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &b_img));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extrax->data_device));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_ulong), &offsetx));
    CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel, 7, sizeof(int),      &K));
    CL_CHECK(clSetKernelArg(kernel, 8, sizeof(int),      &n_embd));
    CL_CHECK(clSetKernelArg(kernel, 9, sizeof(float),    &scale));

    size_t gws[] = { (size_t)n_embd*4, 1, 1 };
    size_t lws[] = { 512, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, gws, lws, dst);

    CL_CHECK(clReleaseMemObject(b_img));
    CL_CHECK(clReleaseMemObject(b_sub));
    CL_CHECK(clReleaseMemObject(q_img));
    return true;
}

// The path ggml_cl_mul_mat_q8_0_f32_adreno takes for an M x K q8_0 weight and N activation columns:
// 1 = the bin library int8 GEMM, 2 = the dense int8 GEMM (both quantize the activation with
// kernel_quant_a_q8_1 first), 3 = the coopmat GEMM (packs the activation to f16 with
// kernel_pack_b_f16_coopmat first), 0 = any other (GEMV, f16 GEMMs).
static int ggml_cl_q8_0_int8_gemm_path(const ggml_backend_opencl_context * backend_ctx, int M, int N, int K) {
    const cl_kernel coopmat = M >= 4096 && backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_coopmat_k32
        ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_coopmat_k32
        : backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_coopmat;
    if (coopmat != nullptr && M % 64 == 0 && N >= 2) {
        return backend_ctx->mul_mat.kernel_pack_b_f16_coopmat_clamp != nullptr ? 3 : 0;
    }
    static const char * q8_mc_env = getenv("GGML_OPENCL_Q8_0_MC");
    const bool q8_r4_mc = ggml_cl_q8_0_r4_mc(backend_ctx) && M % 4 == 0 && backend_ctx->adreno_wave_size == 64;
    const bool q8_mc = q8_mc_env ? atoi(q8_mc_env) != 0 : backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E || q8_r4_mc;
    if (N == 1 || (q8_mc && N >= 2 && N <= 4 && backend_ctx->mul_mat.kernel_gemv_noshuffle_q8_0_f32_mc != nullptr)) {
        return 0;
    }
    static const char * q8_bin_dp4a_env = getenv("GGML_OPENCL_Q8_0_BIN_DP4A");
    // Default on, as upstream; GGML_OPENCL_Q8_0_BIN_DP4A=0 opts out.
    const bool q8_bin_dp4a_on = backend_ctx->has_integer_dot_product &&
        (q8_bin_dp4a_env ? (atoi(q8_bin_dp4a_env) != 0) : true);
    // Smallest width the library GEMM takes (GGML_OPENCL_Q8_0_BIN_DP4A_MIN_N overrides). Widths
    // up to 8 stay on cooperative-K below, which is faster there and keeps MTP verify logits
    // equal to the N=1 GEMV's; 9..16 would otherwise fall to the ILA f16 bin kernel, which the
    // library GEMM beats by about a third.
    static const char * q8_bin_dp4a_min_n_env = getenv("GGML_OPENCL_Q8_0_BIN_DP4A_MIN_N");
    static const int q8_bin_dp4a_min_n = q8_bin_dp4a_min_n_env ? atoi(q8_bin_dp4a_min_n_env) : 9;
    if (q8_bin_dp4a_on && backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a_ila_a8_bin
            && M % 64 == 0 && N >= q8_bin_dp4a_min_n) {
        return 1;
    }
    static const char * q8_dense_dp4a_env = getenv("GGML_OPENCL_Q8_DENSE_DP4A");
    static const char * q8_dense_wimg_env = getenv("GGML_OPENCL_Q8_DENSE_DP4A_WIMG");
    const bool q8_dense_wimg_on = q8_dense_wimg_env && (atoi(q8_dense_wimg_env) != 0);
    const bool q8_bin_loaded   = (backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_bin != nullptr);
    const bool q8_dense_dp4a_on = q8_dense_wimg_on
        ? true
        : q8_dense_dp4a_env
        ? (atoi(q8_dense_dp4a_env) != 0)
        : (adreno_dense_dp4a_default_on(backend_ctx) && !q8_bin_loaded);
    if (q8_dense_dp4a_on && backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a
            && N > 8 && (K % 32 == 0) && (M % 64 == 0)) {
        return 2;
    }
    return 0;
}

bool ggml_cl_mul_mat_q8_0_quantizes_src1(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * dst) {
    return ggml_cl_mul_mat_q8_0_int8_path(backend_ctx, dst) != 0;
}

// True when prealloc_moe_qa / da already hold this activation and the graph pass marked the
// MUL_MAT as a reuser; records what the buffers hold after this GEMM either way.
static bool ggml_cl_q8_act_reuse(ggml_backend_opencl_context * backend_ctx, const ggml_cl_src_read & act, int n, int k, int path) {
    ggml_cl_q8_act_live & l = backend_ctx->q8_act_live;
    const bool same = backend_ctx->q8_act_reuse_ok && l.mem != nullptr && l.mem == act.mem && l.offset == act.offset &&
                      l.lo == act.lo && l.hi == act.hi && l.n == n && l.k == k && l.path == path;
    l.mem = act.mem; l.offset = act.offset; l.lo = act.lo; l.hi = act.hi; l.n = n; l.k = k; l.path = path;
    backend_ctx->q8_act_quantized = true;
    return same;
}

// Quantizes the [N, K] f32 activation of an int8 q8_0 GEMM into prealloc_moe_qa / da / sa (already
// allocated): src1 through act (a folded CLAMP applied), gelu(g) * u when src1 is a folded GEGLU,
// or gelu(x + b) when it is a folded GELU. Skipped when the buffers already hold it.
static void ggml_cl_q8_act_quantize(ggml_backend_t backend, const ggml_tensor * src1, const ggml_cl_src_read & act, cl_mem a_sub,
                                    size_t n_blocks, int n, int k, int path, const ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    const ggml_cl_glu_fold * fold = ggml_cl_read_glu(backend_ctx, src1);
    const ggml_tensor * glu = fold != nullptr ? fold->glu : nullptr;
    const cl_int tb = (cl_int) n_blocks;
    cl_kernel qk;
    if (glu != nullptr && glu->op == GGML_OP_UNARY) {
        const ggml_cl_src_read r0 = ggml_cl_read_src(backend_ctx, fold->add != nullptr ? fold->add->src[0] : glu->src[0]);
        const ggml_cl_src_read r1 = fold->add != nullptr ? ggml_cl_read_src(backend_ctx, fold->add->src[1]) : r0;
        const cl_int kb = fold->add != nullptr ? k / 32 : 0;
        qk = backend_ctx->mul_mat.kernel_quant_a_q8_1_gelu;
        CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem),   &r0.mem));
        CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_ulong), &r0.offset));
        CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem),   &r1.mem));
        CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_ulong), &r1.offset));
        CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
        CL_CHECK(clSetKernelArg(qk, 5, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
        CL_CHECK(clSetKernelArg(qk, 6, sizeof(cl_mem),   &backend_ctx->prealloc_moe_sa.buffer));
        CL_CHECK(clSetKernelArg(qk, 7, sizeof(cl_int),   &tb));
        CL_CHECK(clSetKernelArg(qk, 8, sizeof(cl_int),   &kb));
    } else if (glu != nullptr) {
        const ggml_cl_src_read r0 = ggml_cl_read_src(backend_ctx, glu->src[0]);
        const ggml_cl_src_read r1 = ggml_cl_read_src(backend_ctx, glu->src[1]);
        qk = backend_ctx->mul_mat.kernel_quant_a_q8_1_geglu;
        CL_CHECK(clSetKernelArg(qk,  0, sizeof(cl_mem),   &r0.mem));
        CL_CHECK(clSetKernelArg(qk,  1, sizeof(cl_ulong), &r0.offset));
        CL_CHECK(clSetKernelArg(qk,  2, sizeof(cl_mem),   &r1.mem));
        CL_CHECK(clSetKernelArg(qk,  3, sizeof(cl_ulong), &r1.offset));
        CL_CHECK(clSetKernelArg(qk,  4, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
        CL_CHECK(clSetKernelArg(qk,  5, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
        CL_CHECK(clSetKernelArg(qk,  6, sizeof(cl_mem),   &backend_ctx->prealloc_moe_sa.buffer));
        CL_CHECK(clSetKernelArg(qk,  7, sizeof(cl_int),   &tb));
        CL_CHECK(clSetKernelArg(qk,  8, sizeof(float),    &r0.lo));
        CL_CHECK(clSetKernelArg(qk,  9, sizeof(float),    &r0.hi));
        CL_CHECK(clSetKernelArg(qk, 10, sizeof(float),    &r1.lo));
        CL_CHECK(clSetKernelArg(qk, 11, sizeof(float),    &r1.hi));
        CL_CHECK(clSetKernelArg(qk, 12, sizeof(float),    &act.lo));
        CL_CHECK(clSetKernelArg(qk, 13, sizeof(float),    &act.hi));
    } else {
        const bool clamped = act.lo != -INFINITY || act.hi != INFINITY;
        qk = clamped ? backend_ctx->mul_mat.kernel_quant_a_q8_1_clamp : backend_ctx->mul_mat.kernel_quant_a_q8_1;
        CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &a_sub));
        CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
        CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
        CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
        CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
        if (clamped) {
            CL_CHECK(clSetKernelArg(qk, 5, sizeof(float), &act.lo));
            CL_CHECK(clSetKernelArg(qk, 6, sizeof(float), &act.hi));
        }
    }
    size_t q_local[1]  = { 64 };
    size_t q_global[1] = { (size_t)(((n_blocks + 63) / 64) * 64) };
    if (glu != nullptr) {
        // 8 work-items per block
        q_global[0] = (size_t)(((n_blocks + 7) / 8) * 64);
    }
    if (!ggml_cl_q8_act_reuse(backend_ctx, act, n, k, path)) {
        backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);
    }
}

int ggml_cl_mul_mat_q8_0_int8_path(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    // the route ggml_cl_mul_mat takes to ggml_cl_mul_mat_q8_0_f32_adreno without copying src1
    if (dst->op != GGML_OP_MUL_MAT || src0->type != GGML_TYPE_Q8_0 || src1->type != GGML_TYPE_F32 ||
        dst->type != GGML_TYPE_F32 || src0->view_src != nullptr || !ggml_is_contiguous(src0) ||
        src0->ne[2] != 1 || src0->ne[3] != 1 || !ggml_is_contiguous(src1) || src1->ne[2] != 1 ||
        src1->ne[3] != 1 || src0->ne[1] == 0 || src1->ne[1] == 0 ||
        !use_adreno_kernels(backend_ctx, src0) || !enable_adreno_trans_weight(backend_ctx, src0)) {
        return 0;
    }
    return ggml_cl_q8_0_int8_gemm_path(backend_ctx, (int)src0->ne[1], (int)src1->ne[1], (int)src0->ne[0]);
}

void ggml_cl_mul_mat_q8_0_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    GGML_ASSERT(src0->type == GGML_TYPE_Q8_0);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    // SoA extra lives on view_src (view->extra is pre-SoA).
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_q8_0 * extra0_q8_0 = (ggml_tensor_extra_cl_q8_0 *)soa0_src->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int  ne00 = src0->ne[0];
    const int  ne01 = src0->ne[1];
    const int  ne02 = src0->ne[2];

    const int  ne10 = src1->ne[0];
    const int  ne12 = src1->ne[2];

    const int  ne0 = dst->ne[0];
    const int  ne1 = dst->ne[1];

    GGML_ASSERT(ne00 == ne10);
    GGML_ASSERT((ne00 % 32) == 0);
    GGML_ASSERT(ne0 == ne01);

    cl_context context = backend_ctx->context;
    cl_kernel kernel;

    cl_int              err;
    cl_image_format     img_fmt;
    cl_image_desc       img_desc;
    cl_buffer_region    region;

    int M = ne01;
    int N = ne1;
    int K = ne00;

    // wide matrices are faster with 32 of K per iteration
    const bool coopmat_k32 = M >= 4096;

    if (ggml_cl_mul_mat_coopmat(backend_ctx,
            coopmat_k32 && backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_coopmat_k32
                ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_coopmat_k32
                : backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_coopmat,
            { extra0_q8_0->q, extra0_q8_0->d }, src1, dst, K, M, N,
            ggml_cl_q8_0_int8_gemm_path(backend_ctx, M, N, K) == 3)) {
        return;
    }

    // Multi-column verify GEMV for ne1 2..4, reuses the ne1 == 1 image setup.
    // Default on for X2E and with ggml_cl_q8_0_r4_mc, GGML_OPENCL_Q8_0_MC=0/1 forces it.
    static const char * q8_mc_env = getenv("GGML_OPENCL_Q8_0_MC");
    const bool q8_r4_mc = ggml_cl_q8_0_r4_mc(backend_ctx) && M % 4 == 0 && backend_ctx->adreno_wave_size == 64;
    const bool q8_mc = q8_mc_env ? atoi(q8_mc_env) != 0 : backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E || q8_r4_mc;
    const bool use_q8_mc = q8_mc && ne1 >= 2 && ne1 <= 4 && backend_ctx->mul_mat.kernel_gemv_noshuffle_q8_0_f32_mc != nullptr;

    if (ne1 == 1 || use_q8_mc) {
        cl_mem q_img = nullptr;
        cl_mem b_sub_buf = nullptr;
        cl_mem b_img = nullptr;

        // image for q
        img_fmt = { CL_R, CL_UNSIGNED_INT32};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = M * K / 4;
        img_desc.buffer = extra0_q8_0->q;
        CL_CHECK((q_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // create a sub_buffer for B
        region.origin = offset1;
        region.size = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer((extra1->data_device), 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for activations
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // 2..4 columns with 4 rows per lane
        if (use_q8_mc && q8_r4_mc) {
            img_fmt = { CL_RGBA, CL_UNSIGNED_INT32 };
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = (size_t)M * K / 16;
            img_desc.buffer      = extra0_q8_0->q;
            CL_CHECK(clReleaseMemObject(q_img));
            CL_CHECK((q_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            // fewer rows per workgroup on narrow weights, to have at least 16 workgroups down to 1024 rows
            const int    n_lane = M >= 4096 ? 64 : M >= 2048 ? 32 : 16;
            const size_t n_loc  = 256;

            kernel = backend_ctx->mul_mat.kernel_gemv_noshuffle_q8_0_f32_r4_mc[ne1];
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &q_img));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q8_0->d));
            CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &b_img));
            CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel, 5, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel, 6, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel, 7, sizeof(int),      &n_lane));

            size_t lws[] = { n_loc, 1, 1 };
            size_t gws[] = { (size_t)CEIL_DIV(M, n_lane * 4) * n_loc, 1, 1 };
            backend_ctx->enqueue_ndrange_kernel(kernel, 3, gws, lws, dst);

            CL_CHECK(clReleaseMemObject(q_img));
            CL_CHECK(clReleaseMemObject(b_img));
            CL_CHECK(clReleaseMemObject(b_sub_buf));
            return;
        }

        if (use_q8_mc) {
            kernel = backend_ctx->mul_mat.kernel_gemv_noshuffle_q8_0_f32_mc;

            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &q_img));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q8_0->d));
            CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &b_img));
            CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel, 5, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel, 6, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel, 7, sizeof(int),      &ne1));

            size_t wavesize = backend_ctx->adreno_wave_size;
            size_t local_work_size[]  = { wavesize, 4, 1 };
            size_t global_work_size[] = { CEIL_DIV(M, wavesize)*wavesize, 4, 1 };

            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

            CL_CHECK(clReleaseMemObject(q_img));
            CL_CHECK(clReleaseMemObject(b_img));
            CL_CHECK(clReleaseMemObject(b_sub_buf));
            return;
        }

        // Split-K for small-M decode GEMVs. The base kernel puts one output row
        // per lane and splits K only inside one workgroup, so M=512 (gpt-oss K and
        // V projections) dispatches M/64 = 8 workgroups onto 16 compute units and
        // measures 48 GB/s where the M=2880/4096 projections in the same graph
        // reach 122. Mirrors the q4_0/q4_K split-K already in tree and reuses their
        // reduce kernel. Opt-out GGML_OPENCL_Q8_GEMV_SPLITK=0.
        // Enabled where it is measured to win, mirroring the q4_K split-K gate.
        // X2-90 (16 CU): +2.8% tg32 @d4096 on gpt-oss (K/V proj ne01=512 -> 8
        // workgroups, half the device idle). Adreno 840 (12 CU): NEUTRAL on
        // Llama-3.2-3B-Q8_0 (+0.5% @d0, 0.0% @d4096) -- its K/V proj is ne01=1024
        // -> 16 workgroups, which already fills 12 CUs, so there is no under-fill
        // to recover. Not measured on X1E/A7X/A6X; the q4_K split-K measured
        // -0.7% on X1E, so absence of evidence is not treated as safe here.
        static const bool q8_splitk_env_set = []{
            const char * e = std::getenv("GGML_OPENCL_Q8_GEMV_SPLITK");
            return e && e[0] != '\0';
        }();
        static const bool q8_splitk_env_on = []{
            const char * e = std::getenv("GGML_OPENCL_Q8_GEMV_SPLITK");
            return !(e && e[0] == '0');
        }();
        const bool q8_splitk_on = q8_splitk_env_set
            ? q8_splitk_env_on
            : (backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E);
        if (q8_splitk_on && backend_ctx->mul_mat.kernel_gemv_noshuffle_q8_0_f32_splitk &&
            ne01 <= 1024 && ne01 % 64 == 0) {
            const int    nsg    = 8;
            const int    ksplit = 8;                        // -> 8 * M/64 workgroups
            const size_t gx     = (size_t) CEIL_DIV(ne01, 64) * 64;

            backend_ctx->prealloc_splitk_partial.allocate(
                backend_ctx->context, (size_t) ksplit * ne01 * sizeof(float));
            cl_mem partial = backend_ctx->prealloc_splitk_partial.buffer;

            cl_kernel ks = backend_ctx->mul_mat.kernel_gemv_noshuffle_q8_0_f32_splitk;
            CL_CHECK(clSetKernelArg(ks, 0, sizeof(cl_mem), &q_img));
            CL_CHECK(clSetKernelArg(ks, 1, sizeof(cl_mem), &extra0_q8_0->d));
            CL_CHECK(clSetKernelArg(ks, 2, sizeof(cl_mem), &b_img));
            CL_CHECK(clSetKernelArg(ks, 3, sizeof(cl_mem), &partial));
            CL_CHECK(clSetKernelArg(ks, 4, sizeof(cl_int), &ne00));
            CL_CHECK(clSetKernelArg(ks, 5, sizeof(cl_int), &ne01));
            size_t lsk[3] = { 64, (size_t) nsg, 1 };
            size_t gsk[3] = { gx, (size_t) (nsg * ksplit), 1 };
            backend_ctx->enqueue_ndrange_kernel(ks, 3, gsk, lsk, dst);

            cl_kernel kr = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
            CL_CHECK(clSetKernelArg(kr, 0, sizeof(cl_mem),   &partial));
            CL_CHECK(clSetKernelArg(kr, 1, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kr, 2, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kr, 3, sizeof(cl_int),   &ne01));
            CL_CHECK(clSetKernelArg(kr, 4, sizeof(cl_int),   &ksplit));
            size_t lr[3] = { 64, 1, 1 };
            size_t gr[3] = { (size_t) CEIL_DIV(ne01, 64) * 64, 1, 1 };
            backend_ctx->enqueue_ndrange_kernel(kr, 3, gr, lr, dst);

            CL_CHECK(clReleaseMemObject(q_img));
            CL_CHECK(clReleaseMemObject(b_img));
            CL_CHECK(clReleaseMemObject(b_sub_buf));
            return;
        }

        // 4 rows per lane. Default on the X2E and the 850, GGML_OPENCL_Q8_GEMV_R4=0/1 forces it.
        static const char * q8_r4_env = getenv("GGML_OPENCL_Q8_GEMV_R4");
        const bool q8_r4 = q8_r4_env ? atoi(q8_r4_env) != 0
                                     : (backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E || backend_ctx->adreno_850);
        if (q8_r4 && backend_ctx->mul_mat.kernel_gemv_noshuffle_q8_0_f32_r4 && M % 4 == 0 && backend_ctx->adreno_wave_size == 64) {
            img_fmt = { CL_RGBA, CL_UNSIGNED_INT32 };
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = (size_t)M * K / 16;
            img_desc.buffer      = extra0_q8_0->q;
            CL_CHECK(clReleaseMemObject(q_img));
            CL_CHECK((q_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            kernel = backend_ctx->mul_mat.kernel_gemv_noshuffle_q8_0_f32_r4;
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &q_img));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q8_0->d));
            CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &b_img));
            CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel, 5, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel, 6, sizeof(int),      &ne01));

            // under 4096 rows there are fewer than 16 workgroups: more subgroups in each
            const size_t nsg = M >= 4096 ? 4 : 8;
            size_t lws[] = { 64, nsg, 1 };
            size_t gws[] = { (size_t)CEIL_DIV(M, 256) * 64, nsg, 1 };
            backend_ctx->enqueue_ndrange_kernel(kernel, 3, gws, lws, dst);

            CL_CHECK(clReleaseMemObject(q_img));
            CL_CHECK(clReleaseMemObject(b_img));
            CL_CHECK(clReleaseMemObject(b_sub_buf));
            return;
        }

        kernel = backend_ctx->mul_mat.kernel_gemv_noshuffle_q8_0_f32;

        int r2 = 1;
        int r3 = 1;

        CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &q_img));
        CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q8_0->d));
        CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &b_img));
        CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
        CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
        CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
        CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
        CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne10));
        CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
        CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne0));
        CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne1));
        CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &r2));
        CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &r3));

        size_t wavesize = backend_ctx->adreno_wave_size;
        size_t local_work_size[]  = { wavesize, 4, 1 };
        size_t global_work_size[] = { CEIL_DIV(M, wavesize)*wavesize, 4, 1 };

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(q_img));
        CL_CHECK(clReleaseMemObject(b_img));
        CL_CHECK(clReleaseMemObject(b_sub_buf));
    } else {
        const int int8_path = ggml_cl_q8_0_int8_gemm_path(backend_ctx, M, N, K);
        // the activation, or the source of a CLAMP folded into it (applied by the quantizer)
        const ggml_cl_src_read act = int8_path != 0 ? ggml_cl_read_src(backend_ctx, src1) : ggml_cl_src_read{};

        if (int8_path == 1) {
            cl_mem a_sub = nullptr;
            region.origin = act.offset;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((a_sub = clCreateSubBuffer(act.mem, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            const size_t n_blocks = (size_t)N * (K / 32);

            const size_t N_pad = ((size_t)N + 31) / 32 * 32;
            const size_t n_blocks_pad = N_pad * (K / 32);
            backend_ctx->prealloc_moe_qa.allocate(context, (size_t)N_pad * K * sizeof(cl_char));
            backend_ctx->prealloc_moe_da.allocate(context, n_blocks_pad * sizeof(cl_half));
            backend_ctx->prealloc_moe_sa.allocate(context, n_blocks_pad * sizeof(cl_half));

            ggml_cl_q8_act_quantize(backend, src1, act, a_sub, n_blocks, N, K, int8_path, dst);

            // Every 32-token tile streams the whole weight, and past about 8 MB the tiles stop sharing it
            // (2048x8192, n = 512 costs 3.5x 2048x4096 on the X2-90). Run the weight in row ranges of about
            // 4 MB and at least 1024 rows; the kernel uses ne01 only as the row stride.
            // GGML_OPENCL_Q8_GEMM_SPLIT_MB: 0 = off (default 4 on the X2E).
            static const int split_env = ggml_cl_env_int("GGML_OPENCL_Q8_GEMM_SPLIT_MB", -1);
            const size_t split_bytes = (size_t)(split_env >= 0 ? split_env :
                backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E ? 4 : 0) * 1024 * 1024;
            // A8X: the rate drops with the rows of one dispatch (0.7x at 4096 rows), so 1024-row ranges there.
            // With few tokens a range has too few workgroups to fill the GPU.
            const bool a8x_rows = split_env < 0 && backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X &&
                ((M > 4096 && N >= 128) || (M > 3072 && N >= 512) || (M > 2048 && (size_t)M * N > 3072 * 4096));
            const int n_split = a8x_rows ? CEIL_DIV(M, 1024) : split_bytes > 0 && N > 64 ?
                (int)MIN(CEIL_DIV((size_t)M * K, split_bytes), (size_t)MAX(M / 1024, 1)) : 1;
            // whole 512-row steps keep the sub-buffer origins aligned
            const int m_step  = n_split > 1 ? (int)CEIL_DIV(CEIL_DIV(M, n_split), 512) * 512 : M;

            for (int m0 = 0; m0 < M; m0 += m_step) {
            const int m_rows = MIN(m_step, M - m0);
            cl_mem q_buf = extra0_q8_0->q;
            cl_mem d_buf = extra0_q8_0->d;
            if (m0 > 0) {
                q_buf = ggml_cl_sub_buffer_from(q_buf, (size_t)m0 * sizeof(cl_uint));
                d_buf = ggml_cl_sub_buffer_from(d_buf, (size_t)m0 * sizeof(cl_half));
            }

            cl_mem q_img = nullptr;
            img_fmt = { CL_R, CL_UNSIGNED_INT32 };
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = (size_t)M * (size_t)K / 4 - m0;
            img_desc.buffer      = q_buf;
            CL_CHECK((q_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            cl_mem d_sub_buf = nullptr;
            cl_mem d_img = nullptr;
            region.origin = offsetd + (size_t)m0 * sizeof(float);
            region.size = ((size_t)M * N - m0) * sizeof(float);
            CL_CHECK((d_sub_buf = clCreateSubBuffer(extrad->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            img_fmt = { CL_R, CL_FLOAT };
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = (size_t)M * N - m0;
            img_desc.buffer      = d_sub_buf;
            CL_CHECK((d_img = clCreateImage(context, CL_MEM_WRITE_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            cl_kernel dk = backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a_ila_a8_bin;
            cl_uint ne00_u = (cl_uint)K;
            cl_uint ne01_u = (cl_uint)M;
            CL_CHECK(clSetKernelArg(dk, 0, sizeof(cl_mem),  &q_img));
            CL_CHECK(clSetKernelArg(dk, 1, sizeof(cl_mem),  &d_buf));
            CL_CHECK(clSetKernelArg(dk, 2, sizeof(cl_mem),  &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(dk, 3, sizeof(cl_mem),  &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(dk, 4, sizeof(cl_mem),  &d_img));
            CL_CHECK(clSetKernelArg(dk, 5, sizeof(cl_uint), &ne00_u));
            CL_CHECK(clSetKernelArg(dk, 6, sizeof(cl_uint), &ne01_u));
            CL_CHECK(clSetKernelArg(dk, 7, sizeof(int),     &N));

            size_t d_local[3]  = { 64, 1, 1 };
            size_t d_global[3] = { 64, (size_t)(m_rows / 64), (size_t)CEIL_DIV(N, 32) };
            backend_ctx->enqueue_ndrange_kernel(dk, 3, d_global, d_local, dst);

            CL_CHECK(clReleaseMemObject(q_img));
            CL_CHECK(clReleaseMemObject(d_img));
            CL_CHECK(clReleaseMemObject(d_sub_buf));
            if (m0 > 0) {
                CL_CHECK(clReleaseMemObject(q_buf));
                CL_CHECK(clReleaseMemObject(d_buf));
            }
            }
            CL_CHECK(clReleaseMemObject(a_sub));
            return;
        }

        // dp4a (int8) dense q8_0 prefill GEMM. Quantizes the [N,K] activations to
        // q8_1 and runs the int8 dot instead of the f16 half-dot. Large-batch
        // (ne1>8) only; q8_0 weights are already int8 (no requant) and symmetric
        // (no min term) -> read byte-identically to the f16 kernel's feature-major
        // SoA. Placed before the bin/f16 paths so the env can A/B against either.
        //
        // Measured X2-90 (gemma-3-4b-it-Q8_0, fa1): vs f16 pp512 586->666 (+14%),
        // pp2048 475->522 (+10%); greedy byte-identical, MUL_MAT q8_0 NMSE-OK. BUT
        // the ILA bin kernel beats dp4a (pp512 866 vs 666), so when the bin kernel
        // is loaded we defer to it (same call as q4_k MoE -> bin). DEFAULT ON only
        // on X2-class (X2E/A8X) without a bin kernel; X1 stays on the f16 path (the
        // dp4a buffer path regresses there, like the other dense dp4a GEMMs). Env override
        // GGML_OPENCL_Q8_DENSE_DP4A forces either way.
        // Weight-as-texture variant (X1 lever): reads the q8_0 int8 weight plane
        // through an image1d_buffer. Opt-in GGML_OPENCL_Q8_DENSE_DP4A_WIMG; when
        // set it also forces the dense dp4a path on so it can be A/B'd anywhere.
        // Selected in ggml_cl_q8_0_int8_gemm_path.
        static const char * q8_dense_wimg_env = getenv("GGML_OPENCL_Q8_DENSE_DP4A_WIMG");
        const bool q8_dense_wimg_on = q8_dense_wimg_env && (atoi(q8_dense_wimg_env) != 0);
        // Same probe as the cooperative-K gate below: this is the fork that decides
        // whether a q8_0 matmul ever reaches it, so a silent cooperative-K probe is
        // explained here rather than costing a second build.
        if (getenv("GGML_OPENCL_Q80_COK_PROBE")) {
            static int n_q80_dp4a_probe = 0;
            if (n_q80_dp4a_probe < 24) {
                n_q80_dp4a_probe++;
                fprintf(stderr, "[Q80-COK-PROBE] fork M=%d N=%d K=%d | N>8=%d -> %s\n",
                        M, N, K, N > 8, int8_path == 2 ? "dense_dp4a" : "trans_gemm");
                fflush(stderr);
            }
        }
        if (int8_path == 2) {
            cl_mem a_sub = nullptr;
            region.origin = act.offset;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((a_sub = clCreateSubBuffer(act.mem, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            const size_t n_blocks = (size_t)N * (K / 32);
            backend_ctx->prealloc_moe_qa.allocate(context, (size_t)N * K * sizeof(cl_char));
            backend_ctx->prealloc_moe_da.allocate(context, n_blocks * sizeof(cl_half));
            backend_ctx->prealloc_moe_sa.allocate(context, n_blocks * sizeof(cl_half));

            ggml_cl_q8_act_quantize(backend, src1, act, a_sub, n_blocks, N, K, int8_path, dst);

            // optional weight texture (image1d_buffer over the int8 weight; the
            // same CL_R/UINT32 view, width M*K/4, the GEMV path builds).
            cl_mem q8_q_img = nullptr;
            bool use_wimg = q8_dense_wimg_on;
            if (use_wimg) {
                const size_t tex = (size_t)M * (size_t)K / 4;  // uint32 texels
                if (tex == 0 || tex > backend_ctx->image_max_buffer_size) {
                    use_wimg = false;
                } else {
                    img_fmt = { CL_R, CL_UNSIGNED_INT32 };
                    memset(&img_desc, 0, sizeof(img_desc));
                    img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
                    img_desc.image_width = tex;
                    img_desc.buffer      = extra0_q8_0->q;
                    q8_q_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err);
                    if (err != CL_SUCCESS || q8_q_img == nullptr) { use_wimg = false; q8_q_img = nullptr; }
                }
            }

            const bool q80_use_narrow =
                (N <= backend_ctx->q80_dp4a_narrow_max) &&
                ((use_wimg && backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a_narrow_wimg != nullptr) ||
                 (!use_wimg && backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a_narrow != nullptr));
            cl_kernel dk = q80_use_narrow
                ? (use_wimg ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a_narrow_wimg
                            : backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a_narrow)
                : (use_wimg ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a_wimg
                            : backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a);
            // uint4 staging tile (see the kernel header): the inner loop read the
            // __local activation tile one uint at a time. DEFAULT ON; opt out with
            // GGML_OPENCL_Q8_0_DP4A_ALDS4=0.
            // DEFAULT OFF - ported but UNMEASURED. The only q8_0 model on hand is a
            // DFlash drafter that will not load standalone, and the op suite silently
            // drops the n=512 q8_0 perf case. q6_K shows this fix does not generalise to
            // every format, so it stays opt-in until it has a number.
            static const char * q8_0_alds4_env = getenv("GGML_OPENCL_Q8_0_DP4A_ALDS4");
            const bool q8_0_alds4_on = (q8_0_alds4_env != nullptr) && (atoi(q8_0_alds4_env) != 0);
            cl_kernel q8_0_alds4_k = use_wimg
                ? (q80_use_narrow ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a_narrow_wimg_alds4
                                  : backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a_wimg_alds4)
                : (q80_use_narrow ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a_narrow_alds4
                                  : backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a_alds4);
            const bool use_q8_0_alds4 = q8_0_alds4_on && q8_0_alds4_k != nullptr;
            if (use_q8_0_alds4) { dk = q8_0_alds4_k; }
            if (getenv("GGML_OPENCL_DP4A_ROUTE_PROBE")) {
                fprintf(stderr, "[DP4A-ROUTE] q8_0 M=%d N=%d K=%d -> %s%s%s\n", M, N, K,
                        q80_use_narrow ? "narrow" : "wide", use_wimg ? "+wimg" : "",
                        use_q8_0_alds4 ? "+alds4" : "");
                fflush(stderr);
            }
            int ai = 0;
            if (use_wimg) {
                CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem), &q8_q_img));
            } else {
                CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem), &extra0_q8_0->q));
            }
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_q8_0->d));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &M));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &N));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &K));
            size_t d_local[3]  = { 64, 1, 1 };
            // Must match the compile-time TILESIZE_N of the kernel picked above.
            const int q80_ts = q80_use_narrow ? backend_ctx->q80_dp4a_ts_narrow : 32;
            size_t d_global[3] = { 64, (size_t)(M / 64), (size_t)CEIL_DIV(N, q80_ts) };
            backend_ctx->enqueue_ndrange_kernel(dk, 3, d_global, d_local, dst);

            if (q8_q_img != nullptr) {
                CL_CHECK(clReleaseMemObject(q8_q_img));
            }
            CL_CHECK(clReleaseMemObject(a_sub));
            return;
        }

        // Cooperative-K for the verify band, decided BEFORE the bin kernel so the
        // narrow widths can opt out of it. The ILA binary kernel below returns
        // unconditionally, which used to make the cooperative-K gate dead code on
        // any build that loads the blob -- and it is the faster kernel there:
        // X2-90, q8_0 m=4096 k=14336, us/run at ne1 2/3/4/5
        //     builtin base GEMM   2328  2324  2335  2316
        //     ILA binary kernel    728   732   753   764
        //     cooperative-K        478   479   481   482
        // The prefill launch is global{CEIL_DIV(N,8), CEIL_DIV(M,4)} local{2,128},
        // which at N=8 M=4096 is EIGHT workgroups for the whole GEMM; the
        // cooperative-K kernel keeps the same 4-rows-per-lane tiling and splits K
        // across 8 subgroups instead. Needs only M % 4 == 0: the row grid is rounded
        // up to a whole 64-lane workgroup and the trailing lanes are masked off at the
        // store, so the shapes whose M is 64 or 128 past a multiple of 256 -- every
        // large dense q8_0 tensor in Nemotron-H -- reach it instead of the binary kernel.
        // DEFAULT ON; opt out with GGML_OPENCL_Q80_GEMM_COK=0.
        static const char * q80_cok_env = getenv("GGML_OPENCL_Q80_GEMM_COK");
        static const bool q80_gemm_cok = (q80_cok_env == nullptr) || (atoi(q80_cok_env) != 0);
        const bool use_q80_cok = q80_gemm_cok
                              && backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_cok != nullptr
                              && N <= 8 && (M % 4 == 0);

        const bool have_a8 = (backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_bin != nullptr);

        if (!use_q80_cok && ggml_cl_mul_mat_a7_dp4a(backend_ctx, backend_ctx->mul_mat.a7_dp4a_q8_0, {
                { extra0_q8_0->q, CL_RG, CL_UNSIGNED_INT32, (size_t)M * K / 8 },
                { extra0_q8_0->d, CL_RG, CL_HALF_FLOAT,     (size_t)M * K / 64 } }, src0, src1, dst)) {
            return;
        }

        // A7 binary GEMM where the A8 one is absent; the verify band keeps the cooperative-K kernel.
        if (!have_a8 && backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_32b_trans_ila_a7_bin && M >= 64 && !use_q80_cok) {
            const int gemm_tile_n = 32;
            int N_pad = CEIL_DIV(N, gemm_tile_n) * gemm_tile_n;

            cl_mem a_img_a7  = nullptr;
            cl_mem b_src_sub = nullptr;
            cl_mem b_pad_sub = nullptr;
            cl_mem b_buf     = nullptr;

            img_fmt = { CL_R, CL_FLOAT };
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = (size_t)M * K / 4;
            img_desc.buffer      = extra0_q8_0->q;
            CL_CHECK((a_img_a7 = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            region.origin = offset1;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((b_src_sub = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
            if (N_pad == N) {
                b_buf = b_src_sub;
            } else {
                size_t padded_bytes = (size_t)K * N_pad * sizeof(float);
                backend_ctx->prealloc_act_trans.allocate(context, padded_bytes);
                region.origin = 0;
                region.size   = padded_bytes;
                CL_CHECK((b_pad_sub = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

                const float b_pad_zero = 0.0f;
                CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, b_pad_sub, &b_pad_zero, sizeof(float),
                                             0, padded_bytes, 0, NULL, NULL));
                CL_CHECK(clEnqueueCopyBuffer(backend_ctx->queue, b_src_sub, b_pad_sub, 0, 0, (size_t)K * N * sizeof(float), 0, NULL, NULL));
                b_buf = b_pad_sub;
            }

            img_fmt = { CL_R, CL_FLOAT };
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = (size_t)K * N_pad;
            img_desc.buffer      = b_buf;
            cl_mem b_img_a7;
            CL_CHECK((b_img_a7 = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            const int c_offset_for_kernel = (int)offsetd;

            int line_stride_B = K * (int)sizeof(float);
            int line_stride_C = M * (int)sizeof(float);

            kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_32b_trans_ila_a7_bin;
            cl_uint k_arg = 0;
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &a_img_a7));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q8_0->d));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &b_img_a7));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &offset1));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &c_offset_for_kernel));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_uint), &ne00));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_uint), &ne01));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &line_stride_B));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &line_stride_C));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &N));

            size_t local_work_size[3]  = { 64, 2, 4 };
            size_t m_tiles = (size_t)CEIL_DIV(M, 64);
            size_t global_y = ((m_tiles + 1) / 2) * 2;
            size_t global_work_size[3] = { 64, global_y, (size_t)CEIL_DIV(N_pad, 32) };
            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

            CL_CHECK(clReleaseMemObject(a_img_a7));
            CL_CHECK(clReleaseMemObject(b_img_a7));
            if (b_src_sub) {
                CL_CHECK(clReleaseMemObject(b_src_sub));
            }
            if (b_pad_sub) {
                CL_CHECK(clReleaseMemObject(b_pad_sub));
            }
            return;
        }

        // use bin kernel if available
        if (backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_bin && !use_q80_cok) {
            int K_pad = K;

            cl_mem b_sub_buf = nullptr;
            cl_mem d_sub_buf = nullptr;

            cl_mem a_img = nullptr;
            cl_mem s_img = nullptr;
            cl_mem b_img = nullptr;
            cl_mem d_img = nullptr;

            // subbuffer for activations
            region.origin = offset1;
            region.size = K_pad * N * sizeof(float);
            CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            // Create subbuffer and image1d_buffer for dst
            region.origin = offsetd;
            region.size = M * N * sizeof(float);
            CL_CHECK((d_sub_buf = clCreateSubBuffer((extrad->data_device), 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            // create an image for A
            img_fmt = { CL_R, CL_FLOAT};
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = M * K / 4;    // Divide by 4 for char -> float
            img_desc.buffer = extra0_q8_0->q;
            CL_CHECK((a_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            // create an image for Scale
            img_fmt = { CL_R, CL_HALF_FLOAT};
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = M * K / 32;    // Block size is 32
            img_desc.buffer = extra0_q8_0->d;
            CL_CHECK((s_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            // create an image for B from sub_buffer
            img_fmt = {CL_R, CL_FLOAT};
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = K_pad * N;
            img_desc.buffer = b_sub_buf;
            CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            // img for d
            img_fmt = {CL_R, CL_FLOAT};
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = M * N;
            img_desc.buffer = d_sub_buf;
            CL_CHECK((d_img = clCreateImage(context, CL_MEM_WRITE_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            // gemm
            kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_bin;

            bool layoutA_Mfirst = true;
            bool layoutS_Mfirst = true;
            bool layoutB_Nfirst = false;
            bool layoutC_Mfirst = true;

            cl_uint lineStrideMatrixAinBytes = layoutA_Mfirst ? M * 4 : K;                // int8
            cl_uint lineStrideMatrixSinBytes = layoutS_Mfirst ? M * 2 : (K / 32) * 2;     // fp16
            cl_uint lineStrideMatrixBinBytes = layoutB_Nfirst ? N * 4 : K_pad * 4;        // fp32
            cl_uint lineStrideMatrixCinBytes = layoutC_Mfirst ? M * 4 : N * 4;            // fp32

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem), &a_img));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem), &s_img));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem), &b_img));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(int),    &extra1->offset));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem), &d_img));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(int),    &extrad->offset));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),    &K));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),    &lineStrideMatrixAinBytes));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),    &lineStrideMatrixSinBytes));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),    &lineStrideMatrixBinBytes));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),    &lineStrideMatrixCinBytes));

            size_t global_work_size[] = { 64, (size_t)CEIL_DIV(M, 64), (size_t)CEIL_DIV(N, 64)};
            size_t local_work_size[]  = { 64, 2, 2 };

            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

            CL_CHECK(clReleaseMemObject(b_sub_buf));
            CL_CHECK(clReleaseMemObject(d_sub_buf));
            CL_CHECK(clReleaseMemObject(a_img));
            CL_CHECK(clReleaseMemObject(s_img));
            CL_CHECK(clReleaseMemObject(b_img));
            CL_CHECK(clReleaseMemObject(d_img));
            return;
        }

        cl_mem b_sub_buf = nullptr;
        cl_mem b_sub_buf_trans = nullptr;
        cl_mem b_img = nullptr;
        cl_mem b_img_trans = nullptr;

        // subbuffer for activations
        region.origin = offset1;
        region.size = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for activations
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // pad N to multiple of 8
        int extra_elements = N % 8;
        int padding = 0;
        if (extra_elements > 0){
            padding = 8 - extra_elements;
        }

        // subbuffer for transposed activations
        region.origin = 0;
        region.size = K * (N + padding) * sizeof(float)/2;
        backend_ctx->prealloc_act_trans.allocate(context, region.size);
        CL_CHECK((b_sub_buf_trans = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for transposed activations
        img_fmt = {CL_RGBA, CL_HALF_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * (N + padding) / 4;
        img_desc.buffer = b_sub_buf_trans;
        CL_CHECK((b_img_trans = clCreateImage(context, 0, &img_fmt, &img_desc, NULL, &err), err));

        // transpose activations
        int height_B = N/4;
        if (height_B == 0) {
            height_B = 1;
        }
        int width_B = K/4;
        int padded_height_B = (N + padding)/4;

        kernel = backend_ctx->mul_mat.kernel_transpose_32_16;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &b_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int),    &height_B));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int),    &width_B));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int),    &padded_height_B));

        size_t local_work_size_t[2] = { 1, 16 };
        size_t global_work_size_t[2] = { (size_t)width_B, (size_t)padded_height_B };
        backend_ctx->enqueue_ndrange_kernel(kernel, 2, global_work_size_t, local_work_size_t, dst);

        // gemm
        // Reachability probe. An A/B of this kernel once measured no change at any
        // width; the probe showed why -- the ILA binary branch above returned first,
        // so both arms ran the same kernel and the gate here was never evaluated.
        // Kept because the route still depends on the blob being present, the
        // transposed-weight path, and N <= 8 (wider goes to the dense dp4a).
        // GGML_OPENCL_Q80_COK_PROBE=1 prints the fork and the gate terms.
        if (getenv("GGML_OPENCL_Q80_COK_PROBE")) {
            static int n_q80_probe = 0;
            if (n_q80_probe < 24) {
                n_q80_probe++;
                fprintf(stderr, "[Q80-COK-PROBE] M=%d N=%d K=%d | env=%s kernel=%s "
                                "N<=8=%d M%%4==0=%d -> %s\n",
                        M, N, K, q80_cok_env ? q80_cok_env : "(unset)",
                        backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_cok ? "built" : "NULL",
                        N <= 8, (M % 4 == 0), use_q80_cok ? "COK" : "base_gemm");
                fflush(stderr);
            }
        }
        kernel = use_q80_cok ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_cok
                             : backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32;
        int padded_N = N + padding;

        CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q8_0->q));
        CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q8_0->d));
        CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel,  4, sizeof(int),      &K));
        CL_CHECK(clSetKernelArg(kernel,  5, sizeof(int),      &M));
        CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &padded_N));
        CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &N));
        CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &offsetd));

        size_t global_work_size[] = { (size_t)CEIL_DIV(N, 8), (size_t)CEIL_DIV(M, 4), 1 };
        size_t local_work_size[]  = { 2, 128, 1 };
        if (use_q80_cok) {
            // (64 lanes x 8 subgroups): each lane owns 4 rows, the subgroups split K.
            global_work_size[0] = (size_t)(CEIL_DIV(M / 4, 64) * 64);
            global_work_size[1] = (size_t)backend_ctx->q80_cok_nsg_eff;
            global_work_size[2] = 1;
            local_work_size[0]  = 64;
            local_work_size[1]  = (size_t)backend_ctx->q80_cok_nsg_eff;
            local_work_size[2]  = 1;
        }

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(b_img_trans));
        CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
        CL_CHECK(clReleaseMemObject(b_img));
        CL_CHECK(clReleaseMemObject(b_sub_buf));
    }
}
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS

// q5_K eight-column cok+dp4a (ne1 = 5..8), the q4_0 gate at the q5_K kernel's fixed
// four rows per lane and whole-superblock K. GGML_OPENCL_Q5K_COK8_DP4A=0 restores the f16 cok.
static bool ggml_cl_q5k_cok8_dp4a_on(const ggml_backend_opencl_context * backend_ctx,
                                     int64_t ne1, int64_t ne01, int64_t ne00) {
    static const char * const e = getenv("GGML_OPENCL_Q5K_COK8_DP4A");
    if (e && *e && atoi(e) == 0) {
        return false;
    }
    return backend_ctx->has_integer_dot_product
        && !(backend_ctx->gpu_family == GPU_FAMILY::ADRENO
             && backend_ctx->gen_level <= GEN_LEVEL_A7X)
        && !adreno_art_compiler_quirks(backend_ctx)
        && ne1 >= 5 && ne1 <= 8
        && (ne01 % 256) == 0
        && (ne00 % 256) == 0;
}



// The narrow cok+dp4a programs are built ON FIRST USE, not at load.
//
// Building them at load cost measurably on kernels that never touch this band: on an
// Adreno X2-90 the six programs (three types x two column widths) slowed q6_K ne1=2 by
// 6.5% and q5_K ne1=2 by 4.6% with nothing ever dispatched to them, while dispatching
// them was nearly free. A model outside the ne1 2..4 band paid the whole cost for a
// feature it never used. Building lazily also makes the opt-out genuinely free.
//
// Each builder runs at most once per context; the *_have_* accessors do the ensure and
// report whether the kernel exists, so the dispatch sites cannot forget to build.

// gemm_cok_q4_k_q8_1_dp4a (narrow-band q4_K GEMM, ne1 = 2..4)
static void ggml_cl_cok_build_q4k(ggml_backend_opencl_context * backend_ctx) {
    cl_int err;
    const std::string compile_opts = ggml_opencl_make_compile_opts(backend_ctx);
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_cok_q4_k_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_cok_q4_k_q8_1_dp4a.cl");
#endif
        // Debug bisect: 1 = launch geometry only, 2 = K loop without the reduction,
        // 3 = full kernel. Build-time, selected from the environment.
        int cok_stage = 3;
        if (const char * e = getenv("GGML_OPENCL_Q4K_COK_DP4A_STAGE")) { cok_stage = atoi(e); }
        int cok_rows = 4;
        if (const char * e = getenv("GGML_OPENCL_Q4K_COK_DP4A_ROWS")) { cok_rows = atoi(e); }
        // 4, not 8. The driver reports CL_KERNEL_WORK_GROUP_SIZE = 512 for this kernel and
        // accepts a 64x8 launch, then the reduction deadlocks -- bisected by construction:
        // with the reduction removed the same kernel completes 568 dispatches at 64x8, and
        // the full kernel completes at 64x4 and 64x2. ggml_cl_build_cok_program narrows
        // against that query and still selected 8. That query is a
        // MAXIMUM in any case, not an optimum: taking it maximises register demand per
        // workgroup and minimises how many can be resident, so it is tuned, not adopted.
        int nsg_req = 4;
        if (const char * e = getenv("GGML_OPENCL_Q4K_COK_DP4A_NSG")) { nsg_req = atoi(e); }
        int nsg_narrow = 8;
        if (const char * e = getenv("GGML_OPENCL_Q4K_COK_DP4A_NSGN")) { nsg_narrow = atoi(e); }

        // Two column widths. The band is ne1 = 2..8 and an 8-column lane computes 8
        // columns whatever ne1 is, so at ne1=2 six are discarded -- and that is where
        // the 8-column build loses worst. The 4-column build halves the accumulator and
        // dot registers and the work; the dispatch picks by ne1.
        int cok_kwide = 4;
        if (const char * e = getenv("GGML_OPENCL_Q4K_COK_DP4A_KWIDE")) { cok_kwide = atoi(e); }
        const std::string base_opts = compile_opts
            + " -DCOK_STAGE=" + std::to_string(cok_stage)
            + " -DCOK_ROWS="  + std::to_string(cok_rows)
            + " -DCOK_KWIDE=" + std::to_string(cok_kwide);
        // NSG is per column width, not global. The narrow builds hold far fewer live
        // values and run best at 8 (n4: 357 us against 510 at nsg 4, and against a
        // 368 us control); the 8-column build deadlocks at 8 and takes 4.
        // No 8-column build: the dispatch gate stops at ne1 4, so it could never run --
        // and each program build costs ~200 ms of startup, which is the arm's only
        // measurable end-to-end effect on a short run.
        for (int cols : {4, 2}) {
            int nsg_eff = nsg_narrow;
            cl_program prog = ggml_cl_build_cok_program(
                backend_ctx, kernel_src.c_str(),
                base_opts + " -DCOK_COLS=" + std::to_string(cols), nsg_eff, &nsg_eff);
            cl_kernel kk = clCreateKernel(prog, "kernel_gemm_cok_q4_k_q8_1_dp4a", &err);
            if (err != CL_SUCCESS) { kk = nullptr; }
            if (kk) {
                // PRIVATE MEM IS SCRATCH, NOT REGISTER COUNT: a kernel that keeps
                // everything in registers reports 0. Any nonzero figure here is spill
                // traffic on every access, so it is the number to tune against.
                cl_ulong pmc = 0, lmc = 0; size_t wgc = 0;
                clGetKernelWorkGroupInfo(kk, backend_ctx->device, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof(pmc), &pmc, NULL);
                clGetKernelWorkGroupInfo(kk, backend_ctx->device, CL_KERNEL_LOCAL_MEM_SIZE,   sizeof(lmc), &lmc, NULL);
                clGetKernelWorkGroupInfo(kk, backend_ctx->device, CL_KERNEL_WORK_GROUP_SIZE,  sizeof(wgc), &wgc, NULL);
                fprintf(stderr, "[COK-DP4A] rows=%d cols=%d nsg=%d  private=%5llu (spill) local=%6llu wg_cap=%4zu\n",
                        cok_rows, cols, nsg_eff, (unsigned long long)pmc,
                        (unsigned long long)lmc, wgc);
            }
            if      (cols == 8) { backend_ctx->mul_mat.kernel_gemm_cok_q4_k_q8_1_dp4a    = kk;
                                  backend_ctx->q4k_cok_dp4a_nsg_c8 = nsg_eff; }
            else if (cols == 4) { backend_ctx->mul_mat.kernel_gemm_cok_q4_k_q8_1_dp4a_c4 = kk;
                                  backend_ctx->q4k_cok_dp4a_nsg_narrow = nsg_eff; }
            else                { backend_ctx->mul_mat.kernel_gemm_cok_q4_k_q8_1_dp4a_c2 = kk;
                                  backend_ctx->q4k_cok_dp4a_nsg_c2 = nsg_eff; }
            backend_ctx->q4k_cok_dp4a_rows    = cok_rows;
            CL_CHECK(clReleaseProgram(prog));
        }
        fflush(stderr);
        GGML_LOG_INFO("ggml_opencl: q4_K cok+dp4a narrow GEMM %s (rows=%d COK_NSG=%d)\n",
                      backend_ctx->mul_mat.kernel_gemm_cok_q4_k_q8_1_dp4a_c4 ? "loaded" : "UNAVAILABLE",
                      backend_ctx->q4k_cok_dp4a_rows, backend_ctx->q4k_cok_dp4a_nsg_eff);
        // The same two builds over the bin (32b-transposed) plane, for q4_K weights that a
        // QPM kernel library keeps in that layout. Only the nibble fetch differs.
        for (int cols : {4, 2}) {
            int nsg_eff = nsg_narrow;
            cl_program prog = ggml_cl_build_cok_program(
                backend_ctx, kernel_src.c_str(),
                base_opts + " -DCOK_Q_BIN=1 -DCOK_COLS=" + std::to_string(cols), nsg_eff, &nsg_eff);
            if (prog == nullptr) { continue; }
            cl_kernel kk = clCreateKernel(prog, "kernel_gemm_cok_q4_k_q8_1_dp4a", &err);
            if (err != CL_SUCCESS) { kk = nullptr; }
            if (cols == 4) { backend_ctx->mul_mat.kernel_gemm_cok_q4_k_q8_1_dp4a_bin_c4 = kk; backend_ctx->q4k_cok_dp4a_bin_nsg_c4 = nsg_eff; }
            else           { backend_ctx->mul_mat.kernel_gemm_cok_q4_k_q8_1_dp4a_bin_c2 = kk; backend_ctx->q4k_cok_dp4a_bin_nsg_c2 = nsg_eff; }
            CL_CHECK(clReleaseProgram(prog));
        }
}

static bool ggml_cl_cok_have_q4k(ggml_backend_opencl_context * backend_ctx) {
    if (!backend_ctx->q4k_cok_built) {
        backend_ctx->q4k_cok_built = true;
        if (backend_ctx->has_integer_dot_product && ggml_cl_cok_dp4a_build_on()) {
            ggml_cl_cok_build_q4k(backend_ctx);
        }
    }
    return backend_ctx->mul_mat.kernel_gemm_cok_q4_k_q8_1_dp4a_c4 != nullptr;
}

// gemm_cok8_q5_k_q8_1_dp4a (q5_K, eight columns, ne1 = 5..8) and its activation quant.
// Built lazily like the q4_0 twin. GGML_OPENCL_Q5K_COK8_NSG sizes the build; the default
// is the exact fit of the X2-90 cap (256 = 4 waves at 736 B private): a request of 6 would
// be halved to 3 by the fit loop, which is 7% slower.
static void ggml_cl_cok_build_q5k_cok8(ggml_backend_opencl_context * backend_ctx) {
    cl_int err;
    const std::string compile_opts = ggml_opencl_make_compile_opts(backend_ctx);
#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string kernel_src {
        #include "gemm_cok8_q5_k_q8_1_dp4a.cl.h"
    };
#else
    const std::string kernel_src = read_file("gemm_cok8_q5_k_q8_1_dp4a.cl");
#endif
    int nsg = 4;
    if (const char * e = getenv("GGML_OPENCL_Q5K_COK8_NSG")) { nsg = atoi(e); }
    int nsg_eff = nsg;
    cl_program prog = ggml_cl_build_cok_program(backend_ctx, kernel_src.c_str(), compile_opts, nsg, &nsg_eff);
    if (prog == nullptr) { return; }
    cl_kernel kk = clCreateKernel(prog, "kernel_gemm_cok8_q5_k_q8_1_dp4a", &err);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "[COK8-DP4A-q5k] clCreateKernel FAILED err=%d\n", err);
        kk = nullptr;
    }
    cl_kernel kq = clCreateKernel(prog, "kernel_quant_a_q8_1_k4", &err);
    if (err != CL_SUCCESS) { kq = nullptr; }
    if (kk && kq) {
        cl_ulong pmc = 0, lmc = 0; size_t wgc = 0;
        clGetKernelWorkGroupInfo(kk, backend_ctx->device, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof(pmc), &pmc, NULL);
        clGetKernelWorkGroupInfo(kk, backend_ctx->device, CL_KERNEL_LOCAL_MEM_SIZE,   sizeof(lmc), &lmc, NULL);
        clGetKernelWorkGroupInfo(kk, backend_ctx->device, CL_KERNEL_WORK_GROUP_SIZE,  sizeof(wgc), &wgc, NULL);
        fprintf(stderr, "[COK8-DP4A-q5k] rows=4 cols=8 nsg=%d  private=%5llu (spill) local=%6llu wg_cap=%4zu\n",
                nsg_eff, (unsigned long long)pmc, (unsigned long long)lmc, wgc);
        fflush(stderr);
    }
    backend_ctx->mul_mat.kernel_gemm_cok8_q5_k_q8_1_dp4a = (kk && kq) ? kk : nullptr;
    backend_ctx->mul_mat.kernel_quant_a_q8_1_k4          = (kk && kq) ? kq : nullptr;
    if (kk && kq) {
        cl_kernel kb = clCreateKernel(prog, "kernel_gemm_cok8_q4_k_q8_1_dp4a_bin", &err);
        backend_ctx->mul_mat.kernel_gemm_cok8_q4_k_q8_1_dp4a_bin = (err == CL_SUCCESS) ? kb : nullptr;
        if (err != CL_SUCCESS) {
            fprintf(stderr, "[COK8-DP4A-q4k-bin] clCreateKernel FAILED err=%d\n", err);
        }
        cl_kernel kb5 = clCreateKernel(prog, "kernel_gemm_cok8_q5_k_q8_1_dp4a_bin", &err);
        backend_ctx->mul_mat.kernel_gemm_cok8_q5_k_q8_1_dp4a_bin = (err == CL_SUCCESS) ? kb5 : nullptr;
        if (err != CL_SUCCESS) {
            fprintf(stderr, "[COK8-DP4A-q5k-bin] clCreateKernel FAILED err=%d\n", err);
        }
    }
    backend_ctx->q5k_cok8_nsg = nsg_eff;
    CL_CHECK(clReleaseProgram(prog));
    GGML_LOG_INFO("ggml_opencl: q5_K cok8+dp4a GEMM %s (COK_NSG=%d)\n",
                  backend_ctx->mul_mat.kernel_gemm_cok8_q5_k_q8_1_dp4a ? "loaded" : "UNAVAILABLE", nsg_eff);
}

static bool ggml_cl_cok_have_q5k_cok8(ggml_backend_opencl_context * backend_ctx) {
    if (!backend_ctx->q5k_cok8_built) {
        backend_ctx->q5k_cok8_built = true;
        if (backend_ctx->has_integer_dot_product && ggml_cl_cok_dp4a_build_on()) {
            ggml_cl_cok_build_q5k_cok8(backend_ctx);
        }
    }
    return backend_ctx->mul_mat.kernel_gemm_cok8_q5_k_q8_1_dp4a != nullptr;
}

static bool ggml_cl_coopk_c8_image(
        ggml_backend_opencl_context * backend_ctx,
        ggml_cl_buffer & buffer,
        size_t bytes,
        cl_mem & image,
        cl_mem & image_buffer,
        size_t & image_bytes
) {
    if (bytes / 16 > backend_ctx->image_max_buffer_size) {
        return false;
    }
    if (image != nullptr && image_buffer == buffer.buffer && image_bytes >= bytes) {
        return true;
    }
    if (image != nullptr) {
        CL_CHECK(clReleaseMemObject(image));
        image = nullptr;
    }

    image_buffer = nullptr;
    image_bytes = 0;

    cl_image_format format = {CL_RGBA, CL_UNSIGNED_INT32};
    cl_image_desc desc = {};
    desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    desc.image_width = bytes / 16;
    desc.buffer = buffer.buffer;

    cl_int err;
    image = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &format, &desc, nullptr, &err);
    if (err != CL_SUCCESS) {
        image = nullptr;
        return false;
    }

    image_buffer = buffer.buffer;
    image_bytes = bytes;
    return true;
}

static int ggml_cl_coopk_ksplit(const ggml_backend_opencl_context * backend_ctx, int base_wg, int n_blocks) {
    const int cu = MAX(1, (int) backend_ctx->compute_units);
    int ksplit = 1;
    float best_eff = 0.0f;
    for (int k = 1; k <= MIN(8, n_blocks); ++k) {
        const int wg = base_wg * k;
        const int waves = CEIL_DIV(wg, cu);
        const float eff = (float) wg / (waves * cu);
        if (eff > best_eff + 0.06f) {
            best_eff = eff;
            ksplit = k;
        }
    }
    return ksplit;
}

// kernel_gemm_coopk_q4_k_q8_1_dp4a_tiled_c8 and its activation quant, built on first use.
// GGML_OPENCL_COOPK_Q4_K_TILED=0 turns it off.
static void ggml_cl_build_q4k_tiled_c8(ggml_backend_opencl_context * backend_ctx) {
    if (const char * e = getenv("GGML_OPENCL_COOPK_Q4_K_TILED")) {
        if (atoi(e) == 0) {
            return;
        }
    }
    cl_int err;
    // The four-column kernel on the X1E. GGML_OPENCL_COOPK_Q4_K_TILED_C4=0/1 forces it.
    static const char * c4_env = getenv("GGML_OPENCL_COOPK_Q4_K_TILED_C4");
    const bool c4 = c4_env ? atoi(c4_env) != 0 : backend_ctx->gen_level == GEN_LEVEL_X1E;
    const std::string compile_opts = ggml_opencl_make_compile_opts(backend_ctx) + (c4 ? " -DCOK_TILED_C4" : "");
#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string kernel_src {
        #include "gemm_coopk_q4_k_q8_1_dp4a_tiled_c8.cl.h"
    };
#else
    const std::string kernel_src = read_file("gemm_coopk_q4_k_q8_1_dp4a_tiled_c8.cl");
#endif
    int nsg_eff = backend_ctx->q4k_tiled_c8_nsg;
    cl_program prog = ggml_cl_build_cok_program(backend_ctx, kernel_src.c_str(), compile_opts,
        backend_ctx->q4k_tiled_c8_nsg, &nsg_eff, "COOPK_NSG");
    if (prog == nullptr) {
        return;
    }
    cl_kernel gemm = clCreateKernel(prog, "kernel_gemm_coopk_q4_k_q8_1_dp4a_tiled_c8", &err);
    if (err != CL_SUCCESS) {
        gemm = nullptr;
    }
    cl_kernel quant = clCreateKernel(prog, "kernel_quant_a_q8_1_k4", &err);
    if (err != CL_SUCCESS) {
        quant = nullptr;
    }
    cl_kernel gemm_c4 = nullptr;
    if (c4) {
        gemm_c4 = clCreateKernel(prog, "kernel_gemm_coopk_q4_k_q8_1_dp4a_tiled_c4", &err);
        if (err != CL_SUCCESS) {
            gemm_c4 = nullptr;
        }
    }
    CL_CHECK(clReleaseProgram(prog));
    if (gemm == nullptr || quant == nullptr || backend_ctx->get_kernel_workgroup_size(quant) < 64 ||
        backend_ctx->get_kernel_workgroup_size(gemm) < (size_t) 64 * nsg_eff) {
        if (gemm)    { CL_CHECK(clReleaseKernel(gemm)); }
        if (quant)   { CL_CHECK(clReleaseKernel(quant)); }
        if (gemm_c4) { CL_CHECK(clReleaseKernel(gemm_c4)); }
        return;
    }
    if (gemm_c4 != nullptr && backend_ctx->get_kernel_workgroup_size(gemm_c4) < (size_t) 64 * nsg_eff) {
        CL_CHECK(clReleaseKernel(gemm_c4));
        gemm_c4 = nullptr;
    }
    backend_ctx->mul_mat.kernel_gemm_coopk_q4_k_q8_1_dp4a_tiled_c4 = gemm_c4;
    backend_ctx->q4k_tiled_c8_nsg = nsg_eff;
    backend_ctx->mul_mat.kernel_gemm_coopk_q4_k_q8_1_dp4a_tiled_c8 = gemm;
    backend_ctx->mul_mat.kernel_quant_a_q8_1_k4_tiled_c8 = quant;
    GGML_LOG_INFO("ggml_opencl: tiled q4_K c8 int8 GEMM loaded (COOPK_NSG=%d)\n", nsg_eff);
}

static bool ggml_cl_have_q4k_tiled_c8(ggml_backend_opencl_context * backend_ctx) {
    if (!backend_ctx->q4k_tiled_c8_built) {
        backend_ctx->q4k_tiled_c8_built = true;
        if (backend_ctx->has_integer_dot_product) {
            ggml_cl_build_q4k_tiled_c8(backend_ctx);
        }
    }
    // Not the eight-column kernel on the Adreno X1-45: a 262144 x 2560 head takes 376 ms there against
    // 46 ms on the tiled f32 GEMM (X1-85: 20 against 22 ms). GGML_OPENCL_COOPK_Q4_K_TILED=1 forces it.
    static const char * e = getenv("GGML_OPENCL_COOPK_Q4_K_TILED");
    if (backend_ctx->mul_mat.kernel_gemm_coopk_q4_k_q8_1_dp4a_tiled_c4 == nullptr && !(e && atoi(e) != 0) &&
        strstr(backend_ctx->device_name.c_str(), "X1-45") != NULL) {
        return false;
    }
    return backend_ctx->mul_mat.kernel_gemm_coopk_q4_k_q8_1_dp4a_tiled_c8 != nullptr;
}

// kernel_gemm_coopk_q6_k_q8_1_dp4a_tiled_c8 and its activation quant, built on first use.
// Opt-in, GGML_OPENCL_COOPK_Q6_K_TILED=1: it takes 5..8 columns from the dp4a tiled GEMM.
static constexpr int q6k_tiled_c8_nsg = 4;

static void ggml_cl_build_q6k_tiled_c8(ggml_backend_opencl_context * backend_ctx) {
    if (ggml_cl_env_int("GGML_OPENCL_COOPK_Q6_K_TILED", 0) == 0) {
        return;
    }
    cl_int err;
    const std::string compile_opts = ggml_opencl_make_compile_opts(backend_ctx) +
        " -DCOOPK_NSG=" + std::to_string(q6k_tiled_c8_nsg);
#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string kernel_src {
        #include "gemm_coopk_q6_k_q8_1_dp4a_tiled_c8.cl.h"
    };
#else
    const std::string kernel_src = read_file("gemm_coopk_q6_k_q8_1_dp4a_tiled_c8.cl");
#endif
    cl_program prog = build_program_from_source_ex_cached(backend_ctx, kernel_src.c_str(), compile_opts,
        /*fatal=*/false, "q6_K tiled c8");
    if (prog == nullptr) {
        return;
    }
    cl_kernel gemm = clCreateKernel(prog, "kernel_gemm_coopk_q6_k_q8_1_dp4a_tiled_c8", &err);
    if (err != CL_SUCCESS) {
        gemm = nullptr;
    }
    cl_kernel quant = clCreateKernel(prog, "kernel_quant_a_q8_1_k4h", &err);
    if (err != CL_SUCCESS) {
        quant = nullptr;
    }
    CL_CHECK(clReleaseProgram(prog));
    if (gemm == nullptr || quant == nullptr || backend_ctx->get_kernel_workgroup_size(quant) < 64 ||
        backend_ctx->get_kernel_workgroup_size(gemm) < (size_t) 64 * q6k_tiled_c8_nsg) {
        if (gemm)  { CL_CHECK(clReleaseKernel(gemm)); }
        if (quant) { CL_CHECK(clReleaseKernel(quant)); }
        return;
    }
    backend_ctx->mul_mat.kernel_gemm_coopk_q6_k_q8_1_dp4a_tiled_c8 = gemm;
    backend_ctx->mul_mat.kernel_quant_a_q8_1_k4h_tiled_c8 = quant;
    GGML_LOG_INFO("ggml_opencl: tiled q6_K c8 int8 GEMM loaded\n");
}

static bool ggml_cl_have_q6k_tiled_c8(ggml_backend_opencl_context * backend_ctx) {
    if (!backend_ctx->q6k_tiled_c8_built) {
        backend_ctx->q6k_tiled_c8_built = true;
        if (backend_ctx->has_integer_dot_product) {
            ggml_cl_build_q6k_tiled_c8(backend_ctx);
        }
    }
    return backend_ctx->mul_mat.kernel_gemm_coopk_q6_k_q8_1_dp4a_tiled_c8 != nullptr;
}

// int8 c8 GEMM for a tiled (use_q4k_tiled / use_q6k_tiled) vocab weight at verify widths:
// quantize the columns to q8_1, then the GEMM. ds_rows is the half8 rows per 32-K block.
static bool ggml_cl_mul_mat_coopk_tiled_c8(ggml_backend_opencl_context * backend_ctx, cl_kernel gemm, cl_kernel gemm_c4, cl_kernel quant,
                                           size_t nsg, int ds_rows, const cl_mem (&w)[4], cl_uchar mask,
                                           int min_n_default, const ggml_tensor * src0, const ggml_tensor * src1,
                                           ggml_tensor * dst) {
    if (gemm == nullptr || quant == nullptr) {
        return false;
    }

    static const int min_n_env = [] {
        const char * env = getenv("GGML_OPENCL_TILED_C8_MIN_N");
        return env && *env ? atoi(env) : 0;
    }();
    static const int ksplit_env = [] {
        const char * env = getenv("GGML_OPENCL_TILED_C8_KSPLIT");
        return env && *env ? atoi(env) : 0;
    }();

    const int M = src0->ne[1];
    const int K = src0->ne[0];
    const int N = dst->ne[1];
    const int min_n = min_n_env > 0 ? min_n_env : min_n_default;

    if (N < min_n || N > 8 || M % 64 != 0 || K % 256 != 0 ||
        (int64_t) M * K / 8 > INT_MAX || src1->ne[0] != K || src1->ne[1] != N ||
        src0->ne[2] != 1 || src0->ne[3] != 1 || src0->view_src != nullptr ||
        src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1 ||
        !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }

    cl_context context = backend_ctx->context;

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int kb = K / 32;
    const size_t qa_bytes = (size_t)8 * K;
    const size_t ds_bytes = (size_t)8 * ds_rows * kb * sizeof(cl_half);

    backend_ctx->prealloc_moe_qa.allocate(context, qa_bytes);
    backend_ctx->prealloc_moe_da.allocate(context, ds_bytes);

    if (!ggml_cl_coopk_c8_image(backend_ctx, backend_ctx->prealloc_moe_qa, qa_bytes,
                                backend_ctx->coopk_c8_qa_image, backend_ctx->coopk_c8_qa_buffer, backend_ctx->coopk_c8_qa_image_bytes) ||
        !ggml_cl_coopk_c8_image(backend_ctx, backend_ctx->prealloc_moe_da, ds_bytes,
                                backend_ctx->coopk_c8_ds_image, backend_ctx->coopk_c8_ds_buffer, backend_ctx->coopk_c8_ds_image_bytes)) {
        return false;
    }

    const int n_blocks = N * kb;

    CL_CHECK(clSetKernelArg(quant, 0, sizeof(cl_mem), &extra1->data_device));
    CL_CHECK(clSetKernelArg(quant, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
    CL_CHECK(clSetKernelArg(quant, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
    CL_CHECK(clSetKernelArg(quant, 3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(quant, 4, sizeof(int), &n_blocks));
    CL_CHECK(clSetKernelArg(quant, 5, sizeof(int), &kb));

    size_t quant_local[] = {64};
    size_t quant_global[] = {(size_t)8 * kb};
    backend_ctx->enqueue_ndrange_kernel(quant, 1, quant_global, quant_local, dst);

    int ksplit = ggml_cl_coopk_ksplit(backend_ctx, CEIL_DIV(M / 64, 4), kb);
    if (ksplit_env > 0) {
        ksplit = ksplit_env;
    }
    ksplit = std::min(ksplit, std::max(1, (K / 256) / (int)nsg));
    if (backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32 == nullptr) {
        ksplit = 1;
    }

    cl_mem out = extrad->data_device;
    cl_ulong out_offset = offsetd;

    if (ksplit > 1) {
        backend_ctx->prealloc_splitk_partial.allocate(context, (size_t)ksplit * M * N * sizeof(float));
        out = backend_ctx->prealloc_splitk_partial.buffer;
        out_offset = 0;
    }

    // four columns per pass when the four-column kernel is there
    if (gemm_c4 != nullptr) {
        gemm = gemm_c4;
    }
    CL_CHECK(clSetKernelArg(gemm,  0, sizeof(cl_mem), &w[0]));
    CL_CHECK(clSetKernelArg(gemm,  1, sizeof(cl_mem), &w[1]));
    CL_CHECK(clSetKernelArg(gemm,  2, sizeof(cl_mem), &w[2]));
    CL_CHECK(clSetKernelArg(gemm,  3, sizeof(cl_mem), &w[3]));
    CL_CHECK(clSetKernelArg(gemm,  4, sizeof(cl_mem), &backend_ctx->coopk_c8_qa_image));
    CL_CHECK(clSetKernelArg(gemm,  5, sizeof(cl_mem), &backend_ctx->coopk_c8_ds_image));
    CL_CHECK(clSetKernelArg(gemm,  6, sizeof(cl_mem), &out));
    CL_CHECK(clSetKernelArg(gemm,  7, sizeof(cl_ulong), &out_offset));
    CL_CHECK(clSetKernelArg(gemm,  8, sizeof(int), &M));
    CL_CHECK(clSetKernelArg(gemm,  9, sizeof(int), &K));
    CL_CHECK(clSetKernelArg(gemm, 10, sizeof(int), &N));
    CL_CHECK(clSetKernelArg(gemm, 11, sizeof(cl_uchar), &mask));
    CL_CHECK(clSetKernelArg(gemm, 12, sizeof(int), &ksplit));

    // four 64-row tiles per workgroup
    size_t local[] = {64, nsg, 1};
    size_t global[] = {(size_t)CEIL_DIV(M / 64, 4) * 64, nsg * ksplit, 1};
    if (gemm_c4 != nullptr) {
        for (int col0 = 0; col0 < N; col0 += 4) {
            CL_CHECK(clSetKernelArg(gemm, 13, sizeof(int), &col0));
            backend_ctx->enqueue_ndrange_kernel(gemm, 3, global, local, dst);
        }
    } else {
        backend_ctx->enqueue_ndrange_kernel(gemm, 3, global, local, dst);
    }

    if (ksplit > 1) {
        const int rows = M * N;
        cl_kernel reduce = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
        CL_CHECK(clSetKernelArg(reduce, 0, sizeof(cl_mem), &out));
        CL_CHECK(clSetKernelArg(reduce, 1, sizeof(cl_mem), &extrad->data_device));
        CL_CHECK(clSetKernelArg(reduce, 2, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(reduce, 3, sizeof(int), &rows));
        CL_CHECK(clSetKernelArg(reduce, 4, sizeof(int), &ksplit));
        size_t reduce_local[] = {64};
        size_t reduce_global[] = {(size_t)CEIL_DIV(rows, 64) * 64};
        backend_ctx->enqueue_ndrange_kernel(reduce, 1, reduce_global, reduce_local, dst);
    }
    return true;
}

// Time estimate for a decode GEMV grid of n_wg workgroups of waves_per_wg waves,
// in units of one workgroup's run when bandwidth is not the limit. The workgroups
// are spread over the resident slots, not just the compute units: a unit holds
// about 16 waves of these kernels, so a grid that overflows the slots by a little
// runs a second, mostly idle round (60 workgroups of 4 waves on the X2-85's 12
// units, 80 on the X2-90's 16, were both slower than no split). A round with more
// than 8 waves per unit is bandwidth-bound, so its time grows with its waves.
static float ggml_cl_gemv_rounds(const ggml_backend_opencl_context * backend_ctx, int n_wg, int waves_per_wg) {
    const int cu       = MAX(1, (int) backend_ctx->compute_units);
    const int resident = cu * MAX(1, 16 / waves_per_wg);
    float t = 0.0f;
    for (int left = n_wg; left > 0; left -= resident) {
        t += MAX(1.0f, (float) (MIN(left, resident) * waves_per_wg) / (cu * 8));
    }
    return t;
}

// K slices for a decode GEMV of base_wg workgroups: the fastest estimate, the
// largest on a tie (bandwidth-bound grids tie, and measure best with more slices).
// The env (a slice count, 1 = no split) overrides it.
static int ggml_cl_gemv_ksplit(const ggml_backend_opencl_context * backend_ctx, int base_wg, int waves_per_wg,
                               int max_ksplit, const char * env) {
    const char * e = env ? std::getenv(env) : nullptr;
    if (e && e[0] != '\0') {
        return MAX(1, MIN(max_ksplit, atoi(e)));
    }
    int   best   = 1;
    float best_t = ggml_cl_gemv_rounds(backend_ctx, base_wg, waves_per_wg);
    for (int k : {2, 3, 4, 6, 8}) {
        if (k > max_ksplit) {
            break;
        }
        const float t = ggml_cl_gemv_rounds(backend_ctx, base_wg * k, waves_per_wg) / k;
        if (t <= best_t * 1.001f) {
            best   = k;
            best_t = t;
        }
    }
    return best;
}

// Subgroups per workgroup (= K-split) of the four-row q4_K bin decode GEMVs: 12 up to
// 4096 rows, 6 above, capped by the kernel's max workgroup. GGML_OPENCL_Q4K_BIN_R4_NSG
// overrides.
static size_t ggml_cl_q4_k_bin_r4_nsg(const ggml_backend_opencl_context * backend_ctx, cl_kernel kernel, int m) {
    static const int env = [] {
        const char * e = getenv("GGML_OPENCL_Q4K_BIN_R4_NSG");
        return e ? atoi(e) : 0;
    }();
    size_t nsg = env > 0 ? (size_t) env : (m <= 4096 ? 12 : 6);
    const size_t maxwg = backend_ctx->get_kernel_workgroup_size(kernel);
    while (nsg > 1 && 64 * nsg > maxwg) { nsg--; }
    return nsg;
}

static void ggml_cl_mul_mat_q4_k_f32_adreno_ila(ggml_backend_t backend, const ggml_tensor * src0,
                                                const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl_q4_K * extra0_q4_k = (ggml_tensor_extra_cl_q4_K *)src0->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];

    const int ne1 = dst->ne[1];

    GGML_ASSERT(ne00 % ggml_blck_size(src0->type) == 0);

    cl_context context = backend_ctx->context;
    cl_kernel kernel;

    cl_int              err;
    cl_image_format     img_fmt;
    cl_image_desc       img_desc;
    cl_buffer_region    region;

    int M = ne01;
    int N = ne1;
    int K = ne00;

    // Speculative-verify widths (2..8) on a weight in the bin layout. The bin GEMM pads such
    // a batch to its 32/64-column tile; this backend's cooperative-K kernel takes it as is,
    // and its bin-layout twin reads the same texture the bin GEMV uses. X2-90, gemma-4-E4B
    // Q4_K_M with MTP k=7: see the commit. GGML_OPENCL_Q4_K_BIN_COK=0 sends these widths to
    // the bin GEMM.
    // Speculative-verify widths 2..4 on the bin layout: the int8 cooperative-K GEMM this
    // backend runs there for the noshuffle layout, built over the bin plane. Same gate, same
    // host sequence. GGML_OPENCL_Q4_K_BIN_DP4AN=0 leaves these widths to the f16 kernel below.
    static const bool bin_dp4an_off = ggml_cl_env_flag_zero("GGML_OPENCL_Q4_K_BIN_DP4AN");
    // Narrowest width the eight-column kernel below takes (GGML_OPENCL_Q4_K_BIN_COK8_MINN);
    // widths under it stay here. 2 on the X2-90: the eight-column kernel at widths 2..4 beats
    // these kernels by 9-27% on gemma-4-E4B Q4_K_M although it computes all eight columns.
    // Other parts keep 5 until measured.
    static const int bin_cok8_minn = ggml_cl_env_int("GGML_OPENCL_Q4_K_BIN_COK8_MINN",
        backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E ? 2 : 5);
    const bool a7_few_tokens = ggml_cl_a7_dp4a_few_tokens(backend_ctx, backend_ctx->mul_mat.a7_dp4a_q4_K);
    if (!bin_dp4an_off && ne1 >= 2 && ne1 <= (a7_few_tokens ? 2 : 4) && ne1 < bin_cok8_minn &&
        ggml_cl_cok_have_q4k(backend_ctx) &&   // builds on first use; sets q4k_cok_dp4a_rows
        ggml_cl_cok_dp4a_narrow_on(backend_ctx, ne1, ne01, ne00, backend_ctx->q4k_cok_dp4a_rows) &&
        ((ne1 <= 2) ? backend_ctx->mul_mat.kernel_gemm_cok_q4_k_q8_1_dp4a_bin_c2
                    : backend_ctx->mul_mat.kernel_gemm_cok_q4_k_q8_1_dp4a_bin_c4) != nullptr) {
        cl_mem b_sub_buf = nullptr;
        region.origin = offset1;
        region.size   = (size_t)K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        const int    cok_w    = (ne1 <= 2) ? 2 : 4;
        const size_t qa_bytes = (size_t)cok_w * K * sizeof(cl_char);
        const size_t nb       = (size_t)cok_w * (K / 32);
        const size_t qa_was = backend_ctx->prealloc_moe_qa.size;
        const size_t da_was = backend_ctx->prealloc_moe_da.size;
        backend_ctx->prealloc_moe_qa.allocate(context, qa_bytes);
        backend_ctx->prealloc_moe_da.allocate(context, nb * sizeof(cl_half));
        backend_ctx->prealloc_moe_sa.allocate(context, nb * sizeof(cl_half));
        if (backend_ctx->prealloc_moe_qa.size != qa_was) {
            const cl_char z8 = 0;
            CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, backend_ctx->prealloc_moe_qa.buffer,
                                         &z8, sizeof(z8), 0, backend_ctx->prealloc_moe_qa.size, 0, NULL, NULL));
        }
        if (backend_ctx->prealloc_moe_da.size != da_was) {
            const cl_half z16 = 0;
            CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, backend_ctx->prealloc_moe_da.buffer,
                                         &z16, sizeof(z16), 0, backend_ctx->prealloc_moe_da.size, 0, NULL, NULL));
            CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, backend_ctx->prealloc_moe_sa.buffer,
                                         &z16, sizeof(z16), 0, backend_ctx->prealloc_moe_sa.size, 0, NULL, NULL));
        }

        cl_int tbq = (cl_int)((size_t)N * (K / 32));
        cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
        CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &b_sub_buf));
        CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
        CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
        CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
        CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tbq));
        size_t q_local[1]  = { 64 };
        size_t q_global[1] = { (size_t)((((size_t)tbq + 63) / 64) * 64) };
        backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

        cl_kernel ck = (ne1 <= 2) ? backend_ctx->mul_mat.kernel_gemm_cok_q4_k_q8_1_dp4a_bin_c2
                                  : backend_ctx->mul_mat.kernel_gemm_cok_q4_k_q8_1_dp4a_bin_c4;
        const int cok_nsg_sel = (ne1 <= 2) ? backend_ctx->q4k_cok_dp4a_bin_nsg_c2
                                           : backend_ctx->q4k_cok_dp4a_bin_nsg_c4;
        const cl_uchar mask_d6 = 0x3F, mask_d4 = 0x0F, mask_hi2 = 0xC0;
        CL_CHECK(clSetKernelArg(ck,  0, sizeof(cl_mem),   &extra0_q4_k->q));
        CL_CHECK(clSetKernelArg(ck,  1, sizeof(cl_mem),   &extra0_q4_k->s));
        CL_CHECK(clSetKernelArg(ck,  2, sizeof(cl_mem),   &extra0_q4_k->d));
        CL_CHECK(clSetKernelArg(ck,  3, sizeof(cl_mem),   &extra0_q4_k->dm));
        CL_CHECK(clSetKernelArg(ck,  4, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
        CL_CHECK(clSetKernelArg(ck,  5, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
        CL_CHECK(clSetKernelArg(ck,  6, sizeof(cl_mem),   &backend_ctx->prealloc_moe_sa.buffer));
        CL_CHECK(clSetKernelArg(ck,  7, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(ck,  8, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(ck,  9, sizeof(cl_int),   &ne01));
        const cl_int clamp_n = cok_w;
        CL_CHECK(clSetKernelArg(ck, 10, sizeof(cl_int),   &clamp_n));
        CL_CHECK(clSetKernelArg(ck, 11, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(ck, 12, sizeof(cl_int),   &ne1));
        CL_CHECK(clSetKernelArg(ck, 13, sizeof(cl_uchar), &mask_d6));
        CL_CHECK(clSetKernelArg(ck, 14, sizeof(cl_uchar), &mask_d4));
        CL_CHECK(clSetKernelArg(ck, 15, sizeof(cl_uchar), &mask_hi2));

        const size_t cok_nsg = (size_t)cok_nsg_sel;
        size_t c_local[3]  = { 64, cok_nsg, 1 };
        size_t c_global[3] = { (size_t)(ne01 / backend_ctx->q4k_cok_dp4a_rows), cok_nsg, 1 };
        backend_ctx->enqueue_ndrange_kernel(ck, 3, c_global, c_local, dst);

        CL_CHECK(clReleaseMemObject(b_sub_buf));
        return;
    }

    // Widths 5..8 on the bin layout: the eight-column int8 cooperative-K GEMM this backend
    // runs for q5_K, over the bin plane (the f16 kernel below reads it 1.03-1.09x slower
    // than the noshuffle kernel reads its own layout). GGML_OPENCL_Q4_K_BIN_COK8=0 keeps
    // the f16 kernel.
    static const bool bin_cok8_off = ggml_cl_env_flag_zero("GGML_OPENCL_Q4_K_BIN_COK8");
    if (!a7_few_tokens && !bin_cok8_off && ne1 >= MIN(bin_cok8_minn, 5) && ne1 >= 2 && ne1 <= 8 &&
        ggml_cl_q5k_cok8_dp4a_on(backend_ctx, 5, ne01, ne00) &&
        ggml_cl_cok_have_q5k_cok8(backend_ctx) &&
        backend_ctx->mul_mat.kernel_gemm_cok8_q4_k_q8_1_dp4a_bin != nullptr) {
        cl_mem b_sub_buf = nullptr;
        region.origin = offset1;
        region.size   = (size_t)K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        const int kb8  = K / 32;
        const int nsg8 = backend_ctx->q5k_cok8_nsg;
        backend_ctx->prealloc_moe_qa.allocate(context, (size_t)8 * K * sizeof(cl_char));
        backend_ctx->prealloc_moe_da.allocate(context, (size_t)16 * kb8 * sizeof(cl_half));
        ggml_cl_cok8_view(context, backend_ctx->prealloc_moe_qa, backend_ctx->q40_cok8_qa_img, backend_ctx->q40_cok8_qa_img_buf);
        ggml_cl_cok8_view(context, backend_ctx->prealloc_moe_da, backend_ctx->q40_cok8_da_img, backend_ctx->q40_cok8_da_img_buf);

        const cl_int tbq8 = (cl_int)(ne1 * kb8);
        const cl_int kb8_arg = (cl_int)kb8;
        cl_kernel qk8 = backend_ctx->mul_mat.kernel_quant_a_q8_1_k4;
        CL_CHECK(clSetKernelArg(qk8, 0, sizeof(cl_mem), &b_sub_buf));
        CL_CHECK(clSetKernelArg(qk8, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
        CL_CHECK(clSetKernelArg(qk8, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
        CL_CHECK(clSetKernelArg(qk8, 3, sizeof(cl_int), &tbq8));
        CL_CHECK(clSetKernelArg(qk8, 4, sizeof(cl_int), &kb8_arg));
        size_t q8_local[1]  = { 64 };
        size_t q8_global[1] = { (size_t)((((size_t)tbq8 + 63) / 64) * 64) };
        backend_ctx->enqueue_ndrange_kernel(qk8, 1, q8_global, q8_local, dst);

        const int base_wg8 = ne01 / 256;
        int ksplit8 = ggml_opencl_cok_ksplit(backend_ctx, base_wg8, kb8);
        // A K-split set for the noshuffle q4_K dp4a GEMM (GGML_OPENCL_Q4K_DP4A_KSPLIT, part of a
        // speculative-decode config) applies to its bin-layout counterpart too: muse-glimmer's
        // verify pass at widths 6..8 and depth 3584, X2-90, 192.2 -> 189.6 ms with it.
        static const int q4k_bin_ksplit_env = []{
            const char * e = getenv("GGML_OPENCL_Q4K_DP4A_KSPLIT"); return e ? atoi(e) : 0;
        }();
        if (q4k_bin_ksplit_env > 0) { ksplit8 = MIN(q4k_bin_ksplit_env, kb8); }
        cl_mem   out8   = extrad->data_device;
        cl_ulong outoff = offsetd;
        if (ksplit8 > 1) {
            backend_ctx->prealloc_splitk_partial.allocate(
                context, (size_t)ksplit8 * (size_t)ne01 * (size_t)ne1 * sizeof(float));
            out8   = backend_ctx->prealloc_splitk_partial.buffer;
            outoff = 0;
        }

        const cl_uchar mask_d6 = 0x3F, mask_d4 = 0x0F, mask_hi2 = 0xC0;
        const cl_int ksplit8_arg = ksplit8;
        cl_kernel ck8 = backend_ctx->mul_mat.kernel_gemm_cok8_q4_k_q8_1_dp4a_bin;
        int ai = 0;
        CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &extra0_q4_k->q));
        CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &extra0_q4_k->s));
        CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &extra0_q4_k->d));
        CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &extra0_q4_k->dm));
        CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &backend_ctx->q40_cok8_qa_img));
        CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &backend_ctx->q40_cok8_da_img));
        CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &out8));
        CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_ulong), &outoff));
        CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_int),   &ne01));
        CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_int),   &ne1));
        CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_uchar), &mask_d6));
        CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_uchar), &mask_d4));
        CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_uchar), &mask_hi2));
        CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_int),   &ksplit8_arg));

        size_t c8_local[3]  = { 64, (size_t)nsg8, 1 };
        size_t c8_global[3] = { (size_t)(ne01 / 4), (size_t)(nsg8 * ksplit8), 1 };
        backend_ctx->enqueue_ndrange_kernel(ck8, 3, c8_global, c8_local, dst);

        if (ksplit8 > 1) {
            const cl_int rows_r = (cl_int)(ne01 * ne1);
            cl_kernel kr = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
            CL_CHECK(clSetKernelArg(kr, 0, sizeof(cl_mem),   &out8));
            CL_CHECK(clSetKernelArg(kr, 1, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kr, 2, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kr, 3, sizeof(cl_int),   &rows_r));
            CL_CHECK(clSetKernelArg(kr, 4, sizeof(cl_int),   &ksplit8_arg));
            size_t lr[3] = {64, 1, 1};
            size_t gr[3] = {(size_t)CEIL_DIV(rows_r, 64) * 64, 1, 1};
            backend_ctx->enqueue_ndrange_kernel(kr, 3, gr, lr, dst);
        }

        CL_CHECK(clReleaseMemObject(b_sub_buf));
        return;
    }

    static const bool bin_cok_off = ggml_cl_env_flag_zero("GGML_OPENCL_Q4_K_BIN_COK");
    const bool use_bin_cok = !a7_few_tokens && !bin_cok_off && ne1 >= 2 && ne1 <= 8 && (M % 4) == 0 &&
                             (size_t)M * (size_t)K / 32 <= backend_ctx->image_max_buffer_size &&
                             backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_wimg_nr_bin != nullptr &&
                             backend_ctx->mul_mat.kernel_transpose_32_16 != nullptr;
    if (use_bin_cok) {
        cl_mem b_sub_buf = nullptr, b_img = nullptr, b_sub_buf_trans = nullptr, b_img_trans = nullptr;

        region.origin = offset1;
        region.size   = (size_t)K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        img_fmt = { CL_RGBA, CL_FLOAT };
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = (size_t)K * N / 4;
        img_desc.buffer      = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // f16, N-major, N padded to 8 -- the activation layout the cok kernels read
        const int padded_N = 8;
        region.origin = 0;
        region.size   = (size_t)K * padded_N * sizeof(cl_half);
        backend_ctx->prealloc_act_trans.allocate(context, region.size);
        CL_CHECK((b_sub_buf_trans = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
        img_fmt = { CL_RGBA, CL_HALF_FLOAT };
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = (size_t)K * padded_N / 4;
        img_desc.buffer      = b_sub_buf_trans;
        CL_CHECK((b_img_trans = clCreateImage(context, 0, &img_fmt, &img_desc, NULL, &err), err));

        int height_B = N / 4;
        if (height_B == 0) {
            height_B = 1;
        }
        int width_B = K / 4;
        int padded_height_B = padded_N / 4;
        cl_kernel tk = backend_ctx->mul_mat.kernel_transpose_32_16;
        CL_CHECK(clSetKernelArg(tk, 0, sizeof(cl_mem), &b_img));
        CL_CHECK(clSetKernelArg(tk, 1, sizeof(cl_mem), &b_img_trans));
        CL_CHECK(clSetKernelArg(tk, 2, sizeof(int),    &height_B));
        CL_CHECK(clSetKernelArg(tk, 3, sizeof(int),    &width_B));
        CL_CHECK(clSetKernelArg(tk, 4, sizeof(int),    &padded_height_B));
        size_t t_local[2]  = { 1, 16 };
        size_t t_global[2] = { (size_t)width_B, (size_t)padded_height_B };
        backend_ctx->enqueue_ndrange_kernel(tk, 2, t_global, t_local, dst);

        const cl_uchar mask_d6 = 0x3F, mask_d4 = 0x0F, mask_hi2 = 0xC0;
        // How the weight is read depends on the launch width (X2-90, test-backend-ops perf,
        // widths 5..8): one RGBA32UI texel per four rows wins while the ne01/256 workgroups
        // fit in one wave on the compute units (m=1024: 1.03x the noshuffle kernel against
        // 1.11x), four R32UI reads win above it (m >= 6144: 1.06-1.09x against 1.24-1.27x).
        // The narrow-K-split program the noshuffle kernel switches to there loses on this
        // layout (1.37-1.44x) and is not used.
        // GGML_OPENCL_Q4_K_BIN_COK_READ = 1 (RGBA) / 2 (R32) forces the read, for A/B.
        static const int bin_cok_read = ggml_cl_env_int("GGML_OPENCL_Q4_K_BIN_COK_READ", 0);
        const bool wide = backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_wimg_nr_bin_r32 != nullptr &&
                          (bin_cok_read == 2 ||
                           (bin_cok_read == 0 && backend_ctx->compute_units > 0 &&
                            (size_t)ne01 / 256 > (size_t)backend_ctx->compute_units));
        cl_mem q_img4 = nullptr;
        if (!wide) {
            img_fmt = { CL_RGBA, CL_UNSIGNED_INT32 };
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = (size_t)M * K / 32;
            img_desc.buffer      = extra0_q4_k->q;
            CL_CHECK((q_img4 = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));
        }
        kernel = wide ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_wimg_nr_bin_r32
                      : backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_wimg_nr_bin;
        CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   wide ? &extra0_q4_k->q_img : &q_img4));
        CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q4_k->s));
        CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0_q4_k->d));
        CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra0_q4_k->dm));
        CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_int),   &ne01));
        CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_int),   &padded_N));
        CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_int),   &ne1));
        CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_uchar), &mask_d6));
        CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_uchar), &mask_d4));
        CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_uchar), &mask_hi2));

        const size_t nsg = (size_t)backend_ctx->q4k_cok_nsg;
        size_t local_work_size[3]  = { 64, nsg, 1 };
        size_t global_work_size[3] = { (size_t)(ne01 / 4), nsg, 1 };
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        if (q_img4) {
            CL_CHECK(clReleaseMemObject(q_img4));
        }
        CL_CHECK(clReleaseMemObject(b_img_trans));
        CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
        CL_CHECK(clReleaseMemObject(b_img));
        CL_CHECK(clReleaseMemObject(b_sub_buf));
        return;
    }

    if (ne1 == 1) {
        cl_mem b_sub_buf = nullptr;
        cl_mem b_img     = nullptr;

        region.origin = offset1;
        region.size   = (size_t)K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        img_fmt = { CL_RGBA, CL_FLOAT };
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = (size_t)K * N / 4;
        img_desc.buffer      = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // Split K across workgroups where the output alone cannot fill the GPU: the same
        // rule and slice counts as this backend's noshuffle q4_K GEMV (X2E, m <= 2560).
        // The A8X parts (840/850) take the same rule.
        static const bool bin_splitk_off = ggml_cl_env_flag_zero("GGML_OPENCL_Q4_K_BIN_SPLITK");
        static const int  q4k_bin_split_maxm = []{ const char * e = getenv("GGML_OPENCL_Q4_K_BIN_SPLITK_MAXM"); return e ? atoi(e) : 0; }();
        static const int  q4k_bin_split_k    = []{ const char * e = getenv("GGML_OPENCL_Q4_K_BIN_SPLITK_K");    return e ? atoi(e) : 0; }();
        const bool q4k_bin_split_gen = backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E ||
                                       backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X;
        if (!bin_splitk_off && q4k_bin_split_gen && ne01 <= (q4k_bin_split_maxm > 0 ? q4k_bin_split_maxm : 2560) &&
            backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_32b_trans_splitk != nullptr) {
            const cl_int ksplit = q4k_bin_split_k > 0 ? q4k_bin_split_k : ((ne01 <= 512) ? 8 : 4);
            backend_ctx->prealloc_splitk_partial.allocate(context, (size_t)ksplit * ne01 * sizeof(float));
            cl_mem partial = backend_ctx->prealloc_splitk_partial.buffer;

            cl_kernel ks = backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_32b_trans_splitk;
            CL_CHECK(clSetKernelArg(ks, 0, sizeof(cl_mem), &extra0_q4_k->q_img));
            CL_CHECK(clSetKernelArg(ks, 1, sizeof(cl_mem), &extra0_q4_k->d));
            CL_CHECK(clSetKernelArg(ks, 2, sizeof(cl_mem), &extra0_q4_k->dm));
            CL_CHECK(clSetKernelArg(ks, 3, sizeof(cl_mem), &extra0_q4_k->s));
            CL_CHECK(clSetKernelArg(ks, 4, sizeof(cl_mem), &b_img));
            CL_CHECK(clSetKernelArg(ks, 5, sizeof(cl_mem), &partial));
            CL_CHECK(clSetKernelArg(ks, 6, sizeof(cl_int), &ne00));
            CL_CHECK(clSetKernelArg(ks, 7, sizeof(cl_int), &ne01));
            CL_CHECK(clSetKernelArg(ks, 8, sizeof(cl_int), &ksplit));
            size_t lsk[3] = { 64, 8, 1 };
            size_t gsk[3] = { (size_t)ne01, (size_t)(8 * ksplit), 1 };
            backend_ctx->enqueue_ndrange_kernel(ks, 3, gsk, lsk, dst);

            cl_kernel kr = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
            CL_CHECK(clSetKernelArg(kr, 0, sizeof(cl_mem),   &partial));
            CL_CHECK(clSetKernelArg(kr, 1, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kr, 2, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kr, 3, sizeof(cl_int),   &ne01));
            CL_CHECK(clSetKernelArg(kr, 4, sizeof(cl_int),   &ksplit));
            size_t lr[3] = { 64, 1, 1 };
            size_t gr[3] = { (size_t)CEIL_DIV(ne01, 64) * 64, 1, 1 };
            backend_ctx->enqueue_ndrange_kernel(kr, 3, gr, lr, dst);

            CL_CHECK(clReleaseMemObject(b_sub_buf));
            CL_CHECK(clReleaseMemObject(b_img));
            return;
        }

        // Four rows per lane, every operand an image (the images exist only where the
        // kernel was built).
        if (extra0_q4_k->q_img4 != nullptr) {
            cl_kernel k4 = backend_ctx->mul_mat.kernel_gemv_q4_k_bin_r4;
            CL_CHECK(clSetKernelArg(k4, 0, sizeof(cl_mem),   &extra0_q4_k->q_img4));
            CL_CHECK(clSetKernelArg(k4, 1, sizeof(cl_mem),   &extra0_q4_k->d_img));
            CL_CHECK(clSetKernelArg(k4, 2, sizeof(cl_mem),   &extra0_q4_k->dm_img));
            CL_CHECK(clSetKernelArg(k4, 3, sizeof(cl_mem),   &extra0_q4_k->s_img));
            CL_CHECK(clSetKernelArg(k4, 4, sizeof(cl_mem),   &b_img));
            CL_CHECK(clSetKernelArg(k4, 5, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(k4, 6, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(k4, 7, sizeof(cl_int),   &ne00));
            CL_CHECK(clSetKernelArg(k4, 8, sizeof(cl_int),   &ne01));

            const size_t nsg4 = ggml_cl_q4_k_bin_r4_nsg(backend_ctx, k4, ne01);
            size_t l4[3] = { 64, nsg4, 1 };
            size_t g4[3] = { (size_t) CEIL_DIV(ne01 / 4, 64) * 64, nsg4, 1 };
            backend_ctx->enqueue_ndrange_kernel(k4, 3, g4, l4, dst);

            CL_CHECK(clReleaseMemObject(b_sub_buf));
            CL_CHECK(clReleaseMemObject(b_img));
            return;
        }

        // This backend's two-rows-per-lane q4_K GEMV, built over the bin plane: it shares each
        // broadcast of B across two rows where the one-row bin GEMV does not. The K-split follows
        // the noshuffle decode GEMV (16 subgroups from X1E up, GGML_OPENCL_Q4K_GEMV_WIDE forces,
        // capped by the kernel's max workgroup and by K/32). GGML_OPENCL_Q4_K_BIN_GEMV2=0 keeps
        // the one-row kernel (and the unfused GLU on bin weights).
        static const bool bin_gemv2_off = ggml_cl_env_flag_zero("GGML_OPENCL_Q4_K_BIN_GEMV2");
        if (!bin_gemv2_off && (M % 2) == 0 && backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_bin != nullptr) {
            const cl_uchar mask_d6 = 0x3F, mask_d4 = 0x0F, mask_hi2 = 0xC0;
            cl_kernel kb = backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_bin;
            CL_CHECK(clSetKernelArg(kb,  0, sizeof(cl_mem),   &extra0_q4_k->q_img));
            CL_CHECK(clSetKernelArg(kb,  1, sizeof(cl_mem),   &extra0_q4_k->d));
            CL_CHECK(clSetKernelArg(kb,  2, sizeof(cl_mem),   &extra0_q4_k->dm));
            CL_CHECK(clSetKernelArg(kb,  3, sizeof(cl_mem),   &extra0_q4_k->s));
            CL_CHECK(clSetKernelArg(kb,  4, sizeof(cl_mem),   &b_img));
            CL_CHECK(clSetKernelArg(kb,  5, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kb,  6, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kb,  7, sizeof(cl_int),   &ne00));
            CL_CHECK(clSetKernelArg(kb,  8, sizeof(cl_int),   &ne01));
            CL_CHECK(clSetKernelArg(kb,  9, sizeof(cl_uchar), &mask_d6));
            CL_CHECK(clSetKernelArg(kb, 10, sizeof(cl_uchar), &mask_d4));
            CL_CHECK(clSetKernelArg(kb, 11, sizeof(cl_uchar), &mask_hi2));

            static const char * wide_env = getenv("GGML_OPENCL_Q4K_GEMV_WIDE");
            const bool wide = (wide_env && wide_env[0] != '\0') ? (wide_env[0] != '0')
                                                                : (backend_ctx->gen_level >= GEN_LEVEL_X1E);
            size_t nsg_y = wide ? 16 : 4;
            const size_t maxwg = backend_ctx->get_kernel_workgroup_size(kb);
            while (nsg_y > 4 && 64 * nsg_y > maxwg) { nsg_y >>= 1; }
            while (nsg_y > 4 && nsg_y > (size_t)(ne00 / 32)) { nsg_y >>= 1; }
            size_t lb[3] = { 64, nsg_y, 1 };
            size_t gb[3] = { (size_t)CEIL_DIV(M / 2, 64) * 64, nsg_y, 1 };
            backend_ctx->enqueue_ndrange_kernel(kb, 3, gb, lb, dst);

            CL_CHECK(clReleaseMemObject(b_sub_buf));
            CL_CHECK(clReleaseMemObject(b_img));
            return;
        }

        kernel = backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_32b_trans;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extra0_q4_k->q_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q4_k->d));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra0_q4_k->dm));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extra0_q4_k->s));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &b_img));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_int),   &ne01));

        size_t local_work_size[3]  = { 64, 8, 1 };
        size_t global_work_size[3] = { (size_t)ne01, 8, 1 };
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(b_sub_buf));
        CL_CHECK(clReleaseMemObject(b_img));
    } else {
        const int gemm_tile_n = 64;
        int N_pad = CEIL_DIV(N, gemm_tile_n) * gemm_tile_n;

        const bool have_a8 = backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_32b_trans_ila_a8_bin != nullptr;

        static const char * q4_k_bin_dp4a_env = getenv("GGML_OPENCL_Q4_K_BIN_DP4A");
                     bool   q4_k_bin_dp4a_on  = q4_k_bin_dp4a_env
                                                  ? (atoi(q4_k_bin_dp4a_env) != 0)
                                                  : true;
        // dot prod has to be available
        q4_k_bin_dp4a_on = backend_ctx->has_integer_dot_product && q4_k_bin_dp4a_on;

        if (q4_k_bin_dp4a_on && backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_ila_a8_bin) {
            const int    dp4a_N_pad = CEIL_DIV(N, 32) * 32;
            const size_t n_blocks   = (size_t)dp4a_N_pad * (K / 32);

            backend_ctx->prealloc_moe_qa.allocate(context, (size_t)dp4a_N_pad * K * sizeof(cl_char));
            backend_ctx->prealloc_moe_da.allocate(context, n_blocks * sizeof(cl_half));
            backend_ctx->prealloc_moe_sa.allocate(context, n_blocks * sizeof(cl_half));

            cl_mem b_sub = nullptr;
            region.origin = offset1;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((b_sub = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            cl_int    tb = (cl_int)((size_t)N * (K / 32));
            cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
            CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &b_sub));
            CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
            size_t q_local[1]  = { 64 };
            size_t q_global[1] = { (size_t)CEIL_DIV(tb, 64) * 64 };
            backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

            cl_mem d_sub = nullptr;
            cl_mem d_img = nullptr;
            region.origin = offsetd;
            region.size   = (size_t)M * N * sizeof(float);
            CL_CHECK((d_sub = clCreateSubBuffer(extrad->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            img_fmt = { CL_R, CL_FLOAT };
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = (size_t)M * N;
            img_desc.buffer      = d_sub;
            CL_CHECK((d_img = clCreateImage(context, CL_MEM_WRITE_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_ila_a8_bin;

            cl_uint k_arg = 0;
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q4_k->q_img));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q4_k->d));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q4_k->dm));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q4_k->s));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &d_img));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_uint), &ne00));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_uint), &ne01));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_int),  &N));

            size_t local_work_size[3]  = { 64, 1, 1 };
            size_t global_work_size[3] = { 64, (size_t)(M / 64), (size_t)(dp4a_N_pad / 32) };
            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

            CL_CHECK(clReleaseMemObject(b_sub));
            CL_CHECK(clReleaseMemObject(d_img));
            CL_CHECK(clReleaseMemObject(d_sub));
            return;
        }

        if (ggml_cl_mul_mat_a7_dp4a(backend_ctx, backend_ctx->mul_mat.a7_dp4a_q4_K, {
                { extra0_q4_k->q,  CL_RG, CL_UNSIGNED_INT32, (size_t)M * K / 16 },
                { extra0_q4_k->d,  CL_RG, CL_HALF_FLOAT,     (size_t)M * K / 512 },
                { extra0_q4_k->dm, CL_RG, CL_HALF_FLOAT,     (size_t)M * K / 512 },
                { extra0_q4_k->s,  CL_R,  CL_UNSIGNED_INT16, (size_t)M * K / 256 * 6 } }, src0, src1, dst)) {
            return;
        }

        if (!have_a8) {
            cl_mem b_src_sub = nullptr;
            cl_mem b_pad_sub = nullptr;
            cl_mem b_buf     = nullptr;
            region.origin = offset1;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((b_src_sub = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
            if (N_pad == N) {
                b_buf = b_src_sub;
            } else {
                size_t padded_bytes = (size_t)K * N_pad * sizeof(float);
                backend_ctx->prealloc_act_trans.allocate(context, padded_bytes);
                region.origin = 0;
                region.size   = padded_bytes;
                CL_CHECK((b_pad_sub = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

                const float b_pad_zero = 0.0f;
                CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, b_pad_sub, &b_pad_zero, sizeof(float),
                                             0, padded_bytes, 0, NULL, NULL));
                CL_CHECK(clEnqueueCopyBuffer(backend_ctx->queue, b_src_sub, b_pad_sub, 0, 0, (size_t)K * N * sizeof(float), 0, NULL, NULL));
                b_buf = b_pad_sub;
            }

            img_fmt = { CL_R, CL_FLOAT };
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = (size_t)K * N_pad;
            img_desc.buffer      = b_buf;
            cl_mem b_img_a7;
            CL_CHECK((b_img_a7 = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            const int c_offset_for_kernel = (int)offsetd;

            int line_stride_B = K * (int)sizeof(float);
            int line_stride_C = M * (int)sizeof(float);

            kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_32b_trans_ila_a7_bin;
            cl_uint k_arg = 0;
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q4_k->q_img));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q4_k->d));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q4_k->dm));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q4_k->s));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &b_img_a7));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &offset1));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &c_offset_for_kernel));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_uint), &ne00));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_uint), &ne01));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &line_stride_B));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &line_stride_C));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &N));

            size_t local_work_size[3]  = { 64, 2, 4 };
            size_t m_tiles = (size_t)CEIL_DIV(M, 64);
            size_t global_y = ((m_tiles + 1) / 2) * 2;
            size_t global_work_size[3] = { 64, global_y, (size_t)CEIL_DIV(N_pad, 32) };
            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

            CL_CHECK(clReleaseMemObject(b_img_a7));
            if (b_src_sub) {
                CL_CHECK(clReleaseMemObject(b_src_sub));
            }
            if (b_pad_sub) {
                CL_CHECK(clReleaseMemObject(b_pad_sub));
            }
            return;
        }

        cl_mem b_sub_buf = nullptr;
        cl_mem b_padded  = nullptr;
        cl_mem b_buf     = nullptr;
        if (N_pad == N) {
            region.origin = offset1;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
            b_buf = b_sub_buf;
        } else {
            CL_CHECK((b_padded = clCreateBuffer(context, CL_MEM_READ_WRITE, (size_t)K * N_pad * sizeof(float), NULL, &err), err));
            const float zero = 0.0f;
            CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, b_padded, &zero, sizeof(zero), 0, (size_t)K * N_pad * sizeof(float), 0, NULL, NULL));
            CL_CHECK(clEnqueueCopyBuffer(backend_ctx->queue, extra1->data_device, b_padded, offset1, 0, (size_t)K * N * sizeof(float), 0, NULL, NULL));
            b_buf = b_padded;
        }

        img_fmt = { CL_R, CL_FLOAT };
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = (size_t)K * N_pad;
        img_desc.buffer      = b_buf;
        cl_mem b_img;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        region.origin = offsetd;
        region.size   = (size_t)M * N * sizeof(float);
        cl_mem d_sub_buf;
        CL_CHECK((d_sub_buf = clCreateSubBuffer(extrad->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
        img_fmt = { CL_R, CL_FLOAT };
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = (size_t)M * N;
        img_desc.buffer      = d_sub_buf;
        cl_mem d_img;
        CL_CHECK((d_img = clCreateImage(context, CL_MEM_WRITE_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_32b_trans_ila_a8_bin;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),  &extra0_q4_k->q_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),  &extra0_q4_k->d));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),  &extra0_q4_k->dm));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),  &extra0_q4_k->s));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),  &b_img));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),  &d_img));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_uint), &ne00));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_uint), &ne01));
        CL_CHECK(clSetKernelArg(kernel, 8, sizeof(int),     &N));

        size_t local_work_size[3]  = { 64, 2, 2 };
        size_t m_tiles = (size_t)CEIL_DIV(M, 64);
        size_t global_work_size[3] = { 64, m_tiles, (size_t)CEIL_DIV(N_pad, gemm_tile_n) };
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(b_img));
        if (b_sub_buf) {
            CL_CHECK(clReleaseMemObject(b_sub_buf));
        }
        if (b_padded) {
            CL_CHECK(clReleaseMemObject(b_padded));
        }
        CL_CHECK(clReleaseMemObject(d_img));
        CL_CHECK(clReleaseMemObject(d_sub_buf));
    }
}
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS

// Second copy of the q4_K cok program at a NARROWER K-split. COK_NSG sets three things at
// once -- workgroup size (64 x NSG), reduction depth, and LDS (64*(NSG-1)*32 B) -- and the
// best value depends on how many workgroups the shape launches. At one workgroup per compute
// unit the deep split is the only thing filling the machine; above that, the smaller group
// fits more workgroups per CU and wins. Measured on X2-90, q4_K ne1 5..8, NSG 6 vs 8:
//     ne01  4096 -> 16 WGs (1.00/CU):  370 vs 415 us   deep split wins
//     ne01  6656 -> 26 WGs (1.63/CU):  990 vs 825 us   narrow wins, -16.7%
//     ne01 19968 -> 78 WGs (4.88/CU):  853 vs 690 us   narrow wins, -19.1%
// End to end on muse DFlash that is -3.87% ms/round on 9 of 9 prompts, +4.66% token-weighted.
//
// Built LAZILY: a resident program costs ~5% on unrelated kernels even when never dispatched,
// which is why the narrow cok+dp4a programs moved to first-use building.
static void ggml_cl_cok_build_q4k_nsg_alt(ggml_backend_opencl_context * backend_ctx) {
    cl_int err;
    const std::string compile_opts = ggml_opencl_make_compile_opts(backend_ctx);
#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string kernel_src {
        #include "gemm_noshuffle_q4_k_f32.cl.h"
    };
#else
    const std::string kernel_src = read_file("gemm_noshuffle_q4_k_f32.cl");
#endif
    // Build ONLY the kernel this program is consulted for. Two effects, both measured
    // separately from the K-split change: the driver stops capping the launch at the
    // minimum work-group size over sibling kernels that never run (640 -> its own 896),
    // and the compiler spends its per-program time budget on one kernel instead of 15.
    // GGML_OPENCL_Q4K_COK_MINIMAL=0 builds the whole file into the alt program instead.
    static const char * minimal_env = getenv("GGML_OPENCL_Q4K_COK_MINIMAL");
    const bool minimal_on = (minimal_env == nullptr) || (atoi(minimal_env) != 0);
    const std::string alt_opts = minimal_on ? (compile_opts + " -DQ4K_COK_MINIMAL=1")
                                            : compile_opts;
    static const char * nsg_alt_env = getenv("GGML_OPENCL_Q4K_COK_NSG_ALT");
    const int nsg_req = nsg_alt_env ? atoi(nsg_alt_env) : 6;
    if (nsg_req < 1) { return; }
    int nsg_eff = nsg_req;
    cl_program prog = ggml_cl_build_cok_program(backend_ctx, kernel_src.c_str(),
                                                alt_opts, nsg_req, &nsg_eff);
    if (prog == nullptr) { return; }
    backend_ctx->q4k_cok_nsg_alt = nsg_eff;
    // Only the default-selected kernel is taken from this program; the rest of the file
    // builds with it but nothing else needs a second handle.
    backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_wimg_nr_alt =
        clCreateKernel(prog, "kernel_gemm_noshuffle_q4_k_f32_cok_r4_wimg_nr", &err);
    if (err != CL_SUCCESS) { backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_wimg_nr_alt = nullptr; }
    GGML_LOG_INFO("ggml_opencl: q4_K cok narrow-K-split program %s (COK_NSG=%d)\n",
                  backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_wimg_nr_alt ? "loaded" : "UNAVAILABLE",
                  nsg_eff);
}

static bool ggml_cl_cok_have_q4k_nsg_alt(ggml_backend_opencl_context * backend_ctx) {
    if (!backend_ctx->q4k_cok_alt_built) {
        backend_ctx->q4k_cok_alt_built = true;
        ggml_cl_cok_build_q4k_nsg_alt(backend_ctx);
    }
    return backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_wimg_nr_alt != nullptr;
}

// Tiled q4_K head GEMV: kernel_gemv_noshuffle_q4_k_f32_tiled2 does the same work with the
// per-sub-block form s*sum(code*y) - m*sum(y). Adreno 850, gemma-4-E4B 262144 x 2560 head:
// 5.60 -> 3.88 ms per call (68 -> 97 GB/s). Default on for the 850 only, where it was
// measured. GGML_OPENCL_Q4K_TILED_V2=1 forces it on, =0 off.
static cl_kernel ggml_cl_q4k_tiled2_pick(const ggml_backend_opencl_context * ctx) {
    static const int env = []{
        const char * e = std::getenv("GGML_OPENCL_Q4K_TILED_V2");
        return (e && e[0] != '\0') ? (e[0] != '0' ? 1 : 0) : -1;
    }();
    const bool on = (env < 0 ? ctx->adreno_850 : env == 1) &&
                    ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_tiled2 != nullptr;
    return on ? ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_tiled2 : ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_tiled;
}

void ggml_cl_mul_mat_q4_K_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl_q4_K * extra0_q4_k = (ggml_tensor_extra_cl_q4_K *)src0->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int  ne00 = src0->ne[0];
    const int  ne01 = src0->ne[1];

    const int  ne1 = dst->ne[1];

    GGML_ASSERT(ne00 % ggml_blck_size(src0->type) == 0);

    cl_context context = backend_ctx->context;
    cl_kernel kernel;

    cl_int              err;
    cl_image_format     img_fmt;
    cl_image_desc       img_desc;
    cl_buffer_region    region;

    int M = ne01;
    int N = ne1;
    int K = ne00;

    cl_uchar mask_d6 = 0x3F;
    cl_uchar mask_d4 = 0x0F;
    cl_uchar mask_hi2 = 0xC0;

    // Multi-column verify GEMV: route the spec/MTP verify batch (ne1==3 = 2
    // drafts + 1 bonus) onto the efficient GEMV path (subgroup-broadcast, no
    // transpose) instead of the transposed-GEMM dead-zone. Reuses the ne1==1
    // GEMV setup (the activation image is already sized by N=ne1). Byte-
    // identical (per-layer only). DEFAULT-ON; opt out with GGML_OPENCL_Q4K_MC3=0.
    static const char * q4k_mc3_env = getenv("GGML_OPENCL_Q4K_MC3");
    static const bool q4k_mc3 = (q4k_mc3_env == nullptr) || (atoi(q4k_mc3_env) != 0);
    // Per-layer only (ne01 < 32768): the batched large-vocab lm_head at ne1==3
    // is left to the existing routing (corrupts on the Adreno GEMV path; x2-
    // unified routes batched Q6_K lm_head to CPU). Per-layer mc3 is byte-identical.
    //
    // The upper bound is the mc3|cooperative-K crossover, and it is a MEASURED
    // tuning point, not a structural limit (mc3 itself emits at most 4 columns).
    // The cooperative-K GEMM always computes a padded 8-column tile, so its cost is
    // FLAT across ne1 2..8 while mc3's rises per column. That makes the boundary a
    // function of the cooperative-K kernel's absolute cost, and the 4-rows-per-lane
    // kernel moved it: X2-90, q4_K m=4096 k=14336, us/run
    //     ne1        2       3       4
    //     mc3      340.6   421.7   517.9
    //     cok 1-row  ~620    ~620    ~620      -> mc3 wins through 4
    //     cok r4    374.5   373.9   373.8      -> mc3 wins only at 2
    // So the default follows whether the r4 kernel will actually run: the 1-row
    // kernel is slower than mc3 at ne1 3 and 4, so a shape that falls back to it
    // (row count not a multiple of 4, kernel unavailable, or the texture variant
    // forced on) must keep the old bound. GGML_OPENCL_Q4K_MC3_MAXN overrides,
    // clamped to 4 because a larger value would drop columns rather than run slower.
    static const char * q4k_cok_r4_env_m  = getenv("GGML_OPENCL_Q4K_GEMM_COK_R4");
    static const char * q4k_cok_env_m     = getenv("GGML_OPENCL_Q4K_GEMM_COK");
    static const char * q4k_cok_wimg_env_m = getenv("GGML_OPENCL_Q4K_GEMM_COK_WIMG");
    static const bool cok_r4_enabled =
        ((q4k_cok_r4_env_m   == nullptr) || (atoi(q4k_cok_r4_env_m)   != 0)) &&
        ((q4k_cok_env_m      == nullptr) || (atoi(q4k_cok_env_m)      != 0)) &&
        ((q4k_cok_wimg_env_m == nullptr) || (atoi(q4k_cok_wimg_env_m) == 0));
    const bool cok_r4_would_run = cok_r4_enabled && (ne01 % 4 == 0) &&
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4 != nullptr;
    static const char * q4k_mc3_maxn_env = getenv("GGML_OPENCL_Q4K_MC3_MAXN");
    const int q4k_mc3_maxn = q4k_mc3_maxn_env ? MIN(atoi(q4k_mc3_maxn_env), 4)
                                              : (cok_r4_would_run ? 2 : 4);
    // The narrow cok+dp4a GEMM sits in the ELSE of the branch below, so mc3 would intercept
    // ne1 2..4 and return before it ever ran. Yield: the A/B that measured the dp4a win used
    // the default (mc3 on) as its control, so this is the comparison that was made.
    const bool cok_dp4a_takes_it =
        ggml_cl_cok_dp4a_narrow_on(backend_ctx, ne1, ne01, ne00, backend_ctx->q4k_cok_dp4a_rows)
        && ggml_cl_cok_have_q4k(backend_ctx)
        && ((ne1 <= 2) ? backend_ctx->mul_mat.kernel_gemm_cok_q4_k_q8_1_dp4a_c2
                       : backend_ctx->mul_mat.kernel_gemm_cok_q4_k_q8_1_dp4a_c4) != nullptr;
    const bool use_mc3 = ggml_cl_mc_gemv_ok(backend_ctx) && q4k_mc3 && !cok_dp4a_takes_it
                      && (ne1 >= 2 && ne1 <= q4k_mc3_maxn) && (ne01 < 32768);

    const bool use_bin = use_q4_k_bin_kernels(backend_ctx, src0);

    // a single output tile (N <= 64) of a narrow matrix is faster with 128 of K per iteration;
    // the 16-bit layout stops gaining at fewer rows
    const bool coopmat_k128 = N <= 64 && M <= (use_bin ? 3072 : 2304);

    if (use_bin && ggml_cl_mul_mat_coopmat(backend_ctx,
            coopmat_k128 && backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_coopmat_k128
                ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_coopmat_k128
                : backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_coopmat,
            { extra0_q4_k->q, extra0_q4_k->s, extra0_q4_k->d, extra0_q4_k->dm }, src1, dst, K, M, N)) {
        return;
    }

    // coopmat GEMM on the plain (16-bit transposed) layout, so decode keeps the plain GEMV
    // and the fused GLU GEMV. Large-M weights (e.g. a tied Q4_K output) are stored tiled or flat
    // instead, the same weights the bin path excludes.
    if (!use_bin && src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        !use_q4k_tiled(backend_ctx, src0) && !use_flat_gemv_for_large_m_q4_K(backend_ctx, src0) &&
        ggml_cl_mul_mat_coopmat(backend_ctx,
            coopmat_k128 && backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_coopmat_q16_k128
                ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_coopmat_q16_k128
                : backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_coopmat_q16,
            { extra0_q4_k->q, extra0_q4_k->s, extra0_q4_k->d, extra0_q4_k->dm }, src1, dst, K, M, N)) {
        return;
    }

    if (use_bin) {
        if (use_mc3) {
            static bool warned = false;
            if (!warned) {
                GGML_LOG_WARN("ggml_opencl: GGML_OPENCL_Q4K_MC3 is bypassed by Q4_K binary kernels\n");
                warned = true;
            }
        }
        ggml_cl_mul_mat_q4_k_f32_adreno_ila(backend, src0, src1, dst);
        return;
    }

    if (ne1 >= 2 && !use_mc3 && use_q4k_tiled(backend_ctx, src0) && ggml_cl_have_q4k_tiled_c8(backend_ctx) &&
        ggml_cl_mul_mat_coopk_tiled_c8(backend_ctx, backend_ctx->mul_mat.kernel_gemm_coopk_q4_k_q8_1_dp4a_tiled_c8,
            backend_ctx->mul_mat.kernel_gemm_coopk_q4_k_q8_1_dp4a_tiled_c4,
            backend_ctx->mul_mat.kernel_quant_a_q8_1_k4_tiled_c8, (size_t) backend_ctx->q4k_tiled_c8_nsg, 2,
            { extra0_q4_k->q, extra0_q4_k->s, extra0_q4_k->d, extra0_q4_k->dm }, mask_d6, 2, src0, src1, dst)) {
        return;
    }

    if (ne1 == 1 || use_mc3) {
        cl_mem q_img = nullptr;
        cl_mem b_sub_buf = nullptr;
        cl_mem b_img = nullptr;

        const bool use_tiled = !use_mc3 && use_q4k_tiled(backend_ctx, src0);

        // image for q (not needed for the tiled path, which reads __global)
        if (!use_tiled) {
            img_fmt = { CL_R, CL_UNSIGNED_INT32};
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = M * K / 2 / 4;
            img_desc.buffer = extra0_q4_k->q;
            CL_CHECK((q_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));
        }

        // subbuffer for activations
        region.origin = offset1;
        region.size = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for activations
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // 4-output-per-WI o4 variant for the long-vocab lm_head/embed GEMV
        // (ne01 = vocab ~256K on Gemma): shares one activation read across 4
        // output rows. Gated to large ne01 (lm_head/embed). Default on; opt-out
        // GGML_OPENCL_Q4K_GEMV_O4=0. (Skipped when mc3 handles the ne1==3 verify.)
        static const bool q4k_o4_env = []{
            const char * e = std::getenv("GGML_OPENCL_Q4K_GEMV_O4");
            return !e || e[0] == '\0' || e[0] != '0';
        }();
        const bool use_q4k_o4 = !use_tiled && !use_mc3 && q4k_o4_env && (ne01 % 4 == 0) && (ne01 >= 32768);
        // Split-K across workgroups for small-M decode GEMVs. A single-token GEMV
        // makes only CEIL_DIV(M/2,64) workgroups; even with the wide intra-WG split
        // (16 subgroups) those all land on ONE CU, so small-M matmuls under-fill the
        // 16 CUs and their bandwidth falls well short of what the large-M FFN matmuls
        // reach. Adding a `ksplit` second grid dim that spreads K across WGs (+ a
        // reduce pass) fills the CUs. Gate is M<=2560: the tiny M<=1024 ones only
        // break even (the reduce dispatch eats the kernel win), but the big-K M=2560
        // cases (ffn_down, attn_output) make the per-call win dwarf the reduce, and
        // are byte-identical. ffn_gate/up (large M) fill the CUs already and are excluded.
        //
        // DEVICE-GATED. Split-K buys GPU time by spending an extra kernel LAUNCH (the
        // reduce), so it only pays where launches are cheap. That is a per-device
        // property and it does not travel from the X2-90 this was tuned on. Measured
        // with one binary, env A/B (tg32, GGML_OPENCL_Q4K_GEMV_SPLITK=0/1):
        //
        //     X2-90   +3.36%   gemma-4 E4B      (the number this gate was built on)
        //     840      -1.3%   Qwen3.5-4B-Q4_K_M   14.00 -> 13.85
        //     850     -20.0%   Qwen3-1.7B-Q4_K_M    6.97 -> 5.58  (6 interleaved reps)
        //
        // The kernel is not the problem. On the 850 split-K makes the GPU strictly
        // faster -- total busy 537 -> 485 ms, this GEMV 43.7 -> 34.0 us/call (-22%) --
        // and still costs a fifth of decode, because the +3696 reduce dispatches cost
        // ~550 us of HOST round-trip each against 2.7 us of GPU work (~200x; that part
        // is ~95% host-bound at decode). The 840 pays the same tax at ~42 us/dispatch.
        // Break-even needs launch cost below the ~9.7 us/call the split actually saves,
        // so this is not a "the 850 is slow" adjustment that a faster part would fix --
        // the 840 is 13x cheaper per launch and still loses.
        //
        // Re-measured on the 850 once its per-dispatch cost had come down (driver
        // 0891.17.1, no printf in the build: ~3.7 us host enqueue, 0.5 us GPU gap). The
        // split now wins there: q4_K n=1 M<=2048 shapes 5-27% faster (nsg 4, ksplit 12),
        // tg64 gemma-4 E4B Q4_K_M +1.9%, Llama-3.2-3B Q4_K_M +1.4%. So the 850 is on as well.
        //
        // Enabled where it is measured to win, i.e. X2E and the 850. The X1-85 was measured
        // afterwards and is NOT a win either: Qwen3.5-4B-Q4_K_M tg32, split-K off
        // 17.98/18.10/18.19 vs on 18.03/17.91/17.97 = -0.7%, so X1E stays excluded on
        // evidence rather than on absence of it. Do not widen this without a NEW
        // measurement. The env still forces either way so every device stays measurable.
        static const bool splitk_env_set = []{
            const char * e = std::getenv("GGML_OPENCL_Q4K_GEMV_SPLITK");
            return e && e[0] != '\0';
        }();
        static const bool splitk_env_on = []{
            const char * e = std::getenv("GGML_OPENCL_Q4K_GEMV_SPLITK");
            return !(e && e[0] == '0');
        }();
        const bool splitk_wg_env = splitk_env_set
            ? splitk_env_on
            : (backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E || backend_ctx->adreno_850);
        // Gate: small-M decode GEMVs that under-fill the 16 CUs even with the wide
        // intra-WG split (all 16 subgroups land on one CU). M<=2560 covers Kcur/Vcur
        // (M=1024), Qcur (2048), attn_output + ffn_down (2560). The tiny ones
        // (M<=1024) only break even (reduce dispatch eats the kernel win), but the
        // big-K M=2560 cases (ffn_down K=10240 @182us, attn_output @42us) have a
        // large per-call win that dwarfs the ~5us reduce, so extending to 2560 nets
        // positive end-to-end. ffn_gate/up (M=10240) already fill the CUs -> excluded.
        const int splitk_n = splitk_wg_env && !use_tiled && !use_q4k_o4 && !use_mc3 && ne01 <= 2560
            ? (backend_ctx->adreno_850 ? 12 : ggml_cl_gemv_ksplit(backend_ctx, CEIL_DIV(ne01/2, 64), 8, 8, "GGML_OPENCL_Q4K_GEMV_KSPLIT")) : 1;
        const bool use_splitk = splitk_n > 1;

        if (use_splitk) {
            // The 850 (12 CUs) takes a narrower intra-WG split and one K-slice per CU:
            // nsg 4 x ksplit 12 measured best or tied on every M <= 2560 shape there.
            const int    nsg    = backend_ctx->adreno_850 ? 4 : 8;
            const int    ksplit = splitk_n;
            const size_t gx     = (size_t)CEIL_DIV(ne01/2, 64) * 64;

            backend_ctx->prealloc_splitk_partial.allocate(
                backend_ctx->context, (size_t)ksplit * ne01 * sizeof(float));
            cl_mem partial = backend_ctx->prealloc_splitk_partial.buffer;

            cl_kernel ks = backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_splitk;
            CL_CHECK(clSetKernelArg(ks, 0,  sizeof(cl_mem),   &q_img));
            CL_CHECK(clSetKernelArg(ks, 1,  sizeof(cl_mem),   &extra0_q4_k->d));
            CL_CHECK(clSetKernelArg(ks, 2,  sizeof(cl_mem),   &extra0_q4_k->dm));
            CL_CHECK(clSetKernelArg(ks, 3,  sizeof(cl_mem),   &extra0_q4_k->s));
            CL_CHECK(clSetKernelArg(ks, 4,  sizeof(cl_mem),   &b_img));
            CL_CHECK(clSetKernelArg(ks, 5,  sizeof(cl_mem),   &partial));
            CL_CHECK(clSetKernelArg(ks, 6,  sizeof(cl_int),   &ne00));
            CL_CHECK(clSetKernelArg(ks, 7,  sizeof(cl_int),   &ne01));
            CL_CHECK(clSetKernelArg(ks, 8,  sizeof(cl_uchar), &mask_d6));
            CL_CHECK(clSetKernelArg(ks, 9,  sizeof(cl_uchar), &mask_d4));
            CL_CHECK(clSetKernelArg(ks, 10, sizeof(cl_uchar), &mask_hi2));
            size_t lsk[3] = {64, (size_t)nsg, 1};
            size_t gsk[3] = {gx, (size_t)(nsg * ksplit), 1};
            backend_ctx->enqueue_ndrange_kernel(ks, 3, gsk, lsk, dst);

            cl_kernel kr = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
            CL_CHECK(clSetKernelArg(kr, 0, sizeof(cl_mem),   &partial));
            CL_CHECK(clSetKernelArg(kr, 1, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kr, 2, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kr, 3, sizeof(cl_int),   &ne01));
            CL_CHECK(clSetKernelArg(kr, 4, sizeof(cl_int),   &ksplit));
            size_t lr[3] = {64, 1, 1};
            size_t gr[3] = {(size_t)CEIL_DIV(ne01, 64) * 64, 1, 1};
            backend_ctx->enqueue_ndrange_kernel(kr, 3, gr, lr, dst);

            if (q_img) CL_CHECK(clReleaseMemObject(q_img));
            CL_CHECK(clReleaseMemObject(b_sub_buf));
            CL_CHECK(clReleaseMemObject(b_img));
            return;
        }

        kernel = use_mc3    ? backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_mc3
               : use_tiled  ? ggml_cl_q4k_tiled2_pick(backend_ctx)
               : use_q4k_o4 ? backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_o4
                            : backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32;

        if (use_tiled) {
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extra0_q4_k->q));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q4_k->d));
            CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra0_q4_k->dm));
            CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extra0_q4_k->s));
            CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &b_img));
            CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &ne00));
            CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_int),   &ne01));
        } else {
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &q_img));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q4_k->d));
            CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra0_q4_k->dm));
            CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extra0_q4_k->s));
            CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &b_img));
            CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &ne00));
            CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_int),   &ne01));
            CL_CHECK(clSetKernelArg(kernel, 9, sizeof(cl_uchar), &mask_d6));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_uchar), &mask_d4));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_uchar), &mask_hi2));
            if (use_mc3) {
                const cl_int n_cols = ne1;   // 2..4 verify columns
                CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_int), &n_cols));
            }
        }

        // Wide K-split for the decode GEMV: the default 4-subgroup K-split leaves
        // each Adreno SP with only ~4 waves, too few to hide LPDDR weight-load
        // latency, so even the large FFN matmuls run well below the achievable
        // bandwidth. Widen to 16 subgroups/WG (= the 1024-lane Adreno WG max) so
        // each SP holds enough in-flight memory requests. Measured +9-11% tg on
        // Gemma-4-E4B Q4_K_M (X2), neutral prefill (GEMM path is separate), and
        // coherence-identical (greedy output unchanged). Applies to the plain base
        // GEMV only; tiled/o4/mc3 keep 4 (their reductions are hard-coded to 4).
        // Layout-safe: the base kernel derives its K-split from get_local_size(1)
        // and the packed block stride is a physical constant (independent of it).
        // Default on from X1E up. On the Adreno 750 (A7X, E031.45.02.13) the 16-subgroup
        // workgroup returns wrong sums, with no error from the driver: every n=1 q4_K
        // MUL_MAT fails (ERR 850-1400), and Qwen4-4B Q4_K_M decode ends in a GPU page fault
        // in llama-bench. With 4 subgroups all 171 q4_K MUL_MAT cases pass there.
        // GGML_OPENCL_Q4K_GEMV_WIDE=0/1 forces it either way on any device.
        static const bool splitk_wide_env = [backend_ctx]{
            const char * e = std::getenv("GGML_OPENCL_Q4K_GEMV_WIDE");
            if (e && e[0] != '\0') {
                return e[0] != '0';
            }
            return adreno_gen_level(backend_ctx->adreno_gen) >= GEN_LEVEL_X1E;
        }();
        const bool   splitk_wide = splitk_wide_env && !use_tiled && !use_q4k_o4 && !use_mc3;
        size_t       nsg_y       = splitk_wide ? 16 : 4;
        // mc3 now reads its K-split from get_local_size(1) (it used to hard-code 4
        // in the loop stride, the block stride and the reduction), so the split is
        // tunable here. Default stays 4 == previous behaviour; the kernel's real
        // CL_KERNEL_WORK_GROUP_SIZE caps it (512 = 64*8 on X2-90 / 840).
        if (use_mc3) {
            static const int mc3_nsg_env = []{
                const char * e = std::getenv("GGML_OPENCL_Q4K_MC3_NSG");
                return (e && e[0]) ? atoi(e) : 4;
            }();
            size_t want = (size_t)(mc3_nsg_env > 0 ? mc3_nsg_env : 4);
            const size_t maxwg = backend_ctx->get_kernel_workgroup_size(kernel);
            while (want > 1 && 64 * want > maxwg) { want >>= 1; }
            nsg_y = want;
        }
        // Cap the wide K-split by the kernel's real max WG. X1-class drivers cap
        // this GEMV at 768 (< 64*16 = 1024), so an uncapped lws aborts the
        // dispatch with CL_INVALID_WORK_GROUP_SIZE (-54) and breaks ALL q4_K
        // decode for M>2560. nsg_y is a pure K-split (the base kernel reads it
        // from get_local_size(1); the packed block stride is a physical constant),
        // so halving it stays coherent — just a narrower split. X2 keeps 16
        // (maxwg 1024); X1 falls to 8. (Same Adreno WG-query class as the fused
        // GLU GEMV cap; see ggml_cl_mul_mat_q4_K_glu_fused.)
        if (splitk_wide) {
            const size_t maxwg = backend_ctx->get_kernel_workgroup_size(kernel);
            while (nsg_y > 4 && 64 * nsg_y > maxwg) { nsg_y >>= 1; }
            // A short K has fewer 32-wide K units than subgroups: qwen4exp's hc_*_up
            // (8192 x 256) gives 8 units to 16 subgroups, so half the workgroup idles
            // and still pays the 16-way reduction (26 us/call, ~45 GB/s on the 850).
            // GGML_OPENCL_Q4K_GEMV_SHORTK_NSG=N forces the split for K <= 512.
            static const int shortk_nsg_env = ggml_cl_env_int("GGML_OPENCL_Q4K_GEMV_SHORTK_NSG", -1);
            if (shortk_nsg_env > 0 && ne00 <= 512) {
                nsg_y = std::min((size_t) shortk_nsg_env, nsg_y);
            } else {
                while (nsg_y > 4 && nsg_y > (size_t)(ne00 / 32)) { nsg_y >>= 1; }
            }
        }
        size_t local_work_size[3] = {64, nsg_y, 1};
        size_t global_work_size[3] = {(size_t)CEIL_DIV(use_tiled ? ne01 : (use_q4k_o4 ? ne01/4 : ne01/2), 64)*64, nsg_y, 1};

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        if (q_img) CL_CHECK(clReleaseMemObject(q_img));
        CL_CHECK(clReleaseMemObject(b_sub_buf));
        CL_CHECK(clReleaseMemObject(b_img));
    } else {

        cl_mem b_sub_buf = nullptr;
        cl_mem b_sub_buf_trans = nullptr;
        cl_mem b_img = nullptr;
        cl_mem b_img_trans = nullptr;

        // subbuffer for activations
        region.origin = offset1;
        region.size = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // Tiled q4_K lm_head/embed (use_q4k_tiled): weight is in the 64-row tiled
        // layout, which the non-tiled GEMMs below misread -> garbage. Quantize the
        // activation to q8_1 and run the dp4a tiled GEMM (the only correct GPU path
        // for this layout; ~3.9x the f32 path, min term via the q8_1 sum).
        if (use_q4k_tiled(backend_ctx, src0)) {
            const size_t n_blocks = (size_t)N * (K / 32);
            backend_ctx->prealloc_moe_qa.allocate(context, (size_t)N * K * sizeof(cl_char));
            backend_ctx->prealloc_moe_da.allocate(context, n_blocks * sizeof(cl_half));
            backend_ctx->prealloc_moe_sa.allocate(context, n_blocks * sizeof(cl_half));

            cl_int tbq = (cl_int)n_blocks;
            cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
            CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &b_sub_buf));
            CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tbq));
            size_t q_local[1]  = { 64 };
            size_t q_global[1] = { (size_t)(((n_blocks + 63) / 64) * 64) };
            backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

            cl_kernel dk = backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_K_f32_tiled_dp4a;
            CL_CHECK(clSetKernelArg(dk, 0, sizeof(cl_mem),   &extra0_q4_k->q));
            CL_CHECK(clSetKernelArg(dk, 1, sizeof(cl_mem),   &extra0_q4_k->d));
            CL_CHECK(clSetKernelArg(dk, 2, sizeof(cl_mem),   &extra0_q4_k->dm));
            CL_CHECK(clSetKernelArg(dk, 3, sizeof(cl_mem),   &extra0_q4_k->s));
            CL_CHECK(clSetKernelArg(dk, 4, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(dk, 5, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(dk, 6, sizeof(cl_mem),   &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(dk, 7, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(dk, 8, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(dk, 9, sizeof(cl_int),   &ne00));
            CL_CHECK(clSetKernelArg(dk, 10, sizeof(cl_int),  &ne01));
            CL_CHECK(clSetKernelArg(dk, 11, sizeof(cl_int),  &ne1));

            const int WROWS_D = 4 * 64;
            const int BN_DP   = 8;
            size_t dlocal[3]  = {64, 4, 1};
            size_t dglobal[3] = {(size_t)CEIL_DIV(ne01, WROWS_D) * 64, 4, (size_t)CEIL_DIV(ne1, BN_DP)};
            backend_ctx->enqueue_ndrange_kernel(dk, 3, dglobal, dlocal, dst);

            CL_CHECK(clReleaseMemObject(b_sub_buf));
            return;
        }

        // cok-shaped dp4a GEMM for the narrow band (opt-in: GGML_OPENCL_Q4K_COK_DP4A).
        //
        // ne1 = 2..8 runs the f16 cok kernel today. The dp4a prefill GEMM loses there,
        // but that kernel amortises its weight read and scale unpack across a
        // TILESIZE_N-wide tile, so narrowing it to 8 makes the amortisation four times
        // worse -- it tests a wide kernel narrowed, not whether int8 helps at narrow
        // batch. This arm keeps cok's shape (4-row fold, K-split) and changes only the
        // inner product, so it pays for the q8_1 activation pre-pass cok avoids
        // entirely. Whether that pre-pass eats the 1.67x arithmetic advantage is the
        // whole question; see feature-report/cok-dp4a-scope-2026-08-30.md.

        // Upper end of the band. 4 by default: ne1 5..8 goes through the 8-column
        // build, which is not yet competitive. Adjustable so that half can be swept
        // without a rebuild.
        static const char * q4k_cok_maxn_env = getenv("GGML_OPENCL_Q4K_COK_DP4A_MAXN");
        static const int q4k_cok_dp4a_maxn = q4k_cok_maxn_env ? atoi(q4k_cok_maxn_env) : 4;
        // Declined on TWO unrelated compilers, and they need two different tests.
        //
        //  - A7X and older (E031.41): an Adreno 740 fails MUL_MAT q4_K at m=512 n=2 and n=4
        //    with the arm on and passes with it off (14 -> 16 failures).
        //  - The 850's E17 / art.api37 compiler: ERR = 181.7 on q4_K m=512 n=4, then the
        //    suite stalls on that shape. The 850 is classed A8X -- a NEWER level than A7X --
        //    so a level-only gate lets it straight through. Gate the compiler when the defect
        //    is the compiler; this is the same pairing the Q2_K/Q3_K plane GEMMs already use.
        //
        // An Adreno 840 and an X2-90 run the identical binary and shapes clean.
        if (ggml_cl_cok_dp4a_narrow_on(backend_ctx, ne1, ne01, ne00, backend_ctx->q4k_cok_dp4a_rows)
            && ggml_cl_cok_have_q4k(backend_ctx)
            && ne1 <= q4k_cok_dp4a_maxn
            && ((ne1 <= 2) ? backend_ctx->mul_mat.kernel_gemm_cok_q4_k_q8_1_dp4a_c2
                           : backend_ctx->mul_mat.kernel_gemm_cok_q4_k_q8_1_dp4a_c4) != nullptr) {
            // ne1 2..4. Measured against the default dispatch (test-backend-ops perf,
            // m=4096 k=14336): 325/351/357 us against 341/366/368, so +4.7/+4.1/+3.0%.
            //
            // The width no longer has to match the batch exactly. It did while the surplus
            // columns were clamped to the last real one -- that made several lanes load the
            // same address and cost 483/443/353 us at ne1 2/3/4 for identical work. With the
            // activation over-allocated so every column reads a distinct address the
            // dependence on ne1 largely goes away.
            //
            // ne1 5..8 stays on cok: the 8-column build needs COK_NSG 8 to be competitive
            // and deadlocks there, and at 4 it runs 692/576 us against a 370/374 control.
            // ne01 % 256, not % 4: one lane covers 4 rows and the workgroup is 64
            // lanes wide, so the row axis must divide evenly. Padding the global size
            // instead would create lanes with row0 >= ne01, and the kernel guards the
            // column at the store but not the row -- they would write out of bounds.
            // An early return cannot rescue that either: the kernel has barriers.
            // The kernel reads a fixed 8 columns per lane and clamps any column past
            // ne1 to the last real one, so the activation buffers only need to hold the
            // real columns -- no pad, and no buffer fill to zero it. That matters
            // beyond tidiness: while a recordable queue is capturing, only NDRange
            // enqueues are legal, so a clEnqueueFillBuffer here would be unordered
            // against the kernels around it or rejected outright.
            // Over-allocate the activation to the kernel's column width so every column
            // reads a DISTINCT address. Clamping the surplus columns to the last real one
            // makes several lanes load the same address, and that was the whole narrow-width
            // penalty: the 4-column build cost 483/443/353 us at ne1 2/3/4 for identical
            // work clamped, and 325/351/357 with distinct addresses -- ne1=3 alone moves
            // 443 -> 351, from a 20% loss to a 4% win.
            //
            // The pre-pass only writes the real columns, so the pad has to be zeroed or the
            // kernel folds stale bytes into lanes it discards. That is harmless for the
            // result (the columns never reach the store and the accumulator lanes are
            // independent) but it would make runs non-reproducible, which cannot be A/B'd.
            // Zero on GROWTH only: the buffers are reused, the pre-pass never writes the
            // pad, so one fill per size keeps it zero for every later dispatch. Growth is
            // rare, which also keeps this off the recordable-queue capture path where a
            // buffer fill would not be legal.
            const int    cok_w    = (ne1 <= 2) ? 2 : (ne1 <= 4 ? 4 : 8);
            const size_t qa_bytes = (size_t)cok_w * K * sizeof(cl_char);
            const size_t nb       = (size_t)cok_w * (K / 32);
            const size_t qa_was = backend_ctx->prealloc_moe_qa.size;
            const size_t da_was = backend_ctx->prealloc_moe_da.size;
            backend_ctx->prealloc_moe_qa.allocate(context, qa_bytes);
            backend_ctx->prealloc_moe_da.allocate(context, nb * sizeof(cl_half));
            backend_ctx->prealloc_moe_sa.allocate(context, nb * sizeof(cl_half));
            if (backend_ctx->prealloc_moe_qa.size != qa_was) {
                const cl_char z8 = 0;
                CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, backend_ctx->prealloc_moe_qa.buffer,
                                             &z8, sizeof(z8), 0, backend_ctx->prealloc_moe_qa.size, 0, NULL, NULL));
            }
            if (backend_ctx->prealloc_moe_da.size != da_was) {
                const cl_half z16 = 0;
                CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, backend_ctx->prealloc_moe_da.buffer,
                                             &z16, sizeof(z16), 0, backend_ctx->prealloc_moe_da.size, 0, NULL, NULL));
                CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, backend_ctx->prealloc_moe_sa.buffer,
                                             &z16, sizeof(z16), 0, backend_ctx->prealloc_moe_sa.size, 0, NULL, NULL));
            }


            cl_int tbq = (cl_int)((size_t)N * (K / 32));
            cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
            CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &b_sub_buf));
            CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tbq));
            size_t q_local[1]  = { 64 };
            size_t q_global[1] = { (size_t)((((size_t)tbq + 63) / 64) * 64) };
            backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

            // Pick the column width by the actual batch. An 8-column lane computes 8
            // columns whatever ne1 is, so ne1<=4 was paying for six discarded columns --
            // and ne1=2 is where this arm lost worst.
            // Narrowest build that still covers ne1. A lane computes its full column width
            // whatever ne1 is, so a wider build than needed is pure discarded work -- and
            // ne1=2 through a 4-column build was the worst point in the band.
            cl_kernel ck;
            int cok_nsg_sel;
            if (ne1 <= 2 && backend_ctx->mul_mat.kernel_gemm_cok_q4_k_q8_1_dp4a_c2) {
                ck = backend_ctx->mul_mat.kernel_gemm_cok_q4_k_q8_1_dp4a_c2;
                cok_nsg_sel = backend_ctx->q4k_cok_dp4a_nsg_c2;
            } else if (ne1 <= 4 && backend_ctx->mul_mat.kernel_gemm_cok_q4_k_q8_1_dp4a_c4) {
                ck = backend_ctx->mul_mat.kernel_gemm_cok_q4_k_q8_1_dp4a_c4;
                cok_nsg_sel = backend_ctx->q4k_cok_dp4a_nsg_narrow;
            } else {
                // Unreachable while the gate stops at ne1 4. Kept because ne1 5..8 becomes
                // reachable the moment the 8-column build can run at COK_NSG 8, which is
                // the one thing still blocking the top half of the band.
                ck = backend_ctx->mul_mat.kernel_gemm_cok_q4_k_q8_1_dp4a;
                cok_nsg_sel = backend_ctx->q4k_cok_dp4a_nsg_c8;
            }
            CL_CHECK(clSetKernelArg(ck,  0, sizeof(cl_mem),   &extra0_q4_k->q));
            CL_CHECK(clSetKernelArg(ck,  1, sizeof(cl_mem),   &extra0_q4_k->s));
            CL_CHECK(clSetKernelArg(ck,  2, sizeof(cl_mem),   &extra0_q4_k->d));
            CL_CHECK(clSetKernelArg(ck,  3, sizeof(cl_mem),   &extra0_q4_k->dm));
            CL_CHECK(clSetKernelArg(ck,  4, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(ck,  5, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(ck,  6, sizeof(cl_mem),   &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(ck,  7, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(ck,  8, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(ck,  9, sizeof(cl_int),   &ne01));
            // arg 10 is the CLAMP bound (how many columns are readable), arg 12 the
            // STORE bound. They differ when the activation is over-allocated.
            const cl_int clamp_n = cok_w;
            CL_CHECK(clSetKernelArg(ck, 10, sizeof(cl_int),   &clamp_n));
            CL_CHECK(clSetKernelArg(ck, 11, sizeof(cl_int),   &ne00));
            CL_CHECK(clSetKernelArg(ck, 12, sizeof(cl_int),   &ne1));
            CL_CHECK(clSetKernelArg(ck, 13, sizeof(cl_uchar), &mask_d6));
            CL_CHECK(clSetKernelArg(ck, 14, sizeof(cl_uchar), &mask_d4));
            CL_CHECK(clSetKernelArg(ck, 15, sizeof(cl_uchar), &mask_hi2));

            // One lane per 4 output rows, COK_NSG subgroups splitting K -- the geometry
            // cok_r4 uses. COK_NSG is compile-time (it sizes the LDS reduce buffer), so
            // the dispatch must use the value the program was actually built at.
            const size_t cok_nsg = (size_t)cok_nsg_sel;
            size_t c_local[3]  = { 64, cok_nsg, 1 };
            size_t c_global[3] = { (size_t)(ne01 / backend_ctx->q4k_cok_dp4a_rows), cok_nsg, 1 };
            backend_ctx->enqueue_ndrange_kernel(ck, 3, c_global, c_local, dst);

            CL_CHECK(clReleaseMemObject(b_sub_buf));
            return;
        }

        // image for activations
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // pad N to multiple of 8
        int extra_elements = N % 8;
        int padding = 0;
        if (extra_elements > 0){
            padding = 8 - extra_elements;
        }

        // subbuffer for transposed activations
        region.origin = 0;
        region.size = K * (N + padding) * sizeof(float)/2;
        backend_ctx->prealloc_act_trans.allocate(context, region.size);
        CL_CHECK((b_sub_buf_trans = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for transposed activations
        img_fmt = {CL_RGBA, CL_HALF_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * (N + padding) / 4;
        img_desc.buffer = b_sub_buf_trans;
        CL_CHECK((b_img_trans = clCreateImage(context, 0, &img_fmt, &img_desc, NULL, &err), err));

        // transpose activations
        int height_B = N/4;
        if (height_B == 0) {
            height_B = 1;
        }
        int width_B = K/4;
        int padded_height_B = (N + padding)/4;

        kernel = backend_ctx->mul_mat.kernel_transpose_32_16;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &b_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int),    &height_B));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int),    &width_B));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int),    &padded_height_B));

        size_t local_work_size_t[2] = { 1, 16 };
        size_t global_work_size_t[2] = { (size_t)width_B, (size_t)padded_height_B };
        backend_ctx->enqueue_ndrange_kernel(kernel, 2, global_work_size_t, local_work_size_t, dst);

        // dp4a (int8) dense prefill GEMM. Quantizes the original [N,K] activations
        // to q8_1 and runs the int8 dp4a GEMM instead of the f16 half-dot kernel
        // (the transpose output is unused here). Large-batch (prefill) only; ne1<=8
        // keeps the cok/f16 small-batch path. DEFAULT ON; opt out with
        // GGML_OPENCL_Q4K_DENSE_DP4A=0. Greedy byte-identical across Qwen3-30B/3.5-
        // 35B/3.6-35B-A3B, Granite-a800m, Qwen3-8B; +0.5..15% prefill, no regressions.
        // DEFAULT ON only on Adreno X2 — on X1-85 dp4a dense prefill regresses -72..-77%
        // (per-WI private-array spill, dp4a stays ~2x behind the f16 half8 path), so the
        // default is gated to X2E. Opt in/out anywhere with the env override.
        static const char * q4k_dense_dp4a_env = getenv("GGML_OPENCL_Q4K_DENSE_DP4A");
        // Weight-as-texture dp4a variant: reads the q4_K weight plane through an
        // image1d_buffer instead of a plain global buffer. The buffer kernel gave up the
        // texture-cache path the q4_K GEMV already uses -- profiling one muse-glimmer-30B
        // token put the same weight bytes at 50 GB/s in this GEMM against 106 GB/s in the
        // GEMV. DEFAULT ON wherever the dense dp4a path defaults on (X2E): muse-glimmer-30B
        // pp16 +6.6%, pp512 +5.7%, tg128 unchanged (decode does not use this GEMM), output
        // md5-identical over 4 prompts x 256 tokens. Opt out with =0. Setting it explicitly
        // also forces the dense dp4a path on, so the pair can be A/B'd on X1 where dp4a
        // defaults off. See the kernel header in gemm_noshuffle_q4_k_q8_1_dp4a.cl.
        static const char * q4k_dense_wimg_env = getenv("GGML_OPENCL_Q4K_DENSE_DP4A_WIMG");
        const bool          q4k_dense_wimg_forced = q4k_dense_wimg_env && (atoi(q4k_dense_wimg_env) != 0);
        const bool          q4k_dense_dp4a_on  = q4k_dense_wimg_forced
            ? true
            : q4k_dense_dp4a_env
            ? (atoi(q4k_dense_dp4a_env) != 0)
            : adreno_dense_dp4a_default_on(backend_ctx);
        const bool          q4k_dense_wimg_on  = q4k_dense_wimg_env
            ? (atoi(q4k_dense_wimg_env) != 0)
            : (q4k_dense_dp4a_on && adreno_dense_dp4a_default_on(backend_ctx));
        // Min N for the dp4a prefill GEMM. Default 9 (ne1>8 = large-batch prefill;
        // ne1<=8 keeps the cok/mc3 small-batch kernels). Lowered via env to A/B the
        // MTP/spec-decode verify regime (ne1=2..8) -- see the q4k_smalln_dp4a path.
        // For ne1=2..4 also set GGML_OPENCL_Q4K_MC3=0 (mc3 GEMV otherwise intercepts).
        static const char * q4k_dp4a_minn_env = getenv("GGML_OPENCL_Q4K_DP4A_MINN");
        const int           q4k_dp4a_minn     = q4k_dp4a_minn_env ? atoi(q4k_dp4a_minn_env) : 9;
        if (q4k_dense_dp4a_on && N >= q4k_dp4a_minn && (K % 32 == 0) && (M % 64 == 0)) {
            const size_t n_blocks = (size_t)N * (K / 32);
            backend_ctx->prealloc_moe_qa.allocate(context, (size_t)N * K * sizeof(cl_char));
            backend_ctx->prealloc_moe_da.allocate(context, n_blocks * sizeof(cl_half));
            backend_ctx->prealloc_moe_sa.allocate(context, n_blocks * sizeof(cl_half));

            cl_int tb = (cl_int)n_blocks;
            cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
            CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &b_sub_buf));
            CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
            size_t q_local[1]  = { 64 };
            size_t q_global[1] = { (size_t)(((n_blocks + 63) / 64) * 64) };
            backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

            // Narrow-tile variant for the verify band. The kernel computes a full
            // TILESIZE_N columns regardless of N (slots past n_no_padding are staged
            // as zeros), so a 32-wide tile is 2x the work at N=16. Only taken when a
            // second program was actually compiled.
            const bool use_narrow = (backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_narrow != nullptr)
                                 && (N <= backend_ctx->q4k_dp4a_narrow_max);
            // MID tile, one step wider than narrow. Cost is a step per PADDED tile and is
            // flat inside one, so N=17 on the 32-wide tile pays for 32 columns; a 24-wide
            // tile is pp24 -25% (bit-exact). Only reachable above narrow_max, so the
            // shipping verify band (N<=16) is byte-for-byte unchanged.
            // Require BOTH base kernels: the grid below uses q4k_dp4a_ts_mid, so selecting a
            // mid tile while falling back to a wide KERNEL would launch a 32-column program
            // on a 24-column grid and silently drop columns.
            const bool use_mid = !use_narrow
                              && (backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_mid != nullptr)
                              && (backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_mid_wimg != nullptr)
                              && (N <= backend_ctx->q4k_dp4a_mid_max);
            // Pick among the three compiled tiles. For `mid` this returns the mid kernel or
            // NULL -- never the wide one, which would mismatch the grid. The optional
            // activation variants (aimg / agm / alds4) all already gate on != nullptr, so a
            // variant that did not build at this TILESIZE_N is simply not used.
            auto pick3 = [&](cl_kernel k_narrow, cl_kernel k_mid, cl_kernel k_wide) {
                if (use_narrow) { return k_narrow; }
                if (use_mid)    { return k_mid; }
                return k_wide;
            };

            // Optionally bind the weight plane as a texture (image1d_buffer over
            // the same q4_K weight buffer; CL_R/UINT32, one texel = 2 ushorts).
            // Falls back to the plain-buffer kernel if the env is off, the texel
            // count overflows the device image-buffer cap, or clCreateImage fails.
            //
            // The texture is a NARROW-BAND win only, so the default follows the narrow
            // tile rather than applying at every width. Adreno X2-90, muse-glimmer-30B
            // Q4_K_M, fa0, texture vs buffer: pp16 50.6 vs 47.9 (+5.8%), but pp512 88.2
            // vs 91.4 (-3.5%) and pp1024 87.1 vs 90.1 (-3.3%). Wide tiles already have
            // enough column tiles to stream the weights well; the texture only pays off
            // where one weight read serves few columns. An explicit env still applies at
            // every width, so the pair stays A/B-able.
            // The uint4 staging tile (below) re-derives this gate. The texture was a
            // narrow-band-only win against the scalar-staging kernel; against the
            // uint4 one it wins at every width, because the kernel no longer spends
            // its issue slots on local-memory loads. muse-glimmer-30B on X2-90,
            // bracketed, controls to 0.1%: pp512 105.9 -> 111.5, pp1024 104.3 ->
            // 109.9, pp2048 100.7 -> 105.8, all +5.2 to +5.3%. Opting out of the
            // uint4 tile restores the old narrow-only gate along with it.
            static const char * q4k_dp4a_alds4_env0 = getenv("GGML_OPENCL_Q4K_DP4A_ALDS4");
            const bool q4k_dp4a_alds4_default_on = (q4k_dp4a_alds4_env0 == nullptr)
                                                || (atoi(q4k_dp4a_alds4_env0) != 0);
            cl_mem q4k_q_img = nullptr;
            bool use_wimg = q4k_dense_wimg_on
                         && (q4k_dp4a_alds4_default_on || use_narrow || q4k_dense_wimg_env != nullptr);
            if (use_wimg) {
                const size_t tex = (size_t)M * (size_t)K / 8;  // uint32 texels = bytes/4
                if (tex == 0 || tex > backend_ctx->image_max_buffer_size) {
                    use_wimg = false;
                } else {
                    img_fmt = { CL_R, CL_UNSIGNED_INT32 };
                    memset(&img_desc, 0, sizeof(img_desc));
                    img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
                    img_desc.image_width = tex;
                    img_desc.buffer      = extra0_q4_k->q;
                    q4k_q_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err);
                    if (err != CL_SUCCESS || q4k_q_img == nullptr) {
                        use_wimg  = false;
                        q4k_q_img = nullptr;
                    }
                }
            }

            cl_kernel dk = use_wimg
                ? pick3(backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_narrow_wimg,
                        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_mid_wimg,
                        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_wimg)
                : pick3(backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_narrow,
                        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_mid,
                        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a);

            // Activations from a texture instead of __local staging. The dp4a kernels
            // stage a TILESIZE_N x 32-K q8_1 tile into __local and then read it back
            // wave-uniformly inside the dot -- 128 __local loads per 32-K step at
            // TS=16, against 128 dp4a instructions. On X2-90 that is the pattern the
            // cok_lds experiment measured at -50% (a wave-uniform read_image is a free
            // broadcast; LDS competes with the ALU issue port). Binding the q8_1 plane
            // as CL_RGBA/UINT32 also returns a whole dp4a quartet per read, so the
            // activation read count drops 4x on top. Composes with the weight texture
            // rather than replacing it. Opt-in while validating:
            // GGML_OPENCL_Q4K_DP4A_AIMG=1.
            static const char * q4k_dp4a_aimg_env = getenv("GGML_OPENCL_Q4K_DP4A_AIMG");
            const bool q4k_dp4a_aimg_on = q4k_dp4a_aimg_env && (atoi(q4k_dp4a_aimg_env) != 0);
            cl_kernel aimg_k = pick3(backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_narrow_wimg_aimg,
                                     backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_mid_wimg_aimg,
                                     backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_wimg_aimg);
            cl_mem q4k_a_img = nullptr;
            // The kernel's mad24 index arithmetic needs N*(K/16) to stay under 2^24.
            bool use_aimg = q4k_dp4a_aimg_on && use_wimg && aimg_k != nullptr
                         && ((size_t)N * (size_t)(K / 16) < (size_t)(1u << 24));
            if (use_aimg) {
                const size_t atex = (size_t)N * (size_t)K / 16;   // RGBA/uint32 texels
                if (atex == 0 || atex > backend_ctx->image_max_buffer_size) {
                    use_aimg = false;
                } else {
                    img_fmt = { CL_RGBA, CL_UNSIGNED_INT32 };
                    memset(&img_desc, 0, sizeof(img_desc));
                    img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
                    img_desc.image_width = atex;
                    img_desc.buffer      = backend_ctx->prealloc_moe_qa.buffer;
                    q4k_a_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err);
                    if (err != CL_SUCCESS || q4k_a_img == nullptr) {
                        use_aimg  = false;
                        q4k_a_img = nullptr;
                    }
                }
            }
            if (use_aimg) { dk = aimg_k; }
            // The staging tile read four uints at a time instead of one. The eight
            // uints a token needs for a 32-K step are contiguous, so the scalar
            // reads were never required; declaring the tile uint4 cuts the
            // inner-loop local-memory load count 4x and widens the cooperative
            // staging load from 4 to 16 bytes per lane. Identical resources
            // (private 336 B, local 576 B, workgroup cap 384 - unchanged) and
            // byte-identical output. muse-glimmer-30B Q4_K_M on Adreno X2-90,
            // bracketed with controls agreeing to 0.4%:
            //     pp9   35.4 -> 37.9  (+7.1%)
            //     pp16  60.7 -> 65.1  (+7.4%)
            //     pp512 96.8 -> 111.4 (+15.2%, weight texture on both arms)
            // The wide band gains more because its tile is 32 columns, i.e. 256
            // scalar local loads per step rather than 128.
            // DEFAULT ON; opt out with GGML_OPENCL_Q4K_DP4A_ALDS4=0.
            const bool q4k_dp4a_alds4_on = q4k_dp4a_alds4_default_on;
            // Activations straight from global instead of the __local tile, which also
            // drops both barriers per 32-K step. Same kernel arguments, so it is a pure
            // swap. Opt in: GGML_OPENCL_Q4K_DP4A_AGM=1. Only meaningful with the weight
            // texture, since it is a twin of _wimg_alds4.
            static const char * q4k_agm_env = getenv("GGML_OPENCL_Q4K_DP4A_AGM");
            const bool q4k_agm_on = q4k_agm_env && (atoi(q4k_agm_env) != 0);
            cl_kernel agm_k = pick3(backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_narrow_wimg_agm,
                                    backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_mid_wimg_agm,
                                    backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_wimg_agm);
            const bool use_agm = q4k_agm_on && use_wimg && agm_k != nullptr;
            cl_kernel alds4_k = use_wimg
                ? pick3(backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_narrow_wimg_alds4,
                        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_mid_wimg_alds4,
                        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_wimg_alds4)
                : pick3(backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_narrow_alds4,
                        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_mid_alds4,
                        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_alds4);
            const bool use_alds4 = q4k_dp4a_alds4_on && !use_aimg && alds4_k != nullptr;
            if (use_alds4) { dk = alds4_k; }
            if (use_agm) { dk = agm_k; }
            // Route probe: an env-gated A/B is worthless if the gate never fires.
            if (getenv("GGML_OPENCL_Q4K_DP4A_PROBE")) {
                fprintf(stderr, "[DP4A-PROBE] q4_K M=%d N=%d K=%d -> %s%s%s (aimg_built=%d)\n",
                        M, N, K, use_narrow ? "narrow" : use_mid ? "mid" : "wide", use_wimg ? "+wimg" : "",
                        use_aimg ? "+aimg" : use_alds4 ? "+alds4" : "", aimg_k != nullptr);
                fflush(stderr);
            }
            // Split-K. At the verify widths the grid is one workgroup per 64 rows and a
            // single column tile; the same kernel reaches ~3x the rate at N=512 purely
            // because that grid is 32x larger. Slicing K multiplies the workgroup count
            // without re-reading any weight bytes. Narrow band only - prefill already has
            // enough column tiles. Opt-in while validating.
            static const char * q4k_ksplit_env = getenv("GGML_OPENCL_Q4K_DP4A_KSPLIT");
            int ksplit = q4k_ksplit_env ? atoi(q4k_ksplit_env) : 1;
            if (ksplit < 1)  { ksplit = 1; }
            // Split-K applies to the MID tile too. Measured at ne1=24 on a 24-wide tile:
            // 282.7 ms/pass with ksplit=4 against 335.6 without -- one column tile still
            // leaves the grid too small without it. (Split-K on a tile NARROWER than N is a
            // different and losing trade: 16-tile + ksplit at ne1=24 measured 402.8 ms,
            // because two column tiles re-read the weights and the partial traffic stacks.)
            if (!use_narrow && !use_mid) { ksplit = 1; }
            // Size the K-split PER TENSOR, by how many workgroups the M axis already
            // provides. Split-K buys parallelism and pays for it in traffic: the GEMM writes
            // M*N*ksplit floats of partials and the reduce reads them back, which at ne1=16
            // is +15.4% on top of a 74.8 MB weight stream. A single global ksplit gets that
            // trade backwards -- muse's ffn_up/ffn_gate (M=19968) already yield 312
            // workgroups at ksplit=1 and need no split at all, yet they carry the largest
            // partial traffic, while attn_q/gate/output (M=4096, 64 workgroups) are the ones
            // that actually need it. An aggregate sweep cannot see this: ksplit=1 for
            // EVERYTHING costs pp16 69.4 -> 60.8 because of the small-M tensors, which is
            // exactly why 4 looked right for all of them.
            // Target workgroup count; 0 keeps the single global ksplit.
            static const char * q4k_kswg_env = getenv("GGML_OPENCL_DP4A_KSPLIT_TARGET_WGS");
            const int kswg = q4k_kswg_env ? atoi(q4k_kswg_env) : 0;
            if (kswg > 0 && ksplit > 1) {
                const int wg_base = M / 64;                     // workgroups from M alone
                int want = (wg_base >= kswg) ? 1 : CEIL_DIV(kswg, wg_base);
                if (want < 1)      { want = 1; }
                if (want > ksplit) { want = ksplit; }
                ksplit = want;
            }
            const int nsb_total = CEIL_DIV(K, 256);
            if (ksplit > nsb_total) { ksplit = nsb_total; }
            const bool use_ksplit = ksplit > 1;
            if (use_ksplit) {
                backend_ctx->prealloc_splitk_partial.allocate(
                    context, (size_t)ksplit * (size_t)M * (size_t)N * sizeof(cl_float));
            }
            const cl_ulong zero_off = 0;
            int ai = 0;
            if (use_wimg) {
                CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem), &q4k_q_img));
            } else {
                CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem), &extra0_q4_k->q));
            }
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_q4_k->s));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_q4_k->d));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_q4_k->dm));
            if (use_aimg) {
                CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &q4k_a_img));
            } else {
                CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
            }
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_sa.buffer));
            if (use_ksplit) {
                CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_splitk_partial.buffer));
                CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_ulong), &zero_off));
            } else {
                CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_ulong), &offsetd));
            }
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &M));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &N));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &K));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_uchar), &mask_d6));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_uchar), &mask_d4));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_uchar), &mask_hi2));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &ksplit));
            // Must match the compile-time TILESIZE_N of the kernel selected above.
            // Read it back from the context rather than re-deriving it from the env:
            // the grid and the program have to agree, and duplicating the rule is how
            // they drift apart.
            const int q4k_dp4a_ts = use_narrow ? backend_ctx->q4k_dp4a_ts_narrow
                                  : use_mid  ? backend_ctx->q4k_dp4a_ts_mid
                                             : backend_ctx->q4k_dp4a_ts;
            size_t d_local[3]  = { 64, 1, 1 };
            size_t d_global[3] = { 64, (size_t)(M / 64),
                                   (size_t)CEIL_DIV(N, q4k_dp4a_ts) * (size_t)ksplit };
            backend_ctx->enqueue_ndrange_kernel(dk, 3, d_global, d_local, dst);

            if (use_ksplit) {
                cl_kernel rk = backend_ctx->mul_mat.kernel_gemm_q4_k_splitk_reduce_f32;
                int ri = 0;
                CL_CHECK(clSetKernelArg(rk, ri++, sizeof(cl_mem),   &backend_ctx->prealloc_splitk_partial.buffer));
                CL_CHECK(clSetKernelArg(rk, ri++, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(rk, ri++, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(rk, ri++, sizeof(cl_int),   &M));
                CL_CHECK(clSetKernelArg(rk, ri++, sizeof(cl_int),   &N));
                CL_CHECK(clSetKernelArg(rk, ri++, sizeof(cl_int),   &ksplit));
                const size_t rtot  = (size_t)M * (size_t)N;
                size_t r_local[1]  = { 64 };
                size_t r_global[1] = { CEIL_DIV(rtot, (size_t)64) * 64 };
                backend_ctx->enqueue_ndrange_kernel(rk, 1, r_global, r_local, dst);
            }

            if (q4k_q_img != nullptr) {
                CL_CHECK(clReleaseMemObject(q4k_q_img));
            }
            if (q4k_a_img != nullptr) {
                CL_CHECK(clReleaseMemObject(q4k_a_img));
            }
            CL_CHECK(clReleaseMemObject(b_sub_buf));
            CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
            CL_CHECK(clReleaseMemObject(b_img));
            CL_CHECK(clReleaseMemObject(b_img_trans));
            return;
        }

        // gemm
        // Small-batch (medium n_q) occupancy fix: at ne1<=8 the 2x8 grid is
        // (1, ceil(M/2)) -> ~M/256 workgroups, which under-occupies the SP and
        // makes the GEMM ~2.75x slower than the ne1==1 GEMV at the same weight
        // traffic. The _r1 (1-row) kernel doubles the M-axis workgroup count
        // and removes the accumulator spill. Opt-in via env while validating.
        static const bool q4k_gemm_r1   = (getenv("GGML_OPENCL_Q4K_GEMM_R1")   != nullptr);
        static const bool q4k_gemm_kimg = (getenv("GGML_OPENCL_Q4K_GEMM_KIMG") != nullptr);
        // Cooperative-K (intra-WG K-split + reduction) for the small-batch
        // (n_q in [2..8]) path: DEFAULT ON, opt out with GGML_OPENCL_Q4K_GEMM_COK=0.
        // Validated +30% (Qwen3.5-4B-MTP) / +59% (Qwen3-4B) at ne1<=8, byte-
        // identical greedy, large-batch (ne1>8) untouched. See memory
        // opencl_q4k_gemm_medium_batch_2026_06_02.
        static const char * q4k_cok_env = getenv("GGML_OPENCL_Q4K_GEMM_COK");
        static const bool q4k_gemm_cok  = (q4k_cok_env == nullptr) || (atoi(q4k_cok_env) != 0);
        const bool use_cok  = q4k_gemm_cok && (ne1 <= 8);
        const bool use_r1   = !use_cok && q4k_gemm_r1 && (ne1 <= 8);
        // Weights-as-image (L1/TPL1) for the small-batch weight-read-bound path.
        const bool use_kimg = !use_cok && !use_r1 && q4k_gemm_kimg && (ne1 <= 8);

        // Read the cok weights through the texture path instead of a plain buffer.
        // cok had the two operands the wrong way round: the activations (53 KB at
        // ne1=8) went through an image and the weights (74.8 MB for one 19968x6656
        // projection) did not, and the weights are the whole traffic. Profiled on
        // X2-90 with muse-glimmer-30B Q4_K_M at ne1=8: cok is 73.1% of the pass and
        // moves weights at 50.5 GB/s, against 117.7 GB/s for the q4_K GEMV reading
        // the same bytes through read_imageui.
        // Needs an even m for the constant-parity half-select, and the texel count
        // must fit the device image-buffer cap; falls back to the buffer kernel
        // otherwise.
        // MEASURED -39% ON X2-90, SO IT STAYS OFF. muse-glimmer-30B Q4_K_M pp8:
        // 26.14 t/s on the buffer against 15.90/15.84 through the texture, bracketed.
        // The texture only pays where a lane consumes a whole texel or more per read:
        // the q4_K GEMV reads uint4 per lane and gets 117.7 GB/s, while cok reads ONE
        // ushort per lane per 4 K-elements and takes half a texel, so the sampler moves
        // twice the texels for the same bytes. cok's buffer read is already perfectly
        // coalesced - 64 lanes cover 128 contiguous bytes - it is just narrow.
        // Kept env-gated so the pair stays A/B-able; do not default it on again.
        static const char * q4k_cok_wimg_env = getenv("GGML_OPENCL_Q4K_GEMM_COK_WIMG");
        const bool q4k_cok_wimg_on = (q4k_cok_wimg_env != nullptr) && (atoi(q4k_cok_wimg_env) != 0);
        const size_t cok_tex = (size_t)M * (size_t)K / 8;   // uint32 texels = bytes/4
        bool use_cok_wimg = use_cok && q4k_cok_wimg_on
                         && backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_wimg != nullptr
                         && (M % 2 == 0)
                         && cok_tex > 0 && cok_tex <= backend_ctx->image_max_buffer_size;

        // Same texture read, but for the 4-rows-per-lane kernel: a lane takes two whole
        // texels there instead of half of one. Opt-in: GGML_OPENCL_Q4K_GEMM_COK_R4_WIMG=1.
        // DEFAULT ON; opt out with GGML_OPENCL_Q4K_GEMM_COK_R4_WIMG=0. Measured on the
        // MODEL, not the synthetic shape: muse-glimmer-30B pp5 23.66 -> 24.08 (+1.8%) and
        // pp8 37.79 -> 38.07 (+0.75%), against control arms that agree to 0.13%. The same
        // A/B at test-backend-ops m=4096 reads as noise, because that shape launches
        // ne01/256 = 16 workgroups on 16 compute units and pins every variant to one
        // workgroup's latency. test-backend-ops MUL_MAT: 43 q4_K pass, 0 fail.
        static const char * q4k_cok_r4_wimg_env = getenv("GGML_OPENCL_Q4K_GEMM_COK_R4_WIMG");
        // This IS a 4-row kernel, so it must honour the 4-row opt-out as well. Without
        // that, GGML_OPENCL_Q4K_GEMM_COK_R4=0 stops disabling the 4-row path and every
        // "1-row" control arm silently keeps running four rows per lane.
        static const char * q4k_cok_r4_env_w = getenv("GGML_OPENCL_Q4K_GEMM_COK_R4");
        bool use_cok_r4_wimg = use_cok && !use_cok_wimg
                             && ((q4k_cok_r4_env_w == nullptr) || (atoi(q4k_cok_r4_env_w) != 0))
                             && ((q4k_cok_r4_wimg_env == nullptr) || (atoi(q4k_cok_r4_wimg_env) != 0))
                             && backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_wimg != nullptr
                             && (M % 4 == 0)
                             && cok_tex > 0 && cok_tex <= backend_ctx->image_max_buffer_size;

        cl_mem q_img = nullptr;
        if (use_kimg || use_cok_wimg || use_cok_r4_wimg) {
            img_fmt = { CL_R, CL_UNSIGNED_INT32 };
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = M * K / 2 / 4;
            img_desc.buffer = extra0_q4_k->q;
            q_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err);
            if (err != CL_SUCCESS || q_img == nullptr) {
                if (use_kimg) { CL_CHECK(err); }   // kimg has no buffer fallback
                q_img = nullptr;
                use_cok_wimg = false;
                use_cok_r4_wimg = false;
            }
        }

        // 4 output rows per lane: the 1-row kernel loads only 2 bytes per lane per
        // step where the GEMV loads 16, so it is issue-bound rather than bandwidth-bound.
        // Four adjacent rows vector-load as one 8-byte read and share the activation
        // vector, so both the weight-load count and the activation-read count drop 4x.
        // DEFAULT ON; opt out with GGML_OPENCL_Q4K_GEMM_COK_R4=0.
        // Measured on X2-90, muse-glimmer-30B Q4_K_M: pp8 26.19 -> 34.80 (+32.9%),
        // speculative decoding +8.3% on its own and +9.9% together with the q6_K r4,
        // with all four output md5s and all draft/accept counts unchanged.
        // 8 rows per lane reaches the GEMV's 16 B load and adds only +0.08% over this,
        // so 4 is the sweet spot; the win saturates at 8 bytes per lane.
        static const char * q4k_cok_r4_env = getenv("GGML_OPENCL_Q4K_GEMM_COK_R4");
        // 4 rows per lane divides the WORKGROUP COUNT by 4, and that is not free on
        // narrow output tensors. The launch is ne01/4 work-items over 64-lane subgroups,
        // so workgroups = ne01/256 -- against 16 compute units on X2-90:
        //     ne01 19968 (ffn_gate/up) -> 78 WGs, 4.88 per CU   r4 is clearly right
        //     ne01  6656 (attn_q/o)    -> 26 WGs, 1.62 per CU
        //     ne01  1024 (attn_k/v)    ->  4 WGs, 0.25 per CU   three CUs in four idle
        // The 1-row kernel launches 4x as many. GGML_OPENCL_Q4K_COK_R4_MINWG sets the
        // workgroup count below which r4 gives way to it, so the row count can follow the
        // shape instead of being one constant for every tensor. 0 = always r4.
        static const char * q4k_r4_minwg_env = getenv("GGML_OPENCL_Q4K_COK_R4_MINWG");
        static const int q4k_r4_minwg = q4k_r4_minwg_env ? atoi(q4k_r4_minwg_env) : 0;
        const bool use_cok_r4 = use_cok && !use_cok_wimg
                             && ((q4k_cok_r4_env == nullptr) || (atoi(q4k_cok_r4_env) != 0))
                             && backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4 != nullptr
                             && (M % 4 == 0)
                             && ((M / 256) >= q4k_r4_minwg);

        // 8 rows per lane: the load reaches 16 B, matching the GEMV. Takes precedence
        // over r4 when both are set, so the two stay separately measurable.
        static const char * q4k_cok_r8_env = getenv("GGML_OPENCL_Q4K_GEMM_COK_R8");
        const bool use_cok_r8 = use_cok && !use_cok_wimg
                             && (q4k_cok_r8_env != nullptr) && (atoi(q4k_cok_r8_env) != 0)
                             && backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r8 != nullptr
                             && (M % 8 == 0);

        // Same kernel with the scale codes read as uchar4 instead of byte by byte:
        // after r4 the weights, d and dm are all vector loads, so the four rows' scale
        // codes were the last narrow read in the inner loop (8-12 single-byte loads per
        // 32-K step). Opt-in while measured: GGML_OPENCL_Q4K_GEMM_COK_R4_SV=1.
        static const char * q4k_cok_r4_sv_env = getenv("GGML_OPENCL_Q4K_GEMM_COK_R4_SV");
        const bool use_cok_r4_sv = use_cok_r4
                                 && (q4k_cok_r4_sv_env != nullptr) && (atoi(q4k_cok_r4_sv_env) != 0)
                                 && backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_sv != nullptr;

        // Same kernel with the per-weight scale and min folded out of the inner loop
        // (see the kernel comment). The ALU-side counterpart to _SV: it changes no
        // loads at all. NOT bit-identical -- products are summed before scaling.
        // Opt-in while measured: GGML_OPENCL_Q4K_GEMM_COK_R4_MA=1.
        // Named registers instead of the private float8 out[4] (see kernel comment);
        // _NRH additionally halves the LDS reduce buffer. Opt-in while measured:
        // GGML_OPENCL_Q4K_GEMM_COK_R4_NR=1 / _NRH=1.
        static const char * q4k_cok_r4_nr_env  = getenv("GGML_OPENCL_Q4K_GEMM_COK_R4_NR");
        static const char * q4k_cok_r4_nrh_env = getenv("GGML_OPENCL_Q4K_GEMM_COK_R4_NRH");
        const bool use_cok_r4_nrh = use_cok_r4
                                  && (q4k_cok_r4_nrh_env != nullptr) && (atoi(q4k_cok_r4_nrh_env) != 0)
                                  && backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_nrh != nullptr;
        const bool use_cok_r4_nr  = use_cok_r4 && !use_cok_r4_nrh
                                  && (q4k_cok_r4_nr_env != nullptr) && (atoi(q4k_cok_r4_nr_env) != 0)
                                  && backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_nr != nullptr;

        static const char * q4k_cok_r4_ma_env = getenv("GGML_OPENCL_Q4K_GEMM_COK_R4_MA");
        const bool use_cok_r4_ma = use_cok_r4 && !use_cok_r4_sv
                                 && (q4k_cok_r4_ma_env != nullptr) && (atoi(q4k_cok_r4_ma_env) != 0)
                                 && backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_ma != nullptr;

        // Two rows per lane for outputs too narrow to fill the GPU at four. Workgroups
        // are ne01/(rows*64) against 16 CUs, and a profile of the verify pass shows 44%
        // of cooperative-K time at under two workgroups per CU (ne01 6656 -> 1.62,
        // ne01 4096 -> 1.00). GGML_OPENCL_Q4K_COK_R2_MAXWG selects r2 when the 4-row
        // launch would produce fewer than that many workgroups. 0 = never.
        static const char * q4k_r2_maxwg_env = getenv("GGML_OPENCL_Q4K_COK_R2_MAXWG");
        static const int q4k_r2_maxwg = q4k_r2_maxwg_env ? atoi(q4k_r2_maxwg_env) : 0;
        const bool use_r2_wimg_nr = use_cok_r4_wimg && (M % 2 == 0)
                                  && ((M / 256) < q4k_r2_maxwg)
                                  && backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r2_wimg_nr != nullptr;

        // Texture + named registers, both measured wins in one kernel.
        // DEFAULT ON; opt out with GGML_OPENCL_Q4K_GEMM_COK_R4_WIMG_NR=0. muse-glimmer-30B
        // pp5 24.11 -> 24.32, pp8 38.37 -> 38.70 (+0.9% at both) against two control arms,
        // and it is strictly cheaper in resources: private memory 400 -> 272 B per
        // work-item, max workgroup size 640 -> 896.
        static const char * q4k_r4_wimg_nr_env = getenv("GGML_OPENCL_Q4K_GEMM_COK_R4_WIMG_NR");
        const bool use_r4_wimg_nr = use_cok_r4_wimg
                                  && ((q4k_r4_wimg_nr_env == nullptr) || (atoi(q4k_r4_wimg_nr_env) != 0))
                                  && backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_wimg_nr != nullptr;

        // Shape-adaptive K-split. The r4 launch is ne01/4 global over a 64-wide group, so it
        // produces ne01/256 workgroups. At or below one per compute unit the deep K-split is
        // what fills the machine; above it the narrower group fits more workgroups per CU and
        // wins by 16-19% (see ggml_cl_cok_build_q4k_nsg_alt). The threshold is expressed in
        // compute units so it follows the device rather than one measured constant.
        // GGML_OPENCL_Q4K_COK_NSG_ALT=0 opts out; _WGPCU scales the threshold.
        static const char * q4k_nsg_alt_env   = getenv("GGML_OPENCL_Q4K_COK_NSG_ALT");
        static const char * q4k_nsg_wgpcu_env = getenv("GGML_OPENCL_Q4K_COK_NSG_ALT_WGPCU");
        const int  q4k_nsg_wgpcu = q4k_nsg_wgpcu_env ? atoi(q4k_nsg_wgpcu_env) : 1;
        const bool q4k_nsg_alt_on = (q4k_nsg_alt_env == nullptr) || (atoi(q4k_nsg_alt_env) != 0);
        const size_t q4k_cok_wgs = (size_t)ne01 / 256;
        // Three arms outrank this one in the chain below and are compiled against the
        // MAIN program's COK_NSG, so the alt must decline whenever one of them wins --
        // otherwise the launch geometry would not match the kernel that ran.
        const bool use_r4_wimg_nr_alt = use_r4_wimg_nr && q4k_nsg_alt_on
                                      && !use_cok_r8 && !use_r2_wimg_nr
                                      && backend_ctx->compute_units > 0 && q4k_nsg_wgpcu > 0
                                      && (backend_ctx->split_kernel_programs || // the shared program hangs the 642L
                                          q4k_cok_wgs > (size_t)backend_ctx->compute_units * (size_t)q4k_nsg_wgpcu)
                                      && ggml_cl_cok_have_q4k_nsg_alt(backend_ctx);

        // Which small-batch kernel this shape actually gets. Three A/Bs on this file
        // have been vacuous because the dispatch never reached the kernel under test,
        // so any null result here must be able to show it ran.
        if (getenv("GGML_OPENCL_Q4K_COK_PROBE")) {
            static int n_q4k_probe = 0;
            if (n_q4k_probe < 24) {
                n_q4k_probe++;
                fprintf(stderr, "[Q4K-COK-PROBE] M=%d N=%d K=%d -> %s (r4_sv_built=%d)\n",
                        M, N, ne00,
                        use_cok_r8 ? "cok_r8" : use_r2_wimg_nr ? "cok_r2_wimg_nr"
                        : use_r4_wimg_nr_alt ? "cok_r4_wimg_nr_altnsg"
                        : use_r4_wimg_nr ? "cok_r4_wimg_nr"
                        : use_cok_r4_wimg ? "cok_r4_wimg"
                        : use_cok_r4_nrh ? "cok_r4_nrh"
                        : use_cok_r4_nr ? "cok_r4_nr" : use_cok_r4_sv ? "cok_r4_sv"
                        : use_cok_r4_ma ? "cok_r4_ma"
                        : use_cok_r4 ? "cok_r4" : use_cok_wimg ? "cok_wimg"
                        : use_cok ? "cok" : use_r1 ? "r1" : use_kimg ? "kimg" : "base_gemm",
                        backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_sv != nullptr);
                fflush(stderr);
            }
        }

        kernel = use_cok_r8    ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r8
               : use_r2_wimg_nr ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r2_wimg_nr
               : use_r4_wimg_nr_alt ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_wimg_nr_alt
               : use_r4_wimg_nr ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_wimg_nr
               : use_cok_r4_wimg ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_wimg
               : use_cok_r4_nrh ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_nrh
               : use_cok_r4_nr ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_nr
               : use_cok_r4_sv ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_sv
               : use_cok_r4_ma ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4_ma
               : use_cok_r4   ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_r4
               : use_cok_wimg ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok_wimg
               : use_cok  ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok
               : use_r1   ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_r1
               : use_kimg ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_kimg
                          : backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32;
        int padded_N = N + padding;

        if (use_kimg || use_cok_wimg || use_cok_r4_wimg) {
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &q_img));
        } else {
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &extra0_q4_k->q));
        }
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q4_k->s));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra0_q4_k->d));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extra0_q4_k->dm));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &ne01));
        CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_int),   &padded_N));
        CL_CHECK(clSetKernelArg(kernel, 9, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_int),   &ne1));
        CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_uchar), &mask_d6));
        CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_uchar), &mask_d4));
        CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_uchar), &mask_hi2));

        size_t global_work_size[3];
        size_t local_work_size[3];
        if (use_cok) {
            // (COK_SG lanes x COK_NSG subgroups): one row per lane, K split
            // across the COK_NSG subgroups. ne01 is a multiple of 64.
            // The r4 variant gives each lane 4 rows, so the row axis shrinks 4x.
            global_work_size[0] = use_cok_r8 ? (size_t)(ne01 / 8)
                                : use_r2_wimg_nr ? (size_t)(ne01 / 2)
                                : (use_cok_r4 || use_cok_r4_wimg) ? (size_t)(ne01 / 4)
                                             : (size_t)ne01;
            // the alt program was compiled with its own COK_NSG; the launch must match it
            const size_t cok_nsg_launch = use_r4_wimg_nr_alt
                                        ? (size_t)backend_ctx->q4k_cok_nsg_alt
                                        : (size_t)backend_ctx->q4k_cok_nsg;
            global_work_size[1] = cok_nsg_launch;   // COK_NSG
            global_work_size[2] = 1;
            local_work_size[0] = 64;              // COK_SG
            local_work_size[1] = cok_nsg_launch;    // COK_NSG
            local_work_size[2] = 1;
        } else if (use_r1) {
            // 1 row per WI (opt-in occupancy experiment).
            global_work_size[0] = (size_t)CEIL_DIV(ne1, 8);
            global_work_size[1] = (size_t)ne01;
            global_work_size[2] = 1;
            local_work_size[0] = 1;
            local_work_size[1] = 128;
            local_work_size[2] = 1;
        } else if (use_kimg) {
            // kimg is a 2-row tile (opt-in weights-as-image experiment).
            global_work_size[0] = (size_t)CEIL_DIV(ne1, 8);
            global_work_size[1] = (size_t)CEIL_DIV(ne01, 2);
            global_work_size[2] = 1;
            local_work_size[0] = 1;
            local_work_size[1] = 128;
            local_work_size[2] = 1;
        } else {
            // Default: x2-unified base kernel is the 4-row (gx<<2) tile.
            global_work_size[0] = (size_t)CEIL_DIV(ne1, 8);
            global_work_size[1] = (size_t)CEIL_DIV(ne01, 4);
            global_work_size[2] = 1;
            local_work_size[0] = 1;
            local_work_size[1] = 128;
            local_work_size[2] = 1;
        }

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
        if (q_img) CL_CHECK(clReleaseMemObject(q_img));
        CL_CHECK(clReleaseMemObject(b_sub_buf));
        CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
        CL_CHECK(clReleaseMemObject(b_img));
        CL_CHECK(clReleaseMemObject(b_img_trans));
    }
#else
    GGML_UNUSED(backend);
    GGML_UNUSED(src0);
    GGML_UNUSED(src1);
    GGML_UNUSED(dst);
#endif
}
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
static void ggml_cl_mul_mat_q5_K_f32_adreno_ila(ggml_backend_t backend, const ggml_tensor * src0,
                                                const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl_q5_K * extra0_q5_k = (ggml_tensor_extra_cl_q5_K *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];

    const int ne1 = dst->ne[1];

    GGML_ASSERT(ne00 % ggml_blck_size(src0->type) == 0);

    cl_context context = backend_ctx->context;
    cl_kernel kernel;

    cl_int           err;
    cl_buffer_region region;
    cl_image_format  img_fmt;
    cl_image_desc    img_desc;

    const int M = ne01;
    const int N = ne1;
    const int K = ne00;

    // Speculative-verify widths on the bin layout: the eight-column int8 cooperative-K GEMM
    // this backend runs for the noshuffle q5_K layout, over the bin plane (the bin GEMM pads
    // such a batch to its column tile). Widths from GGML_OPENCL_Q5_K_BIN_COK8_MINN (2 on the
    // X2E, 5 elsewhere) to 8; GGML_OPENCL_Q5_K_BIN_COK8=0 leaves them to the bin GEMM.
    static const bool bin_cok8_off  = ggml_cl_env_flag_zero("GGML_OPENCL_Q5_K_BIN_COK8");
    static const int  bin_cok8_minn = ggml_cl_env_int("GGML_OPENCL_Q5_K_BIN_COK8_MINN",
        backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E ? 2 : 5);
    if (!ggml_cl_a7_dp4a_few_tokens(backend_ctx, backend_ctx->mul_mat.a7_dp4a_q5_K) &&
        !bin_cok8_off && ne1 >= MAX(bin_cok8_minn, 2) && ne1 <= 8 &&
        ggml_cl_q5k_cok8_dp4a_on(backend_ctx, 5, ne01, ne00) &&
        ggml_cl_cok_have_q5k_cok8(backend_ctx) &&
        backend_ctx->mul_mat.kernel_gemm_cok8_q5_k_q8_1_dp4a_bin != nullptr) {
        cl_mem b_sub_buf = nullptr;
        region.origin = offset1;
        region.size   = (size_t)K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        const int kb8  = K / 32;
        const int nsg8 = backend_ctx->q5k_cok8_nsg;
        backend_ctx->prealloc_moe_qa.allocate(context, (size_t)8 * K * sizeof(cl_char));
        backend_ctx->prealloc_moe_da.allocate(context, (size_t)16 * kb8 * sizeof(cl_half));
        ggml_cl_cok8_view(context, backend_ctx->prealloc_moe_qa, backend_ctx->q40_cok8_qa_img, backend_ctx->q40_cok8_qa_img_buf);
        ggml_cl_cok8_view(context, backend_ctx->prealloc_moe_da, backend_ctx->q40_cok8_da_img, backend_ctx->q40_cok8_da_img_buf);

        const cl_int tbq8 = (cl_int)(ne1 * kb8);
        const cl_int kb8_arg = (cl_int)kb8;
        cl_kernel qk8 = backend_ctx->mul_mat.kernel_quant_a_q8_1_k4;
        CL_CHECK(clSetKernelArg(qk8, 0, sizeof(cl_mem), &b_sub_buf));
        CL_CHECK(clSetKernelArg(qk8, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
        CL_CHECK(clSetKernelArg(qk8, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
        CL_CHECK(clSetKernelArg(qk8, 3, sizeof(cl_int), &tbq8));
        CL_CHECK(clSetKernelArg(qk8, 4, sizeof(cl_int), &kb8_arg));
        size_t q8_local[1]  = { 64 };
        size_t q8_global[1] = { (size_t)((((size_t)tbq8 + 63) / 64) * 64) };
        backend_ctx->enqueue_ndrange_kernel(qk8, 1, q8_global, q8_local, dst);

        const int base_wg8 = ne01 / 256;
        const int ksplit8  = ggml_opencl_cok_ksplit(backend_ctx, base_wg8, kb8);
        cl_mem   out8   = extrad->data_device;
        cl_ulong outoff = offsetd;
        if (ksplit8 > 1) {
            backend_ctx->prealloc_splitk_partial.allocate(
                context, (size_t)ksplit8 * (size_t)ne01 * (size_t)ne1 * sizeof(float));
            out8   = backend_ctx->prealloc_splitk_partial.buffer;
            outoff = 0;
        }

        const cl_uchar mask_d6 = 0x3F, mask_d4 = 0x0F, mask_hi2 = 0xC0;
        const cl_int ksplit8_arg = ksplit8;
        cl_kernel ck8 = backend_ctx->mul_mat.kernel_gemm_cok8_q5_k_q8_1_dp4a_bin;
        int ai = 0;
        CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &extra0_q5_k->q));
        CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &extra0_q5_k->qh));
        CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &extra0_q5_k->s));
        CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &extra0_q5_k->d));
        CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &extra0_q5_k->dm));
        CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &backend_ctx->q40_cok8_qa_img));
        CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &backend_ctx->q40_cok8_da_img));
        CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &out8));
        CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_ulong), &outoff));
        CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_int),   &ne01));
        CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_int),   &ne1));
        CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_uchar), &mask_d6));
        CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_uchar), &mask_d4));
        CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_uchar), &mask_hi2));
        CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_int),   &ksplit8_arg));

        size_t c8_local[3]  = { 64, (size_t)nsg8, 1 };
        size_t c8_global[3] = { (size_t)(ne01 / 4), (size_t)(nsg8 * ksplit8), 1 };
        backend_ctx->enqueue_ndrange_kernel(ck8, 3, c8_global, c8_local, dst);

        if (ksplit8 > 1) {
            const cl_int rows_r = (cl_int)(ne01 * ne1);
            cl_kernel kr = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
            CL_CHECK(clSetKernelArg(kr, 0, sizeof(cl_mem),   &out8));
            CL_CHECK(clSetKernelArg(kr, 1, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kr, 2, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kr, 3, sizeof(cl_int),   &rows_r));
            CL_CHECK(clSetKernelArg(kr, 4, sizeof(cl_int),   &ksplit8_arg));
            size_t lr[3] = {64, 1, 1};
            size_t gr[3] = {(size_t)CEIL_DIV(rows_r, 64) * 64, 1, 1};
            backend_ctx->enqueue_ndrange_kernel(kr, 3, gr, lr, dst);
        }

        CL_CHECK(clReleaseMemObject(b_sub_buf));
        return;
    }

    if (ne1 == 1) {
        cl_mem b_sub_buf  = nullptr;
        cl_mem b_img      = nullptr;

        region.origin = offset1;
        region.size   = (size_t)K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        img_fmt = { CL_RGBA, CL_FLOAT };
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = (size_t)K * N / 4;
        img_desc.buffer      = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        kernel = backend_ctx->mul_mat.kernel_gemv_noshuffle_q5_k_f32_32b_trans;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extra0_q5_k->q_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q5_k->qh));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra0_q5_k->d));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extra0_q5_k->dm));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &extra0_q5_k->s));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),   &b_img));
        // K split over z for a narrow weight: the 512-row q5_K shared-expert gate/up of
        // Qwen4-35B-A3B UD-IQ1_M launch 8 workgroups (21 us/call, ~34 GB/s on the 850).
        // Each slice keeps >= 2 passes of the 8 subgroups. GGML_OPENCL_Q5K_32BT_KSPLIT:
        // 0/1 = off, N = force N slices.
        static const int q5k_ks_env = ggml_cl_env_int("GGML_OPENCL_Q5K_32BT_KSPLIT", -1);
        const int nsub = ne00 / 32;
        const int wgs  = ne01 / 64;
        int ks = 1;
        if (backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32) {
            if (q5k_ks_env > 1) {
                ks = std::min(q5k_ks_env, std::max(1, nsub / 8));
            } else if (q5k_ks_env < 0) {
                while (wgs * ks * 2 <= 48 && nsub / (8 * ks * 2) >= 2) {
                    ks *= 2;
                }
            }
        }
        cl_mem   out_buf = extrad->data_device;
        cl_ulong out_off = offsetd;
        if (ks > 1) {
            backend_ctx->prealloc_splitk_partial.allocate(context, (size_t) ks * ne01 * sizeof(float));
            out_buf = backend_ctx->prealloc_splitk_partial.buffer;
            out_off = 0;
        }
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_mem),   &out_buf));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_ulong), &out_off));
        CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(kernel, 9, sizeof(cl_int),   &ne01));

        size_t local_work_size[3]  = { 64, 8, 1 };
        size_t global_work_size[3] = { (size_t)ne01, 8, (size_t) ks };
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        if (ks > 1) {
            cl_kernel kr = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
            CL_CHECK(clSetKernelArg(kr, 0, sizeof(cl_mem),   &out_buf));
            CL_CHECK(clSetKernelArg(kr, 1, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kr, 2, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kr, 3, sizeof(cl_int),   &ne01));
            CL_CHECK(clSetKernelArg(kr, 4, sizeof(cl_int),   &ks));
            size_t lr[3] = {64, 1, 1};
            size_t gr[3] = {(size_t) CEIL_DIV(ne01, 64) * 64, 1, 1};
            backend_ctx->enqueue_ndrange_kernel(kr, 3, gr, lr, dst);
        }

        CL_CHECK(clReleaseMemObject(b_img));
        CL_CHECK(clReleaseMemObject(b_sub_buf));
    } else {
        static const char * q5_k_bin_dp4a_env = getenv("GGML_OPENCL_Q5_K_BIN_DP4A");
                     bool   q5_k_bin_dp4a_on  = q5_k_bin_dp4a_env
                                                  ? (atoi(q5_k_bin_dp4a_env) != 0)
                                                  : true;
        // dot prod has to be available
        q5_k_bin_dp4a_on = backend_ctx->has_integer_dot_product && q5_k_bin_dp4a_on;

        if (q5_k_bin_dp4a_on && backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_q8_1_dp4a_ila_a8_bin) {
            const int    dp4a_N_pad = CEIL_DIV(N, 32) * 32;
            const size_t n_blocks   = (size_t)dp4a_N_pad * (K / 32);

            backend_ctx->prealloc_moe_qa.allocate(context, (size_t)dp4a_N_pad * K * sizeof(cl_char));
            backend_ctx->prealloc_moe_da.allocate(context, n_blocks * sizeof(cl_half));
            backend_ctx->prealloc_moe_sa.allocate(context, n_blocks * sizeof(cl_half));

            cl_mem b_sub = nullptr;
            region.origin = offset1;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((b_sub = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            cl_int    tb = (cl_int)((size_t)N * (K / 32));
            cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
            CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &b_sub));
            CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
            size_t q_local[1]  = { 64 };
            size_t q_global[1] = { (size_t)CEIL_DIV(tb, 64) * 64 };
            backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

            cl_mem d_sub = nullptr;
            cl_mem d_img = nullptr;
            region.origin = offsetd;
            region.size   = (size_t)M * N * sizeof(float);
            CL_CHECK((d_sub = clCreateSubBuffer(extrad->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            img_fmt = { CL_R, CL_FLOAT };
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = (size_t)M * N;
            img_desc.buffer      = d_sub;
            CL_CHECK((d_img = clCreateImage(context, CL_MEM_WRITE_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_q8_1_dp4a_ila_a8_bin;

            cl_uint k_arg = 0;
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q5_k->q_img));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q5_k->qh));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q5_k->d));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q5_k->dm));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q5_k->s));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &d_img));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_uint), &ne00));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_uint), &ne01));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_int),  &N));

            size_t local_work_size_dp4a[3]  = { 64, 1, 1 };
            size_t global_work_size_dp4a[3] = { 64, (size_t)(M / 64), (size_t)(dp4a_N_pad / 32) };
            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size_dp4a, local_work_size_dp4a, dst);

            CL_CHECK(clReleaseMemObject(b_sub));
            CL_CHECK(clReleaseMemObject(d_img));
            CL_CHECK(clReleaseMemObject(d_sub));
            return;
        }

        const int gemm_tile_n = 64;
        int N_pad = CEIL_DIV(N, gemm_tile_n) * gemm_tile_n;

        const bool have_a8 = backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_32b_trans_ila_a8_bin != nullptr;

        if (ggml_cl_mul_mat_a7_dp4a(backend_ctx, backend_ctx->mul_mat.a7_dp4a_q5_K, {
                { extra0_q5_k->q,  CL_RG, CL_UNSIGNED_INT32, (size_t)M * K / 16 },
                { extra0_q5_k->qh, CL_R,  CL_UNSIGNED_INT16, (size_t)M * K / 16 },
                { extra0_q5_k->d,  CL_RG, CL_HALF_FLOAT,     (size_t)M * K / 512 },
                { extra0_q5_k->dm, CL_RG, CL_HALF_FLOAT,     (size_t)M * K / 512 },
                { extra0_q5_k->s,  CL_R,  CL_UNSIGNED_INT16, (size_t)M * K / 256 * 6 } }, src0, src1, dst)) {
            return;
        }

        if (!have_a8) {
            cl_mem b_src_sub = nullptr;
            cl_mem b_pad_sub = nullptr;
            cl_mem b_buf     = nullptr;
            region.origin = offset1;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((b_src_sub = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
            if (N_pad == N) {
                b_buf = b_src_sub;
            } else {
                size_t padded_bytes = (size_t)K * N_pad * sizeof(float);
                backend_ctx->prealloc_act_trans.allocate(context, padded_bytes);
                region.origin = 0;
                region.size   = padded_bytes;
                CL_CHECK((b_pad_sub = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

                const float b_pad_zero = 0.0f;
                CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, b_pad_sub, &b_pad_zero, sizeof(float),
                                             0, padded_bytes, 0, NULL, NULL));
                CL_CHECK(clEnqueueCopyBuffer(backend_ctx->queue, b_src_sub, b_pad_sub, 0, 0, (size_t)K * N * sizeof(float), 0, NULL, NULL));
                b_buf = b_pad_sub;
            }

            img_fmt = { CL_R, CL_FLOAT };
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = (size_t)K * N_pad;
            img_desc.buffer      = b_buf;
            cl_mem b_img_a7;
            CL_CHECK((b_img_a7 = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            const int c_offset_for_kernel = (int)offsetd;

            int line_stride_B = K * (int)sizeof(float);
            int line_stride_C = M * (int)sizeof(float);

            kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_32b_trans_ila_a7_bin;
            cl_uint k_arg = 0;
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q5_k->q_img));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q5_k->qh));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q5_k->d));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q5_k->dm));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q5_k->s));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &b_img_a7));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &offset1));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &c_offset_for_kernel));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_uint), &ne00));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_uint), &ne01));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &line_stride_B));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &line_stride_C));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &N));

            size_t local_work_size[3]  = { 64, 2, 4 };
            size_t m_tiles = (size_t)CEIL_DIV(M, 64);
            size_t global_y = ((m_tiles + 1) / 2) * 2;
            size_t global_work_size[3] = { 64, global_y, (size_t)CEIL_DIV(N_pad, 32) };
            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

            CL_CHECK(clReleaseMemObject(b_img_a7));
            if (b_src_sub) {
                CL_CHECK(clReleaseMemObject(b_src_sub));
            }
            if (b_pad_sub) {
                CL_CHECK(clReleaseMemObject(b_pad_sub));
            }
            return;
        }

        cl_mem b_sub_buf = nullptr;
        cl_mem b_padded  = nullptr;
        cl_mem b_buf     = nullptr;
        if (N_pad == N) {
            region.origin = offset1;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
            b_buf = b_sub_buf;
        } else {
            CL_CHECK((b_padded = clCreateBuffer(context, CL_MEM_READ_WRITE, (size_t)K * N_pad * sizeof(float), NULL, &err), err));
            const float zero = 0.0f;
            CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, b_padded, &zero, sizeof(zero), 0, (size_t)K * N_pad * sizeof(float), 0, NULL, NULL));
            CL_CHECK(clEnqueueCopyBuffer(backend_ctx->queue, extra1->data_device, b_padded, offset1, 0, (size_t)K * N * sizeof(float), 0, NULL, NULL));
            b_buf = b_padded;
        }

        img_fmt = { CL_R, CL_FLOAT };
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = (size_t)K * N_pad;
        img_desc.buffer      = b_buf;
        cl_mem b_img;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        region.origin = offsetd;
        region.size   = (size_t)M * N * sizeof(float);
        cl_mem d_sub_buf;
        CL_CHECK((d_sub_buf = clCreateSubBuffer(extrad->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
        img_fmt = { CL_R, CL_FLOAT };
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = (size_t)M * N;
        img_desc.buffer      = d_sub_buf;
        cl_mem d_img;
        CL_CHECK((d_img = clCreateImage(context, CL_MEM_WRITE_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_32b_trans_ila_a8_bin;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),  &extra0_q5_k->q_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),  &extra0_q5_k->qh));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),  &extra0_q5_k->d));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),  &extra0_q5_k->dm));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),  &extra0_q5_k->s));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),  &b_img));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_mem),  &d_img));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_uint), &ne00));
        CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_uint), &ne01));
        CL_CHECK(clSetKernelArg(kernel, 9, sizeof(int),     &N));

        size_t local_work_size[3]  = { 64, 2, 2 };
        size_t m_tiles = (size_t)CEIL_DIV(M, 64);
        size_t global_work_size[3] = { 64, m_tiles, (size_t)CEIL_DIV(N_pad, gemm_tile_n) };
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(b_img));
        if (b_sub_buf) {
            CL_CHECK(clReleaseMemObject(b_sub_buf));
        }
        if (b_padded) {
            CL_CHECK(clReleaseMemObject(b_padded));
        }
        CL_CHECK(clReleaseMemObject(d_img));
        CL_CHECK(clReleaseMemObject(d_sub_buf));
    }
}

void ggml_cl_mul_mat_q5_K_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl_q5_K * extra0_q5_k = (ggml_tensor_extra_cl_q5_K *)src0->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];
    const int ne1  = dst->ne[1];

    GGML_ASSERT(ne00 % ggml_blck_size(src0->type) == 0);

    cl_context context = backend_ctx->context;
    cl_kernel kernel;

    cl_int           err;
    cl_image_format  img_fmt;
    cl_image_desc    img_desc;
    cl_buffer_region region;

    int M = ne01;
    int N = ne1;
    int K = ne00;

    cl_uchar mask_d6  = 0x3F;
    cl_uchar mask_d4  = 0x0F;
    cl_uchar mask_hi2 = 0xC0;

    // Multi-column (N=3) verify GEMV for q5_K: route the spec/MTP verify batch
    // (ne1==3) onto the efficient GEMV path instead of the transposed-GEMM dead-
    // zone (gemm_noshuffle_q5_k, the #2 chunk of MTP decode on a Q4_0-mix model
    // after q4_0 mc3). Reuses the ne1==1 GEMV image setup (q + qh + activations).
    // Default on for X2E, GGML_OPENCL_Q5_K_MC3=0/1 forces it. Per-layer only (ne01 < 32768).
    static const char * q5k_mc3_env = getenv("GGML_OPENCL_Q5_K_MC3");
    const bool q5k_mc3 = q5k_mc3_env ? atoi(q5k_mc3_env) != 0 : backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E;
    const bool use_q5k_mc3 = ggml_cl_mc_gemv_ok(backend_ctx) && q5k_mc3 && (ne1 >= 2 && ne1 <= 4) && (ne01 < 32768);

    const bool use_bin = use_q5_k_bin_kernels(backend_ctx, src0);

    if (use_bin && ggml_cl_mul_mat_coopmat(backend_ctx, backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_coopmat,
            { extra0_q5_k->q, extra0_q5_k->qh, extra0_q5_k->s, extra0_q5_k->d, extra0_q5_k->dm }, src1, dst, K, M, N)) {
        return;
    }

    if (use_bin) {
        if (use_q5k_mc3) {
            static bool warned = false;
            if (!warned) {
                GGML_LOG_WARN("ggml_opencl: GGML_OPENCL_Q5_K_MC3 is bypassed by Q5_K binary kernels\n");
                warned = true;
            }
        }
        ggml_cl_mul_mat_q5_K_f32_adreno_ila(backend, src0, src1, dst);
        return;
    }


    // The weight images below are the only ones sized by the WEIGHT. When they do not fit
    // (an oversized head kept on this path by GGML_OPENCL_Q5K_BIG_HEAD_GPU), fall through
    // to the GEMM section, which reads the same transposed layout out of buffers.
    const bool q5k_w_img_fit = q5_K_weight_images_fit(backend_ctx, src0);
    if ((ne1 == 1 || use_q5k_mc3) && q5k_w_img_fit) {
        cl_mem q_img  = nullptr;
        cl_mem qh_img = nullptr;
        cl_mem b_sub_buf = nullptr;
        cl_mem b_img = nullptr;

        // image for q (CL_R, CL_UNSIGNED_INT32): width = M*K/2/4
        img_fmt = {CL_R, CL_UNSIGNED_INT32};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = M * K / 2 / 4;
        img_desc.buffer      = extra0_q5_k->q;
        CL_CHECK((q_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // image for qh (CL_R, CL_HALF_FLOAT): width = M*K/16
        img_fmt = {CL_R, CL_HALF_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = M * K / 16;
        img_desc.buffer      = extra0_q5_k->qh;
        CL_CHECK((qh_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // subbuffer for activations
        region.origin = offset1;
        region.size   = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for activations (CL_RGBA, CL_FLOAT): width = K*N/4
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer      = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        kernel = use_q5k_mc3 ? backend_ctx->mul_mat.kernel_gemv_noshuffle_q5_k_f32_mc3
                             : backend_ctx->mul_mat.kernel_gemv_noshuffle_q5_k_f32;

        CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &q_img));
        CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &qh_img));
        CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0_q5_k->d));
        CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra0_q5_k->dm));
        CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra0_q5_k->s));
        CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_mem),   &b_img));
        CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_int),   &ne01));
        CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_uchar), &mask_d6));
        CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_uchar), &mask_d4));
        CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_uchar), &mask_hi2));
        if (use_q5k_mc3) {
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_int), &ne1));  // n_cols
        }

        // Wide K-split for the q5_K decode GEMV. An ablation of this kernel says it is
        // LATENCY-bound, not bandwidth- or ALU-bound: dropping the dequant ALU costs
        // -0.19%, the weight-plane reads are 53% of it, and dropping the scale path -- a
        // dependency of the dequant -- buys 30%. Extra waves per SP hide that latency at
        // zero per-wave register cost (issuing all 12 weight loads up front instead, i.e.
        // more parallelism per wave, REGRESSED 3%).
        // Measured X2-90, matched pairs, non-profiling build: muse-glimmer
        // -kquant-dynamic (44.8% q5_K) tg128 +9.27% / +9.17% at 8, kernel time -18.0%.
        // Null controls: the 17gb build (~no q5_K) -0.16% tg, and pp512 neutral on both
        // (prefill uses the GEMM path). 16 caps back to 8 here anyway
        // (CL_KERNEL_WORK_GROUP_SIZE = 512 for this kernel on X2-90).
        // Gated on the SPECIFIC gen, not gen_level: A8X (Adreno 840) resolves to the same
        // GEN_LEVEL_X2 as X2E, and the sibling q6_K widening REGRESSED 6.3%, so this is
        // not safe to extrapolate to unmeasured gens. Widen once 840/740/850 are done.
        // Opt out / sweep with GGML_OPENCL_Q5K_GEMV_WIDE=N; mc3 stays at 4 (its own
        // reduction is still hard-coded to a 4-way split).
        static const int q5k_wide_env = []{
            const char * e = std::getenv("GGML_OPENCL_Q5K_GEMV_WIDE");
            return (e && e[0]) ? atoi(e) : -1;
        }();
        //
        // ...but 8 is a per-LAYER number, and nsg_y is a pure K-split: it only pays
        // when the ROW dimension leaves the GPU short of work. A vocab-scale output
        // head already launches ~1000 workgroups from rows alone, so extra K-split
        // subgroups buy no parallelism and cost a wider local-memory reduction.
        //
        // Measured X2-90, and the two ends disagree, which is why this is keyed on
        // the row count rather than being one constant:
        //   Llama-3.2-3B UD-IQ1_S, q5_K head 128256 x 3072 = 1002 row-workgroups
        //     8 -> 2: head 11.21 -> 4.40 ms/call (2.55x, 27.8 -> 61.5 GB/s),
        //     GPU busy 1561 -> 1340 ms, tg64 20.93 -> 23.93 (+14.4%);
        //     UD-IQ2_M the same, +13.2%
        //   Qwen3.8-27B UD-IQ4_XS, q5_K per-layer 17408 and 5120 = 136 and 40
        //     8 -> 2: tg32 5.328 -> 5.091, -4.4%. 8 stays correct here.
        // The threshold sits between those two, at a row count only an output head
        // reaches. Narrowing is applied only where the 8 was measured (X2E); other
        // gens default to 4 already and are not measured at head scale.
        const size_t q5k_row_wgs = CEIL_DIV((size_t)ne01 / 2, (size_t)64);
        const int q5k_wide_gen = (backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E ? 8 : 4);
        const int q5k_wide = q5k_wide_env > 0 ? q5k_wide_env
                           : (q5k_wide_gen == 8 && q5k_row_wgs >= 512 ? 2 : q5k_wide_gen);
        size_t nsg_y = use_q5k_mc3 ? 4 : (size_t)q5k_wide;
        // Cap by the kernel's real max WG: an lws above CL_KERNEL_WORK_GROUP_SIZE aborts
        // the dispatch with CL_INVALID_WORK_GROUP_SIZE (-54). nsg_y is a pure K-split, so
        // halving it stays coherent -- just a narrower split.
        {
            const size_t maxwg = backend_ctx->get_kernel_workgroup_size(kernel);
            while (nsg_y > 1 && 64 * nsg_y > maxwg) { nsg_y >>= 1; }
        }

        size_t local_work_size[3]  = {64, nsg_y, 1};
        size_t global_work_size[3] = {(size_t)CEIL_DIV(ne01/2, 64)*64, nsg_y, 1};

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(q_img));
        CL_CHECK(clReleaseMemObject(qh_img));
        CL_CHECK(clReleaseMemObject(b_sub_buf));
        CL_CHECK(clReleaseMemObject(b_img));
    } else {
        cl_mem b_sub_buf      = nullptr;
        cl_mem b_sub_buf_trans = nullptr;
        cl_mem b_img          = nullptr;
        cl_mem b_img_trans    = nullptr;

        // subbuffer for activations
        region.origin = offset1;
        region.size   = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // q5_K eight-column cok+dp4a for ne1 = 5..8, the DFlash2 verify width, ahead of the
        // f16 transpose: the q4_0 twin's dispatch with the q5_K planes and scale/sum texel.
        const bool q5k_is_output_w = strncmp(src0->name, "output", 6) == 0 ||
                                     strncmp(src0->name, "token_embd", 10) == 0;
        if (!q5k_is_output_w && ggml_cl_q5k_cok8_dp4a_on(backend_ctx, ne1, ne01, ne00)
            && ggml_cl_cok_have_q5k_cok8(backend_ctx)) {
            const int kb8  = K / 32;
            const int nsg8 = backend_ctx->q5k_cok8_nsg;

            // Allocated at the kernel's width of 8 columns; the surplus columns compute on
            // whatever the buffer holds and are dropped at the store.
            backend_ctx->prealloc_moe_qa.allocate(context, (size_t)8 * K * sizeof(cl_char));
            backend_ctx->prealloc_moe_da.allocate(context, (size_t)16 * kb8 * sizeof(cl_half));
            ggml_cl_cok8_view(context, backend_ctx->prealloc_moe_qa, backend_ctx->q40_cok8_qa_img, backend_ctx->q40_cok8_qa_img_buf);
            ggml_cl_cok8_view(context, backend_ctx->prealloc_moe_da, backend_ctx->q40_cok8_da_img, backend_ctx->q40_cok8_da_img_buf);

            const cl_int tbq8 = (cl_int)(ne1 * kb8);
            const cl_int kb8_arg = (cl_int)kb8;
            cl_kernel qk8 = backend_ctx->mul_mat.kernel_quant_a_q8_1_k4;
            CL_CHECK(clSetKernelArg(qk8, 0, sizeof(cl_mem), &b_sub_buf));
            CL_CHECK(clSetKernelArg(qk8, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(qk8, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(qk8, 3, sizeof(cl_int), &tbq8));
            CL_CHECK(clSetKernelArg(qk8, 4, sizeof(cl_int), &kb8_arg));
            size_t q8_local[1]  = { 64 };
            size_t q8_global[1] = { (size_t)((((size_t)tbq8 + 63) / 64) * 64) };
            backend_ctx->enqueue_ndrange_kernel(qk8, 1, q8_global, q8_local, dst);

            const int base_wg8 = ne01 / 256;
            static const bool q5k_cok8_splitk_on = []{
                const char * e = getenv("GGML_OPENCL_Q5K_COK_SPLITK"); return !(e && atoi(e) == 0);
            }();
            const int ksplit8 = q5k_cok8_splitk_on ? ggml_opencl_cok_ksplit(backend_ctx, base_wg8, kb8) : 1;

            if (getenv("GGML_OPENCL_Q40_COK_PROBE")) {
                static int n_q5k_cok8_probe = 0;
                if (n_q5k_cok8_probe < 24) {
                    n_q5k_cok8_probe++;
                    fprintf(stderr, "[Q5K-COK-PROBE] M=%d N=%d K=%d -> q5k_cok8_dp4a (nsg=%d ksplit=%d)\n",
                            (int)ne01, (int)ne1, (int)ne00, nsg8, ksplit8);
                    fflush(stderr);
                }
            }

            cl_mem   out8   = extrad->data_device;
            cl_ulong outoff = offsetd;
            if (ksplit8 > 1) {
                backend_ctx->prealloc_splitk_partial.allocate(
                    context, (size_t)ksplit8 * (size_t)ne01 * (size_t)ne1 * sizeof(float));
                out8   = backend_ctx->prealloc_splitk_partial.buffer;
                outoff = 0;
            }

            const cl_int ksplit8_arg = ksplit8;
            cl_kernel ck8 = backend_ctx->mul_mat.kernel_gemm_cok8_q5_k_q8_1_dp4a;
            int ai = 0;
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &extra0_q5_k->q));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &extra0_q5_k->qh));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &extra0_q5_k->s));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &extra0_q5_k->d));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &extra0_q5_k->dm));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &backend_ctx->q40_cok8_qa_img));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &backend_ctx->q40_cok8_da_img));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &out8));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_ulong), &outoff));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_int),   &ne01));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_int),   &ne00));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_int),   &ne1));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_uchar), &mask_d6));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_uchar), &mask_d4));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_uchar), &mask_hi2));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_int),   &ksplit8_arg));

            size_t c8_local[3]  = { 64, (size_t)nsg8, 1 };
            size_t c8_global[3] = { (size_t)(ne01 / 4), (size_t)(nsg8 * ksplit8), 1 };
            backend_ctx->enqueue_ndrange_kernel(ck8, 3, c8_global, c8_local, dst);

            if (ksplit8 > 1) {
                const cl_int rows_r = (cl_int)(ne01 * ne1);
                cl_kernel kr = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
                CL_CHECK(clSetKernelArg(kr, 0, sizeof(cl_mem),   &out8));
                CL_CHECK(clSetKernelArg(kr, 1, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kr, 2, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kr, 3, sizeof(cl_int),   &rows_r));
                CL_CHECK(clSetKernelArg(kr, 4, sizeof(cl_int),   &ksplit8_arg));
                size_t lr[3] = {64, 1, 1};
                size_t gr[3] = {(size_t)CEIL_DIV(rows_r, 64) * 64, 1, 1};
                backend_ctx->enqueue_ndrange_kernel(kr, 3, gr, lr, dst);
            }

            CL_CHECK(clReleaseMemObject(b_sub_buf));
            return;
        }

        // image for activations
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer      = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // pad N to multiple of 8
        int extra_elements = N % 8;
        int padding = 0;
        if (extra_elements > 0) {
            padding = 8 - extra_elements;
        }

        // subbuffer for transposed activations
        region.origin = 0;
        region.size   = K * (N + padding) * sizeof(float) / 2;
        backend_ctx->prealloc_act_trans.allocate(context, region.size);
        CL_CHECK((b_sub_buf_trans = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for transposed activations
        img_fmt = {CL_RGBA, CL_HALF_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * (N + padding) / 4;
        img_desc.buffer      = b_sub_buf_trans;
        CL_CHECK((b_img_trans = clCreateImage(context, 0, &img_fmt, &img_desc, NULL, &err), err));

        // transpose activations
        int height_B       = N / 4;
        if (height_B == 0) height_B = 1;
        int width_B        = K / 4;
        int padded_height_B = (N + padding) / 4;

        kernel = backend_ctx->mul_mat.kernel_transpose_32_16;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &b_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int),    &height_B));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int),    &width_B));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int),    &padded_height_B));

        size_t local_work_size_t[2]  = {1, 16};
        size_t global_work_size_t[2] = {(size_t)width_B, (size_t)padded_height_B};
        backend_ctx->enqueue_ndrange_kernel(kernel, 2, global_work_size_t, local_work_size_t, dst);

        // dp4a (int8) dense q5_K prefill GEMM. q5_K previously had NO dp4a path
        // (unlike q4_K/q6_K) so dense prefill fell back to the f16 GEMM (~2x slower).
        // Quantize the [N,K] activations to q8_1 and int8-dp4a over the transposed
        // q5_K weight (q nibbles + qh hi-plane). Large-batch (prefill, ne1>8) only;
        // the transpose output above is unused here. DEFAULT ON Adreno X2E (same gate
        // as q4_K/q6_K dense dp4a); opt out GGML_OPENCL_Q5K_DENSE_DP4A=0.
        static const char * q5k_dense_dp4a_env = getenv("GGML_OPENCL_Q5K_DENSE_DP4A");
                     bool   q5k_dense_dp4a_on  = q5k_dense_dp4a_env
            ? (atoi(q5k_dense_dp4a_env) != 0)
            : adreno_dense_dp4a_default_on(backend_ctx);
        if (q5k_dense_dp4a_on && ne1 > 8 && (ne00 % 32 == 0) && (ne01 % 64 == 0)) {
            const int Mm = ne01, Nn = ne1, Kk = ne00;
            const size_t n_blocks = (size_t)Nn * (Kk / 32);
            backend_ctx->prealloc_moe_qa.allocate(context, (size_t)Nn * Kk * sizeof(cl_char));
            backend_ctx->prealloc_moe_da.allocate(context, n_blocks * sizeof(cl_half));
            backend_ctx->prealloc_moe_sa.allocate(context, n_blocks * sizeof(cl_half));

            cl_int tb = (cl_int)n_blocks;
            cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
            CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &b_sub_buf));
            CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
            size_t q_local[1]  = { 64 };
            size_t q_global[1] = { (size_t)(((n_blocks + 63) / 64) * 64) };
            backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

            const bool use_narrow = (backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_q8_1_dp4a_narrow != nullptr)
                                 && (Nn <= backend_ctx->q5k_dp4a_narrow_max);
            // uint4 activation tile on the wide tile (#30753). GGML_OPENCL_Q5_K_DP4A_ALDS4=0 opts out.
            static const char * q5_K_alds4_env = getenv("GGML_OPENCL_Q5_K_DP4A_ALDS4");
            const bool q5_K_alds4_on = (q5_K_alds4_env == nullptr) || (atoi(q5_K_alds4_env) != 0);
            cl_kernel dk = use_narrow ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_q8_1_dp4a_narrow
                         : (q5_K_alds4_on && backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_q8_1_dp4a_act_vload4 != nullptr)
                                      ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_q8_1_dp4a_act_vload4
                                      : backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_q8_1_dp4a;
            int ai = 0;
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_q5_k->q));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_q5_k->qh));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_q5_k->s));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_q5_k->d));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_q5_k->dm));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &Mm));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &Nn));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &Kk));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_uchar), &mask_d6));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_uchar), &mask_d4));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_uchar), &mask_hi2));
            size_t d_local[3]  = { 64, 1, 1 };
            // Must match the compile-time TILESIZE_N of the kernel picked above.
            const int q5k_ts = use_narrow ? backend_ctx->q5k_dp4a_ts_narrow : 32;
            size_t d_global[3] = { 64, (size_t)(Mm / 64), (size_t)CEIL_DIV(Nn, q5k_ts) };
            backend_ctx->enqueue_ndrange_kernel(dk, 3, d_global, d_local, dst);

            CL_CHECK(clReleaseMemObject(b_sub_buf));
            CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
            CL_CHECK(clReleaseMemObject(b_img));
            CL_CHECK(clReleaseMemObject(b_img_trans));
            return;
        }

        // gemm
        // Cooperative-K small-batch (n_q in [2..8]) path: intra-WG K-split,
        // mirrors the q4_K/q6_K _cok win. DEFAULT ON; opt out with
        // GGML_OPENCL_Q5K_GEMM_COK=0. q5_K is the #2 verify chunk on Qwen3.5
        // spec/MTP (~32% of the ne1=4 batch, on the slow base GEMM). Same output-
        // weight guard as q6_K cok (K-reassociation is coherent but not bit-exact,
        // which only matters for the tied lm_head); require ne01 % 64 == 0 since
        // the cok grid is (ne01 rows x 8 subgroups, local 64) — otherwise fall
        // back to the base GEMM. ne1==1 (GEMV) and prefill (ne1>8) never reach here.
        static const char * q5k_cok_env = getenv("GGML_OPENCL_Q5K_GEMM_COK");
        static const bool q5k_gemm_cok  = (q5k_cok_env == nullptr) || (atoi(q5k_cok_env) != 0);
        const bool is_output_w = strncmp(src0->name, "output", 6) == 0 ||
                                 strncmp(src0->name, "token_embd", 10) == 0;
        const bool use_q5k_cok = q5k_gemm_cok && (ne1 >= 2 && ne1 <= 8) &&
                                 !is_output_w && (ne01 % 64 == 0);

        // 4 output rows per lane. The 1-row kernel loads 2 bytes of q and 1 of qh per lane per
        // 4 K-values where a GEMV loads 16, so it is issue bound, not bandwidth bound: on the
        // X2-90 it runs Qwen3.8-27B's ssm_out (21.6 MB) in 429 us, i.e. 50 GB/s against a
        // 152 GB/s bus. Four adjacent rows vector-load together and share the activation.
        //
        // 🔴 r4 QUARTERS the workgroup count, which is free when the row axis is generous and
        // ruinous when it is not. ssm_out is 5120 rows: 80 workgroups at 1 row per lane, which
        // is 5 full waves on 16 CUs, and 20 at 4 rows per lane, which is 1.25. Measured at n=4:
        //
        //     shape          1-row wg   r4 wg    1-row      r4
        //     4096 x 14336      64        16     803.3   630.8   -21.5%
        //     5120 x  6144      80        20     432.8   508.3   +17.5%   <- ssm_out
        //
        // So r4 ALONE is a REGRESSION on the shape this kernel actually runs, and the m=4096
        // entry in the perf list cannot show it because 4096 is a full wave either way. Split K
        // back across workgroups and both effects are kept; ggml_opencl_cok_ksplit() reads the
        // r4 workgroup count, so 4096 rows stay on the plain r4 kernel and 5120 rows get
        // ksplit 4.
        // DEFAULT ON; opt out with GGML_OPENCL_Q5K_GEMM_COK_R4=0.
        static const char * q5k_cok_r4_env = getenv("GGML_OPENCL_Q5K_GEMM_COK_R4");
        const bool use_q5k_cok_r4 = use_q5k_cok
                                 && ((q5k_cok_r4_env == nullptr) || (atoi(q5k_cok_r4_env) != 0))
                                 && backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_cok_r4 != nullptr
                                 && (ne01 % 4 == 0);

        static const int q5k_splitk_env = []{
            const char * e = getenv("GGML_OPENCL_Q5K_COK_SPLITK"); return e ? atoi(e) : -1;
        }();
        const int q5k_base_wg = (int)(ne01 / 256);
        int q5k_ksplit = 1;
        if (use_q5k_cok_r4 && q5k_splitk_env != 0 && q5k_base_wg > 0 &&
            backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_cok_r4_splitk != nullptr) {
            q5k_ksplit = ggml_opencl_cok_ksplit(backend_ctx, q5k_base_wg, (int)(ne00 / 32));
        }
        const bool use_q5k_splitk = use_q5k_cok_r4 && (q5k_ksplit > 1);

        kernel = use_q5k_splitk  ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_cok_r4_splitk
               : use_q5k_cok_r4  ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_cok_r4
               : use_q5k_cok     ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_cok
                                 : backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32;
        int padded_N = N + padding;

        cl_mem q5k_partial = nullptr;
        const cl_ulong q5k_zero = 0;
        if (use_q5k_splitk) {
            backend_ctx->prealloc_splitk_partial.allocate(
                backend_ctx->context, (size_t)q5k_ksplit * (size_t)ne01 * (size_t)ne1 * sizeof(float));
            q5k_partial = backend_ctx->prealloc_splitk_partial.buffer;
        }

        CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q5_k->q));
        CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q5_k->qh));
        CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0_q5_k->s));
        CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra0_q5_k->d));
        CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra0_q5_k->dm));
        CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_mem),   &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   use_q5k_splitk ? &q5k_partial : &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), use_q5k_splitk ? &q5k_zero : &offsetd));
        CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_int),   &ne01));
        CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_int),   &padded_N));
        CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_int),   &ne1));
        CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_uchar), &mask_d6));
        CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_uchar), &mask_d4));
        CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_uchar), &mask_hi2));
        if (use_q5k_splitk) {
            CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_int), &q5k_ksplit));
        }

        size_t global_work_size[3];
        size_t local_work_size[3];
        if (use_q5k_cok) {
            // r4 gives each lane 4 rows, so the row axis shrinks 4x; ksplit spreads the K
            // split across workgroups to put the wave count back.
            global_work_size[0] = use_q5k_cok_r4 ? (size_t)(ne01 / 4) : (size_t)ne01;
            // COK_NSG x K slices, from the build rather than a literal (see q4_1 above).
            global_work_size[1] = (size_t)(backend_ctx->q5k_cok_nsg_eff * q5k_ksplit);
            global_work_size[2] = 1;
            local_work_size[0] = 64;              // COK_SG
            local_work_size[1] = (size_t)backend_ctx->q5k_cok_nsg_eff;    // COK_NSG
            local_work_size[2] = 1;
        } else {
            global_work_size[0] = (size_t)CEIL_DIV(ne1, 8);
            global_work_size[1] = (size_t)CEIL_DIV(ne01, 4);
            global_work_size[2] = 1;
            local_work_size[0] = 1;
            local_work_size[1] = 128;
            local_work_size[2] = 1;
        }

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        if (use_q5k_splitk) {
            // Sum the per-slice partials; the GEMV reduce is reused verbatim over the
            // [ne1][ne01] output region.
            const cl_int rows = (cl_int)(ne01 * ne1);
            cl_kernel kr = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
            CL_CHECK(clSetKernelArg(kr, 0, sizeof(cl_mem),   &q5k_partial));
            CL_CHECK(clSetKernelArg(kr, 1, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kr, 2, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kr, 3, sizeof(cl_int),   &rows));
            CL_CHECK(clSetKernelArg(kr, 4, sizeof(cl_int),   &q5k_ksplit));
            size_t lr[3] = {64, 1, 1};
            size_t gr[3] = {(size_t)CEIL_DIV(rows, 64) * 64, 1, 1};
            backend_ctx->enqueue_ndrange_kernel(kr, 3, gr, lr, dst);
        }

        CL_CHECK(clReleaseMemObject(b_sub_buf));
        CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
        CL_CHECK(clReleaseMemObject(b_img));
        CL_CHECK(clReleaseMemObject(b_img_trans));
    }
}
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS

// q6_K twin of the eight-column gate. Rows need only be a multiple of 4 (the lm_head has
// 151936); K a multiple of 256. GGML_OPENCL_Q6K_COK8_DP4A=0 restores the f16 kernels.
static bool ggml_cl_q6k_cok8_dp4a_on(const ggml_backend_opencl_context * backend_ctx,
                                     int64_t ne1, int64_t ne01, int64_t ne00) {
    static const char * const e = getenv("GGML_OPENCL_Q6K_COK8_DP4A");
    if (e && *e && atoi(e) == 0) {
        return false;
    }
    return backend_ctx->has_integer_dot_product
        && !(backend_ctx->gpu_family == GPU_FAMILY::ADRENO
             && backend_ctx->gen_level <= GEN_LEVEL_A7X)
        && !adreno_art_compiler_quirks(backend_ctx)
        && ne1 >= 5 && ne1 <= 8
        && (ne01 % 4) == 0
        && (ne00 % 256) == 0;
}

// gemm_cok8_q6_k_q8_1_dp4a (q6_K, eight columns, ne1 = 5..8) and its activation quant,
// the q5_K twin's build. GGML_OPENCL_Q6K_COK8_NSG sizes the K-split.
static void ggml_cl_cok_build_q6k_cok8(ggml_backend_opencl_context * backend_ctx) {
    cl_int err;
    std::string compile_opts = ggml_opencl_make_compile_opts(backend_ctx);
    // A/B hook for the build-time variants of the bin kernel (COK_BIN_COMP, COK_BIN_SG).
    if (const char * e = getenv("GGML_OPENCL_Q6K_COK8_OPTS")) { compile_opts += std::string(" ") + e; }
#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string kernel_src {
        #include "gemm_cok8_q6_k_q8_1_dp4a.cl.h"
    };
#else
    const std::string kernel_src = read_file("gemm_cok8_q6_k_q8_1_dp4a.cl");
#endif
    int nsg = 4;
    if (const char * e = getenv("GGML_OPENCL_Q6K_COK8_NSG")) { nsg = atoi(e); }
    int nsg_eff = nsg;
    cl_program prog = ggml_cl_build_cok_program(backend_ctx, kernel_src.c_str(), compile_opts, nsg, &nsg_eff);
    if (prog == nullptr) { return; }
    cl_kernel kk = clCreateKernel(prog, "kernel_gemm_cok8_q6_k_q8_1_dp4a", &err);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "[COK8-DP4A-q6k] clCreateKernel FAILED err=%d\n", err);
        kk = nullptr;
    }
    cl_kernel kq = clCreateKernel(prog, "kernel_quant_a_q8_1_k4h", &err);
    if (err != CL_SUCCESS) { kq = nullptr; }
    if (kk && kq) {
        cl_ulong pmc = 0, lmc = 0; size_t wgc = 0;
        clGetKernelWorkGroupInfo(kk, backend_ctx->device, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof(pmc), &pmc, NULL);
        clGetKernelWorkGroupInfo(kk, backend_ctx->device, CL_KERNEL_LOCAL_MEM_SIZE,   sizeof(lmc), &lmc, NULL);
        clGetKernelWorkGroupInfo(kk, backend_ctx->device, CL_KERNEL_WORK_GROUP_SIZE,  sizeof(wgc), &wgc, NULL);
        fprintf(stderr, "[COK8-DP4A-q6k] rows=4 cols=8 nsg=%d  private=%5llu (spill) local=%6llu wg_cap=%4zu\n",
                nsg_eff, (unsigned long long)pmc, (unsigned long long)lmc, wgc);
        fflush(stderr);
    }
    cl_kernel kb = clCreateKernel(prog, "kernel_gemm_cok8_q6_k_q8_1_dp4a_bin", &err);
    if (err != CL_SUCCESS) { kb = nullptr; }
    backend_ctx->mul_mat.kernel_gemm_cok8_q6_k_q8_1_dp4a_bin = (kk && kq) ? kb : nullptr;
    backend_ctx->mul_mat.kernel_gemm_cok8_q6_k_q8_1_dp4a = (kk && kq) ? kk : nullptr;
    backend_ctx->mul_mat.kernel_quant_a_q8_1_k4h         = (kk && kq) ? kq : nullptr;
    backend_ctx->q6k_cok8_nsg = nsg_eff;
    CL_CHECK(clReleaseProgram(prog));
    GGML_LOG_INFO("ggml_opencl: q6_K cok8+dp4a GEMM %s (COK_NSG=%d)\n",
                  backend_ctx->mul_mat.kernel_gemm_cok8_q6_k_q8_1_dp4a ? "loaded" : "UNAVAILABLE", nsg_eff);
}

static bool ggml_cl_cok_have_q6k_cok8(ggml_backend_opencl_context * backend_ctx) {
    if (!backend_ctx->q6k_cok8_built) {
        backend_ctx->q6k_cok8_built = true;
        if (backend_ctx->has_integer_dot_product && ggml_cl_cok_dp4a_build_on()) {
            ggml_cl_cok_build_q6k_cok8(backend_ctx);
        }
    }
    return backend_ctx->mul_mat.kernel_gemm_cok8_q6_k_q8_1_dp4a != nullptr;
}
static void ggml_cl_mul_mat_q6_K_f32_adreno_ila(ggml_backend_t backend, const ggml_tensor * src0,
                                                const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl_q6_K * extra0_q6_K = (ggml_tensor_extra_cl_q6_K *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];

    const int ne1 = dst->ne[1];

    GGML_ASSERT(ne00 % ggml_blck_size(src0->type) == 0);

    cl_context context = backend_ctx->context;
    cl_kernel kernel;

    cl_int           err;
    cl_buffer_region region;
    cl_image_format  img_fmt;
    cl_image_desc    img_desc;

    const int M = ne01;
    const int N = ne1;
    const int K = ne00;

    // Speculative-verify widths (5..8) on a weight in the bin layout: this backend's
    // eight-column cooperative-K dp4a GEMM, in its bin-layout twin, instead of the bin GEMM
    // padded to its tile. Same host sequence as the noshuffle path.
    // GGML_OPENCL_Q6_K_BIN_COK=0 sends these widths to the bin GEMM.
    static const bool bin_cok_off = ggml_cl_env_flag_zero("GGML_OPENCL_Q6_K_BIN_COK");
    // The kernel computes eight columns whatever ne1 is; below 5 that is surplus work, but on
    // this layout the alternative is the bin GEMM padded to 32/64, which is slower still:
    // X2-90 test-backend-ops perf at widths 2..4, the bin GEMM runs 1.5-1.85x this kernel.
    // GGML_OPENCL_Q6_K_BIN_COK_MINN sets the narrowest width it takes.
    static const int bin_cok_minn = ggml_cl_env_int("GGML_OPENCL_Q6_K_BIN_COK_MINN", 2);
    if (!ggml_cl_a7_dp4a_few_tokens(backend_ctx, backend_ctx->mul_mat.a7_dp4a_q6_K)
        && !bin_cok_off && ne1 >= bin_cok_minn && ne1 <= 8 && ggml_cl_q6k_cok8_dp4a_on(backend_ctx, 5, ne01, ne00)
        && ggml_cl_cok_have_q6k_cok8(backend_ctx)
        && backend_ctx->mul_mat.kernel_gemm_cok8_q6_k_q8_1_dp4a_bin != nullptr) {
        cl_mem b_sub_buf;
        region.origin = offset1;
        region.size   = (size_t)ne00 * ne1 * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            const int K8   = (int)ne00;
            const int kb8  = K8 / 32;
            const int nsg8 = backend_ctx->q6k_cok8_nsg;

            // Allocated at the kernel's width of 8 columns; the surplus columns compute on
            // whatever the buffer holds and are dropped at the store. Three half8 texels
            // per block (scale, two half-block sums).
            backend_ctx->prealloc_moe_qa.allocate(context, (size_t)8 * K8 * sizeof(cl_char));
            backend_ctx->prealloc_moe_da.allocate(context, (size_t)24 * kb8 * sizeof(cl_half));
            ggml_cl_cok8_view(context, backend_ctx->prealloc_moe_qa, backend_ctx->q40_cok8_qa_img, backend_ctx->q40_cok8_qa_img_buf);
            ggml_cl_cok8_view(context, backend_ctx->prealloc_moe_da, backend_ctx->q40_cok8_da_img, backend_ctx->q40_cok8_da_img_buf);

            const cl_int tbq8 = (cl_int)(ne1 * kb8);
            const cl_int kb8_arg = (cl_int)kb8;
            cl_kernel qk8 = backend_ctx->mul_mat.kernel_quant_a_q8_1_k4h;
            CL_CHECK(clSetKernelArg(qk8, 0, sizeof(cl_mem), &b_sub_buf));
            CL_CHECK(clSetKernelArg(qk8, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(qk8, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(qk8, 3, sizeof(cl_int), &tbq8));
            CL_CHECK(clSetKernelArg(qk8, 4, sizeof(cl_int), &kb8_arg));
            size_t q8_local[1]  = { 64 };
            size_t q8_global[1] = { (size_t)((((size_t)tbq8 + 63) / 64) * 64) };
            backend_ctx->enqueue_ndrange_kernel(qk8, 1, q8_global, q8_local, dst);

            const int lanes8   = (int)CEIL_DIV(ne01 / 4, 64) * 64;
            const int base_wg8 = lanes8 / 64;
            static const bool q6k_cok8_splitk_on = []{
                const char * e = getenv("GGML_OPENCL_Q6K_COK_SPLITK"); return !(e && atoi(e) == 0);
            }();
            int ksplit8 = q6k_cok8_splitk_on ? ggml_opencl_cok_ksplit(backend_ctx, base_wg8, kb8) : 1;
            // The tail rule keeps one slice for a vocab-scale weight (600 workgroups already
            // fill the device), but that weight streams at 79 GB/s with one slice and 100 GB/s
            // with four (151936x5120 at n=8 on X2: 8.1 -> 6.4 ms); 65536 rows and below are
            // at 106+ GB/s with one slice and lose a few percent to more. Pinned values win.
            static const bool q6k_cok8_splitk_pinned = getenv("GGML_OPENCL_Q40_COK_SPLITK_K") != nullptr;
            if (q6k_cok8_splitk_on && !q6k_cok8_splitk_pinned && ne01 >= 131072 && ksplit8 < 4 && kb8 >= 4) {
                ksplit8 = 4;
            }
            // As for the q4_K bin kernel: a K-split set for the noshuffle q6_K dp4a GEMM
            // (GGML_OPENCL_Q6K_DP4A_KSPLIT) applies here too.
            static const int q6k_bin_ksplit_env = []{
                const char * e = getenv("GGML_OPENCL_Q6K_DP4A_KSPLIT"); return e ? atoi(e) : 0;
            }();
            if (q6k_bin_ksplit_env > 0) { ksplit8 = MIN(q6k_bin_ksplit_env, kb8); }

            if (getenv("GGML_OPENCL_Q40_COK_PROBE")) {
                static int n_q6k_cok8_probe = 0;
                if (n_q6k_cok8_probe < 24) {
                    n_q6k_cok8_probe++;
                    fprintf(stderr, "[Q6K-COK-PROBE] M=%d N=%d K=%d -> q6k_cok8_dp4a (nsg=%d ksplit=%d) %s\n",
                            (int)ne01, (int)ne1, (int)ne00, nsg8, ksplit8, src0->name);
                    fflush(stderr);
                }
            }

            cl_mem   out8   = extrad->data_device;
            cl_ulong outoff = offsetd;
            if (ksplit8 > 1) {
                backend_ctx->prealloc_splitk_partial.allocate(
                    context, (size_t)ksplit8 * (size_t)ne01 * (size_t)ne1 * sizeof(float));
                out8   = backend_ctx->prealloc_splitk_partial.buffer;
                outoff = 0;
            }

            const cl_int   ksplit8_arg = ksplit8;
            const cl_uchar mc8 = 0xC0;
            cl_kernel ck8 = backend_ctx->mul_mat.kernel_gemm_cok8_q6_k_q8_1_dp4a_bin;
            int ai = 0;
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &extra0_q6_K->ql));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &extra0_q6_K->qh));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &extra0_q6_K->s));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &extra0_q6_K->d));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &backend_ctx->q40_cok8_qa_img));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &backend_ctx->q40_cok8_da_img));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &out8));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_ulong), &outoff));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_int),   &ne01));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_int),   &ne00));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_int),   &ne1));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_uchar), &mc8));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_int),   &ksplit8_arg));

            size_t c8_local[3]  = { 64, (size_t)nsg8, 1 };
            size_t c8_global[3] = { (size_t)lanes8, (size_t)(nsg8 * ksplit8), 1 };
            backend_ctx->enqueue_ndrange_kernel(ck8, 3, c8_global, c8_local, dst);

            if (ksplit8 > 1) {
                const cl_int rows_r = (cl_int)(ne01 * ne1);
                cl_kernel kr = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
                CL_CHECK(clSetKernelArg(kr, 0, sizeof(cl_mem),   &out8));
                CL_CHECK(clSetKernelArg(kr, 1, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kr, 2, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kr, 3, sizeof(cl_int),   &rows_r));
                CL_CHECK(clSetKernelArg(kr, 4, sizeof(cl_int),   &ksplit8_arg));
                size_t lr[3] = {64, 1, 1};
                size_t gr[3] = {(size_t)CEIL_DIV(rows_r, 64) * 64, 1, 1};
                backend_ctx->enqueue_ndrange_kernel(kr, 3, gr, lr, dst);
            }

            CL_CHECK(clReleaseMemObject(b_sub_buf));
            return;
            }

    if (ne1 == 1) {
        cl_mem b_sub_buf  = nullptr;
        cl_mem b_img      = nullptr;

        region.origin = offset1;
        region.size   = (size_t)K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        img_fmt = { CL_RGBA, CL_FLOAT };
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = (size_t)K * N / 4;
        img_desc.buffer      = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // Adreno 850: one 256-element super-block per subgroup (one 16-byte scale load and one
        // activation read per lane per super-block) at 16 subgroups; E4B ffn_down
        // [2560 x 10240] 301 -> 245 us. GGML_OPENCL_Q6K_GEMV_SB=0/1 forces either way.
        static const int q6k_sb_env = []{ const char * e = getenv("GGML_OPENCL_Q6K_GEMV_SB"); return (e && e[0]) ? atoi(e) : -1; }();
        const bool use_q6k_sb = backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_k_f32_32b_trans_sb != nullptr &&
                                (q6k_sb_env >= 0 ? q6k_sb_env != 0 : backend_ctx->adreno_850);

        // Large M: the noshuffle two-rows-per-lane q6_K GEMV built over the bin plane. The gap it
        // targets, X1-85 per call, bin GEMV vs noshuffle GEMV: 0.338 vs 0.287 ms at 2560 rows
        // (gemma-4-E4B), 0.320 vs 0.273 (Qwen3-4B); the bin GEMV wins at 512 rows (0.0235 vs
        // 0.0581) and 1024 (0.046 vs 0.061). The 2048 floor sits between. From 4096 rows it is
        // slower than the bin GEMV on X1-85 (4096x14336 0.89 vs 0.86 ms, 6656x19968 2.47 vs 1.54),
        // so it stops there. GGML_OPENCL_Q6_K_BIN_GEMV2_MIN_M / _MAX_M move the bounds,
        // GGML_OPENCL_Q6_K_BIN_GEMV2=0 keeps the bin GEMV; the 850's super-block kernel keeps
        // precedence. Split-K as for the noshuffle GEMV (X2E, GGML_OPENCL_Q6K_GEMV_SPLITK / _KSPLIT).
        static const bool bin_gemv2_off  = ggml_cl_env_flag_zero("GGML_OPENCL_Q6_K_BIN_GEMV2");
        static const int  bin_gemv2_minm = ggml_cl_env_int("GGML_OPENCL_Q6_K_BIN_GEMV2_MIN_M", 2048);
        static const int  bin_gemv2_maxm = ggml_cl_env_int("GGML_OPENCL_Q6_K_BIN_GEMV2_MAX_M", 4096);
        if (!bin_gemv2_off && !use_q6k_sb && M >= bin_gemv2_minm && M < bin_gemv2_maxm && (M % 2) == 0 && (K % 256) == 0 &&
            backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_bin != nullptr) {
            static const bool splitk_env_set = []{
                const char * e = std::getenv("GGML_OPENCL_Q6K_GEMV_SPLITK");
                return e && e[0] != '\0';
            }();
            static const bool splitk_env_on = []{
                const char * e = std::getenv("GGML_OPENCL_Q6K_GEMV_SPLITK");
                return !(e && e[0] == '0');
            }();
            const bool   splitk_on = splitk_env_set ? splitk_env_on : (backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E);
            const size_t gx        = (size_t)CEIL_DIV(M / 2, 64) * 64;
            const int    ksplit    = splitk_on
                ? ggml_cl_gemv_ksplit(backend_ctx, (int)(gx / 64), 4, MAX(1, MIN(8, K / 128)), "GGML_OPENCL_Q6K_GEMV_KSPLIT")
                : 1;

            cl_mem   out     = extrad->data_device;
            cl_ulong out_off = offsetd;
            if (ksplit > 1) {
                backend_ctx->prealloc_splitk_partial.allocate(context, (size_t)ksplit * M * sizeof(float));
                out     = backend_ctx->prealloc_splitk_partial.buffer;
                out_off = 0;
            }

            cl_kernel kb = backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_bin;
            CL_CHECK(clSetKernelArg(kb, 0, sizeof(cl_mem),   &extra0_q6_K->ql_img));
            CL_CHECK(clSetKernelArg(kb, 1, sizeof(cl_mem),   &extra0_q6_K->qh_img));
            CL_CHECK(clSetKernelArg(kb, 2, sizeof(cl_mem),   &extra0_q6_K->s));
            CL_CHECK(clSetKernelArg(kb, 3, sizeof(cl_mem),   &extra0_q6_K->d));
            CL_CHECK(clSetKernelArg(kb, 4, sizeof(cl_mem),   &b_img));
            CL_CHECK(clSetKernelArg(kb, 5, sizeof(cl_mem),   &out));
            CL_CHECK(clSetKernelArg(kb, 6, sizeof(cl_ulong), &out_off));
            CL_CHECK(clSetKernelArg(kb, 7, sizeof(cl_int),   &ne00));
            CL_CHECK(clSetKernelArg(kb, 8, sizeof(cl_int),   &ne01));
            size_t lb[3] = { 64, 4, 1 };
            size_t gb[3] = { gx, (size_t)(4 * ksplit), 1 };
            backend_ctx->enqueue_ndrange_kernel(kb, 3, gb, lb, dst);

            if (ksplit > 1) {
                const cl_int ks_arg = ksplit;
                cl_kernel kr = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
                CL_CHECK(clSetKernelArg(kr, 0, sizeof(cl_mem),   &out));
                CL_CHECK(clSetKernelArg(kr, 1, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kr, 2, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kr, 3, sizeof(cl_int),   &ne01));
                CL_CHECK(clSetKernelArg(kr, 4, sizeof(cl_int),   &ks_arg));
                size_t lr[3] = { 64, 1, 1 };
                size_t gr[3] = { (size_t)CEIL_DIV(M, 64) * 64, 1, 1 };
                backend_ctx->enqueue_ndrange_kernel(kr, 3, gr, lr, dst);
            }

            CL_CHECK(clReleaseMemObject(b_img));
            CL_CHECK(clReleaseMemObject(b_sub_buf));
            return;
        }

        kernel = use_q6k_sb ? backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_k_f32_32b_trans_sb
                            : backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_k_f32_32b_trans;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extra0_q6_K->ql_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q6_K->qh_img));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra0_q6_K->s));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extra0_q6_K->d));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &b_img));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_int),   &ne01));

        const size_t q6_nsg = use_q6k_sb ? 16 : 8;
        size_t local_work_size[3]  = { 64, q6_nsg, 1 };
        size_t global_work_size[3] = { use_q6k_sb ? (size_t)CEIL_DIV(ne01, 64) * 64 : (size_t)ne01, q6_nsg, 1 };
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(b_img));
        CL_CHECK(clReleaseMemObject(b_sub_buf));
    } else {
        const int gemm_tile_n = 64;
        int N_pad = CEIL_DIV(N, gemm_tile_n) * gemm_tile_n;

        const bool have_a8 = backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_f32_32b_trans_ila_a8_bin != nullptr;

        static const char * q6_k_bin_dp4a_env = getenv("GGML_OPENCL_Q6_K_BIN_DP4A");
                     bool   q6_k_bin_dp4a_on  = q6_k_bin_dp4a_env
                                                  ? (atoi(q6_k_bin_dp4a_env) != 0)
                                                  : true;
        // dot prod has to be available
        q6_k_bin_dp4a_on = backend_ctx->has_integer_dot_product && q6_k_bin_dp4a_on;

        if (q6_k_bin_dp4a_on && backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_ila_a8_bin) {
            const int    dp4a_N_pad = CEIL_DIV(N, 32) * 32;
            const size_t n_blocks   = (size_t)dp4a_N_pad * (K / 32);

            backend_ctx->prealloc_moe_qa.allocate(context, (size_t)dp4a_N_pad * K * sizeof(cl_char));
            backend_ctx->prealloc_moe_da.allocate(context, n_blocks * sizeof(cl_half));
            backend_ctx->prealloc_moe_sa.allocate(context, n_blocks * sizeof(cl_half));

            cl_mem b_sub = nullptr;
            region.origin = offset1;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((b_sub = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            cl_int    tb = (cl_int)((size_t)N * (K / 32));
            cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
            CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &b_sub));
            CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
            size_t q_local[1]  = { 64 };
            size_t q_global[1] = { (size_t)CEIL_DIV(tb, 64) * 64 };
            backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

            cl_mem d_sub = nullptr;
            cl_mem d_img = nullptr;
            region.origin = offsetd;
            region.size   = (size_t)M * N * sizeof(float);
            CL_CHECK((d_sub = clCreateSubBuffer(extrad->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            img_fmt = { CL_R, CL_FLOAT };
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = (size_t)M * N;
            img_desc.buffer      = d_sub;
            CL_CHECK((d_img = clCreateImage(context, CL_MEM_WRITE_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_ila_a8_bin;

            cl_uint k_arg = 0;
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &extra0_q6_K->ql_img));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &extra0_q6_K->qh));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &extra0_q6_K->s));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &extra0_q6_K->d));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &d_img));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),    &K));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),    &M));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),    &N));

            size_t local_work_size[3]  = { 64, 1, 1 };
            size_t global_work_size[3] = { 64, (size_t)(M / 64), (size_t)(dp4a_N_pad / 32) };
            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

            CL_CHECK(clReleaseMemObject(b_sub));
            CL_CHECK(clReleaseMemObject(d_img));
            CL_CHECK(clReleaseMemObject(d_sub));
            return;
        }

        if (ggml_cl_mul_mat_a7_dp4a(backend_ctx, backend_ctx->mul_mat.a7_dp4a_q6_K, {
                { extra0_q6_K->ql, CL_RG, CL_UNSIGNED_INT32, (size_t)M * K / 16 },
                { extra0_q6_K->qh, CL_RG, CL_UNSIGNED_INT32, (size_t)M * K / 32 },
                { extra0_q6_K->s,  CL_R,  CL_UNSIGNED_INT32, (size_t)M * K / 64 },
                { extra0_q6_K->d,  CL_RG, CL_HALF_FLOAT,     (size_t)M * K / 512 } }, src0, src1, dst)) {
            return;
        }

        if (!have_a8) {
            cl_mem b_src_sub = nullptr;
            cl_mem b_pad_sub = nullptr;
            cl_mem b_buf     = nullptr;
            region.origin = offset1;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((b_src_sub = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
            if (N_pad == N) {
                b_buf = b_src_sub;
            } else {
                size_t padded_bytes = (size_t)K * N_pad * sizeof(float);
                backend_ctx->prealloc_act_trans.allocate(context, padded_bytes);
                region.origin = 0;
                region.size   = padded_bytes;
                CL_CHECK((b_pad_sub = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
                const float b_pad_zero = 0.0f;
                CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, b_pad_sub, &b_pad_zero, sizeof(float),
                                             0, padded_bytes, 0, NULL, NULL));
                CL_CHECK(clEnqueueCopyBuffer(backend_ctx->queue, b_src_sub, b_pad_sub, 0, 0, (size_t)K * N * sizeof(float), 0, NULL, NULL));
                b_buf = b_pad_sub;
            }

            img_fmt = { CL_R, CL_FLOAT };
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = (size_t)K * N_pad;
            img_desc.buffer      = b_buf;
            cl_mem b_img_a7;
            CL_CHECK((b_img_a7 = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            const int c_offset_for_kernel = (int)offsetd;

            int line_stride_B = K * (int)sizeof(float);
            int line_stride_C = M * (int)sizeof(float);

            kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_f32_32b_trans_ila_a7_bin;
            cl_uint k_arg = 0;
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q6_K->ql_img));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q6_K->d));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q6_K->s));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q6_K->qh));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &b_img_a7));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &offset1));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &c_offset_for_kernel));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_uint), &ne00));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_uint), &ne01));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &line_stride_B));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &line_stride_C));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &N));

            size_t local_work_size[3]  = { 64, 2, 4 };
            size_t m_tiles = (size_t)CEIL_DIV(M, 64);
            size_t global_y = ((m_tiles + 1) / 2) * 2;
            size_t global_work_size[3] = { 64, global_y, (size_t)CEIL_DIV(N_pad, 32) };
            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

            CL_CHECK(clReleaseMemObject(b_img_a7));
            if (b_src_sub) {
                CL_CHECK(clReleaseMemObject(b_src_sub));
            }
            if (b_pad_sub) {
                CL_CHECK(clReleaseMemObject(b_pad_sub));
            }
            return;
        }

        cl_mem b_sub_buf = nullptr;
        cl_mem b_padded  = nullptr;
        cl_mem b_buf     = nullptr;
        if (N_pad == N) {
            region.origin = offset1;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
            b_buf = b_sub_buf;
        } else {
            CL_CHECK((b_padded = clCreateBuffer(context, CL_MEM_READ_WRITE, (size_t)K * N_pad * sizeof(float), NULL, &err), err));
            const float zero = 0.0f;
            CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, b_padded, &zero, sizeof(zero), 0, (size_t)K * N_pad * sizeof(float), 0, NULL, NULL));
            CL_CHECK(clEnqueueCopyBuffer(backend_ctx->queue, extra1->data_device, b_padded, offset1, 0, (size_t)K * N * sizeof(float), 0, NULL, NULL));
            b_buf = b_padded;
        }

        img_fmt = { CL_R, CL_FLOAT };
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = (size_t)K * N_pad;
        img_desc.buffer      = b_buf;
        cl_mem b_img;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        region.origin = offsetd;
        region.size   = (size_t)M * N * sizeof(float);
        cl_mem d_sub_buf;
        CL_CHECK((d_sub_buf = clCreateSubBuffer(extrad->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
        img_fmt = { CL_R, CL_FLOAT };
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = (size_t)M * N;
        img_desc.buffer      = d_sub_buf;
        cl_mem d_img;
        CL_CHECK((d_img = clCreateImage(context, CL_MEM_WRITE_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_f32_32b_trans_ila_a8_bin;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),  &extra0_q6_K->ql_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),  &extra0_q6_K->qh));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),  &extra0_q6_K->s));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),  &extra0_q6_K->d));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),  &b_img));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),  &d_img));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_uint), &ne00));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_uint), &ne01));
        CL_CHECK(clSetKernelArg(kernel, 8, sizeof(int),     &N));

        size_t local_work_size[3]  = { 64, 2, 2 };
        size_t m_tiles = (size_t)CEIL_DIV(M, 64);
        size_t global_work_size[3] = { 64, m_tiles, (size_t)CEIL_DIV(N_pad, gemm_tile_n) };
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(b_img));
        if (b_sub_buf) {
            CL_CHECK(clReleaseMemObject(b_sub_buf));
        }
        if (b_padded) {
            CL_CHECK(clReleaseMemObject(b_padded));
        }
        CL_CHECK(clReleaseMemObject(d_img));
        CL_CHECK(clReleaseMemObject(d_sub_buf));
    }
}
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS

// gemm_cok_q6_k_q8_1_dp4a (q6_K twin; ne1 = 3..4)
static void ggml_cl_cok_build_q6k(ggml_backend_opencl_context * backend_ctx) {
    cl_int err;
    const std::string compile_opts = ggml_opencl_make_compile_opts(backend_ctx);
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_cok_q6_k_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_cok_q6_k_q8_1_dp4a.cl");
#endif
        int rows6 = 4;
        if (const char * e = getenv("GGML_OPENCL_Q6K_COK_DP4A_ROWS")) { rows6 = atoi(e); }
        int nsg6 = 8;
        if (const char * e = getenv("GGML_OPENCL_Q6K_COK_DP4A_NSG")) { nsg6 = atoi(e); }
        const std::string base6 = compile_opts + " -DCOK_ROWS=" + std::to_string(rows6);
        for (int cols : {4, 2}) {
            int nsg_eff = nsg6;
            cl_program prog = ggml_cl_build_cok_program(
                backend_ctx, kernel_src.c_str(),
                base6 + " -DCOK_COLS=" + std::to_string(cols), nsg_eff, &nsg_eff);
            cl_kernel kk = clCreateKernel(prog, "kernel_gemm_cok_q6_k_q8_1_dp4a", &err);
            if (err != CL_SUCCESS) {
                fprintf(stderr, "[COK-DP4A-q6K] cols=%d clCreateKernel FAILED err=%d\n", cols, err);
                kk = nullptr;
            }
            if (kk) {
                cl_ulong pmc = 0, lmc = 0; size_t wgc = 0;
                clGetKernelWorkGroupInfo(kk, backend_ctx->device, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof(pmc), &pmc, NULL);
                clGetKernelWorkGroupInfo(kk, backend_ctx->device, CL_KERNEL_LOCAL_MEM_SIZE,   sizeof(lmc), &lmc, NULL);
                clGetKernelWorkGroupInfo(kk, backend_ctx->device, CL_KERNEL_WORK_GROUP_SIZE,  sizeof(wgc), &wgc, NULL);
                fprintf(stderr, "[COK-DP4A-q6K] rows=%d cols=%d nsg=%d  private=%5llu (spill) local=%6llu wg_cap=%4zu\n",
                        rows6, cols, nsg_eff, (unsigned long long)pmc,
                        (unsigned long long)lmc, wgc);
            }
            if (cols == 4) { backend_ctx->mul_mat.kernel_gemm_cok_q6_k_q8_1_dp4a    = kk;
                             backend_ctx->q6k_cok_dp4a_nsg = nsg_eff; }
            else           { backend_ctx->mul_mat.kernel_gemm_cok_q6_k_q8_1_dp4a_c2 = kk;
                             backend_ctx->q6k_cok_dp4a_nsg_c2 = nsg_eff; }
            CL_CHECK(clReleaseProgram(prog));
        }
        fflush(stderr);
        backend_ctx->q6k_cok_dp4a_rows = rows6;
        GGML_LOG_INFO("ggml_opencl: q6_K cok+dp4a narrow GEMM %s (rows=%d COK_NSG=%d)\n",
                      backend_ctx->mul_mat.kernel_gemm_cok_q6_k_q8_1_dp4a ? "loaded" : "UNAVAILABLE",
                      backend_ctx->q6k_cok_dp4a_rows, backend_ctx->q6k_cok_dp4a_nsg);
}

static bool ggml_cl_cok_have_q6k(ggml_backend_opencl_context * backend_ctx) {
    if (!backend_ctx->q6k_cok_built) {
        backend_ctx->q6k_cok_built = true;
        if (backend_ctx->has_integer_dot_product && ggml_cl_cok_dp4a_build_on()) {
            ggml_cl_cok_build_q6k(backend_ctx);
        }
    }
    return backend_ctx->mul_mat.kernel_gemm_cok_q6_k_q8_1_dp4a != nullptr;
}
void ggml_cl_mul_mat_q6_K_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl_q6_K * extra0_q6_K = (ggml_tensor_extra_cl_q6_K *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];

    const int ne1 = dst->ne[1];

    GGML_ASSERT(ne00 % ggml_blck_size(src0->type) == 0);

    cl_context context = backend_ctx->context;
    cl_kernel kernel;

    cl_int           err;
    cl_buffer_region region;
    cl_image_format  img_fmt;
    cl_image_desc    img_desc;

    // subbuffer and image for activation
    // Multi-column verify GEMV: route the spec/MTP verify q6_K matmuls (ne1==3)
    // onto the efficient GEMV path instead of the transposed-GEMM dead-zone.
    // Reuses the ne1==1 image setup (activation image sized by N=ne1). Byte-
    // identical. DEFAULT-ON; opt out with GGML_OPENCL_Q6K_MC3=0.
    static const char * q6k_mc3_env = getenv("GGML_OPENCL_Q6K_MC3");
    static const bool q6k_mc3 = (q6k_mc3_env == nullptr) || (atoi(q6k_mc3_env) != 0);
    // Per-layer only (ne01 < 32768): batched large-vocab lm_head stays on the
    // existing path (x2-unified routes batched Q6_K lm_head to CPU; the Adreno
    // GEMV corrupts it). Per-layer mc3 is byte-identical.
    //
    // Upper bound = the mc3|cooperative-K crossover, measured, and moved by the
    // 4-rows-per-lane cooperative-K kernel exactly as for q4_K. Its cost is flat
    // across ne1 2..8 (padded 8-column tile) while mc3's rises per column:
    // X2-90, q6_K m=4096 k=14336, us/run
    //     ne1        2       3       4
    //     mc3      407.3   458.3   547.8
    //     cok r4   448.7   447.9   450.1
    // Only applied where the r4 kernel will actually run; the cooperative-K path
    // also skips the lm_head, which must therefore keep the old bound.
    static const char * q6k_cok_r4_env_m = getenv("GGML_OPENCL_Q6K_GEMM_COK_R4");
    static const char * q6k_cok_env_m    = getenv("GGML_OPENCL_Q6K_GEMM_COK");
    static const bool q6k_cok_r4_enabled =
        ((q6k_cok_r4_env_m == nullptr) || (atoi(q6k_cok_r4_env_m) != 0)) &&
        ((q6k_cok_env_m    == nullptr) || (atoi(q6k_cok_env_m)    != 0));
    const bool q6k_is_output_w = strncmp(src0->name, "output", 6) == 0 ||
                                 strncmp(src0->name, "token_embd", 10) == 0;
    const bool q6k_cok_r4_would_run = q6k_cok_r4_enabled && !q6k_is_output_w &&
        (ne01 % 4 == 0) &&
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_cok_r4 != nullptr;
    static const char * q6k_mc3_maxn_env = getenv("GGML_OPENCL_Q6K_MC3_MAXN");
    const int q6k_mc3_maxn = q6k_mc3_maxn_env ? MIN(atoi(q6k_mc3_maxn_env), 4)
                                              : (q6k_cok_r4_would_run ? 2 : 4);
    const bool use_q6k_mc3 = ggml_cl_mc_gemv_ok(backend_ctx) && q6k_mc3 && (ne1 >= 2 && ne1 <= q6k_mc3_maxn) && (ne01 < 32768);
    // Batched verify lm_head/embed (ne1 in [2..4], tiled layout). DEFAULT now
    // routes to the dp4a tiled GEMM (the else branch below): ~4x the float
    // multi-column tiled GEMV at ne1=2..4 (X2-90), q8_1-approx (NMSE ~1e-5, like
    // the shipped MoE q8_1 dp4a). Opt back to the byte-identical float mc3 GEMV
    // with GGML_OPENCL_Q6K_LMHEAD_MTP_DP4A=0 (e.g. for strict spec-decode parity).
    static const bool q6k_mtp_dp4a = []{
        const char * e = std::getenv("GGML_OPENCL_Q6K_LMHEAD_MTP_DP4A");
        return !e || e[0] == '\0' || e[0] != '0';
    }();
    const bool use_q6k_tiled_mc4 = q6k_mc3 && (ne1 >= 2 && ne1 <= 4) && (ne01 >= 32768) && use_q6k_tiled(backend_ctx, src0) && !q6k_mtp_dp4a;
    // Verify widths 5..8: eight-column float GEMV instead of the dp4a tiled GEMM below.
    // Opt-in until measured against it: GGML_OPENCL_Q6K_TILED_MC8=1.
    static const bool q6k_tiled_mc8 = ggml_cl_env_int("GGML_OPENCL_Q6K_TILED_MC8", 0) != 0;
    const bool use_q6k_tiled_mc8 = q6k_mc3 && q6k_tiled_mc8 && (ne1 >= 5 && ne1 <= 8) && (ne01 >= 32768) &&
        backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_tiled_mc8 != nullptr && use_q6k_tiled(backend_ctx, src0);
    const bool use_q6k_tiled_mc = use_q6k_tiled_mc4 || use_q6k_tiled_mc8;

    const bool use_bin = use_q6_k_bin_kernels(backend_ctx, src0);

    // long batches of wide matrices are faster without the ray-tracing flag
    const bool coopmat_nort = ne01 > 8704 && ne1 > 384;

    if (use_bin && ggml_cl_mul_mat_coopmat(backend_ctx,
            coopmat_nort && backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_f32_coopmat_nort
                ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_f32_coopmat_nort
                : backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_f32_coopmat,
            { extra0_q6_K->ql, extra0_q6_K->qh, extra0_q6_K->s, extra0_q6_K->d }, src1, dst, ne00, ne01, ne1)) {
        return;
    }

    if (use_bin) {
        if (use_q6k_mc3 || use_q6k_tiled_mc) {
            static bool warned = false;
            if (!warned) {
                GGML_LOG_WARN("ggml_opencl: GGML_OPENCL_Q6K_MC3 is bypassed by Q6_K binary kernels\n");
                warned = true;
            }
        }
        ggml_cl_mul_mat_q6_K_f32_adreno_ila(backend, src0, src1, dst);
        return;
    }

    // tiled vocab weight at 5..8 columns (GGML_OPENCL_TILED_C8_MIN_N moves the floor)
    if (ne1 >= 2 && use_q6k_tiled(backend_ctx, src0) && ggml_cl_have_q6k_tiled_c8(backend_ctx) &&
        ggml_cl_mul_mat_coopk_tiled_c8(backend_ctx, backend_ctx->mul_mat.kernel_gemm_coopk_q6_k_q8_1_dp4a_tiled_c8, nullptr,
            backend_ctx->mul_mat.kernel_quant_a_q8_1_k4h_tiled_c8, (size_t) q6k_tiled_c8_nsg, 3,
            { extra0_q6_K->ql, extra0_q6_K->qh, extra0_q6_K->s, extra0_q6_K->d }, 0xC0, 5, src0, src1, dst)) {
        return;
    }

    if (ne1 == 1 || use_q6k_mc3 || use_q6k_tiled_mc) {
        cl_mem ql_img = nullptr;
        cl_mem qh_img = nullptr;
        cl_mem b_sub_buffer = nullptr;
        cl_mem b_img = nullptr;

        // o4 = 4-output-per-WI variant for long-vocab lm_head/embed; gated to
        // ne01 >= 32768 so per-layer q6_K (ne01=hidden 2-8K) keeps the 2-output
        // kernel (o4 regresses ~16% there). o4_global reads the weights from
        // __global coalesced instead of image1d_buffer — the texture cache caps
        // the read-once-per-token lm_head at ~22 GB/s, while __global reaches
        // ~the 60 GB/s the rest of the model gets (+10% Gemma-4-26B tg, 22.6 ->
        // ~higher GB/s). Both default ON; opt out via GGML_OPENCL_Q6K_GEMV_O4 /
        // GGML_OPENCL_Q6K_GEMV_O4_GLOBAL = 0.
        static const bool gemv_o4_env = []{
            const char * e = std::getenv("GGML_OPENCL_Q6K_GEMV_O4");
            return !e || e[0] == '\0' || e[0] != '0';
        }();
        static const bool o4_global_env = []{
            const char * e = std::getenv("GGML_OPENCL_Q6K_GEMV_O4_GLOBAL");
            return !e || e[0] == '\0' || e[0] != '0';
        }();
        const bool use_tiled     = !use_q6k_mc3 && use_q6k_tiled(backend_ctx, src0);
        // 2026-08-11: threshold 32768 -> 4096. The 32768 gate confined o4 to long-vocab
        // lm_head on the claim that it "regresses ~16%" per-layer, but that claim does not
        // reproduce: at ne01=6656 (Muse Glimmer ffn_down) o4 GAINS, and at 19968 (its
        // ffn_gate/up) it gains a lot. X2-90 tg64, matched pairs:
        //
        //     Muse dynamic (q6_K on gate/up 19968 + down 6656)  4.04 -> 4.43  (+9.5%)
        //     Muse 17gb    (q6_K on down 6656 only)             6.43 -> 6.55  (+1.9%)
        //
        // Provably a no-op for everything previously measured: the newly-enabled band is
        // ne01 in [4096, 32768), and no gemma-4 model has a q6_K tensor in it (E4B 512/1024/
        // 2560; 12B 2048/3840; 26B 2048 and 262144 -- the latter already >= 32768). Their
        // three-pair sweeps duly came back as noise with signs disagreeing.
        //
        // The o4 STRUCTURE is the win (activation reuse + half the workgroups), not the read
        // path: o4 with __global weights measured -2.2% vs o4 with image reads on these
        // shapes, so Q6K_O4_GLOBAL stays gated to lm_head where the texture cache actually
        // binds (~22 GB/s on a 600 MB stream vs 68 GB/s here).
        //
        // Residual risk, stated: a q6_K tensor with ne01 in [4096, 32768) on some model we do
        // not have is newly routed and untested. Muse Glimmer is the only member we hold.
        // Lower still (< 4096) is NOT justified -- that is the band the original note refers
        // to and it remains unmeasured. Opt out: GGML_OPENCL_Q6K_GEMV_O4=0.
        // A variant whose per-kernel WG ceiling is below the 64x4 it needs declines (see
        // q6k_o4_fits); without the global variant o4 falls back to the image reads.
        // A6X: 8 outputs per WI, reads 4 row pairs per texel (GGML_OPENCL_Q6K_GEMV_O8=0 opts out)
        static const bool gemv_o8_env = []{
            const char * e = std::getenv("GGML_OPENCL_Q6K_GEMV_O8");
            return !e || e[0] == '\0' || e[0] != '0';
        }();
        const bool use_o8        = !use_tiled && !use_q6k_mc3 && gemv_o8_env && (ne01 % 8 == 0) && (ne01 >= 32768) &&
                                   backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_o8 != nullptr;
        const bool use_o4_raw    = !use_o8 && !use_tiled && !use_q6k_mc3 && gemv_o4_env && (ne01 % 4 == 0) && (ne01 >= 4096);
        const bool use_o4_global = use_o4_raw && o4_global_env && backend_ctx->q6k_o4_global_fits;
        const bool use_o4        = use_o4_raw && (use_o4_global || backend_ctx->q6k_o4_fits);

        // ql/qh image views are only needed when NOT reading weights from global.
        if (!use_o4_global && !use_tiled) {
            // image for ql
            img_fmt.image_channel_order = use_o8 ? CL_RGBA : CL_R;
            img_fmt.image_channel_data_type = use_o8 ? CL_UNSIGNED_INT32 : CL_FLOAT;
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = ne01 * ne00 / 8 / (use_o8 ? 4 : 1);
            img_desc.buffer = extra0_q6_K->ql;
            CL_CHECK((ql_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            // image for qh
            img_fmt.image_channel_order = use_o8 ? CL_RGBA : CL_R;
            img_fmt.image_channel_data_type = CL_HALF_FLOAT;
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = ne01 * ne00 / 8 / (use_o8 ? 4 : 1);
            img_desc.buffer = extra0_q6_K->qh;
            CL_CHECK((qh_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));
        }

        region.origin = offset1;
        region.size = ne00 * ne1 * sizeof(float);
        CL_CHECK((b_sub_buffer = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        img_fmt.image_channel_order = CL_RGBA;
        img_fmt.image_channel_data_type = CL_FLOAT;
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = ne00 * ne1 / 4;
        img_desc.buffer = b_sub_buffer;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // half-superblock K split (balanced when the superblock count is not a multiple of
        // 4, K = 2560 is 10): Qwen3-4B lm_head 4.28 -> 3.21 ms on the Adreno 850. Default
        // there only until measured elsewhere; GGML_OPENCL_Q6K_GEMV_TILED_H=0/1 forces it.
        static const int q6k_tiled_h_env = []{
            const char * e = std::getenv("GGML_OPENCL_Q6K_GEMV_TILED_H");
            return (e && e[0] != '\0') ? (e[0] != '0' ? 1 : 0) : -1;
        }();
        const bool q6k_tiled_h = q6k_tiled_h_env >= 0 ? q6k_tiled_h_env == 1
            : (backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X &&
               backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_coopmat != nullptr);
        kernel = use_q6k_mc3      ? backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_mc3
               : use_q6k_tiled_mc8 ? backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_tiled_mc8
               : use_q6k_tiled_mc ? backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_tiled_mc3
               : use_tiled        ? (q6k_tiled_h ? backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_tiled_h
                                                 : backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_tiled)
               : use_o8        ? backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_o8
               : use_o4_global ? backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_o4_global
               : use_o4        ? backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_o4
                               : backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32;

        if (use_o4_global || use_tiled) {
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &extra0_q6_K->ql));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &extra0_q6_K->qh));
        } else {
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &ql_img));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &qh_img));
        }
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra0_q6_K->s));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extra0_q6_K->d));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &b_img));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_int),   &ne01));
        if (use_q6k_tiled_mc || use_q6k_mc3) {
            // mc3 / tiled_mc3 / tiled_mc8 take the verify column count as an extra arg.
            CL_CHECK(clSetKernelArg(kernel, 9, sizeof(cl_int), &ne1));
        }

        const size_t gws_x = use_tiled
                                 ? (size_t) CEIL_DIV(ne01, 64) * 64
                                 : use_o8
                                 ? (size_t) CEIL_DIV(ne01/8, 64) * 64
                                 : use_o4
                                 ? (size_t) CEIL_DIV(ne01/4, 64) * 64
                                 : (size_t) CEIL_DIV(ne01/2, 64) * 64;
        // Wide K-split for the plain base q6_K decode GEMV (ffn_down / attn_v in
        // Q4_K_M): widen 4 -> 16 subgroups/WG so each SP has enough in-flight
        // weight loads to hide LPDDR latency (same rationale + win as the q4_K
        // GEMV). Base kernel only; tiled/o4/mc3 keep 4 (hard-coded reductions).
        // Opt-out: GGML_OPENCL_Q6K_GEMV_WIDE=0.
        static const int q6k_wide_nsg_env = []{
            const char * e = std::getenv("GGML_OPENCL_Q6K_GEMV_WIDE");
            // Unlike q4_K (100% memory-bound, ALU fully hidden -> big wide-split
            // win), the dominant q6_K matmul (ffn_down) is ~85% memory-bound and
            // already near its ceiling (microbench: 94->98 GB/s wide, NO-ALU 110),
            // so wide split barely helps it; the small attn_v gains in isolation
            // but is latency-dominated per single launch in-graph. Net end-to-end
            // is neutral-to-slightly-negative (the 256 B-private/spill wide WG adds
            // contention), so default OFF (4). Opt-in tuning hook (set >4).
            return (e && e[0]) ? atoi(e) : 4;
        }();
        const bool   q6k_wide = q6k_wide_nsg_env > 4 && !use_tiled && !use_o8 && !use_o4 && !use_o4_global
                                && !use_q6k_mc3 && !use_q6k_tiled_mc;
        size_t       q6k_nsg  = q6k_wide ? (size_t)q6k_wide_nsg_env : 4;
        // Cap by the kernel's real max WG so a high opt-in (e.g. =16 -> lws 1024)
        // can't abort with CL_INVALID_WORK_GROUP_SIZE (-54) on X1-class drivers
        // (max 768). Default 4 is unaffected; same cap as the q4_K WIDE GEMV.
        if (q6k_wide) {
            const size_t maxwg = backend_ctx->get_kernel_workgroup_size(kernel);
            while (q6k_nsg > 4 && 64 * q6k_nsg > maxwg) { q6k_nsg >>= 1; }
        }
        size_t local_work_size[3]  = {64, q6k_nsg, 1};

        // Split K across workgroups so that the row-pair workgroups (20 at M = 2560)
        // spread evenly over the resident slots (ggml_cl_gemv_rounds); a reduce pass
        // adds the slices. X2E only, like the q4_K split-K: elsewhere the extra launch
        // costs more.
        static const bool q6k_splitk_env_set = []{
            const char * e = std::getenv("GGML_OPENCL_Q6K_GEMV_SPLITK");
            return e && e[0] != '\0';
        }();
        static const bool q6k_splitk_env_on = []{
            const char * e = std::getenv("GGML_OPENCL_Q6K_GEMV_SPLITK");
            return !(e && e[0] == '0');
        }();
        const bool q6k_splitk_on = q6k_splitk_env_set ? q6k_splitk_env_on
                                                      : (backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E);
        const bool q6k_plain = kernel == backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32 && q6k_nsg == 4;
        const int  ksplit    = q6k_splitk_on && q6k_plain
            ? ggml_cl_gemv_ksplit(backend_ctx, (int) (gws_x / 64), 4, MAX(1, MIN(8, ne00 / 128)),
                                  "GGML_OPENCL_Q6K_GEMV_KSPLIT")
            : 1;
        cl_mem partial = nullptr;
        if (ksplit > 1) {
            backend_ctx->prealloc_splitk_partial.allocate(context, (size_t) ksplit * ne01 * sizeof(float));
            partial = backend_ctx->prealloc_splitk_partial.buffer;
            const cl_ulong offset0 = 0;
            CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),   &partial));
            CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_ulong), &offset0));
        }

        size_t global_work_size[3] = {gws_x, q6k_nsg * ksplit, 1};

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        if (ksplit > 1) {
            cl_kernel kr = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
            CL_CHECK(clSetKernelArg(kr, 0, sizeof(cl_mem),   &partial));
            CL_CHECK(clSetKernelArg(kr, 1, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kr, 2, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kr, 3, sizeof(cl_int),   &ne01));
            CL_CHECK(clSetKernelArg(kr, 4, sizeof(cl_int),   &ksplit));
            size_t lr[3] = {64, 1, 1};
            size_t gr[3] = {(size_t) CEIL_DIV(ne01, 64) * 64, 1, 1};
            backend_ctx->enqueue_ndrange_kernel(kr, 3, gr, lr, dst);
        }

        if (ql_img) CL_CHECK(clReleaseMemObject(ql_img));
        if (qh_img) CL_CHECK(clReleaseMemObject(qh_img));
        CL_CHECK(clReleaseMemObject(b_sub_buffer));
        CL_CHECK(clReleaseMemObject(b_img));
    } else {
        // Tiled-layout batched GEMM. When the weight was converted to the 64-row
        // tiled canonical layout (use_q6k_tiled - the default for lm_head/embed),
        // the plain noshuffle GEMM below reads it as plain-transposed and produces
        // garbage. Use the batched GEMM that matches the decode tiled GEMV's
        // layout; it reads the f32 activation directly (column-major, no transpose).
        if (use_q6k_tiled(backend_ctx, src0)) {
            cl_mem b_sub_buf_t = nullptr;
            cl_mem b_img_t     = nullptr;

            region.origin = offset1;
            region.size = ne00 * ne1 * sizeof(float);
            CL_CHECK((b_sub_buf_t = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            // dp4a batched lm_head GEMM: quantize the [ne1,ne00] activations to q8_1
            // and int8-dot the tiled q6_K weight. The unpack+pack amortizes across
            // BN_DP columns -> ~3.4x the f32 tiled GEMM (PPL / MTP-verify / batched).
            // Opt out: GGML_OPENCL_Q6K_LMHEAD_GEMM_DP4A=0.
            static const bool lmhead_gemm_dp4a = []{
                const char * e = std::getenv("GGML_OPENCL_Q6K_LMHEAD_GEMM_DP4A");
                return !e || e[0] == '\0' || e[0] != '0';
            }();
            // the dp4a kernel exists only as NTILES=4
            if (lmhead_gemm_dp4a && (ne00 % 32 == 0) && backend_ctx->mul_mat.q6k_tiled_gemm_ntiles == 4) {
                const size_t n_blocks = (size_t)ne1 * (ne00 / 32);
                backend_ctx->prealloc_moe_qa.allocate(context, (size_t)ne1 * ne00 * sizeof(cl_char));
                backend_ctx->prealloc_moe_da.allocate(context, n_blocks * sizeof(cl_half));
                backend_ctx->prealloc_moe_sa.allocate(context, n_blocks * sizeof(cl_half));

                cl_int tbq = (cl_int)n_blocks;
                cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
                CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &b_sub_buf_t));
                CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
                CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
                CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
                CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tbq));
                size_t q_local[1]  = { 64 };
                size_t q_global[1] = { (size_t)(((n_blocks + 63) / 64) * 64) };
                backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

                // image-qa experiment (opt-in GGML_OPENCL_Q6K_LMHEAD_IMGA): read the
                // q8_1 activation from an image1d_buffer (texture cache) instead of the
                // global qa buffer. Pays off in the dot-bound decode regime where the
                // single token's qa is re-read by every output-row work-group.
                static const bool lmhead_imga = []{
                    const char * e = std::getenv("GGML_OPENCL_Q6K_LMHEAD_IMGA");
                    return e && e[0] != '\0' && e[0] != '0';
                }();
                cl_mem qa_img = nullptr;
                const bool use_imga = lmhead_imga
                    && backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_tiled_dp4a_imga != nullptr;
                if (use_imga) {
                    cl_image_format qa_fmt = {CL_R, CL_UNSIGNED_INT32};
                    cl_image_desc qa_desc;
                    memset(&qa_desc, 0, sizeof(qa_desc));
                    qa_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
                    qa_desc.image_width = (size_t)ne1 * ne00 / 4;   // uints (4 int8 / uint)
                    qa_desc.buffer      = backend_ctx->prealloc_moe_qa.buffer;
                    CL_CHECK((qa_img = clCreateImage(context, CL_MEM_READ_ONLY, &qa_fmt, &qa_desc, NULL, &err), err));
                }

                cl_kernel dk = use_imga ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_tiled_dp4a_imga
                                        : backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_tiled_dp4a;
                CL_CHECK(clSetKernelArg(dk, 0, sizeof(cl_mem),   &extra0_q6_K->ql));
                CL_CHECK(clSetKernelArg(dk, 1, sizeof(cl_mem),   &extra0_q6_K->qh));
                CL_CHECK(clSetKernelArg(dk, 2, sizeof(cl_mem),   &extra0_q6_K->s));
                CL_CHECK(clSetKernelArg(dk, 3, sizeof(cl_mem),   &extra0_q6_K->d));
                if (use_imga) {
                    CL_CHECK(clSetKernelArg(dk, 4, sizeof(cl_mem), &qa_img));
                } else {
                    CL_CHECK(clSetKernelArg(dk, 4, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
                }
                CL_CHECK(clSetKernelArg(dk, 5, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
                CL_CHECK(clSetKernelArg(dk, 6, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(dk, 7, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(dk, 8, sizeof(cl_int),   &ne00));
                CL_CHECK(clSetKernelArg(dk, 9, sizeof(cl_int),   &ne01));
                CL_CHECK(clSetKernelArg(dk, 10, sizeof(cl_int),  &ne1));

                const int WROWS_D = 4 * 64;   // NTILES * TILE_ROWS
                const int BN_DP   = 8;        // matches the kernel
                size_t dlocal[3]  = {64, 4, 1};
                size_t dglobal[3] = {(size_t)CEIL_DIV(ne01, WROWS_D) * 64, 4, (size_t)CEIL_DIV(ne1, BN_DP)};
                backend_ctx->enqueue_ndrange_kernel(dk, 3, dglobal, dlocal, dst);

                if (qa_img) CL_CHECK(clReleaseMemObject(qa_img));
                CL_CHECK(clReleaseMemObject(b_sub_buf_t));
                return;
            }

            img_fmt.image_channel_order = CL_RGBA;
            img_fmt.image_channel_data_type = CL_FLOAT;
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = ne00 * ne1 / 4;
            img_desc.buffer = b_sub_buf_t;
            CL_CHECK((b_img_t = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            const int ntiles = backend_ctx->mul_mat.q6k_tiled_gemm_ntiles;
            cl_kernel kt = backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_tiled;
            if (ntiles == 2) {
                kt = backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_tiled_nt2;
            } else if (ntiles == 1) {
                kt = backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_tiled_nt1;
            }
            if (kt == nullptr || ntiles < 1) {
                GGML_LOG_ERROR("ggml_opencl: q6_K tiled GEMM has no launch for ne01=%d ne1=%d ntiles=%d\n", ne01, ne1, ntiles);
                CL_CHECK(clReleaseMemObject(b_img_t));
                CL_CHECK(clReleaseMemObject(b_sub_buf_t));
                GGML_ASSERT(0);
            }
            CL_CHECK(clSetKernelArg(kt, 0, sizeof(cl_mem),   &extra0_q6_K->ql));
            CL_CHECK(clSetKernelArg(kt, 1, sizeof(cl_mem),   &extra0_q6_K->qh));
            CL_CHECK(clSetKernelArg(kt, 2, sizeof(cl_mem),   &extra0_q6_K->s));
            CL_CHECK(clSetKernelArg(kt, 3, sizeof(cl_mem),   &extra0_q6_K->d));
            CL_CHECK(clSetKernelArg(kt, 4, sizeof(cl_mem),   &b_img_t));
            CL_CHECK(clSetKernelArg(kt, 5, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kt, 6, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kt, 7, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kt, 8, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kt, 9, sizeof(int),      &ne1));

            // Local size is the compiled NTILES. BN is 16 in the kernel.
            const int BN_T  = 16;
            const int WROWS = ntiles * 64;
            size_t local_work_size[3]  = {64, (size_t) ntiles, 1};
            size_t global_work_size[3] = {(size_t)CEIL_DIV(ne01, WROWS) * 64, (size_t) ntiles, (size_t)CEIL_DIV(ne1, BN_T)};
            backend_ctx->enqueue_ndrange_kernel(kt, 3, global_work_size, local_work_size, dst);

            CL_CHECK(clReleaseMemObject(b_img_t));
            CL_CHECK(clReleaseMemObject(b_sub_buf_t));
            return;
        }

        cl_mem b_sub_buf;
        cl_mem b_buf_trans;
        cl_mem b_img;
        cl_mem b_img_trans;

        // subbuffer for activation
        region.origin = offset1;
        region.size = ne00 * ne1 * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // q6_K eight-column cok+dp4a for ne1 = 5..8, the DFlash2 verify width, ahead of the
        // f16 transpose. Vocab-scale weights only reach this function when
        // GGML_OPENCL_Q6K_LMHEAD_NOSHUFFLE keeps them out of the flat layout. The int8
        // activation is an approximation (q8_1, like the ne1 2..4 tiled dp4a head), so
        // greedy output can diverge from the f32 path by a token.
        if (ggml_cl_q6k_cok8_dp4a_on(backend_ctx, ne1, ne01, ne00)
            && ggml_cl_cok_have_q6k_cok8(backend_ctx)) {
            const int K8   = (int)ne00;
            const int kb8  = K8 / 32;
            const int nsg8 = backend_ctx->q6k_cok8_nsg;

            // Allocated at the kernel's width of 8 columns; the surplus columns compute on
            // whatever the buffer holds and are dropped at the store. Three half8 texels
            // per block (scale, two half-block sums).
            backend_ctx->prealloc_moe_qa.allocate(context, (size_t)8 * K8 * sizeof(cl_char));
            backend_ctx->prealloc_moe_da.allocate(context, (size_t)24 * kb8 * sizeof(cl_half));
            ggml_cl_cok8_view(context, backend_ctx->prealloc_moe_qa, backend_ctx->q40_cok8_qa_img, backend_ctx->q40_cok8_qa_img_buf);
            ggml_cl_cok8_view(context, backend_ctx->prealloc_moe_da, backend_ctx->q40_cok8_da_img, backend_ctx->q40_cok8_da_img_buf);

            const cl_int tbq8 = (cl_int)(ne1 * kb8);
            const cl_int kb8_arg = (cl_int)kb8;
            cl_kernel qk8 = backend_ctx->mul_mat.kernel_quant_a_q8_1_k4h;
            CL_CHECK(clSetKernelArg(qk8, 0, sizeof(cl_mem), &b_sub_buf));
            CL_CHECK(clSetKernelArg(qk8, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(qk8, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(qk8, 3, sizeof(cl_int), &tbq8));
            CL_CHECK(clSetKernelArg(qk8, 4, sizeof(cl_int), &kb8_arg));
            size_t q8_local[1]  = { 64 };
            size_t q8_global[1] = { (size_t)((((size_t)tbq8 + 63) / 64) * 64) };
            backend_ctx->enqueue_ndrange_kernel(qk8, 1, q8_global, q8_local, dst);

            const int lanes8   = (int)CEIL_DIV(ne01 / 4, 64) * 64;
            const int base_wg8 = lanes8 / 64;
            static const bool q6k_cok8_splitk_on = []{
                const char * e = getenv("GGML_OPENCL_Q6K_COK_SPLITK"); return !(e && atoi(e) == 0);
            }();
            int ksplit8 = q6k_cok8_splitk_on ? ggml_opencl_cok_ksplit(backend_ctx, base_wg8, kb8) : 1;
            // The tail rule keeps one slice for a vocab-scale weight (600 workgroups already
            // fill the device), but that weight streams at 79 GB/s with one slice and 100 GB/s
            // with four (151936x5120 at n=8 on X2: 8.1 -> 6.4 ms); 65536 rows and below are
            // at 106+ GB/s with one slice and lose a few percent to more. Pinned values win.
            static const bool q6k_cok8_splitk_pinned = getenv("GGML_OPENCL_Q40_COK_SPLITK_K") != nullptr;
            if (q6k_cok8_splitk_on && !q6k_cok8_splitk_pinned && ne01 >= 131072 && ksplit8 < 4 && kb8 >= 4) {
                ksplit8 = 4;
            }

            if (getenv("GGML_OPENCL_Q40_COK_PROBE")) {
                static int n_q6k_cok8_probe = 0;
                if (n_q6k_cok8_probe < 24) {
                    n_q6k_cok8_probe++;
                    fprintf(stderr, "[Q6K-COK-PROBE] M=%d N=%d K=%d -> q6k_cok8_dp4a (nsg=%d ksplit=%d) %s\n",
                            (int)ne01, (int)ne1, (int)ne00, nsg8, ksplit8, src0->name);
                    fflush(stderr);
                }
            }

            cl_mem   out8   = extrad->data_device;
            cl_ulong outoff = offsetd;
            if (ksplit8 > 1) {
                backend_ctx->prealloc_splitk_partial.allocate(
                    context, (size_t)ksplit8 * (size_t)ne01 * (size_t)ne1 * sizeof(float));
                out8   = backend_ctx->prealloc_splitk_partial.buffer;
                outoff = 0;
            }

            const cl_int   ksplit8_arg = ksplit8;
            const cl_uchar mc8 = 0xC0;
            cl_kernel ck8 = backend_ctx->mul_mat.kernel_gemm_cok8_q6_k_q8_1_dp4a;
            int ai = 0;
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &extra0_q6_K->ql));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &extra0_q6_K->qh));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &extra0_q6_K->s));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &extra0_q6_K->d));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &backend_ctx->q40_cok8_qa_img));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &backend_ctx->q40_cok8_da_img));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_mem),   &out8));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_ulong), &outoff));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_int),   &ne01));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_int),   &ne00));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_int),   &ne1));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_uchar), &mc8));
            CL_CHECK(clSetKernelArg(ck8, ai++, sizeof(cl_int),   &ksplit8_arg));

            size_t c8_local[3]  = { 64, (size_t)nsg8, 1 };
            size_t c8_global[3] = { (size_t)lanes8, (size_t)(nsg8 * ksplit8), 1 };
            backend_ctx->enqueue_ndrange_kernel(ck8, 3, c8_global, c8_local, dst);

            if (ksplit8 > 1) {
                const cl_int rows_r = (cl_int)(ne01 * ne1);
                cl_kernel kr = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
                CL_CHECK(clSetKernelArg(kr, 0, sizeof(cl_mem),   &out8));
                CL_CHECK(clSetKernelArg(kr, 1, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kr, 2, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kr, 3, sizeof(cl_int),   &rows_r));
                CL_CHECK(clSetKernelArg(kr, 4, sizeof(cl_int),   &ksplit8_arg));
                size_t lr[3] = {64, 1, 1};
                size_t gr[3] = {(size_t)CEIL_DIV(rows_r, 64) * 64, 1, 1};
                backend_ctx->enqueue_ndrange_kernel(kr, 3, gr, lr, dst);
            }

            CL_CHECK(clReleaseMemObject(b_sub_buf));
            return;
        }

        // q6_K cok+dp4a for the narrow band (ne1 = 2..4), the twin of the q4_K path.
        //
        // Same shape and the same sizing decisions (SKILL.md 11): serve only 2..4, because
        // per row per 32-K block a half8 FMA issues 32 ops eight columns wide whatever ne1
        // is, while dp4a issues 8C -- so int8 wins at C=2, ties at C=4 and loses at C=8.
        // Column width is matched to the batch and the activation allocated at that width,
        // so no column index is clamped and the address arithmetic stays affine.
        //
        // q6_K needs no min term: a value is (q - 32) * ss * d, so the q8_1 block sum the
        // q4_K kernel carries is not used here. Only the scale is finer -- ss is per 16 K,
        // so the dp4a accumulator flushes twice per 32-K block.

        const bool is_output_w_cok = strncmp(src0->name, "output", 6) == 0 ||
                                     strncmp(src0->name, "token_embd", 10) == 0;
        // Same decline as the q4_K twin. The q6_K shapes test-backend-ops asks for do not
        // meet this path's ne01 % 256 gate, so on A7X this kernel is UNTESTED rather than
        // known good -- and the sibling kernel demonstrably miscompiles on that compiler.
        // ne1 >= 3, unlike q4_K and q4_0. At ne1 == 2 the 2-column q6_K build measures
        // 412.2 us against 384.3 for the kernel it would replace (Adreno X2-90, m=4096
        // k=14336), a 6.8% LOSS, while ne1 3 and 4 gain 8.4% and 8.8%. q6_K unpacks two
        // operands per block where q4_K unpacks one, so its fixed per-block cost is higher
        // and two columns do not amortise it.
        if (ggml_cl_cok_dp4a_narrow_on(backend_ctx, ne1, ne01, ne00, backend_ctx->q6k_cok_dp4a_rows)
        // Re-tested at muse-glimmer-30B real layer shapes (6656x19968, 19968x6656,
        // 6656x4096): at ne1=2 the arm is NEUTRAL there (+0.05 to +0.3% over not running
        // it), so this bound costs those shapes nothing. It is kept for the shape family
        // where ne1=2 measured a 6.8% LOSS (m=4096 k=14336). ne1 3..4 wins either way.
            && ne1 >= 3
            && !is_output_w_cok
            && ggml_cl_cok_have_q6k(backend_ctx)) {
            const int    N6   = (int)ne1, K6 = (int)ne00;
            const int    w6   = (N6 <= 2) ? 2 : 4;
            const size_t nb6  = (size_t)w6 * (K6 / 32);
            const size_t qa6  = (size_t)w6 * K6 * sizeof(cl_char);
            const size_t was6 = backend_ctx->prealloc_moe_qa.size;
            const size_t wasd6 = backend_ctx->prealloc_moe_da.size;
            backend_ctx->prealloc_moe_qa.allocate(context, qa6);
            backend_ctx->prealloc_moe_da.allocate(context, nb6 * sizeof(cl_half));
            backend_ctx->prealloc_moe_sa.allocate(context, nb6 * sizeof(cl_half));
            // Zero on growth only, so the columns past ne1 are deterministic without a
            // per-dispatch fill (which would not be legal under recordable-queue capture).
            if (backend_ctx->prealloc_moe_qa.size != was6) {
                const cl_char z8 = 0;
                CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, backend_ctx->prealloc_moe_qa.buffer,
                                             &z8, sizeof(z8), 0, backend_ctx->prealloc_moe_qa.size, 0, NULL, NULL));
            }
            if (backend_ctx->prealloc_moe_da.size != wasd6) {
                const cl_half z16 = 0;
                CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, backend_ctx->prealloc_moe_da.buffer,
                                             &z16, sizeof(z16), 0, backend_ctx->prealloc_moe_da.size, 0, NULL, NULL));
                CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, backend_ctx->prealloc_moe_sa.buffer,
                                             &z16, sizeof(z16), 0, backend_ctx->prealloc_moe_sa.size, 0, NULL, NULL));
            }

            cl_int tbq6 = (cl_int)((size_t)N6 * (K6 / 32));
            cl_kernel qk6 = backend_ctx->mul_mat.kernel_quant_a_q8_1;
            CL_CHECK(clSetKernelArg(qk6, 0, sizeof(cl_mem), &b_sub_buf));
            CL_CHECK(clSetKernelArg(qk6, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(qk6, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(qk6, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(qk6, 4, sizeof(cl_int), &tbq6));
            size_t q6_local[1]  = { 64 };
            size_t q6_global[1] = { (size_t)((((size_t)tbq6 + 63) / 64) * 64) };
            backend_ctx->enqueue_ndrange_kernel(qk6, 1, q6_global, q6_local, dst);

            cl_kernel ck6 = (N6 <= 2) ? backend_ctx->mul_mat.kernel_gemm_cok_q6_k_q8_1_dp4a_c2
                                      : backend_ctx->mul_mat.kernel_gemm_cok_q6_k_q8_1_dp4a;
            cl_ushort mf6 = 0xF000;
            cl_uchar  mc6 = 0xC0;
            const cl_int clamp6 = w6;
            CL_CHECK(clSetKernelArg(ck6,  0, sizeof(cl_mem),   &extra0_q6_K->ql));
            CL_CHECK(clSetKernelArg(ck6,  1, sizeof(cl_mem),   &extra0_q6_K->qh));
            CL_CHECK(clSetKernelArg(ck6,  2, sizeof(cl_mem),   &extra0_q6_K->s));
            CL_CHECK(clSetKernelArg(ck6,  3, sizeof(cl_mem),   &extra0_q6_K->d));
            CL_CHECK(clSetKernelArg(ck6,  4, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(ck6,  5, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(ck6,  6, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(ck6,  7, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(ck6,  8, sizeof(cl_int),   &ne01));
            CL_CHECK(clSetKernelArg(ck6,  9, sizeof(cl_int),   &clamp6));
            CL_CHECK(clSetKernelArg(ck6, 10, sizeof(cl_int),   &ne00));
            CL_CHECK(clSetKernelArg(ck6, 11, sizeof(cl_int),   &ne1));
            CL_CHECK(clSetKernelArg(ck6, 12, sizeof(cl_ushort),&mf6));
            CL_CHECK(clSetKernelArg(ck6, 13, sizeof(cl_uchar), &mc6));

            const size_t nsg6d = (size_t)((ne1 <= 2) ? backend_ctx->q6k_cok_dp4a_nsg_c2
                                                     : backend_ctx->q6k_cok_dp4a_nsg);
            size_t c6_local[3]  = { 64, nsg6d, 1 };
            size_t c6_global[3] = { (size_t)(ne01 / backend_ctx->q6k_cok_dp4a_rows), nsg6d, 1 };
            backend_ctx->enqueue_ndrange_kernel(ck6, 3, c6_global, c6_local, dst);

            CL_CHECK(clReleaseMemObject(b_sub_buf));
            return;
        }

        // dp4a (int8) dense q6_K prefill GEMM (ffn_down/attn_v). Quantizes the
        // [N,K] activations to q8_1 and runs the int8 dp4a GEMM instead of the
        // f16 half-dot kernel — no activation transpose needed. Large-batch
        // (prefill, ne1>8) only; the output/lm_head weight stays on the f16 path
        // for logit stability (matches the q6_K cok exclusion). DEFAULT ON; opt
        // out with GGML_OPENCL_Q6K_DENSE_DP4A=0.
        // DEFAULT ON only on Adreno X2 — on X1-85 dense dp4a prefill regresses ~-68%
        // (the f16 dense GEMM reads weights via texture/L1 and is near-BW-optimal; dp4a
        // gives up the texture path, so the 1.96x int8-dot ALU win can't clear it —
        // measured X1-85 driver 851.0, both per-WI and once-quantized recipes lose).
        // Same gate as the q4_K dense + MoE dp4a (2acfaced7). Env override forces either way.
        static const char * q6k_dense_dp4a_env = getenv("GGML_OPENCL_Q6K_DENSE_DP4A");
        const bool          q6k_dense_dp4a_on  = q6k_dense_dp4a_env
            ? (atoi(q6k_dense_dp4a_env) != 0)
            : adreno_dense_dp4a_default_on(backend_ctx);
        const bool is_output_w_dp4a = strncmp(src0->name, "output", 6) == 0 ||
                                      strncmp(src0->name, "token_embd", 10) == 0;
        // Min N for the dp4a prefill GEMM, the twin of GGML_OPENCL_Q4K_DP4A_MINN.
        // Default 9 preserves the previous `ne1 > 8`. Lowered via env to A/B the
        // verify regime (ne1=2..8), which needs BOTH quants moved together: on
        // muse-glimmer-30B ffn_down is q6_K on 26 of 52 layers, so a q4_K-only arm
        // measures a diluted delta (the same trap as the mid-tile round).
        // Pair it with GGML_OPENCL_Q6K_DP4A_TS_NARROW=8 / _NARROW_MAX=8 -- the
        // kernel computes a full padded tile, so routing ne1=2 to a 16-wide tile
        // pays 8x the columns and is why the first 2..8 probe lost.
        static const char * q6k_dp4a_minn_env = getenv("GGML_OPENCL_Q6K_DP4A_MINN");
        const int           q6k_dp4a_minn     = q6k_dp4a_minn_env ? atoi(q6k_dp4a_minn_env) : 9;

        // The noshuffle GEMM is launched at local {2, 128, 1} (256 threads).
        // Skip it when that exceeds the kernel work-group limit.
        const size_t q6k_gemm_max_wg = backend_ctx->mul_mat.q6k_noshuffle_gemm_max_wg;
        const bool dp4a_aligned = (ne00 % 32 == 0) && (ne01 % 64 == 0);
        const bool dp4a_possible = dp4a_aligned && backend_ctx->has_integer_dot_product;
        // Below 128 the kernel cannot form its required full subgroup.
        const bool skip_full_sg_gemm = dp4a_possible && q6k_gemm_max_wg < 256 &&
            (q6k_dense_dp4a_on || q6k_gemm_max_wg < 128);
        if (skip_full_sg_gemm && (is_output_w_dp4a || ne1 < q6k_dp4a_minn || !q6k_dense_dp4a_on)) {
            static bool logged = false;
            if (!logged) {
                logged = true;
                GGML_LOG_WARN("ggml_opencl: q6_K noshuffle GEMM local {2,128,1} exceeds kernel max work-group %zu; falling back to dp4a\n",
                              q6k_gemm_max_wg);
            }
        }
        if (dp4a_aligned &&
            ((q6k_dense_dp4a_on && (!is_output_w_dp4a && ne1 >= q6k_dp4a_minn)) || skip_full_sg_gemm)) {
            const int M = ne01, N = ne1, K = ne00;
            const size_t n_blocks = (size_t)N * (K / 32);
            backend_ctx->prealloc_moe_qa.allocate(context, (size_t)N * K * sizeof(cl_char));
            backend_ctx->prealloc_moe_da.allocate(context, n_blocks * sizeof(cl_half));
            backend_ctx->prealloc_moe_sa.allocate(context, n_blocks * sizeof(cl_half));

            cl_int tb = (cl_int)n_blocks;
            cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
            CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &b_sub_buf));
            CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
            size_t q_local[1]  = { 64 };
            size_t q_global[1] = { (size_t)(((n_blocks + 63) / 64) * 64) };
            backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

            const bool use_narrow = (backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_narrow != nullptr)
                                 && (N <= backend_ctx->q6k_dp4a_narrow_max);
            // Mid tile. Skipped when the (default-off, measured-negative) weight texture is
            // requested: no mid wimg twin is compiled, and taking the WIDE wimg kernel here
            // would mismatch the mid grid below.
            const bool use_mid = !use_narrow
                              && (backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_mid != nullptr)
                              && (N <= backend_ctx->q6k_dp4a_mid_max)
                              && (getenv("GGML_OPENCL_Q6K_DENSE_DP4A_WIMG") == nullptr);
            cl_kernel dk = use_narrow ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_narrow
                         : use_mid    ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_mid
                                      : backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a;
            // uint4 staging tile (see the kernel header): the inner loop read the
            // __local activation tile one uint at a time. DEFAULT ON; opt out with
            // GGML_OPENCL_Q6_K_DP4A_ALDS4=0.
            static const char * q6_K_alds4_env = getenv("GGML_OPENCL_Q6_K_DP4A_ALDS4");
            const bool q6_K_alds4_on = (q6_K_alds4_env == nullptr) || (atoi(q6_K_alds4_env) != 0);
            cl_kernel q6_K_alds4_k = use_narrow ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_narrow_alds4
                                     : backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_alds4;
            // NARROW BAND ONLY - the one format where the uint4 tile does not
            // generalise. muse-glimmer-30B Q4_K_M on Adreno X2-90, bracketed, controls
            // agreeing to 0.15%: pp16 65.16 -> 65.97 (+1.2%) but pp512 111.46 -> 109.40
            // (-1.8%). q6_K also carries a private uint qw[8] array the other kernels do
            // not, which is the likeliest reason the wide tile cannot absorb it.
            // Gate on the BATCH WIDTH, not on use_narrow: q6k_dp4a_ts_narrow == 32, so
            // q6_K never compiles a second program and use_narrow is always false.
            // Weight plane as a texture. `ql` is 4 bits/weight, exactly the layout the
            // q4_K dense dp4a GEMM already binds as CL_R/UINT32 (one texel = 2 ushorts),
            // and the q6_K MoE dp4a GEMM already reads it this way. Only `ql` moves: `qh`
            // and the scales stay buffers, so this covers 4 of the 6.5625 bits/weight.
            // Opt in with GGML_OPENCL_Q6K_DENSE_DP4A_WIMG=1 (the kernels are not even
            // compiled otherwise).
            cl_mem q6k_ql_img = nullptr;
            bool use_wimg = backend_ctx->q6k_dense_wimg_on;
            if (use_wimg) {
                const size_t tex = (size_t)M * (size_t)K / 8;  // uint32 texels = ql bytes/4
                if (tex == 0 || tex > backend_ctx->image_max_buffer_size) {
                    use_wimg = false;
                } else {
                    img_fmt = { CL_R, CL_UNSIGNED_INT32 };
                    memset(&img_desc, 0, sizeof(img_desc));
                    img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
                    img_desc.image_width = tex;
                    img_desc.buffer      = extra0_q6_K->ql;
                    q6k_ql_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err);
                    if (err != CL_SUCCESS || q6k_ql_img == nullptr) {
                        use_wimg   = false;
                        q6k_ql_img = nullptr;
                    }
                }
            }
            if (use_wimg) {
                cl_kernel w_plain = use_narrow ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_narrow_wimg
                                               : backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_wimg;
                cl_kernel w_alds4 = use_narrow ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_narrow_wimg_alds4
                                               : backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_wimg_alds4;
                if (w_plain != nullptr) {
                    dk            = w_plain;
                    q6_K_alds4_k  = w_alds4;
                } else {
                    // The texture kernel for this tile was not built; drop back to the
                    // buffer pair rather than binding an image to a buffer argument.
                    CL_CHECK(clReleaseMemObject(q6k_ql_img));
                    q6k_ql_img = nullptr;
                    use_wimg   = false;
                }
            }
            const bool use_q6_K_alds4 = q6_K_alds4_on
                                     && (N <= backend_ctx->q6k_dp4a_narrow_max)
                                     && q6_K_alds4_k != nullptr;
            if (use_q6_K_alds4) { dk = q6_K_alds4_k; }
            if (getenv("GGML_OPENCL_DP4A_ROUTE_PROBE")) {
                fprintf(stderr, "[DP4A-ROUTE] q6_K M=%d N=%d K=%d -> %s%s%s\n", M, N, K,
                        use_narrow ? "narrow" : "wide", use_wimg ? "+wimg" : "",
                        use_q6_K_alds4 ? "+alds4" : "");
                fflush(stderr);
            }
            // Split-K, same rationale as the q4_K dp4a GEMM: one column tile at the
            // verify widths leaves the grid too small to fill the SP. Separate knob so
            // the two quants can be measured apart. Narrow band only; default 1 = off.
            static const char * q6k_ksplit_env = getenv("GGML_OPENCL_Q6K_DP4A_KSPLIT");
            int ksplit = q6k_ksplit_env ? atoi(q6k_ksplit_env) : 1;
            if (ksplit < 1) { ksplit = 1; }
            // Gate on N, not on use_narrow: the q6_K narrow TILE is off by default, so
            // keying off it would disable the split on exactly the widths it is for.
            // The mid tile keeps split-K for the same reason the narrow one does: one
            // column tile leaves the grid too small without it (q4_K twin: 282.7 vs 335.6
            // ms/pass at ne1=24).
            if (N > backend_ctx->q6k_dp4a_narrow_max && !use_mid) { ksplit = 1; }
            // Same per-tensor sizing as the q4_K path above (one shared knob). muse's
            // q6_K ffn_down is M=6656 -> 104 workgroups, so it sits between the two cases.
            static const char * q6k_kswg_env = getenv("GGML_OPENCL_DP4A_KSPLIT_TARGET_WGS");
            const int q6_kswg = q6k_kswg_env ? atoi(q6k_kswg_env) : 0;
            if (q6_kswg > 0 && ksplit > 1) {
                const int wg_base = M / 64;
                int want = (wg_base >= q6_kswg) ? 1 : CEIL_DIV(q6_kswg, wg_base);
                if (want < 1)      { want = 1; }
                if (want > ksplit) { want = ksplit; }
                ksplit = want;
            }
            const int nsb_total = CEIL_DIV(K, 256);
            if (ksplit > nsb_total) { ksplit = nsb_total; }
            const bool use_ksplit = ksplit > 1;
            if (use_ksplit) {
                backend_ctx->prealloc_splitk_partial.allocate(
                    context, (size_t)ksplit * (size_t)M * (size_t)N * sizeof(cl_float));
            }
            const cl_ulong zero_off = 0;
            int ai = 0;
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   use_wimg ? &q6k_ql_img : &extra0_q6_K->ql));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_q6_K->qh));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_q6_K->s));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_q6_K->d));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
            if (use_ksplit) {
                CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_splitk_partial.buffer));
                CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_ulong), &zero_off));
            } else {
                CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_ulong), &offsetd));
            }
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &M));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &N));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &K));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &ksplit));
            // Must match the compile-time TILESIZE_N of the kernel picked above.
            const int q6k_ts = use_narrow ? backend_ctx->q6k_dp4a_ts_narrow
                             : use_mid    ? backend_ctx->q6k_dp4a_ts_mid : 32;
            size_t d_local[3]  = { 64, 1, 1 };
            size_t d_global[3] = { 64, (size_t)(M / 64),
                                   (size_t)CEIL_DIV(N, q6k_ts) * (size_t)ksplit };
            backend_ctx->enqueue_ndrange_kernel(dk, 3, d_global, d_local, dst);

            if (use_ksplit) {
                // The reduce is quant-agnostic; reuse the one compiled with the q4_K GEMM.
                cl_kernel rk = backend_ctx->mul_mat.kernel_gemm_q4_k_splitk_reduce_f32;
                int ri = 0;
                CL_CHECK(clSetKernelArg(rk, ri++, sizeof(cl_mem),   &backend_ctx->prealloc_splitk_partial.buffer));
                CL_CHECK(clSetKernelArg(rk, ri++, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(rk, ri++, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(rk, ri++, sizeof(cl_int),   &M));
                CL_CHECK(clSetKernelArg(rk, ri++, sizeof(cl_int),   &N));
                CL_CHECK(clSetKernelArg(rk, ri++, sizeof(cl_int),   &ksplit));
                const size_t rtot  = (size_t)M * (size_t)N;
                size_t r_local[1]  = { 64 };
                size_t r_global[1] = { CEIL_DIV(rtot, (size_t)64) * 64 };
                backend_ctx->enqueue_ndrange_kernel(rk, 1, r_global, r_local, dst);
            }

            if (q6k_ql_img != nullptr) { CL_CHECK(clReleaseMemObject(q6k_ql_img)); }
            CL_CHECK(clReleaseMemObject(b_sub_buf));
            return;
        }

        // image for activation
        img_fmt.image_channel_order = CL_RGBA;
        img_fmt.image_channel_data_type = CL_FLOAT;
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = ne00 * ne1 / 4;
        img_desc.buffer = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // pad N to multiple of 8
        int extra_elements = ne1 % 8;
        int padding = 0;
        if (extra_elements > 0){
            padding = 8 - extra_elements;
        }

        // subbuffer for transposed activation
        region.origin = 0;
        region.size = ne00 * (ne1 + padding) * sizeof(float)/2;
        backend_ctx->prealloc_act_trans.allocate(context, region.size);
        CL_CHECK((b_buf_trans = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for transposed activation
        img_fmt.image_channel_order = CL_RGBA;
        img_fmt.image_channel_data_type = CL_HALF_FLOAT;
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = ne00 * (ne1 + padding) / 4;
        img_desc.buffer = b_buf_trans;
        CL_CHECK((b_img_trans = clCreateImage(context, 0, &img_fmt, &img_desc, NULL, &err), err));

        // transpose activation
        int height_B = ne1/4;
        if (height_B == 0) {
            height_B = 1;
        }
        int width_B = ne00/4;
        int padded_height_B = (ne1 + padding) / 4;

        kernel = backend_ctx->mul_mat.kernel_transpose_32_16;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &b_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int),    &height_B));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int),    &width_B));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int),    &padded_height_B));

        // The transpose kernel uses only global ids. local {1, 16} is illegal
        // when the padded height is not a multiple of 16.
        int local_y = 16;
        if (padded_height_B > 0) {
            while (local_y > 1 && (padded_height_B % local_y) != 0) {
                local_y >>= 1;
            }
        }
        size_t local_size_t[2] = { 1, (size_t)local_y };
        size_t global_size_t[2] = { (size_t)width_B, (size_t)padded_height_B };
        backend_ctx->enqueue_ndrange_kernel(kernel, 2, global_size_t, local_size_t, dst);

        // gemm
        // Cooperative-K small-batch (n_q in [2..8]) path: intra-WG K-split,
        // mirrors the q4_K _cok win. DEFAULT ON; opt out with
        // GGML_OPENCL_Q6K_GEMM_COK=0. Measured +56% end-to-end MTP and +59% on
        // batched pp2..8 (gemma-4-E4B-it-Q4_K_M): the cost is dominated by the
        // PER-LAYER q6_K tensors (ffn_down/attn_v), which the cok K-reassociation
        // speeds up at no quality cost. The reassociation is coherent but NOT
        // bit-exact, which only matters for the tied lm_head/output projection
        // (it shifts the final logits / greedy + spec-accept). So SKIP cok for the
        // output weight: large-vocab lm_heads are already tiled and never reach
        // this path, and small-vocab (<32768) q6_K outputs are caught here by name.
        // Match the lm_head by NAME PREFIX ("output" / tied "token_embd") so the
        // per-layer "attn_output" projection (substring "output") is NOT excluded;
        // the input token_embd is a GET_ROWS not a MUL_MAT, so a q6_K matmul whose
        // weight is named output/token_embd is unambiguously the lm_head. Plain
        // decode (ne1==1) uses the GEMV path and prefill (ne1>8) is gated out —
        // neither takes this path, so single-stream latency is unchanged.
        static const char * q6k_cok_env = getenv("GGML_OPENCL_Q6K_GEMM_COK");
        static const bool q6k_gemm_cok  = (q6k_cok_env == nullptr) || (atoi(q6k_cok_env) != 0);
        const bool is_output_w = strncmp(src0->name, "output", 6) == 0 ||
                                 strncmp(src0->name, "token_embd", 10) == 0;
        const bool use_q6k_cok = q6k_gemm_cok && (ne1 >= 2 && ne1 <= 8) && !is_output_w;
        // 4 output rows per lane, same change that took the q4_K cok +32.9%: ql, qh,
        // scales and d are all row-contiguous, so each becomes one vector load and the
        // activation read is shared across the four rows.
        // DEFAULT ON; opt out with GGML_OPENCL_Q6K_GEMM_COK_R4=0. Worth +5.9% on its
        // own at muse pp8 and composes with the q4_K r4 for +43.8% together.
        static const char * q6k_cok_r4_env = getenv("GGML_OPENCL_Q6K_GEMM_COK_R4");
        // Same workgroup-count trade as the q4_K twin: r4 divides the launch by 4, and
        // ne01/256 workgroups against 16 CUs is thin for narrow outputs.
        static const char * q6k_r4_minwg_env = getenv("GGML_OPENCL_Q6K_COK_R4_MINWG");
        static const int q6k_r4_minwg = q6k_r4_minwg_env ? atoi(q6k_r4_minwg_env) : 0;
        const bool use_q6k_cok_r4 = use_q6k_cok
                                 && ((q6k_cok_r4_env == nullptr) || (atoi(q6k_cok_r4_env) != 0))
                                 && backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_cok_r4 != nullptr
                                 && (ne01 % 4 == 0)
                                 && ((ne01 / 256) >= q6k_r4_minwg);
        kernel = use_q6k_cok_r4 ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_cok_r4
               : use_q6k_cok    ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_cok
                                : backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32;
        int padded_N = ne1 + padding;

        cl_ushort mask_f000 = 0xF000;
        cl_uchar  mask_c0   = 0xC0;

        CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q6_K->ql));
        CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q6_K->qh));
        CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0_q6_K->s));
        CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra0_q6_K->d));
        CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
        CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &padded_N));
        CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne00));
        CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne1));
        CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ushort),&mask_f000));
        CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_uchar), &mask_c0));

        size_t global_work_size[3];
        size_t local_work_size[3];
        if (use_q6k_cok) {
            // r4 gives each lane 4 rows, so the row axis shrinks 4x.
            global_work_size[0] = use_q6k_cok_r4 ? (size_t)(ne01 / 4) : (size_t)ne01;
            global_work_size[1] = (size_t)backend_ctx->q6k_cok_nsg_eff;   // COK_NSG
            global_work_size[2] = 1;
            local_work_size[0] = 64;              // COK_SG
            local_work_size[1] = (size_t)backend_ctx->q6k_cok_nsg_eff;    // COK_NSG
            local_work_size[2] = 1;
        } else {
            // Full-subgroup kernel (128 on Adreno). Keep {2, 128} when 256 is legal,
            // including a partial last work-group. Only shrink when the kernel limit
            // is below 256.
            const size_t g0 = (size_t)CEIL_DIV(ne1, 8);
            const size_t g1 = (size_t)CEIL_DIV(ne01, 4);
            size_t l0 = 2;
            size_t l1 = 128;
            const size_t max_wg = backend_ctx->mul_mat.q6k_noshuffle_gemm_max_wg;
            if (max_wg < 256 && max_wg >= 128) {
                l0 = 1;
                l1 = 128;
            } else if (max_wg < 128) {
                GGML_ABORT("ggml_opencl: q6_K noshuffle GEMM kernel max work-group %zu is below the required subgroup size 128",
                           max_wg);
            }
            global_work_size[0] = g0;
            global_work_size[1] = g1;
            global_work_size[2] = 1;
            local_work_size[0] = l0;
            local_work_size[1] = l1;
            local_work_size[2] = 1;
        }
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(b_sub_buf));
        CL_CHECK(clReleaseMemObject(b_img));
        CL_CHECK(clReleaseMemObject(b_buf_trans));
        CL_CHECK(clReleaseMemObject(b_img_trans));
    }
}
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
// Fused dispatch for the FFN's {MUL_MAT(Wg,x), MUL_MAT(Wu,x), GLU}. Both q4_K
// projections share the activation x; the fused kernel issues the activation read
// once per K-block and folds the GLU into the epilogue. Mirrors the q4_K decode
// GEMV setup (wide 16-subgroup K-split, activation+weights as image1d_buffer) for
// each of the two weight matrices, so the gate/up sums are byte-identical to the
// per-op path and the GLU output matches kernels/glu.cl exactly.
void ggml_cl_mul_mat_q4_K_glu_fused(ggml_backend_t backend, ggml_tensor * gate_tensor, ggml_tensor * up_tensor, ggml_tensor * glu_tensor) {
    GGML_ASSERT(gate_tensor && up_tensor && glu_tensor);

    const ggml_tensor * Wg   = gate_tensor->src[0];
    const ggml_tensor * Wu   = up_tensor->src[0];
    const ggml_tensor * src1 = gate_tensor->src[1];   // == up_tensor->src[1]
    const ggml_tensor * dst  = glu_tensor;

    GGML_ASSERT(Wg && Wg->extra);
    GGML_ASSERT(Wu && Wu->extra);
    GGML_ASSERT(src1 && src1->extra);
    GGML_ASSERT(dst && dst->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl       * extra1  = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl       * extrad  = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl_q4_K  * extra_g = (ggml_tensor_extra_cl_q4_K *)Wg->extra;
    ggml_tensor_extra_cl_q4_K  * extra_u = (ggml_tensor_extra_cl_q4_K *)Wu->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int K = Wg->ne[0];   // ne00
    const int M = Wg->ne[1];   // ne01 (= ffn intermediate width)
    const int N = 1;           // decode GEMV

    const cl_uchar mask_d6 = 0x3F, mask_d4 = 0x0F, mask_hi2 = 0xC0;
    const int glu_op = (int)ggml_get_glu_op(dst);

    cl_context context = backend_ctx->context;
    cl_int           err;
    cl_image_format  img_fmt;
    cl_image_desc    img_desc;
    cl_buffer_region region;

    // q images for the two weight matrices (standard noshuffle layout)
    img_fmt = { CL_R, CL_UNSIGNED_INT32 };
    memset(&img_desc, 0, sizeof(img_desc));
    img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    img_desc.image_width = (size_t)M * K / 2 / 4;
    img_desc.buffer      = extra_g->q;
    cl_mem qg_img = nullptr, qu_img = nullptr;
    CL_CHECK((qg_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));
    img_desc.buffer = extra_u->q;
    CL_CHECK((qu_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

    // shared activation image (one column at decode)
    region.origin = offset1;
    region.size   = (size_t)K * N * sizeof(float);
    cl_mem b_sub_buf = nullptr, b_img = nullptr;
    CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
    img_fmt = { CL_RGBA, CL_FLOAT };
    memset(&img_desc, 0, sizeof(img_desc));
    img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    img_desc.image_width = (size_t)K * N / 4;
    img_desc.buffer      = b_sub_buf;
    CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

    if (use_q4_k_bin_kernels(backend_ctx, Wg) && extra_g->q_img4 != nullptr && extra_u->q_img4 != nullptr) {
        cl_kernel k4 = backend_ctx->mul_mat.kernel_gemv_q4_k_bin_r4_glu;
        CL_CHECK(clSetKernelArg(k4,  0, sizeof(cl_mem),   &extra_g->q_img4));
        CL_CHECK(clSetKernelArg(k4,  1, sizeof(cl_mem),   &extra_g->d_img));
        CL_CHECK(clSetKernelArg(k4,  2, sizeof(cl_mem),   &extra_g->dm_img));
        CL_CHECK(clSetKernelArg(k4,  3, sizeof(cl_mem),   &extra_g->s_img));
        CL_CHECK(clSetKernelArg(k4,  4, sizeof(cl_mem),   &extra_u->q_img4));
        CL_CHECK(clSetKernelArg(k4,  5, sizeof(cl_mem),   &extra_u->d_img));
        CL_CHECK(clSetKernelArg(k4,  6, sizeof(cl_mem),   &extra_u->dm_img));
        CL_CHECK(clSetKernelArg(k4,  7, sizeof(cl_mem),   &extra_u->s_img));
        CL_CHECK(clSetKernelArg(k4,  8, sizeof(cl_mem),   &b_img));
        CL_CHECK(clSetKernelArg(k4,  9, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(k4, 10, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(k4, 11, sizeof(cl_int),   &K));
        CL_CHECK(clSetKernelArg(k4, 12, sizeof(cl_int),   &M));
        CL_CHECK(clSetKernelArg(k4, 13, sizeof(cl_int),   &glu_op));
        const size_t nsg4 = ggml_cl_q4_k_bin_r4_nsg(backend_ctx, k4, M);
        size_t l4[3] = { 64, nsg4, 1 };
        size_t g4[3] = { (size_t) CEIL_DIV(M / 4, 64) * 64, nsg4, 1 };
        backend_ctx->enqueue_ndrange_kernel(k4, 3, g4, l4, dst);

        CL_CHECK(clReleaseMemObject(qg_img));
        CL_CHECK(clReleaseMemObject(qu_img));
        CL_CHECK(clReleaseMemObject(b_img));
        CL_CHECK(clReleaseMemObject(b_sub_buf));
        return;
    }

    // Same R32UI view either way: the bin plane has the same texel count (M*K/8).
    cl_kernel kernel = use_q4_k_bin_kernels(backend_ctx, Wg)
                     ? backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_glu_bin
                     : backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_glu;
    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &qg_img));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra_g->d));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra_g->dm));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra_g->s));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &qu_img));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_mem),   &extra_u->d));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extra_u->dm));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_mem),   &extra_u->s));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_mem),   &b_img));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_int),   &K));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_int),   &M));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_int),   &glu_op));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_uchar), &mask_d6));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_uchar), &mask_d4));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_uchar), &mask_hi2));

    // K-split = nsg_y subgroups. HARD-CAP at 8 (512 work-items): the fused
    // kernel's cross-subgroup reduce uses a float4 reduceLM (gate+up packed) =
    // 2x the LDS of the base GEMV's float2 reduce, so 16 co-resident subgroups
    // exceed the per-CU LDS budget on X2 and the WG barrier DEADLOCKS -> GPU TDR
    // (reproduced on upstream gemma-4 E4B decode, K=2560 M=10240). This used to
    // be masked: get_kernel_workgroup_size reported 896 for this kernel (so the
    // cap loop fell to 8), but it now returns 1024 and the Adreno per-kernel WG
    // query is unreliable (over-reports), so cap explicitly instead of trusting
    // it. nsg_y < 16 also means the cross-subgroup accumulation grouping differs
    // from the standalone wide (nsg=16) GEMV, so the output is coherent but NOT
    // byte-identical to the per-op path. Keep the maxwg query as a further floor
    // for any driver that reports < 512.
    // K-split = nsg_y subgroups. CAP AT 4, not 8.
    //
    // At nsg=8 this kernel returns a WRONG and RUN-VARYING result, exactly like
    // its q4_0 twin (kernel_gemv_noshuffle_q4_0_f32_glu, capped in 81a8e7bc6).
    // Measured on gemma-4-26B-A4B-it-Q4_K_M, decode step 0, the dense shared FFN
    // node ffn_mlp-0 (K=2816, M=2112), as the float sum over the 2816 outputs:
    //
    //     nsg=1   131.7673834907182    bit-exact over 3 runs
    //     nsg=2   131.7680146546918    bit-exact over 3 runs
    //     nsg=4   131.76792736296193   bit-exact over 3 runs
    //     nsg=8   103.96 .. 167.64     every run different
    //
    // nsg 1/2/4 are three DIFFERENT reduction orders that agree to ~5e-6 relative,
    // which is the reassociation you expect from re-splitting a 2816-term f32 sum.
    // nsg=8 ranges over tens of percent and does not reproduce -- five orders of
    // magnitude further than reassociation can account for. That is not a rounding
    // difference, so the 8-subgroup reduce is incorrect, and the whole-model
    // symptom (greedy decode returning different completions for identical
    // requests) is only how it became visible.
    //
    // Clamping the tail FETCHES does not fix it -- the arm that produced the
    // nsg=8 numbers above already had them clamped -- but the PADDED GRID is the
    // discriminator. With the fused kernel confirmed firing (GGML_OPENCL_FUSE_DEBUG):
    //
    //     gemma-4-12B-Q4_K_M   K=3840 M=15360  M % 128 == 0    deterministic at 8
    //     gemma-4-E4B-Q4_K_M   K=2560 M=10240  M % 128 == 0    deterministic at 8
    //     gemma-4-26B-A4B      K=2816 M=2112   M % 128 == 64   WRONG at 8
    //
    // So cap only when the x-grid is padded. That is not free to decide either
    // way -- capping everywhere costs real throughput on the shapes where 8 is
    // correct, and keeping 8 everywhere is wrong on the shapes where it is not
    // (X2-90 tg64, matched pairs, 2 passes):
    //
    //     26B  nsg=8  26.86 / 21.33     nsg=4  26.96 / 26.96   <- cap is FREE, and
    //     E4B  nsg=8  31.46 / 31.01     nsg=4  28.88 / 29.53      steadies the 26B
    //
    // The 26B's own nsg=8 arm swings 26.86 -> 21.33 between passes; the broken
    // reduce is erratic in time as well as in value, so the cap costs that model
    // nothing and removes a 20% throughput swing. E4B pays 6.3% for a cap it does
    // not need, which is what the gate buys back.
    //
    // 🔴 The discriminator is NOT fully isolated -- the 26B also differs in M, in K
    // and in workgroup count (17 vs 120) -- so `M % 128` is the *observed* broken
    // class, not a proven mechanism, and the mechanism (why 8 subgroups) is still
    // unexplained here as it is for the q4_0 twin. Any padded shape is capped
    // automatically; an UNPADDED shape that ever shows drift means this gate is
    // too narrow and the cap should go unconditional. Check with examples/nodehash,
    // not with test-backend-ops, which has no fused gate+up+GLU case and reads
    // 989 OK / 0 FAIL on both widths.
    //
    // 4 matches the base decode GEMV's N_SIMDGROUP and is always reproducible.
    // The maxwg query stays as a further floor for any driver reporting < 512 --
    // it cannot be the cap itself, because the Adreno per-kernel WG query
    // over-reports here (it returns 1024, which is how 8 survived).
    // 2026-08-10: LONG-K FFNs additionally drop to nsg=1. Everything above is unchanged;
    // this only adds a class that no previously-tuned model falls into.
    //
    // The 8 was fitted on gemma-shaped FFNs (K 2048-3840) and is badly wrong on a long-K
    // one. Meta's Muse-Glimmer-30B (K=6656, M=19968) spends 65.6% of decode in this kernel
    // and runs it at 52.5 GB/s while the q6_K down-projection beside it reaches 103.7 GB/s
    // on the same device and run. The gap is the cross-subgroup reduce, not the fusion:
    // disabling fusion entirely (6.36) lands on the same number as keeping it at nsg=1
    // (6.43), so the fusion is kept and only the K-split changes.
    //
    // Replicated, two passes in reversed order, tg64:
    //
    //     model             K/M          dev   nsg8    nsg4    nsg2    nsg1
    //     gemma-3n-E4B     2048/16384    840   best    -       -15%    -
    //     gemma-3-4b       2560/10240    840   base    -       +6.9%   -
    //     gemma-4-E4B      2560/10240    X2   32.01   29.47   32.42   27.31
    //     gemma-4-12B      3840/15360    X2   15.07   15.19   15.16   14.05
    //     gemma-4-26B      2816/2112 (padded) X2  broken  base  -6..-20%  -
    //     Muse-Glimmer-30B 6656/19968    X2    4.56    5.95    5.91    6.43
    //
    // 🔴 There is NO safe universal value. A flat nsg=2 looked non-negative on the first
    // three X2 rows and then regressed gemma-3n-E4B by 15% on the 840 and the padded 26B by
    // 6-20% on X2. The curves are not monotone in nsg and their SHAPE differs per model --
    // gemma-4-E4B genuinely dips at 4 and peaks at 2 (replicated, passes agree to 0.5-1.1%).
    // So this gate deliberately changes NOTHING for any shape that was already tuned; it
    // only rescues the long-K class, where the single member we have loses 41% to the
    // default. K >= 4096 has margin on both sides (nearest points: 3840 and 6656).
    //
    // ⚠️ nsg=1 here is a ONE-MODEL extrapolation -- it is the best point on Muse's curve
    // (monotone there) and no other model is in the class, so it costs nothing measured.
    // A second long-K model should be swept before trusting it as a general rule.
    // GGML_OPENCL_GLU_NSG_Q4K overrides for A/B.
    //
    // 2026-12-08: the long-K class starts at K = 6144, not 4096. K = 4096 is NOT in it:
    // there nsg=1 is the worst point on both devices measured (tg128, 2 passes):
    //
    //     model                    K/M          dev    nsg1         nsg2         nsg4          nsg8
    //     Qwen3-8B Q4_K_M          4096/12288   X1E    6.69/6.85    9.39/9.92    11.03/12.10   11.10/12.08
    //     Qwen3.5-9B UD-Q4_K_XL    4096/12288   X1E    7.14/7.54    8.82/9.38     9.66/10.26    9.64/10.24
    //     Qwen3.5-9B UD-Q4_K_XL    4096/12288   X2     18.11/18.11  19.30/19.27  19.05/19.11   19.26/19.29
    //
    // On the X1-85 this one kernel made x2ue decode Qwen3-8B at 0.67x of upstream.
    // Muse-Glimmer-30B (K = 6656) stays in the class.
    //
    // 🔴 Not on X2E. There, nsg > 1 at M % 128 == 0 is the class ggml_opencl_can_fuse
    // declines as WRONG (Falcon-H1, K < 4096 gate). Moving K = 4096 out of the nsg=1
    // class would fuse it at nsg=8 on exactly that generation, so X2E keeps 4096
    // (its K = 4096 cost is 6%, not 40%).
    const int long_k = backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E ? 4096 : 6144;
    size_t maxwg = backend_ctx->get_kernel_workgroup_size(kernel);
    size_t nsg_y = (K >= long_k) ? 1 : ((M % 128 != 0) ? 4 : 8);
    // Adreno 850: 2 subgroups beat 8 for the M % 128 == 0 class (gemma-4-E4B K=2560
    // M=10240: tg +1.4..1.8%, greedy output unchanged).
    if (backend_ctx->adreno_850 && nsg_y == 8) { nsg_y = 2; }
    // X2E below the long-K class: the subgroup count (= waves per workgroup) with the fastest
    // estimate over the CEIL_DIV(M/2,64) workgroups, the smallest on a tie; the workgroup count
    // does not change, its work shrinks with more subgroups. GGML_OPENCL_Q4K_GLU_NSG overrides.
    if (backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E && K < long_k) {
        const size_t cap = nsg_y;
        const int n_wg = CEIL_DIV(M / 2, 64);
        float best_t = 0.0f;
        for (int s : {1, 2, 4, 8}) {
            if ((size_t) s > cap) {
                break;
            }
            const float t = ggml_cl_gemv_rounds(backend_ctx, n_wg, s) / s;
            if (s == 1 || t < best_t * 0.999f) {
                nsg_y  = s;
                best_t = t;
            }
        }
    }
    if (const char * e = getenv("GGML_OPENCL_Q4K_GLU_NSG")) {
        nsg_y = (size_t) MAX(1, MIN(8, atoi(e)));
    }
    while (nsg_y > 1 && 64 * nsg_y > maxwg) { nsg_y >>= 1; }
    static const int glu_nsg_q4k_force = []{
        const char * e = std::getenv("GGML_OPENCL_GLU_NSG_Q4K");
        return (e && e[0]) ? atoi(e) : 0;
    }();
    if (glu_nsg_q4k_force > 0 && (size_t)(64 * glu_nsg_q4k_force) <= maxwg) {
        nsg_y = (size_t) glu_nsg_q4k_force;
    }
    size_t local_work_size[3]  = { 64, nsg_y, 1 };
    size_t global_work_size[3] = { (size_t)CEIL_DIV(M / 2, 64) * 64, nsg_y, 1 };

    if (getenv("GGML_OPENCL_FUSE_DEBUG")) {
        static int dbg = 0;
        if (dbg < 3) { fprintf(stderr, "[FUSE_MM_GLU] fired #%d K=%d M=%d glu_op=%d nsg=%zu maxwg=%zu\n", ++dbg, K, M, glu_op, nsg_y, maxwg); fflush(stderr); }
    }

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

    CL_CHECK(clReleaseMemObject(qg_img));
    CL_CHECK(clReleaseMemObject(qu_img));
    CL_CHECK(clReleaseMemObject(b_img));
    CL_CHECK(clReleaseMemObject(b_sub_buf));
}
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

// The MoE matmul kernels write nothing for a -1 (skipped) expert id, so zero those dst
// rows first. dst is [ne0, n_expert_used, n_tokens], one row per (slot, token) of ids.
// A GLU output of two zero rows is zero, so the fused GEMV+GLU paths use it as well.
// Ids read straight out of ARGSORT / TOP_K are expert indices and never -1; skipping the
// launch there keeps one dispatch per MUL_MAT_ID off the decode path.
void ggml_cl_moe_zero_skipped_rows(ggml_backend_opencl_context * backend_ctx, const ggml_tensor * ids, const ggml_tensor * dst) {
    const ggml_tensor * root = ids;
    while ((root->op == GGML_OP_VIEW || root->op == GGML_OP_RESHAPE || root->op == GGML_OP_PERMUTE ||
            root->op == GGML_OP_TRANSPOSE) && root->src[0] != nullptr) {
        root = root->src[0];
    }
    if (root->op == GGML_OP_ARGSORT || root->op == GGML_OP_TOP_K) {
        return;
    }

    ggml_tensor_extra_cl * extra_ids = (ggml_tensor_extra_cl *)ids->extra;
    ggml_tensor_extra_cl * extrad    = (ggml_tensor_extra_cl *)dst->extra;

    const cl_ulong offset_ids = extra_ids->offset + ids->view_offs;
    const cl_ulong offsetd    = extrad->offset + dst->view_offs;
    const cl_ulong nb_ids1    = ids->nb[1];
    const cl_ulong nb1        = dst->nb[1];
    const cl_ulong nb2        = dst->nb[2];
    const int      ne0        = (int)dst->ne[0];

    cl_kernel kernel_zero = backend_ctx->mul_mat_id.kernel_moe_zero_dst;
    CL_CHECK(clSetKernelArg(kernel_zero, 0, sizeof(cl_mem),   &extra_ids->data_device));
    CL_CHECK(clSetKernelArg(kernel_zero, 1, sizeof(cl_ulong), &offset_ids));
    CL_CHECK(clSetKernelArg(kernel_zero, 2, sizeof(cl_ulong), &nb_ids1));
    CL_CHECK(clSetKernelArg(kernel_zero, 3, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel_zero, 4, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel_zero, 5, sizeof(cl_ulong), &nb1));
    CL_CHECK(clSetKernelArg(kernel_zero, 6, sizeof(cl_ulong), &nb2));
    CL_CHECK(clSetKernelArg(kernel_zero, 7, sizeof(int),      &ne0));

    size_t zero_local[3]  = {1, 1, 64};
    size_t zero_global[3] = {(size_t) ids->ne[0], (size_t) ids->ne[1], 64};
    backend_ctx->enqueue_ndrange_kernel(kernel_zero, 3, zero_global, zero_local, (ggml_tensor *)dst);
}
