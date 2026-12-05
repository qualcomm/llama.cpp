#include "../cl-common.h"
#include "../ops.h"

void ggml_cl_load_kernels_gated_delta_net(ggml_backend_opencl_context * backend_ctx) {
    cl_int err;
    const std::string & compile_opts = backend_ctx->kernel_compile_opts;

    // gated_delta_net: one kernel per (S_V, KDA, tgpp) triple.
    {
    #ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gated_delta_net.cl.h"
        };
    #else
        const std::string kernel_src = read_file("gated_delta_net.cl");
    #endif

        const int gdn_sizes[4] = { 16, 32, 64, 128 };
        const int sg_size = backend_ctx->gpu_family == GPU_FAMILY::ADRENO ? 64 : backend_ctx->gpu_family == GPU_FAMILY::INTEL ? 32 : -1;
        if (sg_size < 0) {
            GGML_LOG_ERROR("Unsupported GPU Family: only Adreno and Intel are supported.\n");
            exit(1);
        }

        for (int si = 0; si < 4; si++) {
            const int S_V = gdn_sizes[si];

            for (int kda = 0; kda < 2; kda++) {
                for (int tgpp = 0; tgpp < 2; tgpp++) {
                    const bool narrow_shard = backend_ctx->gdn_narrow_shard();
                    const int cpl = ggml_opencl_gdn_cols_per_lane_group(tgpp, narrow_shard);
                    const int spw  = (tgpp == 0) ? 1 : 1;

                    // Shared with the dispatcher in ggml_cl_gated_delta_net -- the two
                    // used to hand-copy this heuristic and had to be kept in sync by
                    // comment. It depends on cpl (COLS_PER_WG has to divide S_V), so it
                    // belongs inside the tgpp loop, not outside it.
                    const int lanes_per_column =
                        ggml_opencl_gdn_lanes_per_column(S_V, sg_size, cpl, tgpp, narrow_shard);

                    GGML_ASSERT(lanes_per_column >= 1);
                    GGML_ASSERT(((lanes_per_column & (lanes_per_column - 1)) == 0));
                    GGML_ASSERT((S_V % lanes_per_column) == 0);
                    GGML_ASSERT((sg_size % lanes_per_column) == 0);

                    // The XOR-butterfly shuffle path is correct for the full-wave case
                    // too -- it simply runs one more step. Gating it on
                    // lanes_per_column < sg_size sent LANES_PER_COLUMN == SUBGROUP_SIZE
                    // to the __local + barrier fallback, which is the one configuration
                    // where the reduce is entirely intra-wave and needs no memory at
                    // all. Vulkan's sibling shader takes a full subgroupAdd there for
                    // the same reason.
                    const int use_qcom_shuffle =
                        (lanes_per_column != 1 && backend_ctx->has_qcom_subgroup_shuffle) ? 1 : 0;

                    std::string opts = compile_opts;
                    opts += " -DS_V=" + std::to_string(S_V);
                    opts += " -DKDA=" + std::to_string(kda);
                    opts += " -DSUBGROUP_SIZE=" + std::to_string(sg_size);
                    opts += " -DLANES_PER_COLUMN=" + std::to_string(lanes_per_column);
                    opts += " -DCOLS_PER_LANE_GROUP=" + std::to_string(cpl);
                    opts += " -DUSE_QCOM_SUBGROUP_SHUFFLE=" + std::to_string(use_qcom_shuffle);
                    // Metal's contiguous intra-lane row mapping (float2/float4-able).
                    // Independent of LANES_PER_COLUMN, so the lane-width sweep that
                    // closed that knob says nothing about this one. Changes the
                    // reduction's summation order -> needs its own TBO pass.
                    opts += ggml_cl_env_flag("GGML_OPENCL_GDN_LANE_CONTIG")
                          ? " -DGDN_LANE_CONTIG=1" : "";

                    // Since spw=1 is found to be optimal, SUBGROUPS_PER_WG > 1 code in
                    // the kernel is removed. If you want to experiment with spw > 1,
                    // Please remember to implement code to handle it.
                    opts += " -DSUBGROUPS_PER_WG=" + std::to_string(spw);

                    // replay 1: the pending tokens of the previous ubatch run first (ggml_gated_delta_net_ext)
                    for (int replay = 0; replay < 2; replay++) {
                        const std::string opts_rep = opts + " -DREPLAY=" + std::to_string(replay);
                        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), opts_rep);

                        CL_CHECK((backend_ctx->gated_delta_net.kernel_gated_delta_net_f32[si][kda][tgpp][replay] =
                                    clCreateKernel(prog, "kernel_gated_delta_net", &err), err));
                        CL_CHECK(clReleaseProgram(prog));
                    }
                }
            }
        }
        GGML_LOG_CONT(".");
    }

    // gated_delta_net chunkwise prefill (S_V=128, scalar gate). Adreno only: the
    // kernels are written for the 64-wide wave (lane = token of a 64-token chunk).
    if (backend_ctx->gpu_family == GPU_FAMILY::ADRENO) {
    #ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gated_delta_net_chunk.cl.h"
        };
    #else
        const std::string kernel_src = read_file("gated_delta_net_chunk.cl");
    #endif
        // Default on for the X2 class (X2-90, Adreno 840: Qwen3.5-35B prefill +3.3..4.3%, perplexity
        // in band, GATED_DELTA_NET suite clean on both) minus the E17 compiler: the Adreno 850 builds
        // and passes these kernels but runs them at half the recurrent kernel's speed (32 heads x 1024
        // tokens 15.4 ms against 7.6 ms), so it is subtracted from the level as the dense dp4a GEMMs
        // are. Other gens are unmeasured and opt in.
        backend_ctx->gdn_chunk = (backend_ctx->adreno_x2_class() && !adreno_art_compiler_quirks(backend_ctx))
            ? !ggml_cl_env_flag_zero("GGML_OPENCL_GDN_CHUNK")
            :  ggml_cl_env_flag("GGML_OPENCL_GDN_CHUNK") && !ggml_cl_env_flag_zero("GGML_OPENCL_GDN_CHUNK");
        if (const char * e = getenv("GGML_OPENCL_GDN_CHUNK_NCOL")) {
            const int n = atoi(e);
            if (n == 4 || n == 8 || n == 16) {
                backend_ctx->gdn_chunk_ncol = n;
            }
        }
        std::string opts = compile_opts;
        opts += " -DS_V=128 -DNCOL=" + std::to_string(backend_ctx->gdn_chunk_ncol);
        // Not fatal: a compiler that rejects these kernels only loses the chunked path.
        cl_program prog = build_program_from_source_ex(backend_ctx->context, backend_ctx->device,
                                                       kernel_src.c_str(), opts, /*fatal=*/false, "gated_delta_net_chunk");
        if (prog != nullptr) {
            CL_CHECK((backend_ctx->glu.kernel_gdn_chunk_prep = clCreateKernel(prog, "kernel_gdn_chunk_prep", &err), err));
            CL_CHECK((backend_ctx->glu.kernel_gdn_chunk_scan = clCreateKernel(prog, "kernel_gdn_chunk_scan", &err), err));
            CL_CHECK(clReleaseProgram(prog));
        } else {
            GGML_LOG_WARN("ggml_opencl: gated_delta_net_chunk did not build; the chunked prefill path is off\n");
        }
        GGML_LOG_CONT(".");
    }
}

void ggml_cl_gated_delta_net(ggml_backend_t backend, ggml_tensor * dst) {
    ggml_cl_gated_delta_net_impl(backend, dst, nullptr);
}
