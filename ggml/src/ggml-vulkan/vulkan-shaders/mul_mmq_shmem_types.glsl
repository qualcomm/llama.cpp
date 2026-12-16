#if defined(FA_MMQ_MIXED)
// Mixed-K flash attention MMQ: superset cache that fits Q4_0/Q4_1/Q5_0/Q5_1/Q8_0.
// Q4_*/Q5_* only use qs[0..3] and (for Q5_*) qh. Q8_0 uses qs[0..7]. Single-scale
// types (Q4_0/Q5_0/Q8_0) leave dm.y unused.
struct block_a_cache {
    int32_t qs[8];
    uint32_t qh;
    FLOAT_TYPEV2 dm;
};
#define BLOCK_A_CACHE_REGS(N) int32_t cache_a_qs[N][8]; uint32_t cache_a_qh[N]; FLOAT_TYPEV2 cache_a_dm[N];
#elif defined(DATA_A_Q4_0)
#define QUANT_R_MMQ 2
struct block_a_cache {
    uint32_t qs[16/4];
    FLOAT_TYPE dm;
};
#define BLOCK_A_CACHE_REGS(N) uint32_t cache_a_qs[N][16/4]; FLOAT_TYPE cache_a_dm[N];
#elif defined(DATA_A_Q2_0)
#define QUANT_R_MMQ 1
struct block_a_cache {
    int32_t qs[8];
    FLOAT_TYPE dm;
};
#define BLOCK_A_CACHE_REGS(N) int32_t cache_a_qs[N][8]; FLOAT_TYPE cache_a_dm[N];
#elif defined(DATA_A_Q4_1)
#define QUANT_R_MMQ 2
struct block_a_cache {
    uint32_t qs[16/4];
    FLOAT_TYPEV2 dm;
};
#define BLOCK_A_CACHE_REGS(N) uint32_t cache_a_qs[N][16/4]; FLOAT_TYPEV2 cache_a_dm[N];
#elif defined(DATA_A_Q5_0)
#define QUANT_R_MMQ 2
struct block_a_cache {
    uint32_t qs[16/4];
    uint32_t qh;
    FLOAT_TYPE dm;
};
#define BLOCK_A_CACHE_REGS(N) uint32_t cache_a_qs[N][16/4]; uint32_t cache_a_qh[N]; FLOAT_TYPE cache_a_dm[N];
#elif defined(DATA_A_Q5_1)
#define QUANT_R_MMQ 2
struct block_a_cache {
    uint32_t qs[16/4];
    uint32_t qh;
    FLOAT_TYPEV2 dm;
};
#define BLOCK_A_CACHE_REGS(N) uint32_t cache_a_qs[N][16/4]; uint32_t cache_a_qh[N]; FLOAT_TYPEV2 cache_a_dm[N];
#elif defined(DATA_A_Q8_0)
#define QUANT_R_MMQ 1
// AMD likes 4, Intel likes 1 and Nvidia likes 2
// #define BK_STEP 1
struct block_a_cache {
    int32_t qs[32/4];
    FLOAT_TYPE dm;
};
#define BLOCK_A_CACHE_REGS(N) int32_t cache_a_qs[N][32/4]; FLOAT_TYPE cache_a_dm[N];
#elif defined(DATA_A_IQ4_NL)
#define QUANT_R_MMQ 2
struct block_a_cache {
    int32_t qs[8];
    FLOAT_TYPE dm;
};
#define BLOCK_A_CACHE_REGS(N) int32_t cache_a_qs[N][8]; FLOAT_TYPE cache_a_dm[N];
#elif defined(DATA_A_IQ4_XS)
#define QUANT_R_MMQ 2
struct block_a_cache {
    int32_t qs[8];
    FLOAT_TYPE d;
};
#define BLOCK_A_CACHE_REGS(N) int32_t cache_a_qs[N][8]; FLOAT_TYPE cache_a_d[N];
#elif defined(DATA_A_MXFP4)
#define QUANT_R_MMQ 2
struct block_a_cache {
    int32_t qs[8];
    FLOAT_TYPE d;
};
#define BLOCK_A_CACHE_REGS(N) int32_t cache_a_qs[N][8]; FLOAT_TYPE cache_a_d[N];
#elif defined(DATA_A_IQ3_S)
#define QUANT_R_MMQ 2
struct block_a_cache {
    int32_t qs[8];
    FLOAT_TYPE d;
};
#define BLOCK_A_CACHE_REGS(N) int32_t cache_a_qs[N][8]; FLOAT_TYPE cache_a_d[N];
#elif defined(DATA_A_IQ2_S) || defined(DATA_A_IQ2_XS) || defined(DATA_A_IQ1_M)
#define QUANT_R_MMQ 2
struct block_a_cache {
    int32_t qs[8];
    FLOAT_TYPEV2 dm; // one scale per 16 values
};
#define BLOCK_A_CACHE_REGS(N) int32_t cache_a_qs[N][8]; FLOAT_TYPEV2 cache_a_dm[N];
#elif defined(DATA_A_IQ2_XXS) || defined(DATA_A_IQ1_S)
#define QUANT_R_MMQ 2
struct block_a_cache {
    int32_t qs[8];
    FLOAT_TYPE dm;
};
#define BLOCK_A_CACHE_REGS(N) int32_t cache_a_qs[N][8]; FLOAT_TYPE cache_a_dm[N];
#elif defined(DATA_A_Q2_K)
#define QUANT_R_MMQ 4
struct block_a_cache {
    uint32_t qs[2];
    u8vec2 scales;
    FLOAT_TYPEV2 dm;
};
#define BLOCK_A_CACHE_REGS(N) uint32_t cache_a_qs[N][2]; u8vec2 cache_a_scales[N]; FLOAT_TYPEV2 cache_a_dm[N];
#elif defined(DATA_A_Q3_K)
#define QUANT_R_MMQ 2
struct block_a_cache {
    uint32_t qs[4];
    FLOAT_TYPEV2 d_scales;
};
#define BLOCK_A_CACHE_REGS(N) uint32_t cache_a_qs[N][4]; FLOAT_TYPEV2 cache_a_d_scales[N];
#elif defined(DATA_A_Q4_K)
#define QUANT_R_MMQ 2
struct block_a_cache {
    uint32_t qs[4];
    FLOAT_TYPEV2 dm;
};
#define BLOCK_A_CACHE_REGS(N) uint32_t cache_a_qs[N][4]; FLOAT_TYPEV2 cache_a_dm[N];
#elif defined(DATA_A_Q5_K)
#define QUANT_R_MMQ 1
struct block_a_cache {
    int32_t qs[8];
    FLOAT_TYPEV2 dm;
};
#define BLOCK_A_CACHE_REGS(N) int32_t cache_a_qs[N][8]; FLOAT_TYPEV2 cache_a_dm[N];
#elif defined(DATA_A_Q6_K)
#define QUANT_R_MMQ 1
struct block_a_cache {
    int32_t qs[8];
    FLOAT_TYPEV2 d_scales;
};
#define BLOCK_A_CACHE_REGS(N) int32_t cache_a_qs[N][8]; FLOAT_TYPEV2 cache_a_d_scales[N];
#endif

struct block_b_cache
{
    int32_t qs[8];
    FLOAT_TYPEV2 ds;
};
