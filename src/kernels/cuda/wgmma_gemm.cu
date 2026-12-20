// src/kernels/cuda/wgmma_gemm.cu - see include/basalt/kernels/wgmma_gemm.hpp.
//
// The Hopper path of the W8A8 FP8 product (the warpgroup instructions are Hopper-exclusive: ptxas rejects them
// for sm_100 and up): one warpgroup (four warps, 128 threads) per block computes a 64-token x N
// -row tile (N 64, 128 or 256 from the row count) with wgmma.mma_async m64nNk32 e4m3, a fifth warp's thread issuing
// the tiles' TMA loads.  A k32 step stages 64 activation rows and N weight rows as two 16-byte k-chunks each in the
// descriptor's canonical K-major, no-swizzle layout (chunk-major: the chunk at s * 16 * rows, then the rows' 16 bytes
// each), through two shared-memory stages and one full/empty mbarrier pair per stage; the producer refills a stage
// once the warpgroup's wgmma on it has waited out, so the copies of the steps behind run beside the MMAs.  The
// accumulators are the fragment of wgmma.hpp: row = 16 * warp + lane/4 + 8*v1 (a token), col = 8*j + 2*(lane%4) +
// v0 (a weight row); the epilogue multiplies each by its token scale and row scale once, so a row's bits do not
// depend on the tile it falls in, and stores them straight out (the BF16 store's four lanes of a row write eight
// bytes beside their neighbours - staging through shared memory for wider stores is a follow-up).
//
// Grid: x the token tiles (the wgmma's m64), y the row tiles.  k a multiple of 128, rows a multiple of 64, every
// pointer 16-byte aligned (the contract fp8_gemm.hpp states); graph capture safe (the tensor maps are kernel
// arguments).  One wgmma per step waits it out before the next is issued: the copy/compute overlap is the stages',
// not several MMAs in flight - a deeper ring is a follow-up once the shapes are measured.
#include "basalt/kernels/wgmma_gemm.hpp"

#include "basalt/core/cuda_cc.hpp"
#include "basalt/kernels/fp8_tma/common.cuh"
#include "basalt/kernels/fp8_tma/fp8_gemm.cuh"
#include "basalt/kernels/wgmma.hpp"
#include "basalt/log.hpp"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdlib>
#include <cstring>

namespace basalt::kernels {

#if BASALT_CUDA_CC == 90
namespace {

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* fp = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(fp);
    }();
    return f;
}

// A 2D E4M3 tensor map over [rows][k] with a [box_rows][16] box: the no-swizzle K-major chunk slabs the wgmma
// descriptors read.  Rows past `rows` fill as zeros, so a partial tile's weights and activations stage as zeros.
fp8_tma::TmaMap wgmma_tma_map(const std::uint8_t* pointer, int rows, int k, int box_rows) {
    CUtensorMap result{};
    const cuuint64_t dimensions[]{static_cast<cuuint64_t>(k), static_cast<cuuint64_t>(rows)};
    const cuuint64_t strides[]{static_cast<cuuint64_t>(k)};
    const cuuint32_t box[]{16, static_cast<cuuint32_t>(box_rows)};
    const cuuint32_t steps[]{1, 1};
    const EncodeFn f = encode_fn();
    if (f == nullptr || f(&result, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<std::uint8_t*>(pointer), dimensions,
                          strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                          CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        basalt::log::error("basalt", "wgmma fp8 gemm: TMA descriptor for [%d x %d] (box %d x 16) failed", rows, k,
                     box_rows);
        std::abort();
    }
    fp8_tma::TmaMap m;
    std::memcpy(&m, &result, sizeof m);
    return m;
}

struct WgmmaGemmArgs {
    const std::uint8_t* x;
    const float* x_scales;
    const std::uint8_t* w;
    const __nv_bfloat16* w_scales;
    void* y;
    int rows, k, tokens;
};

struct alignas(64) WgmmaDescriptors {
    fp8_tma::TmaMap x_map;
    fp8_tma::TmaMap w_map;
};

template <int N, bool BF16>
__global__ __launch_bounds__(160) void wgmma_fp8_a8_kernel(const __grid_constant__ WgmmaDescriptors desc,
                                                           WgmmaGemmArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1000
    constexpr int kA = 64;              // tokens per block: the wgmma's m64
    constexpr int kStageA = kA * 32;    // bytes: two 16-byte k-chunks of 64 rows
    constexpr int kStageB = N * 32;
    constexpr int kStage = kStageA + kStageB;
    extern __shared__ __align__(128) unsigned char smem[];
    auto* stage_a = smem;
    auto* stage_b = smem + 2 * kStageA;
    auto* full = reinterpret_cast<std::uint64_t*>(smem + 2 * kStage);
    auto* empty = full + 2;
    const int tiles_k = a.k / 32;
    const int token_begin = (int) blockIdx.x * kA, row_begin = (int) blockIdx.y * N;
    const int tid = threadIdx.x;
    if (tid == 0) {
        fp8_tma::cta_mbarrier_init(full + 0, 1);
        fp8_tma::cta_mbarrier_init(full + 1, 1);
        fp8_tma::cta_mbarrier_init(empty + 0, 4);   // the warpgroup's four warps
        fp8_tma::cta_mbarrier_init(empty + 1, 4);
        fp8_tma::cta_mbarrier_fence_init();
    }
    __syncthreads();
    if (tid >= 128) {   // the producer warp: thread 128 issues the tiles
        if (tid == 128) {
            for (int kt = 0; kt < tiles_k; ++kt) {
                const int stage = kt & 1;
                fp8_tma::cta_mbarrier_wait(empty + stage, 1 ^ ((kt >> 1) & 1));
                fp8_tma::cta_mbarrier_arrive_expect_tx(full + stage, kStage);
                fp8_tma::tma_load_2d(stage_a + stage * kStageA, desc.x_map.get(), kt * 32, token_begin, full + stage);
                fp8_tma::tma_load_2d(stage_a + stage * kStageA + kA * 16, desc.x_map.get(), kt * 32 + 16, token_begin,
                                     full + stage);
                fp8_tma::tma_load_2d(stage_b + stage * kStageB, desc.w_map.get(), kt * 32, row_begin, full + stage);
                fp8_tma::tma_load_2d(stage_b + stage * kStageB + N * 16, desc.w_map.get(), kt * 32 + 16, row_begin,
                                     full + stage);
            }
        }
        return;
    }
    const int warp = tid >> 5, lane = tid & 31;
    float acc[N / 2] = {};
    wgmma::fence();
    for (int kt = 0; kt < tiles_k; ++kt) {
        const int stage = kt & 1;
        fp8_tma::cta_mbarrier_wait(full + stage, (kt >> 1) & 1);
        const uint64_t da = wgmma::desc_kmajor(fp8_tma::smem_addr(stage_a + stage * kStageA), kA * 16, 128);
        const uint64_t db = wgmma::desc_kmajor(fp8_tma::smem_addr(stage_b + stage * kStageB), N * 16, 128);
        wgmma::e4m3_k32<N>(acc, da, db, kt == 0 ? 0 : 1);
        wgmma::commit();
        wgmma::wait<0>();
        if (lane == 0) fp8_tma::cta_mbarrier_arrive(empty + stage);
    }
    // The fragment's rows are tokens and its columns weight rows: register r = v0 + 2*v1 + 4*j holds token
    // token_begin + 16*warp + lane/4 + 8*v1 of weight row row_begin + 8*j + 2*(lane%4) + v0.  The two scales multiply
    // once, at the end, so a row's bits do not depend on the tile or the chunk length.
    const int row_base = 16 * warp + (lane >> 2), col_base = 2 * (lane & 3);
    for (int j = 0; j < N / 8; ++j) {
        for (int v1 = 0; v1 < 2; ++v1) {
            const int token = token_begin + row_base + 8 * v1;
            if (token >= a.tokens) continue;
            const float xs = a.x_scales[token];
            for (int v0 = 0; v0 < 2; ++v0) {
                const int wrow = row_begin + 8 * j + col_base + v0;
                if (wrow >= a.rows) continue;
                const float val = acc[4 * j + 2 * v1 + v0] * xs * __bfloat162float(a.w_scales[wrow]);
                if constexpr (BF16)
                    reinterpret_cast<__nv_bfloat16*>(a.y)[(size_t) token * a.rows + wrow] = __float2bfloat16_rn(val);
                else
                    reinterpret_cast<float*>(a.y)[(size_t) token * a.rows + wrow] = val;
            }
        }
    }
#else
    (void) desc;
    (void) a;
#endif
}

template <bool BF16>
void wgmma_fp8_a8_gemm(const Fp8A8Gemm& g, void* y, cudaStream_t stream) {
    const int n = g.rows >= 256 ? 256 : g.rows >= 128 ? 128 : 64;
    // Descriptors are launch-owned values, copied into kernel parameters during Graph capture.
    const WgmmaDescriptors desc{wgmma_tma_map(g.x, g.tokens, g.k, 64), wgmma_tma_map(g.w, g.rows, g.k, n)};
    const WgmmaGemmArgs a{g.x, g.x_scales, g.w, reinterpret_cast<const __nv_bfloat16*>(g.w_scales), y, g.rows, g.k,
                          g.tokens};
    const auto launch = [&]<int NN>() {
        constexpr auto kernel = wgmma_fp8_a8_kernel<NN, BF16>;
        constexpr int bytes = 2 * (64 * 32 + NN * 32) + 32;
        const int dynamic = fp8_tma::prepare_shared<bytes, kernel, true>();
        const dim3 grid((g.tokens + 63) / 64, (g.rows + NN - 1) / NN);
        kernel<<<grid, 160, dynamic, stream>>>(desc, a);
        FP8_TMA_CUDA_CHECK(cudaGetLastError());
    };
    if (n == 256) launch.template operator()<256>();
    else if (n == 128) launch.template operator()<128>();
    else launch.template operator()<64>();
}

}  // namespace

void wgmma_fp8_a8_gemm_bf16(const Fp8A8Gemm& g, std::uint16_t* y, void* stream) {
    wgmma_fp8_a8_gemm<true>(g, reinterpret_cast<void*>(y), (cudaStream_t) stream);
}

void wgmma_fp8_a8_gemm_f32(const Fp8A8Gemm& g, float* y, void* stream) {
    wgmma_fp8_a8_gemm<false>(g, reinterpret_cast<void*>(y), (cudaStream_t) stream);
}

#else

void wgmma_fp8_a8_gemm_bf16(const Fp8A8Gemm& g, std::uint16_t* y, void* stream) {
    (void) g; (void) y; (void) stream;
    basalt::log::error("basalt", "wgmma fp8 gemm is the sm_90 path: sm_120+ runs the TMA schedule, sm_89 the mma.sync kernel");
    std::exit(1);
}

void wgmma_fp8_a8_gemm_f32(const Fp8A8Gemm& g, float* y, void* stream) {
    (void) g; (void) y; (void) stream;
    basalt::log::error("basalt", "wgmma fp8 gemm is the sm_90 path: sm_120+ runs the TMA schedule, sm_89 the mma.sync kernel");
    std::exit(1);
}

#endif

}  // namespace basalt::kernels