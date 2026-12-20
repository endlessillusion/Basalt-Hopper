// include/basalt/kernels/wgmma_gemm.hpp - the Hopper (sm_90a) warpgroup-MMA path of the W8A8 FP8 product: the same
// operands and outputs as the entry points in fp8_gemm.hpp (row-scaled E4M3 activations times row-scaled E4M3
// weights), computed with wgmma.mma_async m64nNk32 e4m3 on a warpgroup of four warps instead of the Blackwell TMA
// schedule (sm_120+) or the per-warp mma.sync kernel (sm_89).  The dequantized 4-bit expert packs take the bf16 k16
// forms of the same primitives (wgmma.hpp) through the window products' kernels.
#pragma once

#include "basalt/kernels/fp8_gemm.hpp"

#include <cstdint>

namespace basalt::kernels {

/// y = the product of `g`, BF16 [tokens][rows], on the warpgroup MMA path.  sm_90+ builds; the other architectures
/// reach these entry points only through the refusal in wgmma_gemm.cu.
void wgmma_fp8_a8_gemm_bf16(const Fp8A8Gemm& g, std::uint16_t* y, void* stream);
/// y = the product of `g`, FP32 [tokens][rows], on the warpgroup MMA path.
void wgmma_fp8_a8_gemm_f32(const Fp8A8Gemm& g, float* y, void* stream);

}  // namespace basalt::kernels