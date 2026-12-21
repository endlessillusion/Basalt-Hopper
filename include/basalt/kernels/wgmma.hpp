// include/basalt/kernels/wgmma.hpp - the Hopper warpgroup MMA primitives (wgmma.mma_async), device code only.
//
// The warpgroup instructions are Hopper-exclusive: ptxas rejects them for sm_100 and up (Blackwell computes its
// tensor cores through tcgen05 instead), so every form here is guarded to the 900 family and stubs below and above
// it.  A warpgroup is four consecutive warps (128 threads) issuing one wgmma.mma_async together: the 64-row A operand and
// the N-column B operand are read from shared memory through matrix descriptors, and the accumulator lives in the
// warpgroup's registers.  The FP8 form (e4m3, k32) takes no transpose immediates - A is K-major (tokens x k, k
// contiguous) and B is K-major (rows x k) through their descriptors; the bf16 form (k16) carries the transpose
// immediates, fixed at 0, 0 here (K-major), the layout the dequantizing expert kernels stage.
//
// Shared-memory layout (the descriptor's canonical K-major, no-swizzle form): an operand of M rows with 16-byte
// k-chunks per row is stored chunk-major - chunk s at s * 16 * M, then the M rows' 16 bytes each - so the descriptor's
// leading byte offset is 16 * M and its stride byte offset is 128 (eight rows of one core matrix).  The staging that
// fills it (TMA boxes of 16 bytes x M rows) writes each chunk slab contiguously.
//
// Accumulator fragment (m64nN, f32): N/2 registers per thread; register r = v0 + 2*v1 + 4*j holds
//   row = 16 * warp + (lane >> 2) + 8 * v1,   col = 8 * j + 2 * (lane & 3) + v0,
// the m16n8 fragment layout of mma.sync tiled over the warpgroup's four warps.
//
// The e4m3 k32 forms are the W8A8 FP8 product's Hopper path (wgmma_gemm.cu).  The bf16 k16 forms take the
// dequantized operands of the 4-bit expert packs: the window products' verify pass batches a window of candidate
// tokens (M = 4..16 rows) as the wgmma's N side and the weight rows the M side, which is where the warpgroup
// instruction earns its width over the per-warp mma.sync path.  The f16 k16 forms are the prompt attention's
// (qsa_prompt_union_hopper.cuh): the SS pair (n32, n64) is q.k with both operands K-major, and the RS form
// (n256, transposed B) is p.v with p in the warpgroup's registers and V N-major through its descriptor.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels::wgmma {

/// Orders the warpgroup's register accesses around the asynchronous MMA: before the first wgmma of a chain whose
/// accumulators generic code touched, and after a wait before generic code reads them.
__device__ __forceinline__ void fence() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1000
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
}

/// Commits the warpgroup's issued MMAs as one group.
__device__ __forceinline__ void commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1000
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#endif
}

/// Waits until at most `N` wgmma groups are in flight.
template <int N>
__device__ __forceinline__ void wait() {
    static_assert(N >= 0 && N <= 7, "wgmma.wait_group: N must be in [0, 7]");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1000
    asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
#endif
}

/// A K-major, no-swizzle shared-memory matrix descriptor: `lbo` and `sbo` in bytes (encoded >> 4), `start` the
/// operand's shared address.  Layout type 0, base offset 0.
__device__ __forceinline__ uint64_t desc_kmajor(uint32_t start, uint32_t lbo, uint32_t sbo) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1000
    return (uint64_t) (start >> 4) | ((uint64_t) (lbo >> 4) << 16) | ((uint64_t) (sbo >> 4) << 32);
#else
    (void) start; (void) lbo; (void) sbo;
    return 0;
#endif
}

namespace detail {

/// m64n64k32 e4m3 x e4m3 into f32: K-major descriptors, no transpose immediates (the FP8 form has none), scale-d through the predicate.
__device__ __forceinline__ void e4m3_k32_n64(float (&acc)[32], uint64_t a_desc, uint64_t b_desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1000
    asm volatile(
                "{\n"
                                ".reg .pred p;\n"
                                "setp.ne.b32 p, %34, 0;\n"
                                "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
                                "{ %0, %1, %2, %3, %4, %5, %6, %7,\n"
                                " %8, %9, %10, %11, %12, %13, %14, %15,\n"
                                " %16, %17, %18, %19, %20, %21, %22, %23,\n"
                                " %24, %25, %26, %27, %28, %29, %30, %31}, \n"
                                "%32, %33, p, 1, 1;\n"
                                "}"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31])
        : "l"(a_desc), "l"(b_desc), "r"(scale_d));
#else
    (void) acc; (void) a_desc; (void) b_desc; (void) scale_d;
#endif
}


/// m64n128k32 e4m3 x e4m3 into f32: K-major descriptors, no transpose immediates (the FP8 form has none), scale-d through the predicate.
__device__ __forceinline__ void e4m3_k32_n128(float (&acc)[64], uint64_t a_desc, uint64_t b_desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1000
    asm volatile(
                "{\n"
                                ".reg .pred p;\n"
                                "setp.ne.b32 p, %66, 0;\n"
                                "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
                                "{ %0, %1, %2, %3, %4, %5, %6, %7,\n"
                                " %8, %9, %10, %11, %12, %13, %14, %15,\n"
                                " %16, %17, %18, %19, %20, %21, %22, %23,\n"
                                " %24, %25, %26, %27, %28, %29, %30, %31,\n"
                                " %32, %33, %34, %35, %36, %37, %38, %39,\n"
                                " %40, %41, %42, %43, %44, %45, %46, %47,\n"
                                " %48, %49, %50, %51, %52, %53, %54, %55,\n"
                                " %56, %57, %58, %59, %60, %61, %62, %63}, \n"
                                "%64, %65, p, 1, 1;\n"
                                "}"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63])
        : "l"(a_desc), "l"(b_desc), "r"(scale_d));
#else
    (void) acc; (void) a_desc; (void) b_desc; (void) scale_d;
#endif
}


/// m64n256k32 e4m3 x e4m3 into f32: K-major descriptors, no transpose immediates (the FP8 form has none), scale-d through the predicate.
__device__ __forceinline__ void e4m3_k32_n256(float (&acc)[128], uint64_t a_desc, uint64_t b_desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1000
    asm volatile(
                "{\n"
                                ".reg .pred p;\n"
                                "setp.ne.b32 p, %130, 0;\n"
                                "wgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3 "
                                "{ %0, %1, %2, %3, %4, %5, %6, %7,\n"
                                " %8, %9, %10, %11, %12, %13, %14, %15,\n"
                                " %16, %17, %18, %19, %20, %21, %22, %23,\n"
                                " %24, %25, %26, %27, %28, %29, %30, %31,\n"
                                " %32, %33, %34, %35, %36, %37, %38, %39,\n"
                                " %40, %41, %42, %43, %44, %45, %46, %47,\n"
                                " %48, %49, %50, %51, %52, %53, %54, %55,\n"
                                " %56, %57, %58, %59, %60, %61, %62, %63,\n"
                                " %64, %65, %66, %67, %68, %69, %70, %71,\n"
                                " %72, %73, %74, %75, %76, %77, %78, %79,\n"
                                " %80, %81, %82, %83, %84, %85, %86, %87,\n"
                                " %88, %89, %90, %91, %92, %93, %94, %95,\n"
                                " %96, %97, %98, %99, %100, %101, %102, %103,\n"
                                " %104, %105, %106, %107, %108, %109, %110, %111,\n"
                                " %112, %113, %114, %115, %116, %117, %118, %119,\n"
                                " %120, %121, %122, %123, %124, %125, %126, %127}, \n"
                                "%128, %129, p, 1, 1;\n"
                                "}"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]), "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]), "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]), "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]), "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]), "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]), "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]), "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]), "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127])
        : "l"(a_desc), "l"(b_desc), "r"(scale_d));
#else
    (void) acc; (void) a_desc; (void) b_desc; (void) scale_d;
#endif
}


/// m64n16k16 bf16 x bf16 into f32: K-major descriptors, transpose 0, 0, scale-d through the predicate.
__device__ __forceinline__ void bf16_k16_n16(float (&acc)[8], uint64_t a_desc, uint64_t b_desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1000
    asm volatile(
                "{\n"
                                ".reg .pred p;\n"
                                "setp.ne.b32 p, %10, 0;\n"
                                "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
                                "{ %0, %1, %2, %3, %4, %5, %6, %7}, \n"
                                "%8, %9, p, 1, 1, 0, 0;\n"
                                "}"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7])
        : "l"(a_desc), "l"(b_desc), "r"(scale_d));
#else
    (void) acc; (void) a_desc; (void) b_desc; (void) scale_d;
#endif
}


/// m64n64k16 bf16 x bf16 into f32: K-major descriptors, transpose 0, 0, scale-d through the predicate.
__device__ __forceinline__ void bf16_k16_n64(float (&acc)[32], uint64_t a_desc, uint64_t b_desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1000
    asm volatile(
                "{\n"
                                ".reg .pred p;\n"
                                "setp.ne.b32 p, %34, 0;\n"
                                "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
                                "{ %0, %1, %2, %3, %4, %5, %6, %7,\n"
                                " %8, %9, %10, %11, %12, %13, %14, %15,\n"
                                " %16, %17, %18, %19, %20, %21, %22, %23,\n"
                                " %24, %25, %26, %27, %28, %29, %30, %31}, \n"
                                "%32, %33, p, 1, 1, 0, 0;\n"
                                "}"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31])
        : "l"(a_desc), "l"(b_desc), "r"(scale_d));
#else
    (void) acc; (void) a_desc; (void) b_desc; (void) scale_d;
#endif
}


/// m64n128k16 bf16 x bf16 into f32: K-major descriptors, transpose 0, 0, scale-d through the predicate.
__device__ __forceinline__ void bf16_k16_n128(float (&acc)[64], uint64_t a_desc, uint64_t b_desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1000
    asm volatile(
                "{\n"
                                ".reg .pred p;\n"
                                "setp.ne.b32 p, %66, 0;\n"
                                "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
                                "{ %0, %1, %2, %3, %4, %5, %6, %7,\n"
                                " %8, %9, %10, %11, %12, %13, %14, %15,\n"
                                " %16, %17, %18, %19, %20, %21, %22, %23,\n"
                                " %24, %25, %26, %27, %28, %29, %30, %31,\n"
                                " %32, %33, %34, %35, %36, %37, %38, %39,\n"
                                " %40, %41, %42, %43, %44, %45, %46, %47,\n"
                                " %48, %49, %50, %51, %52, %53, %54, %55,\n"
                                " %56, %57, %58, %59, %60, %61, %62, %63}, \n"
                                "%64, %65, p, 1, 1, 0, 0;\n"
                                "}"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63])
        : "l"(a_desc), "l"(b_desc), "r"(scale_d));
#else
    (void) acc; (void) a_desc; (void) b_desc; (void) scale_d;
#endif
}


/// m64n256k16 bf16 x bf16 into f32: K-major descriptors, transpose 0, 0, scale-d through the predicate.
__device__ __forceinline__ void bf16_k16_n256(float (&acc)[128], uint64_t a_desc, uint64_t b_desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1000
    asm volatile(
                "{\n"
                                ".reg .pred p;\n"
                                "setp.ne.b32 p, %130, 0;\n"
                                "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
                                "{ %0, %1, %2, %3, %4, %5, %6, %7,\n"
                                " %8, %9, %10, %11, %12, %13, %14, %15,\n"
                                " %16, %17, %18, %19, %20, %21, %22, %23,\n"
                                " %24, %25, %26, %27, %28, %29, %30, %31,\n"
                                " %32, %33, %34, %35, %36, %37, %38, %39,\n"
                                " %40, %41, %42, %43, %44, %45, %46, %47,\n"
                                " %48, %49, %50, %51, %52, %53, %54, %55,\n"
                                " %56, %57, %58, %59, %60, %61, %62, %63,\n"
                                " %64, %65, %66, %67, %68, %69, %70, %71,\n"
                                " %72, %73, %74, %75, %76, %77, %78, %79,\n"
                                " %80, %81, %82, %83, %84, %85, %86, %87,\n"
                                " %88, %89, %90, %91, %92, %93, %94, %95,\n"
                                " %96, %97, %98, %99, %100, %101, %102, %103,\n"
                                " %104, %105, %106, %107, %108, %109, %110, %111,\n"
                                " %112, %113, %114, %115, %116, %117, %118, %119,\n"
                                " %120, %121, %122, %123, %124, %125, %126, %127}, \n"
                                "%128, %129, p, 1, 1, 0, 0;\n"
                                "}"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]), "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]), "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]), "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]), "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]), "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]), "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]), "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]), "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127])
        : "l"(a_desc), "l"(b_desc), "r"(scale_d));
#else
    (void) acc; (void) a_desc; (void) b_desc; (void) scale_d;
#endif
}

}  // namespace detail

/// m64nNk32 e4m3 x e4m3 into f32 accumulators: `acc` the N/2-register fragment, the two K-major descriptors, and
/// `scale_d` (0: the product replaces the accumulators, 1: it accumulates into them).
template <int N>
__device__ __forceinline__ void e4m3_k32(float (&acc)[N / 2], uint64_t a_desc, uint64_t b_desc, int scale_d) {
    static_assert(N == 64 || N == 128 || N == 256, "wgmma: the e4m3 k32 shapes the engine uses");
    if constexpr (N == 64) detail::e4m3_k32_n64(acc, a_desc, b_desc, scale_d);
    else if constexpr (N == 128) detail::e4m3_k32_n128(acc, a_desc, b_desc, scale_d);
    else detail::e4m3_k32_n256(acc, a_desc, b_desc, scale_d);
}

/// m64nNk16 bf16 x bf16 into f32 accumulators, K-major descriptors, transpose 0, 0: the dequantized expert packs'
/// shapes.
template <int N>
__device__ __forceinline__ void bf16_k16(float (&acc)[N / 2], uint64_t a_desc, uint64_t b_desc, int scale_d) {
    static_assert(N == 16 || N == 64 || N == 128 || N == 256, "wgmma: the bf16 k16 shapes the engine uses");
    if constexpr (N == 16) detail::bf16_k16_n16(acc, a_desc, b_desc, scale_d);
    else if constexpr (N == 64) detail::bf16_k16_n64(acc, a_desc, b_desc, scale_d);
    else if constexpr (N == 128) detail::bf16_k16_n128(acc, a_desc, b_desc, scale_d);
    else detail::bf16_k16_n256(acc, a_desc, b_desc, scale_d);
}

namespace detail {

/// m64n32k16 f16 x f16 into f32: both operands from shared, K-major descriptors, transpose 0, 0.
__device__ __forceinline__ void f16_k16_ss_n32(float (&acc)[16], uint64_t a_desc, uint64_t b_desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1000
    asm volatile(
                "{\n"
                                ".reg .pred p;\n"
                                "setp.ne.b32 p, %18, 0;\n"
                                "wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 "
                                "{ %0, %1, %2, %3, %4, %5, %6, %7,\n"
                                " %8, %9, %10, %11, %12, %13, %14, %15}, \n"
                                "%16, %17, p, 1, 1, 0, 0;\n"
                                "}"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]),
          "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15])
        : "l"(a_desc), "l"(b_desc), "r"(scale_d));
#else
    (void) acc; (void) a_desc; (void) b_desc; (void) scale_d;
#endif
}

/// m64n64k16 f16 x f16 into f32: both operands from shared, K-major descriptors, transpose 0, 0.
__device__ __forceinline__ void f16_k16_ss_n64(float (&acc)[32], uint64_t a_desc, uint64_t b_desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1000
    asm volatile(
                "{\n"
                                ".reg .pred p;\n"
                                "setp.ne.b32 p, %34, 0;\n"
                                "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
                                "{ %0, %1, %2, %3, %4, %5, %6, %7,\n"
                                " %8, %9, %10, %11, %12, %13, %14, %15,\n"
                                " %16, %17, %18, %19, %20, %21, %22, %23,\n"
                                " %24, %25, %26, %27, %28, %29, %30, %31}, \n"
                                "%32, %33, p, 1, 1, 0, 0;\n"
                                "}"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]),
          "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]),
          "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]),
          "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31])
        : "l"(a_desc), "l"(b_desc), "r"(scale_d));
#else
    (void) acc; (void) a_desc; (void) b_desc; (void) scale_d;
#endif
}

/// m64n256k16 f16 x f16 into f32: A from the warpgroup's registers (the m16n8k16 fragment of four warps, the four
/// .b32 registers a0..a3 in their ISA order), B from shared N-major (transposed, imm-trans-b 1).  The register form
/// carries no imm-trans-a.
__device__ __forceinline__ void f16_k16_rs_n256(float (&acc)[128], const unsigned (&a)[4], uint64_t b_desc,
                                                int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1000
    asm volatile(
                "{\n"
                                ".reg .pred p;\n"
                                "setp.ne.b32 p, %133, 0;\n"
                                "wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 "
                                "{ %0, %1, %2, %3, %4, %5, %6, %7,\n"
                                " %8, %9, %10, %11, %12, %13, %14, %15,\n"
                                " %16, %17, %18, %19, %20, %21, %22, %23,\n"
                                " %24, %25, %26, %27, %28, %29, %30, %31,\n"
                                " %32, %33, %34, %35, %36, %37, %38, %39,\n"
                                " %40, %41, %42, %43, %44, %45, %46, %47,\n"
                                " %48, %49, %50, %51, %52, %53, %54, %55,\n"
                                " %56, %57, %58, %59, %60, %61, %62, %63,\n"
                                " %64, %65, %66, %67, %68, %69, %70, %71,\n"
                                " %72, %73, %74, %75, %76, %77, %78, %79,\n"
                                " %80, %81, %82, %83, %84, %85, %86, %87,\n"
                                " %88, %89, %90, %91, %92, %93, %94, %95,\n"
                                " %96, %97, %98, %99, %100, %101, %102, %103,\n"
                                " %104, %105, %106, %107, %108, %109, %110, %111,\n"
                                " %112, %113, %114, %115, %116, %117, %118, %119,\n"
                                " %120, %121, %122, %123, %124, %125, %126, %127}, \n"
                                "{ %128, %129, %130, %131 }, %132, p, 1, 1, 1;\n"
                                "}"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]),
          "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]),
          "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]),
          "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]),
          "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]),
          "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]),
          "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]),
          "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]),
          "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]),
          "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]),
          "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]),
          "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]),
          "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]),
          "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]),
          "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]),
          "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b_desc), "r"(scale_d));
#else
    (void) acc; (void) a; (void) b_desc; (void) scale_d;
#endif
}

}  // namespace detail

/// m64nNk16 f16 x f16 into f32 accumulators, both operands through K-major descriptors, transpose 0, 0: the prompt
/// attention's q.k (the tile's queries against the staged K).
template <int N>
__device__ __forceinline__ void f16_k16_ss(float (&acc)[N / 2], uint64_t a_desc, uint64_t b_desc, int scale_d) {
    static_assert(N == 32 || N == 64, "wgmma: the f16 k16 shared shapes the attention uses");
    if constexpr (N == 32) detail::f16_k16_ss_n32(acc, a_desc, b_desc, scale_d);
    else detail::f16_k16_ss_n64(acc, a_desc, b_desc, scale_d);
}

/// m64n256k16 f16 x f16 into f32: p in the warpgroup's registers (the four a0..a3 of the m16n8k16 fragment), V
/// through an N-major descriptor (transpose 1): the prompt attention's p.v.
__device__ __forceinline__ void f16_k16_rs_256(float (&acc)[128], const unsigned (&a)[4], uint64_t b_desc,
                                               int scale_d) {
    detail::f16_k16_rs_n256(acc, a, b_desc, scale_d);
}

}  // namespace basalt::kernels::wgmma
