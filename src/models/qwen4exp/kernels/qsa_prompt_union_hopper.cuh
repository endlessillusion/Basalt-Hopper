// src/models/qwen4exp/kernels/qsa_prompt_union_hopper.cuh - the Hopper (sm_90a) path of the prompt's block-union
// attention: one CTA per (tile, KV head), warp-specialized like FlashAttention-3.  A producer warp stages the tile's
// union of selected cells a stage (64 keys) ahead - the gathered K and V rows through 16-byte cp.async into the
// wgmma descriptors' canonical chunk-major slabs (Q8: the codes and scales, decoded by the consumer) - while the
// consumer warpgroup runs the tile's eight queries x eight heads as a single m64 operand: q.k is f16_k16_ss with
// Q and K both K-major, p.v is f16_k16_rs with p in the warpgroup's registers and V N-major (transposed) through its
// descriptor.  The online softmax is per row (a query head) over the stage's keys, reduced across the four lanes
// that hold the row's columns; the O accumulator (64 x 256, 128 registers a thread) rescales by the stage's alpha
// and the last stage's sum inverts it.  Stages hand over on mbarrier parities (full: the producer's 32 lanes;
// empty: the consumer's 128 threads), the producer's cp.async writes fenced into the async proxy before they are
// published, and the rows and membership masks double-buffer with the stages.  Everything else - the union walk,
// the membership masking, the gate, the RowQ int8 image, the split-D fallback for wide tiles - is the tile kernel's
// (qsa_prompt_union_tile.cuh); the FP16 pool stages 64 keys a stage here where the tile kernel stages 32, so the
// two kernels' bits differ by summation order alone.
#pragma once

#include "qsa_prompt_union_common.cuh"

#include "basalt/kernels/fp8_tma/common.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/wgmma.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {
namespace {

// ---- the Hopper union attention: a producer warp, a consumer warpgroup, m64 operands ----
template <bool Q8>
struct UnionHopperSmem {
    static constexpr int N = 64;   // keys a stage: one m64 column block of the q.k, four k16 steps of the p.v
    union {
        struct {                   // FP16: K and V staged as their descriptors' slabs, double-buffered
            alignas(128) uint16_t k[2][N * 256];
            alignas(128) uint16_t v[2][N * 256];
        } f16;
        struct {                   // Q8: the codes and scales packed a stage, the consumer's decoded FP16 slabs
            alignas(16) uint8_t k_codes[2][N * 256];
            alignas(16) uint16_t k_scales[2][N * 4];
            alignas(16) uint8_t v_codes[2][N * 256];
            alignas(16) uint16_t v_scales[2][N * 4];
            alignas(128) uint16_t k_dec[N * 256];
            alignas(128) uint16_t v_dec[N * 256];
        } q8;
    };
    alignas(128) uint16_t queries[64 * 256];   // the tile's 8 queries x 8 heads, Q's K-major slabs
    int rows[2][N];                            // a stage's cell rows (-1: none), with the stage
    unsigned mask[2][N / 4];                   // each block's membership byte, with the stage
    uint64_t full[2], empty[2];
};

// Q8: eight codes and their group's scale, as eight FP16 (the tile kernel's expand, per octet: exact codes
// 1024 + (c + 128) - 1152; a group saved before the write clamp holds inf, and inf * 0 is a NaN, so it reads as 0)
__device__ __forceinline__ void hopper_q8_octet(unsigned (&out)[4], uint2 packed, __half sc0) {
    const __half sc = (__hisinf(sc0) || __hisnan(sc0)) ? __ushort_as_half(0) : sc0;
    const __half2 sc2 = __halves2half2(sc, sc);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned word = (j < 2 ? packed.x : packed.y) ^ 0x80808080u;
        const unsigned b = __byte_perm(word, 0x64646464u, (j & 1) ? 0x4342 : 0x4140);
        const unsigned bias = 0x64806480u;
        const __half2 codes = __hsub2(*reinterpret_cast<const __half2*>(&b),
                                      *reinterpret_cast<const __half2*>(&bias));
        const __half2 v = __hmul2(codes, sc2);
        out[j] = *reinterpret_cast<const unsigned*>(&v);
    }
}

template <bool Q8, bool GATE, bool BF>
__global__ void __launch_bounds__(160, 1)
    union_attn_kernel_hopper(const void* __restrict__ q, QsaAttnPools p, const UnionTile* __restrict__ tiles, int n_q,
                             int n_kv_heads, int page_size, float* __restrict__ attn, const void* __restrict__ qfull,
                             uint16_t* __restrict__ o16, RowQ rq) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1000
    using S = UnionHopperSmem<Q8>;
    constexpr int N = S::N;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    S& s = *reinterpret_cast<S*>(smem_raw);
    const int group = (int) gridDim.x - 1 - (int) blockIdx.x, head = blockIdx.y;
    pdl_launch_dependents();
    const UnionTile& tile = tiles[group];
    const int count = tile.count;
    if (count == UFALLBACK) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, tid = lane & 3;
    const int n_head = n_kv_heads * UHEADS;
    const int end = count * 4;   // the tile's union in cells
    const int stages = (end + N - 1) / N;

    // the queries: 64 rows (query, head) into Q's K-major slabs, chunk c of row r at c * 16 * 64 + r * 16 bytes
    for (int i = t; i < 64 * 32; i += 160) {
        const int row = i / 32, c = i % 32, qq = group * UQ + row / UHEADS, h = row % UHEADS;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (qq < n_q) {
            const size_t at = ((size_t) qq * n_head + head * UHEADS + h) * 256 + c * 8;
            if constexpr (BF) {
                const uint4 r = __ldg(reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(q) + at));
                v = make_uint4(pack_h2(bf_lo(r.x), bf_hi(r.x)), pack_h2(bf_lo(r.y), bf_hi(r.y)),
                               pack_h2(bf_lo(r.z), bf_hi(r.z)), pack_h2(bf_lo(r.w), bf_hi(r.w)));
            } else {
                const float4* src = reinterpret_cast<const float4*>(static_cast<const float*>(q) + at);
                const float4 x = __ldg(src), y = __ldg(src + 1);
                v = make_uint4(pack_h2(x.x, x.y), pack_h2(x.z, x.w), pack_h2(y.x, y.y), pack_h2(y.z, y.w));
            }
        }
        *reinterpret_cast<uint4*>(s.queries + c * 8 * 64 + row * 8) = v;
    }
    if (t == 0) {
        fp8_tma::cta_mbarrier_init(s.full + 0, 32);   // the producer warp's lanes
        fp8_tma::cta_mbarrier_init(s.full + 1, 32);
        fp8_tma::cta_mbarrier_init(s.empty + 0, 128);   // the consumer warpgroup's threads
        fp8_tma::cta_mbarrier_init(s.empty + 1, 128);
        fp8_tma::cta_mbarrier_fence_init();
    }
    __syncthreads();

    if (t >= 128) {   // ---- the producer warp: the union walk and the staging, a stage ahead ----
        const int pl = t - 128;
        for (int st = 0; st < stages; ++st) {
            const int stage = st & 1, valid = min(N, end - st * N);
            fp8_tma::cta_mbarrier_wait(s.empty + stage, 1 ^ ((st >> 1) & 1));
            // the stage's blocks: a lane per 4-cell block, its rows through the page table
            if (pl < N / 4) {
                const int e = st * (N / 4) + pl;
                int id = -1;
                unsigned m = 0;
                if (e < count) {
                    const UnionBlock b = tile.blocks[e];
                    id = b.id;
                    m = b.membership;
                }
                s.mask[stage][pl] = m;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int row = -1;
                    if (id >= 0 && ((m >> (8 * r)) & 0xffu)) {
                        const int cell = id * 4 + r;
                        const int page = __ldg(p.page_table + cell / page_size);
                        row = (page * n_kv_heads + head) * page_size + (cell % page_size);
                    }
                    s.rows[stage][pl * 4 + r] = row;
                }
            }
            __syncwarp();
            // the stage's keys into the descriptors' slabs: the cell is the slab's row for K (K-major) and for
            // V (N-major) alike, chunk c of row j at c * 16 * N + j * 16 bytes; a slot no query selected, or one
            // past the end, zeroes
            for (int j = pl; j < N; j += 32) {
                const long long r = j < valid ? s.rows[stage][j] : -1;
                const bool cp = r >= 0;
                if constexpr (Q8) {
                    uint8_t* dk = s.q8.k_codes[stage] + j * 256;
                    uint8_t* dv = s.q8.v_codes[stage] + j * 256;
                    const int8_t* sk = p.k_q + (size_t) (cp ? r : 0) * 256;
                    const int8_t* sv = p.v_q + (size_t) (cp ? r : 0) * 256;
#pragma unroll
                    for (int c = 0; c < 16; ++c) {
                        if (cp) {
                            cp16(dk + c * 16, sk + c * 16);
                            cp16(dv + c * 16, sv + c * 16);
                        } else {
                            *reinterpret_cast<uint4*>(dk + c * 16) = make_uint4(0, 0, 0, 0);
                            *reinterpret_cast<uint4*>(dv + c * 16) = make_uint4(0, 0, 0, 0);
                        }
                    }
                    uint16_t* gk = s.q8.k_scales[stage] + j * 4;
                    uint16_t* gv = s.q8.v_scales[stage] + j * 4;
                    if (cp) {
                        cp8(gk, p.k_scale + (size_t) r * 4);
                        cp8(gv, p.v_scale + (size_t) r * 4);
                    } else {
                        *reinterpret_cast<uint2*>(gk) = make_uint2(0, 0);
                        *reinterpret_cast<uint2*>(gv) = make_uint2(0, 0);
                    }
                } else {
                    uint16_t* dko = s.f16.k[stage];
                    uint16_t* dvo = s.f16.v[stage];
                    const uint16_t* pk = p.k_pool + (size_t) (cp ? r : 0) * 256;
                    const uint16_t* pv = p.v_pool + (size_t) (cp ? r : 0) * 256;
#pragma unroll
                    for (int c = 0; c < 32; ++c) {
                        uint16_t* a = dko + c * 8 * N + j * 8;
                        uint16_t* b = dvo + c * 8 * N + j * 8;
                        if (cp) {
                            cp16(a, pk + c * 8);
                            cp16(b, pv + c * 8);
                        } else {
                            *reinterpret_cast<uint4*>(a) = make_uint4(0, 0, 0, 0);
                            *reinterpret_cast<uint4*>(b) = make_uint4(0, 0, 0, 0);
                        }
                    }
                }
            }
            cp_commit();
            cp_wait0();
            fp8_tma::cta_fence_reads_before_refill();   // the staged slabs visible to the warpgroup's wgmma reads
            fp8_tma::cta_mbarrier_arrive(s.full + stage);
        }
        // the epilogue's barriers belong to every thread of the block
        if constexpr (GATE) {
            if (rq.codes == nullptr) return;
            if (!rowq_last(rq, group * UQ, n_kv_heads)) return;
        }
        return;
    }

    // ---- the consumer warpgroup: q.k, the online softmax, p.v ----
    const int w = warp;
    float score[32];   // q.k: row = 16*warp + gid + 8*v1, key = 8*jn + 2*tid + v0
    float o[128];      // p.v: row = 16*warp + gid + 8*v1, dim = 8*jn + 2*tid + v0
    float mx[2] = {-INFINITY, -INFINITY}, sum[2] = {0.0f, 0.0f};
#pragma unroll
    for (int i = 0; i < 128; ++i) o[i] = 0.0f;
    constexpr float scale = 1.4426950408889634f / 16.0f;   // log2(e) / sqrt(256)
    const uint32_t qbase = saddr(s.queries);

    for (int st = 0; st < stages; ++st) {
        const int stage = st & 1;
        fp8_tma::cta_mbarrier_wait(s.full + stage, (st >> 1) & 1);
        const uint32_t kbase = Q8 ? saddr(s.q8.k_dec) : saddr(s.f16.k[stage]);
        const uint32_t vbase = Q8 ? saddr(s.q8.v_dec) : saddr(s.f16.v[stage]);
        if constexpr (Q8) {
            // decode K into the slabs q.k reads: two threads a slot, eight 16-code chunks each
            const int j = t & (N - 1), c0 = (t >> 6) * (N / 8);
            for (int i = 0; i < N / 8; ++i) {
                const int c16 = c0 + i;
                const uint4 pk = *reinterpret_cast<const uint4*>(s.q8.k_codes[stage] + j * 256 + c16 * 16);
                const __half sc = __ushort_as_half(s.q8.k_scales[stage][j * 4 + (c16 >> 2)]);
                unsigned a[4], b[4];
                hopper_q8_octet(a, make_uint2(pk.x, pk.y), sc);
                hopper_q8_octet(b, make_uint2(pk.z, pk.w), sc);
                *reinterpret_cast<uint4*>(s.q8.k_dec + (2 * c16) * 8 * N + j * 8) =
                    make_uint4(a[0], a[1], a[2], a[3]);
                *reinterpret_cast<uint4*>(s.q8.k_dec + (2 * c16 + 1) * 8 * N + j * 8) =
                    make_uint4(b[0], b[1], b[2], b[3]);
            }
            fp8_tma::cta_fence_reads_before_refill();
            asm volatile("bar.sync 1, 128;\n" ::: "memory");
        }
        // q.k: the tile's queries against the stage's keys, 16 k16 steps over the 256 dims
        wgmma::fence();
#pragma unroll
        for (int s16 = 0; s16 < 16; ++s16) {
            const uint64_t da = wgmma::desc_kmajor(qbase + s16 * 2048, 16 * 64, 128);
            const uint64_t db = wgmma::desc_kmajor(kbase + s16 * 2048, 16 * N, 128);
            wgmma::f16_k16_ss<64>(score, da, db, s16 == 0 ? 0 : 1);
        }
        wgmma::commit();
        if constexpr (Q8) {
            // decode V while the q.k runs
            const int j = t & (N - 1), c0 = (t >> 6) * (N / 8);
            for (int i = 0; i < N / 8; ++i) {
                const int c16 = c0 + i;
                const uint4 pk = *reinterpret_cast<const uint4*>(s.q8.v_codes[stage] + j * 256 + c16 * 16);
                const __half sc = __ushort_as_half(s.q8.v_scales[stage][j * 4 + (c16 >> 2)]);
                unsigned a[4], b[4];
                hopper_q8_octet(a, make_uint2(pk.x, pk.y), sc);
                hopper_q8_octet(b, make_uint2(pk.z, pk.w), sc);
                *reinterpret_cast<uint4*>(s.q8.v_dec + (2 * c16) * 8 * N + j * 8) =
                    make_uint4(a[0], a[1], a[2], a[3]);
                *reinterpret_cast<uint4*>(s.q8.v_dec + (2 * c16 + 1) * 8 * N + j * 8) =
                    make_uint4(b[0], b[1], b[2], b[3]);
            }
            fp8_tma::cta_fence_reads_before_refill();
            asm volatile("bar.sync 1, 128;\n" ::: "memory");
        }
        wgmma::wait<0>();
        // a key the row's query did not select is -inf, then the online softmax over the stage (log2 domain);
        // the row's keys live in the four lanes of its group, so the reductions are two xor shuffles
        const unsigned* mk = s.mask[stage];
        float m[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int jn = 0; jn < 8; ++jn) {
            const unsigned mb = mk[2 * jn + (tid >> 1)];
#pragma unroll
            for (int v1 = 0; v1 < 2; ++v1) {
                const unsigned bit = 16u * (tid & 1) + (2 * w + v1);
                float x = score[4 * jn + 2 * v1];
                float y = score[4 * jn + 1 + 2 * v1];
                if (!(mb & bit)) x = -INFINITY;
                if (!(mb & (bit + 1u))) y = -INFINITY;
                score[4 * jn + 2 * v1] = x;
                score[4 * jn + 1 + 2 * v1] = y;
                m[v1] = fmaxf(m[v1], fmaxf(x, y));
            }
        }
#pragma unroll
        for (int v1 = 0; v1 < 2; ++v1)
#pragma unroll
            for (int sh = 1; sh <= 2; sh <<= 1) m[v1] = fmaxf(m[v1], __shfl_xor_sync(0xffffffffu, m[v1], sh));
        float alpha[2], smx[2];
#pragma unroll
        for (int v1 = 0; v1 < 2; ++v1) {
            const float prev = mx[v1];
            mx[v1] = fmaxf(mx[v1], m[v1]);
            smx[v1] = mx[v1] == -INFINITY ? 0.0f : mx[v1] * scale;
            alpha[v1] = ex2(__fmaf_rn(prev, scale, -smx[v1]));
        }
        float ts[2] = {0.0f, 0.0f};
#pragma unroll
        for (int v1 = 0; v1 < 2; ++v1)
#pragma unroll
            for (int jn = 0; jn < 8; ++jn) {
                const float x = ex2(__fmaf_rn(score[4 * jn + 2 * v1], scale, -smx[v1]));
                const float y = ex2(__fmaf_rn(score[4 * jn + 1 + 2 * v1], scale, -smx[v1]));
                score[4 * jn + 2 * v1] = x;
                score[4 * jn + 1 + 2 * v1] = y;
                ts[v1] += x + y;
            }
#pragma unroll
        for (int v1 = 0; v1 < 2; ++v1)
#pragma unroll
            for (int sh = 1; sh <= 2; sh <<= 1) ts[v1] += __shfl_xor_sync(0xffffffffu, ts[v1], sh);
        sum[0] = __fmaf_rn(sum[0], alpha[0], ts[0]);
        sum[1] = __fmaf_rn(sum[1], alpha[1], ts[1]);
#pragma unroll
        for (int i = 0; i < 128; ++i) o[i] *= ((i >> 1) & 1) ? alpha[1] : alpha[0];
        // p's fragment: a step's cells 16*s16..+15 are the score tiles 2*s16 and 2*s16+1
        unsigned pa[4][4];
#pragma unroll
        for (int s16 = 0; s16 < 4; ++s16)
#pragma unroll
            for (int gp = 0; gp < 2; ++gp)
#pragma unroll
                for (int v1 = 0; v1 < 2; ++v1) {
                    const int jn = 2 * s16 + gp;
                    pa[s16][2 * gp + v1] = pack_h2(score[4 * jn + 2 * v1], score[4 * jn + 1 + 2 * v1]);
                }
        // p.v: the stage's keys against the 256 dims, four k16 steps, V N-major through its descriptor
        wgmma::fence();
#pragma unroll
        for (int s16 = 0; s16 < 4; ++s16) {
            const uint64_t db = wgmma::desc_kmajor(vbase + s16 * 256, 128, 16 * N);
            wgmma::f16_k16_rs_256(o, pa[s16], db, 1);
        }
        wgmma::commit();
        wgmma::wait<0>();
        fp8_tma::cta_mbarrier_arrive(s.empty + stage);
    }

    // ---- the epilogue: the rows' inverses, the gate or the FP32 rows, the RowQ int8 image ----
    float inv[2];
#pragma unroll
    for (int v1 = 0; v1 < 2; ++v1) inv[v1] = sum[v1] > 0.0f ? 1.0f / sum[v1] : 0.0f;
    float pmax[2] = {0.0f, 0.0f};
#pragma unroll
    for (int jn = 0; jn < 32; ++jn) {
#pragma unroll
        for (int v1 = 0; v1 < 2; ++v1) {
            const int q = 2 * w + v1, qi = group * UQ + q, h = head * UHEADS + gid, d = 8 * jn + 2 * tid;
            if (qi >= n_q || !((tile.live >> q) & 1u)) continue;
            const float x = o[4 * jn + 2 * v1] * inv[v1];
            const float y = o[4 * jn + 1 + 2 * v1] * inv[v1];
            const size_t at = ((size_t) qi * n_head + h) * 256 + d;
            if constexpr (GATE) {
                const size_t gat = ((size_t) qi * n_head + h) * 512 + 256 + d;
                float2 g;
                if constexpr (BF) {
                    const unsigned gw =
                        *reinterpret_cast<const unsigned*>(static_cast<const uint16_t*>(qfull) + gat);
                    g = make_float2(bf_lo(gw), bf_hi(gw));
                } else {
                    g = *reinterpret_cast<const float2*>(static_cast<const float*>(qfull) + gat);
                }
                const auto gate = [](float a, float b) {
                    return __float2half_rn(a * (1.0f / (1.0f + expf(-b))));
                };
                const __half gx = gate(x, g.x), gy = gate(y, g.y);
                pmax[v1] = fmaxf(pmax[v1], fmaxf(fabsf(__half2float(gx)), fabsf(__half2float(gy))));
                *reinterpret_cast<ushort2*>(o16 + at) = make_ushort2(__half_as_ushort(gx), __half_as_ushort(gy));
            } else {
                *reinterpret_cast<float2*>(attn + at) = make_float2(x, y);
            }
        }
    }
    if constexpr (GATE) {
        if (rq.codes == nullptr) return;
#pragma unroll
        for (int v1 = 0; v1 < 2; ++v1) pmax[v1] = basalt::prefill::i8::warp_amax(pmax[v1]);
        if (lane == 0) {
            const int q0 = group * UQ + 2 * w;
            if (q0 < n_q) rq.pamax[(size_t) q0 * n_kv_heads + head] = pmax[0];
            if (q0 + 1 < n_q) rq.pamax[(size_t) (q0 + 1) * n_kv_heads + head] = pmax[1];
        }
        if (!rowq_last(rq, group * UQ, n_kv_heads)) return;
#pragma unroll
        for (int v1 = 0; v1 < 2; ++v1) {
            const int qi = group * UQ + 2 * w + v1;
            if (qi < n_q) rowq_emit(rq, o16, qi, n_kv_heads, lane, 32);
        }
    }
#endif
}

}  // namespace
}  // namespace basalt::kernels
