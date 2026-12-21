// tests/kernels/wgmma_gemm_test.cu - the Hopper wgmma path of the W8A8 FP8 product (wgmma_fp8_a8_gemm_bf16/f32) at
// the shapes the prefill path's own test does not reach: the N selection (64, 128 and 256 weight-row tiles), token
// tiles straddling the wgmma's m64, and K 128 to 512.  Synthetic E4M3 codes (every finite code), FP32 token scales,
// BF16 row scales.  Each check fails the test:
//   - every output of both entry points against a CPU product in double: the sum of the codes' products is exact in
//     double, so the bound is the GPU's FP32 accumulation and its two scale multiplies (the BF16 entry's own rounding
//     to BF16 included);
//   - nothing past the last token is written;
//   - a token's outputs are the same bits at every call shape: the N selection and the token tile it falls in;
//   - `hash` lines give an FNV-1a hash of each call's output for comparing builds.
// Exit 77 without a GPU or on a build that is not sm_90 (the warpgroup instructions are Hopper-exclusive).
#include "basalt/core/cuda_cc.hpp"
#include "basalt/kernels/wgmma_gemm.hpp"

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace {
namespace bk = basalt::kernels;

int failures = 0;
#define FAIL(...)                                  \
    do {                                           \
        if (failures < 20) {                       \
            std::printf("FAIL " __VA_ARGS__);      \
            std::printf("\n");                     \
        }                                          \
        ++failures;                                \
    } while (0)

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "wgmma_gemm_test: CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

float e4m3f(uint8_t b) {
    __nv_fp8_e4m3 v;
    std::memcpy(&v, &b, 1);
    return (float) v;
}
float bf16f(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t bf16_of(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
uint64_t fnv(const void* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) h = (h ^ ((const uint8_t*) p)[i]) * 1099511628211ull;
    return h;
}

template <typename F> void parallel(int n, F f) {
    const int nt = (int) std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t)
        th.emplace_back([&, t] { for (int i = t; i < n; i += nt) f(i); });
    for (auto& x : th) x.join();
}

struct Shape {
    int tokens, rows, k;
};

struct Inputs {
    std::vector<uint8_t> x, w;
    std::vector<float> xs;
    std::vector<uint16_t> ws;
};

Inputs make_inputs(const Shape& s, uint64_t seed) {
    Inputs in;
    std::mt19937_64 rng(seed);
    auto code = [&] {
        for (;;) {
            const uint8_t c = (uint8_t) (rng() & 0xff);
            if ((c & 0x7f) != 0x7f) return c;   // the two NaN codes
        }
    };
    in.x.resize((size_t) s.tokens * s.k);
    in.w.resize((size_t) s.rows * s.k);
    for (auto& c : in.x) c = code();
    for (auto& c : in.w) c = code();
    in.xs.resize(s.tokens);
    in.ws.resize(s.rows);
    std::uniform_real_distribution<float> u(0.25f, 4.0f);
    for (auto& v : in.xs) v = u(rng);
    for (auto& v : in.ws) v = bf16_of(u(rng));
    return in;
}

// The product in double: the codes' products are exact, the sum rounds only where the GPU's FP32 accumulation does.
void reference(const Inputs& in, const Shape& s, std::vector<double>& ref) {
    ref.assign((size_t) s.tokens * s.rows, 0.0);
    parallel(s.rows, [&](int r) {
        const uint8_t* w = in.w.data() + (size_t) r * s.k;
        const float ws = bf16f(in.ws[r]);
        for (int t = 0; t < s.tokens; ++t) {
            const uint8_t* x = in.x.data() + (size_t) t * s.k;
            double sum = 0.0;
            for (int k = 0; k < s.k; ++k) sum += (double) e4m3f(x[k]) * (double) e4m3f(w[k]);
            ref[(size_t) t * s.rows + r] = sum * in.xs[t] * ws;
        }
    });
}

constexpr uint32_t SENT32 = 0x7fc0dead;
constexpr uint16_t SENT16 = 0xdead;

void run_shape(const Shape& s, const char* name) {
    const Inputs in = make_inputs(s, 0x8a3d + (uint64_t) s.tokens * 31 + (uint64_t) s.rows * 7 + s.k);
    std::vector<double> ref;
    reference(in, s, ref);

    std::vector<uint32_t> y32((size_t) s.tokens * s.rows + 64, SENT32);
    std::vector<uint16_t> y16((size_t) s.tokens * s.rows + 64, SENT16);
    const bk::Fp8A8Gemm g{in.x.data(), in.xs.data(), in.w.data(), in.ws.data(), s.rows, s.k, s.tokens};
    bk::wgmma_fp8_a8_gemm_f32(g, reinterpret_cast<float*>(y32.data()), nullptr);
    ck(cudaDeviceSynchronize(), "f32");
    bk::wgmma_fp8_a8_gemm_bf16(g, y16.data(), nullptr);
    ck(cudaDeviceSynchronize(), "bf16");

    for (size_t i = (size_t) s.tokens * s.rows; i < y32.size(); ++i)
        if (y32[i] != SENT32) {
            FAIL("%s: f32 wrote past the last token\n", name);
            break;
        }
    for (size_t i = (size_t) s.tokens * s.rows; i < y16.size(); ++i)
        if (y16[i] != SENT16) {
            FAIL("%s: bf16 wrote past the last token\n", name);
            break;
        }

    double worst32 = 0, worst16 = 0;
    for (size_t i = 0; i < (size_t) s.tokens * s.rows; ++i) {
        const double r = ref[i];
        worst32 = std::max(worst32, std::fabs((double) y32[i] - r) / (std::fabs(r) + 1.0));
        worst16 = std::max(worst16, std::fabs((double) bf16f(y16[i]) - r) / (std::fabs(r) + 1.0));
    }
    std::printf("%-16s f32 rel %.3e   bf16 rel %.3e   hash %016llx %016llx\n", name, worst32, worst16,
                (unsigned long long) fnv(y32.data(), (size_t) s.tokens * s.rows * 4),
                (unsigned long long) fnv(y16.data(), (size_t) s.tokens * s.rows * 2));
    if (worst32 > 1e-3) FAIL("%s: f32 relative error %.3e\n", name, worst32);
    if (worst16 > 8e-3) FAIL("%s: bf16 relative error %.3e\n", name, worst16);
}

// The same tokens and weights at two call shapes: the token tile a row falls in and the N selection change shape,
// never its bits.
void determinism() {
    const Shape a{64, 192, 256}, b{67, 192, 256}, c{64, 320, 256};
    const Inputs ia = make_inputs(a, 11), ib = make_inputs(b, 11), ic = make_inputs(c, 11);
    std::vector<uint16_t> ya((size_t) a.tokens * a.rows), yb((size_t) b.tokens * b.rows), yc((size_t) c.tokens * c.rows);
    const bk::Fp8A8Gemm ga{ia.x.data(), ia.xs.data(), ia.w.data(), ia.ws.data(), a.rows, a.k, a.tokens};
    const bk::Fp8A8Gemm gb{ib.x.data(), ib.xs.data(), ib.w.data(), ib.ws.data(), b.rows, b.k, b.tokens};
    const bk::Fp8A8Gemm gc{ic.x.data(), ic.xs.data(), ic.w.data(), ic.ws.data(), c.rows, c.k, c.tokens};
    bk::wgmma_fp8_a8_gemm_bf16(ga, ya.data(), nullptr);
    bk::wgmma_fp8_a8_gemm_bf16(gb, yb.data(), nullptr);
    bk::wgmma_fp8_a8_gemm_bf16(gc, yc.data(), nullptr);
    ck(cudaDeviceSynchronize(), "determinism");
    for (int t = 0; t < a.tokens; ++t)
        for (int r = 0; r < a.rows; ++r) {
            if (ya[(size_t) t * a.rows + r] != yb[(size_t) t * b.rows + r]) {
                FAIL("determinism: token %d row %d differs across the token tile boundary\n", t, r);
                break;
            }
            if (ya[(size_t) t * a.rows + r] != yc[(size_t) t * c.rows + r]) {
                FAIL("determinism: token %d row %d differs across the N selection\n", t, r);
                break;
            }
        }
}

int run() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("wgmma_gemm_test: no GPU\n");
        return 77;
    }
    run_shape({1, 64, 128}, "1x64x128");
    run_shape({64, 64, 256}, "64x64x256");
    run_shape({67, 192, 256}, "67x192x256");
    run_shape({130, 320, 512}, "130x320x512");
    run_shape({256, 256, 128}, "256x256x128");
    determinism();
    std::printf("%s\n", failures ? "FAIL" : "ok");
    return failures != 0;
}

}  // namespace

int main() {
#if BASALT_CUDA_CC != 90
    std::printf("wgmma_gemm_test: skipped (an sm_%d build; the warpgroup instructions are Hopper-exclusive)\n",
                BASALT_CUDA_CC);
    return 77;
#else
    return run();
#endif
}