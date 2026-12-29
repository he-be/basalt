// src/models/museglimmer/vision/fp4_kernels.cu - see fp4_kernels.hpp. The product's tile is fp4_dense.cu's (a producer warp of
// tensor copies into a ring of stages, eight consumer warps, 128 weight rows x 256 tokens, one K order), which is
// adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES. The attention is attn_decide.cu's
// (scores in fp32, a tile's weighted values in fp16 joined in fp32) over spans.
#include "models/museglimmer/vision/fp4_kernels.hpp"

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace basalt::models::museglimmer::vision {
namespace {

// ------------------------------------------------------------------------------------------------- shared memory, barriers

__device__ __forceinline__ unsigned su32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void bar_init(uint64_t* b, unsigned n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su32(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void bar_wait(uint64_t* b, unsigned parity) {
    asm volatile("{\n.reg .pred p;\nW:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}\n" ::"r"(su32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void bar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su32(b)) : "memory");
}
__device__ __forceinline__ void bar_expect(uint64_t* b, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void init_seen() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void reads_before_refill() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void tma2(void* dst, const void* map, int c0, int c1, uint64_t* b) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(su32(dst)),
                 "l"(map), "r"(c0), "r"(c1), "r"(su32(b))
                 : "memory");
}
__device__ __forceinline__ void bulk(void* dst, const void* src, unsigned bytes, uint64_t* b) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(su32(dst)), "l"(src), "r"(bytes), "r"(su32(b))
                 : "memory");
}
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(su32(p)));
}
__device__ __forceinline__ void ldsm4t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(su32(p)));
}
__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ uint32_t quad_or(uint32_t v) {
    v |= __shfl_xor_sync(0xffffffffu, v, 1);
    return v | __shfl_xor_sync(0xffffffffu, v, 2);
}
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
// The erf GELU, max(x, 0) - |x| / 2 erfc(|x| / sqrt 2), the erfc as 2^-p(|x|): p minimizes the result's largest error (1.1e-7).
__device__ __forceinline__ float gelu_erf(float x) {
    const float a = fminf(fabsf(x), 6.0f);
    float p = __fmaf_rn(-2.9932021789136343e-05f, a, 7.399384048767388e-04f);
    p = __fmaf_rn(p, a, -7.977655157446861e-03f), p = __fmaf_rn(p, a, 5.323844775557518e-02f);
    p = __fmaf_rn(p, a, 4.589155316352844e-01f), p = __fmaf_rn(p, a, 1.1511471271514893f);
    return __fmaf_rn(-0.5f * fabsf(x), ex2(-p * a), fmaxf(x, 0.0f));
}

// ------------------------------------------------------------------------------------------------- FP4 rounding

constexpr int kTileRows = 256, kTileBytes = kTileRows * 16;   // a scale tile: 256 rows x 16 groups

// 1 / x to the last bit's rounding, 0 for 0 (x of normal size)
__device__ __forceinline__ float inverse(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    y = __fmaf_rn(__fmaf_rn(-x, y, 1.0f), y, y);
    return x > 0.0f ? y : 0.0f;
}
// A group's UE4M3 scale from its largest |value|, and the factor its values are rounded with (fp4_dense.cu's arithmetic).
__device__ __forceinline__ uint8_t group_scale(float amax, float g, float inv_g, float& inv) {
    const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(amax * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
    inv = inverse(__half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3))) * g);
    return (uint8_t) sb;
}
// two values as a byte, the first in its low nibble
__device__ __forceinline__ uint32_t fp4_pair(float lo, float hi) {
    unsigned short c;
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }" : "=h"(c) : "f"(lo), "f"(hi));
    return c & 0xffu;
}

constexpr int kRowThreads = 128;
__device__ __forceinline__ float block_sum(float v, float* sh) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    return (sh[0] + sh[1]) + (sh[2] + sh[3]);
}
__device__ __forceinline__ float block_max(float v, float* sh) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    return fmaxf(fmaxf(sh[0], sh[1]), fmaxf(sh[2], sh[3]));
}

// A row a block, read once: a thread keeps its COLS / 128 values, a float4 from every 128th.
template <int COLS, bool NORM>
__global__ void __launch_bounds__(kRowThreads) rows_k(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
                                                      float eps, uint8_t* __restrict__ codes, uint8_t* __restrict__ scales, float* __restrict__ gs) {
    constexpr int N = COLS / 4 / kRowThreads;
    __shared__ float sh[4];
    const int r = blockIdx.x, tid = threadIdx.x;
    float v[N][4];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const float4 a = reinterpret_cast<const float4*>(x + (size_t) r * COLS)[tid + i * kRowThreads];
        v[i][0] = a.x, v[i][1] = a.y, v[i][2] = a.z, v[i][3] = a.w;
    }
    if constexpr (NORM) {
        float sum = 0.f, var = 0.f;
#pragma unroll
        for (int i = 0; i < 4 * N; ++i) sum += v[i / 4][i % 4];
        const float mean = block_sum(sum, sh) / (float) COLS;
#pragma unroll
        for (int i = 0; i < 4 * N; ++i) v[i / 4][i % 4] -= mean, var += v[i / 4][i % 4] * v[i / 4][i % 4];
        const float inv = 1.0f / sqrtf(block_sum(var, sh) / (float) COLS + eps);
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const float4 a = reinterpret_cast<const float4*>(w)[tid + i * kRowThreads], c = reinterpret_cast<const float4*>(b)[tid + i * kRowThreads];
            v[i][0] = v[i][0] * inv * a.x + c.x, v[i][1] = v[i][1] * inv * a.y + c.y, v[i][2] = v[i][2] * inv * a.z + c.z, v[i][3] = v[i][3] * inv * a.w + c.w;
        }
    }
    float m[N], top = 0.f;
#pragma unroll
    for (int i = 0; i < N; ++i) m[i] = fmaxf(fmaxf(fabsf(v[i][0]), fabsf(v[i][1])), fmaxf(fabsf(v[i][2]), fabsf(v[i][3]))), top = fmaxf(top, m[i]);
    const float g = block_max(top, sh) * (1.0f / (6.0f * 448.0f));
    const float inv_g = inverse(g);
    if (tid == 0) gs[r] = g;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const int at = tid + i * kRowThreads, group = at >> 2, lane = tid & 3;
        float inv;
        const uint8_t sb = group_scale(quad_max(m[i]), g, inv_g, inv);
        const uint32_t two = fp4_pair(v[i][0] * inv, v[i][1] * inv) | fp4_pair(v[i][2] * inv, v[i][3] * inv) << 8;
        const uint32_t lo = quad_or(lane < 2 ? two << 16 * lane : 0u), hi = quad_or(lane >= 2 ? two << 16 * (lane - 2) : 0u);
        if (lane) continue;
        reinterpret_cast<uint2*>(codes + (size_t) r * (COLS / 2))[group] = make_uint2(lo, hi);
        scales[((size_t) (r / kTileRows) * (COLS / 256) + group / 16) * kTileBytes + (r % kTileRows) * 16 + (group & 15)] = sb;
    }
}

// ------------------------------------------------------------------------------------------------- the FP4 product

constexpr int kBT = 256, kBR = 128, kStages = 3, kConsumers = 8, kThreads = kConsumers * 32 + 128;   // the producer's warpgroup: setmaxnreg moves its registers
constexpr int kScaleSlots = 2;   // an activation scale tile serves two stages

struct alignas(64) MapArg {
    unsigned long long w[16];
};
static_assert(sizeof(MapArg) == sizeof(CUtensorMap));

struct Product {
    MapArg a_codes, a_scales, b_codes, b_scales;
    const float *gs, *bias;
    float g, scale;
    int tokens, K, tok_tiles, row0;
    // the residual sum
    float* x;
    int64_t ld;
    // the GELU's rounded rows
    uint8_t *to_codes, *to_scales;
    float to_g;
    int to_cols;
    // q, k, v
    const float2* turn;
    const short2* place;
    __half* out[3];
    int width, n, first;
};
enum class End { Residual, Gelu, Qkv };

struct alignas(128) Tile {
    alignas(128) uint8_t a_codes[kStages][kBT * 64];
    alignas(128) uint8_t b_codes[kStages][kBR * 64];
    alignas(16) uint32_t a_scales[kScaleSlots][kBT * 4];
    alignas(16) uint8_t b_scales[kStages][kBR * 8];
    alignas(8) uint64_t full[kStages], empty[kStages];
};
static_assert(sizeof(Tile) <= 99 * 1024);

// c += A (16 tokens x 64 values) * B (64 x 8 weight rows)
__device__ __forceinline__ void mma_fp4(float* c, const unsigned* a, unsigned b0, unsigned b1, unsigned sa, unsigned sb) {
    constexpr unsigned short id = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "h"(id), "h"(id), "r"(sb), "h"(id), "h"(id));
}

template <int N, class F> __device__ __forceinline__ void with_live(int live, F&& f) {
    if (live >= N) f(std::integral_constant<int, N>{});
    else if constexpr (N > 1) with_live<N - 1>(live, f);
}

template <End E> __global__ void __launch_bounds__(kThreads, 1) product_k(const __grid_constant__ Product p) {
    extern __shared__ __align__(128) unsigned char bytes[];
    Tile& sh = *reinterpret_cast<Tile*>(bytes);
    // token tiles fastest: the blocks that run together share a weight tile
    const int tok_tile = blockIdx.x % p.tok_tiles, t0 = tok_tile * kBT, row = p.row0 + (blockIdx.x / p.tok_tiles) * kBR;
    const int stages = p.K / 128;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < kStages; ++s) bar_init(&sh.full[s], 1), bar_init(&sh.empty[s], kConsumers);
        init_seen();
    }
    __syncthreads();
    if (threadIdx.x < 128) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (threadIdx.x) return;
        for (int kt = 0; kt < stages; ++kt) {
            const int s = kt % kStages;
            if (kt >= kStages) bar_wait(&sh.empty[s], (unsigned) (kt / kStages - 1) & 1u);
            const bool scales = (kt & 1) == 0;
            bar_expect(&sh.full[s], (kBT + kBR) * 64 + kBR * 8 + (scales ? kTileBytes : 0));
            tma2(sh.a_codes[s], &p.a_codes, kt * 64, t0, &sh.full[s]);
            tma2(sh.b_codes[s], &p.b_codes, kt * 64, row, &sh.full[s]);
            if (scales) tma2(sh.a_scales[(kt / 2) % kScaleSlots], &p.a_scales, 0, (tok_tile * (p.K / 256) + kt / 2) * 16, &sh.full[s]);
            tma2(sh.b_scales[s], &p.b_scales, 0, ((row / 128) * (p.K / 64) + kt * 2) * 32, &sh.full[s]);
        }
        return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    const int ct = (int) threadIdx.x - 128, lane = ct & 31, warp = ct >> 5, wm = warp >> 1, wn = warp & 1;
    constexpr int MM = 4, MN = 8;   // a warp's fragments: every fourth 16 tokens, 64 weight rows
    const auto first_token = [&](int mm) { return (mm * 4 + wm) * 16; };
    const int a_row = (lane & 7) + ((lane >> 3 & 1) << 3), a_col = (lane >> 4) * 16;
    const int b_row = (lane & 7) + (lane >> 4) * 8, b_col = (lane >> 3 & 1) * 16;
    const int sa_row = (lane & 1) << 3 | lane >> 2, sb_row = lane >> 2;
    const auto swizzled = [](int r, int c) { return r * 64 + ((c >> 4) ^ (r >> 1 & 3)) * 16; };
    // Thread `lane` holds tokens lane / 4 and lane / 4 + 8 of a fragment and weight rows 2 (lane & 3), + 1 of each of the eight.
    const int r0 = row + wn * 64 + 2 * (lane & 3), live = (min((p.tokens - t0 + 15) / 16, kBT / 16) - wm + 3) / 4;
    float acc[MM][MN][4] = {}, alpha[MM][2];
    int tok[MM][2];
    [[maybe_unused]] short2 at[MM][2];
    float2 bias[MN];
#pragma unroll
    for (int f = 0; f < MN; ++f) bias[f] = *reinterpret_cast<const float2*>(p.bias + r0 + 8 * f);
#pragma unroll
    for (int i = 0; i < 2 * MM; ++i) {   // (a token past the call's reads the last one's and is stored nowhere)
        const int t = tok[i / 2][i & 1] = t0 + first_token(i / 2) + (lane >> 2) + 8 * (i & 1), near = min(t, p.tokens - 1);
        alpha[i / 2][i & 1] = __fmul_rn(p.gs ? p.gs[near] : p.g, p.scale);
        if constexpr (E == End::Qkv) at[i / 2][i & 1] = p.place[p.first + near];
    }
    const auto consume = [&](const auto live) {
#pragma unroll 1
        for (int kt = 0; kt < stages; ++kt) {
            const int s = kt % kStages;
            bar_wait(&sh.full[s], (unsigned) (kt / kStages) & 1u);
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                unsigned af[MM][4], bf[MN][2], sa[MM], sb[MN];
#pragma unroll
                for (int mm = 0; mm < decltype(live)::value; ++mm) {
                    const int r = first_token(mm);
                    ldsm4(af[mm][0], af[mm][1], af[mm][2], af[mm][3], sh.a_codes[s] + swizzled(r + a_row, k * 32 + a_col));
                    sa[mm] = sh.a_scales[(kt / 2) % kScaleSlots][(r + sa_row) * 4 + (kt & 1) * 2 + k];
                }
#pragma unroll
                for (int mn = 0; mn < MN; ++mn) {
                    const int r = wn * 64 + mn * 8;
                    if ((mn & 1) == 0) ldsm4(bf[mn][0], bf[mn][1], bf[mn + 1][0], bf[mn + 1][1], sh.b_codes[s] + swizzled(r + b_row, k * 32 + b_col));
                    sb[mn] = *reinterpret_cast<const unsigned*>(sh.b_scales[s] + (k * 32 + ((r + sb_row) & 31)) * 16 + (r + sb_row >> 5) * 4);
                }
#pragma unroll
                for (int mm = 0; mm < decltype(live)::value; ++mm)
#pragma unroll
                    for (int mn = 0; mn < MN; ++mn) mma_fp4(acc[mm][mn], af[mm], bf[mn][0], bf[mn][1], sa[mm], sb[mn]);
            }
            reads_before_refill();
            __syncwarp();
            if (lane == 0) bar_arrive(&sh.empty[s]);
        }
    };
    if (live > 0) {
        with_live<MM>(live, consume);
    } else {   // the barriers alone keep the producer going
        for (int kt = 0; kt < stages; ++kt) {
            bar_wait(&sh.full[kt % kStages], (unsigned) (kt / kStages) & 1u);
            __syncwarp();
            if (lane == 0) bar_arrive(&sh.empty[kt % kStages]);
        }
        return;
    }
    [[maybe_unused]] const float inv_g = E == End::Gelu ? inverse(p.to_g) : 0.0f;
    [[maybe_unused]] int part = 0, angle[MN];   // q, k or v (each whole tiles); a fragment's pair in its head
    [[maybe_unused]] __half* out[MN];           // and its place in the call's first row
    if constexpr (E == End::Qkv) {
        part = r0 / p.width;
        const int c = r0 - part * p.width;
#pragma unroll
        for (int f = 0; f < MN; ++f) {
            const int head = (c + 8 * f) / kHead, d = c + 8 * f - head * kHead;
            angle[f] = d / 2, out[f] = p.out[part] + ((size_t) head * p.n + p.first) * kHeadStride + d;
        }
    }
    [[maybe_unused]] float2 ahead[2 * MN];
    const auto residual = [&](int mm) {
#pragma unroll
        for (int i = 0; i < 2 * MN; ++i) ahead[i] = __ldcg(reinterpret_cast<const float2*>(p.x + (int64_t) min(tok[mm][i / MN], p.tokens - 1) * p.ld + r0 + 8 * (i % MN)));
    };
    if constexpr (E == End::Residual) residual(0);
    // A fragment's 32 values a thread go through each step together, so no step waits for one value's result.
#pragma unroll
    for (int mm = 0; mm < MM; ++mm) {   // (a dead fragment's sums are zero and stored nowhere)
        if (E != End::Gelu && mm >= live) break;
        const int(&t)[2] = tok[mm];
        float v[2][MN][2];   // the thread's two tokens' values
#pragma unroll
        for (int i = 0; i < 4 * MN; ++i) {
            const int h = i / 16, f = i / 2 % MN, e = i & 1;
            v[h][f][e] = __fmul_rn(acc[mm][f][2 * h + e], alpha[mm][h]);
            v[h][f][e] = __fadd_rn(v[h][f][e], e ? bias[f].y : bias[f].x);
        }
        if constexpr (E == End::Residual) {
#pragma unroll
            for (int i = 0; i < 4 * MN; ++i) v[i / 16][i / 2 % MN][i & 1] = __fadd_rn(i & 1 ? ahead[i / 2].y : ahead[i / 2].x, v[i / 16][i / 2 % MN][i & 1]);
            if (mm + 1 < live) residual(mm + 1);   // comes in while these leave
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                if (t[h] >= p.tokens) continue;
#pragma unroll
                for (int f = 0; f < MN; ++f) *reinterpret_cast<float2*>(p.x + (int64_t) t[h] * p.ld + r0 + 8 * f) = make_float2(v[h][f][0], v[h][f][1]);
            }
        } else if constexpr (E == End::Gelu) {
            // Groups of 16 values: two fragments each over a token's four lanes. Lane j of the four rounds group j of both tokens: the
            // others' largest values come to it, its factors go back, and then the codes come, four bytes from each lane.
            const int me = lane & 3, b = (row + wn * 64) / 16 + me;
            const auto pick = [](const auto(&u)[4], int j) { return j & 2 ? (j & 1 ? u[3] : u[2]) : (j & 1 ? u[1] : u[0]); };
            float m[2][4], top[2], mine[2], inv[2][4];
            uint32_t sb[2], to[4] = {};
#pragma unroll
            for (int i = 0; i < 4 * MN; ++i) v[i / 16][i / 2 % MN][i & 1] = gelu_erf(v[i / 16][i / 2 % MN][i & 1]);
#pragma unroll
            for (int i = 0; i < MN; ++i) {
                const float(&u)[MN][2] = v[i / 4];
                const int f = 2 * (i % 4);
                m[i / 4][i % 4] = fmaxf(fmaxf(fabsf(u[f][0]), fabsf(u[f][1])), fmaxf(fabsf(u[f + 1][0]), fabsf(u[f + 1][1])));
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                top[h] = pick(m[h], me);
#pragma unroll
                for (int x = 1; x < 4; ++x) top[h] = fmaxf(top[h], __shfl_xor_sync(0xffffffffu, pick(m[h], me ^ x), x));
                sb[h] = group_scale(top[h], p.to_g, inv_g, mine[h]);
#pragma unroll
                for (int j = 0; j < 4; ++j) inv[h][j] = __shfl_sync(0xffffffffu, mine[h], lane & ~3 | j);
            }
#pragma unroll
            for (int i = 0; i < 2 * MN; ++i) {   // token h's fragment 2 j + e: byte 2 h + e for lane j
                const int h = i / MN, j = i % MN / 2, e = i & 1;
                to[j] |= fp4_pair(v[h][2 * j + e][0] * inv[h][j], v[h][2 * j + e][1] * inv[h][j]) << (16 * h + 8 * e);
            }
            uint32_t w[2][2] = {};
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                const uint32_t got = x ? __shfl_xor_sync(0xffffffffu, pick(to, me ^ x), x) : pick(to, me);
                const int s = 8 * (me ^ x);
                w[0][0] |= (got & 255u) << s, w[0][1] |= (got >> 8 & 255u) << s, w[1][0] |= (got >> 16 & 255u) << s, w[1][1] |= (got >> 24) << s;
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                if (t[h] >= p.tokens) continue;
                *reinterpret_cast<uint2*>(p.to_codes + (int64_t) t[h] * (p.to_cols / 2) + 8 * b) = make_uint2(w[h][0], w[h][1]);
                p.to_scales[((int64_t) tok_tile * (p.to_cols / 256) + b / 16) * kTileBytes + (t[h] % kTileRows) * 16 + (b & 15)] = (uint8_t) sb[h];
            }
        } else {
            if (part < 2) {
                float2 cs[2][MN];
#pragma unroll
                for (int i = 0; i < 2 * MN; ++i) {
                    const int a = angle[i % MN];
                    cs[i / MN][i % MN] = p.turn[(a < 24 ? at[mm][i / MN].x * 24 : at[mm][i / MN].y * 24 - 24) + a];
                }
#pragma unroll
                for (int i = 0; i < 2 * MN; ++i) {
                    float(&u)[2] = v[i / MN][i % MN];
                    const float2 c = cs[i / MN][i % MN];
                    const float a = u[0] * c.x - u[1] * c.y;
                    u[1] = u[1] * c.x + u[0] * c.y, u[0] = a;
                }
            }
#pragma unroll
            for (int h = 0; h < 2; ++h)
                if (t[h] < p.tokens)
#pragma unroll
                    for (int f = 0; f < MN; ++f) *reinterpret_cast<__half2*>(out[f] + t[h] * kHeadStride) = __floats2half2_rn(v[h][f][0], v[h][f][1]);
        }
    }
}

// ------------------------------------------------------------------------------------------------- the attention

constexpr int kKeys = 64, kAttnStages = 3, kAttnWarps = kAttnQueries / 16;
constexpr int KS = kHead / 16, NT = kHead / 8, NK = kKeys / 8;
constexpr int kKeyBytes = kKeys * kHeadStride * 2, kAttnBars = kAttnStages * 2 * kKeyBytes;
constexpr size_t kAttnSmem = (size_t) kAttnBars + 2 * kAttnStages * 8;
static_assert(kAttnSmem <= 99 * 1024);

__device__ __forceinline__ void mma_f16(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// fp16 sums: c[0] holds row g's two columns, c[1] row g + 8's
__device__ __forceinline__ void mma_h(unsigned (&c)[2], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}

__global__ void __launch_bounds__((kAttnWarps + 1) * 32, 1)
    spans_k(const __half* __restrict__ Q, const __half* __restrict__ K, const __half* __restrict__ V, const AttnSpan* __restrict__ spans,
            int n, int width, float* __restrict__ out, int out0, float scale_log2) {
    extern __shared__ __align__(128) uint8_t sm[];
    uint64_t *full = reinterpret_cast<uint64_t*>(sm + kAttnBars), *empty = full + kAttnStages;
    const AttnSpan e = spans[blockIdx.x];
    const int h = blockIdx.y, wp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int active = (e.q1 - e.q0 + 15) / 16, tiles = (e.k1 - e.k0 + kKeys - 1) / kKeys;
    const size_t head = (size_t) h * n * kHeadStride;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < kAttnStages; ++s) bar_init(full + s, 1), bar_init(empty + s, active);
        init_seen();
    }
    __syncthreads();
    if (wp == kAttnWarps) {   // the producer
        for (int i = 0; i < tiles; ++i) {
            const int s = i % kAttnStages, k0 = e.k0 + i * kKeys, rows = min(kKeys, e.k1 - k0);
            if (i >= kAttnStages) bar_wait(empty + s, (unsigned) (i / kAttnStages - 1) & 1u);
            uint8_t* const st = sm + s * 2 * kKeyBytes;
            for (int j = rows * kHeadStride / 8 + lane; j < kKeys * kHeadStride / 8; j += 32)   // a short tile: zero rows, whose weights are zero
                reinterpret_cast<uint4*>(st)[j] = reinterpret_cast<uint4*>(st + kKeyBytes)[j] = make_uint4(0, 0, 0, 0);
            __syncwarp();
            if (lane) continue;
            const unsigned bytes = (unsigned) rows * kHeadStride * 2;
            bar_expect(full + s, 2 * bytes);
            bulk(st, K + head + (size_t) k0 * kHeadStride, bytes, full + s);
            bulk(st + kKeyBytes, V + head + (size_t) k0 * kHeadStride, bytes, full + s);
        }
        return;
    }
    if (wp >= active) return;
    unsigned qf[KS][4];
    const int ra = e.q0 + wp * 16 + g;   // the thread's rows: ra and ra + 8
#pragma unroll
    for (int ks = 0; ks < KS; ++ks)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int q = min(ra + 8 * (r & 1), e.q1 - 1);
            qf[ks][r] = *reinterpret_cast<const unsigned*>(Q + head + (size_t) q * kHeadStride + ks * 16 + 2 * t + (r >> 1) * 8);
        }
    float o[NT][4] = {}, m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    for (int i = 0; i < tiles; ++i) {
        const int s = i % kAttnStages, k0 = e.k0 + i * kKeys;
        bar_wait(full + s, (unsigned) (i / kAttnStages) & 1u);
        const __half* Kt = reinterpret_cast<const __half*>(sm + s * 2 * kKeyBytes);
        const __half* Vt = Kt + kKeys * kHeadStride;
        float sc[NK][4] = {};
#pragma unroll
        for (int ks = 0; ks < KS; ++ks)
#pragma unroll
            for (int kb = 0; kb < NK / 2; ++kb) {
                unsigned b0, b1, b2, b3;
                ldsm4(b0, b1, b2, b3, Kt + (kb * 16 + (lane & 7) + (lane >> 4) * 8) * kHeadStride + ks * 16 + (lane >> 3 & 1) * 8);
                mma_f16(sc[2 * kb], qf[ks], b0, b1);
                mma_f16(sc[2 * kb + 1], qf[ks], b2, b3);
            }
        float p[2][NK][2], gain[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float mx = -INFINITY;
#pragma unroll
            for (int c = 0; c < 2 * NK; ++c) {
                const int key = k0 + (c >> 1) * 8 + 2 * t + (c & 1);
                p[r][c >> 1][c & 1] = key < e.k1 ? sc[c >> 1][2 * r + (c & 1)] * scale_log2 : -INFINITY;
                mx = fmaxf(mx, p[r][c >> 1][c & 1]);
            }
            const float top = fmaxf(m[r], quad_max(mx));
            float sum = 0.f;
#pragma unroll
            for (int c = 0; c < 2 * NK; ++c) sum += p[r][c >> 1][c & 1] = ex2(p[r][c >> 1][c & 1] - top);
            gain[r] = ex2(m[r] - top), m[r] = top, l[r] = l[r] * gain[r] + sum;
        }
        unsigned y[NT][2] = {};
#pragma unroll
        for (int kb = 0; kb < NK / 2; ++kb) {
            const unsigned a[4] = {h2(p[0][2 * kb][0], p[0][2 * kb][1]), h2(p[1][2 * kb][0], p[1][2 * kb][1]),
                                   h2(p[0][2 * kb + 1][0], p[0][2 * kb + 1][1]), h2(p[1][2 * kb + 1][0], p[1][2 * kb + 1][1])};
#pragma unroll
            for (int dt = 0; dt < NT; dt += 2) {
                unsigned b0, b1, b2, b3;
                ldsm4t(b0, b1, b2, b3, Vt + (kb * 16 + (lane & 7) + (lane >> 3 & 1) * 8) * kHeadStride + dt * 8 + (lane >> 4) * 8);
                mma_h(y[dt], a, b0, b1);
                mma_h(y[dt + 1], a, b2, b3);
            }
        }
#pragma unroll
        for (int dt = 0; dt < NT; ++dt)
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&y[dt][r]));
                o[dt][2 * r] = __fmaf_rn(o[dt][2 * r], gain[r], v.x), o[dt][2 * r + 1] = __fmaf_rn(o[dt][2 * r + 1], gain[r], v.y);
            }
        reads_before_refill();
        __syncwarp();
        if (lane == 0) bar_arrive(empty + s);
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        float sum = l[r] + __shfl_xor_sync(0xffffffffu, l[r], 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        const float inv = 1.f / sum;
        const int q = ra + 8 * r;
        if (q >= e.q1) continue;
        float2* to = reinterpret_cast<float2*>(out + (size_t) (q - out0) * width + h * kHead + 2 * t);
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) to[4 * dt] = make_float2(o[dt][2 * r] * inv, o[dt][2 * r + 1] * inv);
    }
}

// ------------------------------------------------------------------------------------------------- host

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("the image encoder's ") + what + ": " + cudaGetErrorString(e));
}

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*, const cuuint32_t*,
                              const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
// A byte matrix [rows][cols] with nothing between its rows, copied in boxes of [box_r][box_c].
MapArg map_2d(const void* base, uint64_t cols, uint64_t rows, uint32_t box_c, uint32_t box_r, CUtensorMapSwizzle swizzle,
              CUtensorMapL2promotion promotion = CU_TENSOR_MAP_L2_PROMOTION_NONE) {
    static const EncodeFn encode = [] {
        void* f = nullptr;
        cudaDriverEntryPointQueryResult r{};
        ck(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &f, 12000, cudaEnableDefault, &r), "tensor maps");
        if (r != cudaDriverEntryPointSuccess) ck(cudaErrorNotSupported, "tensor maps");
        return reinterpret_cast<EncodeFn>(f);
    }();
    CUtensorMap m;
    const cuuint64_t dim[2] = {cols, rows}, stride[1] = {cols};
    const cuuint32_t box[2] = {box_c, box_r}, each[2] = {1, 1};
    if (encode(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base), dim, stride, box, each, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, promotion,
               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        ck(cudaErrorInvalidValue, "tensor map");
    MapArg a;
    std::memcpy(&a, &m, sizeof a);
    return a;
}

template <End E> void run_product(Product& p, const Fp4Matrix& m, const Fp4Rows& a, cudaStream_t s) {
    if (a.rows < 1) return;
    if (m.rows % kBR || m.row0 % kBR || a.cols % 256) ck(cudaErrorInvalidValue, "product's shape");
    const uint64_t K = (uint64_t) a.cols, R = (uint64_t) m.rows;
    p.a_codes = map_2d(a.codes, K / 2, (uint64_t) a.rows, 64, kBT, CU_TENSOR_MAP_SWIZZLE_64B);
    p.a_scales = map_2d(a.scales, 256, fp4_scale_bytes(a.rows, a.cols) / 256, 256, 16, CU_TENSOR_MAP_SWIZZLE_NONE);
    p.b_codes = map_2d(m.planes, K / 2, R, 64, kBR, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
    p.b_scales = map_2d(m.planes + R * K / 2, 16, R * K / 256, 16, 64, CU_TENSOR_MAP_SWIZZLE_NONE);
    p.gs = a.gs, p.g = a.g, p.bias = m.bias, p.scale = m.scale, p.tokens = a.rows, p.K = a.cols, p.row0 = m.row0;
    p.tok_tiles = (a.rows + kBT - 1) / kBT;
    ck(cudaFuncSetAttribute(product_k<E>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Tile)), "product");
    product_k<E><<<(unsigned) ((m.rows - m.row0) / kBR * p.tok_tiles), kThreads, sizeof(Tile), s>>>(p);
    ck(cudaGetLastError(), "product");
}

}  // namespace

size_t fp4_scale_bytes(int rows, int cols) { return (size_t) ((rows + kTileRows - 1) / kTileRows) * (size_t) (cols / 256) * kTileBytes; }

void launch_fp4_rows(const float* x, const float* w, const float* b, float eps, const Fp4Rows& to, cudaStream_t s) {
    if (to.rows < 1) return;
    if (to.cols != 1536) ck(cudaErrorInvalidValue, "row width");
    if (w) rows_k<1536, true><<<to.rows, kRowThreads, 0, s>>>(x, w, b, eps, to.codes, to.scales, to.gs);
    else rows_k<1536, false><<<to.rows, kRowThreads, 0, s>>>(x, w, b, eps, to.codes, to.scales, to.gs);
    ck(cudaGetLastError(), "rounding");
}

void launch_fp4_residual(const Fp4Matrix& m, const Fp4Rows& a, float* x, cudaStream_t s) {
    Product p{};
    p.x = x, p.ld = m.rows;
    run_product<End::Residual>(p, m, a, s);
}

void launch_fp4_gelu(const Fp4Matrix& m, const Fp4Rows& a, const Fp4Rows& to, cudaStream_t s) {
    Product p{};
    p.to_codes = to.codes, p.to_scales = to.scales, p.to_g = to.g, p.to_cols = to.cols;
    run_product<End::Gelu>(p, m, a, s);
}

void launch_fp4_qkv(const Fp4Matrix& m, const Fp4Rows& a, const float2* turn, const short2* place, int heads, int n, int first,
                    uint16_t* q, uint16_t* k, uint16_t* v, cudaStream_t s) {
    Product p{};
    p.turn = turn, p.place = place, p.width = heads * kHead, p.n = n, p.first = first;
    p.out[0] = (__half*) q, p.out[1] = (__half*) k, p.out[2] = (__half*) v;
    if (p.width % kBR || m.rows != 3 * p.width) ck(cudaErrorInvalidValue, "product's shape");
    run_product<End::Qkv>(p, m, a, s);
}

void launch_attention_spans(const uint16_t* q, const uint16_t* k, const uint16_t* v, const AttnSpan* spans, int count, int n,
                            int heads, float* out, int out0, cudaStream_t s) {
    if (count < 1) return;
    ck(cudaFuncSetAttribute(spans_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kAttnSmem), "attention");
    spans_k<<<dim3((unsigned) count, (unsigned) heads), (kAttnWarps + 1) * 32, kAttnSmem, s>>>(
        (const __half*) q, (const __half*) k, (const __half*) v, spans, n, heads * kHead, out, out0, 1.4426950408889634f / sqrtf((float) kHead));
    ck(cudaGetLastError(), "attention");
}

}  // namespace basalt::models::museglimmer::vision
