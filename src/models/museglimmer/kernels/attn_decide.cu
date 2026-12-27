// src/models/museglimmer/kernels/attn_decide.cu - the attention of a decision read (decide.hpp): attn_prompt's arithmetic over
// fp16 cells (keys in tiles of 48, a producer warp and 7 consumer warps, scores in fp32, a tile's weighted values in fp16
// joined in fp32), each row over two runs of cells given by a table instead of the causal prefix: the state and the row's own
// question block. A block reads the union of its rows' runs and masks each row to its own.
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;
constexpr int HD = kHeadDim, kKeys = 48, kStages = 3, kCons = 7;
constexpr int KS = HD / 16, NT = HD / 8, NK = kKeys / 8;
constexpr int kStage = 2 * kKeys * HD * 2;   // bytes: a tile's keys, then its values
constexpr int kBarAt = kStages * kStage;
constexpr size_t kSmem = (size_t) kBarAt + 2 * kStages * 8;
constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ unsigned su32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(su32(p)));
}
__device__ __forceinline__ void ldsm4t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(su32(p)));
}
__device__ __forceinline__ void mma(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// The same product with fp16 accumulators: c[0] holds row g's two columns, c[1] row g + 8's.
__device__ __forceinline__ void mma_h(unsigned (&c)[2], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ float qmax(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float qsum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ void bar_init(uint64_t* b, unsigned n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(su32(b)), "r"(n));
}
__device__ __forceinline__ void bar_expect(uint64_t* b, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(su32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(su32(b)) : "memory");
}
__device__ __forceinline__ void bar_wait(uint64_t* b, unsigned parity) {
    asm volatile(
        "{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}\n" ::"r"(su32(b)),
        "r"(parity)
        : "memory");
}
// a box of the map at (c0, c1, c2) into shared memory, its bytes counted on b
__device__ __forceinline__ void tma3(void* dst, const void* map, int c0, int c1, int c2, uint64_t* b) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
                 " [%0], [%1, {%2, %3, %4}], [%5];\n" ::"r"(su32(dst)),
                 "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(su32(b))
                 : "memory");
}
__device__ __forceinline__ void tma2(void* dst, const void* map, int c0, int c1, uint64_t* b) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
                 " [%0], [%1, {%2, %3}], [%4];\n" ::"r"(su32(dst)),
                 "l"(map), "r"(c0), "r"(c1), "r"(su32(b))
                 : "memory");
}

// A tensor map as a kernel argument (as fp4_dense.cu: the bytes at the alignment the hardware needs)
struct alignas(64) MapArg {
    unsigned long long w[16];
};
static_assert(sizeof(MapArg) == sizeof(CUtensorMap), "a map argument is the map's size");

// A tile of kKeys rows of HD halves in shared memory: two [kKeys][64] halves of the columns, each in the 128-byte swizzle
// the tensor copies write (a row's 16-byte pieces in the order of their index xor the row's index mod 8), so the
// ldmatrix reads of 8 rows find 8 different banks.
template <int kKeys> __device__ __forceinline__ int sw(int r, int c) {
    return (c >> 6) * kKeys * 64 + r * 64 + ((((c & 63) >> 3) ^ (r & 7)) << 3) + (c & 7);
}

struct DecideArgs {
    MapArg kmap, vmap;
    const float* q;
    const float* gate;
    int64_t ld_gate;
    const int32_t* runs;
    float* out;
    int n_head, n_kv;
    int big, split, small;
};

__global__ void __launch_bounds__((kCons + 1) * 32, 1) attn_decide_kernel(const __grid_constant__ DecideArgs a, int rows) {
    extern __shared__ __align__(1024) uint8_t sm[];   // 1024: the swizzle's pattern is of the address
    uint64_t* full = reinterpret_cast<uint64_t*>(sm + kBarAt);
    uint64_t* empty = full + kStages;
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int n_kv = a.n_kv, G = a.n_head / n_kv;
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3, wp = tid >> 5;
    const int b = blockIdx.x;
    const bool big = b < a.big;
    int h, j;
    if (big) {
        const int big_per_h = a.big / n_kv;
        h = b / big_per_h, j = b - h * big_per_h;
    } else {
        const int small_per_h = (a.split + a.small - 1) / a.small, rem = b - a.big;
        h = rem / small_per_h, j = rem - h * small_per_h;
    }
    const int top = big ? rows : a.split, per = big ? 16 * kCons / G : a.small;
    const int last = top - 1 - j * per, first = max(0, top - (j + 1) * per);
    const int P = last - first + 1;
    const int active = (P * G + 15) / 16;
    // the block's two runs of tiles: the unions of its rows' (an empty run has end <= begin)
    int lo[2] = {INT_MAX, INT_MAX}, hi[2] = {0, 0};
    for (int r = first; r <= last; ++r) {
        const int4 u = *reinterpret_cast<const int4*>(a.runs + (size_t) r * 4);
        if (u.y > u.x) lo[0] = min(lo[0], u.x), hi[0] = max(hi[0], u.y);
        if (u.w > u.z) lo[1] = min(lo[1], u.z), hi[1] = max(hi[1], u.w);
    }
    const int ta = hi[0] ? lo[0] / kKeys : 0, na = hi[0] ? (hi[0] - 1) / kKeys - ta + 1 : 0;
    const int tb = hi[1] ? lo[1] / kKeys : 0, nb = hi[1] ? (hi[1] - 1) / kKeys - tb + 1 : 0;
    const int n = na + nb;   // at least one: every row reads its own cell
    const auto tile_of = [&](int i) { return i < na ? ta + i : tb + i - na; };
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) bar_init(full + s, 1), bar_init(empty + s, active);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    if (wp == kCons) {   // the producer
        if (lane != 0) return;
        for (int i = 0; i < n; ++i) {
            const int s = i % kStages, c0 = tile_of(i) * kKeys;
            if (i >= kStages) bar_wait(empty + s, (unsigned) ((i / kStages - 1) & 1));
            uint8_t* st = sm + s * kStage;
            bar_expect(full + s, kStage);
            tma3(st, &a.kmap, 0, h, c0, full + s);
            tma3(st + kKeys * 128, &a.kmap, 64, h, c0, full + s);
            tma3(st + kKeys * HD * 2, &a.vmap, 0, h, c0, full + s);
            tma3(st + kKeys * HD * 2 + kKeys * 128, &a.vmap, 64, h, c0, full + s);
        }
        return;
    }
    if (wp >= active) return;
    int rrow[2], rhead[2], run[2][4];
    bool rok[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int rr = wp * 16 + g + 8 * e;
        rok[e] = rr < P * G;
        rrow[e] = rok[e] ? first + rr % P : last;
        rhead[e] = h * G + (rok[e] ? rr / P : 0);
        const int4 u = *reinterpret_cast<const int4*>(a.runs + (size_t) rrow[e] * 4);
        run[e][0] = u.x, run[e][1] = u.y, run[e][2] = u.z, run[e][3] = u.w;
    }
    unsigned qf[KS][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int e = r & 1, d = ks * 16 + 2 * t + (r >> 1) * 8;
            const float2 v = *reinterpret_cast<const float2*>(a.q + ((size_t) rrow[e] * a.n_head + rhead[e]) * HD + d);
            qf[ks][r] = h2(v.x, v.y);
        }
    float o[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    for (int i = 0; i < n; ++i) {
        const int s = i % kStages, k0 = tile_of(i) * kKeys, w = i < na ? 0 : 2;
        bar_wait(full + s, (unsigned) ((i / kStages) & 1));
        const __half* Kt = reinterpret_cast<const __half*>(sm + s * kStage);
        const __half* Vt = Kt + kKeys * HD;
        float sc[NK][4] = {};
#pragma unroll
        for (int ks = 0; ks < KS; ++ks)
#pragma unroll
            for (int kb = 0; kb < kKeys / 16; ++kb) {
                unsigned b0, b1, b2, b3;
                ldsm4(b0, b1, b2, b3, Kt + sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 4) << 3), ks * 16 + ((lane >> 3) & 1) * 8));
                mma(sc[2 * kb], qf[ks], b0, b1);
                mma(sc[2 * kb + 1], qf[ks], b2, b3);
            }
        float p[2][NK][2], gain[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float v[NK][2], mx = -INFINITY;
            const int k_lo = run[e][w], k_hi = run[e][w + 1];
#pragma unroll
            for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int key = k0 + nt * 8 + 2 * t + c;
                    v[nt][c] = key >= k_lo && key < k_hi ? sc[nt][2 * e + c] * kLog2e : -INFINITY;
                    mx = fmaxf(mx, v[nt][c]);
                }
            mx = qmax(mx);
            const float mn = fmaxf(m[e], mx), corr = mn == -INFINITY ? 1.f : ex2(m[e] - mn);
            float sum = 0.f;
#pragma unroll
            for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    p[e][nt][c] = v[nt][c] == -INFINITY ? 0.f : ex2(v[nt][c] - mn);
                    sum += p[e][nt][c];
                }
            l[e] = l[e] * corr + sum, m[e] = mn, gain[e] = corr;
        }
        unsigned y[NT][2] = {};
#pragma unroll
        for (int kb = 0; kb < kKeys / 16; ++kb) {
            const unsigned pa[4] = {h2(p[0][2 * kb][0], p[0][2 * kb][1]), h2(p[1][2 * kb][0], p[1][2 * kb][1]),
                                    h2(p[0][2 * kb + 1][0], p[0][2 * kb + 1][1]), h2(p[1][2 * kb + 1][0], p[1][2 * kb + 1][1])};
#pragma unroll
            for (int dt = 0; dt < NT; dt += 2) {
                unsigned b0, b1, b2, b3;
                ldsm4t(b0, b1, b2, b3, Vt + sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, dt * 8 + (lane >> 4) * 8));
                mma_h(y[dt], pa, b0, b1);
                mma_h(y[dt + 1], pa, b2, b3);
            }
        }
#pragma unroll
        for (int dt = 0; dt < NT; ++dt)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&y[dt][e]));
                o[dt][2 * e] = __fmaf_rn(o[dt][2 * e], gain[e], v.x);
                o[dt][2 * e + 1] = __fmaf_rn(o[dt][2 * e + 1], gain[e], v.y);
            }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // reads before the refill
        __syncwarp();
        if (lane == 0) bar_arrive(empty + s);
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float inv = 1.f / qsum(l[e]);
        if (!rok[e]) continue;
        float* out = a.out + ((size_t) rrow[e] * a.n_head + rhead[e]) * HD + 2 * t;
        const float* gt = a.gate + (size_t) rrow[e] * a.ld_gate + (size_t) rhead[e] * HD + 2 * t;
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) {
            const float2 gv = *reinterpret_cast<const float2*>(gt + dt * 8);
            *reinterpret_cast<float2*>(out + dt * 8) = make_float2(o[dt][2 * e] * inv * (1.0f / (1.0f + expf(-gv.x))),
                                                                   o[dt][2 * e + 1] * inv * (1.0f / (1.0f + expf(-gv.y))));
        }
    }
}

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* q = nullptr;
        cudaDriverEntryPointQueryResult r{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &q, 12000, cudaEnableDefault, &r) != cudaSuccess ||
            r != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(q);
    }();
    return f;
}

MapArg encode(CUtensorMapDataType type, int rank, const void* base, const cuuint64_t* dim, const cuuint64_t* stride,
              const cuuint32_t* box, CUtensorMapSwizzle swz) {
    const EncodeFn f = encode_fn();
    if (f == nullptr) throw std::runtime_error("museglimmer attn_decide: cuTensorMapEncodeTiled is unavailable");
    const cuuint32_t es[3] = {1, 1, 1};
    CUtensorMap m;
    if (f(&m, type, (cuuint32_t) rank, const_cast<void*>(base), dim, stride, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
          CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        throw std::runtime_error("museglimmer attn_decide: a cache's tensor map failed");
    MapArg d;
    std::memcpy(&d, &m, sizeof d);
    return d;
}

int device_sms() {
    int dev = 0, sms = 1;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    return sms;
}

}  // namespace

void attn_decide(const AttnDecide& p, int rows, void* stream) {
    if (rows <= 0) return;
    const int G = p.sh.n_kv > 0 ? p.sh.n_head / p.sh.n_kv : 0;
    if (p.sh.hd != HD || G < 1 || p.sh.n_head % p.sh.n_kv || (16 * kCons) % G || !p.runs || p.cells < 1 || p.cells > p.kv.cap)
        throw std::invalid_argument("museglimmer attn_decide: unsupported shape");
    DecideArgs a{};
    a.q = p.q, a.gate = p.gate, a.ld_gate = p.ld_gate, a.runs = p.runs, a.out = p.out, a.n_head = p.sh.n_head, a.n_kv = p.sh.n_kv;
    const int64_t cb = kv_cell_bytes(KvType::F16, p.sh.n_kv, HD);
    const cuuint64_t dim[3] = {HD, (cuuint64_t) p.sh.n_kv, (cuuint64_t) p.cells};   // later cells may be unwritten: read as zeros
    const cuuint32_t box[3] = {64, 1, kKeys};
    const cuuint64_t ks[2] = {HD * 2, (cuuint64_t) (p.kv.cs ? p.kv.cs : cb)}, vs[2] = {HD * 2, (cuuint64_t) (p.kv.vcs ? p.kv.vcs : cb)};
    a.kmap = encode(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, p.kv.k, dim, ks, box, CU_TENSOR_MAP_SWIZZLE_128B);
    a.vmap = encode(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, p.kv.v, dim, vs, box, CU_TENSOR_MAP_SWIZZLE_128B);
    // blocks as attn_prompt's: whole waves of full blocks, then the remaining positions in one wave of smaller ones
    const int sms = device_sms(), n_kv = p.sh.n_kv, per = 16 * kCons / G, full = n_kv * ((rows + per - 1) / per);
    a.big = full / sms * sms / n_kv * n_kv;
    a.split = rows - std::min(rows, a.big / n_kv * per);
    int grid = a.big;
    if (a.split > 0) {
        a.small = std::min(per, (a.split * n_kv + sms - 1) / sms);
        grid += n_kv * ((a.split + a.small - 1) / a.small);
    }
    static_assert(kSmem <= 99 * 1024, "one block an SM");
    cudaFuncSetAttribute(attn_decide_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kSmem);
    bk::launch_pdl(attn_decide_kernel, dim3((unsigned) grid), dim3((kCons + 1) * 32), kSmem, (cudaStream_t) stream, a, rows);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer attn_decide: ") + cudaGetErrorString(e));
}

}  // namespace basalt::models::museglimmer
