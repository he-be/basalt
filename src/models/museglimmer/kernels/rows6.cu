// src/models/museglimmer/kernels/rows6.cu - a decision read's sums over two cards (rows6.hpp).
#include "basalt/models/museglimmer/rows6.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;
constexpr int kSumThreads = 416, kHeld = 1;   // a thread holds kHeld times 16 values of the row
constexpr int kSumBlocks = 2;   // rows an SM holds at a time: the registers they leave a thread
constexpr int kMaxWidth = kSumThreads * kHeld * 16;

struct Codes {
    uint32_t w[3];
};

// 16 codes of 6 bits, value i at bit 6 i
__device__ __forceinline__ float decode(const Codes& c, int i, float scale) {
    const int at = 6 * i, k = at >> 5, s = at & 31;
    uint32_t q = c.w[k] >> s;
    if (s > 26) q |= c.w[k + 1] << (32 - s);
    return (float) ((int) (q << 26) >> 26) * scale;
}

__device__ __forceinline__ float block_sum(float v) {
    __shared__ float part[kSumThreads / 32];
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < kSumThreads / 32; ++i) s += part[i];
    __syncthreads();   // the words may be written again
    return s;
}

__device__ __forceinline__ float block_max(float v) {
    __shared__ float part[kSumThreads / 32];
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < kSumThreads / 32; ++i) m = fmaxf(m, part[i]);
    return m;
}

// values [16 i, 16 i + 16) of row r of a card's packed rows
__device__ __forceinline__ void values(float (&v)[16], const uint8_t* y, int r, int rows, int, int piece, int i) {
    const int at = i / (piece / 16);
    i -= at * (piece / 16);
    const uint32_t* codes = reinterpret_cast<const uint32_t*>(y + ((size_t) at * rows + r) * row6_bytes(piece));
    const float s = bk::f32_from_bf16(reinterpret_cast<const uint16_t*>(codes + piece / 16 * 3)[i >> 1]);
    const Codes c{{codes[3 * i], codes[3 * i + 1], codes[3 * i + 2]}};
#pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = decode(c, j, s);
}
__device__ __forceinline__ void values(float (&v)[16], const uint16_t* y, int r, int, int width, int, int i) {
    const uint4* p = reinterpret_cast<const uint4*>(y + (size_t) r * width) + 2 * i;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint4 a = p[j];
        const uint32_t w[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) v[8 * j + 2 * k] = __uint_as_float(w[k] << 16), v[8 * j + 2 * k + 1] = __uint_as_float(w[k] & 0xffff0000u);
    }
}

struct Next {   // NextInput, its rows' first code and the packed scales
    const float *norm, *fixed;
    uint8_t *codes, *scales;
    float* gs;
    int64_t row0;
};
constexpr int kTile = 256;   // fp4_dense.hpp's packed layout: scales in tiles of 256 tokens x 256 values, 16 bytes a token

template <class T>
__global__ void __launch_bounds__(kSumThreads, kSumBlocks) sum_kernel(float* __restrict__ x, const T* __restrict__ y0, const T* __restrict__ y1, const float* __restrict__ w,
                                                          float eps, int rows, int width, int piece, Next next, float next_eps) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int r = blockIdx.x;
    const auto scale_at = [&](int b) {
        const int64_t t = next.row0 + r;
        return next.scales + (t / kTile * (width / 256) + b / 16) * (kTile * 16) + (t % kTile) * 16 + (b & 15);
    };
    if (r >= rows) {   // the padding of the last token tile: zero scales
        for (int b = threadIdx.x; b < width / 16; b += kSumThreads) *scale_at(b) = 0;
        return;
    }
    float v[kHeld][16], ss = 0.f;
#pragma unroll
    for (int h = 0; h < kHeld; ++h) {
        const int i = threadIdx.x + h * kSumThreads;
        if (i >= width / 16) continue;
        float b[16];
        values(v[h], y0, r, rows, width, piece, i);
        values(b, y1, r, rows, width, piece, i);
#pragma unroll
        for (int j = 0; j < 16; ++j) v[h][j] = __fadd_rn(v[h][j], b[j]), ss = __fmaf_rn(v[h][j], v[h][j], ss);
    }
    const float inv = 1.0f / sqrtf(block_sum(ss) / (float) width + eps);
    ss = 0.f;
#pragma unroll
    for (int h = 0; h < kHeld; ++h) {
        const int i = threadIdx.x + h * kSumThreads;
        if (i >= width / 16) continue;
        float4* xr = reinterpret_cast<float4*>(x + (size_t) r * width) + 4 * i;
        const float4* wr = reinterpret_cast<const float4*>(w) + 4 * i;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 u = wr[j];
            float4 a = xr[j];
            a.x = __fmaf_rn(__fmul_rn(v[h][4 * j], inv), u.x, a.x);
            a.y = __fmaf_rn(__fmul_rn(v[h][4 * j + 1], inv), u.y, a.y);
            a.z = __fmaf_rn(__fmul_rn(v[h][4 * j + 2], inv), u.z, a.z);
            a.w = __fmaf_rn(__fmul_rn(v[h][4 * j + 3], inv), u.w, a.w);
            xr[j] = a;
            v[h][4 * j] = a.x, v[h][4 * j + 1] = a.y, v[h][4 * j + 2] = a.z, v[h][4 * j + 3] = a.w;
            ss = __fmaf_rn(a.x, a.x, __fmaf_rn(a.y, a.y, __fmaf_rn(a.z, a.z, __fmaf_rn(a.w, a.w, ss))));
        }
    }
    if (!next.codes) return;
    // fp4_dense.cu's quantize_kernel on the rows just written, while the block holds them
    const float inv_rms = rsqrtf(block_sum(ss) / (float) width + next_eps);
    float amax = 0.f;
#pragma unroll
    for (int h = 0; h < kHeld; ++h) {
        const int i = threadIdx.x + h * kSumThreads;
        if (i >= width / 16) continue;
        const float4* wr = reinterpret_cast<const float4*>(next.norm) + 4 * i;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 u = wr[j];
            v[h][4 * j] *= inv_rms * u.x, v[h][4 * j + 1] *= inv_rms * u.y, v[h][4 * j + 2] *= inv_rms * u.z, v[h][4 * j + 3] *= inv_rms * u.w;
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(v[h][j]));
    }
    const float g = next.fixed ? *next.fixed : block_max(amax) * (1.0f / (6.0f * 448.0f));
    if (threadIdx.x == 0) next.gs[r] = g;
    const float raw_inv_g = g > 0.0f ? 1.0f / g : 0.0f, inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
#pragma unroll
    for (int h = 0; h < kHeld; ++h) {
        const int i = threadIdx.x + h * kSumThreads;
        if (i >= width / 16) continue;
        float m = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) m = fmaxf(m, fabsf(v[h][j]));
        const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(m * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        const float sd_g = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3))) * g;
        const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f, to_code = isfinite(raw_inv) ? raw_inv : 0.0f;
        uint32_t c[2] = {0, 0};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned short two;
            asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
                : "=h"(two) : "f"(v[h][2 * j] * to_code), "f"(v[h][2 * j + 1] * to_code));   // the first source is the high nibble
            c[j >> 2] |= (uint32_t) (two & 0xff) << (8 * (j & 3));
        }
        *reinterpret_cast<uint2*>(next.codes + (size_t) r * (width / 2) + 8 * i) = make_uint2(c[0], c[1]);
        *scale_at(i) = (uint8_t) sb;
    }
}

template <class T>
void launch(float* x, const T* y0, const T* y1, const float* w, float eps, int rows, int width, int piece, const NextInput* in, void* stream) {
    Next n{};
    int grid = rows;
    if (in) {
        uint8_t* const act = static_cast<uint8_t*>(in->act);
        n = {in->norm, in->fixed, act + (size_t) in->row0 * (width / 2), act + (size_t) in->act_rows * (width / 2), in->gs + in->row0, in->row0};
        if (in->row0 + rows == in->act_rows) grid = (int) ((in->act_rows + kTile - 1) / kTile * kTile - in->row0);
    }
    bk::launch_pdl(sum_kernel<T>, dim3((unsigned) grid), dim3(kSumThreads), 0, (cudaStream_t) stream, x, y0, y1, w, eps, rows, width, piece, n,
                   in ? in->eps : 0.f);
}

void check(const char* what, bool dims) {
    if (!dims) throw std::invalid_argument(std::string("museglimmer ") + what + ": unsupported width");
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string("museglimmer ") + what + ": " + cudaGetErrorString(e));
}

}  // namespace

void sum_rows6_add_norm(float* x, const uint8_t* y0, const uint8_t* y1, const float* w, float eps, int rows, int width, int piece, const NextInput* next, void* stream) {
    if (rows <= 0) return;
    check("sum_rows6_add_norm", width % 256 == 0 && width <= kMaxWidth && piece > 0 && width % piece == 0 && piece % 32 == 0);
    launch(x, y0, y1, w, eps, rows, width, piece, next, stream);
    check("sum_rows6_add_norm", true);
}

void sum_add_norm(float* x, const uint16_t* y0, const uint16_t* y1, const float* w, float eps, int rows, int width, const NextInput* next, void* stream) {
    if (rows <= 0) return;
    check("sum_add_norm", width % 256 == 0 && width <= kMaxWidth);
    launch(x, y0, y1, w, eps, rows, width, width, next, stream);
    check("sum_add_norm", true);
}

}  // namespace basalt::models::museglimmer
