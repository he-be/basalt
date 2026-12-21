// src/models/museglimmer/kernels/tp.cu - see basalt/models/museglimmer/tp.hpp.
#include "basalt/models/museglimmer/tp.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer::tp {
namespace {

namespace bk = basalt::kernels;

constexpr int kThreads = 256;
constexpr long long kTimeout = 20000000000LL;   // clock cycles (~10 s) before a wait gives up

__device__ __forceinline__ void st_release_sys(uint64_t* p, uint64_t v) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ uint64_t ld_acquire_sys(const uint64_t* p) {
    uint64_t v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ void wait_ge(const uint64_t* flag, uint64_t ep, uint32_t* error) {
    const long long t0 = clock64();
    unsigned spins = 0;
    while (ld_acquire_sys(flag) < ep) {
        if ((++spins & 1023u) == 0 && (*(volatile uint32_t*) error != 0 || clock64() - t0 > kTimeout)) {
            *(volatile uint32_t*) error = 1;
            __threadfence_system();
            return;
        }
    }
}

__device__ __forceinline__ uint2 to_bf16x4(float4 v) {
    __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
    return make_uint2(*reinterpret_cast<uint32_t*>(&a), *reinterpret_cast<uint32_t*>(&b));
}
__device__ __forceinline__ float4 from_bf16x4(uint2 u) {
    const float2 a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ float4 round_bf16(float4 v) { return from_bf16x4(to_bf16x4(v)); }

// block b: elements [b * per, min(n, (b + 1) * per)), its own flag and epoch
template <bool F32>
__global__ void __launch_bounds__(kThreads) allreduce_kernel(float* __restrict__ buf, int64_t n, int64_t per, Link l) {
    bk::pdl_wait();
    __shared__ uint64_t s_ep;
    const int b = blockIdx.x, tid = threadIdx.x;
    if (tid == 0) {
        const uint64_t ep = l.epochs[b] + 1;
        l.epochs[b] = ep;
        s_ep = ep;
    }
    __syncthreads();
    const uint64_t ep = s_ep;
    const int64_t slot = (int64_t) (ep % kSlots) * l.max_elems;
    const int64_t i0 = (int64_t) b * per, i1 = min(n, i0 + per);
    const float4* in = reinterpret_cast<const float4*>(buf);
    // the partial to the peer, rounded to the transport
    for (int64_t i = i0 + 4 * tid; i < i1; i += 4 * kThreads) {
        const float4 v = in[i / 4];
        if (F32) __stcg(reinterpret_cast<float4*>(static_cast<float*>(l.peer_recv) + slot + i), v);
        else __stcg(reinterpret_cast<uint2*>(static_cast<uint16_t*>(l.peer_recv) + slot + i), to_bf16x4(v));
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys(l.peer_flags + b, ep);
        wait_ge(l.flags + b, ep, l.error);
    }
    __syncthreads();
    // the peer's partial plus this rank's, both as transported: the same sum on both ranks
    float4* out = reinterpret_cast<float4*>(buf);
    for (int64_t i = i0 + 4 * tid; i < i1; i += 4 * kThreads) {
        float4 v = in[i / 4], p;
        if (F32) {
            p = __ldcg(reinterpret_cast<const float4*>(static_cast<const float*>(l.recv) + slot + i));
        } else {
            v = round_bf16(v);
            p = from_bf16x4(__ldcg(reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(l.recv) + slot + i)));
        }
        out[i / 4] = make_float4(v.x + p.x, v.y + p.y, v.z + p.z, v.w + p.w);
    }
}

__global__ void signal_kernel(Link l, int ch) {
    bk::pdl_wait();
    const int at = kMaxBlocks + ch;
    const uint64_t ep = l.epochs[at] + 1;
    l.epochs[at] = ep;
    __threadfence_system();
    st_release_sys(l.peer_flags + at, ep);
}

__global__ void wait_kernel(Link l, int ch) {
    bk::pdl_wait();
    const int at = kMaxBlocks + ch;
    const uint64_t ep = l.epochs[at] + 1;
    l.epochs[at] = ep;
    wait_ge(l.flags + at, ep, l.error);
    __threadfence_system();
}

__global__ void add_bf16_kernel(float4* __restrict__ y, const uint2* __restrict__ b, int64_t n4) {
    bk::pdl_wait();
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x) {
        const float4 v = y[i], p = from_bf16x4(b[i]);
        y[i] = make_float4(v.x + p.x, v.y + p.y, v.z + p.z, v.w + p.w);
    }
}

// a warp a row
__global__ void row_amax_kernel(const float* __restrict__ x, int64_t rows, int64_t cols, int64_t ld, float* __restrict__ out) {
    bk::pdl_wait();
    const int lane = threadIdx.x & 31;
    const int64_t r = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const float4* xr = reinterpret_cast<const float4*>(x + r * ld);
    float m = 0.0f;
    for (int64_t c = lane; c < cols / 4; c += 32) {
        const float4 v = xr[c];
        m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) out[r] = m;
}

__global__ void max_into_kernel(float* __restrict__ a, const float* __restrict__ b, int64_t n) {
    bk::pdl_wait();
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) a[i] = fmaxf(a[i], b[i]);
}

// [ablation] a block a row: the row's dot with v, then the row less s times it along v (and the norm after it)
template <int kT>
__device__ float block_sum_f(float v) {
    __shared__ float part[kT / 32];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < kT / 32; ++i) t += part[i];
    __syncthreads();
    return t;
}

__global__ void __launch_bounds__(256) project_kernel(float* __restrict__ y, int width, const float* __restrict__ v, float s,
                                                      const float* __restrict__ next_w, float eps, uint16_t* __restrict__ act,
                                                      float* __restrict__ xn) {
    bk::pdl_wait();
    float* row = y + (size_t) blockIdx.x * width;
    float d = 0.f;
    for (int i = threadIdx.x; i < width; i += 256) d += row[i] * v[i];
    const float k = s * block_sum_f<256>(d);
    float ss = 0.f;
    for (int i = threadIdx.x; i < width; i += 256) {
        const float x = row[i] - k * v[i];
        row[i] = x;
        ss += x * x;
    }
    if (!next_w) return;
    const float in = 1.0f / sqrtf(block_sum_f<256>(ss) / (float) width + eps);
    for (int i = threadIdx.x; i < width; i += 256) {
        const float o = row[i] * in * next_w[i];
        if (act) act[(size_t) blockIdx.x * width + i] = bk::bf16_from_f32(o);
        if (xn) xn[(size_t) blockIdx.x * width + i] = o;
    }
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("museglimmer tp ") + what + ": " + cudaGetErrorString(e));
}

}  // namespace

void allreduce(float* buf, int64_t n, const Link& l, void* stream) {
    if (n <= 0) return;
    if (n % 8 || n > l.max_elems) throw std::invalid_argument("museglimmer tp allreduce: n not a multiple of 8 or past the slot");
    int blocks = (int) ((n + 2047) / 2048);
    blocks = blocks < 1 ? 1 : blocks > kMaxBlocks ? kMaxBlocks : blocks;
    const int64_t per = ((n + blocks - 1) / blocks + 7) / 8 * 8;
    blocks = (int) ((n + per - 1) / per);
    const cudaStream_t st = (cudaStream_t) stream;
    if (l.fp32) bk::launch_pdl(allreduce_kernel<true>, dim3((unsigned) blocks), dim3(kThreads), 0, st, buf, n, per, l);
    else bk::launch_pdl(allreduce_kernel<false>, dim3((unsigned) blocks), dim3(kThreads), 0, st, buf, n, per, l);
    check("allreduce");
}

void add_bf16(float* y, const uint16_t* b, int64_t n, void* stream) {
    if (n <= 0) return;
    if (n % 4) throw std::invalid_argument("museglimmer tp add_bf16: n not a multiple of 4");
    const int64_t n4 = n / 4;
    const int blocks = (int) std::min<int64_t>((n4 + kThreads - 1) / kThreads, 1024);
    bk::launch_pdl(add_bf16_kernel, dim3((unsigned) blocks), dim3(kThreads), 0, (cudaStream_t) stream, (float4*) y, (const uint2*) b, n4);
    check("add_bf16");
}

void row_amax(const float* x, int64_t rows, int64_t cols, int64_t ld, float* out, void* stream) {
    if (rows <= 0) return;
    if (cols % 4 || ld % 4) throw std::invalid_argument("museglimmer tp row_amax: cols and ld multiples of 4");
    bk::launch_pdl(row_amax_kernel, dim3((unsigned) ((rows + 7) / 8)), dim3(kThreads), 0, (cudaStream_t) stream, x, rows, cols, ld, out);
    check("row_amax");
}

void max_into(float* a, const float* b, int64_t n, void* stream) {
    if (n <= 0) return;
    bk::launch_pdl(max_into_kernel, dim3((unsigned) std::min<int64_t>((n + kThreads - 1) / kThreads, 64)), dim3(kThreads), 0,
                   (cudaStream_t) stream, a, b, n);
    check("max_into");
}

void project_rows(float* y, int rows, int width, const float* v, float s, void* stream) {
    if (rows <= 0 || !v) return;
    bk::launch_pdl(project_kernel, dim3((unsigned) rows), dim3(256), 0, (cudaStream_t) stream, y, width, v, s, (const float*) nullptr, 0.f,
                   (uint16_t*) nullptr, (float*) nullptr);
    check("project_rows");
}

void project_norm_rows(float* x, int rows, int width, const float* v, float s, const float* next_w, float eps, void* act, float* xn,
                       void* stream) {
    if (rows <= 0 || !v) return;
    bk::launch_pdl(project_kernel, dim3((unsigned) rows), dim3(256), 0, (cudaStream_t) stream, x, width, v, s, next_w, eps,
                   (uint16_t*) act, xn);
    check("project_norm_rows");
}

void signal(const Link& l, int ch, void* stream) {
    bk::launch_pdl(signal_kernel, dim3(1), dim3(1), 0, (cudaStream_t) stream, l, ch);
    check("signal");
}

void wait(const Link& l, int ch, void* stream) {
    bk::launch_pdl(wait_kernel, dim3(1), dim3(1), 0, (cudaStream_t) stream, l, ch);
    check("wait");
}

}  // namespace basalt::models::museglimmer::tp
