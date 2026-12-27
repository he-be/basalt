// tests/models/museglimmer/attn_decide_parity.cpp - a decision read's attention against a CPU reference in double: a state read
// both ways (global) or causally (window), question blocks that see the state and themselves, over 1 and 2 key/value heads.
// Also: a row's bits do not change with the blocks beside it, and cells past the read ones never matter. Exits 77 without a GPU.
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace mg = basalt::models::museglimmer;

namespace {

int g_failures = 0;
void ck(cudaError_t e) {
    if (e != cudaSuccess) std::printf("FAIL cuda: %s\n", cudaGetErrorString(e)), std::exit(1);
}
template <class T>
T* up(const std::vector<T>& v) {
    T* d;
    ck(cudaMalloc(&d, v.size() * sizeof(T)));
    ck(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

void run(int KV, int window, int S, const std::vector<int>& blocks) {
    constexpr int HD = mg::kHeadDim, G = 16;
    const int H = KV * G;
    int rows = S;
    for (int b : blocks) rows += b;
    std::vector<int32_t> runs;
    for (int p = 0; p < S; ++p) runs.insert(runs.end(), {window ? std::max(0, p - window + 1) : 0, window ? p + 1 : S, 0, 0});
    for (int at = S, k = 0; k < (int) blocks.size(); at += blocks[(size_t) k++])
        for (int i = 0; i < blocks[(size_t) k]; ++i)
            runs.insert(runs.end(), {window ? std::min(S, std::max(0, S + i - window + 1)) : 0, S,
                                     window ? std::max(at, at + i - window + 1) : at, at + (window ? i + 1 : blocks[(size_t) k])});
    std::mt19937 rng(7 + window + KV);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int cap = rows + 100;
    std::vector<float> q((size_t) rows * H * HD), gate(q.size());
    std::vector<__half> k((size_t) cap * KV * HD), v(k.size());
    for (float& x : q) x = nd(rng) * 0.3f;
    for (float& x : gate) x = nd(rng);
    for (size_t i = 0; i < k.size(); ++i) {
        const bool written = i < (size_t) rows * KV * HD;
        k[i] = __float2half_rn(written ? nd(rng) : NAN), v[i] = __float2half_rn(written ? nd(rng) : NAN);
    }
    float *dq = up(q), *dg = up(gate), *out;
    ck(cudaMalloc(&out, q.size() * 4));
    mg::AttnDecide a;
    a.q = dq, a.gate = dg, a.ld_gate = (int64_t) H * HD, a.runs = up(runs), a.out = out, a.cells = rows;
    a.sh.n_head = H, a.sh.n_kv = KV, a.sh.window = window, a.kv.k = up(k), a.kv.v = up(v), a.kv.cap = cap;
    mg::attn_decide(a, rows, nullptr);
    std::vector<float> got(q.size());
    ck(cudaMemcpy(got.data(), out, got.size() * 4, cudaMemcpyDeviceToHost));
    double err = 0, ref2 = 0;
    std::vector<double> w((size_t) rows), y(HD);
    for (int r = 0; r < rows; r += r % 97 == 0 && r < S - 20 ? 13 : 1)
        for (int h = r % 3; h < H; h += 5) {
            const int32_t* u = &runs[(size_t) r * 4];
            const auto sees = [&](int c) { return (c >= u[0] && c < u[1]) || (c >= u[2] && c < u[3]); };
            const float* qr = &q[((size_t) r * H + h) * HD];
            double mx = -1e300, sum = 0;
            for (int c = 0; c < rows; ++c)
                if (sees(c)) {
                    double s = 0;
                    for (int d = 0; d < HD; ++d) s += (double) __half2float(__float2half_rn(qr[d])) * __half2float(k[((size_t) c * KV + h / G) * HD + d]);
                    w[(size_t) c] = s, mx = std::max(mx, s);
                }
            std::fill(y.begin(), y.end(), 0.0);
            for (int c = 0; c < rows; ++c)
                if (sees(c)) {
                    const double p = std::exp(w[(size_t) c] - mx);
                    sum += p;
                    for (int d = 0; d < HD; ++d) y[(size_t) d] += p * __half2float(v[((size_t) c * KV + h / G) * HD + d]);
                }
            for (int d = 0; d < HD; ++d) {
                const size_t at = ((size_t) r * H + h) * HD + d;
                const double want = y[(size_t) d] / sum / (1 + std::exp(-(double) gate[at]));
                err += (got[at] - want) * (got[at] - want), ref2 += want * want;
            }
        }
    const double rel = std::sqrt(err / ref2);
    bool same = true;
    if (!blocks.empty()) {   // the state and the first block alone: the same bits
        const int n = S + blocks[0];
        ck(cudaMemset(out, 0, got.size() * 4));
        a.cells = n;
        mg::attn_decide(a, n, nullptr);
        std::vector<float> lone((size_t) n * H * HD);
        ck(cudaMemcpy(lone.data(), out, lone.size() * 4, cudaMemcpyDeviceToHost));
        same = std::memcmp(lone.data(), got.data(), lone.size() * 4) == 0;
    }
    const bool ok = rel < 2e-3 && same;
    std::printf("%s kv %d window %d state %d blocks %zu: rel rms %.2e, alone %s\n", ok ? "ok  " : "FAIL", KV, window, S, blocks.size(), rel,
                same ? "same bits" : "DIFFERS");
    g_failures += !ok;
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    for (int kv : {1, 2})
        for (int w : {0, 2048, 256}) {
            run(kv, w, 1500, {37, 200, 5, 300});
            run(kv, w, 31, {48});
            run(kv, w, 960, {1, 1, 90, 16, 700});
        }
    std::printf("%d failures\n", g_failures);
    return g_failures != 0;
}
