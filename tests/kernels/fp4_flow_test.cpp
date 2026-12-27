// tests/kernels/fp4_flow_test.cpp - fp4_dense's mlp_flow and flow_other against swiglu_quantize_static and product packed on the
// host: the same bits, over and over (the down blocks take their input while it is written). Needs a device.
#include "basalt/models/museglimmer/rows6.hpp"
#include "basalt/prefill/fp4_dense.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace fp4d = basalt::prefill::fp4_dense;
using basalt::models::museglimmer::row6_bytes;

namespace {
constexpr int64_t E = 6656, F = 9984;
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) std::printf("%s: %s\n", what, cudaGetErrorString(e)), std::exit(1);
}
template <class T>
T* device(size_t n, const std::vector<T>* v = nullptr) {
    T* p = nullptr;
    ck(cudaMalloc((void**) &p, n * sizeof(T)), "alloc");
    ck(v ? cudaMemcpy(p, v->data(), n * sizeof(T), cudaMemcpyHostToDevice) : cudaMemset(p, 0, n * sizeof(T)), "fill");
    return p;
}
// planes: codes, then a UE4M3 scale per 16 values
std::vector<uint8_t> planes(int64_t rows, int64_t K, std::mt19937& g) {
    std::vector<uint8_t> v((size_t) (rows * K / 2 + rows * K / 16));
    for (size_t i = 0; i < v.size(); ++i) v[i] = i < (size_t) (rows * K / 2) ? (uint8_t) g() : (uint8_t) (0x30 + g() % 24);
    return v;
}
// BF16 at or above a positive value
float up_bf16(float v) {
    uint32_t b;
    std::memcpy(&b, &v, 4);
    b = (b + 0xffffu) & 0xffff0000u;
    std::memcpy(&v, &b, 4);
    return v;
}
std::vector<uint8_t> pack(const std::vector<float>& y, int64_t tokens) {
    const int64_t piece = E / fp4d::kFlowPieces, bytes = (int64_t) row6_bytes((int) piece);
    std::vector<uint8_t> out((size_t) (tokens * bytes * fp4d::kFlowPieces));
    for (int64_t p = 0; p < fp4d::kFlowPieces; ++p)
        for (int64_t t = 0; t < tokens; ++t) {
            uint8_t* const row = out.data() + (p * tokens + t) * bytes;
            for (int64_t c = 0; c < piece; c += 32) {
                const float* v = y.data() + t * E + p * piece + c;
                float m = 0.f;
                for (int i = 0; i < 32; ++i) m = std::max(m, std::fabs(v[i]));
                const float s = up_bf16(m * (1.0f / 31.0f)), inv = s > 0.f ? 1.0f / s : 0.f;
                uint32_t b;
                std::memcpy(&b, &s, 4);
                const uint16_t s16 = (uint16_t) (b >> 16);
                std::memcpy(row + piece / 16 * 12 + c / 32 * 2, &s16, 2);
                for (int i = 0; i < 32; ++i) {
                    const uint32_t q = (uint32_t) (int) std::nearbyint(v[i] * inv) & 63u;
                    const int64_t at = (c + i) * 6;
                    row[at / 8] |= (uint8_t) (q << (at % 8));
                    if (at % 8 > 2) row[at / 8 + 1] |= (uint8_t) (q >> (8 - at % 8));
                }
            }
        }
    return out;
}
}  // namespace

int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 200;
    const int64_t only = argc > 2 ? std::atoi(argv[2]) : 0;   // this many tokens alone
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    std::mt19937 g(1);
    const auto hg = planes(F, E, g), hu = planes(F, E, g), hd = planes(E, F, g);
    uint8_t *gate = device(hg.size(), &hg), *up = device(hu.size(), &hu), *down = device(hd.size(), &hd);
    constexpr int64_t other_rows = 5 * (E / fp4d::kFlowPieces);
    std::vector<uint8_t> tail(hd.begin() + (E - other_rows) * F / 2, hd.begin() + E * F / 2);
    tail.insert(tail.end(), hd.end() - other_rows * F / 16, hd.end());
    uint8_t* const down2 = device(tail.size(), &tail);
    const std::vector<float> hs{0.01f, 0.012f, 0.02f, 0.05f};
    float* const s = device(hs.size(), &hs);
    const fp4d::FlowMlp w{gate, up, down, s, s + 1, s + 2, s + 3, F, E};
    uint32_t* const counters = device<uint32_t>(fp4d::kFlowParts * fp4d::kFlowCounters);
    uint32_t counts[2 * fp4d::kFlowParts] = {};
    constexpr int64_t kMax = 1024;
    std::vector<float> hx((size_t) (kMax * E));
    std::normal_distribution<float> normal;
    for (float& v : hx) v = normal(g);
    float *const x = device(hx.size(), &hx), *const gs = device<float>(kMax * 2), *const mid_gs = device<float>(kMax), *const y = device<float>((size_t) (kMax * E));
    uint8_t *const act = device<uint8_t>(fp4d::act_bytes(kMax, E) * 2), *const ref = device<uint8_t>(fp4d::act_bytes(kMax, F)), *const mid = device<uint8_t>(fp4d::act_bytes(kMax, F) * 2);
    uint8_t *const out = device<uint8_t>((size_t) kMax * row6_bytes((int) E)), *const out2 = device<uint8_t>((size_t) kMax * row6_bytes((int) E));
    uint8_t* const before_act = act + fp4d::act_bytes(kMax, E);
    fp4d::quantize(x + 300 * E, 200, E, E, before_act, gs + kMax, nullptr);
    bool all = true;
    for (std::vector<int64_t> parts : std::vector<std::vector<int64_t>>{{1}, {3}, {44}, {132}, {200}, {256}, {300}, {388}, {512}, {512, 1}, {512, 300}}) {
        if (only && (parts.size() > 1 || parts[0] != only)) continue;
        std::vector<std::vector<uint8_t>> want;
        std::vector<fp4d::FlowPart> p;
        int64_t r0 = 0;
        for (size_t i = 0; i < parts.size(); ++i) {
            const int64_t t = parts[i];
            uint8_t* const a = act + fp4d::act_bytes(r0, E);
            fp4d::quantize(x + r0 * E, t, E, E, a, gs + r0, nullptr);
            fp4d::swiglu_quantize_static(gate, up, s, s + 1, F, E, a, gs + r0, t, s + 3, ref, mid_gs, nullptr);
            fp4d::product(down, s + 2, E, F, ref, mid_gs, t, y, E, false, nullptr);
            std::vector<float> hy((size_t) (t * E));
            ck(cudaMemcpy(hy.data(), y, hy.size() * 4, cudaMemcpyDeviceToHost), "read");
            want.push_back(pack(hy, t));
            p.push_back({a, gs + r0, t, mid + fp4d::act_bytes(r0, F), out + r0 * (int64_t) row6_bytes((int) E), counters + i * fp4d::kFlowCounters, counts + 2 * i});
            r0 += t;
        }
        int bad = 0;
        size_t bytes = 0, first = 0;
        for (int rep = 0; rep < reps; ++rep) {
            // every other run starts right behind one of other rows, whose values are where this one's come: none may be taken for them
            if (rep & 1 || only) {
                const fp4d::FlowPart before{before_act, gs + kMax, 200, mid, out2, counters, counts};
                fp4d::mlp_flow(w, &before, 1, nullptr);
            } else {
                cudaMemsetAsync(mid, 0x77, fp4d::act_bytes(kMax, F), nullptr);
            }
            cudaMemsetAsync(out, 0xee, (size_t) kMax * row6_bytes((int) E), nullptr);
            fp4d::mlp_flow(w, p.data(), (int) p.size(), nullptr);
            for (size_t i = 0; i < p.size(); ++i) {
                std::vector<uint8_t> h(want[i].size());
                ck(cudaMemcpy(h.data(), p[i].out, h.size(), cudaMemcpyDeviceToHost), "read");
                size_t d = 0;
                for (size_t k = 0; k < h.size(); ++k)
                    if (h[k] != want[i][k] && !d++) first = k;
                bad += d > 0, bytes = std::max(bytes, d);
            }
        }
        cudaMemsetAsync(out2, 0xee, (size_t) kMax * row6_bytes((int) E), nullptr);
        fp4d::flow_other(down2, other_rows, w, p[0].mid, parts[0], out2, nullptr);
        std::vector<uint8_t> h(want[0].size());
        ck(cudaMemcpy(h.data(), out2, h.size(), cudaMemcpyDeviceToHost), "read");
        const size_t from = h.size() / fp4d::kFlowPieces * (fp4d::kFlowPieces - 5);
        const bool other = std::equal(h.begin() + (std::ptrdiff_t) from, h.end(), want[0].begin() + (std::ptrdiff_t) from);
        std::printf("%4lld%s tokens: %d of %d runs differ (at most %zu bytes, from %zu of %zu), flow_other %s\n", (long long) parts[0], parts.size() > 1 ? "+" : "", bad, reps, bytes, first,
                    want[0].size(), other ? "same" : "DIFFERS");
        all = all && !bad && other;
    }
    std::printf(all ? "ok\n" : "FAILED\n");
    return all ? 0 : 1;
}
