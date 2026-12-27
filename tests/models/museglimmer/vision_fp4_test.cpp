// tests/models/museglimmer/vision_fp4_test.cpp - the vision tower's W4A4 kernels (vision/fp4_kernels.hpp) on random inputs of the
// tower's shapes: the rounded rows and every product against fp4_dense's (the same bits up to the epilogue, which is redone here in
// float) and against double references, the attention against a double reference, and a row's bits against its place in the call.
// With a pack that has its FP4 file beside it (argument or BASALT_MUSEGLIMMER_PACK): the tower's rows from run to run and between one card and
// two, and its time. Exits 77 without a GPU.
#include "basalt/platform/file.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "models/museglimmer/pack.hpp"
#include "models/museglimmer/vision/encoder.hpp"
#include "models/museglimmer/vision/fp4_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace basalt::models::museglimmer;
using namespace basalt::models::museglimmer::vision;
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

#define CU(x)                                                                         \
    do {                                                                              \
        if (const cudaError_t e_ = (x); e_ != cudaSuccess) {                          \
            std::printf("FAIL %s: %s\n", #x, cudaGetErrorString(e_)), std::exit(1);   \
        }                                                                             \
    } while (0)

namespace fd = basalt::prefill::fp4_dense;
std::mt19937 rng(11);

template <class T> struct Dev {   // device memory with a host copy's values
    T* p = nullptr;
    size_t n;
    explicit Dev(size_t n_) : n(n_) {
        CU(cudaMalloc((void**) &p, n * sizeof(T)));
        CU(cudaMemset(p, 0, n * sizeof(T)));
    }
    explicit Dev(const std::vector<T>& h) : Dev(h.size()) { put(h); }
    Dev(const Dev&) = delete;
    ~Dev() { cudaFree(p); }
    void put(const std::vector<T>& h) { CU(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> get() const {
        std::vector<T> h(n);
        CU(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
};

std::vector<float> normal(size_t n, float s) {
    std::normal_distribution<float> d(0.f, s);
    std::vector<float> v(n);
    for (float& x : v) x = d(rng);
    return v;
}
double ue4m3(uint8_t b) { return b >> 3 ? std::ldexp(1.0 + (b & 7) / 8.0, (b >> 3) - 7) : std::ldexp((b & 7) / 8.0, -6); }
double e2m1(int c) {
    static const double v[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    return c & 8 ? -v[c & 7] : v[c & 7];
}
size_t planes_bytes(size_t R, size_t K) { return R * K / 2 + R * K / 16; }
std::vector<uint8_t> random_planes(int R, int K) {   // codes, then scales around 1
    std::vector<uint8_t> p(planes_bytes((size_t) R, (size_t) K));
    const size_t codes = (size_t) R * K / 2;
    for (size_t i = 0; i < p.size(); ++i) p[i] = i < codes ? (uint8_t) rng() : (uint8_t) (40 + rng() % 24);
    return p;
}
double weight(const std::vector<uint8_t>& p, int R, int K, int r, int k) {
    const int g = k / 16;
    const uint8_t c = p[(size_t) r * K / 2 + k / 2];
    const size_t at = ((size_t) (r / 128) * (K / 64) + g / 4) * 512 + (r % 32) * 16 + (r % 128 / 32) * 4 + g % 4;
    return e2m1(k & 1 ? c >> 4 : c & 15) * ue4m3(p[(size_t) R * K / 2 + at]);
}
double value(const std::vector<uint8_t>& codes, const std::vector<uint8_t>& scales, int K, int t, int k) {   // before the row's scale
    const uint8_t c = codes[(size_t) t * K / 2 + k / 2];
    return e2m1(k & 1 ? c >> 4 : c & 15) * ue4m3(scales[((size_t) (t / 256) * (K / 256) + k / 256) * 4096 + (t % 256) * 16 + k / 16 % 16]);
}
struct Act {
    int rows, cols;
    Dev<uint8_t> codes, scales;
    Dev<float> gs;
    Act(int r, int c) : rows(r), cols(c), codes((size_t) r * c / 2), scales(fp4_scale_bytes(r, c)), gs((size_t) r) {}
    Fp4Rows of() { return {codes.p, scales.p, gs.p, 0.f, rows, cols}; }
};
template <class A, class B> double same(const std::vector<A>& a, const std::vector<B>& b) {
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += a[i] == b[i];
    return (double) n / (double) a.size();
}
void report(bool ok, const char* f, auto... a) {
    char s[256];
    std::snprintf(s, sizeof s, f, a...);
    check(ok, s);
}
float half(uint16_t h) {
    const int e = h >> 10 & 31, m = h & 1023;
    const float v = e ? std::ldexp(1024.f + (float) m, e - 25) : std::ldexp((float) m, -24);
    return h & 0x8000 ? -v : v;
}
uint16_t to_half(float v) {   // (normal halves only: the tests' values)
    if (std::fabs(v) < 6.2e-5f) return 0;
    int e;
    const float m = std::frexp(std::fabs(v), &e);
    const int q = (int) std::nearbyint(std::ldexp(m, 11));
    return (uint16_t) ((v < 0 ? 0x8000 : 0) + ((e + 14) << 10) + q - 1024);
}

// fp4_dense's activation planes are one allocation, codes and then scales: ours in that layout
std::vector<uint8_t> joined(const Act& a) {
    std::vector<uint8_t> c = a.codes.get(), s = a.scales.get();
    c.insert(c.end(), s.begin(), s.end());
    return c;
}

void kernels(int n) {
    const int W = 1536, F = 8960, H = 16;
    // rows
    std::vector<float> x = normal((size_t) n * W, 1.f);
    for (int t = 0; t < n; ++t)
        for (int k = 0; k < W; ++k) x[(size_t) t * W + k] *= std::exp((float) (t % 7) - 3.f) * (k % 97 ? 1.f : 20.f);
    const Dev<float> dx(x);
    Act act(n, W), normed(n, W);
    launch_fp4_rows(dx.p, nullptr, nullptr, 0.f, act.of(), 0);
    Dev<uint8_t> want_act(fd::act_bytes(n, W));
    Dev<float> want_gs((size_t) n);
    fd::quantize(dx.p, n, W, W, want_act.p, want_gs.p, 0);
    const std::vector<uint8_t> ours = joined(act), theirs = want_act.get();
    const size_t codes = (size_t) n * W / 2;
    size_t bad = 0;
    for (size_t i = 0; i < ours.size(); ++i) bad += ours[i] != theirs[i] && (i < codes || (i - codes) / 16 % 256 < (size_t) n % 256 || (i - codes) < (size_t) (n / 256) * (W / 256) * 4096);
    report(bad * 100000 < ours.size() && act.gs.get() == want_gs.get(), "%d rows rounded as fp4_dense rounds them: %zu of %zu bytes differ", n, bad, ours.size());
    std::vector<float> w = normal(W, .2f), b = normal(W, .1f);
    for (float& v : w) v += 1.f;
    const Dev<float> dw(w), db(b);
    launch_fp4_rows(dx.p, dw.p, db.p, 1e-5f, normed.of(), 0);
    std::vector<float> ln(x.size());
    for (int t = 0; t < n; ++t) {
        double mean = 0, var = 0;
        for (int k = 0; k < W; ++k) mean += x[(size_t) t * W + k];
        mean /= W;
        for (int k = 0; k < W; ++k) var += (x[(size_t) t * W + k] - mean) * (x[(size_t) t * W + k] - mean);
        for (int k = 0; k < W; ++k) ln[(size_t) t * W + k] = (float) ((x[(size_t) t * W + k] - mean) / std::sqrt(var / W + 1e-5) * w[(size_t) k] + b[(size_t) k]);
    }
    const Dev<float> dln(ln);
    fd::quantize(dln.p, n, W, W, want_act.p, want_gs.p, 0);
    const std::vector<uint8_t> c0 = normed.codes.get();
    std::vector<uint8_t> c1 = want_act.get();
    c1.resize(c0.size());
    report(same(c0, c1) > .9999, "%d rows LayerNormed and rounded: %.6f of the codes are the double reference's", n, same(c0, c1));

    // the products, over fp4_dense's of the same planes; its rows then go through the epilogue here
    const float scale = .003f;
    const Dev<float> dscale(std::vector<float>{scale});
    const auto dense = [&](const Dev<uint8_t>& planes, int R, int K, Act& a, const std::vector<float>& gs) {
        const Dev<uint8_t> in(joined(a));
        const Dev<float> g(gs);
        const Dev<float> y((size_t) n * R);
        fd::product(planes.p, dscale.p, R, K, in.p, g.p, n, y.p, R, false, 0);
        return y.get();
    };
    const auto reference = [&](const std::vector<uint8_t>& planes, int R, int K, Act& a, const std::vector<float>& gs, const std::vector<float>& y, const char* what) {
        const std::vector<uint8_t> ac = a.codes.get(), as = a.scales.get();
        double worst = 0;
        for (int i = 0; i < 400; ++i) {
            const int t = (int) (rng() % (unsigned) n), r = (int) (rng() % (unsigned) R);
            double sum = 0, size = 0;
            for (int k = 0; k < K; ++k) {
                const double v = weight(planes, R, K, r, k) * value(ac, as, K, t, k);
                sum += v, size += std::fabs(v);
            }
            const double f = (double) gs[(size_t) t] * scale;
            worst = std::max(worst, std::fabs(sum * f - y[(size_t) t * R + r]) / (size * f + 1e-30));
        }
        report(worst < 1e-5, "%s, %d rows: %.1e of the summed magnitudes from the double reference", what, n, worst);
    };
    const std::vector<float> gs = act.gs.get();
    {   // fc1 with its GELU and rounding, then fc2 of that
        const std::vector<uint8_t> up = random_planes(F, W), down = random_planes(W, F);
        const Dev<uint8_t> dup(up), ddown(down);
        const std::vector<float> ub = normal(F, .5f), y = dense(dup, F, W, act, gs);
        const Dev<float> dub(ub);
        reference(up, F, W, act, gs, y, "fc1");
        Act mid(n, F), mid_want(n, F);
        std::vector<float> g(y.size());
        float top = 0;
        for (size_t i = 0; i < g.size(); ++i) {
            const double v = (double) y[i] + ub[i % F];
            g[i] = (float) (.5 * v * std::erfc(-v / std::sqrt(2.0))), top = std::max(top, std::fabs(g[i]));
        }
        Fp4Rows to = mid.of();
        to.gs = nullptr, to.g = top / 2688.f;
        launch_fp4_gelu({dup.p, dub.p, scale, F, 0}, act.of(), to, 0);
        const Dev<float> dg(g), one(std::vector<float>{to.g});
        const Dev<uint8_t> q(fd::act_bytes(n, F));
        const Dev<float> qgs((size_t) n);
        fd::quantize_static(dg.p, n, F, F, one.p, q.p, qgs.p, 0);
        std::vector<uint8_t> have = mid.codes.get(), want = q.get();
        want.resize(have.size());
        report(same(have, want) > .9999, "fc1's GELU rounded, %d rows: %.6f of the codes are the double GELU's", n, same(have, want));
        const std::vector<float> all((size_t) n, to.g), z = dense(ddown, W, F, mid, all);
        reference(down, W, F, mid, all, z, "fc2");
        const Dev<float> stream(x);
        launch_fp4_residual({ddown.p, db.p, scale, W, 0}, to, stream.p, 0);
        std::vector<float> sum(x.size());
        for (size_t i = 0; i < x.size(); ++i) sum[i] = x[i] + (z[i] + b[i % W]);
        report(stream.get() == sum, "fc2 added to the stream, %d rows: fp4_dense's bits", n);
        // a row's bits do not depend on where in a call it is
        const int at = n > 256 ? 256 : 0, m = std::min(n - at, 70);
        const Dev<float> tail(std::vector<float>(x.begin() + (ptrdiff_t) at * W, x.begin() + (ptrdiff_t) (at + m) * W));
        Act part(m, W), pm(m, F);
        Fp4Rows pt = pm.of();
        pt.gs = nullptr, pt.g = to.g;
        launch_fp4_rows(tail.p, nullptr, nullptr, 0.f, part.of(), 0);
        launch_fp4_gelu({dup.p, dub.p, scale, F, 0}, part.of(), pt, 0);
        launch_fp4_residual({ddown.p, db.p, scale, W, 0}, pt, tail.p, 0);
        const std::vector<float> h = tail.get();
        report(std::equal(h.begin(), h.end(), sum.begin() + (ptrdiff_t) at * W), "rows %d to %d alone: the same bits", at, at + m);
    }
    {   // q, k, v
        const std::vector<uint8_t> planes = random_planes(3 * W, W);
        const Dev<uint8_t> dp(planes);
        const std::vector<float> qb = normal(3 * W, .3f), y = dense(dp, 3 * W, W, act, gs);
        const Dev<float> dqb(qb);
        reference(planes, 3 * W, W, act, gs, y, "q, k, v");
        const int first = 37, all = n + 50, sides = 90;
        std::vector<float2> turn((size_t) (sides + 1) * 24);
        for (size_t i = 0; i < turn.size(); ++i) turn[i] = {std::cos((float) i * .37f), std::sin((float) i * .37f)};
        std::vector<short2> place((size_t) all);
        for (short2& p : place) p = {(short) (1 + rng() % sides), (short) (1 + rng() % sides)};
        const Dev<float2> dturn(turn);
        const Dev<short2> dplace(place);
        const size_t each = (size_t) H * all * kHeadStride;
        for (const int row0 : {0, W}) {
            const Dev<uint16_t> out(3 * each);
            launch_fp4_qkv({dp.p, dqb.p, scale, 3 * W, row0}, act.of(), dturn.p, dplace.p, H, all, first, out.p, out.p + each, out.p + 2 * each, 0);
            const std::vector<uint16_t> h = out.get();
            double worst = 0;
            size_t written = 0;
            for (uint16_t v : h) written += v != 0;
            for (int t = 0; t < n; ++t)
                for (int r = row0; r < 3 * W; r += 2) {
                    const int part = r / W, head = r % W / kHead, d = r % kHead;
                    double u0 = (double) y[(size_t) t * 3 * W + r] + qb[(size_t) r], u1 = (double) y[(size_t) t * 3 * W + r + 1] + qb[(size_t) r + 1];
                    if (part < 2) {
                        const short2 at = place[(size_t) (first + t)];
                        const float2 c = turn[(size_t) (d < 48 ? at.x : at.y) * 24 + d / 2 % 24];
                        const double a = u0 * c.x - u1 * c.y;
                        u1 = u1 * c.x + u0 * c.y, u0 = a;
                    }
                    const uint16_t* got = &h[part * each + ((size_t) head * all + first + t) * kHeadStride + d];
                    worst = std::max({worst, std::fabs(half(got[0]) - u0) / (std::fabs(u0) + .1), std::fabs(half(got[1]) - u1) / (std::fabs(u1) + .1)});
                }
            report(worst < 6e-4 && written <= (size_t) n * (3 * W - row0), "q, k, v from row %d, %d rows: %.1e from the double reference, nothing else written", row0, n, worst);
        }
    }
}

void attention(int n, const std::vector<AttnSpan>& spans, int out0, int rows) {
    const int H = 16, W = H * kHead;
    const size_t each = (size_t) H * n * kHeadStride;
    std::vector<uint16_t> h(3 * each, 0x7e00);   // the padding is never read as a value
    const std::vector<float> v = normal((size_t) 3 * H * n * kHead, 1.f);
    const auto at = [&](int part, int head, int i, int d) { return part * each + ((size_t) head * n + i) * kHeadStride + d; };
    for (int p = 0; p < 3; ++p)
        for (int e = 0; e < H; ++e)
            for (int i = 0; i < n; ++i)
                for (int d = 0; d < kHead; ++d) h[at(p, e, i, d)] = to_half(v[(((size_t) p * H + e) * n + i) * kHead + d] * (p < 2 ? 1.5f : 1.f));
    const Dev<uint16_t> q(h);
    const Dev<AttnSpan> ds(spans);
    const Dev<float> out((size_t) rows * W);
    launch_attention_spans(q.p, q.p + each, q.p + 2 * each, ds.p, (int) spans.size(), n, H, out.p, out0, 0);
    const std::vector<float> o = out.get();
    double worst = 0;
    int seen = 0;
    for (const AttnSpan& s : spans)
        for (int i = s.q0; i < s.q1; i += std::max(1, (s.q1 - s.q0) / 5)) {
            const int e = (i * 7 + seen++) % H;
            std::vector<double> p((size_t) (s.k1 - s.k0));
            double top = -1e300, sum = 0;
            for (int k = s.k0; k < s.k1; ++k) {
                double dot = 0;
                for (int d = 0; d < kHead; ++d) dot += (double) half(h[at(0, e, i, d)]) * half(h[at(1, e, k, d)]);
                top = std::max(top, p[(size_t) (k - s.k0)] = dot / std::sqrt((double) kHead));
            }
            for (double& x : p) sum += x = std::exp(x - top);
            for (int d = 0; d < kHead; ++d) {
                double want = 0;
                for (int k = s.k0; k < s.k1; ++k) want += p[(size_t) (k - s.k0)] / sum * half(h[at(2, e, k, d)]);
                worst = std::max(worst, std::fabs(want - o[(size_t) (i - out0) * W + e * kHead + d]));
            }
        }
    report(worst < 3e-3, "attention, %zu spans over %d rows: at most %.1e from the double reference (values of size 1)", spans.size(), n, worst);
}

void tower(const std::string& path) {
    Pack pack;
    std::string err;
    vision::Geometry vg;
    int cards = 0;
    cudaGetDeviceCount(&cards);
    if (cards > 1) cudaSetDevice(0), cudaDeviceEnablePeerAccess(1, 0), cudaSetDevice(1), cudaDeviceEnablePeerAccess(0, 0), cudaSetDevice(0);
    if (!open_pack(path, pack, err)) return check(false, err);
    const auto* kv = pack.file.meta().get("gguf_kv");
    if (!kv || !read_geometry(*kv, pack.geo.n_embd, pack.geo.rms_eps, vg, err)) return check(false, err);
    const int fd = basalt::platform::open_fd_utf8(path);
    const TensorFind find = [&](const std::string& n, int& type, uint64_t& off, uint64_t& bytes) {
        const TensorRef* t = pack.find(n);
        if (!t) return false;
        type = t->type, off = t->offset, bytes = t->bytes;
        return true;
    };
    ImageEncoder enc[2];
    const int devs[2] = {0, 1};
    for (int c = 0; c < std::min(cards, 2); ++c)
        if (!enc[c].stage(vg, fd, find, err) || !enc[c].keep_fp4(path + ".vision-fp4", {devs, (size_t) c + 1}, err)) return check(false, err);
    std::mt19937 rng(3);
    const int sizes[][2] = {{1260, 1260}, {644, 476}, {28, 28}, {56, 28}, {2520, 56}, {28, 1400}, {448, 448}, {1288, 1288}, {924, 1764}, {1260, 1260}, {644, 476}};
    for (const auto& z : sizes) {
        Rgb p{z[0], z[1], std::vector<uint8_t>((size_t) z[0] * z[1] * 3)};
        for (size_t i = 0; i < p.px.size(); ++i) p.px[i] = (uint8_t) (rng() & 255);
        const size_t n = (size_t) z[0] / 28 * (z[1] / 28) * vg.text_width;
        float* d = nullptr;
        cudaMalloc(&d, n * 4);
        std::vector<float> got[2], none;
        double ms[2] = {};
        for (int c = 0; c < std::min(cards, 2); ++c) {
            bool ok = true, same = true;
            for (int i = 0; i < 4 && ok; ++i) {
                cudaMemset(d, 0, n * 4), cudaDeviceSynchronize();
                const auto t = std::chrono::steady_clock::now();
                ok = enc[c].run(p, nullptr, 1, none, err, nullptr, d);
                const double took = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
                ms[c] = i == 0 ? took : std::min(ms[c], took);
                std::vector<float> h(n);
                cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost);
                same = same && (i == 0 || h == got[c]);
                got[c] = h;
            }
            bool finite = ok;
            for (float v : got[c]) finite = finite && std::isfinite(v);
            check(ok && same && finite, std::to_string(z[0]) + "x" + std::to_string(z[1]) + " on " + std::to_string(c + 1) + ": the same rows every time " + err);
        }
        if (cards > 1) {   // the layers' bits are the same; the library's bf16 products may sum other row counts in another order
            double far = 0, size = 0;
            for (size_t i = 0; i < n; ++i) far += std::pow((double) got[0][i] - got[1][i], 2), size += std::pow((double) got[0][i], 2);
            report(std::sqrt(far / size) < .02, "one card's rows on two: relative difference %.1e", std::sqrt(far / size));
        }
        std::printf("     %.1f ms on one card, %.1f on two\n", ms[0], ms[1]);
        cudaFree(d);
    }
}
}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return std::printf("skip: no GPU\n"), 77;
    for (int n : {300, 28, 1564}) kernels(n);
    attention(300, {{0, 128, 0, 300}, {128, 256, 0, 300}, {256, 300, 0, 300}}, 0, 300);
    attention(1200, {{100, 228, 100, 164}, {228, 229, 164, 1100}, {229, 330, 164, 1100}, {1100, 1200, 1100, 1200}}, 100, 1100);
    const char* env = std::getenv("BASALT_MUSEGLIMMER_PACK");
    const std::string path = argc > 1 ? argv[1] : env ? env : "";
    if (!path.empty() && std::filesystem::exists(path + ".vision-fp4")) tower(path);
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
