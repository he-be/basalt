// src/models/museglimmer/vision/fp4_tower.cpp - see fp4_tower.hpp.
#include "models/museglimmer/vision/fp4_tower.hpp"

#include "basalt/core/on_device.hpp"
#include "models/museglimmer/vision/fp4_kernels.hpp"
#include "models/museglimmer/vision/kernels.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace basalt::models::museglimmer::vision {

namespace {

constexpr int kPatchRow = 2 * 3 * 14 * 14, kWindow = 32, kScaleTile = 256;
constexpr int kChunk = 512;   // rows after the attention at a time: what a layer reads again stays in the L2 cache
constexpr size_t kCublasWorkspace = 32u << 20;
constexpr char kMagic[8] = {'M', 'G', 'V', 'F', 'P', '4', 0, 1};
constexpr size_t kHead0 = sizeof kMagic + 4 * sizeof(int32_t);

size_t align(size_t v) { return (v + 255) & ~(size_t) 255; }
size_t planes_bytes(size_t rows, size_t K) { return rows * K / 2 + rows * K / 16; }
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void ck(cublasStatus_t e, const char* what) {
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(what) + ": cuBLAS status " + std::to_string((int) e));
}

/// Hands out aligned pieces of an allocation, or counts them (base null).
struct Pieces {
    uint8_t* base;
    size_t used = 0;
    template <class T> T* take(size_t n) {
        T* p = base ? reinterpret_cast<T*>(base + used) : nullptr;
        used += align(n * sizeof(T));
        return p;
    }
};

// The row of the qkv matrix the pack orders q, k, v by that row r of the kernels' holds: q's and k's rotary pairs side by side.
int pair_row(int r, int width) {
    if (r >= 2 * width) return r;
    const int d = r % kHead;
    return r - d + d / 2 + d % 2 * (kHead / 2);
}

// The NVFP4 planes `from` [rows][K] with row r of `to` its row pair_row(r).
void pair_planes(const uint8_t* from, uint8_t* to, int rows, int K, int width) {
    const size_t code = (size_t) K / 2;
    const auto scale = [&](int r, int g) { return rows * code + ((size_t) (r / 128) * (K / 64) + g / 4) * 512 + (r % 32) * 16 + (r % 128 / 32) * 4 + g % 4; };
    for (int r = 0; r < rows; ++r) {
        const int f = pair_row(r, width);
        std::memcpy(to + r * code, from + f * code, code);
        for (int g = 0; g < K / 16; ++g) to[scale(r, g)] = from[scale(f, g)];
    }
}

struct Range {
    int lo = 0, hi = 0;
    int n() const { return hi - lo; }
};

}  // namespace

struct Fp4Tower::Card {
    struct Layer {
        const float *ln1w, *ln1b, *ln2w, *ln2b;
        Fp4Matrix qkv, out, up, down;
        float mid;   // fc2's input scale
    };
    struct Act {   // the room of an activation
        uint8_t *codes, *scales;
        float* gs;
        Fp4Rows of(int rows, int cols) const { return {codes, scales, gs, 0.f, rows, cols}; }
    };
    int dev = 0;
    bool pair = false;   // one of two
    cudaStream_t s = nullptr, beside = nullptr, copy = nullptr;   // `beside`: every other chunk of the rows after the attention
    cudaEvent_t ready = nullptr, sent = nullptr;   // its rows to send are there; they are on the other card
    cudaEvent_t attended = nullptr, joined = nullptr;   // the attention's rows are there; `beside` has run its chunks
    cublasHandle_t blas = nullptr;
    uint8_t *weights = nullptr, *work = nullptr;
    std::vector<Layer> layers;
    const float *patch = nullptr, *position = nullptr, *pre_w = nullptr, *pre_b = nullptr, *post_w = nullptr, *post_b = nullptr;
    const uint16_t *adapter1 = nullptr, *adapter2 = nullptr, *projection = nullptr;
    const float2* turn = nullptr;
    void* blas_room = nullptr;

    // work, for a picture of n patches
    uint8_t* rgb;
    float *x, *wide;             // the card's rows of the stream; the patch rows, the attention's rows and the adapter's products
    float* embedded;
    Act act, in;                 // the q, k, v product's input; the other card's rows of it
    Act part[2], mid[2];         // a chunk's: the inputs of out and fc1, fc2's
    uint16_t *q, *k, *v;         // every row's
    uint16_t *cells, *hidden;    // the adapter's bf16 rows
    int32_t *order, *slot, *raster;
    short2* place;
    AttnSpan* spans;

    ~Card() {
        const core::OnDevice on(dev);
        if (s) cudaStreamSynchronize(s), cudaStreamDestroy(s);
        if (beside) cudaStreamSynchronize(beside), cudaStreamDestroy(beside);
        if (copy) cudaStreamSynchronize(copy), cudaStreamDestroy(copy);
        for (cudaEvent_t e : {ready, sent, attended, joined})
            if (e) cudaEventDestroy(e);
        if (blas) cublasDestroy(blas);
        cudaFree(weights), cudaFree(work);
    }
    size_t carve(const Geometry& g, uint8_t* base, int n) {
        Pieces p{base};
        const size_t N = (size_t) n, W = (size_t) g.width, F = (size_t) g.ff, m = N / 4;
        const auto rows = [&](Act& a, int r, size_t cols) { a.codes = p.take<uint8_t>((size_t) r * cols / 2), a.scales = p.take<uint8_t>(fp4_scale_bytes(r, (int) cols)), a.gs = p.take<float>((size_t) r); };
        rgb = p.take<uint8_t>(N * 14 * 14 * 3);
        x = p.take<float>(N * W);
        embedded = wide = p.take<float>(std::max({N * W, m * (size_t) g.proj_hidden, m * (size_t) g.text_width}));
        rows(act, n, W);
        if (pair) rows(in, n, W);   // two cards
        for (int i = 0; i < 2; ++i) rows(part[i], kChunk, W), rows(mid[i], kChunk, F), mid[i].gs = nullptr;
        const size_t heads = (size_t) g.heads * N * kHeadStride;
        q = p.take<uint16_t>(std::max({3 * heads, N * kPatchRow * 2, m * (size_t) g.text_width * 2})), k = q + heads, v = k + heads;   // (first the patch rows, last the picture's: rows())
        cells = q, hidden = p.take<uint16_t>(m * (size_t) g.proj_hidden);
        order = p.take<int32_t>(N), slot = p.take<int32_t>(N), raster = p.take<int32_t>(m), place = p.take<short2>(N);
        spans = p.take<AttnSpan>(N);
        return p.used;
    }
};

/// What a picture asks of the cards.
struct Fp4Tower::Plan {
    int gh, gw, n;
    std::vector<int32_t> order;
    std::vector<int> windows;
    int cut[3];   // card r's rows: cut[r] .. cut[r + 1]
    struct PerCard {
        std::vector<AttnSpan> spans;        // the window layers', then the full layers'
        int window_spans = 0;
        Range from[2];                      // the other card's rows (its own count) a window layer and a full layer need
    } card[2];

    Plan(int gh_, int gw_, int cards) : gh(gh_), gw(gw_), n(gh_ * gw_) {
        window_order(gh, gw, kWindow, order, windows);
        cut[0] = 0, cut[1] = cut[2] = n;
        if (cards == 2) {   // near the middle, between two rows of cells of a window
            int best = n, w0 = 0;
            size_t w = 0;
            for (int wy = 0; wy < gh; wy += kWindow)
                for (int wx = 0; wx < gw; wx += kWindow, w0 += windows[w++])
                    for (int c = w0, step = 2 * std::min(kWindow, gw - wx); c <= w0 + windows[w]; c += step)
                        if (std::abs(2 * c - n) < std::abs(2 * best - n)) best = c;
            cut[1] = best;
        }
        for (int r = 0; r < cards; ++r) {
            PerCard& p = card[r];
            const Range own{cut[r], cut[r + 1]};
            if (own.n() < 1) continue;
            Range keys{n, 0};
            const auto add = [&](Range rows, Range k) {
                for (int at = rows.lo; at < rows.hi; at += kAttnQueries) p.spans.push_back({at, std::min(at + kAttnQueries, rows.hi), k.lo, k.hi});
            };
            int at = 0;
            for (int len : windows) {
                const Range q{std::max(at, own.lo), std::min(at + len, own.hi)};
                if (q.n() > 0) add(q, {at, at + len}), keys = {std::min(keys.lo, at), std::max(keys.hi, at + len)};
                at += len;
            }
            p.window_spans = (int) p.spans.size();
            add(own, {0, n});
            if (r == 0) p.from[0] = {0, keys.hi - cut[1]}, p.from[1] = {0, n - cut[1]};
            else p.from[0] = {keys.lo, cut[1]}, p.from[1] = {0, cut[1]};
            p.from[0].lo = p.from[0].lo / kScaleTile * kScaleTile;   // whole tiles of scales
        }
    }
};

Fp4Tower::~Fp4Tower() { cudaFreeHost(host_); }

std::unique_ptr<Fp4Tower> Fp4Tower::open(const Geometry& g, const TowerWeights& w, const std::string& path, std::span<const int> devs,
                                         std::string& err) {
    const size_t W = (size_t) g.width, F = (size_t) g.ff, L = (size_t) g.layers;
    const size_t layer = planes_bytes(3 * W, W) + planes_bytes(W, W) + planes_bytes(W, F);
    std::vector<uint8_t> file(kHead0 + L * layer + L * 16);
    std::ifstream f(path, std::ios::binary);
    const int32_t shape[4] = {g.layers, g.width, g.ff, 0};
    if (!f.read(reinterpret_cast<char*>(file.data()), (std::streamsize) file.size()) || f.peek() != std::ifstream::traits_type::eof() ||
        std::memcmp(file.data(), kMagic, sizeof kMagic) != 0 || std::memcmp(file.data() + sizeof kMagic, shape, sizeof shape) != 0) {
        err = path + ": not this image encoder's FP4 weights";
        return nullptr;
    }
    if (g.heads * kHead != g.width || g.width != 1536 || F % 256) {
        err = "no FP4 image encoder of this shape";
        return nullptr;
    }
    std::unique_ptr<Fp4Tower> t(new Fp4Tower);
    t->g_ = g;
    try {
        for (int dev : devs) {
            const core::OnDevice on(dev);
            Card& c = *t->cards_.emplace_back(std::make_unique<Card>());
            c.dev = dev, c.pair = devs.size() > 1;
            t->load(c, w, file);
        }
    } catch (const std::exception& e) {
        cudaGetLastError();
        err = e.what();
        return nullptr;
    }
    return t;
}

void Fp4Tower::load(Card& c, const TowerWeights& w, const std::vector<uint8_t>& file) const {
    const int W = g_.width, F = g_.ff, P = g_.proj_hidden, E = g_.text_width, positions = g_.max_patches() / 2 + 1;
    ck(cudaStreamCreateWithFlags(&c.s, cudaStreamNonBlocking), "stream");
    ck(cudaStreamCreateWithFlags(&c.beside, cudaStreamNonBlocking), "stream");
    ck(cudaStreamCreateWithFlags(&c.copy, cudaStreamNonBlocking), "stream");
    for (cudaEvent_t* e : {&c.ready, &c.sent, &c.attended, &c.joined}) ck(cudaEventCreateWithFlags(e, cudaEventDisableTiming), "event");
    ck(cublasCreate(&c.blas), "cublasCreate");
    ck(cublasSetStream(c.blas, c.s), "cublasSetStream");
    std::vector<uint8_t> h;
    // twice: the bytes, then the weights into `h`, the device's addresses at the same places
    for (const bool fill : {false, true}) {
        Pieces p{fill ? c.weights : nullptr};
        const auto put = [&]<class T>(const T* from, size_t n) {
            const size_t at = p.used;
            const T* d = p.take<T>(n);
            if (fill && from) std::memcpy(h.data() + at, from, n * sizeof(T));
            return d;
        };
        c.patch = put(w.patch, (size_t) W * kPatchRow), c.position = put(w.position, (size_t) g_.grid * g_.grid * W);
        c.pre_w = put(w.pre_w, W), c.pre_b = put(w.pre_b, W), c.post_w = put(w.post_w, W), c.post_b = put(w.post_b, W);
        c.adapter1 = put(w.adapter1, (size_t) P * 4 * W), c.adapter2 = put(w.adapter2, (size_t) P * P), c.projection = put(w.projection, (size_t) E * P);
        std::vector<float2> turn(fill ? (size_t) positions * 24 : 0);
        for (size_t i = 0; i < turn.size(); ++i) {   // the rotary angles as the reference makes them, in float
            const float a = (float) (i / 24) * (1.0f / std::pow(g_.theta, (float) (2 * (i % 24)) / 48.0f));
            turn[i] = {std::cos(a), std::sin(a)};
        }
        c.turn = put(turn.data(), (size_t) positions * 24);
        c.blas_room = p.take<uint8_t>(kCublasWorkspace);
        c.layers.resize(w.layers.size());
        const uint8_t* from = file.data() + kHead0;
        const uint8_t* scales = file.data() + file.size() - c.layers.size() * 16;
        for (size_t l = 0; l < c.layers.size(); ++l) {
            const TowerWeights::Layer& a = w.layers[l];
            Card::Layer& to = c.layers[l];
            float sc[4];
            std::memcpy(sc, scales + l * 16, sizeof sc);
            to.ln1w = put(a.ln1w, W), to.ln1b = put(a.ln1b, W), to.ln2w = put(a.ln2w, W), to.ln2b = put(a.ln2b, W);
            const auto matrix = [&](const uint8_t* planes, const float* bias, float scale, int rows, int K) {
                Fp4Matrix m{put(planes, planes_bytes((size_t) rows, (size_t) K)), nullptr, scale, rows, 0};
                m.bias = put(bias, (size_t) rows);
                return m;
            };
            std::vector<uint8_t> pairs(fill ? planes_bytes(3 * (size_t) W, (size_t) W) : 0);
            std::vector<float> bias(fill ? 3 * (size_t) W : 0);
            if (fill) pair_planes(from, pairs.data(), 3 * W, W, W);
            for (size_t r = 0; r < bias.size(); ++r) bias[r] = a.qkv_b[pair_row((int) r, W)];
            to.qkv = matrix(pairs.data(), bias.data(), sc[0], 3 * W, W), from += planes_bytes(3 * (size_t) W, (size_t) W);
            to.out = matrix(from, a.out_b, sc[1], W, W), from += planes_bytes((size_t) W, (size_t) W);
            to.up = matrix(a.up, a.up_b, a.up_scale, F, W);
            to.down = matrix(from, a.down_b, sc[2], W, F), from += planes_bytes((size_t) W, (size_t) F);
            to.mid = sc[3];
        }
        if (fill) {
            ck(cudaMemcpy(c.weights, h.data(), h.size(), cudaMemcpyHostToDevice), "the encoder's weights");
        } else {
            h.resize(p.used);
            ck(cudaMalloc((void**) &c.weights, p.used), "no device memory for the encoder's FP4 weights");
        }
    }
    ck(cublasSetWorkspace(c.blas, c.blas_room, kCublasWorkspace), "cublasSetWorkspace");
}

void Fp4Tower::reserve(int patches) {
    if (patches <= patches_) return;
    patches_ = 0;
    cudaFreeHost(host_);
    host_ = nullptr;
    const size_t n = (size_t) patches;
    ck(cudaHostAlloc((void**) &host_, n * 14 * 14 * 3 + cards_.size() * (n * (4 * sizeof(int32_t) + sizeof(AttnSpan)) + 8 * 256), cudaHostAllocPortable), "page-locked memory for a picture");
    for (auto& c : cards_) {
        const core::OnDevice on(c->dev);
        ck(cudaStreamSynchronize(c->s), "the encoder");
        cudaFree(c->work);
        c->work = nullptr;
        ck(cudaMalloc((void**) &c->work, c->carve(g_, nullptr, patches)), "no device memory for a picture");
        c->carve(g_, c->work, patches);
    }
    patches_ = patches;
}

bool Fp4Tower::room(int patches, std::string& err) {
    try {
        reserve(patches);
        return true;
    } catch (const std::exception& e) {
        cudaGetLastError();
        err = e.what();
        return false;
    }
}

float* Fp4Tower::rows() const { return reinterpret_cast<float*>(cards_[0]->q); }

bool Fp4Tower::run(const Rgb& picture, float* to, std::string& err) {
    try {
        reserve(picture.w / 14 * (picture.h / 14));
        encode(picture, to);
        return true;
    } catch (const std::exception& e) {
        for (auto& c : cards_) {   // nothing of a failed picture stays in flight
            const core::OnDevice on(c->dev);
            cudaStreamSynchronize(c->copy), cudaStreamSynchronize(c->beside), cudaStreamSynchronize(c->s);
        }
        cudaGetLastError();
        err = e.what();
        return false;
    }
}

void Fp4Tower::encode(const Rgb& picture, float* to) {
    const int W = g_.width, F = g_.ff, P = g_.proj_hidden, E = g_.text_width, H = g_.heads;
    const int cards = (int) cards_.size();
    const Plan plan(picture.h / 14, picture.w / 14, cards);
    const int n = plan.n, gw = plan.gw;
    const auto each = [&](auto&& f) {
        for (int r = 0; r < cards; ++r) {
            const core::OnDevice on(cards_[(size_t) r]->dev);
            f(r, *cards_[(size_t) r], plan.card[r], plan.cut[r], plan.cut[r + 1] - plan.cut[r]);
        }
    };
    // the pixels and the tables, through page-locked memory
    uint8_t* room = host_;
    const auto send = [&](void* d, const void* from, size_t bytes, cudaStream_t s) {
        std::memcpy(room, from, bytes);
        ck(cudaMemcpyAsync(d, room, bytes, cudaMemcpyHostToDevice, s), "the picture");
        room += align(bytes);
    };
    std::vector<short2> place((size_t) n);
    std::vector<int32_t> slot((size_t) n), raster((size_t) n / 4), cell((size_t) n / 4, -1);
    for (int i = 0, u = 0; i < n; ++i) {
        const int at = plan.order[(size_t) i], y = at / gw, x = at % gw, m = y / 2 * (gw / 2) + x / 2;
        place[(size_t) i] = {(short) (x + 1), (short) (y + 1)};
        if (cell[(size_t) m] < 0) raster[(size_t) u] = m, cell[(size_t) m] = u++;
        slot[(size_t) i] = cell[(size_t) m] * 4 + y % 2 * 2 + x % 2;
    }
    std::memcpy(room, picture.px.data(), picture.px.size());
    const uint8_t* const pixels = room;
    room += align(picture.px.size());
    each([&](int, Card& c, const Plan::PerCard& p, int first, int rows) {
        if (!rows) return;
        ck(cudaMemcpyAsync(c.rgb, pixels, picture.px.size(), cudaMemcpyHostToDevice, c.s), "the picture");
        send(c.order, plan.order.data(), (size_t) n * 4, c.s);
        send(c.slot, slot.data(), (size_t) n * 4, c.s);
        send(c.raster, raster.data(), raster.size() * 4, c.s);
        send(c.place, place.data(), (size_t) n * sizeof(short2), c.s);
        send(c.spans, p.spans.data(), p.spans.size() * sizeof(AttnSpan), c.s);
        // every patch on each card: the library's sums depend on how many rows a product has, and the layers' rounding would carry
        // such a last bit on into other rows
        float* patches = reinterpret_cast<float*>(c.q);
        const float one = 1.f, zero = 0.f;
        launch_patch_rows(c.rgb, c.rgb, gw, n, patches, c.s);
        ck(cublasGemmEx(c.blas, CUBLAS_OP_T, CUBLAS_OP_N, W, n, kPatchRow, &one, c.patch, CUDA_R_32F, kPatchRow, patches, CUDA_R_32F, kPatchRow, &zero,
                        c.embedded, CUDA_R_32F, W, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT), "the patch embedding");
        launch_embed(c.embedded, c.order + first, c.position, g_.grid, c.pre_w, c.pre_b, c.x, rows, W, plan.gh, gw, g_.eps, c.s);
    });
    const bool two = cards == 2 && plan.cut[1] > 0 && plan.cut[1] < n;
    for (int l = 0; l < g_.layers; ++l) {
        const bool full = g_.full[(size_t) l];
        each([&](int r, Card& c, const Plan::PerCard&, int, int rows) {
            const Card::Layer& w = c.layers[(size_t) l];
            if (two) ck(cudaStreamWaitEvent(c.s, c.sent, 0), "event");   // the layer before's rows have left
            launch_fp4_rows(c.x, w.ln1w, w.ln1b, g_.eps, c.act.of(rows, W), c.s);
            if (!two) return;
            ck(cudaEventRecord(c.ready, c.s), "event");
            Card& other = *cards_[(size_t) (1 - r)];
            const Range part = plan.card[1 - r].from[full];
            if (part.n() < 1) return;
            ck(cudaStreamWaitEvent(c.copy, c.ready, 0), "event");
            const auto cross = [&](void* d, const void* from, size_t bytes) { ck(cudaMemcpyPeerAsync(d, other.dev, from, c.dev, bytes, c.copy), "the rows to the other card"); };
            cross(other.in.codes, c.act.codes + (size_t) part.lo * W / 2, (size_t) part.n() * W / 2);
            cross(other.in.scales, c.act.scales + fp4_scale_bytes(part.lo, W), fp4_scale_bytes(part.n(), W));
            cross(other.in.gs, c.act.gs + part.lo, (size_t) part.n() * 4);
            ck(cudaEventRecord(c.sent, c.copy), "event");
        });
        each([&](int r, Card& c, const Plan::PerCard& p, int first, int rows) {
            const Card::Layer& w = c.layers[(size_t) l];
            launch_fp4_qkv(w.qkv, c.act.of(rows, W), c.turn, c.place, H, n, first, c.q, c.k, c.v, c.s);
            if (const Range part = p.from[full]; two && part.n() > 0) {
                ck(cudaStreamWaitEvent(c.s, cards_[(size_t) (1 - r)]->sent, 0), "event");
                Fp4Matrix keys = w.qkv;
                keys.row0 = W;
                launch_fp4_qkv(keys, c.in.of(part.n(), W), c.turn, c.place, H, n, plan.cut[1 - r] + part.lo, c.q, c.k, c.v, c.s);
            }
            const int skip = full ? p.window_spans : 0, count = full ? (int) p.spans.size() - skip : p.window_spans;
            launch_attention_spans(c.q, c.k, c.v, c.spans + skip, count, n, H, c.wide, first, c.s);
            ck(cudaEventRecord(c.attended, c.s), "event");
            ck(cudaStreamWaitEvent(c.beside, c.attended, 0), "event");
            const int chunk = std::min(kChunk, (rows + 2 * kScaleTile - 1) / (2 * kScaleTile) * kScaleTile);
            for (int at = 0, i = 0; at < rows; at += chunk, i ^= 1) {
                const cudaStream_t s = i ? c.beside : c.s;
                float* const x = c.x + (size_t) at * W;
                const Fp4Rows in = c.part[i].of(std::min(chunk, rows - at), W);
                Fp4Rows mid = c.mid[i].of(in.rows, F);
                mid.g = w.mid;
                launch_fp4_rows(c.wide + (size_t) at * W, nullptr, nullptr, 0.f, in, s);
                launch_fp4_residual(w.out, in, x, s);
                launch_fp4_rows(x, w.ln2w, w.ln2b, g_.eps, in, s);
                launch_fp4_gelu(w.up, in, mid, s);
                launch_fp4_residual(w.down, mid, x, s);
            }
            ck(cudaEventRecord(c.joined, c.beside), "event");
            ck(cudaStreamWaitEvent(c.s, c.joined, 0), "event");
        });
    }
    // ln_post and the 2 x 2 shuffle, then gelu(fc2(gelu(fc1 x))) on each card's cells; the projection and its norm on the first
    const auto linear = [&](Card& c, const uint16_t* x, const uint16_t* w, float* y, int rows, int in, int out) {
        const float one = 1.f, zero = 0.f;
        ck(cublasGemmEx(c.blas, CUBLAS_OP_T, CUBLAS_OP_N, out, rows, in, &one, w, CUDA_R_16BF, in, x, CUDA_R_16BF, in, &zero, y, CUDA_R_32F, out,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "the adapter");
    };
    each([&](int r, Card& c, const Plan::PerCard&, int first, int rows) {
        if (!rows) return;
        const int cells = rows / 4;
        launch_post_shuffle(c.x, c.slot + first, first / 4, c.post_w, c.post_b, rows, W, g_.eps, c.cells, c.s);
        linear(c, c.cells, c.adapter1, c.wide, cells, 4 * W, P);
        launch_gelu_bf16(c.wide, c.hidden, (int64_t) cells * P, c.s);
        linear(c, c.hidden, c.adapter2, c.wide, cells, P, P);
        launch_gelu_bf16(c.wide, c.hidden, (int64_t) cells * P, c.s);
        if (r == 0) return;
        ck(cudaMemcpyPeerAsync(cards_[0]->hidden + (size_t) first / 4 * P, cards_[0]->dev, c.hidden, c.dev, (size_t) cells * P * 2, c.s), "the rows to the first card");
        ck(cudaEventRecord(c.sent, c.s), "event");
    });
    Card& c = *cards_[0];
    const core::OnDevice on(c.dev);
    if (cards == 2) ck(cudaStreamWaitEvent(c.s, cards_[1]->sent, 0), "event");
    linear(c, c.hidden, c.projection, c.wide, n / 4, P, E);
    launch_rms_to(c.wide, c.raster, n / 4, E, g_.text_eps, to, c.s);
    ck(cudaStreamSynchronize(c.s), "the encoder");
    ck(cudaGetLastError(), "the encoder's kernels");
}

}  // namespace basalt::models::museglimmer::vision
