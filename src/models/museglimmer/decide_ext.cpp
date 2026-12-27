// src/models/museglimmer/decide_ext.cpp - see decide_ext.hpp: an extension's factors on the cards, and the read of its questions.
#include "models/museglimmer/decide_ext.hpp"
#include "models/museglimmer/decide.hpp"
#include "models/museglimmer/session_internal.hpp"

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/tp_rows10.hpp"
#include "basalt/prefill/fp4_dense.hpp"

#include <cstring>
#include <fstream>

namespace basalt::models::museglimmer {

namespace fp4d = basalt::prefill::fp4_dense;
namespace ka = basalt::kernels::adapter;

DecideExtension::~DecideExtension() {
    for (int r = 0; r < 2; ++r) {
        if (!slab_[r]) continue;
        const core::OnDevice on(dev_[r]);
        cudaFree(slab_[r]);
    }
}

bool DecideExtension::load(const MuseGlimmerModel& m, const std::string& path, std::string& err) {
    const Geometry& g = m.geo();
    const auto fail = [&](const std::string& why) { return err = path + ": " + why, false; };
    std::ifstream f(path, std::ios::binary);
    int32_t h[9] = {};
    float scale = 0;
    if (!f.read(reinterpret_cast<char*>(h), sizeof h) || !f.read(reinterpret_cast<char*>(&scale), 4) || h[0] != kMagic || h[1] != kVersion)
        return fail("not an extension file");
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd, F = g.n_ff, R = h[2], C = h[8];
    if (R < 1 || R > ka::kMaxRank || C < 1 || h[3] != g.n_layers || h[4] != E || h[5] != qd || h[6] != kd || h[7] != F) return fail("made for another model");
    if (!m.tensor()) return fail("an extension needs two cards");
    struct Place {
        ka::Factors ExtLayer::*to;
        int64_t in, out;
        bool cols;   // the cards share out A's columns, not B's rows
    };
    const Place places[] = {{&ExtLayer::q, E, qd, false}, {&ExtLayer::gate, E, qd, false}, {&ExtLayer::k, E, kd, false}, {&ExtLayer::v, E, kd, false},
                            {&ExtLayer::o, qd, E, true}, {&ExtLayer::mlp_gate, E, F, false}, {&ExtLayer::up, E, F, false}, {&ExtLayer::down, F, E, true}};
    size_t layer = 0;   // floats of a layer on a card
    for (const Place& p : places) layer += (size_t) (R * (p.cols ? p.in / 2 + p.out : p.in + p.out / 2));
    std::vector<float> host[2], a, b;
    for (auto& v : host) v.resize(layer * (size_t) g.n_layers);
    rank_ = (int) R;
    for (int r = 0; r < 2; ++r) {
        dev_[r] = m.device_of(r);
        const core::OnDevice on(dev_[r]);
        if (cudaMalloc(&slab_[r], host[r].size() * 4) != cudaSuccess) return cudaGetLastError(), slab_[r] = nullptr, fail("no memory on a card");
        layers_[r].resize((size_t) g.n_layers);
    }
    size_t at = 0;
    for (int l = 0; l < g.n_layers; ++l)
        for (const Place& p : places) {
            a.resize((size_t) (R * p.in)), b.resize((size_t) (p.out * R));
            if (!f.read(reinterpret_cast<char*>(a.data()), (std::streamsize) a.size() * 4) || !f.read(reinterpret_cast<char*>(b.data()), (std::streamsize) b.size() * 4))
                return fail("cut short");
            const int64_t in = p.cols ? p.in / 2 : p.in, out = p.cols ? p.out : p.out / 2;
            for (int r = 0; r < 2; ++r) {
                float* const A = host[r].data() + at;   // [rank][in], then B as the kernel reads it: [rank][out]
                float* const B = A + R * in;
                const int64_t i0 = p.cols ? r * in : 0, o0 = p.cols ? 0 : r * out;
                for (int64_t k = 0; k < R; ++k) {
                    std::memcpy(A + k * in, a.data() + k * p.in + i0, (size_t) in * 4);
                    for (int64_t j = 0; j < out; ++j) B[k * out + j] = b[(size_t) ((o0 + j) * R + k)];
                }
                ka::Factors& to = layers_[r][(size_t) l].*p.to;
                float* const dev = static_cast<float*>(slab_[r]) + at;
                to.a = dev, to.b = dev + R * in, to.scale = scale, to.rank = (int32_t) R;
            }
            at += (size_t) (R * (in + out));
        }
    readout_.resize((size_t) (C * E));
    if (!f.read(reinterpret_cast<char*>(readout_.data()), (std::streamsize) readout_.size() * 4) || f.peek() != EOF) return fail("the readout's size");
    for (int r = 0; r < 2; ++r) {
        const core::OnDevice on(dev_[r]);
        if (cudaMemcpy(slab_[r], host[r].data(), host[r].size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) return fail("the copy to a card");
    }
    return true;
}

// ---- a layer's steps on one card ------------------------------------------------------------------------------------------

namespace {
/// Room for the steps: the low-rank rows of the output product's input, one card's then the other's, then the kernels' scratch.
size_t z_floats(int rank) { return (size_t) kChunk * (size_t) rank; }
}  // namespace

void PromptPath::ext_open(int rank, cudaStream_t st) {
    if (ext_rank_ >= rank) return;
    if (ext_) cudaFree(ext_);
    ext_ = nullptr, ext_rank_ = 0;
    // the table of Factors a launch reads: written per step in the launch's own order, so each step has its own slot
    const size_t slots = (size_t) m_->geo().n_layers * kExtSteps * ka::kMaxDests * sizeof(ka::Factors);
    const size_t bytes = slots + ((size_t) rank * rank + 2 * z_floats(rank) + ka::scratch_floats(ka::kMaxDests, kChunk, rank)) * 4;
    if (cudaMalloc(&ext_, bytes) != cudaSuccess) {
        cudaGetLastError();
        ext_ = nullptr;
        throw std::runtime_error("no memory for an extension's rows");
    }
    ext_rank_ = rank;
    std::vector<float> one((size_t) rank * rank);
    for (int i = 0; i < rank; ++i) one[(size_t) i * (size_t) rank + (size_t) i] = 1.f;
    cudaMemcpyAsync(ext_one(), one.data(), one.size() * 4, cudaMemcpyHostToDevice, st);
}

float* PromptPath::ext_one() const {
    return reinterpret_cast<float*>(static_cast<uint8_t*>(ext_) + (size_t) m_->geo().n_layers * kExtSteps * ka::kMaxDests * sizeof(ka::Factors));
}
float* PromptPath::ext_z(int card) const { return ext_one() + (size_t) ext_rank_ * ext_rank_ + (size_t) card * z_floats(ext_rank_); }

// y += scale B (A x) for up to four projections of one input
void PromptPath::ext_step(int l, int step, std::initializer_list<ExtDest> to, const float* x, int in, int rows, cudaStream_t st) {
    ka::Factors* const slots = static_cast<ka::Factors*>(ext_) + ((size_t) l * kExtSteps + (size_t) step) * ka::kMaxDests;
    std::vector<ka::Factors> f;
    ka::Dest d[ka::kMaxDests];
    for (const ExtDest& t : to) d[f.size()] = {slots + f.size(), t.y, t.ld, t.out}, f.push_back(t.f);
    cudaMemcpyAsync(slots, f.data(), f.size() * sizeof(ka::Factors), cudaMemcpyHostToDevice, st);   // pageable: taken before the call returns
    ka::chunk(x, ka::Num::F32, in, in, d, (int) f.size(), ka::Num::F32, rows, {ext_z(2), f[0].rank}, st);
}

// The attention's projections of x_: tmp_ (free until the heads are summed) holds the normed rows.
void PromptPath::ext_qgkv(int l, int rank, int rows, const ExtLayer& e, cudaStream_t st) {
    const Geometry& g = m_->geo();
    const LayerWeights& w = m_->layer(l, rank);
    const int qd = w.sh.n_head * w.sh.hd, kd = w.sh.n_kv * w.sh.hd, QG = 2 * qd + 2 * kd;
    stq_rms_norm_f32(x_, w.attn_norm, g.rms_eps, rows, g.n_embd, tmp_, st);
    ext_step(l, 0, {{e.q, qg_, QG, qd}, {e.gate, qg_ + qd, QG, qd}, {e.k, qg_ + 2 * qd, QG, kd}, {e.v, qg_ + 2 * qd + kd, QG, kd}}, tmp_, g.n_embd, rows, st);
}

// This card's part of A x for the output product, from its own heads' rows: the other card's part is the other's to make.
void PromptPath::ext_heads(int l, int rank, int rows, const ExtLayer& e, cudaStream_t st) {
    const int qd = (int) m_->layer(l, rank).o_half[rank].K, R = e.o.rank;
    ka::Factors f = e.o;
    f.b = ext_one(), f.scale = 1.f;
    cudaMemsetAsync(ext_z(rank), 0, (size_t) rows * (size_t) R * 4, st);
    ext_step(l, 1, {{f, ext_z(rank), R, R}}, att_, qd, rows, st);
}

void PromptPath::ext_attn_sum(int l, int rank, int rows, const ExtLayer& e, cudaStream_t st) {
    const Geometry& g = m_->geo();
    const LayerWeights& w = m_->layer(l, rank);
    const int E = g.n_embd;
    for (int h = 0; h < 2; ++h) {
        const Mat& o = w.o_half[h];
        const uint8_t* const in = h == rank ? outbox(true) : inbox(true);
        fp4d::product(o.w, o.scale, E, o.K, in, reinterpret_cast<const float*>(in + fp4d::act_bytes(rows, o.K)), rows, tmp_, E, h == 1, st);
    }
    ka::Factors f = e.o;
    f.a = ext_one();
    for (int h = 0; h < 2; ++h) ext_step(l, 2 + h, {{f, tmp_, E, E}}, ext_z(h), f.rank, rows, st);   // the same order, so the same bits, on both
    add_norm(x_, tmp_, w.post_attn, g.post_eps, rows, E, st);
}

// tensor_mlp with the steps between its products: gate, up and their SwiGLU in fp32. The attention's rows (qp_, qg_, att_) are free.
void PromptPath::ext_mlp(int l, int rank, int rows, const ExtLayer& e, cudaStream_t st) {
    const Geometry& g = m_->geo();
    const LayerWeights& w = m_->layer(l, rank);
    const int64_t E = g.n_embd, F = w.gate.rows;
    const int64_t room = (int64_t) kChunk * (4 * (int64_t) g.n_head * g.hd + 2 * (int64_t) g.n_kv * g.hd);
    const int slice = (int) std::min<int64_t>(kChunk, room / (2 * F + E)) / 256 * 256;
    float *const gate = qp_, *const up = gate + (size_t) slice * F, *const xn = up + (size_t) slice * F;
    int step = 4;
    for (int t0 = 0; t0 < rows; t0 += slice) {
        const int n = std::min(slice, rows - t0);
        const float* const x = x_ + (size_t) t0 * E;
        float* const y = mlp_ + (size_t) t0 * E;
        fp4d::rms_norm_quantize_static(x, w.ffn_norm, g.rms_eps, n, E, w.in_gate_up, a4_, gs_, st);
        fp4d::product(w.gate.w, w.gate.scale, F, E, a4_, gs_, n, gate, F, false, st);
        fp4d::product(w.up.w, w.up.scale, F, E, a4_, gs_, n, up, F, false, st);
        stq_rms_norm_f32(x, w.ffn_norm, g.rms_eps, n, (int) E, xn, st);
        ext_step(l, step, {{e.mlp_gate, gate, F, (int) F}, {e.up, up, F, (int) F}}, xn, (int) E, n, st);
        basalt::kernels::swiglu_scaled(gate, up, nullptr, nullptr, gate, n, F, F, st);
        fp4d::quantize_static(gate, n, F, F, w.in_down, a4d_, gsd_, st);
        fp4d::product(w.down.w, w.down.scale, E, F, a4d_, gsd_, n, y, E, false, st);
        ext_step(l, step + 1, {{e.down, y, E, (int) E}}, gate, (int) F, n, st);
    }
    basalt::kernels::tp_pack_rows10(mlp_, outbox(false), rows, (int) E, st);
}

// ---- the read ---------------------------------------------------------------------------------------------------------------

void Session::tensor_decide_ext(const int32_t* tokens, int n, const DecideExtension& ext) {
    TensorShared& ts = *sh_->tensor;
    if (*ts.err_host != 0) throw std::runtime_error("tensor-parallel peer synchronization timed out");
    PromptLane& a = ts.lanes[0];
    a.path[0] = &sh_->prompt, a.stream[0] = stream_;
    const int32_t* pos[kTensorCards] = {};
    const auto each = [&](auto&& f) {
        for (int r = 0; r < kTensorCards; ++r) {
            const core::OnDevice on(ts.devs[r]);
            f(r, *a.path[r], a.stream[r]);
        }
    };
    each([&](int r, PromptPath& p, cudaStream_t st) {
        p.ext_open(ext.rank(), st);
        pos[r] = r == 0 ? p.tensor_embed(tokens, n, 0, st) : p.positions(n, 0, st);
        cudaEventRecord(a.packed[r], st);
    });
    ts.send(a, 0, 0, a.path[1]->x_rows(), a.path[0]->x_rows(), 0, (size_t) n * (size_t) g_.n_embd * 4);
    each([&](int r, PromptPath&, cudaStream_t st) {
        if (r == 1) cudaStreamWaitEvent(st, a.sent[0][0], 0);
    });
    ts.wait_left(a, 0, 0);
    const size_t z = (size_t) n * (size_t) ext.rank() * 4;
    for (int l = 0; l < g_.n_layers; ++l) {
        each([&](int r, PromptPath& p, cudaStream_t st) {
            const ExtLayer& e = ext.layer(l, r);
            p.tensor_attn_input(l, r, n, st);
            p.tensor_attn(l, r, n, 0, pos[r], (r == 0 ? caches_ : tensor_caches_)[(size_t) l], ts.lanes[1].read[r][(size_t) l], a.read[r][(size_t) l], st, nullptr, &e);
            p.ext_heads(l, r, n, e, st);
            cudaEventRecord(a.packed[r], st);
        });
        const size_t heads = a.path[0]->outbox_bytes(true, n);
        for (int r = 0; r < kTensorCards; ++r) {
            ts.send(a, r, 0, a.path[1 - r]->inbox(true), a.path[r]->outbox(true), 0, heads);
            ts.send(a, r, 1, a.path[1 - r]->ext_z(r), a.path[r]->ext_z(r), (heads + 255) / 256 * 256, z);
        }
        ts.arrive(a, 0), ts.arrive(a, 1);
        each([&](int r, PromptPath& p, cudaStream_t st) {
            p.ext_attn_sum(l, r, n, ext.layer(l, r), st);
            p.ext_mlp(l, r, n, ext.layer(l, r), st);
            cudaEventRecord(a.packed[r], st);
        });
        for (int r = 0; r < kTensorCards; ++r) ts.send(a, r, 0, a.path[1 - r]->inbox(false), a.path[r]->outbox(false), 0, a.path[0]->outbox_bytes(false, n));
        ts.arrive(a, 0);
        each([&](int r, PromptPath& p, cudaStream_t st) { p.tensor_mlp_sum(l, r, 0, n, st); });
    }
}

model::Result Session::decide_blocks(const int32_t* tokens, std::span<const int32_t> blocks, const DecideExtension& ext, std::span<const int32_t> reads, float* rows) {
    const int state = (int) state_.size();
    int64_t n = 0;
    bool ok = m_.tensor() && state > 0 && !blocks.empty() && !reads.empty();
    for (int32_t b : blocks) n += b, ok = ok && b > 0;
    for (int32_t r : reads) ok = ok && r >= 0 && r < n;
    if (!ok || state + n > kChunk || state + n > m_.context())
        return {model::Status::Refused, "museglimmer: an extension's questions need two cards and a state read before them, with it up to " + std::to_string(kChunk) + " tokens"};
    const DecidePlan plan(state, blocks, g_.window, true);
    if (model::Result b = kv_back(state + n); !b.ok()) return b;
    const std::vector<int32_t> keep = std::move(state_);   // not there while a read may fail
    state_.clear();
    const size_t E = (size_t) g_.n_embd;
    std::string err;
    try {
        TensorShared& ts = *sh_->tensor;
        const auto stage = [&](const DecidePlan* p) {
            sh_->prompt.decide(p, stream_);
            const core::OnDevice on(ts.devs[1]);
            ts.lanes[0].path[1]->decide(p, ts.lanes[0].stream[1]);
        };
        const struct Staged {
            const decltype(stage)& f;
            ~Staged() { f(nullptr); }
        } staged{stage};
        stage(&plan);
        tensor_decide_ext(tokens, (int) n, ext);
        for (size_t i = 0; i < reads.size(); ++i)
            cudaMemcpyAsync(rows + i * E, sh_->prompt.x_rows() + (size_t) reads[i] * E, E * sizeof(float), cudaMemcpyDeviceToHost, stream_);
    } catch (const std::exception& e) {
        cudaStreamSynchronize(stream_);
        return {model::Status::Error, std::string("museglimmer: the extension's read: ") + e.what()};
    }
    if (!check(err)) return {model::Status::Error, "museglimmer: " + err};
    if (!settled()) return {model::Status::Error, "museglimmer: the extension's read failed"};
    state_ = keep;
    return final_rows(rows, reads.size());
}

}  // namespace basalt::models::museglimmer
