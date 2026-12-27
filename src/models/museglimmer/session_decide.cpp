// src/models/museglimmer/session_decide.cpp - a decision read (decide.hpp) on one card or a tensor pair.
#include "models/museglimmer/decide.hpp"
#include "models/museglimmer/session_internal.hpp"

#include "basalt/log.hpp"
#include "basalt/prefill/fp4_dense.hpp"

#include <cmath>

namespace basalt::models::museglimmer {

namespace fp4d = basalt::prefill::fp4_dense;

// tensor_prompt for one chunk, ordered for its latency. While the attention's rounded heads cross, each card runs its own through the
// output product. The MLP is one kernel (fp4_dense::mlp_flow), and its partial sums cross piece by piece while it runs.
void Session::tensor_decide(const int32_t* tokens, int n, const std::vector<int32_t>& last) {
    TensorShared& ts = *sh_->tensor;
    if (*ts.err_host != 0) throw std::runtime_error("tensor-parallel peer synchronization timed out");
    PromptLane& a = ts.lanes[0];
    a.path[0] = &sh_->prompt;
    // all runs on the streams that go first but a card's share of the other's MLP, on the session's: it takes the SMs that are free
    const cudaStream_t later[kTensorCards] = {stream_, a.stream[1]};
    a.stream[0] = a.first[0], a.stream[1] = a.first[1];
    const struct Restore {
        PromptLane& a;
        const cudaStream_t* s;
        ~Restore() { a.stream[0] = s[0], a.stream[1] = s[1]; }
    } restore{a, later};
    const int E = g_.n_embd;
    constexpr int kTile = 512, kPieces = fp4d::kFlowPieces, kParts = PromptLane::kParts;
    static_assert(kParts <= fp4d::kFlowParts && kParts * 4 + 2 <= PromptLane::kSends);
    constexpr int kActs = 4 * kParts, kOther = kActs + 1;   // marks: a card's SwiGLU rows are on the other; a card has run its share
    const int32_t* pos[kTensorCards] = {};
    const auto each = [&](auto&& f) {
        for (int r = 0; r < kTensorCards; ++r) {
            const core::OnDevice on(ts.devs[r]);
            f(r, *a.path[r], a.stream[r]);
        }
    };
    // A short read's last outputs are computed on both cards, from the other's rounded SwiGLU rows: those cross while the
    // SwiGLU runs, and fewer sums are left to cross after it.
    constexpr int kBoth = 5;   // pieces: the sums that are left arrive as the kernels end
    const int both = ts.p2p && n <= kTile ? kBoth : 0;
    const int64_t F = g_.n_ff / 2, piece = E / kPieces, rows2 = both * piece;
    const size_t down2 = (size_t) rows2 * (size_t) (F / 2 + F / 16);
    bool copied = false;
    each([&](int r, PromptPath&, cudaStream_t) {
        constexpr size_t bytes = kParts * fp4d::kFlowCounters * sizeof(uint32_t);
        if (!a.counters[r] && (cudaMalloc((void**) &a.counters[r], bytes) != cudaSuccess || cudaMemset(a.counters[r], 0, bytes) != cudaSuccess))
            throw std::runtime_error("no memory for a decision read's counters");
        if (a.other_down[r] || !both) return;
        if (cudaMalloc(&a.other_down[r], down2 * (size_t) g_.n_layers) != cudaSuccess) throw std::runtime_error("no memory for a decision read's share of the other card's MLP");
        for (int l = 0; l < g_.n_layers; ++l) {   // the rows' codes, then their scales
            const uint8_t* const w = static_cast<const uint8_t*>(m_.layer(l, 1 - r).down.w);
            uint8_t* const to = static_cast<uint8_t*>(a.other_down[r]) + (size_t) l * down2;
            const size_t c = (size_t) F / 2, k = (size_t) F / 16, from = (size_t) (E - rows2);
            if (cudaMemcpyPeer(to, ts.devs[r], w + from * c, ts.devs[1 - r], (size_t) rows2 * c) != cudaSuccess ||
                cudaMemcpyPeer(to + (size_t) rows2 * c, ts.devs[r], w + (size_t) E * c + from * k, ts.devs[1 - r], (size_t) rows2 * k) != cudaSuccess)
                throw std::runtime_error("the other card's MLP weights");
        }
        copied = true;
    });
    // cudaMemcpyPeer returns before its copy ends, and the streams below do not wait for it
    if (copied) each([&](int, PromptPath&, cudaStream_t) {
        if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("the other card's MLP weights");
    });
    each([&](int r, PromptPath& p, cudaStream_t st) {
        cudaEventRecord(a.packed[r], later[r]);   // the plan's tables are on their way there
        cudaStreamWaitEvent(st, a.packed[r], 0);
        pos[r] = r == 0 ? p.tensor_embed(tokens, n, 0, st) : p.positions(n, 0, st);
        cudaEventRecord(a.packed[r], st);
    });
    ts.send(a, 0, 0, a.path[1]->x_rows(), a.path[0]->x_rows(), 0, (size_t) n * E * 4);
    each([&](int r, PromptPath& p, cudaStream_t st) {
        if (r == 1) cudaStreamWaitEvent(st, a.sent[0][0], 0);
        p.tensor_attn_input(0, r, n, st);
    });
    ts.wait_left(a, 0, 0);
    const int part = (n + kParts * kTile - 1) / (kParts * kTile) * kTile;
    const size_t row = a.path[0]->decide_row_bytes();
    for (int l = 0; l < g_.n_layers; ++l) {
        const bool end = l + 1 == g_.n_layers;   // the rows read out alone go on from the last attention
        each([&](int r, PromptPath& p, cudaStream_t st) {
            p.tensor_attn(l, r, n, 0, pos[r], (r == 0 ? caches_ : tensor_caches_)[(size_t) l], ts.lanes[1].read[r][(size_t) l], a.read[r][(size_t) l], st, end ? &last : nullptr);
            cudaEventRecord(a.packed[r], st);
        });
        if (end) n = (int) last.size();
        for (int r = 0; r < kTensorCards; ++r) ts.send(a, r, 0, a.path[1 - r]->inbox(true), a.path[r]->outbox(true), 0, a.path[0]->outbox_bytes(true, n));
        each([&](int r, PromptPath& p, cudaStream_t st) { p.decide_heads(l, r, r, n, st); });
        ts.arrive(a, 0);
        each([&](int r, PromptPath& p, cudaStream_t st) {
            p.decide_heads(l, r, 1 - r, n, st);
            p.decide_attn_sum(l, r, n, part, st);
            cudaEventRecord(a.packed[r], st);   // the layer before's rows have been read
            p.decide_mlp(l, r, n, part, a.counters[r], a.counts[r], st);
        });
        for (int r0 = 0, i = 0; r0 < n; r0 += part, ++i) {
            const int m = std::min(part, n - r0);
            const bool shared = both > 0;
            for (int r = 0; r < kTensorCards; ++r) {
                const core::OnDevice on(ts.devs[r]);
                uint32_t* const c = a.counters[r] + i * fp4d::kFlowCounters;
                if (shared) {
                    const size_t group = (size_t) fp4d::flow_group_rows(m) * fp4d::kFlowCols / 2;
                    const int groups = (int) (F / fp4d::kFlowCols);
                    for (cudaEvent_t e : a.packed) cudaStreamWaitEvent(a.copy[r], e, 0);
                    for (int g = 0; g < groups; ++g) {
                        fp4d::wait_count(a.copy[r], c + g, a.counts[r][2 * i]);
                        cudaMemcpyPeerAsync(a.path[1 - r]->decide_mid(r0, true) + (size_t) g * group, ts.devs[1 - r], a.path[r]->decide_mid(r0, false) + (size_t) g * group,
                                            ts.devs[r], fp4d::flow_group_bytes(m), a.copy[r]);
                    }
                    cudaEventRecord(a.sent[r][kActs], a.copy[r]);
                    const core::OnDevice other(ts.devs[1 - r]);   // a kernel of its own: one that runs may not see what has come in
                    cudaStreamWaitEvent(later[1 - r], a.sent[r][kActs], 0);
                    a.path[1 - r]->decide_other(l, 1 - r, r0, m, rows2, static_cast<uint8_t*>(a.other_down[1 - r]) + (size_t) l * down2, later[1 - r]);
                    cudaEventRecord(a.sent[1 - r][kOther], later[1 - r]);
                }
                const int cross = kPieces - both, sends = std::min(cross, 4);
                for (int s = 0; s < sends; ++s) {   // several pieces a send
                    const int k0 = cross * s / sends, k1 = cross * (s + 1) / sends;
                    const size_t bytes = (size_t) m * (row / kPieces), at = (size_t) r0 * row + (size_t) k0 * bytes;
                    for (int k = k0; k < k1; ++k) fp4d::wait_count(a.copy[r], c + fp4d::kFlowGroups + k, a.counts[r][2 * i + 1]);
                    ts.send(a, r, i * 4 + s, a.path[1 - r]->inbox(false) + at, a.path[r]->outbox(false) + at, at, (size_t) (k1 - k0) * bytes);
                }
            }
        }
        for (int r0 = 0, i = 0; r0 < n; r0 += part, ++i) {
            const int sends = std::min(kPieces - both, 4);
            for (int k = 0; k < sends; ++k) ts.arrive(a, i * 4 + k);
            if (both) each([&](int r, PromptPath&, cudaStream_t st) { cudaStreamWaitEvent(st, a.sent[r][kOther], 0); });
            each([&](int r, PromptPath& p, cudaStream_t st) { p.decide_mlp_sum(l, r, r0, std::min(part, n - r0), n, st); });
        }
    }
    each([&](int r, PromptPath&, cudaStream_t st) {
        cudaEventRecord(a.packed[r], st);
        cudaStreamWaitEvent(later[r], a.packed[r], 0);
    });
}

model::Result Session::fp4_encoder(const std::string& path) {
    std::vector<int> devs(1);
    cudaGetDevice(devs.data());
    if (sh_->tensor && sh_->tensor->p2p) devs.assign(sh_->tensor->devs, sh_->tensor->devs + kTensorCards);
    std::string err;
    if (!m_.encoder().keep_fp4(path, devs, err)) return {model::Status::Error, "museglimmer: " + err};
    basalt::log::info("basalt museglimmer", "image encoder: W4A4 on %zu card%s", devs.size(), devs.size() > 1 ? "s" : "");
    return {};
}

model::Result Session::decide_pictures(std::span<const vision::Rgb> pictures) {
    picture_rows_.clear();
    if (pictures.empty()) return {};
    state_.clear();   // its pictures' rows are other ones
    vision::ImageEncoder& enc = m_.encoder();
    if (!enc.staged()) return {model::Status::NotImplemented, "museglimmer: started without the image encoder"};
    std::string err;
    if (!pictures_) {
        float* p = nullptr;
        if (cudaMalloc((void**) &p, (size_t) kChunk * g_.n_embd * 4) != cudaSuccess) {
            cudaGetLastError();
            return {model::Status::Error, "museglimmer: no memory for a decision read's pictures"};
        }
        pictures_.reset(p);
        if (!enc.keep_on_card(err)) basalt::log::info("basalt museglimmer", "%s: they are streamed for every picture", err.c_str());
    }
    std::vector<vision::ImagePlan> plans;
    int64_t n = 0;
    for (const vision::Rgb& p : pictures) {
        plans.push_back(vision::plan_image(p.w, p.h, enc.geometry().max_image_tokens));
        n += plans.back().cells();
    }
    if (n >= kChunk) return {model::Status::Refused, "museglimmer: the pictures take " + std::to_string(n) + " tokens, a decision read at most " + std::to_string(kChunk)};
    enc.set_lender({}, {});
    std::vector<float> none;
    int at = 0;
    std::vector<int> rows;
    for (size_t i = 0; i < pictures.size(); ++i) {
        const vision::ImagePlan& to = plans[i];
        if (!enc.run(vision::resize_lanczos(pictures[i], to.w(), to.h()), nullptr, 1, none, err, nullptr, pictures_.get() + (size_t) at * g_.n_embd))
            return {model::Status::Error, "museglimmer: " + err};
        rows.push_back(to.cells());
        at += to.cells();
    }
    picture_rows_ = std::move(rows);
    return {};
}

model::Result Session::decide(const int32_t* tokens, int state, std::span<const int32_t> blocks, float* rows) {
    if (m_.pack().mx8 || m_.pack().has_stq || m_.cut().split() || m_.has_drafter() || m_.kv_type() != KvType::F16 || m_.kv_host_vmm())
        return {model::Status::NotImplemented, "museglimmer: a decision read needs an NVFP4 pack, --kv fp16, no drafter, one card or tensor mode"};
    int64_t n = state;
    bool ok = state > 0;
    for (int32_t b : blocks) n += b, ok = ok && b > 0;
    if (!ok || n > kChunk || n > m_.context())
        return {model::Status::Refused, "museglimmer: a decision read takes a state and questions of up to " + std::to_string(kChunk) + " tokens"};
    DecidePlan plan(state, blocks, g_.window);
    if (blocks.empty()) plan.last.push_back(state - 1);   // for the state's cells alone
    size_t from = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (tokens[i] != g_.image_token) continue;
        const size_t k = plan.pictures.size();
        const int64_t i0 = i;
        while (i < n && tokens[i] == g_.image_token) ++i;
        if (k >= picture_rows_.size() || i - i0 != picture_rows_[k] || i > state)
            return {model::Status::Refused, "museglimmer: the state's <|patch|> tokens are not the pictures' rows"};
        plan.pictures.push_back({(int) i0, (int) (i - i0), pictures_.get() + from * (size_t) g_.n_embd});
        from += (size_t) (i - i0);
    }
    if (plan.pictures.size() != picture_rows_.size()) return {model::Status::Refused, "museglimmer: a picture has no <|patch|> tokens in the state"};
    if (model::Result b = kv_back(n); !b.ok()) return b;
    hist_.clear();
    state_.clear();
    head_rows_ = 0, mirrored_ = 0;
    stale_ = true;   // the caches hold no conversation after it
    const size_t E = (size_t) g_.n_embd;
    std::string err;
    bool gathered = false;
    try {
        sh_->prompt.decide(&plan, stream_);
        if (m_.tensor()) {
            TensorShared& ts = *sh_->tensor;
            {
                const core::OnDevice on(ts.devs[1]);
                ts.lanes[0].path[1]->decide(&plan, ts.lanes[0].stream[1]);
            }
            tensor_decide(tokens, (int) n, plan.last);
            gathered = true;
            const core::OnDevice on(ts.devs[1]);
            ts.lanes[0].path[1]->decide(nullptr, ts.lanes[0].stream[1]);
        } else {
            sh_->prompt.chunk(tokens, (int) n, 0, caches_, stream_);
        }
        for (size_t i = 0; i < plan.last.size(); ++i)
            cudaMemcpyAsync(rows + i * E, sh_->prompt.x_rows() + (gathered ? i : (size_t) plan.last[i]) * E, E * sizeof(float), cudaMemcpyDeviceToHost, stream_);
        sh_->prompt.decide(nullptr, stream_);
    } catch (const std::exception& e) {
        cudaStreamSynchronize(stream_);
        return {model::Status::Error, std::string("museglimmer: the decision read: ") + e.what()};
    }
    if (!check(err)) return {model::Status::Error, "museglimmer: " + err};
    if (!settled()) return {model::Status::Error, "museglimmer: the decision read failed"};
    state_.assign(tokens, tokens + state);
    return final_rows(rows, plan.last.size());
}

model::Result Session::decide_state(const int32_t* tokens, int state, bool& read) {
    read = state_.size() != (size_t) state || !std::equal(state_.begin(), state_.end(), tokens);
    if (!read) return {};
    std::vector<float> row((size_t) g_.n_embd);
    return decide(tokens, state, {}, row.data());
}

model::Result Session::final_rows(float* rows, size_t n) {
    const size_t E = (size_t) g_.n_embd;
    if (final_norm_.empty()) {
        final_norm_.resize(E);
        if (cudaMemcpy(final_norm_.data(), m_.output_norm(), E * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "museglimmer: the final norm's weights"};
    }
    for (float* x = rows; x < rows + n * E; x += E) {
        double sum = 0;
        for (size_t i = 0; i < E; ++i) sum += (double) x[i] * x[i];
        const float inv = (float) (1.0 / std::sqrt(sum / (double) E + g_.rms_eps));
        for (size_t i = 0; i < E; ++i) x[i] *= inv * final_norm_[i];
    }
    return {};
}

}  // namespace basalt::models::museglimmer
