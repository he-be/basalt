// src/models/museglimmer/tensor_prompt.cpp - gpu-mode tensor's prompt chunk (TpPrompt, session_internal.hpp).
//
// The chunk's rows are cut in two blocks, rank 0 the first (whole 256-token tiles), rank 1 the rest: a rank keeps the
// residual of its own rows only. Every exchange is of rows already rounded to NVFP4 for the next product, so only a
// quarter of a byte a value crosses the link, on the copy engines beside the products:
//   - the attention's and the MLP's inputs: a rank norms and rounds its own rows (the whole row: one card's arithmetic) and
//     sends them, so each rank's stacked attention and gate/up products run over every row (its rows of the weights);
//   - the output and down products' inputs: a rank rounds its heads' attention output (its half of the MLP's SwiGLU) for
//     the peer's rows and sends them; the owner of a row adds the product of the other rank's columns (o_x, down_x) to its
//     own, in fp32. The attention output's token scales are the whole row's (each row's largest value crosses first), so
//     its codes are one card's; the SwiGLU's scale is the release's static one.
// So a row's sums differ from one card's only in the fp32 order of the two halves' products.
// Each product runs as two calls, own rows then the peer's (a token's row is the same bits at any call length), so the
// rows the peer waits for go first. The attention runs on each rank's heads over every row, the peer's rows first. With
// a drafter, rank 1's residual rows go to rank 0 at the tap layers, and the tap sum's normed rows to rank 1, whose card holds
// the drafter's rings, beside the layers after the last tap (tp_prompt_commit).
#include "models/museglimmer/session_internal.hpp"

#include "basalt/prefill/fp4_dense.hpp"

#include <cublas_v2.h>

#include <cmath>
#include <functional>
#include <stdexcept>

namespace basalt::models::museglimmer {

namespace fp4d = basalt::prefill::fp4_dense;

namespace {
constexpr int kHalf = kChunk / 2;   // a rank's most rows of a chunk
}

struct TpPrompt {
    /// One kind of exchange of a rank: rounded rows it sends (send) and receives (recv), by parity.
    struct Xch {
        void* send[2] = {};
        float* sgs[2] = {};
        void* recv[2] = {};
        float* rgs[2] = {};
        int64_t cols = 0;
        cudaEvent_t ready[2] = {}, sent[2] = {}, used[2] = {};
    };
    enum Kind { kIn = 0, kAtt = 1, kSw = 2, kKinds = 3 };   // product inputs: attention / MLP in, attention out, SwiGLU
    struct Rank {
        int dev = 0;
        cudaStream_t cp = nullptr;               // the copies to the peer
        void* base = nullptr;
        int32_t* io = nullptr;                   // tokens [kChunk], positions [kChunk]
        float *x = nullptr, *tmp = nullptr;      // own rows [kHalf][E]: the residual, a product's sums
        float *qg = nullptr, *qp = nullptr, *att = nullptr;   // every row [kChunk][QG], [kChunk][qd] x 2
        void* a_att = nullptr;                   // own rows' attention output rounded
        float* gs_att = nullptr;
        void* a4d = nullptr;                     // own rows' SwiGLU rounded
        float* gs4d = nullptr;
        Xch x_[kKinds];
        float* am_send[2] = {};                  // each row's largest attention output of this rank's heads, by parity
        float* am_recv[2] = {};                  // the peer's, then the row's (the larger)
        cudaEvent_t am_ready[2] = {}, am_sent[2] = {}, am_used[2] = {};
        float* xfull = nullptr;                  // rank 0 with a drafter: every row's residual at a tap layer
        // [drafter] rank 1's commit of the chunk's context: its rows (bf16 [kChunk][E]), a product's weights as bf16, cuBLAS's
        // workspace, a zero, the rows' positions [kChunk][3]
        void *ctx = nullptr, *blas_ws = nullptr;
        uint16_t* wb = nullptr;
        float* zero = nullptr;
        int32_t* cpos = nullptr;
        cudaEvent_t ctx_ready = nullptr, ctx_sent = nullptr;   // on rank 0
        cudaEvent_t tap_ready = nullptr, tap_sent = nullptr, tap_used = nullptr, done = nullptr;
    } r[2];
    int32_t* io_h = nullptr;
    int32_t* cpos_h = nullptr;
    cublasHandle_t blas = nullptr;               // on rank 1, with a drafter

    template <class A>
    static void lay(Rank& k, const Geometry& g, int64_t F, int rank, bool drafter, A&& take) {
        const size_t C = kChunk, H = kHalf, E = (size_t) g.n_embd, qd = (size_t) g.n_head * g.hd, QG = 2 * qd + 2 * (size_t) g.n_kv * g.hd;
        k.io = (int32_t*) take(2 * C * 4);
        k.x = (float*) take(H * E * 4), k.tmp = (float*) take(H * E * 4);
        k.qg = (float*) take(C * QG * 4), k.qp = (float*) take(C * qd * 4), k.att = (float*) take(C * qd * 4);
        k.a_att = take(fp4d::act_bytes((int64_t) H, (int64_t) qd)), k.gs_att = (float*) take(H * 4);
        k.a4d = take(fp4d::act_bytes((int64_t) H, F)), k.gs4d = (float*) take(H * 4);
        const int64_t cols[kKinds] = {(int64_t) E, (int64_t) qd, F};
        for (int x = 0; x < kKinds; ++x) {
            Xch& c = k.x_[x];
            c.cols = cols[x];
            for (int i = 0; i < 2; ++i) {
                c.send[i] = take(fp4d::act_bytes((int64_t) H, cols[x])), c.sgs[i] = (float*) take(H * 4);
                c.recv[i] = take(fp4d::act_bytes((int64_t) H, cols[x])), c.rgs[i] = (float*) take(H * 4);
            }
        }
        for (int i = 0; i < 2; ++i) k.am_send[i] = (float*) take(C * 4), k.am_recv[i] = (float*) take(C * 4);
        k.xfull = drafter && rank == 0 ? (float*) take(C * E * 4) : nullptr;
        if (drafter && rank == 1) {
            k.ctx = take(C * E * 2);
            k.wb = (uint16_t*) take((size_t) g.draft.n_kv * g.draft.hd * E * 2);
            k.blas_ws = take(PromptPath::kBlasWorkspace);
            k.zero = (float*) take(4);
            k.cpos = (int32_t*) take(C * 3 * 4);
        }
    }
    static uint64_t bytes(const Geometry& g, int64_t F, int rank, bool drafter) {
        Rank k;
        uint64_t at = 0;
        lay(k, g, F, rank, drafter, [&](size_t n) -> void* {
            at = (at + 255) & ~(uint64_t) 255;
            at += n;
            return nullptr;
        });
        return at;
    }
    static std::vector<cudaEvent_t*> events(Rank& k) {
        std::vector<cudaEvent_t*> v = {&k.tap_ready, &k.tap_sent, &k.tap_used, &k.ctx_ready, &k.ctx_sent, &k.done};
        for (int i = 0; i < 2; ++i) v.insert(v.end(), {&k.am_ready[i], &k.am_sent[i], &k.am_used[i]});
        for (Xch& c : k.x_)
            for (int i = 0; i < 2; ++i) v.insert(v.end(), {&c.ready[i], &c.sent[i], &c.used[i]});
        return v;
    }

    ~TpPrompt() {
        for (Rank& k : r) {
            const core::OnDevice on(k.dev);
            if (k.cp) cudaStreamSynchronize(k.cp);
            for (cudaEvent_t* e : events(k))
                if (*e) cudaEventDestroy(*e);
            if (k.cp) cudaStreamDestroy(k.cp);
            if (k.base) cudaFree(k.base);
        }
        if (blas) cublasDestroy(blas);
        if (cpos_h) cudaFreeHost(cpos_h);
        if (io_h) cudaFreeHost(io_h);
    }

    bool init(const MuseGlimmerModel& m, std::string& err) {
        if (cudaMallocHost((void**) &io_h, 2 * (size_t) kChunk * 4) != cudaSuccess) {
            cudaGetLastError();
            err = "out of page-locked memory for the tensor prompt";
            return false;
        }
        const int64_t F = m.layer(0, 0).gate.rows;
        for (int i = 0; i < 2; ++i) {
            Rank& k = r[i];
            k.dev = m.device_of(i);
            const core::OnDevice on(k.dev);
            const uint64_t n = bytes(m.rank_geo(), F, i, m.has_drafter());
            bool ok = cudaMalloc(&k.base, n) == cudaSuccess && cudaStreamCreateWithFlags(&k.cp, cudaStreamNonBlocking) == cudaSuccess;
            for (cudaEvent_t* e : events(k)) ok = ok && cudaEventCreateWithFlags(e, cudaEventDisableTiming) == cudaSuccess;
            if (!ok) {
                cudaGetLastError();
                err = "out of device memory for the tensor prompt on CUDA" + std::to_string(k.dev);
                return false;
            }
            uint8_t* b = static_cast<uint8_t*>(k.base);
            uint64_t at = 0;
            lay(k, m.rank_geo(), F, i, m.has_drafter(), [&](size_t sz) -> void* {
                at = (at + 255) & ~(uint64_t) 255;
                void* p = b + at;
                at += sz;
                return p;
            });
        }
        if (!m.has_drafter()) return true;
        const Geometry& g = m.rank_geo();
        const core::OnDevice on(r[1].dev);
        // the keys and values of a commit take the stacked projections' rows (qg), spent once the chunk's layers have run
        if (2 * (int64_t) g.draft.n_kv * g.draft.hd > 2 * (int64_t) g.n_head * g.hd + 2 * (int64_t) g.n_kv * g.hd ||
            cudaMallocHost((void**) &cpos_h, 3 * (size_t) kChunk * 4) != cudaSuccess || cudaMemset(r[1].zero, 0, 4) != cudaSuccess ||
            cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) {
            cudaGetLastError();
            err = "cannot set up the drafter's context on CUDA" + std::to_string(r[1].dev);
            return false;
        }
        cublasSetMathMode(blas, CUBLAS_DEFAULT_MATH);
        cublasSetPointerMode(blas, CUBLAS_POINTER_MODE_DEVICE);
        return true;
    }
};

uint64_t tensor_prompt_bytes(const Pack& pack, const Geometry& rank_geo, int rank, bool drafter) {
    return TpPrompt::bytes(rank_geo, pack.geo.n_ff / 2, rank, drafter);
}

void TpRunPromptDelete::operator()(TpPrompt* p) const { delete p; }

// A prompt chunk over the two ranks (see the file's head). Queued on the session's stream (rank 0) and rank 1's; the
// session's stream waits for rank 1 at the end. Every wait on the peer follows, in the calls' order, the peer's record it
// waits for (a stream waits for an event's last record before the wait is queued).
void Session::tp_prompt(const int32_t* tokens, int n, int64_t pos0, const float* rows) {
    TpRun& t = *sh_->tp;
    if (!t.prompt) {
        auto p = std::unique_ptr<TpPrompt, TpRunPromptDelete>(new TpPrompt);
        std::string err;
        if (!p->init(m_, err)) throw std::runtime_error(err);
        t.prompt = std::move(p);
    }
    TpPrompt& P = *t.prompt;
    const Geometry& rg = m_.rank_geo();
    const int E = g_.n_embd;
    const int64_t qd = (int64_t) rg.n_head * rg.hd, kd = (int64_t) rg.n_kv * rg.hd, QG = 2 * qd + 2 * kd, F = m_.layer(0, 0).gate.rows;
    const int h = std::min(n, ((n + 1) / 2 + 255) / 256 * 256);
    const int o[2] = {0, h}, nn[2] = {h, n - h};
    const cudaStream_t s[2] = {stream_, t.stream1};
    const std::vector<SegKv>* caches[2] = {&caches_, &caches1_};
    auto on = [&](int r) { return core::OnDevice(P.r[r].dev); };

    cudaStreamSynchronize(stream_);   // (the staging below; rank 1's stream follows the window before)
    for (int i = 0; i < n; ++i) {
        P.io_h[i] = tokens ? tokens[i] : 0;
        P.io_h[kChunk + i] = (int32_t) (pos0 + i);
    }
    for (int r = 0; r < 2; ++r) {
        const auto d = on(r);
        cudaMemcpyAsync(P.r[r].io, P.io_h, (size_t) n * 4, cudaMemcpyHostToDevice, s[r]);
        cudaMemcpyAsync(P.r[r].io + kChunk, P.io_h + kChunk, (size_t) n * 4, cudaMemcpyHostToDevice, s[r]);
    }

    int cnt[TpPrompt::kKinds] = {0, 0, 0};   // each kind's exchanges (their parities pick the buffers)
    int am = 0;                               // the attention outputs' row maxima exchanged
    // rank r's rows `rows` rounded by `make` into its send buffer of kind x, then to the peer's receive buffer
    auto send = [&](int r, int x, int rows, const std::function<void(void* act, float* gs)>& make) {
        TpPrompt::Xch &c = P.r[r].x_[x], &pc = P.r[1 - r].x_[x];
        const int p = cnt[x] & 1;
        const auto d = on(r);
        cudaStreamWaitEvent(s[r], c.sent[p], 0);   // the send before from this buffer has left
        if (rows > 0) make(c.send[p], c.sgs[p]);
        cudaEventRecord(c.ready[p], s[r]);
        cudaStreamWaitEvent(P.r[r].cp, c.ready[p], 0);
        cudaStreamWaitEvent(P.r[r].cp, pc.used[p], 0);   // the peer has read its buffer of this parity
        if (rows > 0) {
            cudaMemcpyPeerAsync(pc.recv[p], P.r[1 - r].dev, c.send[p], P.r[r].dev, fp4d::act_bytes(rows, c.cols), P.r[r].cp);
            cudaMemcpyPeerAsync(pc.rgs[p], P.r[1 - r].dev, c.sgs[p], P.r[r].dev, (size_t) rows * 4, P.r[r].cp);
        }
        cudaEventRecord(c.sent[p], P.r[r].cp);
    };
    auto recv = [&](int r, int x) {   // the peer's rows of kind x in recv[parity]
        const auto d = on(r);
        cudaStreamWaitEvent(s[r], P.r[1 - r].x_[x].sent[cnt[x] & 1], 0);
    };
    auto used = [&](int r, int x) {
        const auto d = on(r);
        cudaEventRecord(P.r[r].x_[x].used[cnt[x] & 1], s[r]);
    };
    auto rin = [&](int r, int x) { return P.r[r].x_[x].recv[cnt[x] & 1]; };
    auto rgs = [&](int r, int x) { return P.r[r].x_[x].rgs[cnt[x] & 1]; };
    auto sin = [&](int r, int x) { return P.r[r].x_[x].send[cnt[x] & 1]; };
    auto sgs = [&](int r, int x) { return P.r[r].x_[x].sgs[cnt[x] & 1]; };
    // the attention of rows [r0, r0 + m) of rank r (its heads, keys prepared)
    auto attend = [&](int r, int l, int r0, int m) {
        if (m <= 0) return;
        TpPrompt::Rank& k = P.r[r];
        AttnPrompt a;
        a.q = k.qp + (size_t) r0 * qd, a.pos0 = pos0 + r0, a.gate = k.qg + (size_t) r0 * QG + qd, a.ld_gate = QG;
        a.sh = m_.layer(l, r).sh, a.kv_type = m_.layer_kv_type(l), a.kv = (*caches[r])[(size_t) l];
        a.out = k.att + (size_t) r0 * qd;
        attn_prompt(a, m, s[r]);
    };

    for (int r = 0; r < 2; ++r) {   // the rows' embeddings and layer 0's attention input
        const auto d = on(r);
        TpPrompt::Rank& k = P.r[r];
        const Mat& em = m_.embedding(r);
        if (nn[r] > 0 && rows) {   // [vision] the projector's rows enter the residual stream as they are (PromptPath::picture)
            cudaMemcpyAsync(k.x, rows + (size_t) o[r] * E, (size_t) nn[r] * E * 4, cudaMemcpyHostToDevice, s[r]);
            cudaStreamSynchronize(s[r]);   // `rows` may be pageable and go away after the call
        } else if (nn[r] > 0) {
            embed_rows(em.w, em.scale, em.rows, k.io + o[r], nn[r], E, g_.rms_eps, k.x, s[r]);
        }
        send(r, TpPrompt::kIn, nn[r], [&](void* act, float* gs) {
            fp4d::rms_norm_quantize(k.x, m_.layer(0, r).attn_norm, g_.rms_eps, nn[r], E, act, gs, nullptr, s[r]);
        });
    }
    ++cnt[TpPrompt::kIn];
    for (int l = 0; l < g_.n_layers; ++l) {
        // the stacked attention products over own rows (their input as sent: the parity before)
        --cnt[TpPrompt::kIn];
        for (int r = 0; r < 2; ++r) {
            const auto d = on(r);
            const LayerWeights& w = m_.layer(l, r);
            if (nn[r] > 0)
                fp4d::product(w.qgkv.w, w.qgkv.scale, QG, E, sin(r, TpPrompt::kIn), sgs(r, TpPrompt::kIn), nn[r], P.r[r].qg + (size_t) o[r] * QG,
                              QG, false, s[r]);
        }
        for (int r = 0; r < 2; ++r) {   // the peer's rows' products, the keys, the peer's rows' attention out to the peer
            const auto d = on(r);
            TpPrompt::Rank& k = P.r[r];
            const LayerWeights& w = m_.layer(l, r);
            recv(r, TpPrompt::kIn);
            if (nn[1 - r] > 0)
                fp4d::product(w.qgkv.w, w.qgkv.scale, QG, E, rin(r, TpPrompt::kIn), rgs(r, TpPrompt::kIn), nn[1 - r],
                              k.qg + (size_t) o[1 - r] * QG, QG, false, s[r]);
            used(r, TpPrompt::kIn);
            Prep p;
            p.q = k.qg, p.k = k.qg + 2 * qd, p.v = k.qg + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG, p.pos = k.io + kChunk;
            p.q_scale = g_.q_scale / std::sqrt((float) g_.hd), p.rope = w.rope, p.eps = g_.rms_eps, p.sh = w.sh, p.kv_type = m_.layer_kv_type(l);
            p.q_out = k.qp;
            p.kv.c[0] = (*caches[r])[(size_t) l];
            attn_prep(p, n, s[r]);
            attend(r, l, o[1 - r], nn[1 - r]);
            attend(r, l, o[r], nn[r]);
            // each row's largest output of this rank's heads to the peer
            const int ap = am & 1;
            cudaStreamWaitEvent(s[r], k.am_sent[ap], 0);
            tp::row_amax(k.att, n, qd, qd, k.am_send[ap], s[r]);
            cudaEventRecord(k.am_ready[ap], s[r]);
            cudaStreamWaitEvent(k.cp, k.am_ready[ap], 0);
            cudaStreamWaitEvent(k.cp, P.r[1 - r].am_used[ap], 0);
            cudaMemcpyPeerAsync(P.r[1 - r].am_recv[ap], P.r[1 - r].dev, k.am_send[ap], k.dev, (size_t) n * 4, k.cp);
            cudaEventRecord(k.am_sent[ap], k.cp);
        }
        ++cnt[TpPrompt::kIn];
        for (int r = 0; r < 2; ++r) {   // the rows' token scales; the peer's rows' attention out to the peer, then own rows' output
            const auto d = on(r);
            TpPrompt::Rank& k = P.r[r];
            const LayerWeights& w = m_.layer(l, r);
            const int ap = am & 1;
            cudaStreamWaitEvent(s[r], P.r[1 - r].am_sent[ap], 0);
            float* rowmax = k.am_recv[ap];
            tp::max_into(rowmax, k.am_send[ap], n, s[r]);
            send(r, TpPrompt::kAtt, nn[1 - r], [&](void* act, float* gs) {
                fp4d::quantize_amax_f32(k.att + (size_t) o[1 - r] * qd, rowmax + o[1 - r], nn[1 - r], qd, qd, act, gs, s[r]);
            });
            if (nn[r] > 0) {
                fp4d::quantize_amax_f32(k.att + (size_t) o[r] * qd, rowmax + o[r], nn[r], qd, qd, k.a_att, k.gs_att, s[r]);
                fp4d::product(w.o.w, w.o.scale, E, qd, k.a_att, k.gs_att, nn[r], k.tmp, E, false, s[r]);
            }
            cudaEventRecord(k.am_used[ap], s[r]);
        }
        ++am;
        for (int r = 0; r < 2; ++r) {   // own rows' output (the peer's columns), the MLP's input
            const auto d = on(r);
            TpPrompt::Rank& k = P.r[r];
            const LayerWeights& w = m_.layer(l, r);
            recv(r, TpPrompt::kAtt);
            if (nn[r] > 0) fp4d::product(w.o_x.w, w.o_x.scale, E, qd, rin(r, TpPrompt::kAtt), rgs(r, TpPrompt::kAtt), nn[r], k.tmp, E, true, s[r]);
            if (const float* av = m_.ablate(1, l, r)) tp::project_rows(k.tmp, nn[r], E, av, m_.ablate_scale(1, l), s[r]);   // [ablation]
            used(r, TpPrompt::kAtt);
            if (r == 1) cudaStreamWaitEvent(s[r], k.tap_sent, 0);   // a tap's copy of the residual has left
            if (nn[r] > 0) add_norm(k.x, k.tmp, w.post_attn, g_.post_eps, nn[r], E, s[r]);
            send(r, TpPrompt::kIn, nn[r], [&](void* act, float* gs) {
                fp4d::rms_norm_quantize_static(k.x, w.ffn_norm, g_.rms_eps, nn[r], E, w.in_gate_up, act, gs, s[r]);
            });
        }
        ++cnt[TpPrompt::kAtt];
        for (int r = 0; r < 2; ++r) {   // own rows' SwiGLU (its half), the peer's rows' to the peer, own rows' down
            const auto d = on(r);
            TpPrompt::Rank& k = P.r[r];
            const LayerWeights& w = m_.layer(l, r);
            if (nn[r] > 0)
                fp4d::swiglu_quantize_static(w.gate.w, w.up.w, w.gate.scale, w.up.scale, F, E, sin(r, TpPrompt::kIn), sgs(r, TpPrompt::kIn), nn[r],
                                             w.in_down, k.a4d, k.gs4d, s[r]);
            recv(r, TpPrompt::kIn);
            send(r, TpPrompt::kSw, nn[1 - r], [&](void* act, float* gs) {
                fp4d::swiglu_quantize_static(w.gate.w, w.up.w, w.gate.scale, w.up.scale, F, E, rin(r, TpPrompt::kIn), rgs(r, TpPrompt::kIn),
                                             nn[1 - r], w.in_down, act, gs, s[r]);
            });
            used(r, TpPrompt::kIn);
            if (nn[r] > 0) fp4d::product(w.down.w, w.down.scale, E, F, k.a4d, k.gs4d, nn[r], k.tmp, E, false, s[r]);
        }
        ++cnt[TpPrompt::kIn];
        for (int r = 0; r < 2; ++r) {   // own rows' down (the peer's columns), the residual
            const auto d = on(r);
            TpPrompt::Rank& k = P.r[r];
            const LayerWeights& w = m_.layer(l, r);
            recv(r, TpPrompt::kSw);
            if (nn[r] > 0) fp4d::product(w.down_x.w, w.down_x.scale, E, F, rin(r, TpPrompt::kSw), rgs(r, TpPrompt::kSw), nn[r], k.tmp, E, true, s[r]);
            if (const float* mv = m_.ablate(2, l, r)) tp::project_rows(k.tmp, nn[r], E, mv, m_.ablate_scale(2, l), s[r]);   // [ablation]
            used(r, TpPrompt::kSw);
            if (nn[r] > 0) {
                FfnEnd fe;
                fe.x = k.x, fe.mlp = k.tmp, fe.n_post = w.post_ffw, fe.eps_post = g_.post_eps, fe.eps = g_.rms_eps;
                ffn_end(fe, nn[r], E, s[r]);
                if (const float* rv = m_.ablate(0, l, r)) tp::project_rows(k.x, nn[r], E, rv, m_.ablate_scale(0, l), s[r]);   // [ablation]
            }
        }
        ++cnt[TpPrompt::kSw];
        int tap = -1;
        for (int j = 0; j < kTaps; ++j)
            if (kTapLayers[j] == l && m_.has_drafter()) tap = j;
        if (tap >= 0) {   // rank 1's residual rows beside rank 0's for the drafter's block on rank 0
            TpPrompt::Rank &k0 = P.r[0], &k1 = P.r[1];
            {
                const auto d = on(1);
                cudaEventRecord(k1.tap_ready, s[1]);
                cudaStreamWaitEvent(k1.cp, k1.tap_ready, 0);
                cudaStreamWaitEvent(k1.cp, k0.tap_used, 0);
                if (nn[1] > 0) cudaMemcpyPeerAsync(k0.xfull + (size_t) o[1] * E, k0.dev, k1.x, k1.dev, (size_t) nn[1] * E * 4, k1.cp);
                cudaEventRecord(k1.tap_sent, k1.cp);
            }
            const auto d = on(0);
            cudaStreamWaitEvent(s[0], k0.tap_used, 0);
            cudaMemcpyAsync(k0.xfull, k0.x, (size_t) nn[0] * E * 4, cudaMemcpyDeviceToDevice, s[0]);
            cudaStreamWaitEvent(s[0], k1.tap_sent, 0);
            if (tap == 0) cudaStreamWaitEvent(s[0], k0.ctx_sent, 0);   // the chunk before's context has left (a picture's too)
            sh_->prompt.drafter_tap(tap, k0.xfull, n, s[0]);
            cudaEventRecord(k0.tap_used, s[0]);
            if (tap == kTaps - 1) {   // the context's rows to rank 1 while the last layers run
                const void* ctx = sh_->prompt.draft_context(n, s[0]);
                cudaEventRecord(k0.ctx_ready, s[0]);
                cudaStreamWaitEvent(k0.cp, k0.ctx_ready, 0);
                cudaMemcpyPeerAsync(k1.ctx, k1.dev, ctx, k0.dev, (size_t) n * E * 2, k0.cp);
                cudaEventRecord(k0.ctx_sent, k0.cp);
            }
        }
        if (l + 1 < g_.n_layers) {
            for (int r = 0; r < 2; ++r) {   // the next layer's attention input to the peer
                const auto d = on(r);
                TpPrompt::Rank& k = P.r[r];
                send(r, TpPrompt::kIn, nn[r], [&](void* act, float* gs) {
                    fp4d::rms_norm_quantize(k.x, m_.layer(l + 1, r).attn_norm, g_.rms_eps, nn[r], E, act, gs, nullptr, s[r]);
                });
            }
            ++cnt[TpPrompt::kIn];
        }
    }
    const auto d = on(1);
    cudaEventRecord(P.r[1].done, s[1]);
    const auto d0 = on(0);
    cudaStreamWaitEvent(stream_, P.r[1].done, 0);
}

// The chunk's context rows (tp_prompt sent them) through each drafter layer's k and v into its rings, rank 1's: the products of
// the prompt path (PromptPath::draft_commit), queued behind rank 1's layers.
void Session::tp_prompt_commit(int n, int64_t pos0) {
    TpPrompt& P = *sh_->tp->prompt;
    TpPrompt::Rank& k = P.r[1];
    const cudaStream_t st = sh_->tp->stream1;
    const DraftWeights& w = m_.drafter();
    const int64_t kd = (int64_t) w.g.n_kv * w.g.hd;
    struct Ops {   // spec::dflash2::context_layers' products
        TpPrompt& P;
        const DraftWeights& w;
        int64_t kd;
        cudaStream_t s;
        spec::dflash2::LayerVecs layer(int l) const {
            const DraftLayer& L = w.layers[(size_t) l];
            return {L.attn_norm, L.ffn_norm, L.q_norm, L.k_norm, L.base_a, L.base_f};
        }
        void kv(int l, const void* a, float* key, float* v, int rows) {
            TpPrompt::Rank& r = P.r[1];
            bf16_product(P.blas, r.wb, r.blas_ws, r.zero, w.layers[(size_t) l].k, key, kd, a, rows, s);
            bf16_product(P.blas, r.wb, r.blas_ws, r.zero, w.layers[(size_t) l].v, v, kd, a, rows, s);
        }
    };
    {
        const core::OnDevice on(k.dev);
        cudaStreamWaitEvent(st, P.r[0].ctx_sent, 0);
        upload_positions(P.cpos_h, k.cpos, n, pos0, st);
        Ops ops{P, w, kd, st};
        spec::dflash2::context_layers(ops, w.g.layers, draft_shape(g_), k.ctx, k.qg, k.qg + (size_t) n * kd, k.cpos, n, ds_->dk.data(),
                                      ds_->dv.data(), pos0, ds_->cells, st);
        cudaEventRecord(k.done, st);
    }
    cudaStreamWaitEvent(stream_, k.done, 0);   // the session's sync covers rank 1's (P.cpos_h, the rings)
    note_commit(*ds_, pos0, n);
}

}  // namespace basalt::models::museglimmer
