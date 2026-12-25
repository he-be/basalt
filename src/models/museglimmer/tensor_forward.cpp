// src/models/museglimmer/tensor_forward.cpp - gpu-mode tensor's run over the two ranks (TpRun, session_internal.hpp): rank
// 1's scratch and the exchange, a window's two graphs.
//
// A window runs one graph a rank, both launched before either is waited on: each rank embeds the window's rows (from
// the one table in page-locked RAM), runs its shard of every layer with the all-reduces between them (tp.hpp), and its rows of
// the head; rank 1 writes its softcapped logits into rank 0's receive buffer and raises a channel, rank 0 waits for it and
// puts them beside its own in the session's logits, so the draws, log probabilities and every later reader see one
// vocabulary as on one card.
#include "models/museglimmer/session_internal.hpp"

#include "basalt/kernels/elementwise.hpp"

#include <cstdlib>
#include <cstring>

namespace basalt::models::museglimmer {

TpRun::~TpRun() {
    sync();
    for (auto [e, d] : {std::pair{ev_ctx, dev[0]}, std::pair{ev_dact, dev[1]}, std::pair{ev_dhead, dev[1]}})
        if (e) {
            const core::OnDevice on(d);
            cudaEventDestroy(e);
        }
    if (sh1) {
        const core::OnDevice on(dev[1]);
        sh1.reset();
    }
    if (stream1) {
        const core::OnDevice on(dev[1]);
        cudaStreamDestroy(stream1);
    }
    for (const auto& [d, p] : dev_bufs) {
        const core::OnDevice on(d);
        cudaFree(p);
    }
    for (void* p : host) cudaFreeHost(p);
}

bool TpRun::sync() const {
    if (!stream1) return true;
    const core::OnDevice on(dev[1]);
    return cudaStreamSynchronize(stream1) == cudaSuccess;
}

bool TpRun::init(const MuseGlimmerModel& m, int rows, std::string& err) {
    dev[0] = m.device_of(0);
    dev[1] = m.device_of(1);
    const auto dmalloc = [&](int d, size_t bytes) -> void* {
        const core::OnDevice on(d);
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess || cudaMemset(p, 0, bytes) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        dev_bufs.push_back({d, p});
        return p;
    };
    const auto hmalloc = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        host.push_back(p);
        std::memset(p, 0, bytes);
        void* d = nullptr;
        if (cudaHostGetDevicePointer(&d, p, 0) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        return d;
    };
    {
        const core::OnDevice on(dev[1]);
        if (cudaStreamCreateWithFlags(&stream1, cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot create a stream on CUDA" + std::to_string(dev[1]);
            return false;
        }
        sh1 = std::make_unique<Shared>();
        if (!sh1->init(m, rows, false, err)) {
            err = "CUDA" + std::to_string(dev[1]) + ": " + err;
            return false;
        }
    }
    p2p = tensor_p2p(dev[0], dev[1]);
    {
        bool ok = true;
        {
            const core::OnDevice on(dev[0]);
            ok = cudaEventCreateWithFlags(&ev_ctx, cudaEventDisableTiming) == cudaSuccess;
        }
        const core::OnDevice on(dev[1]);
        if (!ok || cudaEventCreateWithFlags(&ev_dact, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_dhead, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot create the tensor link's events";
            return false;
        }
    }
    const char* fmt = std::getenv("BASALT_TP_FP32");
    const bool fp32 = fmt && std::strcmp(fmt, "1") == 0;
    const int64_t max_elems = (int64_t) rows * m.geo().n_embd;
    const size_t slots = (size_t) tp::kSlots * max_elems * 4, flags = (size_t) (tp::kMaxBlocks + tp::kChannels) * 8;
    uint32_t* error_d = static_cast<uint32_t*>(hmalloc(64));
    if (!error_d) {
        err = "out of page-locked memory for the tensor link";
        return false;
    }
    error_h = static_cast<uint32_t*>(host.back());
    void* recv[2];
    uint64_t* flag[2];
    for (int r = 0; r < 2; ++r) {
        recv[r] = p2p ? dmalloc(dev[r], slots) : hmalloc(slots);
        flag[r] = static_cast<uint64_t*>(p2p ? dmalloc(dev[r], flags) : hmalloc(flags));
        link[r].epochs = static_cast<uint64_t*>(dmalloc(dev[r], flags));
        if (!recv[r] || !flag[r] || !link[r].epochs) {
            err = "out of memory for the tensor link";
            return false;
        }
    }
    for (int r = 0; r < 2; ++r) {
        tp::Link& l = link[r];
        l.rank = r;
        l.fp32 = fp32;
        l.max_elems = max_elems;
        l.recv = recv[r];
        l.peer_recv = recv[1 - r];
        l.flags = flag[r];
        l.peer_flags = flag[1 - r];
        l.error = error_d;
    }
    const size_t lb = (size_t) rows * (size_t) m.head(1).rows * 4;
    lrecv = lsend = static_cast<float*>(p2p ? dmalloc(dev[0], lb) : hmalloc(lb));
    if (!lrecv) {
        err = "out of memory for rank 1's logits";
        return false;
    }
    basalt::log::info("basalt museglimmer", "gpu-mode tensor: the ranks exchange %s rows through %s", fp32 ? "fp32" : "bf16",
                      p2p ? "each other's memory (P2P)" : "mapped page-locked host memory");
    return true;
}

bool Session::tp_init(std::string& err) {
    if (sh_->tp) return true;
    auto t = std::make_unique<TpRun>();
    if (!t->init(m_, sh_->R, err)) return false;
    sh_->tp = std::move(t);
    return true;
}

bool Session::tp_sync() const {
    return !sh_ || !sh_->tp || sh_->tp->sync();
}

// One rank's window on its stream: the embedding, its shard of the layers, its rows of the head.
void Session::tp_body(int rank, int rows, int head, int64_t full_keys, float* logits) {
    TpRun& t = *sh_->tp;
    Shared& x = rank ? *t.sh1 : *x_;
    const cudaStream_t st = rank ? t.stream1 : stream_;
    const int E = g_.n_embd;
    const int64_t V = g_.n_vocab, V0 = m_.head_split(), V1 = V - V0;
    bk::PdlScope pdl(true, true);
    const Mat& em = m_.embedding(rank);
    embed_rows(em.w, em.scale, em.rows, x.io, rows, E, g_.rms_eps, x.x, st);
    wg::norm_pack(x.x, m_.layer(0, rank).attn_norm, g_.rms_eps, E, rows, x.act, nullptr, st);
    layers(x, 0, g_.n_layers, rows, full_keys, st, false, rank);
    if (head <= 0) return;
    wg::pack(x.xn + (size_t) (rows - head) * E, E, E, head, x.act, st);
    const Mat& hm = m_.head(rank);
    if (rank == 1) {   // its head rows straight into rank 0's buffer as the product finishes them (over the link beside its reads)
        product(x, hm, t.lsend, hm.rows, head, x.act, st);
        tp::signal(t.link[1], 0, st);
        return;
    }
    product(x, hm, x.hraw, hm.rows, head, x.act, st);
    softcap_rows(x.hraw, hm.rows, head, V0, g_.out_mult, g_.softcap, logits, st, V);
    tp::wait(t.link[0], 0, st);
    softcap_rows(t.lrecv, m_.head(1).rows, head, V1, g_.out_mult, g_.softcap, logits + V0, st, V);
}

// A window over the two ranks: both graphs of the window's shape captured before either runs (a rank waits on the other
// inside its graph), rank 1's launched first. The window before has run on both when they start.
bool Session::tp_window(int rows, int head, int64_t full_keys, float* logits, uint64_t shape, std::string& err) {
    TpRun& t = *sh_->tp;
    if (cudaStreamSynchronize(stream_) != cudaSuccess || !t.sync()) {
        err = "a rank's stream failed";
        return false;
    }
    if (*(volatile uint32_t*) t.error_h) {
        err = "gpu-mode tensor: a rank waited for the other past its timeout";
        return false;
    }
    {
        const core::OnDevice on(t.dev[1]);
        cudaMemcpyAsync(t.sh1->io, staged_h_, (size_t) 2 * x_->R * 4, cudaMemcpyHostToDevice, t.stream1);
    }
    auto it = tp_graphs_.find(shape);
    if (it == tp_graphs_.end()) {
        std::vector<core::CapturedGraph> fresh(2);
        for (int r = 1; r >= 0; --r) {
            const core::OnDevice on(t.dev[r]);
            const cudaStream_t st = r ? t.stream1 : stream_;
            if (!fresh[(size_t) r].begin(st, err)) return false;
            tp_body(r, rows, head, full_keys, logits);
            if (!fresh[(size_t) r].end(st, err)) return false;
        }
        it = tp_graphs_.emplace(shape, std::move(fresh)).first;
    }
    {
        const core::OnDevice on(t.dev[1]);
        if (!it->second[1].launch(t.stream1, err)) return false;
    }
    return it->second[0].launch(stream_, err);
}

}  // namespace basalt::models::museglimmer
