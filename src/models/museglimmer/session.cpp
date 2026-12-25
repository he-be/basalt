// src/models/museglimmer/session.cpp - a Muse Glimmer session's setup: the forward scratch its sessions share, the session's
// own buffers, and make_session.
#include "models/museglimmer/session_internal.hpp"
#include "basalt/core/alloc_granule.hpp"

namespace basalt::models::museglimmer {

Shared::~Shared() {
    if (draft_done) cudaEventDestroy(draft_done);
    for (void* p : bufs) cudaFree(p);
}

namespace {

// The forward's scratch of `R` rows, one allocation each through `a` (bytes -> pointer, null once one failed): what
// Shared::init allocates and what attach_bytes counts. `blog`: the batch windows' logits; `head`: the head's rows (a split's
// later card runs no head).
template <class A>
void lay_shared(Shared& s, const Geometry& g, int64_t R, bool blog, A&& a, bool head = true, DraftPart draft = DraftPart::None, bool has_stq = false) {
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.hd, QG = 2 * qd + 2 * (int64_t) g.n_kv * g.hd;
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    s.x = f(R * E), s.tmp = f(R * E), s.mlp = f(R * E), s.xn = f(R * E);
    s.qg = f(R * QG), s.qp = f(R * qd);
    s.act = a(wg::act_bytes(std::max<int64_t>(E, qd)));
    s.act_h = a(wg::act_bytes(g.n_ff));
    s.attn_scr = f((int64_t) attn_scratch_floats(kRows, g.n_head, g.hd));   // (attn_rows' groups)
    s.hraw = head ? f(R * g.vocab_rows()) : nullptr;
    s.blog = blog ? f(R * g.n_vocab) : nullptr;
    s.io = (int32_t*) a(2 * R * 4);
    s.tree = (int32_t*) a((size_t) kRows * (kTreeSlots + 1) * 4);
    if (head && g.draft.layers > 0) lay_draft(s.draft, g, R, blog ? R : kRows, draft, a);   // (on the main card, or [tensor] both)
    window_workspace(g, s.ws.partial_floats, s.ws.tickets_n);
    const int64_t groups = (R + wg::kRows - 1) / wg::kRows;   // a call's groups each take their own part
    s.ws.partial_floats *= (size_t) groups;
    s.ws.tickets_n *= (size_t) groups;
    if (s.ws.tickets_n) {
        s.ws.partial = f((int64_t) s.ws.partial_floats);
        s.ws.tickets = (int32_t*) a(s.ws.tickets_n * 4);
    }
    if (has_stq) {
        const int64_t max_k = std::max<int64_t>(2 * std::max(E, qd), g.n_ff);
        const int64_t max_out = std::max<int64_t>(g.n_ff, QG);
        void* p = a(stq_decode_scratch_bytes((int) R, max_k, max_out));
        stq_decode_scratch_init(s.stq, p, (int) R, max_k, max_out);
    }
}

// A session's own buffers beside the pool: the picks and the logprobs' rows; with a drafter, its drafts (its rings are in
// the session's fixed region of the pool).
template <class A>
void lay_own(int32_t*& pick, float*& lp, DraftState* ds, const Geometry& g, int rows, A&& a) {
    pick = (int32_t*) a(4 * kBatchRows);   // the leader can draw the whole batch
    lp = (float*) a((bk::row_logprobs_scratch_floats(rows, g.n_vocab) + (size_t) rows * bk::kLogprobStride) * 4);
    const DraftGeometry& d = g.draft;
    if (!ds || d.layers == 0) return;
    ds->cells = draft_ring_cells(d);
    ds->anchor = (int32_t*) a(4);
    ds->ids = (int32_t*) a(kRows * 4);
    ds->conf = (float*) a(kRows * 4);
    ds->tree = (bk::DraftTree*) a(sizeof(bk::DraftTree));
    ds->tree_scale = (float*) a(2 * kTreeNodes * 4);
}

}  // namespace

uint64_t attach_bytes(const Pack& pack, int64_t context, KvType kv, int sessions, bool drafter, int rows) {
    const Geometry& g = pack.geo;
    const bool use_draft = drafter && g.draft.layers > 0;
    const DraftPart part = use_draft ? DraftPart::All : DraftPart::None;
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    const auto count = [&](size_t bytes) -> void* {
        sum += core::cuda_malloc_bytes(std::max<size_t>(bytes, 16));
        return mark;
    };
    {
        Shared s;
        lay_shared(s, g, std::max(rows, window_rows(sessions)), sessions > 1, count, true, part, pack.has_stq);
        if (sessions > 1) lay_shared(s, g, kRows, false, count, true, part, pack.has_stq);   // the side scratch
    }
    sum += core::cuda_malloc_bytes(PromptPath::bytes(g, use_draft, pack.has_stq, kv != KvType::F16 ? context : 0));
    int32_t* pick = nullptr;
    float* lp = nullptr;
    DraftState ds;
    for (int i = 0; i < std::max(sessions, 1); ++i) lay_own(pick, lp, use_draft ? &ds : nullptr, g, rows, count);
    return sum;
}

uint64_t later_card_bytes(const Geometry& g, int sessions, bool drafter, bool has_stq) {
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    const auto count = [&](size_t bytes) -> void* {
        sum += core::cuda_malloc_bytes(std::max<size_t>(bytes, 16));
        return mark;
    };
    Shared s;
    lay_shared(s, g, window_rows(sessions), false, count, false, DraftPart::None, has_stq);
    return sum + core::cuda_malloc_bytes(PromptPath::bytes(g, drafter && g.draft.layers > 0, has_stq));
}

uint64_t tensor_card_bytes(const Pack& pack, const Geometry& g, int rank, int rows, bool drafter) {
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    const auto count = [&](size_t bytes) -> void* {
        sum += core::cuda_malloc_bytes(std::max<size_t>(bytes, 16));
        return mark;
    };
    Shared s;
    lay_shared(s, g, rows, false, count, true, !drafter ? DraftPart::None : rank == 0 ? DraftPart::Ends : DraftPart::Layers);
    if (rank == 0) {   // the prompt path's buffers (the drafter's taps; lent to the image encoder) and the session's own
        sum += core::cuda_malloc_bytes(PromptPath::bytes(pack.geo, drafter));
        int32_t* pick = nullptr;
        float* lp = nullptr;
        DraftState ds;
        lay_own(pick, lp, drafter ? &ds : nullptr, pack.geo, rows, count);
    }
    return sum;
}

uint64_t tensor_link_bytes(const Geometry& g, int rank, int rows) {
    const uint64_t slots = (uint64_t) tp::kSlots * rows * g.n_embd * 4, flags = 4096;
    return core::cuda_malloc_bytes(slots) + 2 * core::cuda_malloc_bytes(flags) +
           (rank == 0 ? core::cuda_malloc_bytes((uint64_t) rows * g.n_vocab * 4) : 0);
}

bool Shared::init(const MuseGlimmerModel& m, int rows, bool main, std::string& err, bool head) {
    R = rows;
    bool ok = true;
    auto a = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 256)) != cudaSuccess) {
            ok = false;
            return nullptr;
        }
        bufs.push_back(p);
        return p;
    };
    const DraftPart part = !m.has_drafter() ? DraftPart::None : !m.tensor() ? DraftPart::All : main ? DraftPart::Ends : DraftPart::Layers;
    lay_shared(*this, m.rank_geo(), R, main && m.sessions() > 1, a, head, part, m.pack().has_stq);
    if (ok && ws.tickets_n && cudaMemset(ws.tickets, 0, ws.tickets_n * 4) != cudaSuccess) ok = false;
    if (ok && m.has_drafter() && cudaEventCreateWithFlags(&draft_done, cudaEventDisableTiming) != cudaSuccess) ok = false;
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the forward's scratch";
        return false;
    }
    if (!main) return true;
    if (!prompt.init(m, err)) return false;
    if (m.sessions() > 1) {   // a slot's short prompt chunk beside the batch windows
        side = std::make_unique<Shared>();
        if (!side->init(m, kRows, false, err)) return false;
    }
    return true;
}

Session::~Session() {
    if (stream_) cudaStreamSynchronize(stream_);
    split_sync();
    tp_sync();
    graphs_.clear();
    split_graphs_.clear();
    tp_graphs_.clear();
    for (void* p : bufs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
    for (cudaEvent_t e : stage_ev_)
        if (e) cudaEventDestroy(e);
    if (stream_) cudaStreamDestroy(stream_);
}

bool Session::init(std::string& err) {
    if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create a stream";
        return false;
    }
    bool ok = true;
    caches_.assign((size_t) g_.n_layers, SegKv{});
    // the caches come from the KV pool as the conversation grows: the global layers' cells side by side in one range of
    // the context, the window layers' rings side by side in one range of the ring; the logits are a fixed region, mapped
    // while the session holds a conversation. On a split each card's layers from its own pool.
    pooled_.clear();
    pooled_.resize((size_t) m_.pool_cards());
    caches1_.assign(m_.tensor() ? (size_t) g_.n_layers : 0, SegKv{});
    const bool rings1 = m_.tensor() && m_.has_drafter();   // [tensor] the drafter's rings on rank 1, beside its layers
    uint8_t* fixed = (uint8_t*) pooled_[0].add_fixed(pool_fixed_bytes(g_, m_.has_drafter() && !rings1, m_.verify_rows()), err);
    if (!fixed) return false;
    uint8_t* rings = m_.has_drafter() && !rings1 ? fixed + logits_bytes(g_, m_.verify_rows()) : nullptr;
    if (rings1) {
        const core::OnDevice on(m_.device_of(1));
        if (!(rings = (uint8_t*) pooled_[1].add_fixed(draft_rings_bytes(g_), err))) return false;
    }
    for (int card = 0; card < m_.pool_cards(); ++card) {   // [tensor] a rank's caches: its key/value heads of every layer
        const core::OnDevice on(m_.device_of(card));
        core::PooledKv& pooled = pooled_[(size_t) card];
        const int l0 = m_.tensor() ? 0 : m_.cut().begin(card), l1 = m_.tensor() ? g_.n_layers : m_.cut().end(card);
        std::vector<SegKv>& cc = m_.tensor() && card > 0 ? caches1_ : caches_;
        std::vector<void*> full_at, ring_at;
        int64_t full_cs = 0, ring_cs = 0, ring_cap = 0;
        {
            std::vector<uint64_t> full, ring;
            pool_cells(m_.rank_geo(), m_.kv_type(), full, ring, ring_cap, l0, l1);
            if (!full.empty() && (full_cs = pooled.add_cells(full, m_.context(), full_at, err)) == 0) return false;
            if (!ring.empty() && (ring_cs = pooled.add_cells(ring, ring_cap, ring_at, err)) == 0) return false;
        }
        size_t full_next = 0, ring_next = 0;
        for (int l = l0; l < l1; ++l) {
            SegKv& c = cc[(size_t) l];
            if (g_.swa[(size_t) l]) {
                c.cap = ring_cap;
                c.k = ring_at[ring_next++];
                c.v = ring_at[ring_next++];
                c.cs = c.vcs = ring_cs;
            } else {
                c.cap = m_.context();
                c.k = full_at[full_next++];
                c.v = full_at[full_next++];
                c.cs = c.vcs = full_cs;
            }
        }
        pooled.set_unmapped(kSessionGraphs);   // what a running slot takes from the pool at least, its window graphs counted in it
    }
    logits_ = (float*) fixed;
    m_.set_least(pooled_[0].least_backing());
    if (m_.has_drafter()) ds_ = std::make_unique<DraftState>();
    lay_own(pick_, lp_, ds_.get(), g_, m_.verify_rows(), [&](size_t bytes) { return alloc(bytes, ok); });
    if (ds_ && ok) {
        float sc[2 * kTreeNodes];
        std::fill(sc, sc + 2 * kTreeNodes, 1.0f / kTreeTemp);
        if (cudaMemcpy(ds_->tree_scale, sc, sizeof sc, cudaMemcpyHostToDevice) != cudaSuccess) ok = false;
    }
    if (ds_ && ok) {   // the rings in the fixed region (new pages come cleared); the drafts' and the commits' pinned staging
        pool_draft_rings(g_, rings, ds_->dk, ds_->dv);
        for (auto [p, n] : {std::pair<void**, size_t>{(void**) &ds_->ids_h, kRows * 4}, {(void**) &ds_->conf_h, kRows * 4},
                            {(void**) &ds_->tok_h, kRows * 4}, {(void**) &ds_->pos_h, kRows * 12}, {(void**) &ds_->cpos_h, kBatchRows * 12},
                            {(void**) &ds_->tree_h, sizeof(bk::DraftTree)}}) {
            if (ok && cudaMallocHost(p, n) != cudaSuccess) ok = false;
            else if (ok) pinned_.push_back(*p);
        }
    }
    draws_.init((int) g_.n_vocab, [this](size_t bytes) {
        bool took = true;
        void* p = alloc(bytes, took);
        if (!took) cudaGetLastError();
        return p;
    });
    if (ok && cudaMallocHost((void**) &pick_h_, 4 * kBatchRows) != cudaSuccess) ok = false;
    else if (ok) pinned_.push_back(pick_h_);
    if (ok && cudaMallocHost((void**) &io_h_, (size_t) kStage * 2 * kBatchRows * 4) != cudaSuccess) ok = false;
    else if (ok) pinned_.push_back(io_h_);
    if (ok && ds_ && cudaMallocHost((void**) &tree_h_, (size_t) kRows * (kTreeSlots + 1) * 4) != cudaSuccess) ok = false;
    else if (ok && ds_) pinned_.push_back(tree_h_);
    for (cudaEvent_t& e : stage_ev_)
        if (ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) ok = false;
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the session";
        return false;
    }
    sh_ = std::static_pointer_cast<Shared>(m_.shared().lock());
    if (!sh_) {
        sh_ = std::make_shared<Shared>();
        if (!sh_->init(m_, m_.window_rows(), true, err)) return false;
        sh_->batch.set_slots(m_.sessions());
        m_.shared() = sh_;
    }
    x_ = sh_.get();
    return (!m_.cut().split() || split_init(err)) && (!m_.tensor() || tp_init(err));
}

std::unique_ptr<model::ModelSession> make_session(MuseGlimmerModel& model, std::string& err) {
    auto s = std::make_unique<Session>(model);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace basalt::models::museglimmer
