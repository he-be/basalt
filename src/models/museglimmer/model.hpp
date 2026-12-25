// src/models/museglimmer/model.hpp - a loaded Muse Glimmer pack: every weight on the main card as the release stores it
// (NVFP4 planes: the attention's stacked [q; gate; k; v] and output projections, the MLP, the token embedding and the
// head), the norms as fp32 factors made from their BF16 weights at load.
#pragma once

#include "basalt/core/pooled_kv.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/model/split_hooks.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "basalt/models/museglimmer/stq_dense.hpp"
#include "models/museglimmer/pack.hpp"
#include "models/museglimmer/split.hpp"
#include "models/museglimmer/vision/encoder.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

constexpr int64_t kDefaultContext = 8192;
/// Rows of a prompt chunk (prompt.hpp): a window layer's ring holds its window and a chunk.
constexpr int kChunk = 2048;

/// A lone DFlash session can use a full batch of target rows to check a greedy lookup proposal.
/// The neural block and the attention scratch keep their own widths.
constexpr int kLookupRows = kBatchRows;
inline int verify_rows(const Pack& pack, const model::LoadRequest& req, bool split) {
    return req.sessions <= 1 && req.draft && req.spec == kRows && pack.geo.draft.block == kRows && !pack.has_stq && !split
               ? kLookupRows : kRows;
}
/// The layers whose residual outputs the DFlash 2 drafter reads (its target_layer_ids), tap j after layer kTapLayers[j].
constexpr int kTaps = 5;
constexpr int kTapLayers[kTaps] = {1, 13, 25, 37, 49};

/// An NVFP4 matrix [rows][K] in planes (kernels/nvfp4_planes.hpp) and its device FP32 tensor scale.
struct Mat {
    const uint8_t* w = nullptr;
    const float* scale = nullptr;
    int64_t rows = 0, K = 0;
};

struct LayerWeights {
    LayerShape sh;
    RopeTab rope;                         ///< the layer kind's rotary tables (a global layer's rotate nothing)
    /// the norms' factors: 1 + w of the release's centered BF16 weights, in fp32 (on a split attn_norm sits on the card
    /// of the layer before, whose ffn_end applies it)
    const float *attn_norm = nullptr, *post_attn = nullptr, *ffn_norm = nullptr, *post_ffw = nullptr;
    Mat qgkv, o, gate, up, down;          ///< qgkv: rows q [n_head hd], gate [n_head hd], k [n_kv hd], v [n_kv hd]
    StqMat stq_qgkv, stq_o, stq_gate, stq_up, stq_down;   ///< non-null blob when that projection is STQ_PAIR1
    /// the release's static activation scales of the MLP (device fp32 scalars), for the prompt path's W4A4 MLP: gate's
    /// (the release gives up the same one) and down's
    const float *in_gate_up = nullptr, *in_down = nullptr;
    /// [tensor] the other rank's columns of o and down (the prompt path adds the other rank's half of a row's sum here)
    Mat o_x, down_x;
};

inline StqDenseMat dense_of(const StqMat& m) { return {m.trellis(), m.suh(), m.svh(), m.rows, m.K, m.rate_n}; }

/// The dry run of a start (memory_plan.hpp), from the pack's tensor table.
void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p);

class PromptPath;
struct DraftWeights;

class MuseGlimmerModel final : public model::LoadedModel, public model::SplitHooks {
public:
    MuseGlimmerModel();
    ~MuseGlimmerModel() override;
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }
    std::string gpu_report(int card) const override {
        if (card < 0) return std::string();
        if (tp_) return card == 0 ? "rank 0: half of every layer, head rows 0-" + std::to_string(tp_v0_ - 1) + (has_drafter() ? ", the drafter's taps and head" : "")
                                  : "rank 1: half of every layer, head rows " + std::to_string(tp_v0_) + "-" + (has_drafter() ? ", the drafter's layers" : "");
        return split_report((size_t) card);
    }

    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }
    const LayerWeights& layer(int l) const { return layers_[(size_t) l]; }
    const Mat& embedding() const { return embd_; }            ///< NVFP4 [vocab_rows][n_embd] ([tensor] rows 0: packed, embed_rows)
    const Mat& head() const { return head_; }                 ///< NVFP4 [vocab_rows][n_embd]
    const float* output_norm() const { return output_norm_; }
    /// [tensor] gpu-mode tensor over two cards (tensor_load.cpp): rank r's layer shard (its query heads [r n_head/2, ..),
    /// its key/value head, its half of the MLP), the embedding (one copy in page-locked RAM both read), its rows of the head and its norms. Rank 0 is the main
    /// card's (layer(l) etc.).
    bool tensor() const { return tp_; }
    const LayerWeights& layer(int l, int rank) const { return rank ? layers1_[(size_t) l] : layers_[(size_t) l]; }
    const Mat& embedding(int rank) const { return rank ? embd1_ : embd_; }
    const Mat& head(int rank) const { return rank ? head1_ : head_; }
    /// The head the drafter scores its drafts with: whole on the main card (under tensor without P2P a copy beside rank 0's
    /// rows; with P2P the two ranks' rows, batch_draft.cpp).
    const Mat& draft_head() const { return tp_ && head_full_.w ? head_full_ : head_; }
    const float* output_norm(int rank) const { return rank ? output_norm1_ : output_norm_; }
    /// [tensor] The vocabulary's rows rank 0's head holds (whole 128-row tiles); rank 1 holds the rest.
    int64_t head_split() const { return tp_v0_; }
    /// The geometry a rank's forward runs: under tensor its query and key/value heads halved, else the pack's.
    const Geometry& rank_geo() const { return tp_ ? tp_geo_ : pack_.geo; }
    /// The cards that hold a pool: a split's cards, the two ranks of tensor, else one.
    int pool_cards() const { return tp_ ? 2 : cut_.cards(); }
    KvType kv_type() const { return kv_; }
    /// The format layer `l`'s cells take (kernels.hpp layer_kv: --kv nvfp4 keeps the window layers fp16).
    KvType layer_kv_type(int l) const { return layer_kv(kv_, pack_.geo.swa[(size_t) l]); }
    int device() const { return device_; }
    int sessions() const { return flags_.sessions > 0 ? flags_.sessions : 1; }
    const model::LoadRequest& flags() const { return flags_; }
    /// The pack holds a drafter (its dflash.* tensors) and it is loaded (drafter.hpp; --spec 2 or more).
    bool has_drafter() const { return draft_ != nullptr; }
    const DraftWeights& drafter() const { return *draft_; }
    /// What the sessions share (session_internal.hpp's Shared): made by the first, gone with the last.
    std::weak_ptr<void>& shared() { return shared_; }
    /// Each layer's projection bytes on the card (the server's weight map).
    const std::vector<uint64_t>& layer_bytes() const { return layer_bytes_; }
    uint64_t weight_bytes() const { return weight_bytes_; }   ///< the card's weight bytes (the load log's figure)
    int verify_rows() const { return museglimmer::verify_rows(pack_, flags_, cut_.split()); }
    int window_rows() const { return std::max(verify_rows(), museglimmer::window_rows(sessions())); }
    /// [split] Where the layers run (split.hpp): one card unless gpu-mode split.
    const CardCut& cut() const { return cut_; }
    int card_of(int l) const { return cut_.card_of(l); }
    int device_of(int card) const { return cut_.device_of(card); }
    /// Card `card`'s KV pool: the cells of its layers (and on the main card the sessions' fixed regions).
    core::SharedKvPool& kv_pool(int card = 0) { return *pools_[(size_t) card]; }
    const core::SharedKvPool& kv_pool(int card = 0) const { return *pools_[(size_t) card]; }
    /// New pool pages of card `card` are cleared here (the greatest priority).
    cudaStream_t clear_stream(int card = 0) const { return clear_streams_[(size_t) card]; }
    /// What a running session takes from the pool at least (set by each session made).
    void set_least(uint64_t bytes) { least_ = bytes; }
    /// [vision] The image encoder (staged with --vision, else empty) and the card's spare its region's room is lent beside.
    vision::ImageEncoder& encoder() const { return vis_; }
    uint64_t card_spare() const { return card_spare_; }
    /// The global layers' bytes of one position (on card `card`; -1: every card).
    uint64_t position_bytes(int card = -1) const;
    /// [ablation] BASALT_GLIMMER_ABLATE=FILE (tools/museglimmer/ablation.py writes it): a unit direction projected out at
    /// layer l, kind 0 of the residual after the layer, 1 of the attention's output and 2 of the MLP's (each before its
    /// post norm), on card `card`; null where the file names none.
    const float* ablate(int kind, int l, int card) const {
        return abl_dev_.empty() ? nullptr : abl_dev_[(size_t) card][(size_t) (kind * geo().n_layers + l)];
    }
    float ablate_scale(int kind, int l) const { return abl_s_[(size_t) (kind * geo().n_layers + l)]; }

private:
    float* norm(const std::string& name, bool centered, std::string& err);
    bool mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m, std::string& err);
    bool proj_mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& nv, StqMat& stq, std::string& err);
    float* small_f32(const std::string& name, core::LoadPlan& reads, int file, std::string& err);
    // drafter_load.cpp
    bool load_drafter(core::LoadPlan& reads, int file, std::string& err);
    float* f32_of_bf16(const std::string& name, int64_t n, std::string& err);
    const uint16_t* bf16_as_stored(const std::string& name, int64_t rows, int64_t cols, core::LoadPlan& reads, int file, std::string& err);
    void* device_buf(uint64_t bytes);
    uint64_t pool_room(int card = 0) const;   ///< the device memory card `card`'s pool may take now
    // [split] split.cpp: the hooks (model/split_hooks.hpp), each card's fit at the context and its pool's budget
    model::SplitSpec split_spec(const model::GpuCards& c) const override;
    bool split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err) override;
    std::string split_part(size_t card) const override;
    model::Result split_fit(int64_t want, uint64_t vision_extra, uint64_t vision_modules);
    model::Result split_pools();
    // [tensor] tensor_load.cpp
    bool tp_load(core::LoadPlan& reads, int file, std::string& err);
    bool tp_host_embedding(core::LoadPlan& reads, int file, std::string& err);
    bool load_ablation(std::string& err);
    bool tp_mat_rows(const std::string& name, int64_t full_rows, int64_t K, const std::vector<std::pair<int64_t, int64_t>>& blocks,
                     core::LoadPlan& reads, int file, Mat& m, std::string& err);
    bool tp_mat_cols(const std::string& name, int64_t rows, int64_t K, Mat& m0, Mat& m1, Mat* x0, Mat* x1, core::LoadPlan& reads, int file,
                     std::string& err);
    model::Result tp_fit(int64_t want, uint64_t vision_extra);
    bool stage_vision(std::string& err);
    bool tp_ = false;
    Geometry tp_geo_;
    std::vector<LayerWeights> layers1_;
    Mat embd1_, head1_, head_full_;
    void* embd_host_ = nullptr;              ///< [tensor] the embedding's page-locked copy
    float* output_norm1_ = nullptr;
    int64_t tp_v0_ = 0;
    uint64_t tp_bytes_[2] = {0, 0};
    std::vector<float> abl_s_;                     // [ablation] [kind][layer] scale (0: none)
    std::vector<std::vector<float*>> abl_dev_;     // [card][kind][layer]
    std::vector<uint64_t> split_free_;      ///< each card's free bytes before the load
    int64_t split_want_ = 0;
    uint64_t split_vision_ = 0;

    Pack pack_;
    model::ModelDesc desc_;
    model::LoadRequest flags_;
    std::vector<LayerWeights> layers_;
    std::vector<std::pair<int, void*>> dev_; ///< every device allocation and its device, freed with the model
    int load_dev_ = 0;                       ///< the device mat()/norm()/device_buf() allocate on (the layer's card)
    Mat embd_, head_;
    std::unique_ptr<DraftWeights> draft_;
    float* output_norm_ = nullptr;
    std::vector<RopeTab> rope_swa_;          ///< per card
    RopeTab rope_full_;
    uint64_t weight_bytes_ = 0;
    std::vector<uint64_t> layer_bytes_;
    KvType kv_ = KvType::F16;
    int device_ = 0, fd_ = -1;
    int64_t ctx_ = kDefaultContext;
    std::weak_ptr<void> shared_;
    int64_t kv_floor_ = 0;
    CardCut cut_;
    std::vector<std::unique_ptr<core::SharedKvPool>> pools_;   // per card
    std::vector<cudaStream_t> clear_streams_;                  // per card
    std::vector<uint64_t> pool_spares_;                        // per card: what its pool leaves free
    uint64_t least_ = 0;
    std::vector<uint64_t> floor_extras_;     ///< per card: what the KV floor adds beside one conversation
    core::KvFloorShape floor_shape_;
    std::vector<core::KvFloorShape> floor_shapes_;   ///< per card: its cells' share of a conversation
    mutable vision::ImageEncoder vis_;       ///< [vision]
    uint64_t card_spare_ = 0;
};

/// [vision] The device bytes a request's pictures take beyond the prompt path's buffers they borrow (0 without --vision or
/// with a pack without the tower).
uint64_t vision_room(const Pack& pack, bool vision, bool drafter, int64_t stage_cells = 0);

/// A session over `model`; null with `err` set.
std::unique_ptr<model::ModelSession> make_session(MuseGlimmerModel& model, std::string& err);

/// What a session keeps beside the pool on the main card (the sampling buffers and staging).
constexpr uint64_t kSessionOwn = 16ull << 20;
/// The device bytes a running slot's window graphs take, counted in the pool beside its pages.
constexpr uint64_t kSessionGraphs = 48ull << 20;
/// The device bytes every session shares once on the card: the forward's scratch and the prompt path's.
uint64_t shared_bytes(const Geometry& g, int64_t context, KvType kv, int sessions, bool drafter, bool has_stq = false, int rows = kRows);
/// A window layer's ring: the window and a chunk, rounded up to whole tiles of the prompt attention's keys (32 and 48), so
/// a tile's cells never wrap.
inline int64_t ring_cells(const Geometry& g) { return ((int64_t) g.window + kChunk + 95) / 96 * 96; }
/// A session's per-position caches as it lays them side by side (core::PooledKv::add_cells), each one's bytes a position:
/// the global layers' K and V in `full` (over the context), the window layers' in `ring` (over `ring_cap` positions,
/// ring_cells). Layers [l0, l1) (l1 -1: to the last), the cells a card of a split holds.
void pool_cells(const Geometry& g, KvType kv, std::vector<uint64_t>& full, std::vector<uint64_t>& ring, int64_t& ring_cap,
                int l0 = 0, int l1 = -1);
/// The device bytes the start's attach allocates for `sessions` slots beside the pool: the forward's scratch and the
/// prompt path's buffers the first session makes, and every session's own buffers.
uint64_t attach_bytes(const Pack& pack, int64_t context, KvType kv, int sessions, bool drafter, int rows = kRows);
/// A session's fixed region of the pool, mapped while it holds a conversation: its logits and the head's padded rows, then
/// with the drafter (`drafter`) its rings (pool_draft_rings).
uint64_t pool_fixed_bytes(const Geometry& g, bool drafter, int rows = kRows);
/// Its parts: the logits' bytes, where the rings start, and the rings' ([tensor] a fixed region of rank 1's pool).
uint64_t logits_bytes(const Geometry& g, int rows);
uint64_t draft_rings_bytes(const Geometry& g);
/// The drafter's rings at `at`: layer l's keys at [2 l], values at [2 l + 1].
void pool_draft_rings(const Geometry& g, uint8_t* at, std::vector<uint16_t*>& dk, std::vector<uint16_t*>& dv);
/// The KV floor (--kv-pool full|N, core::KvFloorShape) from the pack and the flags alone.
/// Layers [l0, l1) only, and the fixed region only on the `main` card: a card of a split. `fixed` (>= 0): its bytes instead.
core::KvFloorShape kv_floor_shape(const Pack& pack, KvType kv, int64_t context, int sessions, bool drafter, int rows, uint64_t gran,
                                  int l0 = 0, int l1 = -1, bool main = true, int64_t fixed = -1);
/// [split] A later card's device bytes beside its layers and pool: its forward scratch (no head) and its prompt path's
/// buffers (session.cpp).
uint64_t later_card_bytes(const Geometry& g, int sessions, bool drafter, bool has_stq = false);
/// [tensor] A rank's device bytes beside its weights and pool: its forward scratch (`rows` rows) with the head's rows and its
/// part of the drafter's, on rank 0 the prompt path's buffers and the session's own too (session.cpp).
uint64_t tensor_card_bytes(const Pack& pack, const Geometry& rank_geo, int rank, int rows, bool drafter);
/// [tensor] A rank's prompt chunk buffers (tensor_prompt.cpp; with a drafter: rank 0 every row's residual for its taps, rank 1
/// the context rows it commits to the rings).
uint64_t tensor_prompt_bytes(const Pack& pack, const Geometry& rank_geo, int rank, bool drafter);
/// [tensor] The ranks write into each other's memory (P2P both ways; BASALT_TP_LINK=host: the mapped-host path instead).
bool tensor_p2p(int dev0, int dev1);
/// [tensor] The exchange's device bytes on a rank (the receive slots and flags; on rank 0 rank 1's logits).
uint64_t tensor_link_bytes(const Geometry& g, int rank, int rows);
/// The drafter's weights on the main card when it runs: its BF16 vectors as fp32, the rest as stored (model.cpp).
uint64_t drafter_card_bytes(const Pack& pack);
/// The split-K workspace of the decode window's products (floats of partial sums, tickets).
void window_workspace(const Geometry& g, size_t& partial, size_t& tickets);

}  // namespace basalt::models::museglimmer
