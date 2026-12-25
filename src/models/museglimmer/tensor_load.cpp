// src/models/museglimmer/tensor_load.cpp - gpu-mode tensor over two cards: each rank's shard of the pack's weights (no
// rounding: NVFP4 planes cut on whole 128-row tiles and 64-column tile groups) and each card's fit at the context.
//
// Rank r holds of every layer: query heads [r n_head / 2, (r + 1) n_head / 2) and their gates, key/value head r (the stacked
// [q; gate; k; v] projection's rows), the output projection's matching columns, the MLP's gate and up rows [r n_ff / 2, ..)
// and down's matching columns; the norms whole. Both ranks hold the token embedding whole (a window's rows embed on each
// card); the head is cut by its vocabulary rows (rank 0 the first head_split()).
#include "models/museglimmer/model.hpp"

#include "models/museglimmer/prompt.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/kv_floor.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/log.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/program/flag_rules.hpp"

#include <cstdlib>
#include <cstring>

namespace basalt::models::museglimmer {

bool tensor_p2p(int dev0, int dev1) {
    int a = 0, b = 0;
    cudaDeviceCanAccessPeer(&a, dev0, dev1);
    cudaDeviceCanAccessPeer(&b, dev1, dev0);
    const char* via = std::getenv("BASALT_TP_LINK");
    return a && b && !(via && std::strcmp(via, "host") == 0);
}

namespace {
constexpr uint64_t kMiB = 1ull << 20;
constexpr int kTypeNvfp4Planes = 45;
constexpr uint64_t kCardSlack = 256 * kMiB;   // a card's cuBLAS handle and what its first launches load
}  // namespace

// rows [r0, r0 + nr) of each block (multiples of 128), stacked in order, on load_dev_
bool MuseGlimmerModel::tp_mat_rows(const std::string& name, int64_t full_rows, int64_t K,
                                   const std::vector<std::pair<int64_t, int64_t>>& blocks, core::LoadPlan& reads, int file, Mat& m,
                                   std::string& err) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    const TensorRef* t = pack_.find(name + ".weight");
    if (!t || t->type != kTypeNvfp4Planes || t->bytes != (uint64_t) nvfp4p::bytes(full_rows, K)) {
        err = name + ".weight" + (t ? " is not NVFP4_PLANES [" + std::to_string(full_rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    int64_t rows = 0;
    for (const auto& b : blocks) {
        if (b.first % 128 || b.second % 128) {
            err = name + ": a tensor cut off the 128-row tiles";
            return false;
        }
        rows += b.second;
    }
    const uint64_t bytes = nvfp4p::bytes(rows, K);
    void* p = device_buf(bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    const uint64_t row_b = (uint64_t) K / 2, tile_b = (uint64_t) (K / 64) * 512;
    const uint64_t src_sc = nvfp4p::scale_offset(full_rows, K), dst_sc = nvfp4p::scale_offset(rows, K);
    uint64_t c_at = 0, s_at = 0;
    for (const auto& [r0, nr] : blocks) {
        core::LoadItem it;
        it.file = file;
        it.device = load_dev_;
        it.off = t->offset + (uint64_t) r0 * row_b;
        it.bytes = (uint64_t) nr * row_b;
        it.dev = static_cast<uint8_t*>(p) + c_at;
        reads.add(it);
        it.off = t->offset + src_sc + (uint64_t) (r0 / 128) * tile_b;
        it.bytes = (uint64_t) (nr / 128) * tile_b;
        it.dev = static_cast<uint8_t*>(p) + dst_sc + s_at;
        reads.add(it);
        c_at += (uint64_t) nr * row_b;
        s_at += (uint64_t) (nr / 128) * tile_b;
    }
    m.w = static_cast<uint8_t*>(p);
    m.rows = rows;
    m.K = K;
    weight_bytes_ += bytes;
    m.scale = small_f32(name + ".scale", reads, file, err);
    return m.scale != nullptr;
}

// columns [0, K / 2) to rank 0, [K / 2, K) to rank 1 (K / 2 a multiple of 64: whole scale tiles), cut on the host
bool MuseGlimmerModel::tp_mat_cols(const std::string& name, int64_t rows, int64_t K, Mat& m0, Mat& m1, Mat* x0, Mat* x1,
                                   core::LoadPlan& reads, int file, std::string& err) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    const TensorRef* t = pack_.find(name + ".weight");
    const int64_t KH = K / 2;
    if (!t || t->type != kTypeNvfp4Planes || t->bytes != (uint64_t) nvfp4p::bytes(rows, K) || KH % 64 || !nvfp4p::fits(rows, KH)) {
        err = name + ".weight" + (t ? " is not NVFP4_PLANES [" + std::to_string(rows) + "][" + std::to_string(K) + "] cut in halves of 64" : " is missing");
        return false;
    }
    std::vector<uint8_t> src(t->bytes), d[2];
    if (!platform::pread_all(fd_, src.data(), t->bytes, t->offset)) {
        err = "cannot read " + name;
        return false;
    }
    const size_t half = nvfp4p::bytes(rows, KH), row_full = (size_t) K / 2, row_half = (size_t) KH / 2;
    const size_t tiles_full = (size_t) (K / 64) * 512, tiles_half = (size_t) (KH / 64) * 512;
    const uint8_t* sc = src.data() + nvfp4p::scale_offset(rows, K);
    for (int r = 0; r < 2; ++r) {
        d[r].resize(half);
        for (int64_t i = 0; i < rows; ++i) std::memcpy(d[r].data() + (size_t) i * row_half, src.data() + (size_t) i * row_full + r * row_half, row_half);
        uint8_t* ds = d[r].data() + nvfp4p::scale_offset(rows, KH);
        for (int64_t rb = 0; rb < rows / 128; ++rb) std::memcpy(ds + (size_t) rb * tiles_half, sc + (size_t) rb * tiles_full + r * tiles_half, tiles_half);
    }
    Mat* out[2] = {&m0, &m1};
    Mat* other[2] = {x0, x1};
    for (int r = 0; r < 2; ++r) {
        load_dev_ = device_of(r);
        for (int k = 0; k < (other[r] ? 2 : 1); ++k) {   // its own half, then the other rank's (the prompt path's)
            Mat& m = k ? *other[r] : *out[r];
            void* p = device_buf(half);
            if (!p || core::device_copy(p, d[k ? 1 - r : r].data(), half, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "out of device memory loading " + name;
                return false;
            }
            m.w = static_cast<uint8_t*>(p);
            m.rows = rows;
            m.K = KH;
            weight_bytes_ += half;
            tp_bytes_[r] += half;
            if (!(m.scale = small_f32(name + ".scale", reads, file, err))) return false;
        }
    }
    return true;
}

// The embedding once in page-locked RAM, its rows packed (embed_rows), read by both ranks' embed kernels in place: a row is
// 3.7 KB, so a window reads some 60 KB of it and the cards keep its 722 MiB each for the cells.
bool MuseGlimmerModel::tp_host_embedding(core::LoadPlan& reads, int file, std::string& err) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    const int64_t E = pack_.geo.n_embd, Vr = pack_.geo.vocab_rows();
    const TensorRef* t = pack_.find("token_embd.weight");
    if (!t || t->type != kTypeNvfp4Planes || t->bytes != (uint64_t) nvfp4p::bytes(Vr, E) || !nvfp4p::fits(Vr, E)) {
        err = t ? "token_embd.weight is not NVFP4_PLANES of the vocabulary" : "token_embd.weight is missing";
        return false;
    }
    const size_t row_b = (size_t) embed_row_bytes(E), tile_b = (size_t) (E / 64) * 512;
    if (cudaHostAlloc(&embd_host_, (size_t) Vr * row_b, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        embd_host_ = nullptr;
        err = "out of page-locked memory for the embedding";
        return false;
    }
    // 128 rows (a row of scale tiles) at a time
    std::vector<uint8_t> codes((size_t) E / 2 * 128), scales(tile_b);
    for (int64_t r0 = 0; r0 < Vr; r0 += 128) {
        if (!platform::pread_all(fd_, codes.data(), codes.size(), t->offset + (uint64_t) r0 * E / 2) ||
            !platform::pread_all(fd_, scales.data(), tile_b, t->offset + nvfp4p::scale_offset(Vr, E) + (uint64_t) (r0 / 128) * tile_b)) {
            err = "cannot read token_embd.weight";
            return false;
        }
        for (int64_t i = 0; i < 128; ++i) {
            uint8_t* to = static_cast<uint8_t*>(embd_host_) + (size_t) (r0 + i) * row_b;
            std::memcpy(to, codes.data() + (size_t) i * E / 2, (size_t) E / 2);
            for (int64_t c = 0; c < E / 16; ++c) to[E / 2 + c] = scales[(size_t) nvfp4p::scale_index(i, c, E)];
        }
    }
    for (int r = 0; r < 2; ++r) {
        const core::OnDevice on(device_of(r));
        load_dev_ = device_of(r);
        void* d = nullptr;
        if (cudaHostGetDevicePointer(&d, embd_host_, 0) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot map the embedding on CUDA" + std::to_string(device_of(r));
            return false;
        }
        Mat& em = r ? embd1_ : embd_;
        em.w = static_cast<const uint8_t*>(d);
        em.rows = 0;   // packed rows
        em.K = E;
        if (!(em.scale = small_f32("token_embd.scale", reads, file, err))) return false;
    }
    return true;
}

bool MuseGlimmerModel::tp_load(core::LoadPlan& reads, int file, std::string& err) {
    const Geometry& g = pack_.geo;
    if (g.n_head % 2 || g.n_kv % 2 || g.n_ff % 128 || (g.n_ff / 2) % 128) {
        err = "gpu-mode tensor: the heads or the MLP do not halve";
        return false;
    }
    tp_geo_ = g;
    tp_geo_.n_head = g.n_head / 2;
    tp_geo_.n_kv = g.n_kv / 2;
    const int64_t E = g.n_embd, Vr = g.vocab_rows(), qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd;
    const int64_t qh = qd / 2, kh = kd / 2, fh = g.n_ff / 2;
    tp_v0_ = (Vr / 128 + 1) / 2 * 128;
    {
        int tried = 0;
        core::enable_peer_access(2, tried);
    }
    const int64_t want = flags_.max_context > 0 ? flags_.max_context : kDefaultContext;
    std::vector<float> lo(rope_lo_floats(g.hd)), hi(rope_hi_floats(g.hd, want));
    rope_tables(g.hd, g.hd / 2, g.rope_base, want, lo.data(), hi.data());
    rope_swa_.clear();
    layers_.assign((size_t) g.n_layers, LayerWeights{});
    layers1_.assign((size_t) g.n_layers, LayerWeights{});
    layer_bytes_.assign((size_t) g.n_layers, 0);
    if (!tp_host_embedding(reads, file, err)) return false;
    for (int r = 0; r < 2; ++r) {
        load_dev_ = device_of(r);
        const uint64_t at = weight_bytes_;
        Mat& hm = r ? head1_ : head_;
        if (!tp_mat_rows("output", Vr, E, {r ? std::pair<int64_t, int64_t>{tp_v0_, Vr - tp_v0_} : std::pair<int64_t, int64_t>{0, tp_v0_}}, reads,
                         file, hm, err))
            return false;
        float*& on = r ? output_norm1_ : output_norm_;
        if (!(on = norm("output_norm.weight", false, err))) return false;
        float* dl = (float*) device_buf(lo.size() * 4);
        float* dh = (float*) device_buf(hi.size() * 4);
        if (!dl || !dh || core::device_copy(dl, lo.data(), lo.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            core::device_copy(dh, hi.data(), hi.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "out of device memory for the rotary tables";
            return false;
        }
        rope_swa_.push_back({dl, dh});
        for (int l = 0; l < g.n_layers; ++l) {
            LayerWeights& w = r ? layers1_[(size_t) l] : layers_[(size_t) l];
            const std::string b = "blk." + std::to_string(l) + ".";
            w.sh = tp_geo_.shape(l);
            w.rope = w.sh.window > 0 ? rope_swa_[(size_t) r] : rope_full_;
            const uint64_t before = weight_bytes_;
            const std::vector<std::pair<int64_t, int64_t>> qgkv = {
                {r * qh, qh}, {qd + r * qh, qh}, {2 * qd + r * kh, kh}, {2 * qd + kd + r * kh, kh}};
            if (!tp_mat_rows(b + "attn_qgkv", 2 * qd + 2 * kd, E, qgkv, reads, file, w.qgkv, err) ||
                !tp_mat_rows(b + "ffn_gate", g.n_ff, E, {{r * fh, fh}}, reads, file, w.gate, err) ||
                !tp_mat_rows(b + "ffn_up", g.n_ff, E, {{r * fh, fh}}, reads, file, w.up, err))
                return false;
            layer_bytes_[(size_t) l] += weight_bytes_ - before;
            if (!(w.attn_norm = norm(b + "attn_norm.weight", true, err)) || !(w.post_attn = norm(b + "post_attention_norm.weight", true, err)) ||
                !(w.ffn_norm = norm(b + "ffn_norm.weight", true, err)) || !(w.post_ffw = norm(b + "post_ffw_norm.weight", true, err)) ||
                !(w.in_gate_up = small_f32(b + "ffn_gate.input_scale", reads, file, err)) ||
                !(w.in_down = small_f32(b + "ffn_down.input_scale", reads, file, err)))
                return false;
        }
        // without P2P the drafter's head runs whole on rank 0 (with it, on both ranks' rows: batch_draft.cpp)
        if (r == 0 && flags_.draft && g.draft.layers > 0 && !tensor_p2p(device_of(0), device_of(1)) &&
            !mat("output", Vr, E, reads, file, head_full_, err))
            return false;
        tp_bytes_[r] += weight_bytes_ - at;
    }
    for (int l = 0; l < g.n_layers; ++l) {   // the column halves, both ranks from one read
        const std::string b = "blk." + std::to_string(l) + ".";
        const uint64_t before = weight_bytes_;
        LayerWeights &w0 = layers_[(size_t) l], &w1 = layers1_[(size_t) l];
        if (!tp_mat_cols(b + "attn_output", E, qd, w0.o, w1.o, &w0.o_x, &w1.o_x, reads, file, err) ||
            !tp_mat_cols(b + "ffn_down", E, g.n_ff, w0.down, w1.down, &w0.down_x, &w1.down_x, reads, file, err))
            return false;
        layer_bytes_[(size_t) l] += weight_bytes_ - before;
    }
    load_dev_ = device_;
    return true;
}

// Each rank's fit at the context once its weights are on: rank 0 the sessions' shared scratch, its own buffers and the
// exchange's, rank 1 its scratch with the head's rows; each one conversation's cells of its heads past its spare.
model::Result MuseGlimmerModel::tp_fit(int64_t want, uint64_t vision_extra) {
    const int n_sess = 1;
    const uint64_t reserve =
        (uint64_t) program::resolve_vram_reserve(flags_.vram_reserve_given, flags_.vram_reserve_mib, models::kMuseglimmerReserve.mib, 0).mib * kMiB;
    const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
    if (flags_.kv_floor != 0 && gran == 0)
        return {model::Status::Error, "museglimmer: --kv-pool " + core::kv_floor_text(flags_.kv_floor) + " needs the driver's virtual memory management"};
    kv_floor_ = flags_.kv_floor;
    card_spare_ = reserve;
    pool_spares_.clear();
    floor_shapes_.clear();
    std::vector<model::KvFloorAt> at;
    for (int r = 0; r < 2; ++r) {
        size_t free_b = 0, total_b = 0;
        {
            const core::OnDevice on(device_of(r));
            core::gpu_mem_info(&free_b, &total_b);
        }
        // rank 1's spare is the asked reserve too when one is given: the context is the same on both
        const uint64_t spare = r == 0 ? reserve + vision_extra : flags_.vram_reserve_given ? std::min(reserve, kSplitMargin) : kSplitMargin;   // [vision] the encoder runs on rank 0
        Pack tp_pack; tp_pack.geo = tp_geo_; tp_pack.has_stq = pack_.has_stq;
        core::KvFloorShape shape = kv_floor_shape(tp_pack, kv_, want, n_sess, has_drafter(), verify_rows(), gran, 0, -1, r == 0,
                                                     r == 0 ? (int64_t) pool_fixed_bytes(pack_.geo, false, verify_rows())
                                                            : has_drafter() ? (int64_t) draft_rings_bytes(pack_.geo) : 0);
        shape.label = "CUDA" + std::to_string(device_of(r));
        const uint64_t own = tensor_card_bytes(pack_, tp_geo_, r, window_rows(), has_drafter()) + kCardSlack + kSessionGraphs +
                             tensor_link_bytes(pack_.geo, r, window_rows()) + tensor_prompt_bytes(pack_, tp_geo_, r, has_drafter()) +
                             (r == 0 ? kSessionOwn : 0);
        const uint64_t need = own + spare + shape.plan.conv(want);
        basalt::log::info("basalt museglimmer", "gpu-mode tensor: %s: %llu of %llu MiB for the context's cells, the scratch and %llu MiB kept free",
                          flags_.gpus.cards[(size_t) r].label.c_str(), (unsigned long long) (need >> 20), (unsigned long long) (free_b >> 20),
                          (unsigned long long) (spare >> 20));
        if (need > free_b)
            return {model::Status::Error,
                    core::refuse_settings("gpu-mode tensor: --max-context " + std::to_string(want) + " needs " + std::to_string(need >> 20) +
                                          " MiB on " + flags_.gpus.cards[(size_t) r].label + ", " + std::to_string(free_b >> 20) +
                                          " MiB available; lower --max-context")};
        at.push_back({shape, free_b - need, UINT64_MAX, 0, shape.plan.conv(want)});
        pool_spares_.push_back(spare);
        floor_shapes_.push_back(shape);
    }
    std::vector<model::KvFloorLaid> laid;
    if (const std::string e = model::plan_kv_floor(flags_.kv_floor, at, laid); !e.empty()) return {model::Status::Error, e};
    floor_extras_.clear();
    for (const model::KvFloorLaid& l : laid) floor_extras_.push_back(l.extra);
    floor_shape_ = floor_shapes_[0];
    ctx_ = want;
    basalt::log::info("basalt museglimmer", "gpu-mode tensor: %.2f GiB of NVFP4 on rank 0 (CUDA%d), %.2f GiB on rank 1 (CUDA%d), cut as the "
                      "release stores them; head rows %lld / %lld; context %lld",
                      (double) tp_bytes_[0] / (double) (1ull << 30), device_of(0), (double) tp_bytes_[1] / (double) (1ull << 30), device_of(1),
                      (long long) tp_v0_, (long long) (pack_.geo.vocab_rows() - tp_v0_), (long long) ctx_);
    return {};
}

}  // namespace basalt::models::museglimmer
