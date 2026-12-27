// src/models/museglimmer/decide_ext.hpp - an extension of a decision model (Mobius-1's box, ...) on a tensor pair: a LoRA on every
// projection that acts on the extension's question rows alone, and readout rows of its own. The state never sees a question, so
// its cells are the base model's: a read of the state leaves them (Session::decide_state), and the questions run after it as
// rows of their own (Session::decide_blocks), as often as they are asked.
#pragma once

#include "basalt/kernels/adapter.hpp"
#include "models/museglimmer/model.hpp"

#include <memory>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

/// A layer's factors on one card: that card's rows of B for q, gate, k, v and the MLP's gate and up; its columns of A for o and
/// down, whose B is whole.
struct ExtLayer {
    kernels::adapter::Factors q, gate, k, v, o, mlp_gate, up, down;
};

/// The file (tools: mobius box pack): int32 magic, version, rank, layers, n_embd, n_head hd, n_kv hd, n_ff, codes; fp32 scale; then
/// fp32 per layer A [rank][in], B [out][rank] of q, gate, k, v, o, gate, up, down; then the readout [codes][n_embd].
class DecideExtension {
public:
    static constexpr int32_t kMagic = 0x5845424d, kVersion = 1;   // "MBEX"
    ~DecideExtension();
    /// The factors of `path` onto the model's two cards.
    bool load(const MuseGlimmerModel& m, const std::string& path, std::string& err);
    const ExtLayer& layer(int l, int card) const { return layers_[card][(size_t) l]; }
    int rank() const { return rank_; }
    const std::vector<float>& readout() const { return readout_; }   ///< [codes][n_embd], on the host

private:
    int rank_ = 0;
    std::vector<ExtLayer> layers_[2];
    std::vector<float> readout_;
    void* slab_[2] = {};
    int dev_[2] = {};
};

}  // namespace basalt::models::museglimmer
