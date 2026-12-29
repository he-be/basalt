// src/models/museglimmer/vision/fp4_tower.hpp - the image encoder with every layer product in W4A4, its weights kept on one card
// or on two (ImageEncoder::keep_fp4).
//
// Two cards split a picture's patches, not the weights: each holds the whole tower and runs about half of the rows, in window
// order, cut between two rows of 2 x 2 cells. Only the attention looks past the cut. A card sends its layer's rounded rows, the input
// of the q, k, v product (4.5 bits a value), and the other computes the keys and values it needs from them, so a picture's rows
// are the same bits on one card and on two. A full layer needs all the other's rows, a window layer those of the cut window.
#pragma once

#include "models/museglimmer/vision/vision.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace basalt::models::museglimmer::vision {

/// The tower's weights in host memory: the norms, the biases and the patch embedding in fp32, the adapter and projection in bf16,
/// fc1 as NVFP4 planes.
struct TowerWeights {
    const float *patch, *position, *pre_w, *pre_b, *post_w, *post_b;
    const uint16_t *adapter1, *adapter2, *projection;
    struct Layer {
        const float *ln1w, *ln1b, *ln2w, *ln2b, *qkv_b, *out_b, *up_b, *down_b;
        const uint8_t* up;
        float up_scale;
    };
    std::vector<Layer> layers;
};

/// The file of the layers' other matrices: "MGVFP4\0\1", int32 layers, width, ff, 0, then per layer the qkv, out and fc2 NVFP4
/// planes, then fp32 [layers][4]: their tensor scales and the scale fc2's input is rounded with.
class Fp4Tower {
public:
    ~Fp4Tower();
    /// The tower on `devs` (one or two cards that reach each other's memory; the rows come out on the first). Null with `err`
    /// when the file is not the tower's or a card has no room.
    static std::unique_ptr<Fp4Tower> open(const Geometry& g, const TowerWeights& w, const std::string& path, std::span<const int> devs,
                                          std::string& err);
    /// The work buffers for pictures of up to `patches` patches; false with `err` when a card has no room.
    bool room(int patches, std::string& err);
    /// Room on the first card for a picture's rows, inside the work buffers: the next run writes over it.
    float* rows() const;
    /// A picture's rows [cells][text width] (fp32, cells in raster order) at `to` on the first card, there on return.
    bool run(const Rgb& picture, float* to, std::string& err);

private:
    Fp4Tower() = default;
    struct Card;
    struct Plan;
    void load(Card& c, const TowerWeights& w, const std::vector<uint8_t>& file) const;
    void reserve(int patches);
    void encode(const Rgb& picture, float* to);
    Geometry g_;
    std::vector<std::unique_ptr<Card>> cards_;
    uint8_t* host_ = nullptr;   // page-locked: a picture's pixels, then its tables
    int patches_ = 0;           // the work buffers' room
};

}  // namespace basalt::models::museglimmer::vision
