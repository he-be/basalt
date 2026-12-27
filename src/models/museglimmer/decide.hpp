// src/models/museglimmer/decide.hpp - a decision read (Mobius-1, a Muse Glimmer fine-tune): one forward over a state and the
// question blocks after it, no generation. Every block's positions go on from the state's end, as if it alone followed the
// state. A global layer reads the state both ways, and a block's rows read the state and their own block both ways; a window
// layer stays causal, over the state and the row's own block. A block never sees another and the state sees none. The answer
// is a linear readout of the final norm's output at a block's last token, taken by the caller (basalt-decide). A picture's
// rows (Session::decide_pictures) stand in for the state's <|patch|> tokens; they follow the state's rules like any others.
#pragma once

#include "basalt/models/museglimmer/kernels.hpp"

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace basalt::models::museglimmer {

/// What a chunk of such rows needs: row r's keys and values go to cell first + r.
struct DecidePlan {
    std::vector<int32_t> pos;       ///< each row's position
    std::vector<int32_t> runs[2];   ///< the cells it reads (AttnDecide::runs): the global layers', the window layers'
    std::vector<int32_t> cells;     ///< attn_prep's key tables [rows][kTreeSlots]: position to cell
    std::vector<int32_t> last;      ///< each block's last row (of the rows here)
    struct Picture {
        int row, n;                 ///< the rows it stands in for
        const float* from;          ///< and its own [n][n_embd], on the first card
    };
    std::vector<Picture> pictures;
    int first = 0;                  ///< row 0's cell

    /// `alone`: the blocks' rows only, behind a state read before (its cells 0 .. state - 1 hold it).
    DecidePlan(int state, std::span<const int32_t> blocks, int window, bool alone = false) : first(alone ? state : 0) {
        const auto row = [&](int p, int b0, int b1) {   // a row of the state (b1 == 0) or of the block [b0, b1)
            const int r = first + (int) pos.size(), s0 = std::min(state, std::max(0, p - window + 1));
            if (b1 == 0) runs[0].insert(runs[0].end(), {0, state, 0, 0}), runs[1].insert(runs[1].end(), {s0, p + 1, 0, 0});
            else runs[0].insert(runs[0].end(), {0, state, b0, b1}),
                runs[1].insert(runs[1].end(), {s0, state, std::max(b0, b0 + p - state - window + 1), r + 1});
            pos.push_back(p);
            cells.resize(cells.size() + kTreeSlots);
            int32_t* t = cells.data() + cells.size() - kTreeSlots;
            t[0] = p, t[1] = r;
        };
        for (int p = first; p < state; ++p) row(p, 0, 0);
        for (int n : blocks) {
            const int b0 = first + (int) pos.size();
            for (int i = 0; i < n; ++i) row(state + i, b0, b0 + n);
            last.push_back((int) pos.size() - 1);
        }
    }
    int rows() const { return (int) pos.size(); }
};

}  // namespace basalt::models::museglimmer
