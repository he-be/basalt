// include/basalt/models/museglimmer/tp.hpp - two-card tensor parallelism for Muse Glimmer (gpu-mode tensor): the exchange
// between the two ranks inside a window's graphs.
//
// An all-reduce sums each rank's partial rows (the output projection's, the down projection's) in place on both ranks: each
// rank writes its partial, rounded to the transport (bf16, or fp32 exact), into the other rank's receive buffer, raises the
// other rank's flag, waits for its own, and adds the two transported partials. Both ranks add the same two values, so the
// residual stays the same bits on both cards. A block of the kernel owns a slice of the rows and its own flag, so the
// blocks need no barrier between them; the flags carry an epoch each rank counts in its own memory (the two ranks run the
// same calls in the same order), so the kernel replays from a CUDA graph.
//
// The receive buffers and flags sit either in the receiving card's memory (written by the peer over P2P) or in
// page-locked host memory mapped on both cards: the same kernel either way.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::models::museglimmer::tp {

constexpr int kMaxBlocks = 128;   ///< an all-reduce's blocks (each its own flag)
constexpr int kChannels = 8;      ///< point-to-point signals beside the all-reduce's flags
constexpr int kSlots = 4;         ///< receive slots by epoch (a peer may be one call ahead)

/// One rank's view of the link. Every pointer is valid on this rank's device.
struct Link {
    int rank = 0;
    bool fp32 = false;                 ///< transport fp32 (exact) instead of bf16
    int64_t max_elems = 0;             ///< a slot's floats
    void* recv = nullptr;              ///< this rank's receive slots [kSlots][max_elems] (written by the peer)
    void* peer_recv = nullptr;         ///< the peer's receive slots
    uint64_t* flags = nullptr;         ///< this rank's flags [kMaxBlocks + kChannels] (written by the peer)
    uint64_t* peer_flags = nullptr;    ///< the peer's
    uint64_t* epochs = nullptr;        ///< this rank's counters [kMaxBlocks + kChannels] (device memory)
    uint32_t* error = nullptr;         ///< mapped host: set when a wait timed out
};

/// buf [n] (fp32, device) = rank 0's partial + rank 1's partial, both rounded to the transport. n a multiple of 8, at
/// most max_elems.
void allreduce(float* buf, int64_t n, const Link& l, void* stream);
/// y[i] += b[i] (bf16 widened), n floats: a prompt chunk's partial sums of this rank's rows from the peer.
void add_bf16(float* y, const uint16_t* b, int64_t n, void* stream);
/// out[r] = the largest |x[r][c]| of each of `rows` rows of `cols` floats (`ld` apart).
void row_amax(const float* x, int64_t rows, int64_t cols, int64_t ld, float* out, void* stream);
/// a[i] = max(a[i], b[i]), n floats.
void max_into(float* a, const float* b, int64_t n, void* stream);
/// [ablation] y[r] -= s (y[r] . v) v for `rows` rows of `width` floats (v unit, fp32 on this card).
void project_rows(float* y, int rows, int width, const float* v, float s, void* stream);
/// [ablation] The residual x[r] -= s (x[r] . v) v, then its RMS norm times `next_w` into `act` (bf16) and/or `xn` (fp32), as
/// ffn_end writes the next layer's input after it.
void project_norm_rows(float* x, int rows, int width, const float* v, float s, const float* next_w, float eps, void* act, float* xn,
                       void* stream);
/// Raise the peer's channel `ch` (after everything before it on the stream).
void signal(const Link& l, int ch, void* stream);
/// Wait for this rank's channel `ch` (the peer's matching signal).
void wait(const Link& l, int ch, void* stream);

}  // namespace basalt::models::museglimmer::tp
