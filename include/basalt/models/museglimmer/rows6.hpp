// include/basalt/models/museglimmer/rows6.hpp - what crosses between two cards in a decision read (session_decide.cpp): the
// MLP's partial sums as 6-bit codes with a BF16 scale per 32 values. The rows lie in pieces of `piece` columns, one after another
// (all rows of the first, then of the next), so that each leaves as soon as the down product (fp4_dense::mlp_flow) has it.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::models::museglimmer {

/// Bytes of `width` packed values of a row (`width` a multiple of 32): the codes, 12 bytes per 16 values, then the scales.
#if defined(__CUDACC__)
__host__ __device__
#endif
constexpr size_t row6_bytes(int width) { return (size_t) width / 16 * 13; }

/// What a sum also leaves: rms_norm(x) * norm of the rows it wrote, rounded as fp4_dense's rms_norm_quantize (`fixed` null) and
/// rms_norm_quantize_static do, as rows row0 .. of an input of act_rows rows (row0 a multiple of 256; the last ones pad its tile).
struct NextInput {
    const float* norm;
    float eps;
    const float* fixed;
    void* act;
    float* gs;
    int64_t act_rows, row0;
};

/// x += rms_norm(y0 + y1, eps) * w over packed rows, y0 card 0's: the same bits on both.
void sum_rows6_add_norm(float* x, const uint8_t* y0, const uint8_t* y1, const float* w, float eps, int rows, int width, int piece, const NextInput* next, void* stream);

/// The same over BF16 rows.
void sum_add_norm(float* x, const uint16_t* y0, const uint16_t* y1, const float* w, float eps, int rows, int width, const NextInput* next, void* stream);

}  // namespace basalt::models::museglimmer
