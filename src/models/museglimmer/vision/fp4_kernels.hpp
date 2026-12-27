// src/models/museglimmer/vision/fp4_kernels.hpp - the kernels of the vision tower's W4A4 layers (fp4_tower.hpp).
//
// Every matrix product runs on the FP4 block-scaled tensor cores: weights in NVFP4_PLANES (kernels/nvfp4_planes.hpp),
// activations as fp4_dense.hpp lays them out (codes [tokens][K / 2], then UE4M3 scales in tiles of 256 tokens x 256 values),
// its rounding. A product applies its own epilogue (the bias, then the GELU and the rounding for the next product, the
// residual sum or the rotary turn), so no fp32 rows lie between two kernels.
// Rows are in window order. q, k, v are fp16 head-major [heads][n][kHeadStride], a head's kHead values and then padding; q's and
// k's values of a rotary pair (p, p + 48) lie side by side at 2p, 2p + 1.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::models::museglimmer::vision {

constexpr int kHead = 96, kHeadStride = 104;   // the stride keeps the eight rows an ldmatrix reads in different banks
constexpr int kAttnQueries = 128;              // the most queries of an attention block

/// An activation: `rows` rows of `cols` values.
struct Fp4Rows {
    uint8_t* codes;
    uint8_t* scales;
    float* gs;    ///< each row's scale, or null: `g` for every row
    float g;
    int rows, cols;
};
/// Bytes of the scales of `rows` rows.
size_t fp4_scale_bytes(int rows, int cols);

/// Rows of x (fp32 [rows][cols]), LayerNormed when w is given (fp32 w, b), rounded to FP4 with each row's largest value as its scale.
void launch_fp4_rows(const float* x, const float* w, const float* b, float eps, const Fp4Rows& to, cudaStream_t s);

/// A product's matrix [rows][K] (the activation's cols), its scale and its bias [rows]. `row0`: the first row computed.
struct Fp4Matrix {
    const uint8_t* planes;
    const float* bias;
    float scale;
    int rows, row0;
};
/// x[t][r] += product + bias.
void launch_fp4_residual(const Fp4Matrix& m, const Fp4Rows& a, float* x, cudaStream_t s);
/// gelu(product + bias) rounded to FP4 with the one scale to.g; larger values than 2688 to.g saturate.
void launch_fp4_gelu(const Fp4Matrix& m, const Fp4Rows& a, const Fp4Rows& to, cudaStream_t s);
/// q, k and v of rows first .. first + a.rows of n: product + bias, q and k turned by their patch's rotary angles: pair p by
/// turn[place[row].x][p] (p < 24, the column) or turn[place[row].y][p - 24] (the row), (cos, sin). The matrix's q and k rows are
/// in the pairs' order, 3 x heads x 96 in all; row0 = heads x 96 leaves q out.
void launch_fp4_qkv(const Fp4Matrix& m, const Fp4Rows& a, const float2* turn, const short2* place, int heads, int n, int first,
                    uint16_t* q, uint16_t* k, uint16_t* v, cudaStream_t s);

/// One entry of the attention's work: queries [q0, q1) (at most kAttnQueries) over keys [k0, k1).
struct AttnSpan {
    int q0, q1, k0, k1;
};
/// Attention of `count` spans for every head, scale 96^-1/2; out fp32 [rows][heads * 96], its row 0 the query `out0`.
void launch_attention_spans(const uint16_t* q, const uint16_t* k, const uint16_t* v, const AttnSpan* spans, int count, int n,
                            int heads, float* out, int out0, cudaStream_t s);

}  // namespace basalt::models::museglimmer::vision
