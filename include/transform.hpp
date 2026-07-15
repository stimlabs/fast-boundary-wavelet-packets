#pragma once

#include <array>
#include <vector>

#include "stable_ops.hpp"

#include "orthogonalize.hpp"
#include "wavelet.hpp"

/// Compute the maximum feasible wavelet packet decomposition level.
/// Largest L where: N % 2^L == 0 AND N / 2^(L-1) >= dec_len.
int64_t compute_max_level(int64_t signal_length, int64_t dec_len);

/// Forward 1-D wavelet packet transform.
/// Returns tensor with a new max_level dimension inserted at position `dim`.
/// The analyzed dimension shifts to `dim + 1` (for inputs with ndim > 1).
/// Example: input_signal [batch, N] with dim=-1 → [batch, max_level, N].
torch::stable::Tensor wavelet_packet_forward_1d(
    torch::stable::Tensor const& input_signal,
    Wavelet const& wavelet,
    int64_t dim = -1,
    int64_t max_level = -1,
    OrthMethod orth_method = OrthMethod::qr);

/// Inverse 1-D wavelet packet transform from leaf-level coefficients.
/// leaf_coeffs has the same shape as the analyzed dimension of the input.
torch::stable::Tensor wavelet_packet_inverse_1d(
    torch::stable::Tensor const& leaf_coeffs,
    Wavelet const& wavelet,
    int64_t dim = -1,
    int64_t max_level = -1,
    OrthMethod orth_method = OrthMethod::qr);

/// Forward 2-D wavelet packet transform (separable).
/// Returns tensor with a new max_level dimension inserted before the spatial dims.
/// Example: input [batch, H, W] with dims=(-2,-1) → [batch, max_level, H, W].
torch::stable::Tensor wavelet_packet_forward_2d(
    torch::stable::Tensor const& input_signal,
    Wavelet const& wavelet,
    std::array<int64_t, 2> dims = {-2, -1},
    int64_t max_level = -1,
    OrthMethod orth_method = OrthMethod::qr);

/// Inverse 2-D wavelet packet transform from leaf-level coefficients (separable).
/// leaf_coeffs has the same spatial shape [H, W] as the input.
torch::stable::Tensor wavelet_packet_inverse_2d(
    torch::stable::Tensor const& leaf_coeffs,
    Wavelet const& wavelet,
    std::array<int64_t, 2> dims = {-2, -1},
    int64_t max_level = -1,
    OrthMethod orth_method = OrthMethod::qr);

/// Permutation from natural to frequency (Gray code) subband order.
/// Returns a host-side index vector of length 2^level (permutations are
/// built and consumed on the host; they never need to be tensors).
std::vector<int64_t> natural_to_freq_permutation(int64_t level);
