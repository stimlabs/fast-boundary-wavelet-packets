#pragma once

#include "stable_ops.hpp"

#include <string>

/// Supported orthogonalization methods for boundary wavelet filters.
enum class OrthMethod { qr, gramschmidt };

/// Parse an orthogonalization method from a string.
/// Accepted values: "qr", "gramschmidt".
OrthMethod parse_orth_method(std::string const& name);

/// Row indices where non-zero count != filt_len. Returns 1-D int64 tensor.
torch::stable::Tensor find_boundary_rows(
    torch::stable::Tensor const& matrix,
    int64_t filt_len);

/// Replace boundary rows with QR-orthonormalized versions.
/// Clones the matrix; input is not modified.
torch::stable::Tensor orth_by_qr(
    torch::stable::Tensor const& matrix,
    torch::stable::Tensor const& boundary_rows);

/// Replace boundary rows with Gram-Schmidt-orthonormalized versions.
/// Classical Gram-Schmidt, fully sparse, sequential.
torch::stable::Tensor orth_by_gram_schmidt(
    torch::stable::Tensor const& matrix,
    torch::stable::Tensor const& boundary_rows);

/// Top-level dispatch: find boundary rows, orthogonalize by method.
torch::stable::Tensor orthogonalize(
    torch::stable::Tensor const& matrix,
    int64_t filt_len,
    OrthMethod method = OrthMethod::qr);
