#include "orthogonalize.hpp"

#include "sparse_math.hpp"

#include <stdexcept>

namespace st = fbwp::stable;
using st::Tensor;
using st::ScalarType;

OrthMethod parse_orth_method(std::string const& name) {
    if (name == "qr") return OrthMethod::qr;
    if (name == "gramschmidt") return OrthMethod::gramschmidt;
    throw std::invalid_argument("Unknown orthogonalization method: " + name);
}

/// Boundary rows are those whose number of non-zeros differs from the standard
/// interior filter length. Interior rows each have exactly filt_len non-zeros;
/// boundary rows near the signal edges have fewer.
Tensor find_boundary_rows(
    Tensor const& matrix,
    int64_t filt_len) {

    auto coalesced = st::coalesce(matrix);
    auto row_indices = st::select(st::sparse_indices(coalesced), 0, 0);
    auto [unique, inverse, counts] = st::unique_consecutive(row_indices,
        /*return_inverse=*/false, /*return_counts=*/true);
    return st::masked_select(unique, st::ne_scalar(counts, static_cast<double>(filt_len)));
}

/// QR orthogonalization strategy:
///   1. Extract the small boundary submatrix (num_boundary x N).
///   2. Compute dense QR on its transpose to get an orthonormal basis for the
///      column space — this is efficient because num_boundary << N.
///   3. Remove the old boundary rows from the matrix (zero them out).
///   4. Insert the new orthonormalized rows from Q^T.
Tensor orth_by_qr(
    Tensor const& matrix,
    Tensor const& boundary_rows) {

    if (boundary_rows.numel() == 0) {
        return matrix;
    }

    int64_t const num_boundary = boundary_rows.numel();
    int64_t const num_rows = matrix.size(0);
    auto const device = matrix.device();
    auto const dtype = matrix.scalar_type();
    auto const boundary_idx = st::to_int64_host(boundary_rows);

    // Step 1: Extract boundary rows via sparse selection matrix [num_boundary, num_rows].
    auto sel_indices = st::stack({
        st::arange(0, num_boundary, 1, ScalarType::Long, device),
        boundary_rows});
    auto selection = st::sparse_coo_tensor(
        sel_indices, st::ones({num_boundary}, dtype, device), {num_boundary, num_rows});

    auto boundary_submatrix = st::mm(selection, matrix);  // sparse [num_boundary, N]

    // Step 2: Dense QR on boundary submatrix — small (num_boundary rows), so dense is fine.
    auto [q, r] = st::linalg_qr(st::transpose(st::to_dense(boundary_submatrix), 0, 1));  // Q: [N, num_boundary]

    // Step 3: Remove old boundary rows via diagonal removal matrix.
    auto diag_idx = st::arange(0, num_rows, 1, ScalarType::Long, device);
    auto diag_vals = st::ones({num_rows}, dtype, device);
    st::index_fill_(diag_vals, 0, boundary_rows, 0.0);
    auto removal = st::sparse_coo_tensor(
        st::stack({diag_idx, diag_idx}), diag_vals, {num_rows, num_rows});

    auto result = st::mm(removal, matrix);

    // Step 4: Insert new orthogonalized rows from Q^T.
    auto q_t = st::transpose(q, 0, 1);  // dense [num_boundary, N]
    for (int64_t pos = 0; pos < num_boundary; ++pos) {
        auto row = st::coalesce(st::to_sparse(st::unsqueeze(st::select(q_t, 0, pos), 0)));
        auto row_indices = st::sparse_indices(row);
        auto shifted_indices = st::stack({
            st::add_scalar(st::select(row_indices, 0, 0),
                           static_cast<double>(boundary_idx[pos])),
            st::select(row_indices, 0, 1)});
        auto addition = st::sparse_coo_tensor(
            shifted_indices, st::sparse_values(row), {num_rows, num_rows});
        result = st::sparse_add(result, addition);
    }

    return st::coalesce(result);
}

/// Classical Gram-Schmidt orthogonalization, fully sparse:
/// For each boundary row, subtract the projections onto all previously
/// orthogonalized boundary rows, then normalize to unit length.
Tensor orth_by_gram_schmidt(
    Tensor const& matrix,
    Tensor const& boundary_rows) {

    if (boundary_rows.numel() == 0) {
        return matrix;
    }

    int64_t const num_rows = matrix.size(0);
    auto const device = matrix.device();
    auto const dtype = matrix.scalar_type();
    auto const boundary_idx = st::to_int64_host(boundary_rows);

    auto result = matrix;
    std::vector<int64_t> processed_rows;

    for (int64_t row_idx : boundary_idx) {
        // Extract current row via sparse selection matrix -> [1, N]
        auto sel_indices = st::stack({
            st::zeros({1}, ScalarType::Long, device),
            st::tensor(std::vector<int64_t>{row_idx}, device)});
        auto selection = st::sparse_coo_tensor(
            sel_indices, st::ones({1}, dtype, device), {1, num_rows});
        auto current_row = st::mm(selection, result);  // sparse [1, N]

        // Collect projections onto all previously processed boundary rows.
        // Inner products stay on the device as 1-element values tensors; the
        // nnz check reads only host-side metadata, so nothing synchronizes.
        std::vector<Tensor> projections;
        for (int64_t processed_row_idx : processed_rows) {
            // Extract the already-orthogonalized row
            auto done_sel_indices = st::stack({
                st::zeros({1}, ScalarType::Long, device),
                st::tensor(std::vector<int64_t>{processed_row_idx}, device)});
            auto done_selection = st::sparse_coo_tensor(
                done_sel_indices, st::ones({1}, dtype, device), {1, num_rows});
            auto done_row = st::mm(done_selection, result);  // sparse [1, N]

            // Inner product: <current_row, done_row> = current_row @ done_row^T
            auto inner_product = st::coalesce(st::mm(current_row, st::transpose(done_row, 0, 1)));
            if (st::sparse_values(inner_product).numel() > 0) {
                projections.push_back(
                    st::sparse_scale(done_row, st::sparse_values(inner_product)));
            }
        }

        // Orthogonalize (subtract the projections, summed with one coalesce)
        // and normalize to unit length with a device-resident norm.
        auto orthogonal = st::coalesce(current_row);
        if (!projections.empty()) {
            auto projection_sum = st::sparse_sum(projections);
            orthogonal = st::coalesce(st::to_sparse(
                st::sub(st::to_dense(current_row), st::to_dense(projection_sum))));
        }
        auto length = st::native_norm(st::sparse_values(orthogonal));  // 0-dim
        auto orthonormal = st::coalesce(st::sparse_coo_tensor(
            st::sparse_indices(orthogonal),
            st::div(st::sparse_values(orthogonal), length),
            orthogonal.sizes()));

        result = sparse_replace_row(result, row_idx, orthonormal);
        processed_rows.push_back(row_idx);
    }

    return result;
}

Tensor orthogonalize(
    Tensor const& matrix,
    int64_t filt_len,
    OrthMethod method) {

    auto boundary = find_boundary_rows(matrix, filt_len);

    if (boundary.numel() == 0) {
        return matrix;
    }

    switch (method) {
        case OrthMethod::qr:
            return orth_by_qr(matrix, boundary);
        case OrthMethod::gramschmidt:
            return orth_by_gram_schmidt(matrix, boundary);
    }
    throw std::logic_error("Invalid OrthMethod");
}
