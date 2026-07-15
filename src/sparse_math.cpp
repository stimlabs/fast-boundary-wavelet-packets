#include "sparse_math.hpp"

namespace st = fbwp::stable;
using st::Tensor;
using ScalarType = st::ScalarType;

Tensor construct_conv_matrix(
    Tensor const& filter,
    int64_t input_length) {

    int64_t const filter_len = filter.size(0);
    int64_t const filter_offset = filter_len % 2;

    // Sameshift centering: the filter is placed so that the center tap aligns
    // with the diagonal. start_row/stop_row define the valid row range after
    // discarding positions that would extend beyond the signal boundaries.
    int64_t const start_row = filter_len / 2 - 1 + filter_offset;
    int64_t const stop_row = start_row + input_length - 1;

    std::vector<int64_t> rows;
    std::vector<int64_t> cols;
    std::vector<int64_t> filter_indices;

    for (int64_t col = 0; col < input_length; ++col) {
        for (int64_t fi = 0; fi < filter_len; ++fi) {
            int64_t const pos = fi + col;
            if (pos >= start_row && pos <= stop_row) {
                rows.push_back(pos - start_row);
                cols.push_back(col);
                filter_indices.push_back(fi);
            }
        }
    }

    auto const device = filter.device();
    auto row_idx = st::tensor(rows, device);
    auto col_idx = st::tensor(cols, device);
    auto indices = st::stack({row_idx, col_idx});

    // Row selection of the filter coefficients (long index -> index_select).
    auto values = st::index_select(filter, 0, st::tensor(filter_indices, device));

    return st::sparse_coo_tensor(indices, values, {input_length, input_length});
}

Tensor construct_strided_conv_matrix(
    Tensor const& filter,
    int64_t input_length,
    int64_t stride) {

    auto conv_matrix = construct_conv_matrix(filter, input_length);

    // Build a selection matrix that picks rows 1, 1+stride, 1+2*stride, ...
    // from the full convolution matrix. This implements the sameshift downsampling:
    // row 1 is the first valid center-aligned output position.
    auto const device = filter.device();
    auto select_rows = st::arange(1, conv_matrix.size(0), stride, ScalarType::Long, device);
    int64_t const n_selected = select_rows.size(0);

    auto sel_indices = st::stack({
        st::arange(0, n_selected, 1, ScalarType::Long, device),
        select_rows});
    auto sel_values = st::ones({n_selected}, filter.scalar_type(), device);

    auto selection_matrix = st::sparse_coo_tensor(
        sel_indices, sel_values, {n_selected, conv_matrix.size(0)});

    return st::mm(selection_matrix, conv_matrix);
}

Tensor sparse_replace_row(
    Tensor const& matrix,
    int64_t row_index,
    Tensor const& row) {

    int64_t const num_rows = matrix.size(0);
    auto const device = matrix.device();
    auto const dtype = matrix.scalar_type();

    // Diagonal removal matrix: identity with 0 at row_index.
    auto diag_idx = st::arange(0, num_rows, 1, ScalarType::Long, device);
    auto diag_vals = st::ones({num_rows}, dtype, device);
    auto slot = st::narrow(diag_vals, 0, row_index, 1);  // diag_vals[row_index] = 0
    st::zero_(slot);
    auto removal = st::sparse_coo_tensor(
        st::stack({diag_idx, diag_idx}), diag_vals, {num_rows, num_rows});

    auto result = st::mm(removal, matrix);

    // Addition matrix: place the new row at row_index.
    auto row_c = st::coalesce(row);
    auto row_indices = st::sparse_indices(row_c);  // [2, nnz] with row dim all 0
    auto shifted_indices = st::stack({
        st::add_scalar(st::select(row_indices, 0, 0), static_cast<double>(row_index)),
        st::select(row_indices, 0, 1)});
    auto addition = st::sparse_coo_tensor(
        shifted_indices, st::sparse_values(row_c), matrix.sizes());

    return st::sparse_add(result, addition);
}

Tensor block_diag_repeat(
    Tensor const& block,
    int64_t count) {

    auto block_c = st::coalesce(block);
    int64_t const block_size = block_c.size(0);
    auto src_indices = st::sparse_indices(block_c);  // [2, nnz]
    auto src_values = st::sparse_values(block_c);    // [nnz]
    int64_t const nnz = src_values.size(0);

    auto const device = block.device();

    // Each copy's indices are offset by i * block_size along both row and col
    // axes. Broadcast the per-copy offsets against the block's indices in one
    // kernel: [2, 1, nnz] + [count, 1] -> [2, count, nnz], then flatten. The
    // arithmetic runs in double (exact for index magnitudes, far below 2^53)
    // because integer tensor adds are blocked on the unpackable Scalar alpha.
    // subtract(a, b) computes a - b, so the offsets are generated negated.
    auto neg_offsets = st::arange(0, -count * block_size, -block_size,
                                  ScalarType::Double, device);  // [0, -bs, -2bs, ...]
    auto src_idx_d = st::unsqueeze(st::to_dtype(src_indices, ScalarType::Double), 1);
    auto all_indices = st::to_dtype(
        st::reshape(st::sub(src_idx_d, st::unsqueeze(neg_offsets, 1)),
                    {2, count * nnz}),
        ScalarType::Long);
    auto all_values = st::repeat(src_values, {count});

    int64_t const total_size = block_size * count;
    return st::sparse_coo_tensor(all_indices, all_values, {total_size, total_size});
}
