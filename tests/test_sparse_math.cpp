#include "sparse_math.hpp"
#include "wavelet.hpp"
#include "stable_test_util.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

namespace st = fbwp::stable;
namespace ft = fbwp::test;
using ScalarType = torch::headeronly::ScalarType;

static constexpr double TOL = 1e-10;

// filter [1,2,3,4], input_length=8 → dense 8x8 with filter coefficients at
// expected positions (sameshift, start_row=1).
static void test_conv_matrix_structure() {
    auto filter = ft::tensor1d({1.0, 2.0, 3.0, 4.0}, ScalarType::Double);
    auto dense = st::to_dense(construct_conv_matrix(filter, 8));

    assert(dense.size(0) == 8);
    assert(dense.size(1) == 8);

    // Expected dense matrix (sameshift with filter_length=4, start_row=1).
    auto expected = ft::tensor2d(8, 8, {
        2, 1, 0, 0, 0, 0, 0, 0,
        3, 2, 1, 0, 0, 0, 0, 0,
        4, 3, 2, 1, 0, 0, 0, 0,
        0, 4, 3, 2, 1, 0, 0, 0,
        0, 0, 4, 3, 2, 1, 0, 0,
        0, 0, 0, 4, 3, 2, 1, 0,
        0, 0, 0, 0, 4, 3, 2, 1,
        0, 0, 0, 0, 0, 4, 3, 2,
    }, ScalarType::Double);

    auto diff = ft::max_abs_diff(dense, expected);
    if (diff > TOL) {
        std::cerr << "conv matrix structure max diff = " << diff << std::endl;
        assert(false);
    }
    std::cout << "  test_conv_matrix_structure passed." << std::endl;
}

// Output is always (input_length x input_length) for various filter/input sizes.
static void test_conv_matrix_square() {
    int64_t const filter_lengths[] = {2, 3, 4, 6, 8};
    int64_t const input_lengths[] = {4, 8, 16, 32};

    uint64_t seed = 1;
    for (auto fl : filter_lengths) {
        auto filter = ft::make_signal({fl}, seed++);  // values irrelevant here
        for (auto il : input_lengths) {
            auto sparse = construct_conv_matrix(filter, il);
            assert(sparse.size(0) == il);
            assert(sparse.size(1) == il);
        }
    }
    std::cout << "  test_conv_matrix_square passed." << std::endl;
}

// Strided version with stride=2 selects rows 1, 3, 5, ... of the full matrix.
static void test_strided_conv_matrix_selects_odd_rows() {
    auto filter = ft::tensor1d({1.0, 2.0, 3.0, 4.0}, ScalarType::Double);
    int64_t const n = 8;

    auto full = st::to_dense(construct_conv_matrix(filter, n));
    auto strided = st::to_dense(construct_strided_conv_matrix(filter, n, 2));

    assert(strided.size(0) == n / 2);  // 4 rows
    assert(strided.size(1) == n);

    // Rows 1, 3, 5, 7 of the full matrix should equal the strided rows.
    auto odd_rows = st::tensor(std::vector<int64_t>{1, 3, 5, 7}, ft::cpu());
    auto selected = st::index_select(full, 0, odd_rows);

    auto diff = ft::max_abs_diff(strided, selected);
    if (diff > TOL) {
        std::cerr << "strided rows != odd rows of full, max diff = " << diff << std::endl;
        assert(false);
    }
    std::cout << "  test_strided_conv_matrix_selects_odd_rows passed." << std::endl;
}

// Haar analysis matrix (dec_lo and dec_hi stacked, stride=2) is orthogonal: A @ A^T = I.
static void test_strided_haar_orthogonality() {
    auto const w = make_wavelet("haar");
    int64_t const n = 8;

    auto lo = ft::tensor1d(w.dec_lo, ScalarType::Double);
    auto hi = ft::tensor1d(w.dec_hi, ScalarType::Double);

    auto a_lo = st::to_dense(construct_strided_conv_matrix(lo, n, 2));
    auto a_hi = st::to_dense(construct_strided_conv_matrix(hi, n, 2));

    // Stack vertically: A is (n, n)
    auto a = st::cat({a_lo, a_hi}, /*dim=*/0);
    assert(a.size(0) == n);
    assert(a.size(1) == n);

    auto aat = st::mm(a, st::transpose(a, 0, 1));
    auto eye = ft::eye(n, ScalarType::Double);
    auto diff = ft::max_abs_diff(aat, eye);

    if (diff > TOL) {
        std::cerr << "A @ A^T not identity, max diff = " << diff << std::endl;
        assert(false);
    }
    std::cout << "  test_strided_haar_orthogonality passed." << std::endl;
}

int main() {
    test_conv_matrix_structure();
    test_conv_matrix_square();
    test_strided_conv_matrix_selects_odd_rows();
    test_strided_haar_orthogonality();

    std::cout << "All sparse_math tests passed." << std::endl;
    return 0;
}
