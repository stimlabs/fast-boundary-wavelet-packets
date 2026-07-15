#include "matrix_build.hpp"
#include "sparse_math.hpp"
#include "stable_test_util.hpp"

#include <cassert>
#include <cmath>
#include <iostream>

namespace st = fbwp::stable;
namespace ft = fbwp::test;
using ScalarType = torch::headeronly::ScalarType;

static constexpr double TOL = 1e-10;

// Verify A is sparse with shape (length, length) for various input sizes.
static void test_a_shape() {
    auto const w = make_wavelet("haar");

    for (int64_t len : {8, 16, 32}) {
        auto a = construct_a(w, len, ScalarType::Double, ft::cpu());
        assert(ft::is_sparse(a));
        assert(a.size(0) == len);
        assert(a.size(1) == len);
    }
    std::cout << "  test_a_shape passed." << std::endl;
}

// Verify S is sparse with shape (length, length) for various input sizes.
static void test_s_shape() {
    auto const w = make_wavelet("haar");

    for (int64_t len : {8, 16, 32}) {
        auto s = construct_s(w, len, ScalarType::Double, ft::cpu());
        assert(ft::is_sparse(s));
        assert(s.size(0) == len);
        assert(s.size(1) == len);
    }
    std::cout << "  test_s_shape passed." << std::endl;
}

// For Haar, S @ A = I exactly (filters are length 2, no boundary issues).
static void test_haar_perfect_reconstruction() {
    auto const w = make_wavelet("haar");
    int64_t const n = 8;

    auto a = construct_a(w, n, ScalarType::Double, ft::cpu());
    auto s = construct_s(w, n, ScalarType::Double, ft::cpu());
    auto sa = st::to_dense(st::mm(s, a));
    auto eye = ft::eye(n, ScalarType::Double);

    auto diff = ft::max_abs_diff(sa, eye);
    if (diff > TOL) {
        std::cerr << "S @ A not identity, max diff = " << diff << std::endl;
        assert(false);
    }
    std::cout << "  test_haar_perfect_reconstruction passed." << std::endl;
}

// Top half of A matches dec_lo strided conv, bottom half matches dec_hi.
static void test_a_lowpass_highpass_split() {
    auto const w = make_wavelet("haar");
    int64_t const n = 8;

    auto a = st::to_dense(construct_a(w, n, ScalarType::Double, ft::cpu()));

    auto dec_lo = ft::tensor1d(w.dec_lo, ScalarType::Double);
    auto dec_hi = ft::tensor1d(w.dec_hi, ScalarType::Double);
    auto expected_lo = st::to_dense(construct_strided_conv_matrix(dec_lo, n, 2));
    auto expected_hi = st::to_dense(construct_strided_conv_matrix(dec_hi, n, 2));

    auto top = st::slice(a, 0, 0, n / 2);
    auto bot = st::slice(a, 0, n / 2, n);

    auto diff_lo = ft::max_abs_diff(top, expected_lo);
    auto diff_hi = ft::max_abs_diff(bot, expected_hi);

    if (diff_lo > TOL) {
        std::cerr << "A top half != dec_lo strided conv, max diff = " << diff_lo << std::endl;
        assert(false);
    }
    if (diff_hi > TOL) {
        std::cerr << "A bottom half != dec_hi strided conv, max diff = " << diff_hi << std::endl;
        assert(false);
    }
    std::cout << "  test_a_lowpass_highpass_split passed." << std::endl;
}

int main() {
    test_a_shape();
    test_s_shape();
    test_haar_perfect_reconstruction();
    test_a_lowpass_highpass_split();

    std::cout << "All matrix_build tests passed." << std::endl;
    return 0;
}
