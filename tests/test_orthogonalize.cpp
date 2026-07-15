#include "matrix_build.hpp"
#include "orthogonalize.hpp"
#include "stable_test_util.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

namespace st = fbwp::stable;
namespace ft = fbwp::test;
using ScalarType = torch::headeronly::ScalarType;

static constexpr double TOL = 1e-10;

static void test_find_boundary_rows_haar() {
    auto const w = make_wavelet("haar");
    auto a = construct_a(w, 8, ScalarType::Double, ft::cpu());

    assert(ft::is_sparse(a));
    auto boundary = find_boundary_rows(a, w.dec_len());
    assert(boundary.numel() == 0);
    std::cout << "  test_find_boundary_rows_haar passed." << std::endl;
}

static void test_find_boundary_rows_db2() {
    auto const w = make_wavelet("db2");
    auto a = construct_a(w, 8, ScalarType::Double, ft::cpu());

    assert(ft::is_sparse(a));
    auto boundary = find_boundary_rows(a, w.dec_len());
    assert(boundary.numel() > 0);
    std::cout << "  test_find_boundary_rows_db2 passed. ("
              << boundary.numel() << " boundary rows)" << std::endl;
}

static void test_orth_preserves_interior_rows(OrthMethod method, std::string const& label) {
    auto const w = make_wavelet("db2");
    int64_t const n = 16;

    auto a = construct_a(w, n, ScalarType::Double, ft::cpu());
    auto boundary = find_boundary_rows(a, w.dec_len());

    auto a_orth = (method == OrthMethod::qr) ? orth_by_qr(a, boundary)
                                             : orth_by_gram_schmidt(a, boundary);

    assert(ft::is_sparse(a_orth));

    auto a_dense = st::to_dense(a);
    auto a_orth_dense = st::to_dense(a_orth);

    // Boundary-row mask, built on host from the boundary index list.
    std::vector<bool> is_boundary(static_cast<size_t>(n), false);
    for (int64_t idx : st::to_int64_host(boundary)) is_boundary[static_cast<size_t>(idx)] = true;

    for (int64_t i = 0; i < n; ++i) {
        if (is_boundary[static_cast<size_t>(i)]) continue;
        auto diff = ft::max_abs_diff(st::select(a_orth_dense, 0, i), st::select(a_dense, 0, i));
        if (diff > TOL) {
            std::cerr << "Interior row " << i << " changed, max diff = " << diff << std::endl;
            assert(false);
        }
    }
    std::cout << "  test_orth_preserves_interior_rows [" << label << "] passed." << std::endl;
}

static void test_orth_orthonormal_rows(OrthMethod method, std::string const& label) {
    auto const w = make_wavelet("db2");
    int64_t const n = 16;

    auto a = construct_a(w, n, ScalarType::Double, ft::cpu());
    auto a_orth = orthogonalize(a, w.dec_len(), method);

    assert(ft::is_sparse(a_orth));

    auto a_dense = st::to_dense(a_orth);
    auto aat = st::mm(a_dense, st::transpose(a_dense, 0, 1));
    auto eye = ft::eye(n, ScalarType::Double);

    auto diff = ft::max_abs_diff(aat, eye);
    if (diff > TOL) {
        std::cerr << "A @ A.T not identity, max diff = " << diff << std::endl;
        assert(false);
    }
    std::cout << "  test_orth_orthonormal_rows [" << label << "] passed. (max diff=" << diff << ")" << std::endl;
}

static void test_boundary_perfect_reconstruction(OrthMethod method, std::string const& label) {
    struct Case { std::string wavelet; int64_t length; };
    std::vector<Case> const cases = {
        {"db2", 8}, {"db2", 16}, {"db3", 16},
    };

    for (auto const& c : cases) {
        auto const w = make_wavelet(c.wavelet);
        auto a = construct_boundary_a(w, c.length, ScalarType::Double, ft::cpu(), method);
        auto s = construct_boundary_s(w, c.length, ScalarType::Double, ft::cpu(), method);

        assert(ft::is_sparse(a));
        assert(ft::is_sparse(s));

        auto sa = st::mm(st::to_dense(s), st::to_dense(a));
        auto eye = ft::eye(c.length, ScalarType::Double);
        auto diff = ft::max_abs_diff(sa, eye);

        if (diff > TOL) {
            std::cerr << "FAIL " << c.wavelet << " len=" << c.length
                      << " [" << label << "] S @ A not identity, max diff = " << diff << std::endl;
            assert(false);
        }
        std::cout << "  " << c.wavelet << " len=" << c.length
                  << " [" << label << "] perfect reconstruction OK (diff=" << diff << ")" << std::endl;
    }
    std::cout << "  test_boundary_perfect_reconstruction [" << label << "] passed." << std::endl;
}

static void test_boundary_haar_noop() {
    auto const w = make_wavelet("haar");
    int64_t const n = 8;

    auto a = construct_a(w, n, ScalarType::Double, ft::cpu());
    auto a_boundary = construct_boundary_a(w, n, ScalarType::Double, ft::cpu());

    assert(ft::is_sparse(a));
    assert(ft::is_sparse(a_boundary));

    auto diff = ft::max_abs_diff(st::to_dense(a_boundary), st::to_dense(a));
    if (diff > TOL) {
        std::cerr << "Haar boundary A differs from raw A, max diff = " << diff << std::endl;
        assert(false);
    }
    std::cout << "  test_boundary_haar_noop passed." << std::endl;
}

int main() {
    test_find_boundary_rows_haar();
    test_find_boundary_rows_db2();

    // QR tests
    test_orth_preserves_interior_rows(OrthMethod::qr, "qr");
    test_orth_orthonormal_rows(OrthMethod::qr, "qr");
    test_boundary_perfect_reconstruction(OrthMethod::qr, "qr");

    // Gram-Schmidt tests
    test_orth_preserves_interior_rows(OrthMethod::gramschmidt, "gs");
    test_orth_orthonormal_rows(OrthMethod::gramschmidt, "gs");
    test_boundary_perfect_reconstruction(OrthMethod::gramschmidt, "gs");

    test_boundary_haar_noop();

    std::cout << "All orthogonalize tests passed." << std::endl;
    return 0;
}
